"""Compile ``SceneSpec`` into a MuJoCo scene pack and standalone verification XML."""

from __future__ import annotations

import json
import math
import os
import shutil
import stat
import struct
import tempfile
import uuid
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat_mod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .spec import AssetMeta, SceneObjectSpec, SceneSpec, _resolve_within, validate_se3_matrix

ALLOWED_XML_ELEMENTS = frozenset(
    {
        "mujoco",
        "compiler",
        "option",
        "visual",
        "global",
        "headlight",
        "size",
        "default",
        "asset",
        "mesh",
        "texture",
        "material",
        "worldbody",
        "body",
        "geom",
        "joint",
        "freejoint",
        "inertial",
        "site",
        "light",
        "camera",
        "contact",
        "pair",
        "exclude",
        "equality",
        "weld",
        "connect",
        "actuator",
        "motor",
        "position",
        "velocity",
        "general",
        "sensor",
        "framepos",
    }
)
ALLOWED_ASSET_ELEMENTS = frozenset({"mesh", "texture", "material"})
TEXTURE_FILE_ATTRS = ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")
COMPILER_DIR_ATTRS = ("assetdir", "meshdir", "texturedir")
DEFAULT_MAX_XML_BYTES = 512 * 1024
WASM_MAX_TOTAL_BYTES = 10 * 1024 * 1024
WASM_MAX_MESH_BYTES = 4 * 1024 * 1024
WASM_MAX_XML_BYTES = DEFAULT_MAX_XML_BYTES
WASM_MAX_MESH_COUNT = 16
WASM_MAX_TOTAL_VERTICES = 150_000
WASM_MAX_FILES = 64
WASM_MESH_EXTENSIONS = frozenset({".stl", ".obj", ".msh"})
_MANAGED_PACK_FILES = frozenset({"scene.json", "world.xml", "scene_spec.json"})
# Offscreen framebuffer bounds (``<visual><global offwidth/offheight>`` and verification renders).
MAX_OFFSCREEN_DIM = 4096
MAX_OFFSCREEN_PIXELS = 4096 * 2160
# Builtin/procedural texture bounds (``<texture width/height>``) and ``<size memory>`` arena bound.
MAX_TEXTURE_DIM = 4096
MAX_TEXTURE_PIXELS = 4096 * 4096
MAX_SIZE_MEMORY_BYTES = 256 * 1024 * 1024
_MEMORY_SUFFIXES = {"": 1, "k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4, "p": 1024**5}


def check_offscreen_size(width: int, height: int, source_name: str = "offscreen buffer") -> None:
    """Raise ``ValueError`` when an offscreen framebuffer exceeds the per-dimension or total-pixel bound."""
    if width <= 0 or height <= 0:
        raise ValueError(f"{source_name}: offscreen size must be positive, got {width}x{height}")
    if width > MAX_OFFSCREEN_DIM or height > MAX_OFFSCREEN_DIM:
        raise ValueError(
            f"{source_name}: offscreen size {width}x{height} exceeds {MAX_OFFSCREEN_DIM} px per dimension"
        )
    if width * height > MAX_OFFSCREEN_PIXELS:
        raise ValueError(
            f"{source_name}: offscreen size {width}x{height} exceeds {MAX_OFFSCREEN_PIXELS} total pixels"
        )


def _parse_xml_int_attr(raw: str, *, source_name: str, label: str) -> int:
    try:
        val = int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"{source_name}: {label}={raw!r} must be an integer") from exc
    return val


def _parse_memory_attr(raw: str, *, source_name: str) -> int:
    text = str(raw).strip().lower()
    if text in ("-1", ""):
        return -1
    suffix = text[-1] if text and text[-1].isalpha() else ""
    digits = text[:-1] if suffix else text
    if suffix not in _MEMORY_SUFFIXES or not digits.isdigit():
        raise ValueError(f"{source_name}: <size memory={raw!r}> is not a valid memory size")
    return int(digits) * _MEMORY_SUFFIXES[suffix]


def _check_allocation_attrs(name: str, parent_tag: str | None, attrs: dict[str, str], source_name: str) -> None:
    """Bound XML attributes that make MuJoCo allocate memory proportional to their value."""
    attrs_lower = {_local_xml_name(k): v for k, v in attrs.items()}
    if name == "global" and parent_tag == "visual":
        w = _parse_xml_int_attr(attrs_lower.get("offwidth", "640"), source_name=source_name, label="offwidth")
        h = _parse_xml_int_attr(attrs_lower.get("offheight", "480"), source_name=source_name, label="offheight")
        check_offscreen_size(w, h, source_name=f"{source_name}: <visual><global>")
    elif name == "texture" and ("width" in attrs_lower or "height" in attrs_lower):
        w = _parse_xml_int_attr(attrs_lower.get("width", "0"), source_name=source_name, label="texture width")
        h = _parse_xml_int_attr(attrs_lower.get("height", "0"), source_name=source_name, label="texture height")
        if w < 0 or h < 0 or w > MAX_TEXTURE_DIM or h > MAX_TEXTURE_DIM or w * h > MAX_TEXTURE_PIXELS:
            raise ValueError(
                f"{source_name}: <texture> size {w}x{h} exceeds {MAX_TEXTURE_DIM} px per dimension "
                f"or {MAX_TEXTURE_PIXELS} total pixels"
            )
    elif name == "size" and "memory" in attrs_lower:
        mem = _parse_memory_attr(attrs_lower["memory"], source_name=source_name)
        if mem > MAX_SIZE_MEMORY_BYTES:
            raise ValueError(
                f"{source_name}: <size memory={attrs_lower['memory']!r}> exceeds {MAX_SIZE_MEMORY_BYTES} bytes"
            )


def _fmt_floats(vals: Sequence[float]) -> str:
    return " ".join(f"{float(v):.8g}" for v in vals)


def _is_within_root(candidate: Path, root: Path) -> bool:
    root_resolved = root.expanduser().resolve()
    cand_resolved = candidate.resolve()
    return cand_resolved == root_resolved or root_resolved in cand_resolved.parents


def _ensure_within_roots(
    candidate: Path,
    *,
    base_dir: Path | None,
    allowed_roots: Sequence[Path] | None,
    source_name: str,
    label: str,
) -> Path:
    resolved = candidate.resolve()
    if base_dir is not None and not _is_within_root(resolved, base_dir):
        raise ValueError(f"{source_name}: {label} escapes base directory {base_dir}")
    if allowed_roots is not None:
        roots = [Path(r).expanduser().resolve() for r in allowed_roots]
        if not roots or not any(_is_within_root(resolved, r) for r in roots):
            raise ValueError(f"{source_name}: {label} is outside allowed_roots")
    return resolved


def _resolve_xml_path(
    raw_value: str,
    *,
    rel_anchor: Path | None,
    base_dir: Path | None,
    allowed_roots: Sequence[Path] | None,
    source_name: str,
    label: str,
) -> Path | None:
    if not isinstance(raw_value, str) or not raw_value.strip() or "\x00" in raw_value:
        raise ValueError(f"{source_name}: invalid {label} path {raw_value!r}")
    cleaned = raw_value.strip()
    p = Path(cleaned)

    if base_dir is None and allowed_roots is None:
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(f"{source_name}: {label} path {raw_value!r} must be relative without '..'")
        return None

    anchor = rel_anchor.resolve() if rel_anchor is not None else (base_dir.resolve() if base_dir is not None else None)
    if p.is_absolute():
        candidate = p
    elif anchor is not None:
        candidate = anchor / p
    else:
        raise ValueError(f"{source_name}: relative {label} path {raw_value!r} requires base_dir")

    return _ensure_within_roots(
        candidate,
        base_dir=base_dir,
        allowed_roots=allowed_roots,
        source_name=source_name,
        label=label,
    )


def _update_compiler_dirs(
    attrs_lower: dict[str, str],
    *,
    eff_asset: Path | None,
    eff_mesh: Path | None,
    eff_tex: Path | None,
    base_resolved: Path | None,
    allowed_roots: Sequence[Path] | None,
    source_name: str,
) -> tuple[Path | None, Path | None, Path | None]:
    for attr_name, slot in (("assetdir", 0), ("meshdir", 1), ("texturedir", 2)):
        if attr_name not in attrs_lower:
            continue
        resolved = _resolve_xml_path(
            attrs_lower[attr_name],
            rel_anchor=base_resolved,
            base_dir=base_resolved,
            allowed_roots=allowed_roots,
            source_name=source_name,
            label=f"compiler.{attr_name}",
        )
        if slot == 0:
            eff_asset = resolved
        elif slot == 1:
            eff_mesh = resolved
        else:
            eff_tex = resolved
    return eff_asset, eff_mesh, eff_tex


def _resolve_compiler_dirs(
    root: ET.Element,
    *,
    base_dir: Path | None,
    allowed_roots: Sequence[Path] | None,
    source_name: str,
) -> tuple[Path | None, Path | None]:
    """Validate `<compiler>` directory attributes and return `(meshdir, texturedir)`."""
    base_resolved = base_dir.expanduser().resolve() if base_dir is not None else None
    eff_asset = base_resolved
    eff_mesh: Path | None = None
    eff_tex: Path | None = None

    for comp in root.iter("compiler"):
        eff_asset, eff_mesh, eff_tex = _update_compiler_dirs(
            {_local_xml_name(k): v for k, v in comp.attrib.items()},
            eff_asset=eff_asset,
            eff_mesh=eff_mesh,
            eff_tex=eff_tex,
            base_resolved=base_resolved,
            allowed_roots=allowed_roots,
            source_name=source_name,
        )

    return (eff_mesh if eff_mesh is not None else eff_asset), (eff_tex if eff_tex is not None else eff_asset)


def _read_xml_bounded(path: Path, max_bytes: int = DEFAULT_MAX_XML_BYTES) -> str:
    """Read at most ``max_bytes`` bytes from ``path`` before UTF-8 decoding."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError(f"{path.name}: max_bytes must be a positive int, got {max_bytes!r}")
    with path.open("rb") as fh:
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"{path.name}: XML size exceeds max_bytes={max_bytes}")
    if b"\x00" in raw:
        raise ValueError(f"{path.name}: NUL bytes are forbidden in XML")
    return raw.decode("utf-8")


def _local_xml_name(name: str) -> str:
    return name.split("}")[-1].split(":")[-1].lower()


def _parse_xml_with_expat_guard(
    xml_text: str,
    *,
    source_name: str = "XML",
    base_dir: Path | None = None,
    allowed_roots: Sequence[Path] | None = None,
    forbid_settotalmass: bool = False,
) -> None:
    """Parse XML with Expat directly, enforcing strict element whitelist, DTD/ENTITY ban, and path containment."""
    stack: list[str] = []
    worldbody_count = 0
    base_resolved = Path(base_dir).expanduser().resolve() if base_dir is not None else None
    eff_asset: Path | None = base_resolved
    eff_mesh: Path | None = None
    eff_tex: Path | None = None
    asset_file_refs: list[tuple[str, str, str]] = []
    compiler_after_asset = False

    def _reject_dtd(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError(f"{source_name}: DOCTYPE and ENTITY declarations are forbidden")

    def _on_start(name: str, attrs: dict[str, str]) -> None:
        nonlocal worldbody_count, eff_asset, eff_mesh, eff_tex, compiler_after_asset
        if not stack and name != "mujoco":
            raise ValueError(f"{source_name}: forbidden root element <{name}>; root must be <mujoco>")

        parent_tag = stack[-1] if stack else None
        if parent_tag == "asset" and name not in ALLOWED_ASSET_ELEMENTS:
            raise ValueError(
                f"{source_name}: forbidden <asset> child <{name}>; "
                f"allowed: {sorted(ALLOWED_ASSET_ELEMENTS)}"
            )
        if name not in ALLOWED_XML_ELEMENTS:
            raise ValueError(f"{source_name}: forbidden XML element <{name}>")
        for attr in attrs:
            if attr == "xmlns" or attr.startswith("xmlns:"):
                raise ValueError(f"{source_name}: XML namespace declarations ({attr!r}) are forbidden")
        _check_allocation_attrs(name, parent_tag, attrs, source_name)

        if name == "worldbody":
            if len(stack) != 1 or stack[0] != "mujoco":
                raise ValueError(
                    f"{source_name}: nested <worldbody> is forbidden; <worldbody> must be a direct child of <mujoco>"
                )
            worldbody_count += 1
            if worldbody_count > 1:
                raise ValueError(f"{source_name}: multiple <worldbody> elements are forbidden")

        if name == "compiler":
            if asset_file_refs:
                compiler_after_asset = True
            attrs_lower = {_local_xml_name(k): v for k, v in attrs.items()}
            if "strippath" in attrs_lower and attrs_lower["strippath"].strip().lower() != "false":
                raise ValueError(
                    f"{source_name}: <compiler strippath={attrs_lower['strippath']!r}> is forbidden (must be 'false')"
                )
            if forbid_settotalmass and "settotalmass" in attrs_lower:
                raise ValueError(
                    f"{source_name}: <compiler settotalmass=...> is forbidden on attached robot_xml"
                )
            eff_asset, eff_mesh, eff_tex = _update_compiler_dirs(
                attrs_lower,
                eff_asset=eff_asset,
                eff_mesh=eff_mesh,
                eff_tex=eff_tex,
                base_resolved=base_resolved,
                allowed_roots=allowed_roots,
                source_name=source_name,
            )

        in_top_asset = len(stack) == 2 and stack[0] == "mujoco" and stack[1] == "asset"
        is_allowed_file_elem = in_top_asset and name in ("mesh", "texture")
        mesh_anchor = eff_mesh if eff_mesh is not None else eff_asset
        tex_anchor = eff_tex if eff_tex is not None else eff_asset
        for attr, val in attrs.items():
            attr_l = _local_xml_name(attr)
            if attr_l == "file" or attr_l.startswith("file"):
                if not is_allowed_file_elem:
                    raise ValueError(
                        f"{source_name}: forbidden attribute {attr!r} on <{name}> outside <asset> mesh/texture"
                    )
                anchor = mesh_anchor if name == "mesh" else tex_anchor
                _resolve_xml_path(
                    val,
                    rel_anchor=anchor,
                    base_dir=base_resolved,
                    allowed_roots=allowed_roots,
                    source_name=source_name,
                    label=f"<{name} {attr}>",
                )
                asset_file_refs.append((name, attr, val))

        stack.append(name)

    def _on_end(_name: str) -> None:
        if stack:
            stack.pop()

    expat_parser = expat_mod.ParserCreate()
    expat_parser.StartDoctypeDeclHandler = _reject_dtd
    expat_parser.EntityDeclHandler = _reject_dtd
    expat_parser.UnparsedEntityDeclHandler = _reject_dtd
    expat_parser.NotationDeclHandler = _reject_dtd
    expat_parser.ExternalEntityRefHandler = _reject_dtd
    expat_parser.StartElementHandler = _on_start
    expat_parser.EndElementHandler = _on_end
    try:
        expat_parser.Parse(xml_text.encode("utf-8"), True)
    except expat_mod.ExpatError as exc:
        raise ValueError(f"{source_name}: invalid XML: {exc}") from exc

    if worldbody_count < 1:
        raise ValueError(f"{source_name}: XML must contain a <worldbody> element")

    if compiler_after_asset:
        mesh_anchor = eff_mesh if eff_mesh is not None else eff_asset
        tex_anchor = eff_tex if eff_tex is not None else eff_asset
        for tag, attr, val in asset_file_refs:
            anchor = mesh_anchor if tag == "mesh" else tex_anchor
            _resolve_xml_path(
                val,
                rel_anchor=anchor,
                base_dir=base_resolved,
                allowed_roots=allowed_roots,
                source_name=source_name,
                label=f"<{tag} {attr}>",
            )


def validate_xml_safe(
    xml_text: str,
    *,
    max_bytes: int = DEFAULT_MAX_XML_BYTES,
    source_name: str = "XML",
    base_dir: Path | None = None,
    allowed_roots: Sequence[Path] | None = None,
    forbid_settotalmass: bool = False,
) -> ET.Element:
    """Validate XML security, element whitelist, and asset path containment before ET/MuJoCo parsing."""
    if not isinstance(xml_text, str):
        raise ValueError(f"{source_name}: XML content must be a string")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError(f"{source_name}: max_bytes must be a positive int, got {max_bytes!r}")
    byte_len = len(xml_text.encode("utf-8"))
    if byte_len > max_bytes:
        raise ValueError(f"{source_name}: XML size {byte_len} bytes exceeds max_bytes={max_bytes}")
    if "\x00" in xml_text:
        raise ValueError(f"{source_name}: NUL bytes are forbidden in XML")

    lowered = xml_text.lower()
    if "<!doctype" in lowered or "<!entity" in lowered:
        raise ValueError(f"{source_name}: DOCTYPE and ENTITY declarations are forbidden")

    _parse_xml_with_expat_guard(
        xml_text,
        source_name=source_name,
        base_dir=base_dir,
        allowed_roots=allowed_roots,
        forbid_settotalmass=forbid_settotalmass,
    )

    try:
        return ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise ValueError(f"{source_name}: invalid XML: {exc}") from exc


def opencv_cam_to_mujoco_pos_xyaxes(t_cam_to_world: Any) -> tuple[list[float], list[float]]:
    """Convert OpenCV ``T_cam_to_world`` (4x4 SE(3)) to MuJoCo ``(pos, xyaxes)``."""
    mat = validate_se3_matrix(t_cam_to_world, "t_cam_to_world")
    r_cv = mat[:3, :3]
    r_mj = r_cv @ np.diag([1.0, -1.0, -1.0])
    pos = [float(v) for v in mat[:3, 3].tolist()]
    xyaxes = [float(v) for v in [*r_mj[:, 0].tolist(), *r_mj[:, 1].tolist()]]
    return pos, xyaxes


def _box_diag_inertia(mass_kg: float, lx: float, ly: float, lz: float) -> list[float]:
    sx, sy, sz = max(lx, 1e-3), max(ly, 1e-3), max(lz, 1e-3)
    return [
        max(mass_kg * (sy * sy + sz * sz) / 12.0, 1e-7),
        max(mass_kg * (sx * sx + sz * sz) / 12.0, 1e-7),
        max(mass_kg * (sx * sx + sy * sy) / 12.0, 1e-7),
    ]


def _cylinder_diag_inertia(mass_kg: float, radius: float, height: float) -> list[float]:
    r = max(radius, 1e-3)
    h = max(height, 1e-3)
    ixy = max(mass_kg * (3.0 * r * r + h * h) / 12.0, 1e-7)
    iz = max(0.5 * mass_kg * r * r, 1e-7)
    return [ixy, ixy, iz]


def _valid_diag_inertia(diag: list[float]) -> bool:
    if len(diag) != 3 or any(not math.isfinite(v) or v < 1e-7 for v in diag):
        return False
    ix, iy, iz = diag
    return (ix + iy >= iz) and (ix + iz >= iy) and (iy + iz >= ix)


def assert_obj_no_mtllib(obj_bytes: bytes, source_name: str) -> None:
    """Reject Wavefront OBJ payloads that declare an ``mtllib`` directive."""
    try:
        text = obj_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{source_name}: OBJ file is not valid UTF-8: {exc}") from exc
    acc = ""
    for raw_ln in text.splitlines():
        stripped = raw_ln.rstrip()
        if stripped.endswith("\\"):
            acc += stripped[:-1] + " "
            continue
        logical = (acc + stripped).strip()
        acc = ""
        code = logical.split("#", 1)[0].strip()
        if code and code.split(None, 1)[0].lower() == "mtllib":
            raise ValueError(f"{source_name}: OBJ 'mtllib' directive is forbidden when wasm_compat=True")
    if acc:
        code = acc.strip().split("#", 1)[0].strip()
        if code and code.split(None, 1)[0].lower() == "mtllib":
            raise ValueError(f"{source_name}: OBJ 'mtllib' directive is forbidden when wasm_compat=True")


def _count_obj_vertices(source_name: str, data: bytes) -> int:
    if not data:
        raise ValueError(f"{source_name}: OBJ file is empty")
    if b"\x00" in data:
        raise ValueError(f"{source_name}: NUL bytes are forbidden in OBJ")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{source_name}: OBJ file is not valid UTF-8: {exc}") from exc

    logical_lines: list[str] = []
    acc = ""
    for raw_ln in text.splitlines():
        stripped = raw_ln.rstrip()
        if stripped.endswith("\\"):
            acc += stripped[:-1] + " "
        else:
            logical_lines.append((acc + stripped).strip())
            acc = ""
    if acc:
        logical_lines.append(acc.strip())

    counts = {"v": 0, "vt": 0, "vn": 0}
    vec_specs = {
        "v": (4, "vertex", "vertex coordinate"),
        "vt": (2, "texcoord", "texcoord"),
        "vn": (4, "normal", "normal"),
    }
    faces: list[list[str]] = []

    for ln in logical_lines:
        if not ln or ln.startswith("#"):
            continue
        code = ln.split("#", 1)[0].strip()
        if not code:
            continue
        parts = code.split()
        kw = parts[0]
        if kw in vec_specs:
            min_parts, line_label, coord_label = vec_specs[kw]
            if len(parts) < min_parts:
                raise ValueError(f"{source_name}: malformed OBJ {line_label} line {ln!r}")
            try:
                coords = [float(x) for x in parts[1:]]
            except ValueError as exc:
                raise ValueError(f"{source_name}: invalid OBJ {coord_label}: {exc}") from exc
            if not all(math.isfinite(c) for c in coords):
                raise ValueError(f"{source_name}: non-finite OBJ {coord_label}")
            counts[kw] += 1
        elif kw == "f":
            if len(parts) < 4:
                raise ValueError(f"{source_name}: OBJ face must have at least 3 vertices")
            faces.append(parts[1:])

    v_count, vt_count, vn_count = counts["v"], counts["vt"], counts["vn"]
    if v_count == 0:
        raise ValueError(f"{source_name}: OBJ file contains no vertices")

    def _check_idx(raw_idx: str, count: int, kind_label: str) -> None:
        try:
            idx = int(raw_idx)
        except ValueError as exc:
            raise ValueError(f"{source_name}: invalid OBJ {kind_label} index {raw_idx!r}") from exc
        if idx == 0 or (idx > 0 and idx > count) or (idx < 0 and -idx > count):
            raise ValueError(f"{source_name}: OBJ {kind_label} index {idx} out of bounds (count={count})")

    for face_tokens in faces:
        for tok in face_tokens:
            segs = tok.split("/")
            if len(segs) > 3 or not segs[0]:
                raise ValueError(f"{source_name}: malformed OBJ face token {tok!r}")
            _check_idx(segs[0], v_count, "vertex")
            if len(segs) >= 2 and segs[1]:
                _check_idx(segs[1], vt_count, "texcoord")
            if len(segs) == 3 and segs[2]:
                _check_idx(segs[2], vn_count, "normal")

    return v_count


def _count_msh_vertices(source_name: str, data: bytes) -> int:
    """Validate a MuJoCo binary ``.msh`` payload and return its vertex count.

    Same checks as ``rebot_companion.scenes.client.validate_msh_bytes`` (real2sim core does not import
    the scenes package). Layout: int32 ``nvertex, nnormal, ntexcoord, nface``, then float32 vertices
    (3 each), normals (3 each), texcoords (2 each) and int32 faces (3 indices each).
    """
    if len(data) < 16:
        raise ValueError(f"{source_name}: MSH file is truncated ({len(data)} bytes, header needs 16)")
    nvert, nnorm, ntex, nface = struct.unpack_from("<4i", data, 0)
    if nvert <= 0 or nnorm < 0 or ntex < 0 or nface < 0:
        raise ValueError(
            f"{source_name}: MSH header has invalid counts (vertex={nvert}, normal={nnorm}, "
            f"texcoord={ntex}, face={nface})"
        )
    if nnorm not in (0, nvert) or ntex not in (0, nvert):
        raise ValueError(f"{source_name}: MSH normal/texcoord counts must be 0 or equal to the vertex count")
    expected_len = 16 + 4 * (3 * nvert + 3 * nnorm + 2 * ntex + 3 * nface)
    if len(data) != expected_len:
        raise ValueError(
            f"{source_name}: MSH size {len(data)} bytes does not match its header ({expected_len} bytes)"
        )
    float_end = 16 + 4 * (3 * nvert + 3 * nnorm + 2 * ntex)
    floats = np.frombuffer(data, dtype="<f4", count=(float_end - 16) // 4, offset=16)
    if not np.all(np.isfinite(floats)):
        raise ValueError(f"{source_name}: MSH contains non-finite coordinates")
    faces = np.frombuffer(data, dtype="<i4", offset=float_end)
    if faces.size and (int(faces.min()) < 0 or int(faces.max()) >= nvert):
        raise ValueError(f"{source_name}: MSH face index out of range 0..{nvert - 1}")
    return nvert


def _count_stl_vertices(source_name: str, data: bytes) -> int:
    if not data:
        raise ValueError(f"{source_name}: STL file is empty")
    if len(data) >= 84:
        tri_count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + 50 * tri_count:
            if tri_count == 0:
                raise ValueError(f"{source_name}: binary STL has 0 triangles")
            return 3 * tri_count
    if data.lstrip().startswith(b"solid") and b"\x00" not in data:
        v_count = sum(
            1
            for ln in data.decode("utf-8", errors="strict").splitlines()
            if ln.strip().lower().startswith("vertex ")
        )
        if v_count == 0:
            raise ValueError(f"{source_name}: ASCII STL contains no vertices")
        return v_count
    raise ValueError(f"{source_name}: invalid or truncated STL ({len(data)} bytes)")


def assert_xml_elem_no_inline_mesh(root: ET.Element, source_name: str) -> None:
    """Reject inline ``<mesh vertex=...>`` elements when ``wasm_compat=True``."""
    for elem in root.iter():
        if isinstance(elem.tag, str) and _local_xml_name(elem.tag) == "mesh":
            if any(_local_xml_name(k) == "vertex" for k in elem.attrib):
                raise ValueError(f"{source_name}: inline <mesh vertex=...> is forbidden when wasm_compat=True")


def assert_xml_no_inline_mesh(xml_bytes: bytes, source_name: str) -> None:
    """Decode XML bytes and reject inline ``<mesh vertex=...>`` elements."""
    try:
        text = xml_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{source_name}: XML file is not valid UTF-8: {exc}") from exc
    root = validate_xml_safe(text, max_bytes=WASM_MAX_XML_BYTES, source_name=source_name)
    assert_xml_elem_no_inline_mesh(root, source_name)


def _read_pack_files_bounded(
    pack_dir: str | Path,
    *,
    max_total_bytes: int = WASM_MAX_TOTAL_BYTES,
    max_mesh_bytes: int = WASM_MAX_MESH_BYTES,
    max_xml_bytes: int = WASM_MAX_XML_BYTES,
    max_files: int = WASM_MAX_FILES,
) -> dict[str, bytes]:
    """Read all regular files under ``pack_dir`` with strict type, count, per-file, and total byte caps."""
    root = Path(pack_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Pack directory not found: {root}")

    files: dict[str, bytes] = {}
    total_bytes = 0
    visited_entries = 0
    max_visited = max(512, max_files * 8)
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)

    def _walk(cur: Path) -> None:
        nonlocal total_bytes, visited_entries
        for entry in sorted(cur.iterdir(), key=lambda p: p.name):
            visited_entries += 1
            if visited_entries > max_visited:
                raise ValueError(f"Pack directory traversal exceeds {max_visited} entries limit")
            st = entry.lstat()
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"Symlink {entry.relative_to(root).as_posix()!r} is forbidden in pack")
            if stat.S_ISDIR(st.st_mode):
                _walk(entry)
                continue
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Non-regular file {entry.relative_to(root).as_posix()!r} is forbidden in pack")

            if len(files) >= max_files:
                raise ValueError(f"Pack exceeds {max_files} file limit")

            rel = entry.relative_to(root).as_posix()
            ext = entry.suffix.lower()
            if ext in WASM_MESH_EXTENSIONS:
                file_cap = max_mesh_bytes
            elif ext == ".xml":
                file_cap = max_xml_bytes
            else:
                file_cap = max_total_bytes

            if st.st_size > file_cap:
                raise ValueError(f"{rel}: file size {st.st_size} bytes exceeds limit {file_cap}")
            if total_bytes + st.st_size > max_total_bytes:
                raise ValueError(f"Pack total size exceeds {max_total_bytes} byte limit")

            read_cap = min(file_cap, max_total_bytes - total_bytes)
            fd = os.open(entry, os.O_RDONLY | o_nofollow)
            try:
                fst = os.fstat(fd)
                if not stat.S_ISREG(fst.st_mode):
                    raise ValueError(f"Non-regular file {rel!r} is forbidden in pack")
                with os.fdopen(fd, "rb") as fh:
                    fd = -1
                    data = fh.read(read_cap + 1)
            finally:
                if fd >= 0:
                    os.close(fd)

            if len(data) > file_cap:
                raise ValueError(f"{rel}: file size exceeds limit {file_cap}")
            if total_bytes + len(data) > max_total_bytes:
                raise ValueError(f"Pack total size exceeds {max_total_bytes} byte limit")
            total_bytes += len(data)
            files[rel] = data

    _walk(root)
    return files


def _validate_wasm_pack_dir(pack_dir: Path) -> None:
    """Enforce built-in WASM/rebot-sim pack budgets and format restrictions on ``pack_dir``."""
    files = _read_pack_files_bounded(
        pack_dir,
        max_total_bytes=WASM_MAX_TOTAL_BYTES,
        max_mesh_bytes=WASM_MAX_MESH_BYTES,
        max_xml_bytes=WASM_MAX_XML_BYTES,
    )
    mesh_count = 0
    total_vertices = 0
    for rel, data in sorted(files.items()):
        ext = Path(rel).suffix.lower()
        if ext in WASM_MESH_EXTENSIONS:
            mesh_count += 1
            if mesh_count > WASM_MAX_MESH_COUNT:
                raise ValueError(f"scene pack exceeds {WASM_MAX_MESH_COUNT} mesh file limit")
            if ext == ".obj":
                assert_obj_no_mtllib(data, rel)
                total_vertices += _count_obj_vertices(rel, data)
            elif ext == ".stl":
                total_vertices += _count_stl_vertices(rel, data)
            elif ext == ".msh":
                total_vertices += _count_msh_vertices(rel, data)
        elif ext == ".xml":
            try:
                xml_text = data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{rel}: XML file is not valid UTF-8: {exc}") from exc
            root = validate_xml_safe(
                xml_text,
                max_bytes=WASM_MAX_XML_BYTES,
                source_name=rel,
                base_dir=pack_dir,
            )
            assert_xml_elem_no_inline_mesh(root, rel)

    if total_vertices > WASM_MAX_TOTAL_VERTICES:
        raise ValueError(
            f"scene pack exceeds {WASM_MAX_TOTAL_VERTICES} total vertex limit ({total_vertices})"
        )


def _assert_obj_no_mtllib(obj_path: Path, rel_label: str) -> None:
    """Reject Wavefront OBJ payloads that declare an ``mtllib`` directive."""
    assert_obj_no_mtllib(obj_path.read_bytes(), rel_label)


def _euler_xyz_intrinsic_matrix(r: float, p: float, y: float) -> np.ndarray:
    """Return 3x3 rotation matrix for MuJoCo default ``eulerseq='xyz'`` (intrinsic XYZ = Rx @ Ry @ Rz)."""
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rx @ ry @ rz


def _compute_composite_properties(
    obj: SceneObjectSpec,
) -> tuple[list[float], np.ndarray, np.ndarray, float]:
    """Compute part masses, total COM, parallel-axis full inertia tensor, and Z-extent midpoint."""
    parts = obj.parts
    if all(p.mass_ratio is not None for p in parts):
        ratios = [float(p.mass_ratio) for p in parts if p.mass_ratio is not None]
        max_ratio = max(ratios)
        if not math.isfinite(max_ratio) or max_ratio <= 0.0:
            raise ValueError(f"Composite object {obj.id!r} has non-positive mass_ratio")
        scaled_ratios = [r / max_ratio for r in ratios]
        total_weight = sum(scaled_ratios)
        if not math.isfinite(total_weight) or total_weight <= 0.0:
            raise ValueError(f"Composite object {obj.id!r} has degenerate zero total mass_ratio")
        masses = [float(obj.mass_kg) * (w / total_weight) for w in scaled_ratios]
    else:
        volumes: list[float] = []
        for part in parts:
            lx, ly, lz = part.size_m
            if part.shape == "box":
                volumes.append(lx * ly * lz)
            else:
                if abs(lx - ly) > 1e-6:
                    raise ValueError(
                        f"Composite cylinder part {part.name!r} requires equal XY diameters, got {part.size_m}"
                    )
                radius = 0.25 * (lx + ly)
                volumes.append(math.pi * radius * radius * lz)
        max_vol = max(volumes)
        if not math.isfinite(max_vol) or max_vol <= 0.0:
            raise ValueError(f"Composite object {obj.id!r} parts have degenerate zero total volume")
        scaled_vols = [v / max_vol for v in volumes]
        total_vol = sum(scaled_vols)
        if not math.isfinite(total_vol) or total_vol <= 0.0:
            raise ValueError(f"Composite object {obj.id!r} parts have degenerate zero total volume")
        masses = [float(obj.mass_kg) * (v / total_vol) for v in scaled_vols]

    centers = [np.asarray(part.pos, dtype=np.float64) for part in parts]
    total_mass = float(obj.mass_kg)
    c_total = sum((m_i * c_i for m_i, c_i in zip(masses, centers)), np.zeros(3, dtype=np.float64)) / total_mass

    eye3 = np.eye(3, dtype=np.float64)
    i_total = np.zeros((3, 3), dtype=np.float64)
    z_min = math.inf
    z_max = -math.inf

    for part, m_i, c_i in zip(parts, masses, centers):
        lx, ly, lz = part.size_m
        r_i = _euler_xyz_intrinsic_matrix(*part.euler_rad)
        if part.shape == "box":
            i_local = np.diag(
                [
                    m_i * (ly * ly + lz * lz) / 12.0,
                    m_i * (lx * lx + lz * lz) / 12.0,
                    m_i * (lx * lx + ly * ly) / 12.0,
                ]
            )
            hx, hy, hz = 0.5 * lx, 0.5 * ly, 0.5 * lz
            dz = abs(float(r_i[2, 0])) * hx + abs(float(r_i[2, 1])) * hy + abs(float(r_i[2, 2])) * hz
        else:
            radius = 0.25 * (lx + ly)
            ixy = m_i * (3.0 * radius * radius + lz * lz) / 12.0
            iz = 0.5 * m_i * radius * radius
            i_local = np.diag([ixy, ixy, iz])
            r22 = float(r_i[2, 2])
            dz = radius * math.sqrt(max(0.0, 1.0 - r22 * r22)) + 0.5 * lz * abs(r22)

        pz = float(c_i[2])
        z_min = min(z_min, pz - dz)
        z_max = max(z_max, pz + dz)

        d_i = c_i - c_total
        i_total += r_i @ i_local @ r_i.T + m_i * (float(d_i @ d_i) * eye3 - np.outer(d_i, d_i))

    i_total = 0.5 * (i_total + i_total.T)
    eigvals = np.linalg.eigvalsh(i_total)
    if not np.all(np.isfinite(eigvals)) or float(eigvals.min()) < 1e-7:
        raise ValueError(
            f"Composite object {obj.id!r} inertia tensor is not symmetric positive-definite "
            f"(min eigenvalue={float(eigvals.min()):.3e} < 1e-7)"
        )

    mid_z = 0.5 * (z_min + z_max)
    return masses, c_total, i_total, mid_z


def _indent_xml(elem: ET.Element) -> str:
    ET.indent(elem, space="  ")
    return ET.tostring(elem, encoding="unicode") + "\n"


def _stage_mesh_file(
    src_path: Path,
    dst_path: Path,
    rel_label: str,
    *,
    wasm_compat: bool,
    budget_state: dict[str, int],
) -> None:
    """Validate source mesh file type and WASM byte budgets before copying into ``stage_dir``."""
    if not src_path.exists():
        raise FileNotFoundError(f"Mesh file not found: {src_path}")
    st = src_path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{rel_label}: source mesh {src_path} is not a regular file")

    if wasm_compat:
        next_count = budget_state["mesh_count"] + 1
        if next_count > WASM_MAX_MESH_COUNT:
            raise ValueError(f"scene pack exceeds {WASM_MAX_MESH_COUNT} mesh file limit")
        if st.st_size > WASM_MAX_MESH_BYTES:
            raise ValueError(
                f"{rel_label}: mesh file size {st.st_size} bytes exceeds {WASM_MAX_MESH_BYTES} byte (4 MiB) limit"
            )
        if budget_state["total_bytes"] + st.st_size > WASM_MAX_TOTAL_BYTES:
            raise ValueError(f"scene pack exceeds {WASM_MAX_TOTAL_BYTES} byte (10 MiB) total limit")

        o_nofollow = getattr(os, "O_NOFOLLOW", 0)
        read_cap = min(WASM_MAX_MESH_BYTES, WASM_MAX_TOTAL_BYTES - budget_state["total_bytes"])
        fd = os.open(src_path, os.O_RDONLY | o_nofollow)
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                raise ValueError(f"{rel_label}: source mesh {src_path} is not a regular file")
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                data = fh.read(read_cap + 1)
        finally:
            if fd >= 0:
                os.close(fd)

        if len(data) > WASM_MAX_MESH_BYTES:
            raise ValueError(
                f"{rel_label}: mesh file size {len(data)} bytes exceeds {WASM_MAX_MESH_BYTES} byte (4 MiB) limit"
            )
        if budget_state["total_bytes"] + len(data) > WASM_MAX_TOTAL_BYTES:
            raise ValueError(f"scene pack exceeds {WASM_MAX_TOTAL_BYTES} byte (10 MiB) total limit")
        if dst_path.suffix.lower() == ".obj":
            assert_obj_no_mtllib(data, rel_label)
        dst_path.write_bytes(data)
        budget_state["mesh_count"] = next_count
        budget_state["total_bytes"] += len(data)
        return

    shutil.copy2(src_path, dst_path)


def _stage_asset(
    asset_id: str,
    asset_library_dir: Path,
    meshes_dir: Path,
    asset_elem: ET.Element,
    staged: dict[str, AssetMeta],
    *,
    wasm_compat: bool = False,
    budget_state: dict[str, int] | None = None,
) -> AssetMeta:
    if asset_id in staged:
        return staged[asset_id]

    if budget_state is None:
        budget_state = {"mesh_count": 0, "total_bytes": 0}

    asset_dir = _resolve_within(asset_library_dir, asset_id)
    manifest_path = asset_dir / "asset.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Asset manifest not found: {manifest_path}")
    meta = AssetMeta.load_json(manifest_path)

    meshes_dir.mkdir(parents=True, exist_ok=True)
    vis_src = _resolve_within(asset_dir, meta.visual_mesh)
    vis_rel = f"meshes/{asset_id}_visual.obj"
    vis_dst = meshes_dir / f"{asset_id}_visual.obj"
    _stage_mesh_file(vis_src, vis_dst, vis_rel, wasm_compat=wasm_compat, budget_state=budget_state)
    ET.SubElement(asset_elem, "mesh", {"name": f"{asset_id}_visual", "file": vis_rel})

    if not wasm_compat:
        if meta.material_file:
            mat_src = _resolve_within(asset_dir, meta.material_file)
            if not mat_src.exists():
                raise FileNotFoundError(f"Material file not found: {mat_src}")
            if not stat.S_ISREG(mat_src.lstat().st_mode):
                raise ValueError(f"Material file {mat_src} is not a regular file")
            mat_dst = _resolve_within(meshes_dir, meta.material_file)
            mat_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mat_src, mat_dst)

        if meta.texture_file:
            tex_src = _resolve_within(asset_dir, meta.texture_file)
            if not tex_src.exists():
                raise FileNotFoundError(f"Texture file not found: {tex_src}")
            if not stat.S_ISREG(tex_src.lstat().st_mode):
                raise ValueError(f"Texture file {tex_src} is not a regular file")
            tex_dst = _resolve_within(meshes_dir, meta.texture_file)
            tex_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tex_src, tex_dst)

    for idx, col_rel in enumerate(meta.collision_meshes):
        col_src = _resolve_within(asset_dir, col_rel)
        dst_name = f"{asset_id}_hull_{idx:02d}.obj"
        col_dst = meshes_dir / dst_name
        _stage_mesh_file(
            col_src,
            col_dst,
            f"meshes/{dst_name}",
            wasm_compat=wasm_compat,
            budget_state=budget_state,
        )
        ET.SubElement(asset_elem, "mesh", {"name": f"{asset_id}_hull_{idx:02d}", "file": f"meshes/{dst_name}"})

    staged[asset_id] = meta
    return meta


def _register_geom_name(seen: set[str], name: str) -> None:
    if name in seen:
        raise ValueError(f"Duplicate compiled geom name {name!r}")
    seen.add(name)


def _emit_object_body(
    worldbody: ET.Element,
    obj: SceneObjectSpec,
    *,
    asset_meta: AssetMeta | None = None,
    seen_geom_names: set[str] | None = None,
) -> list[float]:
    if seen_geom_names is None:
        seen_geom_names = set()
    x, y, z, r_rad, p_rad, y_rad = obj.pose
    euler_deg = [math.degrees(r_rad), math.degrees(p_rad), math.degrees(y_rad)]
    lx, ly, lz = obj.size_m

    composite_props: tuple[list[float], np.ndarray, np.ndarray, float] | None = None
    if obj.kind == "asset":
        assert asset_meta is not None
        body_z = z if obj.pose_anchor == "bottom" else z - 0.5 * asset_meta.size_m[2]
    elif obj.kind == "composite":
        composite_props = _compute_composite_properties(obj)
        _masses, _c_total, _i_total, mid_z = composite_props
        body_z = z if obj.pose_anchor == "bottom" else z - mid_z
    else:
        body_z = z + 0.5 * lz if obj.pose_anchor == "bottom" else z

    body_pos = [x, y, body_z]
    body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": obj.id,
            "pos": _fmt_floats(body_pos),
            "euler": _fmt_floats(euler_deg),
        },
    )

    if obj.kind == "composite":
        assert composite_props is not None
        _masses, c_total, i_total, _mid_z = composite_props
        if not obj.fixed:
            ET.SubElement(body, "freejoint", {"name": f"{obj.id}_joint"})
            fullinertia = [
                float(i_total[0, 0]),
                float(i_total[1, 1]),
                float(i_total[2, 2]),
                float(i_total[0, 1]),
                float(i_total[0, 2]),
                float(i_total[1, 2]),
            ]
            fullinertia_strs = [f"{v:.17g}" for v in fullinertia]
            ixx, iyy, izz, ixy, ixz, iyz = (float(s) for s in fullinertia_strs)
            i_formatted = np.array(
                [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
                dtype=np.float64,
            )
            eigvals_fmt = np.linalg.eigvalsh(i_formatted)
            if not np.all(np.isfinite(eigvals_fmt)) or float(eigvals_fmt.min()) < 1e-7:
                raise ValueError(
                    f"Composite object {obj.id!r} formatted fullinertia is not symmetric positive-definite "
                    f"(min eigenvalue={float(eigvals_fmt.min()):.3e} < 1e-7)"
                )
            ET.SubElement(
                body,
                "inertial",
                {
                    "pos": _fmt_floats(c_total.tolist()),
                    "mass": f"{obj.mass_kg:.8g}",
                    "fullinertia": " ".join(fullinertia_strs),
                },
            )
        for part in obj.parts:
            geom_name = f"{obj.id}_{part.name}"
            _register_geom_name(seen_geom_names, geom_name)
            plx, ply, plz = part.size_m
            part_size = (
                [0.5 * plx, 0.5 * ply, 0.5 * plz]
                if part.shape == "box"
                else [0.25 * (plx + ply), 0.5 * plz]
            )
            part_euler_deg = [math.degrees(a) for a in part.euler_rad]
            part_rgba = part.rgba if part.rgba is not None else obj.rgba
            ET.SubElement(
                body,
                "geom",
                {
                    "name": geom_name,
                    "type": part.shape,
                    "pos": _fmt_floats(part.pos),
                    "euler": _fmt_floats(part_euler_deg),
                    "size": _fmt_floats(part_size),
                    "rgba": _fmt_floats(part_rgba),
                    "friction": _fmt_floats(obj.friction),
                    "condim": "4",
                },
            )
        return body_pos

    if obj.kind == "asset":
        assert asset_meta is not None
        mass = obj.mass_kg if obj.mass_kg > 0 else asset_meta.mass_kg
        scale_ratio = mass / asset_meta.mass_kg if asset_meta.mass_kg > 0 else 1.0
        diag = [v * scale_ratio for v in asset_meta.inertia_diag]
        if not _valid_diag_inertia(diag):
            diag = _box_diag_inertia(mass, *asset_meta.size_m)
        com = list(asset_meta.com_m)
        if not obj.fixed:
            ET.SubElement(body, "freejoint", {"name": f"{obj.id}_joint"})
            ET.SubElement(
                body,
                "inertial",
                {
                    "pos": _fmt_floats(com),
                    "mass": f"{mass:.8g}",
                    "diaginertia": _fmt_floats(diag),
                },
            )
        is_default_rgba = all(abs(a - b) <= 1e-6 for a, b in zip(obj.rgba, [0.7, 0.7, 0.7, 1.0]))
        visual_rgba = asset_meta.mean_rgba if (is_default_rgba and asset_meta.mean_rgba is not None) else obj.rgba
        vis_geom_name = f"{obj.id}_visual"
        _register_geom_name(seen_geom_names, vis_geom_name)
        ET.SubElement(
            body,
            "geom",
            {
                "name": vis_geom_name,
                "type": "mesh",
                "mesh": f"{asset_meta.id}_visual",
                "rgba": _fmt_floats(visual_rgba),
                "contype": "0",
                "conaffinity": "0",
                "group": "1",
            },
        )
        for idx in range(len(asset_meta.collision_meshes)):
            col_geom_name = f"{obj.id}_col_{idx:02d}"
            _register_geom_name(seen_geom_names, col_geom_name)
            ET.SubElement(
                body,
                "geom",
                {
                    "name": col_geom_name,
                    "type": "mesh",
                    "mesh": f"{asset_meta.id}_hull_{idx:02d}",
                    "rgba": _fmt_floats(obj.rgba),
                    "group": "3",
                    "friction": _fmt_floats(obj.friction),
                    "condim": "4",
                },
            )
        return body_pos

    if obj.kind == "box":
        diag = _box_diag_inertia(obj.mass_kg, lx, ly, lz)
        if not obj.fixed:
            ET.SubElement(body, "freejoint", {"name": f"{obj.id}_joint"})
            ET.SubElement(
                body,
                "inertial",
                {
                    "pos": "0 0 0",
                    "mass": f"{obj.mass_kg:.8g}",
                    "diaginertia": _fmt_floats(diag),
                },
            )
        _register_geom_name(seen_geom_names, obj.id)
        ET.SubElement(
            body,
            "geom",
            {
                "name": obj.id,
                "type": "box",
                "size": _fmt_floats([0.5 * lx, 0.5 * ly, 0.5 * lz]),
                "rgba": _fmt_floats(obj.rgba),
                "friction": _fmt_floats(obj.friction),
                "condim": "4",
            },
        )
        return body_pos

    if obj.kind == "cylinder":
        radius = 0.25 * (lx + ly)
        half_h = 0.5 * lz
        diag = _cylinder_diag_inertia(obj.mass_kg, radius, lz)
        if not obj.fixed:
            ET.SubElement(body, "freejoint", {"name": f"{obj.id}_joint"})
            ET.SubElement(
                body,
                "inertial",
                {
                    "pos": "0 0 0",
                    "mass": f"{obj.mass_kg:.8g}",
                    "diaginertia": _fmt_floats(diag),
                },
            )
        _register_geom_name(seen_geom_names, obj.id)
        ET.SubElement(
            body,
            "geom",
            {
                "name": obj.id,
                "type": "cylinder",
                "size": _fmt_floats([radius, half_h]),
                "rgba": _fmt_floats(obj.rgba),
                "friction": _fmt_floats(obj.friction),
                "condim": "4",
            },
        )
        return body_pos

    # kind == "bin": 5-box open-top container
    t = obj.wall_thickness_m
    hx, hy, hz = 0.5 * lx, 0.5 * ly, 0.5 * lz
    whz = 0.5 * (lz - t)
    wall_cz = 0.5 * t
    diag = _box_diag_inertia(obj.mass_kg, lx, ly, lz)
    if not obj.fixed:
        ET.SubElement(body, "freejoint", {"name": f"{obj.id}_joint"})
        ET.SubElement(
            body,
            "inertial",
            {
                "pos": "0 0 0",
                "mass": f"{obj.mass_kg:.8g}",
                "diaginertia": _fmt_floats(diag),
            },
        )
    bin_parts = [
        (f"{obj.id}_floor", [0.0, 0.0, -(hz - 0.5 * t)], [hx, hy, 0.5 * t]),
        (f"{obj.id}_wall_px", [hx - 0.5 * t, 0.0, wall_cz], [0.5 * t, hy, whz]),
        (f"{obj.id}_wall_nx", [-(hx - 0.5 * t), 0.0, wall_cz], [0.5 * t, hy, whz]),
        (f"{obj.id}_wall_py", [0.0, hy - 0.5 * t, wall_cz], [hx - t, 0.5 * t, whz]),
        (f"{obj.id}_wall_ny", [0.0, -(hy - 0.5 * t), wall_cz], [hx - t, 0.5 * t, whz]),
    ]
    for part_name, part_pos, part_size in bin_parts:
        _register_geom_name(seen_geom_names, part_name)
        ET.SubElement(
            body,
            "geom",
            {
                "name": part_name,
                "type": "box",
                "pos": _fmt_floats(part_pos),
                "size": _fmt_floats(part_size),
                "rgba": _fmt_floats(obj.rgba),
                "friction": _fmt_floats(obj.friction),
                "condim": "4",
            },
        )
    return body_pos


def _collect_obj_mtl_sidecars(
    obj_path: Path,
    *,
    out_resolved: Path,
    meshes_resolved: Path,
) -> set[str]:
    """Collect relative POSIX paths (under ``out_resolved``) of ``mtllib`` and texture sidecars."""
    if not obj_path.exists():
        return set()
    obj_st = obj_path.lstat()
    if stat.S_ISLNK(obj_st.st_mode) or not stat.S_ISREG(obj_st.st_mode):
        return set()

    sidecars: set[str] = set()
    mtl_paths: list[Path] = []
    with obj_path.open("rb") as fh:
        raw_obj = fh.read(64 * 1024 * 1024)
    obj_text = raw_obj.decode("utf-8", errors="replace")

    acc = ""
    for raw_ln in obj_text.splitlines():
        stripped = raw_ln.rstrip()
        if stripped.endswith("\\"):
            acc += stripped[:-1] + " "
            continue
        logical = (acc + stripped).strip()
        acc = ""
        code = logical.split("#", 1)[0].strip()
        if not code:
            continue
        parts = code.split()
        if parts[0].lower() == "mtllib" and len(parts) >= 2:
            rest = code[len(parts[0]) :].strip()
            candidates = [rest] if (obj_path.parent / rest).exists() else parts[1:]
            for mtl_ref in candidates:
                mtl_cand = (obj_path.parent / mtl_ref).resolve()
                if _is_within_root(mtl_cand, meshes_resolved):
                    sidecars.add(mtl_cand.relative_to(out_resolved).as_posix())
                    mtl_paths.append(mtl_cand)

    for mtl_path in mtl_paths:
        if not mtl_path.exists():
            continue
        mtl_st = mtl_path.lstat()
        if stat.S_ISLNK(mtl_st.st_mode) or not stat.S_ISREG(mtl_st.st_mode):
            continue
        with mtl_path.open("rb") as fh:
            raw_mtl = fh.read(4 * 1024 * 1024)
        mtl_text = raw_mtl.decode("utf-8", errors="replace")
        for raw_ln in mtl_text.splitlines():
            code = raw_ln.split("#", 1)[0].strip()
            if not code:
                continue
            parts = code.split()
            kw = parts[0].lower()
            if len(parts) >= 2 and (kw.startswith("map_") or kw in {"bump", "disp", "decal", "refl", "norm"}):
                tex_ref = parts[-1]
                if tex_ref.startswith("-"):
                    continue
                tex_cand = (mtl_path.parent / tex_ref).resolve()
                if _is_within_root(tex_cand, meshes_resolved):
                    sidecars.add(tex_cand.relative_to(out_resolved).as_posix())

    return sidecars


def _collect_managed_mesh_rels(out_raw: Path) -> set[str]:
    """Collect relative paths under ``meshes/`` referenced by existing ``world.xml`` and OBJ/MTL sidecars."""
    world_xml_path = out_raw / "world.xml"
    if not world_xml_path.exists():
        return set()
    w_st = world_xml_path.lstat()
    if stat.S_ISLNK(w_st.st_mode) or not stat.S_ISREG(w_st.st_mode):
        return set()

    out_resolved = out_raw.resolve()
    meshes_resolved = out_resolved / "meshes"
    root = validate_xml_safe(
        _read_xml_bounded(world_xml_path),
        source_name="world.xml",
        base_dir=out_resolved,
    )
    mesh_anchor, tex_anchor = _resolve_compiler_dirs(
        root,
        base_dir=out_resolved,
        allowed_roots=[out_resolved],
        source_name="world.xml",
    )

    managed_rels: set[str] = set()
    referenced_objs: list[Path] = []
    for elem in root.iter():
        tag = _local_xml_name(elem.tag) if isinstance(elem.tag, str) else ""
        if tag == "mesh":
            for attr, val in elem.attrib.items():
                if _local_xml_name(attr) == "file":
                    resolved = _resolve_xml_path(
                        val,
                        rel_anchor=mesh_anchor,
                        base_dir=out_resolved,
                        allowed_roots=[out_resolved],
                        source_name="world.xml",
                        label=f"<mesh {attr}>",
                    )
                    if resolved is not None and _is_within_root(resolved, meshes_resolved):
                        managed_rels.add(resolved.relative_to(out_resolved).as_posix())
                        if resolved.suffix.lower() == ".obj":
                            referenced_objs.append(resolved)
        elif tag == "texture":
            for attr, val in elem.attrib.items():
                attr_l = _local_xml_name(attr)
                if attr_l == "file" or attr_l.startswith("file"):
                    resolved = _resolve_xml_path(
                        val,
                        rel_anchor=tex_anchor,
                        base_dir=out_resolved,
                        allowed_roots=[out_resolved],
                        source_name="world.xml",
                        label=f"<texture {attr}>",
                    )
                    if resolved is not None and _is_within_root(resolved, meshes_resolved):
                        managed_rels.add(resolved.relative_to(out_resolved).as_posix())

    for obj_path in referenced_objs:
        managed_rels.update(
            _collect_obj_mtl_sidecars(obj_path, out_resolved=out_resolved, meshes_resolved=meshes_resolved)
        )
    return managed_rels


def _verify_existing_pack_dir_managed(out_raw: Path) -> None:
    """Verify every existing entry in ``out_raw`` is a compiler-managed scene pack file."""
    has_meshes_dir = False
    for entry in out_raw.iterdir():
        st = entry.lstat()
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"output_dir {out_raw} contains symlink {entry.name!r}")
        if entry.name in _MANAGED_PACK_FILES:
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"output_dir {out_raw} entry {entry.name!r} is not a regular file")
        elif entry.name == "meshes":
            if not stat.S_ISDIR(st.st_mode):
                raise ValueError(f"output_dir {out_raw} entry 'meshes' is not a directory")
            has_meshes_dir = True
        else:
            raise ValueError(f"output_dir {out_raw} contains unmanaged entry {entry.name!r}")

    if has_meshes_dir:
        managed_mesh_rels = _collect_managed_mesh_rels(out_raw)

        def _walk_meshes(cur: Path) -> bool:
            has_managed = False
            for sub in sorted(cur.iterdir(), key=lambda p: p.name):
                sub_st = sub.lstat()
                sub_rel = sub.relative_to(out_raw).as_posix()
                if stat.S_ISLNK(sub_st.st_mode):
                    raise ValueError(f"output_dir {out_raw} contains unmanaged entry {sub_rel!r}")
                if stat.S_ISDIR(sub_st.st_mode):
                    if not _walk_meshes(sub):
                        raise ValueError(f"output_dir {out_raw} contains unmanaged entry {sub_rel!r}")
                    has_managed = True
                elif stat.S_ISREG(sub_st.st_mode):
                    if sub_rel not in managed_mesh_rels:
                        raise ValueError(f"output_dir {out_raw} contains unmanaged entry {sub_rel!r}")
                    has_managed = True
                else:
                    raise ValueError(f"output_dir {out_raw} contains unmanaged entry {sub_rel!r}")
            return has_managed

        _walk_meshes(out_raw / "meshes")


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Atomically write ``src`` bytes into ``dst`` via same-dir temp file + ``os.replace``."""
    data = src.read_bytes()
    tmp_path = dst.parent / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(data)
        os.replace(tmp_path, dst)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def compile_mujoco_scene_pack(
    spec: SceneSpec,
    output_dir: str | Path,
    *,
    asset_library_dir: str | Path | None = None,
    wasm_compat: bool = False,
    pre_publish_validator: Callable[[Path], Any] | None = None,
) -> Path:
    """Compile a ``SceneSpec`` into a ``rebot_companion.scenes``-compatible pack directory."""
    out_raw = Path(os.path.abspath(Path(output_dir).expanduser()))
    if out_raw == out_raw.parent:
        raise ValueError(f"Invalid output_dir {out_raw}")
    if out_raw.is_symlink() or (out_raw.exists() and not out_raw.is_dir()):
        raise ValueError(f"output_dir {out_raw} is a symlink or exists and is not a directory")
    was_existing = out_raw.exists()
    if was_existing:
        _verify_existing_pack_dir_managed(out_raw)
    out_raw.parent.mkdir(parents=True, exist_ok=True)

    asset_lib = Path(asset_library_dir).expanduser().resolve() if asset_library_dir is not None else None
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out_raw.name}_stage_", dir=str(out_raw.parent)))

    try:
        meshes_dir = stage_dir / "meshes"

        root = ET.Element("mujoco", {"model": f"{spec.id}_world"})
        asset_elem = ET.Element("asset")
        worldbody = ET.Element("worldbody")

        staged_assets: dict[str, AssetMeta] = {}
        budget_state: dict[str, int] = {"mesh_count": 0, "total_bytes": 0}
        manifest_objects: list[dict[str, Any]] = []
        seen_geom_names: set[str] = set()

        for obj in spec.objects:
            asset_meta: AssetMeta | None = None
            if obj.kind == "asset":
                if asset_lib is None:
                    raise ValueError(
                        f"Object {obj.id!r} requires asset_library_dir to resolve asset {obj.asset_id!r}"
                    )
                assert obj.asset_id is not None
                asset_meta = _stage_asset(
                    obj.asset_id,
                    asset_lib,
                    meshes_dir,
                    asset_elem,
                    staged_assets,
                    wasm_compat=wasm_compat,
                    budget_state=budget_state,
                )

            body_pos = _emit_object_body(
                worldbody,
                obj,
                asset_meta=asset_meta,
                seen_geom_names=seen_geom_names,
            )
            if obj.kind in ("box", "cylinder"):
                geom_name = obj.id
            elif obj.kind == "bin":
                geom_name = f"{obj.id}_floor"
            elif obj.kind == "composite":
                geom_name = f"{obj.id}_{obj.parts[0].name}"
            else:
                geom_name = f"{obj.id}_visual"
            obj_entry: dict[str, Any] = {
                "name": obj.id,
                "body": obj.id,
                "geom": geom_name,
                "class_name": obj.semantic_label or obj.name or obj.id,
                "default_pos": body_pos,
            }
            if not obj.fixed:
                obj_entry["jitter_xy"] = float(obj.randomize.get("jitter_xy", 0.02))
            manifest_objects.append(obj_entry)

        if len(asset_elem) > 0:
            root.append(asset_elem)
        root.append(worldbody)

        world_xml_path = stage_dir / "world.xml"
        world_xml_path.write_text(_indent_xml(root), encoding="utf-8")

        robots = [r.model for r in spec.robots] if spec.robots else ["b601dm"]
        default_tool = spec.robots[0].tool if spec.robots else "default"
        recommended_tools = list(dict.fromkeys([r.tool for r in spec.robots] or ["default"]))

        scene_manifest: dict[str, Any] = {
            "id": spec.id,
            "name": spec.name,
            "version": spec.version if "." in spec.version and spec.version.count(".") == 2 else f"{spec.version}.0",
            "description": spec.description or f"Real2Sim compiled scene {spec.id}",
            "world_xml": "world.xml",
            "robots": robots,
            "default_tool": default_tool,
            "recommended_tools": recommended_tools,
            "objects": manifest_objects,
            "zones": {},
            "io": [],
            "task_stages": [],
            "poses": dict(spec.poses),
            "keepout_boxes": list(spec.keepout_boxes),
            "training": {},
            "assets": [],
        }
        (stage_dir / "scene.json").write_text(json.dumps(scene_manifest, indent=2) + "\n", encoding="utf-8")
        spec.save_json(stage_dir / "scene_spec.json")

        if wasm_compat:
            _validate_wasm_pack_dir(stage_dir)
        if pre_publish_validator is not None:
            pre_publish_validator(stage_dir)

        if not was_existing:
            cur_umask = os.umask(0o022)
            os.umask(cur_umask)
            os.chmod(stage_dir, 0o755 & ~cur_umask)
            os.replace(stage_dir, out_raw)
            return out_raw

        new_mesh_rels: set[str] = set()
        out_meshes = out_raw / "meshes"
        if meshes_dir.is_dir():
            out_meshes.mkdir(exist_ok=True)
            for src_mesh in sorted(meshes_dir.rglob("*")):
                if src_mesh.is_file() and not src_mesh.is_symlink():
                    rel = src_mesh.relative_to(meshes_dir)
                    dst_mesh = out_meshes / rel
                    dst_mesh.parent.mkdir(parents=True, exist_ok=True)
                    _atomic_copy_file(src_mesh, dst_mesh)
                    new_mesh_rels.add(rel.as_posix())

        _atomic_copy_file(stage_dir / "scene_spec.json", out_raw / "scene_spec.json")
        _atomic_copy_file(stage_dir / "world.xml", out_raw / "world.xml")
        _atomic_copy_file(stage_dir / "scene.json", out_raw / "scene.json")

        if out_meshes.is_dir():
            for dirpath, dirnames, filenames in os.walk(out_meshes, topdown=False, followlinks=False):
                dp = Path(dirpath)
                for fname in filenames:
                    fpath = dp / fname
                    if fpath.relative_to(out_meshes).as_posix() not in new_mesh_rels:
                        fpath.unlink()
                for dname in dirnames:
                    dpath = dp / dname
                    if dpath.is_dir() and not dpath.is_symlink() and not any(dpath.iterdir()):
                        dpath.rmdir()
            if not new_mesh_rels and not any(out_meshes.iterdir()):
                out_meshes.rmdir()

        return out_raw
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def _camera_xyaxes(cam_pos: list[float], target_pos: list[float]) -> str:
    eye = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target_pos, dtype=np.float64)
    forward = tgt - eye
    norm = float(np.linalg.norm(forward))
    if norm < 1e-6:
        return "1 0 0 0 1 0"
    z_axis = -forward / norm  # camera looks down -Z
    up_hint = np.array([1.0, 0.0, 0.0]) if abs(z_axis[2]) > 0.95 else np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(up_hint, z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    return _fmt_floats(
        [
            float(x_axis[0]),
            float(x_axis[1]),
            float(x_axis[2]),
            float(y_axis[0]),
            float(y_axis[1]),
            float(y_axis[2]),
        ]
    )


def _rewrite_asset_paths_to_abs(
    src_root: ET.Element,
    *,
    base_dir: Path,
    allowed_roots: Sequence[Path] | None,
    source_name: str,
) -> set[Path]:
    """Resolve `<mesh>` and `<texture>` file attributes to canonical abs paths and strip compiler dir attrs."""
    mesh_anchor, tex_anchor = _resolve_compiler_dirs(
        src_root,
        base_dir=base_dir,
        allowed_roots=allowed_roots,
        source_name=source_name,
    )
    for comp in src_root.iter("compiler"):
        for attr in list(comp.attrib):
            if _local_xml_name(attr) in COMPILER_DIR_ATTRS:
                comp.attrib.pop(attr, None)

    resolved_paths: set[Path] = set()
    for asset_elem in src_root.findall("asset"):
        for child in asset_elem:
            tag = _local_xml_name(child.tag) if isinstance(child.tag, str) else ""
            if tag not in ("mesh", "texture"):
                continue
            anchor = mesh_anchor if tag == "mesh" else tex_anchor
            for attr in list(child.attrib):
                attr_l = _local_xml_name(attr)
                if attr_l == "file" or attr_l.startswith("file"):
                    val = child.get(attr)
                    if val is not None:
                        resolved = _resolve_xml_path(
                            val,
                            rel_anchor=anchor,
                            base_dir=base_dir,
                            allowed_roots=allowed_roots,
                            source_name=source_name,
                            label=f"<{tag} {attr}>",
                        )
                        if resolved is not None:
                            child.set(attr, str(resolved))
                            resolved_paths.add(resolved)
    return resolved_paths


def _validate_extra_camera(cam: dict[str, Any]) -> dict[str, str]:
    if not isinstance(cam, dict):
        raise ValueError("Each extra_camera entry must be a dict")
    name = cam.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"extra_camera requires a non-empty string 'name', got {name!r}")
    pos = cam.get("pos")
    xyaxes = cam.get("xyaxes")
    if not isinstance(pos, Sequence) or isinstance(pos, (str, bytes)) or len(pos) != 3:
        raise ValueError(f"extra_camera {name!r} 'pos' must be a 3-element sequence")
    if not isinstance(xyaxes, Sequence) or isinstance(xyaxes, (str, bytes)) or len(xyaxes) != 6:
        raise ValueError(f"extra_camera {name!r} 'xyaxes' must be a 6-element sequence")
    pos_vals = [float(v) for v in pos]
    xy_vals = [float(v) for v in xyaxes]
    if not all(math.isfinite(v) for v in pos_vals + xy_vals):
        raise ValueError(f"extra_camera {name!r} has non-finite pose values")
    attrs = {
        "name": name.strip(),
        "pos": _fmt_floats(pos_vals),
        "xyaxes": _fmt_floats(xy_vals),
        "projection": "perspective",
    }
    fovy = cam.get("fovy")
    if fovy is not None:
        if isinstance(fovy, bool):
            raise ValueError(f"extra_camera {name!r} fovy must be numeric, not bool")
        fovy_f = float(fovy)
        if not math.isfinite(fovy_f) or fovy_f <= 0.0 or fovy_f >= 180.0:
            raise ValueError(f"extra_camera {name!r} fovy must be in (0, 180), got {fovy!r}")
        attrs["fovy"] = f"{fovy_f:.6g}"
    return attrs


def _build_standalone_scene_xml_and_assets(
    pack_dir: str | Path,
    table_z: float = 0.0,
    *,
    extra_cameras: Sequence[dict[str, Any]] | None = None,
    allowed_roots: Sequence[Path] | None = None,
) -> tuple[str, set[Path]]:
    pack = Path(pack_dir).expanduser().resolve()
    if allowed_roots is not None:
        _ensure_within_roots(
            pack,
            base_dir=None,
            allowed_roots=allowed_roots,
            source_name="pack_dir",
            label="pack_dir",
        )
    world_path = _resolve_within(pack, "world.xml")
    if not world_path.is_file():
        raise FileNotFoundError(f"world.xml not found in {pack}")

    src_root = validate_xml_safe(
        _read_xml_bounded(world_path),
        source_name=world_path.name,
        base_dir=pack,
        allowed_roots=allowed_roots,
    )
    asset_paths = _rewrite_asset_paths_to_abs(
        src_root,
        base_dir=pack,
        allowed_roots=allowed_roots,
        source_name=world_path.name,
    )
    if not src_root.get("model"):
        src_root.set("model", f"{pack.name}_verify")

    comp = src_root.find("compiler")
    if comp is None:
        comp = ET.Element("compiler", {"angle": "degree"})
        src_root.insert(0, comp)
    elif comp.get("angle") is None:
        comp.set("angle", "degree")

    opt = src_root.find("option")
    if opt is None:
        opt = ET.Element("option", {"gravity": "0 0 -9.81", "timestep": "0.002"})
        src_root.insert(1, opt)
    else:
        opt.set("gravity", "0 0 -9.81")
        opt.set("timestep", "0.002")

    wb = src_root.find("worldbody")
    assert wb is not None  # Guaranteed by validate_xml_safe
    wb_childclass = wb.attrib.pop("childclass", None)
    if wb_childclass is not None:
        for child in wb:
            ctag = _local_xml_name(child.tag) if isinstance(child.tag, str) else ""
            if ctag == "body" and child.get("childclass") is None:
                child.set("childclass", wb_childclass)
            elif ctag in ("geom", "joint", "site", "camera", "light") and child.get("class") is None:
                child.set("class", wb_childclass)

    target = [0.25, 0.0, float(table_z) + 0.04]
    top_pos = [0.25, 0.0, float(table_z) + 0.85]
    oblique_pos = [-0.15, -0.45, float(table_z) + 0.45]
    injected: list[ET.Element] = [
        ET.Element(
            "light",
            {"pos": "0.25 0.0 1.5", "dir": "0 0 -1", "diffuse": "0.9 0.9 0.9", "specular": "0.2 0.2 0.2"},
        ),
        ET.Element(
            "camera",
            {
                "name": "top",
                "pos": _fmt_floats(top_pos),
                "xyaxes": _camera_xyaxes(top_pos, target),
                "projection": "perspective",
            },
        ),
        ET.Element(
            "camera",
            {
                "name": "oblique",
                "pos": _fmt_floats(oblique_pos),
                "xyaxes": _camera_xyaxes(oblique_pos, target),
                "projection": "perspective",
            },
        ),
    ]
    if extra_cameras:
        seen_cam_names = {"top", "oblique"}
        for cam in extra_cameras:
            attrs = _validate_extra_camera(cam)
            if attrs["name"] in seen_cam_names:
                raise ValueError(f"Duplicate camera name {attrs['name']!r}")
            seen_cam_names.add(attrs["name"])
            injected.append(ET.Element("camera", attrs))

    injected.append(
        ET.Element(
            "geom",
            {
                "name": "verify_table",
                "type": "plane",
                "pos": _fmt_floats([0.0, 0.0, float(table_z)]),
                "size": "1.5 1.5 0.05",
                "rgba": "0.82 0.84 0.86 1",
                "friction": "1.0 0.01 0.001",
                "contype": "1",
                "conaffinity": "1",
                "group": "0",
            },
        )
    )
    for idx, elem in enumerate(injected):
        wb.insert(idx, elem)

    return _indent_xml(src_root), asset_paths


MAX_SCENE_SPEC_JSON_BYTES = 4 * 1024 * 1024


def pack_robot_base_to_world(pack_dir: str | Path) -> np.ndarray:
    """``T_base_to_world`` of the first robot in ``<pack>/scene_spec.json`` (mount and rail position).

    Returns identity when the pack has no ``scene_spec.json`` or no robot.
    """
    spec_path = Path(pack_dir).expanduser() / "scene_spec.json"
    if not spec_path.exists():
        return np.eye(4, dtype=np.float64)
    if spec_path.is_symlink() or not spec_path.is_file():
        raise ValueError(f"scene_spec.json must be a regular file: {spec_path}")
    with spec_path.open("rb") as fh:
        raw = fh.read(MAX_SCENE_SPEC_JSON_BYTES + 1)
    if len(raw) > MAX_SCENE_SPEC_JSON_BYTES:
        raise ValueError(f"{spec_path}: size exceeds {MAX_SCENE_SPEC_JSON_BYTES} bytes")
    spec = SceneSpec.from_dict(json.loads(raw.decode("utf-8")))
    if not spec.robots:
        return np.eye(4, dtype=np.float64)
    return spec.robots[0].mount.base_to_world_matrix()


def build_attached_verify_spec(
    pack_dir: str | Path,
    table_z: float = 0.0,
    *,
    extra_cameras: Sequence[dict[str, Any]] | None = None,
    robot_xml: str | Path,
    allowed_roots: Sequence[Path] | None = None,
    robot_base_to_world: Any | None = None,
) -> tuple[Any, set[Path]]:
    """Build a MuJoCo ``MjSpec`` with ``robot_xml`` attached via native ``MjSpec.attach``.

    The robot is attached at ``robot_base_to_world`` (4x4 SE(3)); when it is None, at the mount and rail
    position recorded for the first robot in the pack's ``scene_spec.json`` (identity without one).
    """
    import mujoco

    t_b2w = validate_se3_matrix(
        pack_robot_base_to_world(pack_dir) if robot_base_to_world is None else robot_base_to_world,
        "robot_base_to_world",
    )

    scene_xml, asset_paths = _build_standalone_scene_xml_and_assets(
        pack_dir,
        table_z=table_z,
        extra_cameras=extra_cameras,
        allowed_roots=allowed_roots,
    )

    robot_path = Path(robot_xml).expanduser().resolve()
    if allowed_roots is not None:
        _ensure_within_roots(
            robot_path,
            base_dir=None,
            allowed_roots=allowed_roots,
            source_name=robot_path.name,
            label="robot_xml",
        )
    if not robot_path.is_file():
        raise FileNotFoundError(f"robot_xml not found: {robot_path}")

    robot_root = validate_xml_safe(
        _read_xml_bounded(robot_path),
        source_name=robot_path.name,
        base_dir=robot_path.parent,
        allowed_roots=allowed_roots,
        forbid_settotalmass=True,
    )
    asset_paths.update(
        _rewrite_asset_paths_to_abs(
            robot_root,
            base_dir=robot_path.parent,
            allowed_roots=allowed_roots,
            source_name=robot_path.name,
        )
    )
    robot_wb = robot_root.find("worldbody")
    if robot_wb is not None:
        for child in list(robot_wb):
            if _local_xml_name(child.tag) == "body" and child.get("name") == "cube":
                robot_wb.remove(child)

    base_spec = mujoco.MjSpec.from_string(scene_xml)
    if any((g.name or "").startswith("__robot_") for g in base_spec.geoms):
        raise ValueError("world.xml geom names cannot use reserved prefix '__robot_'")

    robot_spec = mujoco.MjSpec.from_string(_indent_xml(robot_root))
    existing_names = {g.name for g in robot_spec.geoms if g.name}
    anon_idx = 0
    for geom in robot_spec.geoms:
        if not geom.name:
            while f"anon_geom_{anon_idx}" in existing_names:
                anon_idx += 1
            geom.name = f"anon_geom_{anon_idx}"
            existing_names.add(geom.name)
            anon_idx += 1

    attach_frame = base_spec.worldbody.add_frame()
    attach_frame.pos = [float(v) for v in t_b2w[:3, 3]]
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(t_b2w[:3, :3], dtype=np.float64).reshape(9))
    attach_frame.quat = [float(v) for v in quat]
    base_spec.attach(robot_spec, prefix="__robot_", frame=attach_frame)
    return base_spec, asset_paths


def build_standalone_verify_xml(
    pack_dir: str | Path,
    table_z: float = 0.0,
    *,
    extra_cameras: Sequence[dict[str, Any]] | None = None,
    robot_xml: str | Path | None = None,
    allowed_roots: Sequence[Path] | None = None,
    robot_base_to_world: Any | None = None,
) -> str:
    """Build a self-contained MJCF XML string for physics verification and rendering."""
    if robot_xml is None:
        xml_str, _ = _build_standalone_scene_xml_and_assets(
            pack_dir,
            table_z=table_z,
            extra_cameras=extra_cameras,
            allowed_roots=allowed_roots,
        )
        return xml_str
    base_spec, _ = build_attached_verify_spec(
        pack_dir,
        table_z=table_z,
        extra_cameras=extra_cameras,
        robot_xml=robot_xml,
        allowed_roots=allowed_roots,
        robot_base_to_world=robot_base_to_world,
    )
    return str(base_spec.to_xml())
