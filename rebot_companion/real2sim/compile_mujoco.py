"""Compile ``SceneSpec`` into a MuJoCo scene pack and standalone verification XML."""

from __future__ import annotations

import json
import math
import shutil
import xml.etree.ElementTree as ET
import xml.parsers.expat as expat_mod
from collections.abc import Sequence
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
    }
)
ALLOWED_ASSET_ELEMENTS = frozenset({"mesh", "texture", "material"})
TEXTURE_FILE_ATTRS = ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")
COMPILER_DIR_ATTRS = ("assetdir", "meshdir", "texturedir")
DEFAULT_MAX_XML_BYTES = 512 * 1024


def _fmt_floats(vals: list[float]) -> str:
    return " ".join(f"{float(v):.6g}" for v in vals)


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


def _indent_xml(elem: ET.Element) -> str:
    ET.indent(elem, space="  ")
    return ET.tostring(elem, encoding="unicode") + "\n"


def _stage_asset(
    asset_id: str,
    asset_library_dir: Path,
    meshes_dir: Path,
    asset_elem: ET.Element,
    staged: dict[str, AssetMeta],
) -> AssetMeta:
    if asset_id in staged:
        return staged[asset_id]

    asset_dir = _resolve_within(asset_library_dir, asset_id)
    manifest_path = asset_dir / "asset.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Asset manifest not found: {manifest_path}")
    meta = AssetMeta.load_json(manifest_path)

    meshes_dir.mkdir(parents=True, exist_ok=True)
    vis_src = _resolve_within(asset_dir, meta.visual_mesh)
    if not vis_src.is_file():
        raise FileNotFoundError(f"Visual mesh not found: {vis_src}")
    vis_rel = f"meshes/{asset_id}_visual.obj"
    shutil.copy2(vis_src, meshes_dir / f"{asset_id}_visual.obj")
    ET.SubElement(asset_elem, "mesh", {"name": f"{asset_id}_visual", "file": vis_rel})

    if meta.material_file:
        mat_src = _resolve_within(asset_dir, meta.material_file)
        if not mat_src.is_file():
            raise FileNotFoundError(f"Material file not found: {mat_src}")
        mat_dst = _resolve_within(meshes_dir, meta.material_file)
        mat_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mat_src, mat_dst)

    if meta.texture_file:
        tex_src = _resolve_within(asset_dir, meta.texture_file)
        if not tex_src.is_file():
            raise FileNotFoundError(f"Texture file not found: {tex_src}")
        tex_dst = _resolve_within(meshes_dir, meta.texture_file)
        tex_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tex_src, tex_dst)

    for idx, col_rel in enumerate(meta.collision_meshes):
        col_src = _resolve_within(asset_dir, col_rel)
        if not col_src.is_file():
            raise FileNotFoundError(f"Collision mesh not found: {col_src}")
        dst_name = f"{asset_id}_hull_{idx:02d}.obj"
        shutil.copy2(col_src, meshes_dir / dst_name)
        ET.SubElement(asset_elem, "mesh", {"name": f"{asset_id}_hull_{idx:02d}", "file": f"meshes/{dst_name}"})

    staged[asset_id] = meta
    return meta


def _emit_object_body(
    worldbody: ET.Element,
    obj: SceneObjectSpec,
    *,
    asset_meta: AssetMeta | None = None,
) -> list[float]:
    x, y, z, r_rad, p_rad, y_rad = obj.pose
    euler_deg = [math.degrees(r_rad), math.degrees(p_rad), math.degrees(y_rad)]
    lx, ly, lz = obj.size_m

    if obj.kind == "asset":
        assert asset_meta is not None
        body_z = z if obj.pose_anchor == "bottom" else z - 0.5 * asset_meta.size_m[2]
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
                    "mass": f"{mass:.6g}",
                    "diaginertia": _fmt_floats(diag),
                },
            )
        is_default_rgba = all(abs(a - b) <= 1e-6 for a, b in zip(obj.rgba, [0.7, 0.7, 0.7, 1.0]))
        visual_rgba = asset_meta.mean_rgba if (is_default_rgba and asset_meta.mean_rgba is not None) else obj.rgba
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"{obj.id}_visual",
                "type": "mesh",
                "mesh": f"{asset_meta.id}_visual",
                "rgba": _fmt_floats(visual_rgba),
                "contype": "0",
                "conaffinity": "0",
                "group": "1",
            },
        )
        for idx in range(len(asset_meta.collision_meshes)):
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"{obj.id}_col_{idx:02d}",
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
                    "mass": f"{obj.mass_kg:.6g}",
                    "diaginertia": _fmt_floats(diag),
                },
            )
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
                    "mass": f"{obj.mass_kg:.6g}",
                    "diaginertia": _fmt_floats(diag),
                },
            )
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
                "mass": f"{obj.mass_kg:.6g}",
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


def compile_mujoco_scene_pack(
    spec: SceneSpec,
    output_dir: str | Path,
    *,
    asset_library_dir: str | Path | None = None,
) -> Path:
    """Compile a ``SceneSpec`` into a ``rebot_companion.scenes``-compatible pack directory."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    asset_lib = Path(asset_library_dir).expanduser().resolve() if asset_library_dir is not None else None
    meshes_dir = out / "meshes"

    root = ET.Element("mujoco", {"model": f"{spec.id}_world"})
    asset_elem = ET.Element("asset")
    worldbody = ET.Element("worldbody")

    staged_assets: dict[str, AssetMeta] = {}
    manifest_objects: list[dict[str, Any]] = []

    for obj in spec.objects:
        asset_meta: AssetMeta | None = None
        if obj.kind == "asset":
            if asset_lib is None:
                raise ValueError(f"Object {obj.id!r} requires asset_library_dir to resolve asset {obj.asset_id!r}")
            assert obj.asset_id is not None
            asset_meta = _stage_asset(obj.asset_id, asset_lib, meshes_dir, asset_elem, staged_assets)

        body_pos = _emit_object_body(worldbody, obj, asset_meta=asset_meta)
        if obj.kind in ("box", "cylinder"):
            geom_name = obj.id
        elif obj.kind == "bin":
            geom_name = f"{obj.id}_floor"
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

    world_xml_path = out / "world.xml"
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
    (out / "scene.json").write_text(json.dumps(scene_manifest, indent=2) + "\n", encoding="utf-8")
    spec.save_json(out / "scene_spec.json")
    return out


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


def build_attached_verify_spec(
    pack_dir: str | Path,
    table_z: float = 0.0,
    *,
    extra_cameras: Sequence[dict[str, Any]] | None = None,
    robot_xml: str | Path,
    allowed_roots: Sequence[Path] | None = None,
) -> tuple[Any, set[Path]]:
    """Build a MuJoCo ``MjSpec`` with ``robot_xml`` attached via native ``MjSpec.attach``."""
    import mujoco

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
    base_spec.attach(robot_spec, prefix="__robot_", frame=attach_frame)
    return base_spec, asset_paths


def build_standalone_verify_xml(
    pack_dir: str | Path,
    table_z: float = 0.0,
    *,
    extra_cameras: Sequence[dict[str, Any]] | None = None,
    robot_xml: str | Path | None = None,
    allowed_roots: Sequence[Path] | None = None,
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
    )
    return str(base_spec.to_xml())
