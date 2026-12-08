"""HTTP client for hot-swapping scenes/tools and driving virtual I/O on rebot-sim."""

from __future__ import annotations

import base64
import binascii
import json
import math
import os
import posixpath
import struct
import tempfile
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from rebot.client import (
    SANDBOX_MAX_FILES,
    SANDBOX_MAX_WIRE_BYTES,
    SANDBOX_PACK_ID_RE,
    check_sandbox_path_tree_conflicts,
    validate_sandbox_rel_path,
)

from .spec import resolve_builtin_path

SCENE_TOOL_MAX_TOTAL_BYTES = 10 * 1024 * 1024  # 10 MiB total decoded pack
SCENE_TOOL_MAX_MESH_BYTES = 4 * 1024 * 1024  # 4 MiB per mesh
SCENE_TOOL_MAX_MESH_COUNT = 16
SCENE_TOOL_MAX_TOTAL_VERTICES = 150_000
SCENE_TOOL_MAX_XML_BYTES = 512 * 1024  # 512 KiB per XML
_SANDBOX_MAX_VISITED_ENTRIES = 512
_SANDBOX_MAX_DATA_URI_HEADER = 256
MESH_EXTENSIONS = frozenset({".stl", ".obj", ".msh"})
URDF_UNSUPPORTED_MESSAGE = "UNSUPPORTED_FORMAT: URDF is not supported; use MJCF + STL/OBJ"


class SimClientError(RuntimeError):
    """Raised when rebot-sim HTTP control returns an error or cannot be reached."""

    def __init__(self, message: str, status_code: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code  # armd's error code (e.g. POLICY_IN_USE) when the reply carried one


def _default_base_url() -> str:
    host = os.environ.get("REBOT_SIM_HTTP_HOST", os.environ.get("REBOT_HOST", "127.0.0.1"))
    port = os.environ.get("REBOT_SIM_HTTP_PORT", "8090")
    return f"http://{host}:{port}"


def resolve_pack_argument(kind: str, ref: str | Path | None) -> str | None:
    """Resolve local path or built-in pack id to an absolute path for rebot-sim."""
    if ref is None:
        return None
    raw = str(ref).strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    if p.exists():
        return str(p.resolve())
    builtin = resolve_builtin_path(kind, raw)
    if builtin is not None:
        return str(builtin.resolve())
    return raw


class SimSceneClient:
    """Thin client for `rebot-sim` HTTP routes (`/sim/scene`, `/sim/io`, `/sim/state`, `/sim/reset`)."""

    def __init__(self, base_url: str | None = None, timeout_s: float = 10.0):
        self.base_url = (base_url or _default_base_url()).rstrip("/")
        self.timeout_s = float(timeout_s)

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            try:
                msg = json.loads(err_body).get("error", err_body)
            except json.JSONDecodeError:
                msg = err_body or exc.reason
            raise SimClientError(f"{method} {path} failed ({exc.code}): {msg}", status_code=exc.code) from exc
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise SimClientError(f"Cannot reach rebot-sim at {url}: {exc}") from exc

    def get_scene(self) -> dict[str, Any]:
        return self._request("GET", "/sim/scene")

    def load_scene(
        self,
        scene: str | Path | None = None,
        *,
        tool: str | Path | None = None,
        seed: int | None = None,
        objects: str | None = None,
        extra_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if scene is not None:
            payload["scene"] = resolve_pack_argument("scene", scene)
        if tool is not None:
            payload["tool"] = resolve_pack_argument("tool", tool)
        if seed is not None:
            payload["seed"] = int(seed)
        if objects is not None:
            payload["objects"] = objects
        if extra_payload:
            payload.update(extra_payload)
        return self._request("POST", "/sim/scene", payload)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        return self._request("POST", "/sim/reset", {"seed": seed})

    def state(self) -> dict[str, Any]:
        return self._request("GET", "/sim/state")

    def get_io(self) -> dict[str, Any]:
        return self._request("GET", "/sim/io")

    def set_io(self, outputs: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        if outputs:
            merged.update(outputs)
        merged.update(kwargs)
        return self._request("POST", "/sim/io", merged)


DEFAULT_ARMD_HTTP_URL = "http://127.0.0.1:8765"


def _collect_pack_raw_bytes(
    pack_dir: str | Path,
    *,
    max_total_bytes: int | None = None,
    max_files: int | None = None,
    enforce_scene_tool_budgets: bool = False,
) -> dict[str, bytes]:
    """Read all eligible files under `pack_dir` once as raw bytes (rejecting escaping symlinks)."""
    root = Path(pack_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Pack directory does not exist: {root}")
    out: dict[str, bytes] = {}
    total_bytes = 0
    visited_entries = 0
    dir_stack: list[Path] = [root]
    while dir_stack:
        cur_dir = dir_stack.pop()
        dir_entries: list[os.DirEntry[str]] = []
        with os.scandir(cur_dir) as it:
            for entry in it:
                visited_entries += 1
                if visited_entries > _SANDBOX_MAX_VISITED_ENTRIES:
                    raise ValueError(f"Pack directory exceeds {_SANDBOX_MAX_VISITED_ENTRIES} scanned entries")
                dir_entries.append(entry)
        dir_entries.sort(key=lambda e: e.name)

        subdirs: list[Path] = []
        for entry in dir_entries:
            p = Path(entry.path)
            try:
                p.resolve().relative_to(root)
            except ValueError:
                raise ValueError(f"Symlink {p} resolves outside pack directory {root}") from None
            rel_path = p.relative_to(root)
            is_hidden_or_cache = any(part.startswith(".") or part == "__pycache__" for part in rel_path.parts)
            if entry.is_dir(follow_symlinks=False):
                if not is_hidden_or_cache:
                    subdirs.append(p)
                continue
            if not p.is_file() or is_hidden_or_cache:
                continue
            if max_files is not None and len(out) >= max_files:
                raise ValueError(f"Pack directory exceeds {max_files} file limit")
            rel_posix = rel_path.as_posix()
            file_size = os.path.getsize(p)
            if enforce_scene_tool_budgets:
                ext = p.suffix.lower()
                if ext == ".urdf":
                    raise ValueError(URDF_UNSUPPORTED_MESSAGE)
                if ext == ".xml" and file_size > SCENE_TOOL_MAX_XML_BYTES:
                    raise ValueError(
                        f"{rel_posix}: XML file exceeds {SCENE_TOOL_MAX_XML_BYTES} byte (512 KiB) limit"
                    )
                if ext in MESH_EXTENSIONS and file_size > SCENE_TOOL_MAX_MESH_BYTES:
                    raise ValueError(
                        f"{rel_posix}: mesh file exceeds {SCENE_TOOL_MAX_MESH_BYTES} byte (4 MiB) limit"
                    )
            if max_total_bytes is not None:
                remaining = max_total_bytes - total_bytes
                if file_size > remaining:
                    raise ValueError(f"Pack directory exceeds {max_total_bytes} byte limit")
                with p.open("rb") as fh:
                    raw = fh.read(remaining + 1)
                if len(raw) > remaining:
                    raise ValueError(f"Pack directory exceeds {max_total_bytes} byte limit")
            else:
                raw = p.read_bytes()
            total_bytes += len(raw)
            out[rel_posix] = raw

        for sd in reversed(subdirs):
            dir_stack.append(sd)
    return out


def _collect_pack_files(pack_dir: str | Path) -> dict[str, str]:
    """Encode all files under `pack_dir` for JSON upload to /api/v1/sandbox/*."""
    out: dict[str, str] = {}
    for rel, raw in _collect_pack_raw_bytes(pack_dir).items():
        if Path(rel).suffix.lower() in {".json", ".xml", ".txt", ".md"}:
            try:
                out[rel] = raw.decode("utf-8")
                continue
            except UnicodeDecodeError:
                pass
        out[rel] = "base64:" + base64.b64encode(raw).decode("ascii")
    return out


def _parse_finite_floats(tokens: list[str]) -> list[float] | None:
    try:
        vals = [float(t) for t in tokens]
    except ValueError:
        return None
    return vals if all(math.isfinite(v) for v in vals) else None


def _validate_ascii_stl(rel_path: str, data: bytes) -> int:
    """Validate an ASCII STL payload; return vertex count."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{rel_path}: invalid or truncated ASCII STL") from exc
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not (lines and lines[0].lower().startswith("solid") and lines[-1].lower().startswith("endsolid")):
        raise ValueError(f"{rel_path}: invalid or truncated ASCII STL")

    # Strict state machine:
    # 0=OUTSIDE_FACET, 1=EXPECT_OUTER_LOOP, 2=EXPECT_VERTEX_OR_ENDLOOP, 3=EXPECT_ENDFACET
    state = 0
    facets = 0
    loop_vertices = 0
    total_vertices = 0
    for ln in lines[1:-1]:
        parts = ln.split()
        cmd = parts[0].lower()
        if state == 0:
            if (
                cmd != "facet"
                or len(parts) != 5
                or parts[1].lower() != "normal"
                or _parse_finite_floats(parts[2:]) is None
            ):
                raise ValueError(f"{rel_path}: invalid or truncated ASCII STL")
            state = 1
        elif state == 1:
            if len(parts) != 2 or cmd != "outer" or parts[1].lower() != "loop":
                raise ValueError(f"{rel_path}: invalid or truncated ASCII STL")
            state = 2
            loop_vertices = 0
        elif state == 2:
            if loop_vertices < 3:
                if cmd != "vertex" or len(parts) != 4 or _parse_finite_floats(parts[1:]) is None:
                    raise ValueError(f"{rel_path}: invalid or truncated ASCII STL")
                loop_vertices += 1
                total_vertices += 1
            elif len(parts) == 1 and cmd == "endloop":
                state = 3
            else:
                raise ValueError(f"{rel_path}: invalid or truncated ASCII STL")
        elif state == 3:
            if len(parts) != 1 or cmd != "endfacet":
                raise ValueError(f"{rel_path}: invalid or truncated ASCII STL")
            facets += 1
            state = 0

    if state != 0 or facets < 1:
        raise ValueError(f"{rel_path}: invalid or truncated ASCII STL")
    return total_vertices


def validate_stl_bytes(rel_path: str, data: bytes) -> int:
    """Validate binary or ASCII STL mesh payload; return total vertex count (3 * triangles)."""
    if not data:
        raise ValueError(f"{rel_path}: STL file is empty")
    if len(data) >= 84:
        tri_count = struct.unpack_from("<I", data, 80)[0]
        expected_len = 84 + 50 * tri_count
        if len(data) == expected_len:
            if tri_count == 0:
                raise ValueError(f"{rel_path}: binary STL has 0 triangles")
            for vals in struct.iter_unpack("<12f2x", data[84:]):
                if not all(math.isfinite(v) for v in vals):
                    raise ValueError(f"{rel_path}: binary STL contains non-finite coordinates")
            return 3 * tri_count

    if data.lstrip().startswith(b"solid") and b"\x00" not in data:
        return _validate_ascii_stl(rel_path, data)

    if len(data) >= 84:
        tri_count = struct.unpack_from("<I", data, 80)[0]
        expected_len = 84 + 50 * tri_count
        raise ValueError(
            f"{rel_path}: truncated or invalid binary STL (got {len(data)} bytes, expected {expected_len})"
        )
    raise ValueError(f"{rel_path}: invalid or truncated STL ({len(data)} bytes)")


def validate_msh_bytes(rel_path: str, data: bytes) -> int:
    """Validate a MuJoCo binary ``.msh`` payload; return its vertex count.

    Layout: int32 ``nvertex, nnormal, ntexcoord, nface``, then float32 vertices (3 per vertex),
    normals (3 each), texcoords (2 each) and int32 faces (3 indices each).
    """
    if len(data) < 16:
        raise ValueError(f"{rel_path}: MSH file is truncated ({len(data)} bytes, header needs 16)")
    nvert, nnorm, ntex, nface = struct.unpack_from("<4i", data, 0)
    if nvert <= 0 or nnorm < 0 or ntex < 0 or nface < 0:
        raise ValueError(
            f"{rel_path}: MSH header has invalid counts (vertex={nvert}, normal={nnorm}, "
            f"texcoord={ntex}, face={nface})"
        )
    if nnorm not in (0, nvert) or ntex not in (0, nvert):
        raise ValueError(f"{rel_path}: MSH normal/texcoord counts must be 0 or equal to the vertex count")
    expected_len = 16 + 4 * (3 * nvert + 3 * nnorm + 2 * ntex + 3 * nface)
    if len(data) != expected_len:
        raise ValueError(f"{rel_path}: MSH size {len(data)} bytes does not match its header ({expected_len} bytes)")
    float_end = 16 + 4 * (3 * nvert + 3 * nnorm + 2 * ntex)
    for (val,) in struct.iter_unpack("<f", data[16:float_end]):
        if not math.isfinite(val):
            raise ValueError(f"{rel_path}: MSH contains non-finite coordinates")
    for (idx,) in struct.iter_unpack("<i", data[float_end:]):
        if not 0 <= idx < nvert:
            raise ValueError(f"{rel_path}: MSH face index {idx} out of range 0..{nvert - 1}")
    return nvert


def validate_obj_bytes(rel_path: str, data: bytes) -> int:
    """Validate Wavefront OBJ mesh payload and in-bounds face indices; return vertex count."""
    if not data:
        raise ValueError(f"{rel_path}: OBJ file is empty")
    if b"\x00" in data:
        raise ValueError(f"{rel_path}: NUL bytes are forbidden in OBJ")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{rel_path}: OBJ file is not valid UTF-8: {exc}") from exc

    # Join line continuations and strip comments
    raw_lines = text.splitlines()
    logical_lines: list[str] = []
    acc = ""
    for raw_ln in raw_lines:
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
                raise ValueError(f"{rel_path}: malformed OBJ {line_label} line {ln!r}")
            try:
                coords = [float(x) for x in parts[1:]]
            except ValueError as exc:
                raise ValueError(f"{rel_path}: invalid OBJ {coord_label}: {exc}") from exc
            if not all(math.isfinite(c) for c in coords):
                raise ValueError(f"{rel_path}: non-finite OBJ {coord_label}")
            counts[kw] += 1
        elif kw == "f":
            if len(parts) < 4:
                raise ValueError(f"{rel_path}: OBJ face must have at least 3 vertices")
            faces.append(parts[1:])

    v_count, vt_count, vn_count = counts["v"], counts["vt"], counts["vn"]

    if v_count == 0:
        raise ValueError(f"{rel_path}: OBJ file contains no vertices")

    def _check_idx(raw_idx: str, count: int, kind_label: str) -> None:
        try:
            idx = int(raw_idx)
        except ValueError as exc:
            raise ValueError(f"{rel_path}: invalid OBJ {kind_label} index {raw_idx!r}") from exc
        if idx == 0 or (idx > 0 and idx > count) or (idx < 0 and -idx > count):
            raise ValueError(
                f"{rel_path}: OBJ {kind_label} index {idx} out of bounds (count={count})"
            )

    for face_tokens in faces:
        for tok in face_tokens:
            segs = tok.split("/")
            if len(segs) > 3 or not segs[0]:
                raise ValueError(f"{rel_path}: malformed OBJ face token {tok!r}")
            _check_idx(segs[0], v_count, "vertex")
            if len(segs) >= 2 and segs[1]:
                _check_idx(segs[1], vt_count, "texcoord")
            if len(segs) == 3 and segs[2]:
                _check_idx(segs[2], vn_count, "normal")

    return v_count


def decode_inline_pack_files(
    inline_files: dict[str, Any],
    *,
    max_total_bytes: int = SCENE_TOOL_MAX_TOTAL_BYTES,
    max_files: int = SANDBOX_MAX_FILES,
    field_name: str = "inline_files",
    size_label: str = "pack",
    non_str_msg: str | None = None,
) -> dict[str, bytes]:
    """Decode inline file mapping (str/bytes/base64:/data: URI) into bounded raw bytes."""
    if not isinstance(inline_files, dict) or not (1 <= len(inline_files) <= max_files):
        raise ValueError(f"{field_name} must be a non-empty map with at most {max_files} entries")
    remaining = max_total_bytes
    decoded: dict[str, bytes] = {}
    size_err = f"{size_label} exceeds {max_total_bytes} byte limit"
    for rel_raw, raw_val in inline_files.items():
        rel = validate_sandbox_rel_path(rel_raw)
        if rel in decoded:
            raise ValueError(f"duplicate file path {rel!r}")
        if isinstance(raw_val, (bytes, bytearray)):
            if len(raw_val) > remaining:
                raise ValueError(size_err)
            raw_bytes = bytes(raw_val)
        elif isinstance(raw_val, str):
            max_b64_compact = ((remaining + 2) // 3) * 4 if remaining > 0 else 0
            max_b64_raw = max_b64_compact + (remaining // 24) + 256
            b64_offset: int | None = None
            if raw_val.startswith("base64:"):
                b64_offset = len("base64:")
            elif raw_val.startswith("data:"):
                marker_idx = raw_val.find(";base64,", 0, _SANDBOX_MAX_DATA_URI_HEADER + 8)
                if marker_idx >= 0:
                    b64_offset = marker_idx + len(";base64,")
                elif ";base64," in raw_val[:4096]:
                    raise ValueError(
                        f"{field_name}[{rel!r}] data URI header exceeds {_SANDBOX_MAX_DATA_URI_HEADER} chars"
                    )
            if b64_offset is not None:
                if len(raw_val) - b64_offset > max_b64_raw:
                    raise ValueError(size_err)
                compact = raw_val[b64_offset:].strip()
                if len(compact) > max_b64_compact:
                    raise ValueError(size_err)
                try:
                    raw_bytes = base64.b64decode(compact, validate=True)
                except (binascii.Error, ValueError) as exc:
                    raise ValueError(f"{field_name}[{rel!r}] has invalid base64 payload: {exc}") from None
                if len(raw_bytes) > remaining:
                    raise ValueError(size_err)
            elif len(raw_val) > remaining:
                raise ValueError(size_err)
            elif raw_val.isascii():
                raw_bytes = raw_val.encode("ascii")
            else:
                buf = bytearray()
                chunk_chars = 65536
                for start in range(0, len(raw_val), chunk_chars):
                    encoded_chunk = raw_val[start : start + chunk_chars].encode("utf-8")
                    if len(buf) + len(encoded_chunk) > remaining:
                        raise ValueError(size_err)
                    buf.extend(encoded_chunk)
                raw_bytes = bytes(buf)
        else:
            msg = non_str_msg.format(rel=rel, raw_val=raw_val) if non_str_msg else (
                f"{field_name}[{rel!r}] must be str or bytes, got {type(raw_val).__name__}"
            )
            raise ValueError(msg)
        remaining -= len(raw_bytes)
        decoded[rel] = raw_bytes
    return decoded


def encode_sandbox_wire_files(
    files: dict[str, bytes],
    *,
    pack_id: str | None = None,
    max_wire_bytes: int = SANDBOX_MAX_WIRE_BYTES,
    size_msg: str | None = None,
) -> dict[str, dict[str, str]]:
    """Base64-encode normalized pack files and enforce the JSON wire size limit."""
    wire_files: dict[str, dict[str, str]] = {
        rel: {"encoding": "base64", "data": base64.b64encode(content).decode("ascii")}
        for rel, content in sorted(files.items())
    }
    wire_payload: dict[str, Any] = {"files": wire_files}
    if pack_id:
        wire_payload["id"] = pack_id
    if len(json.dumps(wire_payload).encode("utf-8")) > max_wire_bytes:
        raise ValueError(size_msg or f"Serialized pack exceeds {max_wire_bytes} byte limit")
    return wire_files


def _local_xml_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _normalize_compiler_dir(raw_dir: str | None, attr_name: str, xml_rel: str) -> str:
    if raw_dir is None:
        return ""
    val = raw_dir.strip()
    if not val or val == ".":
        return ""
    if val.startswith("/") or "\\" in val or "\x00" in val:
        raise ValueError(f"{xml_rel}: invalid <compiler {attr_name}={raw_dir!r}>")
    val = val.rstrip("/")
    if not val or val == ".":
        return ""
    try:
        return validate_sandbox_rel_path(val)
    except ValueError as exc:
        raise ValueError(f"{xml_rel}: invalid <compiler {attr_name}={raw_dir!r}>: {exc}") from None


def _resolve_xml_asset_ref(xml_rel: str, sub_dir: str, raw_file: str, tag_name: str) -> str:
    if raw_file.lower().endswith(".urdf"):
        raise ValueError(URDF_UNSUPPORTED_MESSAGE)
    if not raw_file or raw_file.startswith("/") or "\\" in raw_file or "\x00" in raw_file:
        raise ValueError(f"{xml_rel}: invalid <{tag_name}> file path {raw_file!r}")
    parts = raw_file.split("/")
    if any(seg in ("", ".", "..") or seg.startswith(".") for seg in parts):
        raise ValueError(f"{xml_rel}: invalid <{tag_name}> file path {raw_file!r}")
    xml_dir = posixpath.dirname(xml_rel)
    base = posixpath.normpath(posixpath.join(xml_dir, sub_dir)) if sub_dir else xml_dir
    if base == ".":
        base = ""
    joined = posixpath.normpath(posixpath.join(base, raw_file)) if base else posixpath.normpath(raw_file)
    return validate_sandbox_rel_path(joined)


def _normalize_manifest_assets(manifest_name: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Validate manifest.assets (str or dict with path/target/filename) and return staging copy."""
    raw_assets = meta.get("assets")
    if raw_assets is None:
        return meta
    if not isinstance(raw_assets, list):
        raise ValueError(f"{manifest_name}: 'assets' must be a list")
    staged_assets: list[dict[str, Any]] = []
    for item in raw_assets:
        if isinstance(item, str):
            s = item.strip()
            if not s:
                raise ValueError(f"{manifest_name}: asset string entry cannot be empty")
            if s.lower().endswith(".urdf"):
                raise ValueError(URDF_UNSUPPORTED_MESSAGE)
            validate_sandbox_rel_path(s)
            staged_assets.append({"id": s, "filename": s})
        elif isinstance(item, dict):
            raw_ref = item.get("filename") or item.get("target") or item.get("path")
            if raw_ref is not None:
                if not isinstance(raw_ref, str):
                    raise ValueError(f"{manifest_name}: asset path/filename must be a string")
                ref = raw_ref.strip()
                if ref.lower().endswith(".urdf"):
                    raise ValueError(URDF_UNSUPPORTED_MESSAGE)
                if ref and not item.get("url"):
                    validate_sandbox_rel_path(ref)
            if not item.get("filename") and not item.get("target") and item.get("path"):
                staged_assets.append({**item, "filename": str(item["path"]).strip()})
            else:
                staged_assets.append(item)
        else:
            raise ValueError(f"{manifest_name}: unsupported asset entry type {type(item).__name__}")
    return {**meta, "assets": staged_assets}


_SIMPLE_XML_ASSET_TAGS: dict[str, tuple[str, str]] = {
    "hfield": ("texture", "hfield"),
    "skin": ("mesh", "skin"),
    "model": ("asset", "model"),
    "include": ("", "include"),
}


def _validate_inline_mesh_elem(rel: str, elem: ET.Element) -> int:
    raw_verts = elem.attrib["vertex"].split()
    if not raw_verts or len(raw_verts) % 3 != 0:
        raise ValueError(f"{rel}: inline <mesh vertex> must contain 3*N coordinates")
    try:
        coords = [float(v) for v in raw_verts]
    except ValueError as exc:
        raise ValueError(f"{rel}: inline <mesh vertex> has non-numeric coordinate: {exc}") from exc
    if not all(math.isfinite(c) for c in coords):
        raise ValueError(f"{rel}: inline <mesh vertex> contains non-finite coordinate")
    inline_vcount = len(coords) // 3
    if "face" in elem.attrib:
        raw_faces = elem.attrib["face"].split()
        if len(raw_faces) % 3 != 0:
            raise ValueError(f"{rel}: inline <mesh face> must contain 3*M vertex indices")
        for tok in raw_faces:
            try:
                fidx = int(tok)
            except ValueError as exc:
                raise ValueError(f"{rel}: inline <mesh face> has non-integer index {tok!r}") from exc
            if fidx < 0 or fidx >= inline_vcount:
                raise ValueError(
                    f"{rel}: inline <mesh face> index {fidx} out of bounds (vertices={inline_vcount})"
                )
    return inline_vcount


def _validate_xml_pack_file(
    kind: str,
    rel: str,
    data: bytes,
    normalized_files: dict[str, bytes],
    validate_xml_security: Any,
    mesh_count: int,
    total_vertices: int,
) -> tuple[int, int]:
    if len(data) > SCENE_TOOL_MAX_XML_BYTES:
        raise ValueError(f"{rel}: XML file exceeds {SCENE_TOOL_MAX_XML_BYTES} byte (512 KiB) limit")
    try:
        xml_text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{rel}: XML file is not valid UTF-8: {exc}") from exc
    validate_xml_security(xml_text, required_elem=None, source_name=rel)
    root_elem = ET.fromstring(xml_text)

    if _local_xml_tag(root_elem.tag) in ("robot", "urdf") or any(
        _local_xml_tag(elem.tag) == "urdf" for elem in root_elem.iter()
    ):
        raise ValueError(URDF_UNSUPPORTED_MESSAGE)

    asset_dir = ""
    mesh_dir: str | None = None
    texture_dir: str | None = None
    for comp in root_elem.iter():
        if _local_xml_tag(comp.tag) != "compiler":
            continue
        if "assetdir" in comp.attrib:
            asset_dir = _normalize_compiler_dir(comp.attrib.get("assetdir"), "assetdir", rel)
        if "meshdir" in comp.attrib:
            mesh_dir = _normalize_compiler_dir(comp.attrib.get("meshdir"), "meshdir", rel)
        if "texturedir" in comp.attrib:
            texture_dir = _normalize_compiler_dir(comp.attrib.get("texturedir"), "texturedir", rel)
    dir_map = {
        "": "",
        "asset": asset_dir,
        "mesh": mesh_dir if mesh_dir is not None else asset_dir,
        "texture": texture_dir if texture_dir is not None else asset_dir,
    }

    for elem in root_elem.iter():
        tag = _local_xml_tag(elem.tag)
        if tag == "mesh":
            mesh_file = elem.attrib.get("file")
            if mesh_file is not None:
                resolved = _resolve_xml_asset_ref(rel, dir_map["mesh"], mesh_file, "mesh")
                if resolved not in normalized_files:
                    raise ValueError(f"{rel}: referenced mesh file {resolved!r} not found in pack")
            elif "vertex" in elem.attrib:
                mesh_count += 1
                if mesh_count > SCENE_TOOL_MAX_MESH_COUNT:
                    raise ValueError(f"{kind} pack exceeds {SCENE_TOOL_MAX_MESH_COUNT} mesh limit")
                total_vertices += _validate_inline_mesh_elem(rel, elem)
        elif tag == "texture":
            for attr in ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback"):
                tex_file = elem.attrib.get(attr)
                if tex_file is not None:
                    resolved = _resolve_xml_asset_ref(rel, dir_map["texture"], tex_file, f"texture {attr}")
                    if resolved not in normalized_files:
                        raise ValueError(f"{rel}: referenced texture file {resolved!r} not found in pack")
        elif tag in _SIMPLE_XML_ASSET_TAGS:
            ref_file = elem.attrib.get("file")
            if ref_file is not None:
                dir_key, tag_label = _SIMPLE_XML_ASSET_TAGS[tag]
                resolved = _resolve_xml_asset_ref(rel, dir_map[dir_key], ref_file, tag_label)
                if resolved not in normalized_files:
                    raise ValueError(f"{rel}: referenced {tag_label} file {resolved!r} not found in pack")
    return mesh_count, total_vertices


def validate_scene_tool_pack_files(
    kind: str,
    decoded: dict[str, bytes],
    *,
    pack_id: str | None = None,
    allow_id_override: bool = False,
) -> tuple[dict[str, bytes], str]:
    """Validate scene/tool pack paths, formats, budgets, meshes, XML, and manifest."""
    from .spec import validate_scene_dir, validate_tool_dir, validate_xml_security

    if kind not in ("scene", "tool"):
        raise ValueError(f"Unsupported pack kind {kind!r}; expected 'scene' or 'tool'")
    if pack_id is not None:
        if not isinstance(pack_id, str) or not SANDBOX_PACK_ID_RE.fullmatch(pack_id):
            raise ValueError(f"Invalid pack_id {pack_id!r}; expected {SANDBOX_PACK_ID_RE.pattern}")
    if not decoded or len(decoded) > SANDBOX_MAX_FILES:
        raise ValueError(f"Pack must contain 1..{SANDBOX_MAX_FILES} files")

    normalized_paths = [validate_sandbox_rel_path(rel) for rel in decoded]
    check_sandbox_path_tree_conflicts(normalized_paths)

    for rel in normalized_paths:
        if rel.lower().endswith(".urdf"):
            raise ValueError(URDF_UNSUPPORTED_MESSAGE)

    total_bytes = sum(len(data) for data in decoded.values())
    if total_bytes > SCENE_TOOL_MAX_TOTAL_BYTES:
        raise ValueError(
            f"{kind} pack exceeds {SCENE_TOOL_MAX_TOTAL_BYTES} byte (10 MiB) limit ({total_bytes} bytes)"
        )

    manifest_name = "scene.json" if kind == "scene" else "tool.json"
    if manifest_name not in decoded:
        raise ValueError(f"Missing {manifest_name}")
    try:
        meta = json.loads(decoded[manifest_name].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, OverflowError, MemoryError) as exc:
        raise ValueError(f"Invalid {manifest_name}: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"{manifest_name} must be a JSON object")

    raw_manifest_id = meta.get("id")
    if raw_manifest_id is not None:
        if not isinstance(raw_manifest_id, str) or (
            raw_manifest_id != "" and not SANDBOX_PACK_ID_RE.fullmatch(raw_manifest_id)
        ):
            raise ValueError(
                f"Invalid {kind} pack id {raw_manifest_id!r}; expected {SANDBOX_PACK_ID_RE.pattern}"
            )
        manifest_id = raw_manifest_id
    else:
        manifest_id = ""

    if pack_id is not None:
        if manifest_id and manifest_id != pack_id and not allow_id_override:
            raise ValueError(f"pack_id {pack_id!r} conflicts with {manifest_name} id {manifest_id!r}")
        effective_id = pack_id
    else:
        if not manifest_id:
            raise ValueError(
                f"Invalid {kind} pack id {manifest_id!r}; expected {SANDBOX_PACK_ID_RE.pattern}"
            )
        effective_id = manifest_id

    staging_meta = _normalize_manifest_assets(manifest_name, meta)
    normalized_files = dict(decoded)
    if pack_id is not None and manifest_id != pack_id:
        meta = {**meta, "id": pack_id}
        staging_meta = {**staging_meta, "id": pack_id}
        normalized_files[manifest_name] = json.dumps(meta).encode("utf-8")

    # C9: Re-check total decoded size after pack_id normalization
    final_total_bytes = sum(len(data) for data in normalized_files.values())
    if final_total_bytes > SCENE_TOOL_MAX_TOTAL_BYTES:
        raise ValueError(
            f"{kind} pack exceeds {SCENE_TOOL_MAX_TOTAL_BYTES} byte (10 MiB) limit ({final_total_bytes} bytes)"
        )

    xml_field = "world_xml" if kind == "scene" else "tool_xml"
    default_xml = "world.xml" if kind == "scene" else "tool.xml"
    xml_key = meta.get(xml_field, default_xml)
    if not isinstance(xml_key, str):
        raise ValueError(f"Missing referenced {xml_field} file {xml_key!r}")
    if xml_key.lower().endswith(".urdf"):
        raise ValueError(URDF_UNSUPPORTED_MESSAGE)
    if xml_key not in normalized_files:
        raise ValueError(f"Missing referenced {xml_field} file {xml_key!r}")

    mesh_count = 0
    total_vertices = 0
    for rel, data in normalized_files.items():
        ext = Path(rel).suffix.lower()
        if ext in MESH_EXTENSIONS:
            mesh_count += 1
            if mesh_count > SCENE_TOOL_MAX_MESH_COUNT:
                raise ValueError(f"{kind} pack exceeds {SCENE_TOOL_MAX_MESH_COUNT} mesh file limit")
            if len(data) > SCENE_TOOL_MAX_MESH_BYTES:
                raise ValueError(
                    f"{rel}: mesh file exceeds {SCENE_TOOL_MAX_MESH_BYTES} byte (4 MiB) limit"
                )
            if ext == ".stl":
                total_vertices += validate_stl_bytes(rel, data)
            elif ext == ".obj":
                total_vertices += validate_obj_bytes(rel, data)
            elif ext == ".msh":
                total_vertices += validate_msh_bytes(rel, data)

    # C8: Check every .xml file AND manifest-selected primary XML individually <= 512 KiB
    xml_rels = sorted({rel for rel in normalized_files if rel.lower().endswith(".xml")} | {xml_key})
    for rel in xml_rels:
        mesh_count, total_vertices = _validate_xml_pack_file(
            kind,
            rel,
            normalized_files[rel],
            normalized_files,
            validate_xml_security,
            mesh_count,
            total_vertices,
        )

    if total_vertices > SCENE_TOOL_MAX_TOTAL_VERTICES:
        raise ValueError(
            f"{kind} pack exceeds {SCENE_TOOL_MAX_TOTAL_VERTICES} total vertex limit ({total_vertices})"
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir).resolve()
        for rel_path, content_bytes in normalized_files.items():
            dest = (tmp_root / rel_path).resolve()
            if tmp_root not in dest.parents:
                raise ValueError(f"Path {rel_path!r} escapes pack root")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if rel_path == manifest_name:
                dest.write_bytes(json.dumps(staging_meta).encode("utf-8"))
            else:
                dest.write_bytes(content_bytes)
        if kind == "scene":
            validate_scene_dir(tmp_root)
        else:
            validate_tool_dir(tmp_root)

    est_wire_bytes = 24 + len(effective_id) + 12
    for rel_path, content_bytes in normalized_files.items():
        est_wire_bytes += len(rel_path) + 48 + ((len(content_bytes) + 2) // 3) * 4
    if est_wire_bytes > SANDBOX_MAX_WIRE_BYTES:
        raise ValueError(f"Serialized pack exceeds {SANDBOX_MAX_WIRE_BYTES} byte limit")

    return normalized_files, effective_id


def _validate_policy_artifact_bytes(
    policy_dir: Path,
    model_rel_posix: str,
    model_bytes: bytes,
    *,
    check_onnx_runtime: bool = True,
    manifest_dict: dict[str, Any] | None = None,
) -> None:
    """Validate a policy model artifact (or residual RMLP pair) dispatched by file extension."""
    from ..onnx_policy import validate_policy_dir
    from ..onnx_residual import validate_residual_file_in_dir
    from ..rmlp_export import validate_rmlp_against_manifest, validate_rmlp_pair_against_manifest

    low = model_rel_posix.lower()
    if low.endswith(".rmlp"):
        validate_policy_dir(policy_dir, check_runtime=False)
        raw_manifest = (
            manifest_dict
            if manifest_dict is not None
            else json.loads((policy_dir / "policy.json").read_text(encoding="utf-8"))
        )
        res_cfg = raw_manifest.get("residual") if isinstance(raw_manifest, dict) else None
        if res_cfg is not None:
            res_path, _ = validate_residual_file_in_dir(
                policy_dir, model_rel_posix, str(res_cfg["model_file"]), must_exist=True
            )
            validate_rmlp_pair_against_manifest(model_bytes, res_path.read_bytes(), raw_manifest)
            return
        validate_rmlp_against_manifest(model_bytes, raw_manifest)
        return
    if low.endswith(".mlp.json"):
        validate_policy_dir(policy_dir, check_runtime=False)
        try:
            parsed = json.loads(model_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON in {model_rel_posix}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{model_rel_posix} must contain a JSON object")
        return
    validate_policy_dir(policy_dir, check_runtime=check_onnx_runtime)


def _verify_release_gate_bytes(
    gate_bytes: bytes,
    policy_json_bytes: bytes,
    model_bytes: bytes,
    model_rel_posix: str,
    *,
    residual_bytes: bytes | None = None,
    residual_rel_posix: str | None = None,
) -> None:
    """Parse ``rebot-release-gate/v1`` bytes and verify its policy digest matches verbatim."""
    from ..release_gate import ReleaseGate, ReleaseGateError, compute_policy_bundle_digest_bytes

    try:
        gate_data = json.loads(gate_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReleaseGateError(f"Invalid JSON in release gate: {exc}") from exc
    gate = ReleaseGate.from_dict(gate_data)
    actual_digest = compute_policy_bundle_digest_bytes(
        policy_json_bytes,
        model_bytes,
        model_rel_posix,
        residual_bytes=residual_bytes,
        residual_rel_posix=residual_rel_posix,
    )
    if gate.policy_sha256 != actual_digest:
        raise ReleaseGateError(
            f"Release gate policy_sha256 ({gate.policy_sha256}) does not match "
            f"policy bundle digest ({actual_digest})"
        )


class ArmdSandboxClient:
    """HTTP client for `armd` sandbox management (`/api/v1/sandbox/*`).

    Uploads and activation are operator-only on armd with an operator PIN. Requests go through
    :class:`rebot._auth.OperatorAuth` (``Authorization: Bearer``; ``operator_pin`` unlocks on demand), with the
    same ``INSECURE_TRANSPORT`` guard as :class:`rebot.client.ArmdClient`. ``operator_token`` defaults to
    ``$REBOT_OPERATOR_TOKEN``, ``allow_insecure_operator_auth`` to ``$REBOT_ALLOW_INSECURE_OPERATOR_AUTH``;
    ``auth`` shares an existing session.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = 15.0,
        operator_token: str | None = None,
        operator_pin: str | None = None,
        allow_insecure_operator_auth: bool | None = None,
        auth: Any = None,
        transport: Any = None,
    ) -> None:
        from rebot._auth import TOKEN_ENV, OperatorAuth, insecure_from_env

        if base_url:
            raw = base_url
        elif os.environ.get("REBOT_ARMD_HTTP"):
            raw = os.environ["REBOT_ARMD_HTTP"]
        elif os.environ.get("REBOT_HOST"):
            raw = f"http://{os.environ['REBOT_HOST']}:8765"
        else:
            raw = DEFAULT_ARMD_HTTP_URL
        if not str(raw).startswith("http"):
            raw = f"http://{raw}"
        self.base_url = str(raw).rstrip("/")
        self.timeout = float(timeout)
        self._transport = transport
        if auth is None:
            if operator_token is None:
                operator_token = os.environ.get(TOKEN_ENV) or None
            if allow_insecure_operator_auth is None:
                allow_insecure_operator_auth = insecure_from_env()
            auth = OperatorAuth(
                self.base_url,
                pin=operator_pin,
                transport=transport,
                timeout=self.timeout,
                token=operator_token,
                allow_insecure=bool(allow_insecure_operator_auth),
            )
        self.auth = auth

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        from rebot import _http

        url = f"{self.base_url}{path}"
        data = None if body is None else _http.encode_json(body)
        try:
            res = self.auth.call(
                lambda headers: _http.request(
                    method, url, json_bytes=data, timeout=self.timeout, transport=self._transport, headers=headers
                ),
                f"{method} {path}",
                url=url,
                body_size=len(data or b""),
            )
        except _http.HttpError as exc:
            raise SimClientError(f"Cannot reach armd at {url}: {exc}") from exc
        if not res.ok:
            detail = res.text
            code = None
            try:
                reply = json.loads(detail)
                msg = reply.get("message") or reply.get("error", detail)
                code = reply.get("code") if isinstance(reply.get("code"), str) else None
            except Exception:
                msg = detail
            if code and code not in str(msg):
                msg = f"{code}: {msg}"
            raise SimClientError(f"{method} {path} returned HTTP {res.status}: {msg}", res.status, code)
        try:
            return res.json() or {}
        except ValueError as exc:
            raise SimClientError(f"{method} {path} returned invalid JSON: {exc}", res.status) from exc

    def catalog(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/sandbox/catalog")

    def _upload_pack(
        self,
        kind: str,
        *,
        pack_id: str | None = None,
        pack_dir: str | Path | None = None,
        inline_files: dict[str, str | bytes] | None = None,
    ) -> dict[str, Any]:
        has_dir = pack_dir is not None and (not isinstance(pack_dir, str) or bool(pack_dir.strip()))
        has_inline = inline_files is not None
        if (pack_dir is not None and inline_files is not None) or (not has_dir and not has_inline):
            raise ValueError("PACK_INPUT_MUTUALLY_EXCLUSIVE")

        if has_dir:
            assert pack_dir is not None
            raw_files = _collect_pack_raw_bytes(
                pack_dir,
                max_total_bytes=SCENE_TOOL_MAX_TOTAL_BYTES,
                max_files=SANDBOX_MAX_FILES,
                enforce_scene_tool_budgets=True,
            )
        else:
            assert inline_files is not None
            raw_files = decode_inline_pack_files(inline_files)

        normalized_files, effective_id = validate_scene_tool_pack_files(
            kind,
            raw_files,
            pack_id=pack_id,
            allow_id_override=True,
        )
        wire_id = pack_id or effective_id
        encoded_files = encode_sandbox_wire_files(normalized_files, pack_id=wire_id)
        payload: dict[str, Any] = {"files": encoded_files, "id": wire_id}
        endpoint = "/api/v1/sandbox/scenes" if kind == "scene" else "/api/v1/sandbox/tools"
        return self._request("POST", endpoint, payload)

    def upload_scene_pack(
        self,
        pack_id: str | None = None,
        pack_dir: str | Path | None = None,
        inline_files: dict[str, str | bytes] | None = None,
    ) -> dict[str, Any]:
        """Upload a custom scene pack from either `pack_dir` or `inline_files` (mutually exclusive)."""
        return self._upload_pack("scene", pack_id=pack_id, pack_dir=pack_dir, inline_files=inline_files)

    def upload_tool_pack(
        self,
        pack_id: str | None = None,
        pack_dir: str | Path | None = None,
        inline_files: dict[str, str | bytes] | None = None,
    ) -> dict[str, Any]:
        """Upload a custom tool pack from either `pack_dir` or `inline_files` (mutually exclusive)."""
        return self._upload_pack("tool", pack_id=pack_id, pack_dir=pack_dir, inline_files=inline_files)

    def upload_scene(
        self,
        scene_dir: str | Path | None = None,
        *,
        pack_id: str | None = None,
        pack_dir: str | Path | None = None,
        inline_files: dict[str, str | bytes] | None = None,
    ) -> dict[str, Any]:
        if scene_dir is not None and pack_dir is not None:
            raise ValueError("PACK_INPUT_MUTUALLY_EXCLUSIVE")
        resolved_dir = scene_dir if scene_dir is not None else pack_dir
        return self._upload_pack("scene", pack_id=pack_id, pack_dir=resolved_dir, inline_files=inline_files)

    def upload_tool(
        self,
        tool_dir: str | Path | None = None,
        *,
        pack_id: str | None = None,
        pack_dir: str | Path | None = None,
        inline_files: dict[str, str | bytes] | None = None,
    ) -> dict[str, Any]:
        if tool_dir is not None and pack_dir is not None:
            raise ValueError("PACK_INPUT_MUTUALLY_EXCLUSIVE")
        resolved_dir = tool_dir if tool_dir is not None else pack_dir
        return self._upload_pack("tool", pack_id=pack_id, pack_dir=resolved_dir, inline_files=inline_files)

    def upload_policy(
        self,
        policy_dir: str | Path,
        *,
        pack_id: str | None = None,
        export_rmlp: bool = False,
        verify_ort: bool = True,
        release_gate_path: str | Path | None = None,
    ) -> dict[str, Any]:
        from ..onnx_policy import OnnxPolicyManifest, validate_policy_dir
        from ..release_gate import compute_policy_bundle_digest_bytes
        from ..rmlp_export import (
            boundary_probe_inputs,
            encode_rmlp_bytes,
            extract_mlp_from_onnx_bytes,
            require_ort_for_verification,
            validate_rmlp_against_manifest,
            verify_onnx_rmlp_equivalence,
        )

        root = Path(policy_dir).expanduser().resolve()
        raw_files = _collect_pack_raw_bytes(root)
        if "policy.json" not in raw_files:
            raise FileNotFoundError(f"Policy manifest not found: {root / 'policy.json'}")
        policy_json_bytes = raw_files["policy.json"]
        try:
            raw_manifest = json.loads(policy_json_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON in {root / 'policy.json'}: {exc}") from exc
        if not isinstance(raw_manifest, dict):
            raise ValueError(f"{root / 'policy.json'} must contain a JSON object")

        manifest = OnnxPolicyManifest.from_dict(raw_manifest)
        raw_manifest_id = raw_manifest.get("id")
        if raw_manifest_id is not None and not isinstance(raw_manifest_id, str):
            raise ValueError(f"policy.json id must be a string, got {type(raw_manifest_id).__name__}")
        manifest_id = raw_manifest_id.strip() if isinstance(raw_manifest_id, str) else ""
        if pack_id is not None and manifest_id and pack_id != manifest_id:
            raise ValueError(f"pack_id {pack_id!r} conflicts with policy.json id {manifest_id!r}")
        effective_id = pack_id or manifest_id or manifest.name

        model_path = (root / manifest.model_file).resolve()
        try:
            model_rel_posix = model_path.relative_to(root).as_posix()
        except ValueError:
            raise ValueError(f"model_file {manifest.model_file!r} resolves outside policy dir {root}") from None
        if model_rel_posix not in raw_files:
            raise FileNotFoundError(f"Model file declared in manifest not found: {model_path}")
        model_bytes = raw_files[model_rel_posix]
        if not model_bytes:
            raise ValueError(f"Model file is empty: {model_path}")

        gate_bytes: bytes | None = None
        if release_gate_path is not None:
            gate_file = Path(release_gate_path).expanduser().resolve()
            if not gate_file.is_file():
                raise FileNotFoundError(f"Release gate file does not exist: {gate_file}")
            gate_bytes = gate_file.read_bytes()
        elif "release_gate.json" in raw_files:
            gate_bytes = raw_files["release_gate.json"]

        if export_rmlp:
            if not model_rel_posix.lower().endswith(".onnx"):
                raise ValueError(
                    f"export_rmlp=True requires an ONNX model_file, got {model_rel_posix!r}"
                )
            if verify_ort:
                require_ort_for_verification()  # before anything is staged or uploaded
            validate_policy_dir(root, check_runtime=True)
            artifact = extract_mlp_from_onnx_bytes(model_bytes)
            rmlp_bytes = encode_rmlp_bytes(artifact)
            staged_manifest = dict(raw_manifest)
            staged_manifest["model_file"] = "model.rmlp"
            validate_rmlp_against_manifest(rmlp_bytes, staged_manifest)  # decodes and checks dims
            if verify_ort:
                verify_onnx_rmlp_equivalence(
                    model_bytes,
                    rmlp_bytes,
                    extra_samples=boundary_probe_inputs(raw_manifest, artifact.input_dim),
                )

            with tempfile.TemporaryDirectory() as tmpdir:
                staged_dir = Path(tmpdir)
                staged_policy_bytes = (
                    json.dumps(staged_manifest, indent=2, ensure_ascii=False) + "\n"
                ).encode("utf-8")
                (staged_dir / "policy.json").write_bytes(staged_policy_bytes)
                (staged_dir / "model.rmlp").write_bytes(rmlp_bytes)

                compute_policy_bundle_digest_bytes(staged_policy_bytes, rmlp_bytes, "model.rmlp")
                upload_files: dict[str, bytes] = {
                    "policy.json": staged_policy_bytes,
                    "model.rmlp": rmlp_bytes,
                }
                if gate_bytes is not None:
                    _verify_release_gate_bytes(gate_bytes, staged_policy_bytes, rmlp_bytes, "model.rmlp")
                    (staged_dir / "release_gate.json").write_bytes(gate_bytes)
                    upload_files["release_gate.json"] = gate_bytes
        else:
            res_rel_posix: str | None = None
            res_bytes: bytes | None = None
            if manifest.is_residual:
                from ..onnx_residual import validate_residual_file_in_dir

                assert manifest.residual is not None
                res_path, res_rel_posix = validate_residual_file_in_dir(
                    root, model_rel_posix, str(manifest.residual["model_file"]), must_exist=True
                )
                if res_rel_posix not in raw_files:
                    raise FileNotFoundError(f"Residual model file declared in manifest not found: {res_path}")
                res_bytes = raw_files[res_rel_posix]
                if not res_bytes:
                    raise ValueError(f"Residual model file is empty: {res_path}")
            # the gate check (digest, external ONNX tensor data) runs before model decoding
            if gate_bytes is not None:
                _verify_release_gate_bytes(
                    gate_bytes,
                    policy_json_bytes,
                    model_bytes,
                    model_rel_posix,
                    residual_bytes=res_bytes,
                    residual_rel_posix=res_rel_posix,
                )
            _validate_policy_artifact_bytes(
                root, model_rel_posix, model_bytes, check_onnx_runtime=True, manifest_dict=raw_manifest
            )
            upload_files = dict(raw_files)
            if gate_bytes is not None:
                upload_files["release_gate.json"] = gate_bytes

        encoded_files = {
            rel: {"encoding": "base64", "data": base64.b64encode(content).decode("ascii")}
            for rel, content in sorted(upload_files.items())
        }
        payload: dict[str, Any] = {"id": effective_id, "files": encoded_files}
        return self._request("POST", "/api/v1/sandbox/policies", payload)

    def delete_policy(self, policy_id: str) -> dict[str, Any]:
        """``DELETE /api/v1/sandbox/policies/{id}`` (operator-only): remove an uploaded policy from armd.

        A policy that is loaded or running is refused with HTTP 409, :class:`SimClientError` ``code``
        ``POLICY_IN_USE``. A configuration change: only when the user asks."""
        from urllib.parse import quote

        if not isinstance(policy_id, str) or not policy_id.strip():
            raise ValueError("policy_id must be a non-empty string")
        return self._request("DELETE", f"/api/v1/sandbox/policies/{quote(policy_id.strip(), safe='')}")

    def activate(
        self,
        mode: str,
        *,
        scene: str | None = None,
        tool: str | None = None,
        policy: str | None = None,
        seed: int | None = None,
        auto_start_policy: bool = True,
        robot: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"mode": mode, "auto_start_policy": bool(auto_start_policy)}
        if scene is not None:
            payload["scene"] = scene
        if tool is not None:
            payload["tool"] = tool
        if policy is not None:
            payload["policy"] = policy
        if seed is not None:
            payload["seed"] = seed
        if robot is not None:
            payload["robot"] = robot
        return self._request("POST", "/api/v1/sandbox/activate", payload)

    def bundle(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/sandbox/bundle")

    def state(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/sandbox/state")

    def reset(self, *, seed: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {} if seed is None else {"seed": seed}
        return self._request("POST", "/api/v1/sandbox/reset", payload)

    def set_io(self, updates: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        if updates:
            merged.update(updates)
        merged.update(kwargs)
        return self._request("POST", "/api/v1/sandbox/io", {"updates": merged})
