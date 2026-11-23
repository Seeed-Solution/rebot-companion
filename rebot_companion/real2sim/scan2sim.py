"""Mesh/scan-to-MuJoCo-asset pipeline (``scan2sim``)."""

from __future__ import annotations

import json
import math
import os
import tempfile
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .spec import VALID_UP_AXES, AssetMeta, _resolve_within, _sanitize_id, validate_id

MATERIAL_DENSITY_KG_M3: dict[str, float] = {
    "default": 1100.0,
    "pla": 1240.0,
    "abs": 1050.0,
    "aluminum": 2700.0,
    "steel": 7850.0,
    "wood": 650.0,
}

# Input formats trimesh loads from a single file plus same-directory sidecars (MTL, textures, glTF
# buffers). Archive formats (zip, tar.*, bz2, 3mf) are refused: trimesh extracts them into memory.
SCAN_INPUT_EXTENSIONS = frozenset({".stl", ".obj", ".ply", ".off", ".glb", ".gltf", ".xyz"})
MAX_SCAN_INPUT_BYTES = 256 * 1024 * 1024
MAX_SCAN_SIDECAR_BYTES = 64 * 1024 * 1024


def _confined_resolver(in_path: Path) -> Any:
    """trimesh resolver that serves only regular files inside ``in_path``'s directory (any trimesh version)."""
    import trimesh

    class _ConfinedResolver(trimesh.resolvers.FilePathResolver):
        def get(self, name: str) -> bytes:
            parent = Path(self.parent).resolve()
            raw = str(name).strip()
            for candidate in (raw, raw.lstrip("/"), os.path.split(raw)[-1]):
                if not candidate:
                    continue
                path = (parent / candidate).resolve()
                if parent not in path.parents or not path.is_file():
                    continue
                size = path.stat().st_size
                if size > MAX_SCAN_SIDECAR_BYTES:
                    raise ValueError(
                        f"{in_path.name}: referenced file {candidate!r} exceeds {MAX_SCAN_SIDECAR_BYTES} bytes"
                    )
                return path.read_bytes()
            raise FileNotFoundError(f"{in_path.name}: referenced file {name!r} not found inside {parent}")

    return _ConfinedResolver(str(in_path))


_UNIT_SCALES: dict[str, float] = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
}


def _box_diag_inertia(mass_kg: float, extents_m: Sequence[float]) -> list[float]:
    lx, ly, lz = (max(float(e), 1e-3) for e in extents_m)
    ix = mass_kg * (ly * ly + lz * lz) / 12.0
    iy = mass_kg * (lx * lx + lz * lz) / 12.0
    iz = mass_kg * (lx * lx + ly * ly) / 12.0
    return [max(ix, 1e-7), max(iy, 1e-7), max(iz, 1e-7)]


def _valid_mujoco_diag_inertia(diag: Sequence[float]) -> bool:
    if len(diag) != 3:
        return False
    ix, iy, iz = (float(v) for v in diag)
    if not all(math.isfinite(v) and v >= 1e-7 for v in (ix, iy, iz)):
        return False
    return (ix + iy >= iz) and (ix + iz >= iy) and (iy + iz >= ix)


def _clean_trimesh(mesh: Any) -> Any:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Mesh must contain 3D vertices and triangular faces")

    cleaned = mesh.copy()
    valid_v = np.all(np.isfinite(verts), axis=1)
    if not np.all(valid_v):
        keep_f = np.all(valid_v[faces], axis=1)
        cleaned.update_faces(keep_f)

    if len(cleaned.faces) > 0:
        cleaned.update_faces(cleaned.nondegenerate_faces())
    if len(cleaned.faces) > 0:
        cleaned.update_faces(cleaned.unique_faces())
    cleaned.remove_unreferenced_vertices()
    if len(cleaned.vertices) < 3 or len(cleaned.faces) < 1:
        raise ValueError("Mesh contains no valid triangles after cleanup")
    return cleaned


def _up_axis_transform(up_axis: str) -> np.ndarray | None:
    """Return a 4x4 right-handed rotation matrix mapping ``up_axis`` to ``+Z``."""
    if up_axis not in VALID_UP_AXES:
        raise ValueError(f"Unsupported up_axis {up_axis!r}; expected one of {VALID_UP_AXES}")
    if up_axis == "z":
        return None
    rot = np.eye(4, dtype=np.float64)
    if up_axis == "-z":
        rot[:3, :3] = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    elif up_axis == "y":
        rot[:3, :3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    elif up_axis == "-y":
        rot[:3, :3] = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
    elif up_axis == "x":
        rot[:3, :3] = [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    elif up_axis == "-x":
        rot[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    return rot


def _extract_texture_image(visual: Any) -> Any | None:
    mat = getattr(visual, "material", None)
    if mat is None:
        return None
    img = getattr(mat, "image", None)
    if img is None:
        img = getattr(mat, "baseColorTexture", None)
    return img


def _extract_mean_rgba(mesh: Any) -> list[float] | None:
    visual = getattr(mesh, "visual", None)
    if visual is None:
        return None

    img = _extract_texture_image(visual)
    if img is not None:
        try:
            rgba_img = img.convert("RGBA") if hasattr(img, "convert") else img
            arr = np.asarray(rgba_img, dtype=np.float64)
            if arr.ndim >= 2 and arr.shape[-1] >= 3:
                if arr.max() > 1.0:
                    arr = arr / 255.0
                flat = arr.reshape(-1, arr.shape[-1])
                rgb = flat[:, :3].mean(axis=0)
                alpha = float(flat[:, 3].mean()) if arr.shape[-1] >= 4 else 1.0
                return [
                    float(np.clip(rgb[0], 0.0, 1.0)),
                    float(np.clip(rgb[1], 0.0, 1.0)),
                    float(np.clip(rgb[2], 0.0, 1.0)),
                    max(float(np.clip(alpha, 0.0, 1.0)), 0.2),
                ]
        except Exception:
            pass

    kind = getattr(visual, "kind", None)
    defined = bool(getattr(visual, "defined", kind is not None))
    if not defined or kind not in ("vertex", "face"):
        return None

    raw_colors = getattr(visual, "face_colors", None) if kind == "face" else None
    if raw_colors is None or len(raw_colors) == 0:
        raw_colors = getattr(visual, "vertex_colors", None)
    if raw_colors is None or len(raw_colors) == 0:
        return None

    arr = np.asarray(raw_colors, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 3:
        return None
    if arr.max() > 1.0 or np.asarray(raw_colors).dtype.kind in ("u", "i"):
        arr = arr / 255.0
    rgb = arr[:, :3].mean(axis=0)
    alpha = float(arr[:, 3].mean()) if arr.shape[1] >= 4 else 1.0
    return [
        float(np.clip(rgb[0], 0.0, 1.0)),
        float(np.clip(rgb[1], 0.0, 1.0)),
        float(np.clip(rgb[2], 0.0, 1.0)),
        max(float(np.clip(alpha, 0.0, 1.0)), 0.2),
    ]


def _export_obj_clean(mesh: Any, out_path: Path) -> None:
    """Export an OBJ mesh without generating sidecar MTL files."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    obj_text = mesh.export(file_type="obj", include_normals=True, include_texture=False)
    if isinstance(obj_text, bytes):
        out_path.write_bytes(obj_text)
    else:
        out_path.write_text(str(obj_text), encoding="utf-8")


def _export_obj_with_texture(mesh: Any, out_path: Path) -> tuple[str | None, str | None]:
    """Export an OBJ mesh with MTL and texture image sidecars into ``out_path.parent``."""
    asset_dir = out_path.parent
    asset_dir.mkdir(parents=True, exist_ok=True)
    exported = mesh.export(
        file_type="obj",
        include_normals=True,
        include_texture=True,
        return_texture=True,
    )
    if isinstance(exported, tuple):
        obj_text, mtl_data = exported
    else:
        obj_text, mtl_data = exported, {}

    if isinstance(obj_text, bytes):
        out_path.write_bytes(obj_text)
    else:
        out_path.write_text(str(obj_text), encoding="utf-8")

    material_file: str | None = None
    texture_file: str | None = None
    if isinstance(mtl_data, dict):
        for rel_name, payload in mtl_data.items():
            dst = _resolve_within(asset_dir, str(rel_name))
            dst.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(payload, bytes):
                dst.write_bytes(payload)
            else:
                dst.write_text(str(payload), encoding="utf-8")
            rel_posix = Path(str(rel_name)).as_posix()
            if rel_posix.lower().endswith(".mtl") and material_file is None:
                material_file = rel_posix
            elif not rel_posix.lower().endswith(".mtl") and texture_file is None:
                texture_file = rel_posix

    return material_file, texture_file


def _decimate_mesh(mesh: Any, max_faces: int) -> Any:
    if len(mesh.faces) <= max_faces:
        return mesh
    try:
        return mesh.simplify_quadric_decimation(face_count=int(max_faces))
    except TypeError:
        try:
            return mesh.simplify_quadric_decimation(int(max_faces))
        except Exception as exc:
            warnings.warn(f"Visual mesh decimation skipped: {exc}", stacklevel=2)
            return mesh
    except Exception as exc:
        warnings.warn(f"Visual mesh decimation skipped: {exc}", stacklevel=2)
        return mesh


def scan_to_sim_asset(
    input_path: str | Path,
    output_root: str | Path,
    asset_id: str | None = None,
    *,
    unit: str = "auto",
    mass_kg: float | None = None,
    material: str = "default",
    semantic_label: str = "",
    max_visual_faces: int = 10000,
    collision_method: str = "auto",
    coacd_threshold: float = 0.05,
    coacd_max_hulls: int = 8,
    align: str = "z_up_pca_xy",
    up_axis: str = "z",
    preserve_texture: bool = True,
    keep_largest_component: bool = True,
    friction: Sequence[float] = (1.0, 0.01, 0.001),
    wasm_compat: bool = False,
) -> AssetMeta:
    """Convert an input mesh or point cloud into a MuJoCo-ready asset directory."""
    import trimesh

    in_path = Path(input_path).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Input mesh not found: {in_path}")
    in_ext = in_path.suffix.lower()
    if in_ext not in SCAN_INPUT_EXTENSIONS:
        raise ValueError(
            f"Unsupported input format {in_ext or '(none)'!r} for {in_path.name}; "
            f"expected one of {sorted(SCAN_INPUT_EXTENSIONS)} (archives are not accepted)"
        )
    in_size = in_path.stat().st_size
    if in_size > MAX_SCAN_INPUT_BYTES:
        raise ValueError(f"Input mesh {in_path.name} is {in_size} bytes, above the {MAX_SCAN_INPUT_BYTES} byte limit")

    resolved_id = validate_id(asset_id if asset_id is not None else _sanitize_id(in_path.stem, "asset"), "asset_id")
    if unit not in ("auto", "mm", "cm", "m"):
        raise ValueError(f"Unsupported unit {unit!r}; expected 'auto', 'mm', 'cm', or 'm'")
    if collision_method not in ("auto", "coacd", "convex_hull"):
        raise ValueError(f"Unsupported collision_method {collision_method!r}")
    if align not in ("z_up_pca_xy", "center_z_up", "none"):
        raise ValueError(f"Unsupported align mode {align!r}")
    up_rot = _up_axis_transform(up_axis)
    if max_visual_faces < 4:
        raise ValueError(f"max_visual_faces must be >= 4, got {max_visual_faces}")
    if coacd_max_hulls < 1:
        raise ValueError(f"coacd_max_hulls must be >= 1, got {coacd_max_hulls}")
    effective_preserve_texture = False if wasm_compat else preserve_texture
    effective_max_hulls = min(int(coacd_max_hulls), 8) if wasm_compat else int(coacd_max_hulls)
    if mass_kg is not None:
        if isinstance(mass_kg, bool) or not math.isfinite(float(mass_kg)) or float(mass_kg) <= 0.0:
            raise ValueError(f"mass_kg must be > 0, got {mass_kg!r}")
    elif material not in MATERIAL_DENSITY_KG_M3:
        raise ValueError(f"Unknown material {material!r}; expected one of {sorted(MATERIAL_DENSITY_KG_M3)}")

    friction_list = [float(f) for f in friction]
    if len(friction_list) != 3 or any(not math.isfinite(f) or f < 0.0 for f in friction_list):
        raise ValueError(f"friction must be 3 finite non-negative numbers, got {friction!r}")

    loaded = trimesh.load(str(in_path), file_type=in_ext.lstrip("."), resolver=_confined_resolver(in_path), force=None)
    source_kind = "mesh"
    if isinstance(loaded, trimesh.Scene):
        dumped = loaded.dump(concatenate=True)
        if isinstance(dumped, list):
            meshes = [m for m in dumped if isinstance(m, trimesh.Trimesh) and len(m.faces) > 0]
            if not meshes:
                raise ValueError(f"Scene {in_path} contains no mesh geometry")
            mesh = trimesh.util.concatenate(meshes)
        elif isinstance(dumped, trimesh.Trimesh) and len(dumped.faces) > 0:
            mesh = dumped
        else:
            raise ValueError(f"Scene {in_path} contains no mesh geometry")
    elif isinstance(loaded, trimesh.PointCloud):
        source_kind = "pointcloud"
        pts = np.asarray(loaded.vertices, dtype=np.float64)
        pts = pts[np.all(np.isfinite(pts), axis=1)] if len(pts) else pts
        if len(pts) < 4:
            raise ValueError(f"PointCloud {in_path} has fewer than 4 finite points; cannot construct convex hull")
        warnings.warn(
            f"{in_path.name} loaded as PointCloud (no faces); reconstructing surface via convex hull",
            stacklevel=2,
        )
        mesh = trimesh.PointCloud(pts).convex_hull
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
    else:
        raise ValueError(f"Unsupported geometry type {type(loaded).__name__} from {in_path}")

    mesh = _clean_trimesh(mesh)
    face_count_raw = int(len(mesh.faces))

    if keep_largest_component:
        parts = mesh.split(only_watertight=False, repair=False)
        if len(parts) > 1:
            mesh = max(parts, key=lambda part: (float(part.area), len(part.faces)))

    try:
        mesh.fix_normals()
    except Exception:
        pass

    extents_raw = [float(x) for x in mesh.extents]
    max_ext = max(extents_raw) if extents_raw else 0.0
    if unit == "auto":
        unit_in = "mm" if max_ext > 2.0 else "m"
    else:
        unit_in = unit
    scale = _UNIT_SCALES[unit_in]
    if scale != 1.0:
        mesh.apply_scale(scale)

    raw_extents_m = [float(x) for x in mesh.extents]

    if up_rot is not None:
        mesh.apply_transform(up_rot)

    if align == "z_up_pca_xy":
        xy = np.asarray(mesh.vertices[:, :2], dtype=np.float64)
        xy_centered = xy - xy.mean(axis=0, keepdims=True)
        if len(xy_centered) >= 2:
            cov = (xy_centered.T @ xy_centered) / float(len(xy_centered))
            eigvals, eigvecs = np.linalg.eigh(cov)
            principal = eigvecs[:, int(np.argmax(eigvals))]
            if principal[0] < 0 or (abs(principal[0]) < 1e-12 and principal[1] < 0):
                principal = -principal
            theta = math.atan2(float(principal[1]), float(principal[0]))
            if abs(theta) > 1e-9:
                c, s = math.cos(-theta), math.sin(-theta)
                rot = np.eye(4, dtype=np.float64)
                rot[0, 0], rot[0, 1] = c, -s
                rot[1, 0], rot[1, 1] = s, c
                mesh.apply_transform(rot)

    if align in ("z_up_pca_xy", "center_z_up"):
        bounds = mesh.bounds
        cx = 0.5 * (float(bounds[0, 0]) + float(bounds[1, 0]))
        cy = 0.5 * (float(bounds[0, 1]) + float(bounds[1, 1]))
        min_z = float(bounds[0, 2])
        mesh.apply_translation([-cx, -cy, -min_z])

    size_m = [max(float(x), 1e-6) for x in mesh.extents]

    mean_rgba: list[float] | None = None
    has_texture_image = False
    if effective_preserve_texture:
        mean_rgba = _extract_mean_rgba(mesh)
        vis = getattr(mesh, "visual", None)
        has_texture_image = _extract_texture_image(vis) is not None and hasattr(vis, "uv")

    if effective_preserve_texture and has_texture_image and len(mesh.faces) > max_visual_faces:
        warnings.warn(
            "Skipping visual mesh decimation to preserve UV texture coordinates",
            stacklevel=2,
        )
        visual_mesh_obj = mesh.copy()
    else:
        visual_mesh_obj = _decimate_mesh(mesh.copy(), max_visual_faces)
    face_count_visual = int(len(visual_mesh_obj.faces))

    hull_meshes: list[Any] = []
    convex_method_used = "convex_hull"
    if collision_method in ("auto", "coacd"):
        try:
            import coacd

            coacd_mesh = coacd.Mesh(
                np.asarray(mesh.vertices, dtype=np.float64),
                np.asarray(mesh.faces, dtype=np.int32),
            )
            parts = coacd.run_coacd(
                coacd_mesh,
                threshold=float(coacd_threshold),
                max_convex_hull=effective_max_hulls,
            )
            for vs, fs in parts:
                if len(vs) >= 4 and len(fs) >= 4:
                    hull_meshes.append(trimesh.Trimesh(vertices=vs, faces=fs, process=False))
            if len(hull_meshes) > effective_max_hulls:
                if collision_method == "coacd":
                    raise ValueError(
                        f"coacd returned {len(hull_meshes)} hulls exceeding limit {effective_max_hulls}"
                    )
                warnings.warn(
                    f"coacd returned {len(hull_meshes)} hulls (> {effective_max_hulls}); "
                    f"falling back to single convex_hull",
                    stacklevel=2,
                )
                hull_meshes = []
            if hull_meshes:
                convex_method_used = "coacd"
        except ImportError as exc:
            if collision_method == "coacd":
                raise ImportError("coacd is required when collision_method='coacd'") from exc

    if not hull_meshes:
        hull_meshes = [mesh.convex_hull]
        convex_method_used = "convex_hull"

    inertia_source = mesh if mesh.is_watertight else mesh.convex_hull
    try:
        raw_vol = abs(float(inertia_source.volume))
    except Exception:
        raw_vol = 0.0
    volume_m3 = raw_vol if math.isfinite(raw_vol) and raw_vol >= 1e-7 else 1e-7

    if mass_kg is not None:
        resolved_mass = max(float(mass_kg), 1e-4)
    else:
        resolved_mass = max(volume_m3 * MATERIAL_DENSITY_KG_M3[material], 1e-4)

    diag_inertia: list[float] | None = None
    com_m: list[float] = [0.0, 0.0, 0.5 * size_m[2]]
    try:
        src_vol = abs(float(inertia_source.volume))
        if math.isfinite(src_vol) and src_vol > 1e-12:
            com_arr = np.asarray(inertia_source.center_mass, dtype=np.float64)
            if np.all(np.isfinite(com_arr)):
                com_m = [float(com_arr[0]), float(com_arr[1]), float(com_arr[2])]
            inertia_tensor = np.asarray(inertia_source.moment_inertia, dtype=np.float64) * (resolved_mass / src_vol)
            cand = [float(inertia_tensor[0, 0]), float(inertia_tensor[1, 1]), float(inertia_tensor[2, 2])]
            if _valid_mujoco_diag_inertia(cand):
                diag_inertia = cand
    except Exception:
        diag_inertia = None

    if diag_inertia is None:
        diag_inertia = _box_diag_inertia(resolved_mass, size_m)

    asset_dir = Path(output_root).expanduser().resolve() / resolved_id
    collision_dir = asset_dir / "collision"
    collision_dir.mkdir(parents=True, exist_ok=True)
    for stale_hull in collision_dir.glob("hull_*.obj"):
        if stale_hull.is_file():
            stale_hull.unlink()

    prior_meta: AssetMeta | None = None
    prior_manifest_path = asset_dir / "asset.json"
    if prior_manifest_path.is_file():
        try:
            prior_meta = AssetMeta.load_json(prior_manifest_path)
        except Exception:
            prior_meta = None

    material_file: str | None = None
    texture_file: str | None = None
    if effective_preserve_texture and has_texture_image:
        material_file, texture_file = _export_obj_with_texture(visual_mesh_obj, asset_dir / "visual.obj")
    else:
        if prior_meta is not None:
            in_resolved = in_path.resolve()
            cleanup_suffixes = {".mtl", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tga"}
            for prev_rel in (prior_meta.material_file, prior_meta.texture_file):
                if prev_rel:
                    try:
                        prev_path = _resolve_within(asset_dir, prev_rel)
                        if (
                            prev_path.suffix.lower() in cleanup_suffixes
                            and prev_path.resolve() != in_resolved
                            and prev_path.is_file()
                        ):
                            prev_path.unlink()
                    except Exception:
                        pass
        stale_mtl = asset_dir / "material.mtl"
        if stale_mtl.is_file():
            stale_mtl.unlink()
        _export_obj_clean(visual_mesh_obj, asset_dir / "visual.obj")

    collision_rel_paths: list[str] = []
    for idx, hull in enumerate(hull_meshes):
        rel = f"collision/hull_{idx:02d}.obj"
        _export_obj_clean(hull, asset_dir / rel)
        collision_rel_paths.append(rel)

    meta = AssetMeta(
        id=resolved_id,
        source_kind=source_kind,
        source_file=in_path.name,
        unit_in=unit_in,
        scale_applied=scale,
        size_m=size_m,
        mass_kg=resolved_mass,
        inertia_diag=diag_inertia,
        com_m=com_m,
        friction=friction_list,
        visual_mesh="visual.obj",
        collision_meshes=collision_rel_paths,
        convex_method=convex_method_used,
        semantic_label=semantic_label,
        face_count_raw=face_count_raw,
        face_count_visual=face_count_visual,
        raw_extents_m=raw_extents_m,
        up_axis=up_axis,
        material_file=material_file,
        texture_file=texture_file,
        mean_rgba=mean_rgba,
    )

    manifest_path = asset_dir / "asset.json"
    fd, tmp_name = tempfile.mkstemp(prefix=".asset_", suffix=".json", dir=str(asset_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(meta.to_dict(), indent=2) + "\n")
        os.replace(tmp_name, manifest_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return meta
