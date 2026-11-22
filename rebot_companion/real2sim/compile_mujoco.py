"""Compile ``SceneSpec`` into a MuJoCo scene pack and standalone verification XML."""

from __future__ import annotations

import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from .spec import AssetMeta, SceneObjectSpec, SceneSpec, _resolve_within


def _fmt_floats(vals: list[float]) -> str:
    return " ".join(f"{float(v):.6g}" for v in vals)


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


def build_standalone_verify_xml(pack_dir: str | Path, table_z: float = 0.0) -> str:
    """Build a self-contained MJCF XML string for physics verification and rendering."""
    pack = Path(pack_dir).expanduser().resolve()
    world_path = _resolve_within(pack, "world.xml")
    if not world_path.is_file():
        raise FileNotFoundError(f"world.xml not found in {pack}")

    src_root = ET.fromstring(world_path.read_text(encoding="utf-8"))
    model_name = src_root.get("model") or f"{pack.name}_verify"

    root = ET.Element("mujoco", {"model": model_name})
    ET.SubElement(root, "compiler", {"meshdir": str(pack)})
    ET.SubElement(root, "option", {"gravity": "0 0 -9.81", "timestep": "0.002"})

    src_asset = src_root.find("asset")
    if src_asset is not None and len(src_asset) > 0:
        dst_asset = ET.SubElement(root, "asset")
        for child in src_asset:
            dst_asset.append(child)

    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(
        wb,
        "light",
        {"pos": "0.25 0.0 1.5", "dir": "0 0 -1", "diffuse": "0.9 0.9 0.9", "specular": "0.2 0.2 0.2"},
    )
    target = [0.25, 0.0, float(table_z) + 0.04]
    top_pos = [0.25, 0.0, float(table_z) + 0.85]
    oblique_pos = [-0.15, -0.45, float(table_z) + 0.45]
    ET.SubElement(wb, "camera", {"name": "top", "pos": _fmt_floats(top_pos), "xyaxes": _camera_xyaxes(top_pos, target)})
    ET.SubElement(
        wb,
        "camera",
        {"name": "oblique", "pos": _fmt_floats(oblique_pos), "xyaxes": _camera_xyaxes(oblique_pos, target)},
    )
    ET.SubElement(
        wb,
        "geom",
        {
            "name": "verify_table",
            "type": "plane",
            "pos": _fmt_floats([0.0, 0.0, float(table_z)]),
            "size": "1.5 1.5 0.05",
            "rgba": "0.82 0.84 0.86 1",
            "friction": "1.0 0.01 0.001",
        },
    )

    src_wb = src_root.find("worldbody")
    if src_wb is not None:
        for child in src_wb:
            wb.append(child)

    return _indent_xml(root)
