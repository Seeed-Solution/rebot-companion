"""Unit, integration, physics verification, and isolation tests for ``rebot_companion.real2sim``."""

from __future__ import annotations

import ast
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import trimesh

from rebot_companion.real2sim.adapters.rebot_scene import validate_rebot_scene_pack
from rebot_companion.real2sim.compile_mujoco import compile_mujoco_scene_pack
from rebot_companion.real2sim.scan2sim import scan_to_sim_asset
from rebot_companion.real2sim.spec import (
    AssetMeta,
    CaptureBundle,
    SceneObjectSpec,
    SceneSpec,
    _resolve_within,
    _validate_rel_path_str,
    capture_bundle_to_scene_spec,
    validate_id,
)
from rebot_companion.real2sim.verify import verify_scene_pack


def _make_l_shaped_mm_mesh() -> trimesh.Trimesh:
    """Create a watertight non-convex L-shaped mesh in millimetres (~100 x 80 x 40 mm)."""
    a = trimesh.creation.box(extents=[100.0, 40.0, 40.0])
    a.apply_translation([0.0, -20.0, 20.0])
    b = trimesh.creation.box(extents=[40.0, 40.0, 40.0])
    b.apply_translation([-30.0, 20.0, 20.0])
    return trimesh.util.concatenate([a, b])


# ---- spec.py tests -----------------------------------------------------------------


def test_validate_id_accepts_valid_and_rejects_invalid():
    assert validate_id("toy_bunny-01") == "toy_bunny-01"
    assert validate_id("  a  ") == "a"
    for bad in ("", "   ", "-leading", "_leading", "has space", "bad/slash", "a" * 65, 123, None):
        with pytest.raises(ValueError):
            validate_id(bad)


def test_path_traversal_rejected(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    assert _resolve_within(root, "sub/file.obj") == (root / "sub/file.obj").resolve()

    for bad in ("../escape.obj", "sub/../../escape.obj", "/etc/passwd", "", "bad\x00name"):
        with pytest.raises(ValueError):
            _resolve_within(root, bad)
        with pytest.raises(ValueError):
            _validate_rel_path_str(bad)

    with pytest.raises(ValueError):
        AssetMeta(id="bad_vis", visual_mesh="../escape.obj")
    with pytest.raises(ValueError):
        AssetMeta(id="bad_col", collision_meshes=["collision/hull_00.obj", "../../etc/passwd"])


def test_scene_object_bin_wall_thickness_validation():
    ok_bin = SceneObjectSpec(id="bin_ok", kind="bin", size_m=[0.20, 0.14, 0.08], wall_thickness_m=0.01)
    assert ok_bin.wall_thickness_m == pytest.approx(0.01)

    for bad_wall in (0.0, -0.005, 0.07, 0.09, 0.10):
        with pytest.raises(ValueError):
            SceneObjectSpec(id="bin_bad", kind="bin", size_m=[0.20, 0.14, 0.08], wall_thickness_m=bad_wall)

    # Height shorter than or equal to wall_thickness_m must also fail
    with pytest.raises(ValueError):
        SceneObjectSpec(id="bin_shallow", kind="bin", size_m=[0.20, 0.20, 0.02], wall_thickness_m=0.02)


def test_capture_bundle_to_scene_spec_from_multiview_payload(tmp_path: Path):
    # Prepare an asset library with one matching asset
    mesh_path = tmp_path / "banana_mm.stl"
    trimesh.creation.box(extents=[160.0, 40.0, 35.0]).export(mesh_path)
    scan_to_sim_asset(
        mesh_path,
        tmp_path / "assets",
        asset_id="yellow_banana",
        unit="mm",
        semantic_label="banana",
        collision_method="convex_hull",
    )

    # MultiViewResult.to_dict() shaped payload
    payload = {
        "method": "motion_stereo",
        "table_z": 0.02,
        "table_check": {"n_points": 210, "median_abs_mm": 1.4, "p90_abs_mm": 3.9},
        "views": [{"frame_id": 21}, {"frame_id": 22}, {"frame_id": 23}],
        "why": None,
        "objects": [
            {
                "label": "banana",
                "score": 0.92,
                "centroid_m": [0.25, 0.03, 0.04],
                "top_z_m": 0.08,
                "height_m": 0.04,
                "width_m": 0.04,
                "length_m": 0.16,
                "yaw_deg": 30.0,
                "n_points": 143,
                "reproj_rms_px": 0.8,
                "views_used": 3,
            },
            {
                # top_z_m - height_m = 0.01 < table_z (0.02), so z must clamp to table_z
                "label": "cup",
                "score": 0.88,
                "centroid_m": [0.30, -0.10, 0.04],
                "top_z_m": 0.05,
                "height_m": 0.04,
                "width_m": 0.07,
                "length_m": 0.07,
                "yaw_deg": -45.0,
                "n_points": 80,
                "reproj_rms_px": 1.5,
                "views_used": 3,
            },
            {
                # Filtered out: too few points
                "label": "noise_pts",
                "score": 0.5,
                "centroid_m": [0.20, 0.10, 0.03],
                "top_z_m": 0.05,
                "height_m": 0.02,
                "width_m": 0.02,
                "length_m": 0.02,
                "yaw_deg": 0.0,
                "n_points": 10,
                "reproj_rms_px": 0.5,
                "views_used": 2,
            },
            {
                # Filtered out: high reprojection error
                "label": "noise_rms",
                "score": 0.6,
                "centroid_m": [0.20, -0.10, 0.03],
                "top_z_m": 0.05,
                "height_m": 0.02,
                "width_m": 0.02,
                "length_m": 0.02,
                "yaw_deg": 0.0,
                "n_points": 60,
                "reproj_rms_px": 8.2,
                "views_used": 2,
            },
        ],
    }

    bundle = CaptureBundle.from_dict(payload)
    spec = capture_bundle_to_scene_spec(
        bundle,
        scene_id="tabletop_capture",
        asset_library_dir=tmp_path / "assets",
        min_points=20,
        max_reproj_rms_px=5.0,
    )

    assert spec.id == "tabletop_capture"
    assert spec.table_z == pytest.approx(0.02)
    assert [o.id for o in spec.objects] == ["banana", "cup"]

    banana, cup = spec.objects
    assert banana.kind == "asset"
    assert banana.asset_id == "yellow_banana"
    assert banana.pose[0] == pytest.approx(0.25)
    assert banana.pose[1] == pytest.approx(0.03)
    assert banana.pose[2] == pytest.approx(0.08 - 0.04)  # max(0.02, 0.04) = 0.04
    assert banana.pose[5] == pytest.approx(math.radians(30.0))

    assert cup.kind == "box"
    assert cup.asset_id is None
    assert cup.pose[2] == pytest.approx(0.02)  # clamped to table_z
    assert cup.pose[5] == pytest.approx(math.radians(-45.0))
    assert cup.size_m == pytest.approx([0.07, 0.07, 0.04])


# ---- scan2sim.py tests -------------------------------------------------------------


def test_scan2sim_mm_auto_scale_pca_inertia_coacd_and_cleanup(tmp_path: Path):
    # 100mm x 60mm x 40mm box rotated by 35 deg around Z so PCA alignment is exercised
    box_mm = trimesh.creation.box(extents=[100.0, 60.0, 40.0])
    rot = trimesh.transformations.rotation_matrix(math.radians(35.0), [0, 0, 1])
    box_mm.apply_transform(rot)
    box_mm.apply_translation([50.0, -30.0, 100.0])
    box_path = tmp_path / "block_mm.ply"
    box_mm.export(box_path)

    assets_root = tmp_path / "assets"
    meta_box = scan_to_sim_asset(
        box_path,
        assets_root,
        asset_id="test_block",
        unit="auto",
        mass_kg=0.2,
        collision_method="convex_hull",
    )

    assert meta_box.unit_in == "mm"
    assert meta_box.scale_applied == pytest.approx(0.001)
    assert meta_box.size_m == pytest.approx([0.10, 0.06, 0.04], abs=1e-4)
    assert meta_box.mass_kg == pytest.approx(0.2)
    assert meta_box.convex_method == "convex_hull"
    assert len(meta_box.collision_meshes) == 1

    # Positive-definite diagonal inertia satisfying triangle inequality
    ix, iy, iz = meta_box.inertia_diag
    assert min(ix, iy, iz) > 0.0
    assert ix + iy >= iz and ix + iz >= iy and iy + iz >= ix

    # Exported visual mesh has min_z == 0 and centered XY
    vis_mesh = trimesh.load(assets_root / "test_block" / meta_box.visual_mesh, force="mesh")
    assert vis_mesh.bounds[0, 2] == pytest.approx(0.0, abs=1e-6)
    assert 0.5 * (vis_mesh.bounds[0, 0] + vis_mesh.bounds[1, 0]) == pytest.approx(0.0, abs=1e-5)
    assert 0.5 * (vis_mesh.bounds[0, 1] + vis_mesh.bounds[1, 1]) == pytest.approx(0.0, abs=1e-5)

    # Non-convex L-shaped mesh with CoACD produces >= 1 (typically > 1) hulls
    l_path = tmp_path / "l_shape.stl"
    _make_l_shaped_mm_mesh().export(l_path)
    meta_coacd = scan_to_sim_asset(
        l_path,
        assets_root,
        asset_id="reused_id",
        unit="mm",
        mass_kg=0.15,
        collision_method="coacd",
    )
    assert meta_coacd.convex_method == "coacd"
    assert len(meta_coacd.collision_meshes) >= 1

    # Add a synthetic stale hull file and re-run with convex_hull (1 hull) -> stale hulls removed
    col_dir = assets_root / "reused_id" / "collision"
    stale_file = col_dir / "hull_99.obj"
    stale_file.write_text("# stale\n", encoding="utf-8")

    meta_rerun = scan_to_sim_asset(
        box_path,
        assets_root,
        asset_id="reused_id",
        unit="auto",
        mass_kg=0.2,
        collision_method="convex_hull",
    )
    assert len(meta_rerun.collision_meshes) == 1
    remaining_hulls = sorted(p.name for p in col_dir.glob("hull_*.obj"))
    assert remaining_hulls == ["hull_00.obj"]
    assert not stale_file.exists()


def test_scan2sim_negative_inputs(tmp_path: Path):
    valid_mesh = tmp_path / "cube.stl"
    trimesh.creation.box(extents=[0.05, 0.05, 0.05]).export(valid_mesh)

    with pytest.raises(FileNotFoundError):
        scan_to_sim_asset(tmp_path / "does_not_exist.ply", tmp_path / "out")

    with pytest.raises(ValueError, match="Unsupported unit"):
        scan_to_sim_asset(valid_mesh, tmp_path / "out", unit="inches")

    for bad_mass in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="mass_kg"):
            scan_to_sim_asset(valid_mesh, tmp_path / "out", mass_kg=bad_mass)

    with pytest.raises(ValueError, match="up_axis"):
        scan_to_sim_asset(valid_mesh, tmp_path / "out", up_axis="w")


def test_asset_meta_backwards_compat_and_mean_rgba_validation():
    legacy = {
        "id": "legacy_part",
        "size_m": [0.1, 0.05, 0.04],
        "mass_kg": 0.2,
    }
    meta = AssetMeta.from_dict(legacy)
    assert meta.up_axis == "z"
    assert meta.material_file is None
    assert meta.texture_file is None
    assert meta.mean_rgba is None

    for bad_rgba in ([1.0, 0.0, 0.0], [1.2, 0.0, 0.0, 1.0], [-0.1, 0.0, 0.0, 1.0], [0.5, 0.5, float("nan"), 1.0]):
        with pytest.raises(ValueError, match="mean_rgba"):
            AssetMeta(id="bad_rgba", mean_rgba=bad_rgba)


def test_scan2sim_up_axis_y_rotates_tall_mesh_to_z(tmp_path: Path):
    tall_y_mesh = trimesh.creation.box(extents=[40.0, 120.0, 30.0])
    mesh_path = tmp_path / "tall_y.ply"
    tall_y_mesh.export(mesh_path)

    assets_root = tmp_path / "assets"
    meta = scan_to_sim_asset(
        mesh_path,
        assets_root,
        asset_id="tall_y",
        unit="mm",
        up_axis="y",
        collision_method="convex_hull",
    )

    assert meta.up_axis == "y"
    assert meta.size_m[2] == pytest.approx(0.12, abs=1e-4)
    assert sorted(meta.size_m[:2]) == pytest.approx([0.03, 0.04], abs=1e-4)

    vis_mesh = trimesh.load(assets_root / "tall_y" / meta.visual_mesh, force="mesh")
    assert vis_mesh.bounds[0, 2] == pytest.approx(0.0, abs=1e-6)
    assert vis_mesh.bounds[1, 2] == pytest.approx(0.12, abs=1e-4)


def test_scan2sim_vertex_colors_recorded_and_applied_in_mujoco(tmp_path: Path):
    import numpy as np

    box = trimesh.creation.box(extents=[50.0, 40.0, 30.0])
    box.visual = trimesh.visual.ColorVisuals(
        mesh=box,
        vertex_colors=np.tile([255, 64, 32, 255], (len(box.vertices), 1)),
    )
    ply_path = tmp_path / "colored_box.ply"
    box.export(ply_path)

    assets_root = tmp_path / "assets"
    meta = scan_to_sim_asset(
        ply_path,
        assets_root,
        asset_id="colored_box",
        unit="mm",
        collision_method="convex_hull",
    )

    assert meta.mean_rgba is not None
    assert meta.mean_rgba == pytest.approx([1.0, 64.0 / 255.0, 32.0 / 255.0, 1.0], abs=1e-3)
    assert meta.material_file is None
    assert meta.texture_file is None
    assert not (assets_root / "colored_box" / "material.mtl").exists()

    loaded_meta = AssetMeta.load_json(assets_root / "colored_box" / "asset.json")
    assert loaded_meta.mean_rgba == pytest.approx(meta.mean_rgba)

    spec = SceneSpec(
        id="color_scene",
        objects=[
            SceneObjectSpec(
                id="default_tinted",
                kind="asset",
                asset_id="colored_box",
                size_m=meta.size_m,
                pose=[0.20, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            SceneObjectSpec(
                id="explicit_override",
                kind="asset",
                asset_id="colored_box",
                size_m=meta.size_m,
                pose=[0.35, 0.0, 0.0, 0.0, 0.0, 0.0],
                rgba=[0.1, 0.2, 0.9, 1.0],
            ),
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack", asset_library_dir=assets_root)
    world_root = ET.fromstring((pack_dir / "world.xml").read_text(encoding="utf-8"))

    vis_default = world_root.find("./worldbody/body[@name='default_tinted']/geom[@name='default_tinted_visual']")
    assert vis_default is not None
    parsed_default_rgba = [float(x) for x in vis_default.attrib["rgba"].split()]
    assert parsed_default_rgba == pytest.approx(meta.mean_rgba, abs=1e-4)

    vis_override = world_root.find("./worldbody/body[@name='explicit_override']/geom[@name='explicit_override_visual']")
    assert vis_override is not None
    parsed_override_rgba = [float(x) for x in vis_override.attrib["rgba"].split()]
    assert parsed_override_rgba == pytest.approx([0.1, 0.2, 0.9, 1.0], abs=1e-4)


def test_scan2sim_textured_mesh_preserves_and_stages_sidecars(tmp_path: Path):
    import numpy as np
    from PIL import Image

    box = trimesh.creation.box(extents=[0.08, 0.06, 0.05])
    uv = np.zeros((len(box.vertices), 2), dtype=np.float64)
    uv[:, 0] = 0.5
    uv[:, 1] = 0.5
    img = Image.new("RGB", (16, 16), (40, 180, 90))
    box.visual = trimesh.visual.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.SimpleMaterial(image=img),
    )
    obj_in = tmp_path / "textured_in.obj"
    box.export(str(obj_in), include_normals=True, include_texture=True)

    assets_root = tmp_path / "assets"
    meta = scan_to_sim_asset(
        obj_in,
        assets_root,
        asset_id="textured_box",
        unit="m",
        collision_method="convex_hull",
    )

    assert meta.material_file is not None
    assert meta.texture_file is not None
    assert meta.mean_rgba is not None
    assert meta.mean_rgba == pytest.approx([40.0 / 255.0, 180.0 / 255.0, 90.0 / 255.0, 1.0], abs=1e-2)
    assert (assets_root / "textured_box" / meta.material_file).is_file()
    assert (assets_root / "textured_box" / meta.texture_file).is_file()

    spec = SceneSpec(
        id="textured_scene",
        objects=[
            SceneObjectSpec(
                id="tex_obj",
                kind="asset",
                asset_id="textured_box",
                size_m=meta.size_m,
                pose=[0.25, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack_tex", asset_library_dir=assets_root)
    assert (pack_dir / "meshes" / meta.material_file).is_file()
    assert (pack_dir / "meshes" / meta.texture_file).is_file()

    # --no-texture equivalent disables sidecar and color extraction
    meta_notex = scan_to_sim_asset(
        obj_in,
        assets_root,
        asset_id="textured_box_notex",
        unit="m",
        collision_method="convex_hull",
        preserve_texture=False,
    )
    assert meta_notex.material_file is None
    assert meta_notex.texture_file is None
    assert meta_notex.mean_rgba is None
    assert not (assets_root / "textured_box_notex" / "material.mtl").exists()


@pytest.mark.parametrize(
    ("up_axis", "extents", "expected_z"),
    [
        ("z", [30.0, 40.0, 120.0], 0.12),
        ("-z", [30.0, 40.0, 120.0], 0.12),
        ("y", [30.0, 120.0, 40.0], 0.12),
        ("-y", [30.0, 120.0, 40.0], 0.12),
        ("x", [120.0, 30.0, 40.0], 0.12),
        ("-x", [120.0, 30.0, 40.0], 0.12),
    ],
)
def test_scan2sim_cli_all_up_axes_and_no_texture(tmp_path: Path, up_axis: str, extents: list[float], expected_z: float):
    import numpy as np

    from rebot_companion.real2sim.cli import main as real2sim_cli_main

    mesh = trimesh.creation.box(extents=extents)
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=np.tile([120, 200, 80, 255], (len(mesh.vertices), 1)),
    )
    ply_path = tmp_path / "box.ply"
    mesh.export(ply_path)

    assets_root = tmp_path / "assets"
    asset_id = f"axis_{up_axis.replace('-', 'neg_')}"
    rc = real2sim_cli_main(
        [
            "scan2sim",
            str(ply_path),
            "--output-root",
            str(assets_root),
            "--id",
            asset_id,
            "--unit",
            "mm",
            "--collision",
            "convex_hull",
            "--up-axis",
            up_axis,
            "--no-texture",
        ]
    )
    assert rc == 0
    meta = AssetMeta.load_json(assets_root / asset_id / "asset.json")
    assert meta.up_axis == up_axis
    assert meta.size_m[2] == pytest.approx(expected_z, abs=1e-4)
    assert meta.mean_rgba is None


# ---- compile_mujoco.py + adapters/rebot_scene.py tests -----------------------------


def test_compile_all_kinds_and_validate_rebot_scene_pack(tmp_path: Path):
    mesh_path = tmp_path / "widget.stl"
    trimesh.creation.box(extents=[50.0, 40.0, 30.0]).export(mesh_path)
    assets_root = tmp_path / "assets"
    scan_to_sim_asset(
        mesh_path,
        assets_root,
        asset_id="widget",
        unit="mm",
        mass_kg=0.1,
        collision_method="convex_hull",
    )

    spec = SceneSpec(
        id="mixed_tabletop",
        name="Mixed Tabletop",
        objects=[
            SceneObjectSpec(id="red_box", kind="box", size_m=[0.05, 0.05, 0.05], pose=[0.20, 0.12, 0.0, 0.0, 0.0, 0.2]),
            SceneObjectSpec(
                id="blue_cyl",
                kind="cylinder",
                size_m=[0.05, 0.05, 0.08],
                pose=[0.20, -0.12, 0.0, 0.0, 0.0, 0.0],
            ),
            SceneObjectSpec(
                id="tray",
                kind="bin",
                size_m=[0.18, 0.14, 0.06],
                wall_thickness_m=0.008,
                pose=[0.35, 0.0, 0.0, 0.0, 0.0, 0.0],
                fixed=True,
            ),
            SceneObjectSpec(
                id="scanned_widget",
                kind="asset",
                asset_id="widget",
                size_m=[0.05, 0.04, 0.03],
                pose=[0.22, 0.0, 0.0, 0.0, 0.0, 0.5],
            ),
        ],
    )

    pack_dir = tmp_path / "pack"
    compile_mujoco_scene_pack(spec, pack_dir, asset_library_dir=assets_root)

    assert (pack_dir / "world.xml").is_file()
    assert (pack_dir / "scene.json").is_file()
    assert (pack_dir / "scene_spec.json").is_file()
    assert (pack_dir / "meshes" / "widget_visual.obj").is_file()
    assert (pack_dir / "meshes" / "widget_hull_00.obj").is_file()

    manifest = validate_rebot_scene_pack(pack_dir)
    assert manifest.id == "mixed_tabletop"
    assert len(manifest.objects) == 4
    assert {o["name"] for o in manifest.objects} == {"red_box", "blue_cyl", "tray", "scanned_widget"}

    world_root = ET.fromstring((pack_dir / "world.xml").read_text(encoding="utf-8"))
    body_names = {b.attrib["name"] for b in world_root.findall("./worldbody/body")}
    assert body_names == {"red_box", "blue_cyl", "tray", "scanned_widget"}

    scene_json = json.loads((pack_dir / "scene.json").read_text(encoding="utf-8"))
    assert scene_json["world_xml"] == "world.xml"

    # Negative: missing asset_library_dir when scene contains kind="asset"
    asset_only = SceneSpec(
        id="needs_lib",
        objects=[SceneObjectSpec(id="w", kind="asset", asset_id="widget")],
    )
    with pytest.raises(ValueError, match="asset_library_dir"):
        compile_mujoco_scene_pack(asset_only, tmp_path / "fail_no_lib", asset_library_dir=None)

    # Negative: missing asset inside existing asset_library_dir
    empty_lib = tmp_path / "empty_assets"
    empty_lib.mkdir()
    with pytest.raises(FileNotFoundError):
        compile_mujoco_scene_pack(asset_only, tmp_path / "fail_missing_asset", asset_library_dir=empty_lib)


def test_compose_mjcf_fallback_preserves_scene_assets_and_default_hull_budget(tmp_path: Path):
    from rebot_companion.scenes.bundle_export import compose_mjcf_fallback

    # Build a multi-cavity comb mesh in mm so CoACD generates multiple hulls up to the default budget
    bars = [trimesh.creation.box(extents=[120.0, 20.0, 15.0])]
    bars[0].apply_translation([0.0, -25.0, 7.5])
    for idx in range(5):
        tooth = trimesh.creation.box(extents=[14.0, 40.0, 15.0])
        tooth.apply_translation([-48.0 + idx * 24.0, 5.0, 7.5])
        bars.append(tooth)
    comb_path = tmp_path / "comb.stl"
    trimesh.util.concatenate(bars).export(comb_path)

    assets_root = tmp_path / "assets"
    meta = scan_to_sim_asset(
        comb_path,
        assets_root,
        asset_id="comb",
        unit="mm",
        mass_kg=0.1,
    )
    assert len(meta.collision_meshes) <= 8
    total_meshes = 1 + len(meta.collision_meshes)
    assert total_meshes <= 9

    spec = SceneSpec(
        id="comb_scene",
        objects=[
            SceneObjectSpec(
                id="comb_obj",
                kind="asset",
                asset_id="comb",
                size_m=meta.size_m,
                pose=[0.25, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack", asset_library_dir=assets_root)
    scene_world_xml = (pack_dir / "world.xml").read_text(encoding="utf-8")

    base_xml = (
        '<mujoco model="test_robot">'
        "<asset><material name=\"table_mat\" rgba=\"0.3 0.3 0.3 1\"/></asset>"
        "<worldbody>"
        '<body name="cube" pos="0.3 0 0.02"><geom name="cube" type="box" size="0.02 0.02 0.02"/></body>'
        "</worldbody>"
        "</mujoco>"
    )
    composed = compose_mjcf_fallback(base_xml, scene_world_xml=scene_world_xml)
    comp_root = ET.fromstring(composed)

    assert comp_root.find("./worldbody/body[@name='cube']") is None
    assert comp_root.find("./worldbody/body[@name='comb_obj']") is not None
    mesh_names = {m.attrib["name"] for m in comp_root.findall("./asset/mesh")}
    assert "comb_visual" in mesh_names
    for idx in range(len(meta.collision_meshes)):
        assert f"comb_hull_{idx:02d}" in mesh_names
    assert len(mesh_names) == total_meshes
    assert comp_root.find("./asset/material[@name='table_mat']") is not None

    # Also works when base_xml has no <asset> tag
    base_no_asset = '<mujoco model="bare"><worldbody><body name="cube"/></worldbody></mujoco>'
    comp_no_asset = ET.fromstring(compose_mjcf_fallback(base_no_asset, scene_world_xml=scene_world_xml))
    assert len(comp_no_asset.findall("./asset/mesh")) == total_meshes


# ---- verify.py tests ---------------------------------------------------------------


def test_verify_positive_settles_cleanly(tmp_path: Path):
    mesh_path = tmp_path / "block.stl"
    trimesh.creation.box(extents=[60.0, 40.0, 30.0]).export(mesh_path)
    assets_root = tmp_path / "assets"
    scan_to_sim_asset(
        mesh_path,
        assets_root,
        asset_id="block",
        unit="mm",
        mass_kg=0.12,
        collision_method="convex_hull",
    )

    spec = SceneSpec(
        id="settle_ok",
        objects=[
            SceneObjectSpec(id="small_box", kind="box", size_m=[0.04, 0.04, 0.04], pose=[0.20, 0.10, 0.0, 0, 0, 0]),
            SceneObjectSpec(
                id="small_bin",
                kind="bin",
                size_m=[0.16, 0.14, 0.05],
                wall_thickness_m=0.008,
                pose=[0.32, -0.10, 0.0, 0, 0, 0],
            ),
            SceneObjectSpec(
                id="scanned_block",
                kind="asset",
                asset_id="block",
                size_m=[0.06, 0.04, 0.03],
                pose=[0.20, -0.10, 0.0, 0, 0, 0.3],
            ),
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack_ok", asset_library_dir=assets_root)
    report = verify_scene_pack(pack_dir, duration_s=1.0, table_z=0.0)

    assert report.ok is True, f"Unexpected verify issues: {report.issues}"
    assert report.issues == []
    assert report.sim_time_s >= 1.0
    assert len(report.bodies) == 3
    for body in report.bodies:
        assert body.ok is True
        assert body.has_nan is False
        assert all(math.isfinite(v) for v in body.final_pos)
        assert body.displacement_m < 0.05
        assert body.min_z_m >= -0.05


def test_verify_negative_body_below_table(tmp_path: Path):
    spec = SceneSpec(
        id="fall_through",
        objects=[
            SceneObjectSpec(
                id="sunken_box",
                kind="box",
                size_m=[0.05, 0.05, 0.05],
                pose=[0.25, 0.0, -0.20, 0.0, 0.0, 0.0],
                pose_anchor="bottom",
            ),
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack_sunken")
    report = verify_scene_pack(pack_dir, duration_s=0.5, table_z=0.0)

    assert report.ok is False
    assert len(report.bodies) == 1
    assert report.bodies[0].ok is False
    assert report.bodies[0].min_z_m < -0.05
    assert any("below table_z" in issue for issue in report.issues)


# ---- Isolation test ----------------------------------------------------------------


def test_real2sim_core_has_no_rebot_or_scenes_imports():
    real2sim_dir = Path(__file__).resolve().parent.parent / "rebot_companion" / "real2sim"
    py_files = sorted(p for p in real2sim_dir.glob("*.py") if p.is_file())
    assert py_files, "Expected python modules in rebot_companion/real2sim"

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (
                        alias.name == "rebot"
                        or alias.name.startswith("rebot.")
                        or "rebot_companion.scenes" in alias.name
                    ):
                        violations.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if (
                    mod == "rebot"
                    or mod.startswith("rebot.")
                    or mod == "rebot_companion.scenes"
                    or mod.startswith("rebot_companion.scenes.")
                    or (node.level >= 2 and mod.startswith("scenes"))
                ):
                    violations.append(f"{path.name}:{node.lineno} from {'.' * node.level}{mod} import ...")

    assert not violations, f"Forbidden core imports in real2sim: {violations}"
