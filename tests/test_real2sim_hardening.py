"""Resource-bound and safety hardening tests for real2sim (review fixes)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rebot_companion.real2sim.compile_mujoco import (
    MAX_OFFSCREEN_DIM,
    compile_mujoco_scene_pack,
    validate_xml_safe,
)
from rebot_companion.real2sim.spec import SceneObjectSpec, SceneSpec
from rebot_companion.real2sim.verify import verify_scene_pack


def _box_pack(tmp_path: Path, name: str = "pack", pose_x: float = 0.25) -> Path:
    spec = SceneSpec(
        id="hardening_scene",
        table_z=0.0,
        objects=[
            SceneObjectSpec(
                id="target_box",
                kind="box",
                size_m=[0.08, 0.08, 0.08],
                pose=[pose_x, 0.0, 0.0, 0.0, 0.0, 0.0],
                pose_anchor="bottom",
                fixed=True,
            )
        ],
    )
    return compile_mujoco_scene_pack(spec, tmp_path / name)


# ---- offscreen framebuffer bounds ---------------------------------------------------


@pytest.mark.parametrize(
    "global_attrs",
    [
        'offwidth="100000" offheight="480"',
        'offwidth="640" offheight="100000"',
        'offwidth="4096" offheight="4096"',  # each dim within bound, total pixels over
        'offwidth="-1" offheight="480"',
        'offwidth="abc" offheight="480"',
    ],
)
def test_xml_guard_rejects_unbounded_offscreen_size(global_attrs: str):
    xml = f"<mujoco><visual><global {global_attrs}/></visual><worldbody/></mujoco>"
    with pytest.raises(ValueError, match="offscreen|offwidth|offheight"):
        validate_xml_safe(xml)


def test_xml_guard_accepts_bounded_offscreen_size():
    validate_xml_safe('<mujoco><visual><global offwidth="1280" offheight="720"/></visual><worldbody/></mujoco>')


@pytest.mark.parametrize(
    "elem",
    [
        '<asset><texture name="t" type="2d" builtin="checker" width="100000" height="8"/></asset>',
        '<asset><texture name="t" type="2d" builtin="checker" width="4096" height="4097"/></asset>',
        '<size memory="64G"/>',
        '<size memory="lots"/>',
    ],
)
def test_xml_guard_rejects_unbounded_texture_and_arena(elem: str):
    with pytest.raises(ValueError, match="texture|memory"):
        validate_xml_safe(f"<mujoco>{elem}<worldbody/></mujoco>")


def test_xml_guard_accepts_bounded_texture_and_arena():
    validate_xml_safe(
        '<mujoco><size memory="64M"/><asset><texture name="t" type="2d" builtin="checker" '
        'width="512" height="512"/></asset><worldbody/></mujoco>'
    )


def test_verify_rejects_huge_offscreen_in_world_xml(tmp_path: Path):
    pack = _box_pack(tmp_path)
    world = pack / "world.xml"
    text = world.read_text(encoding="utf-8")
    world.write_text(
        text.replace("<worldbody>", '<visual><global offwidth="60000" offheight="60000"/></visual><worldbody>', 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="offscreen"):
        verify_scene_pack(pack, duration_s=0.05, render_dir=tmp_path / "renders")


def test_verify_rejects_huge_offscreen_in_robot_xml(tmp_path: Path):
    pack = _box_pack(tmp_path)
    robot = tmp_path / "robot.xml"
    robot.write_text(
        '<mujoco><visual><global offwidth="9000" offheight="9000"/></visual>'
        '<worldbody><body name="b" pos="-0.3 0 0.05"><geom name="g" type="box" size="0.02 0.02 0.02"/></body>'
        "</worldbody></mujoco>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="offscreen"):
        verify_scene_pack(pack, duration_s=0.05, robot_xml=robot)


def test_verify_rejects_max_render_width_above_bound(tmp_path: Path):
    pack = _box_pack(tmp_path)
    with pytest.raises(ValueError, match="max_render_width"):
        verify_scene_pack(pack, duration_s=0.05, max_render_width=MAX_OFFSCREEN_DIM + 1)


def test_verify_replaces_xml_offscreen_size_with_render_size(tmp_path: Path, monkeypatch):
    """A bounded but large XML offscreen size is not used for the renderer framebuffer."""
    import mujoco

    pack = _box_pack(tmp_path)
    world = pack / "world.xml"
    text = world.read_text(encoding="utf-8")
    world.write_text(
        text.replace("<worldbody>", '<visual><global offwidth="3000" offheight="2000"/></visual><worldbody>', 1),
        encoding="utf-8",
    )
    seen: list[tuple[int, int]] = []

    class _SpyRenderer:
        def __init__(self, model, height, width):
            seen.append((int(model.vis.global_.offwidth), int(model.vis.global_.offheight)))
            raise RuntimeError("no GL in test")

    monkeypatch.setattr(mujoco, "Renderer", _SpyRenderer)
    report = verify_scene_pack(pack, duration_s=0.05, render_dir=tmp_path / "renders")
    assert seen == [(640, 480)]
    assert "Headless render unavailable" in report.render_note


# ---- frame image decode budgets -----------------------------------------------------


def _overhead_c2w(z: float = 0.6) -> list[list[float]]:
    # OpenCV camera looking straight down at (0.25, 0, 0): +Z down, +X along world +X, +Y along world -Y
    return [
        [1.0, 0.0, 0.0, 0.25],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, z],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _image_bundle(tmp_path: Path, *, n_frames: int, shared_image: bool, w: int = 64, h: int = 48):
    from PIL import Image

    from rebot_companion.real2sim.spec import CameraIntrinsics, CaptureBundle, CaptureFrame

    bundle_dir = tmp_path / "bundle"
    (bundle_dir / "frames").mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(n_frames):
        name = "frames/shared.png" if shared_image else f"frames/f{i}.png"
        if not (bundle_dir / name).exists():
            Image.new("RGB", (w, h), (100 + i % 100, 50, 50)).save(bundle_dir / name)
        frames.append(CaptureFrame(id=f"f{i}", image_path=name, t_cam_to_world=_overhead_c2w(), pose_valid=True))
    intr = CameraIntrinsics(width=w, height=h, fx=60.0, fy=60.0, cx=w / 2.0, cy=h / 2.0)
    bundle = CaptureBundle(table_z=0.0, camera_intrinsics=intr, frames=frames)
    return bundle, bundle_dir, bundle.save_json(bundle_dir / "capture_bundle.json")


def _count_decodes(monkeypatch) -> list[int]:
    from PIL import Image

    calls: list[int] = []
    orig = Image.Image.convert

    def counting(self, *a, **kw):
        calls.append(1)
        return orig(self, *a, **kw)

    monkeypatch.setattr(Image.Image, "convert", counting)
    return calls


def test_verify_rejects_too_many_compare_frames(tmp_path: Path):
    from rebot_companion.real2sim.images import MAX_COMPARE_FRAMES

    pack = _box_pack(tmp_path)
    _, _, bpath = _image_bundle(tmp_path, n_frames=MAX_COMPARE_FRAMES + 1, shared_image=True)
    with pytest.raises(ValueError, match="frame limit"):
        verify_scene_pack(pack, duration_s=0.05, render_dir=tmp_path / "r", compare_bundle=bpath)


def test_verify_decodes_shared_image_once(tmp_path: Path, monkeypatch):
    from rebot_companion.real2sim import verify as verify_mod

    pack = _box_pack(tmp_path)
    _, _, bpath = _image_bundle(tmp_path, n_frames=4, shared_image=True)
    calls = _count_decodes(monkeypatch)
    prepared, cams, _inputs, issues = verify_mod._prepare_matched_frames(
        bpath, pack=pack, table_z=0.0, max_render_width=640, allowed_roots=None
    )
    assert issues == []
    assert len(prepared) == 4 and len(cams) == 4
    assert len(calls) == 1
    assert all(p["real_rgb"] is prepared[0]["real_rgb"] for p in prepared)


def test_verify_header_pixel_limit_checked_before_decode(tmp_path: Path, monkeypatch):
    from rebot_companion.real2sim import images
    from rebot_companion.real2sim import verify as verify_mod

    pack = _box_pack(tmp_path)
    _, _, bpath = _image_bundle(tmp_path, n_frames=1, shared_image=False)
    monkeypatch.setattr(images, "MAX_IMAGE_PIXELS", 64 * 48 - 1)
    calls = _count_decodes(monkeypatch)
    prepared, _cams, _inputs, issues = verify_mod._prepare_matched_frames(
        bpath, pack=pack, table_z=0.0, max_render_width=640, allowed_roots=None
    )
    assert prepared == []
    assert any("pixel limit" in i for i in issues)
    assert calls == []


def test_verify_total_decode_budget(tmp_path: Path, monkeypatch):
    from rebot_companion.real2sim import images
    from rebot_companion.real2sim import verify as verify_mod

    pack = _box_pack(tmp_path)
    _, _, bpath = _image_bundle(tmp_path, n_frames=3, shared_image=False)
    monkeypatch.setattr(images, "MAX_TOTAL_DECODED_PIXELS", 2 * 64 * 48)
    with pytest.raises(ValueError, match="pixel budget"):
        verify_mod._prepare_matched_frames(bpath, pack=pack, table_z=0.0, max_render_width=640, allowed_roots=None)


def test_verify_downscales_source_and_scales_intrinsics(tmp_path: Path):
    from rebot_companion.real2sim import verify as verify_mod

    pack = _box_pack(tmp_path)
    _, _, bpath = _image_bundle(tmp_path, n_frames=1, shared_image=False, w=640, h=480)
    prepared, _c, _i, issues = verify_mod._prepare_matched_frames(
        bpath, pack=pack, table_z=0.0, max_render_width=320, allowed_roots=None
    )
    assert issues == []
    spec = prepared[0]
    assert spec["real_rgb"].shape == (240, 320, 3)
    assert spec["k_src"][0, 0] == pytest.approx(30.0)
    assert spec["k_src"][0, 2] == pytest.approx(160.0)
    assert spec["k_src"][1, 2] == pytest.approx(120.0)


def test_bev_header_checked_before_decode_and_shared_image_decoded_once(tmp_path: Path, monkeypatch):
    import cv2

    from rebot_companion.real2sim import images
    from rebot_companion.real2sim.bev import build_metric_bev

    bundle, bundle_dir, _ = _image_bundle(tmp_path, n_frames=3, shared_image=True)
    reads: list[str] = []
    orig_imread = cv2.imread

    def counting_imread(path, *a, **kw):
        reads.append(path)
        return orig_imread(path, *a, **kw)

    monkeypatch.setattr(cv2, "imread", counting_imread)
    build_metric_bev(bundle, bundle_dir, tmp_path / "bev.png", bounds_xy_m=[0.1, 0.4, -0.15, 0.15], px_per_m=200)
    assert len(reads) == 1

    reads.clear()
    monkeypatch.setattr(images, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(ValueError, match="pixel limit"):
        build_metric_bev(bundle, bundle_dir, tmp_path / "bev2.png", bounds_xy_m=[0.1, 0.4, -0.15, 0.15], px_per_m=200)
    assert reads == []


def test_bev_total_decode_budget(tmp_path: Path, monkeypatch):
    from rebot_companion.real2sim import images
    from rebot_companion.real2sim.bev import build_metric_bev

    bundle, bundle_dir, _ = _image_bundle(tmp_path, n_frames=3, shared_image=False)
    monkeypatch.setattr(images, "MAX_TOTAL_DECODED_PIXELS", 2 * 64 * 48)
    with pytest.raises(ValueError, match="pixel budget"):
        build_metric_bev(bundle, bundle_dir, tmp_path / "bev.png", bounds_xy_m=[0.1, 0.4, -0.15, 0.15], px_per_m=200)


# ---- robot mount transform in collision verification --------------------------------

_HIT_ROBOT_XML = (
    '<mujoco model="mini_arm">'
    "<worldbody>"
    '<body name="base_link" pos="0.0 0.0 0.04">'
    '<geom name="base_geom" type="box" size="0.02 0.02 0.02"/>'
    '<body name="arm_link" pos="0.24 0.0 0.0">'
    '<joint name="j1" type="hinge" axis="0 0 1"/>'
    '<geom name="arm_geom" type="box" size="0.03 0.03 0.03"/>'
    "</body>"
    "</body>"
    "</worldbody>"
    "</mujoco>"
)


def _mounted_pack(tmp_path: Path, name: str, box_xy: tuple[float, float], robot) -> Path:
    spec = SceneSpec(
        id="mount_scene",
        table_z=0.0,
        robots=[robot],
        objects=[
            SceneObjectSpec(
                id="target_box",
                kind="box",
                size_m=[0.08, 0.08, 0.08],
                pose=[box_xy[0], box_xy[1], 0.0, 0.0, 0.0, 0.0],
                pose_anchor="bottom",
                fixed=True,
            )
        ],
    )
    return compile_mujoco_scene_pack(spec, tmp_path / name)


def test_verify_collision_uses_fixed_mount_offset_and_yaw(tmp_path: Path):
    import math

    from rebot_companion.real2sim.spec import SceneRobotSpec

    robot_xml = tmp_path / "robot.xml"
    robot_xml.write_text(_HIT_ROBOT_XML, encoding="utf-8")

    # Mount at x=0.30: the arm link sits at world x=0.54 and overlaps a box at x=0.55.
    pack = _mounted_pack(
        tmp_path, "offset", (0.55, 0.0), SceneRobotSpec(id="arm", base_pose=[0.30, 0.0, 0.0, 0.0, 0.0, 0.0])
    )
    rep = verify_scene_pack(pack, duration_s=0.05, robot_xml=robot_xml)
    assert rep.ok is False
    assert [(c["robot_geom"], c["scene_geom"]) for c in rep.robot_collisions] == [("arm_geom", "target_box")]
    # At identity (old behaviour) the same robot would be reported clear.
    import numpy as np

    rep_identity = verify_scene_pack(pack, duration_s=0.05, robot_xml=robot_xml, robot_base_to_world=np.eye(4))
    assert rep_identity.robot_collisions == []

    # Yaw 90 deg: the arm link points along world +y.
    pack_yaw = _mounted_pack(
        tmp_path, "yaw", (0.0, 0.25), SceneRobotSpec(id="arm", base_pose=[0.0, 0.0, 0.0, 0.0, 0.0, math.pi / 2])
    )
    rep_yaw = verify_scene_pack(pack_yaw, duration_s=0.05, robot_xml=robot_xml)
    assert len(rep_yaw.robot_collisions) == 1
    assert rep_yaw.robot_collisions[0]["pos"][1] > 0.15


def test_verify_collision_uses_rail_position_from_capture_bundle(tmp_path: Path):
    from rebot_companion.real2sim.spec import CaptureBundle, CaptureEntry, RobotMountSpec, capture_bundle_to_scene_spec

    robot_xml = tmp_path / "robot.xml"
    robot_xml.write_text(_HIT_ROBOT_XML, encoding="utf-8")
    mount = RobotMountSpec(kind="linear_rail", axis=[0.0, 1.0, 0.0], range_m=[0.0, 0.5])
    bundle = CaptureBundle(
        table_z=0.0,
        robot_mount=mount,
        rail_pos_m=0.30,
        objects=[
            CaptureEntry(
                label="box",
                centroid_m=[0.25, 0.30, 0.04],
                top_z_m=0.08,
                height_m=0.08,
                width_m=0.08,
                length_m=0.08,
            )
        ],
    )
    spec = capture_bundle_to_scene_spec(bundle, scene_id="rail_scene")
    pack = compile_mujoco_scene_pack(spec, tmp_path / "rail_pack")
    rep = verify_scene_pack(pack, duration_s=0.05, robot_xml=robot_xml)
    assert rep.ok is False
    assert rep.robot_collisions and rep.robot_collisions[0]["robot_geom"] == "arm_geom"
    assert rep.robot_collisions[0]["pos"][1] == pytest.approx(0.30, abs=0.05)
