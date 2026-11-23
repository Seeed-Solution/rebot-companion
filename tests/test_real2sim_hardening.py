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


# ---- capture: operator presence on real followers, park after motion ----------------


def _capture_env(armd, monkeypatch, *, follower: str | None):
    """Fake armd with scan + sweep poses; ``Arm.safety`` reports ``follower`` (None: describe fails)."""
    from io import BytesIO
    from types import SimpleNamespace

    from fake_armd import HOME
    from PIL import Image

    from rebot import Arm

    armd.devplat = True
    armd.measure_multiview_cap = True
    armd.action_duration = 0.05
    for i, name in enumerate(("scan", "view_a", "view_b")):
        armd.poses[name] = {"name": name, "positions": list(HOME), "tcp": None, "saved_at_ms": i + 1}
    armd.detections = []
    buf = BytesIO()
    Image.new("RGB", (64, 48), (10, 20, 30)).save(buf, format="JPEG")
    jpeg = buf.getvalue()
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=jpeg, width=64, height=48, device_ts_ms=0, host_rx_ms=1),
    )
    orig_safety = Arm.safety

    def fake_safety(self):
        if follower is None:
            raise RuntimeError("no describe")
        out = dict(orig_safety(self))
        out["device"] = {**out.get("device", {}), "follower": follower}
        return out

    monkeypatch.setattr(Arm, "safety", fake_safety)
    calls = {"enable": 0, "park": 0, "exit_park": 0}
    orig_enable, orig_park, orig_exit_park = Arm.enable, Arm.park, Arm._park_for_exit

    def tracked_enable(self, *a, **kw):
        calls["enable"] += 1
        return orig_enable(self, *a, **kw)

    def tracked_park(self, *a, **kw):
        calls["park"] += 1
        return orig_park(self, *a, **kw)

    def tracked_exit_park(self, *a, **kw):
        calls["exit_park"] += 1
        return orig_exit_park(self, *a, **kw)

    monkeypatch.setattr(Arm, "enable", tracked_enable)
    monkeypatch.setattr(Arm, "park", tracked_park)
    monkeypatch.setattr(Arm, "_park_for_exit", tracked_exit_park)
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    return calls


def _cli_capture_args(armd, out: Path, *extra: str) -> list[str]:
    from urllib.parse import urlsplit

    parsed = urlsplit(armd.url)
    return [
        "capture",
        "--output",
        str(out),
        "--host",
        parsed.hostname or "127.0.0.1",
        "--port",
        str(parsed.port),
        "--no-move",
        "--sweep-poses",
        "view_a",
        "view_b",
        *extra,
    ]


@pytest.mark.parametrize("follower", ["b601dm", None])
def test_cli_capture_refuses_real_or_unknown_follower_without_flag(armd, tmp_path, monkeypatch, capsys, follower):
    from rebot_companion.real2sim.cli import main

    calls = _capture_env(armd, monkeypatch, follower=follower)
    rc = main(_cli_capture_args(armd, tmp_path / "out"))
    err = capsys.readouterr().err
    assert rc != 0
    assert "--i-am-at-the-arm" in err
    assert calls["enable"] == 0
    assert [p for p, _b in armd.action_bodies] == []
    assert not (tmp_path / "out").exists()


def test_cli_capture_real_follower_with_flag_moves_and_parks(armd, tmp_path, monkeypatch, capsys):
    from rebot_companion.real2sim.cli import main

    calls = _capture_env(armd, monkeypatch, follower="b601dm")
    rc = main(_cli_capture_args(armd, tmp_path / "out", "--i-am-at-the-arm"))
    assert rc == 0, capsys.readouterr().err
    assert calls["enable"] == 1
    assert calls["park"] == 1
    assert (tmp_path / "out" / "capture_bundle.json").is_file()


def test_capture_mock_follower_needs_no_flag(armd, tmp_path, monkeypatch):
    from rebot_companion.real2sim.adapters.rebot_capture import capture_scene_bundle

    calls = _capture_env(armd, monkeypatch, follower="mock")
    host, port = armd.url.split("//")[1].split(":")
    bundle = capture_scene_bundle(tmp_path / "out", host=host, port=int(port), scan_pose=None, sweep_poses=["view_a"])
    assert len(bundle.frames) == 1
    assert calls["park"] == 1


def test_capture_provided_arm_refused_on_real_follower(armd, tmp_path, monkeypatch):
    from fake_armd import open_arm

    from rebot_companion.real2sim.adapters.rebot_capture import OperatorPresenceRequired, capture_scene_bundle

    _capture_env(armd, monkeypatch, follower="so-arm101")
    with open_arm(armd) as arm:
        with pytest.raises(OperatorPresenceRequired, match="i-am-at-the-arm"):
            capture_scene_bundle(tmp_path / "out", arm=arm, scan_pose="scan", sweep_poses=["view_a"])
    assert [p for p, _b in armd.action_bodies] == []


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit, OSError])
def test_capture_parks_when_interrupted_after_motion_started(armd, tmp_path, monkeypatch, exc_type):
    """Ctrl+C, SIGTERM (SystemExit via Arm's handler) or a disk/camera error mid-sweep still parks the arm."""
    from rebot_companion.real2sim.adapters.rebot_capture import capture_scene_bundle

    calls = _capture_env(armd, monkeypatch, follower="mock")
    n = {"snap": 0}
    from types import SimpleNamespace

    def failing_snapshot(url="", **kw):
        n["snap"] += 1
        if n["snap"] == 2:
            raise exc_type("interrupted mid-sweep")
        from io import BytesIO

        from PIL import Image

        buf = BytesIO()
        Image.new("RGB", (64, 48)).save(buf, format="JPEG")
        return SimpleNamespace(jpeg=buf.getvalue(), width=64, height=48, device_ts_ms=0, host_rx_ms=1)

    monkeypatch.setattr("rebot_companion.snapshot.snapshot_once", failing_snapshot)
    host, port = armd.url.split("//")[1].split(":")
    with pytest.raises(exc_type):
        capture_scene_bundle(
            tmp_path / "out", host=host, port=int(port), scan_pose=None, sweep_poses=["view_a", "view_b"]
        )
    assert calls["enable"] == 1
    assert calls["exit_park"] == 1
    assert armd.is_torqued is False
    assert not (tmp_path / "out").exists()


def test_capture_parks_when_publish_fails(armd, tmp_path, monkeypatch):
    from rebot_companion.real2sim.adapters import rebot_capture

    calls = _capture_env(armd, monkeypatch, follower="mock")

    def broken_publish(*a, **kw):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(rebot_capture, "_publish_capture", broken_publish)
    host, port = armd.url.split("//")[1].split(":")
    with pytest.raises(OSError, match="No space"):
        rebot_capture.capture_scene_bundle(
            tmp_path / "out", host=host, port=int(port), scan_pose=None, sweep_poses=["view_a"]
        )
    assert calls["exit_park"] == 1
    assert armd.is_torqued is False


def test_capture_no_park_when_refused_before_motion(armd, tmp_path, monkeypatch):
    from rebot_companion.real2sim.adapters.rebot_capture import capture_scene_bundle

    calls = _capture_env(armd, monkeypatch, follower="mock")
    host, port = armd.url.split("//")[1].split(":")
    with pytest.raises(ValueError, match="not found"):
        capture_scene_bundle(tmp_path / "out", host=host, port=int(port), scan_pose=None, sweep_poses=["missing"])
    assert calls["enable"] == 0
    assert calls["park"] == 0
    assert calls["exit_park"] == 0


# ---- .msh vertex budget (WASM pack validators) --------------------------------------


def _msh_bytes(nvert: int, nface: int = 0, *, bad_index: bool = False, nan: bool = False) -> bytes:
    import struct

    verts = [0.0] * (3 * nvert)
    if nan:
        verts[0] = float("nan")
    faces = [0, 1, nvert if bad_index else 2] * nface
    return (
        struct.pack("<4i", nvert, 0, 0, nface)
        + struct.pack(f"<{len(verts)}f", *verts)
        + struct.pack(f"<{len(faces)}i", *faces)
    )


def test_validate_msh_bytes_counts_and_rejects_malformed():
    from rebot_companion.scenes.client import validate_msh_bytes

    assert validate_msh_bytes("ok.msh", _msh_bytes(4, 2)) == 4
    for bad, match in [
        (b"\x00" * 8, "truncated"),
        (_msh_bytes(4, 2)[:-4], "does not match"),
        (_msh_bytes(4, 2, bad_index=True), "out of range"),
        (_msh_bytes(4, 1, nan=True), "non-finite"),
        (__import__("struct").pack("<4i", 0, 0, 0, 0), "invalid counts"),
        (__import__("struct").pack("<4i", 4, 3, 0, 0) + b"\x00" * (4 * 21), "normal/texcoord"),
    ]:
        with pytest.raises(ValueError, match=match):
            validate_msh_bytes("bad.msh", bad)


def _scene_pack_files(mesh_name: str, mesh: bytes) -> dict[str, bytes]:
    import json

    return {
        "scene.json": json.dumps(
            {"id": "msh_scene", "name": "Msh", "world_xml": "world.xml", "robots": ["b601dm"]}
        ).encode(),
        "world.xml": (
            f'<mujoco><asset><mesh name="m" file="{mesh_name}"/></asset>'
            '<worldbody><body name="b"><geom type="mesh" mesh="m"/></body></worldbody></mujoco>'
        ).encode(),
        mesh_name: mesh,
    }


def test_wasm_validators_count_msh_vertices(tmp_path: Path):
    from rebot_companion.real2sim.compile_mujoco import WASM_MAX_TOTAL_VERTICES, _validate_wasm_pack_dir
    from rebot_companion.scenes.client import validate_scene_tool_pack_files

    big = _msh_bytes(WASM_MAX_TOTAL_VERTICES + 1)  # ~1.8 MB: under the 4 MiB per-mesh cap
    assert len(big) < 4 * 1024 * 1024
    with pytest.raises(ValueError, match="vertex limit"):
        validate_scene_tool_pack_files("scene", _scene_pack_files("dense.msh", big))

    pack = tmp_path / "wasm_pack"
    pack.mkdir()
    for rel, data in _scene_pack_files("dense.msh", big).items():
        (pack / rel).write_bytes(data)
    with pytest.raises(ValueError, match="vertex limit"):
        _validate_wasm_pack_dir(pack)

    (pack / "dense.msh").write_bytes(_msh_bytes(8, 4)[:-4])
    with pytest.raises(ValueError, match="does not match"):
        _validate_wasm_pack_dir(pack)
    with pytest.raises(ValueError, match="does not match"):
        validate_scene_tool_pack_files("scene", _scene_pack_files("dense.msh", _msh_bytes(8, 4)[:-4]))

    (pack / "dense.msh").write_bytes(_msh_bytes(8, 4))
    _validate_wasm_pack_dir(pack)
    validate_scene_tool_pack_files("scene", _scene_pack_files("dense.msh", _msh_bytes(8, 4)))


# ---- scan2sim inputs: archives, size, sidecar containment; bounded JSON -------------


def _box_obj_text() -> str:
    import trimesh

    return trimesh.exchange.obj.export_obj(trimesh.creation.box(extents=[0.05, 0.05, 0.05]))


@pytest.mark.parametrize("name", ["scan.zip", "scan.3mf", "scan.tar.gz", "scan.bz2", "scan"])
def test_scan2sim_refuses_archives_and_unknown_formats(tmp_path: Path, name: str):
    import zipfile

    from rebot_companion.real2sim.scan2sim import scan_to_sim_asset

    src = tmp_path / name
    with zipfile.ZipFile(src, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("box.obj", _box_obj_text())
    with pytest.raises(ValueError, match="Unsupported input format"):
        scan_to_sim_asset(src, tmp_path / "assets", asset_id="arch")
    assert not (tmp_path / "assets").exists()


def test_scan2sim_refuses_oversized_input(tmp_path: Path, monkeypatch):
    from rebot_companion.real2sim import scan2sim

    src = tmp_path / "box.obj"
    src.write_text(_box_obj_text(), encoding="utf-8")
    monkeypatch.setattr(scan2sim, "MAX_SCAN_INPUT_BYTES", src.stat().st_size - 1)
    with pytest.raises(ValueError, match="byte limit"):
        scan2sim.scan_to_sim_asset(src, tmp_path / "assets", asset_id="big")


def test_scan2sim_sidecars_confined_to_input_directory(tmp_path: Path):
    from PIL import Image

    from rebot_companion.real2sim.scan2sim import _confined_resolver

    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    (tmp_path / "outside.png").write_bytes(b"secret")
    Image.new("RGB", (4, 4)).save(scan_dir / "tex.png")
    (scan_dir / "link.png").symlink_to(tmp_path / "outside.png")
    src = scan_dir / "box.obj"
    src.write_text(_box_obj_text(), encoding="utf-8")

    res = _confined_resolver(src)
    assert res.get("tex.png") == (scan_dir / "tex.png").read_bytes()
    # ``../outside.png`` falls back to the basename inside the directory, which does not exist there
    for name in ("../outside.png", str(tmp_path / "outside.png"), "link.png"):
        with pytest.raises(FileNotFoundError):
            res.get(name)


def test_scan2sim_obj_with_escaping_mtllib_does_not_read_outside(tmp_path: Path):
    from rebot_companion.real2sim.scan2sim import scan_to_sim_asset

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "evil.mtl").write_text("newmtl m\nmap_Kd secret.png\n", encoding="utf-8")
    from PIL import Image

    Image.new("RGB", (8, 8), (255, 0, 0)).save(outside / "secret.png")
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    src = scan_dir / "box.obj"
    src.write_text("mtllib ../outside/evil.mtl\nusemtl m\n" + _box_obj_text(), encoding="utf-8")
    meta = scan_to_sim_asset(src, tmp_path / "assets", asset_id="mtl_escape", unit="m", collision_method="convex_hull")
    assert meta.texture_file is None


def test_spec_json_reads_are_bounded(tmp_path: Path, monkeypatch):
    from rebot_companion.real2sim import spec as spec_mod

    big = tmp_path / "bundle.json"
    big.write_text('{"frames": []}' + " " * 64, encoding="utf-8")
    monkeypatch.setattr(spec_mod, "MAX_SPEC_JSON_BYTES", 32)
    with pytest.raises(ValueError, match="exceeds 32 bytes"):
        spec_mod.CaptureBundle.load_json(big)
    with pytest.raises(ValueError, match="exceeds 32 bytes"):
        spec_mod.SceneSpec.load_json(big)
    monkeypatch.undo()

    deep = tmp_path / "deep.json"
    deep.write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        spec_mod.CaptureBundle.load_json(deep)
