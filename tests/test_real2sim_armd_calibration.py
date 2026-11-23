"""armd camera calibration -> companion HandEyeResult / CameraIntrinsics (``--calibration-from-armd``)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np
import pytest
from fake_armd import HOME, open_arm
from test_real2sim_capture import _make_jpeg_bytes, _setup_capture_armd

from rebot_companion import kinematics as K
from rebot_companion.calibration import HandEyeCalibration
from rebot_companion.real2sim.adapters import armd_calibration as AC
from rebot_companion.real2sim.adapters.rebot_capture import capture_scene_bundle
from rebot_companion.real2sim.cli import main as real2sim_cli_main

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "armd_calibration_b601dm.json").read_text())


def _rot_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(a.T @ b) - 1.0) / 2.0))))


def _calib(**kw) -> AC.ArmdCameraCalibration:
    return AC.from_documents(FIXTURE["calibration"], FIXTURE["schema"], **kw)


def test_zero_correction_is_urdf_chain():
    q = [0.3, -1.2, -2.0, 1.4, 0.1, 0.5]
    zero = K.parse_kinematic_correction([{}] * 6)
    np.testing.assert_allclose(K.tcp_pose(q, correction=zero).matrix, K.tcp_pose(q).matrix, atol=1e-15)


@pytest.mark.parametrize("view", FIXTURE["views"], ids=lambda v: v["bundle"])
def test_corrected_fk_and_camera_match_armd(view):
    calib = _calib()
    q = view["joints_rad"]
    end = K.tcp_pose_from_joints(q, joint_map=calib.hand_eye.joint_map, correction=calib.hand_eye.kinematics_correction)
    np.testing.assert_allclose(end.translation, view["end_pose"]["xyz_m"], atol=1e-9)
    np.testing.assert_allclose(end.rotation, view["end_pose"]["r"], atol=1e-9)

    t = calib.cam_to_base(q).matrix
    np.testing.assert_allclose(t[:3, 3], view["camera"]["c_m"], atol=1e-9)
    np.testing.assert_allclose(t[:3, :3], view["camera"]["r_base_cam"], atol=1e-9)

    # without armd's kinematic correction the camera is off by about 13 mm / 3 deg on this unit
    t0 = _calib(use_correction=False).cam_to_base(q).matrix
    assert np.linalg.norm(t0[:3, 3] - view["camera"]["c_m"]) > 0.005
    assert _rot_deg(t0[:3, :3], np.asarray(view["camera"]["r_base_cam"])) > 1.0


def test_intrinsics_and_mount_fields():
    calib = _calib()
    intr = FIXTURE["calibration"]["calibration"]["intrinsics"]
    assert (calib.intrinsics.width, calib.intrinsics.height) == (640, 360)
    assert calib.intrinsics.fx == intr["fx"] and calib.intrinsics.cy == intr["cy"]
    assert calib.intrinsics.dist == [intr["k1"], intr["k2"], 0.0, 0.0, 0.0]
    assert calib.table_z_m == pytest.approx(0.0098)
    he = calib.hand_eye
    assert he.setup == "eye_in_hand" and he.tcp_offset_m == (0.0, 0.0, 0.0)
    np.testing.assert_allclose(he.transform.translation, FIXTURE["calibration"]["camera_mount"]["offset_m"])
    # q_end_cam is [w, x, y, z] of R_end_cam (bundle cam_mount.r_end_cam is the same mount)
    r = AC.quat_wxyz_to_matrix(FIXTURE["calibration"]["camera_mount"]["q_end_cam"])
    np.testing.assert_allclose(he.transform.rotation, r, atol=1e-12)


def test_schema_joint_map_wins_and_stored_values_are_fallback():
    doc = copy.deepcopy(FIXTURE["calibration"])
    del doc["camera_mount"], doc["kinematics_correction"]
    doc["calibration"]["kinematics"] = {"joints": FIXTURE["calibration"]["kinematics_correction"]}
    calib = AC.from_documents(doc, FIXTURE["schema"])
    view = FIXTURE["views"][0]
    np.testing.assert_allclose(calib.cam_to_base(view["joints_rad"]).matrix[:3, 3], view["camera"]["c_m"], atol=1e-9)
    # companion's B601-DM default (all offsets 0) matches armd's live schema
    default_pose = calib.hand_eye.cam_to_base(view["joints_rad"], joint_map=K.B601DM_JOINT_MAP).matrix
    np.testing.assert_allclose(default_pose[:3, :3], view["camera"]["r_base_cam"], atol=1e-9)
    # a legacy -pi/2 J6 offset would roll the camera by 90 deg
    legacy_map = K.JointMap(offset_rad=(0.0, 0.0, 0.0, 0.0, 0.0, -math.pi / 2))
    legacy = calib.hand_eye.cam_to_base(view["joints_rad"], joint_map=legacy_map).matrix
    assert _rot_deg(legacy[:3, :3], np.asarray(view["camera"]["r_base_cam"])) == pytest.approx(90.0, abs=0.5)


def test_missing_or_bad_calibration_is_refused():
    doc = copy.deepcopy(FIXTURE["calibration"])
    doc["camera_mount"]["q_end_cam"] = None
    doc["calibration"]["camera_mount"]["q_end_cam"] = None
    with pytest.raises(AC.ArmdCalibrationError, match="no camera calibration"):
        AC.from_documents(doc)
    with pytest.raises(AC.ArmdCalibrationError, match="could not load"):
        AC.from_documents({**FIXTURE["calibration"], "load_error": "bad file"})
    with pytest.raises(AC.ArmdCalibrationError, match="not"):
        AC.from_documents(FIXTURE["calibration"], {**FIXTURE["schema"], "profile_id": "so_arm101"})
    bad = copy.deepcopy(FIXTURE["calibration"])
    bad["kinematics_correction"] = bad["kinematics_correction"][:5]
    with pytest.raises(AC.ArmdCalibrationError, match="6 joints"):
        AC.from_documents(bad)


def test_export_roundtrip_through_load_result(tmp_path: Path):
    calib = _calib()
    paths = calib.export(tmp_path / "exp")
    loaded = HandEyeCalibration.load_result(paths["hand_eye"])
    assert loaded.kinematics_correction == calib.hand_eye.kinematics_correction
    assert loaded.joint_map == calib.hand_eye.joint_map
    for view in FIXTURE["views"]:
        np.testing.assert_allclose(
            loaded.cam_to_base(view["joints_rad"]).matrix, calib.cam_to_base(view["joints_rad"]).matrix, atol=1e-12
        )
    intr = json.loads(Path(paths["intrinsics"]).read_text())
    assert intr["dist"][:2] == calib.intrinsics.dist[:2] and intr["width"] == 640


def _serve(armd) -> None:
    armd.calibration_doc = FIXTURE["calibration"]


def test_capture_sweep_uses_armd_calibration(armd, tmp_path: Path, monkeypatch):
    _setup_capture_armd(armd)
    q_view = [0.37, -1.35, -2.15, 1.48, 0.09, 0.056, 0.0]
    armd.poses["view_a"] = {"name": "view_a", "positions": q_view, "tcp": None, "saved_at_ms": 2}
    armd.detections = []
    _serve(armd)
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    jpg = _make_jpeg_bytes(640, 360, (30, 40, 50))
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=jpg, width=640, height=360, device_ts_ms=0, host_rx_ms=1),
    )
    parsed = urlsplit(armd.url)
    with open_arm(armd) as arm:
        bundle = capture_scene_bundle(
            tmp_path / "cap",
            arm=arm,
            host=parsed.hostname or "127.0.0.1",
            port=parsed.port or 8765,
            scan_pose="scan",
            sweep_poses=["view_a"],
            calibration_from_armd=True,
        )
        schema = arm.schema
    calib = AC.fetch(parsed.hostname or "127.0.0.1", parsed.port or 8765)
    frame = bundle.frames[0]
    assert frame.intrinsics == calib.intrinsics
    assert bundle.camera_intrinsics == calib.intrinsics
    expected = calib.hand_eye.cam_to_base(frame.joints, schema=schema).matrix
    np.testing.assert_allclose(np.asarray(frame.t_cam_to_world), expected, atol=1e-12)

    with pytest.raises(ValueError, match="cannot be combined"):
        capture_scene_bundle(tmp_path / "bad", arm=None, calibration_from_armd=True, camera_intrinsics=calib.intrinsics)


def test_cli_export_and_capture_flag(armd, tmp_path: Path, monkeypatch, capsys):
    _setup_capture_armd(armd)
    armd.poses["view_1"] = {"name": "view_1", "positions": list(HOME), "tcp": None, "saved_at_ms": 2}
    armd.detections = []
    _serve(armd)
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    jpg = _make_jpeg_bytes(640, 360, (1, 2, 3))
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=jpg, width=640, height=360, device_ts_ms=0, host_rx_ms=5),
    )
    parsed = urlsplit(armd.url)
    host_port = ["--host", parsed.hostname or "127.0.0.1", "--port", str(parsed.port)]

    rc = real2sim_cli_main(["export-calibration", "--output", str(tmp_path / "exp"), *host_port])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["armd"]["correction_applied"] is True
    assert HandEyeCalibration.load_result(out["files"]["hand_eye"]).setup == "eye_in_hand"

    rc = real2sim_cli_main(
        ["capture", "--output", str(tmp_path / "cap"), *host_port, "--sweep-poses", "view_1", "--calibration-from-armd"]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["bundle"]["table_z"] == pytest.approx(0.0098)
    assert payload["bundle"]["frames"][0]["t_cam_to_world"] is not None

    rc = real2sim_cli_main(
        ["capture", "--output", str(tmp_path / "c2"), "--calibration-from-armd", "--hand-eye", "x.json"]
    )
    assert rc != 0
    assert "--calibration-from-armd" in capsys.readouterr().err
