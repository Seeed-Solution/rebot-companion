"""Tests for M2 arm-autonomous capture adapter, CLI ``capture`` subcommand, and E2E pipeline."""

from __future__ import annotations

import itertools
import json
import math
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np
import pytest
import trimesh
from fake_armd import HOME, open_arm
from PIL import Image

from rebot import ArmFaultError
from rebot_companion.calibration import HandEyeCalibration
from rebot_companion.real2sim.adapters.rebot_capture import (
    _dedupe_targets,
    box_iou,
    capture_scene_bundle,
)
from rebot_companion.real2sim.adapters.rebot_scene import validate_rebot_scene_pack
from rebot_companion.real2sim.cli import main as real2sim_cli_main
from rebot_companion.real2sim.compile_mujoco import compile_mujoco_scene_pack
from rebot_companion.real2sim.scan2sim import scan_to_sim_asset
from rebot_companion.real2sim.spec import (
    CameraIntrinsics,
    CaptureBundle,
    CaptureFrame,
    RobotMountSpec,
    capture_bundle_to_scene_spec,
)
from rebot_companion.real2sim.verify import verify_scene_pack
from rebot_companion.transforms import Transform


@lru_cache(maxsize=16)
def _make_jpeg_bytes(width: int = 1280, height: int = 720, color: tuple[int, int, int] = (20, 40, 60)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG")
    return buf.getvalue()


_OBS_TS = itertools.count(1)


def _fresh_fields() -> dict:
    """Advancing armd sample timestamp and valid joint feedback, as ``ArmStatus`` carries them."""
    return {"timestamp": float(next(_OBS_TS)), "feedback_valid": True}


def _setup_capture_armd(armd, *, with_scan_pose: bool = True) -> None:
    armd.devplat = True
    armd.measure_multiview_cap = True
    armd.action_duration = 0.05
    if with_scan_pose:
        armd.poses["scan"] = {
            "name": "scan",
            "positions": list(HOME),
            "tcp": None,
            "saved_at_ms": 1,
        }


def _det(label: str, cx: float, cy: float, w: float, h: float, score: float = 0.9) -> dict:
    return {
        "format": "xywh_center",
        "class_name": label,
        "confidence": score,
        "x": cx,
        "y": cy,
        "w": w,
        "h": h,
    }


def _install_multiview_router(armd, by_label: dict[str, dict]):
    """Route ``measure_multiview`` actions on ``FakeArmd`` to per-label measurement payloads or failures."""
    orig_execute = armd.execute_action

    def wrapped(path: str, body: dict):
        if path == "/api/v1/action/measure_multiview":
            lbl = str(body.get("label") or "")
            spec = by_label.get(lbl)
            if callable(spec):
                spec(body)
            elif isinstance(spec, dict):
                armd.action_failure = None
                armd.action_reject = None
                armd.multiview_measurement = spec
        return orig_execute(path, body)

    armd.execute_action = wrapped


# ---- 1. Full E2E against FakeArmd -------------------------------------------


def test_e2e_capture_build_validate_verify_with_asset_and_box_fallback(armd, tmp_path: Path):
    _setup_capture_armd(armd)
    armd.detections = [
        _det("banana", 0.35, 0.50, 0.14, 0.12, 0.94),
        _det("mystery_cube", 0.68, 0.48, 0.12, 0.12, 0.87),
    ]
    _install_multiview_router(
        armd,
        {
            "banana": {
                "method": "motion_stereo",
                "objects": [
                    {
                        "label": "banana",
                        "score": 0.94,
                        "centroid_m": [0.24, 0.10, 0.02],
                        "top_z_m": 0.04,
                        "height_m": 0.04,
                        "width_m": 0.04,
                        "length_m": 0.16,
                        "yaw_deg": 15.0,
                        "n_points": 140,
                        "reproj_rms_px": 0.9,
                        "views_used": 5,
                    }
                ],
                "table_check": {"n_points": 200, "median_abs_mm": 1.3, "p90_abs_mm": 3.4},
                "views": [{"frame_id": 21}, {"frame_id": 22}],
                "why": None,
            },
            "mystery_cube": {
                "method": "motion_stereo",
                "objects": [
                    {
                        "label": "mystery_cube",
                        "score": 0.87,
                        "centroid_m": [0.28, -0.12, 0.025],
                        "top_z_m": 0.05,
                        "height_m": 0.05,
                        "width_m": 0.05,
                        "length_m": 0.05,
                        "yaw_deg": 0.0,
                        "n_points": 110,
                        "reproj_rms_px": 1.1,
                        "views_used": 5,
                    }
                ],
                "table_check": {"n_points": 195, "median_abs_mm": 1.5, "p90_abs_mm": 3.8},
                "views": [{"frame_id": 31}, {"frame_id": 32}],
                "why": None,
            },
        },
    )

    assets_dir = tmp_path / "assets"
    banana_mesh = tmp_path / "banana_mm.stl"
    trimesh.creation.box(extents=[160.0, 40.0, 40.0]).export(banana_mesh)
    scan_to_sim_asset(
        banana_mesh,
        assets_dir,
        asset_id="yellow_banana",
        unit="mm",
        semantic_label="banana",
        collision_method="convex_hull",
    )

    cap_dir = tmp_path / "capture"
    with open_arm(armd) as arm:
        bundle = capture_scene_bundle(cap_dir, arm=arm, scan_pose="scan")

    bundle_file = cap_dir / "capture_bundle.json"
    assert bundle_file.is_file()
    loaded_bundle = CaptureBundle.load_json(bundle_file)
    assert loaded_bundle.to_dict() == bundle.to_dict()
    assert loaded_bundle.method == "motion_stereo"
    assert loaded_bundle.scan_pose == "scan"
    assert loaded_bundle.robot_model == "b601dm"
    assert len(loaded_bundle.objects) == 2
    assert len(loaded_bundle.views) == 4
    assert loaded_bundle.failed_targets == []

    # Scan pose was visited before detections / multiview calls
    action_kinds = [p.rsplit("/", 1)[-1] for p, _ in armd.action_bodies]
    assert action_kinds[0] == "move_to_pose"
    assert action_kinds.count("measure_multiview") == 2

    spec = capture_bundle_to_scene_spec(
        loaded_bundle,
        scene_id="captured_table",
        asset_library_dir=assets_dir,
    )
    assert spec.robots[0].model == "b601dm"
    kinds_by_id = {o.id: o.kind for o in spec.objects}
    assert kinds_by_id == {"banana": "asset", "mystery_cube": "box"}

    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack", asset_library_dir=assets_dir)
    manifest = validate_rebot_scene_pack(pack_dir)
    assert manifest.id == "captured_table"
    assert len(manifest.objects) == 2

    report = verify_scene_pack(pack_dir, duration_s=1.0, table_z=0.0)
    assert report.ok is True, f"Verify failed: {report.issues}"
    assert len(report.bodies) == 2
    for body in report.bodies:
        assert body.ok is True
        assert body.has_nan is False
        assert all(abs(v) < 1e3 for v in body.final_pos)
        assert body.displacement_m < 0.05


# ---- 2. extra_targets + IoU deduplication ------------------------------------


def test_extra_targets_and_iou_deduplication(armd, tmp_path: Path):
    assert box_iou([0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.5, 0.5]) == pytest.approx(1.0)
    assert box_iou([0.0, 0.0, 0.2, 0.2], [0.5, 0.5, 0.7, 0.7]) == pytest.approx(0.0)

    deduped = _dedupe_targets(
        [
            {"label": "yolo_cup", "box_norm": [0.20, 0.20, 0.40, 0.40]},
            {"label": "dup_extra", "box_norm": [0.205, 0.205, 0.405, 0.405]},
            {"label": "distinct_extra", "box_norm": [0.70, 0.60, 0.85, 0.80]},
        ],
        iou_threshold=0.7,
    )
    assert [t["label"] for t in deduped] == ["yolo_cup", "distinct_extra"]

    _setup_capture_armd(armd)
    # YOLO detects cup at [0.2, 0.2, 0.4, 0.4]
    armd.detections = [_det("cup", 0.30, 0.30, 0.20, 0.20, 0.91)]
    _install_multiview_router(
        armd,
        {
            "cup": {
                "method": "motion_stereo",
                "objects": [
                    {
                        "label": "cup",
                        "score": 0.91,
                        "centroid_m": [0.22, 0.08, 0.04],
                        "top_z_m": 0.08,
                        "height_m": 0.08,
                        "width_m": 0.07,
                        "length_m": 0.07,
                        "n_points": 90,
                        "reproj_rms_px": 1.0,
                        "views_used": 5,
                    }
                ],
                "table_check": {"n_points": 120, "median_abs_mm": 1.1},
                "views": [{"frame_id": 11}],
                "why": None,
            },
            "custom_block": {
                "method": "motion_stereo",
                "objects": [
                    {
                        "label": "custom_block",
                        "score": None,
                        "centroid_m": [0.30, -0.10, 0.02],
                        "top_z_m": 0.04,
                        "height_m": 0.04,
                        "width_m": 0.05,
                        "length_m": 0.06,
                        "n_points": 80,
                        "reproj_rms_px": 1.2,
                        "views_used": 5,
                    }
                ],
                "table_check": {"n_points": 130, "median_abs_mm": 1.2},
                "views": [{"frame_id": 12}],
                "why": None,
            },
        },
    )

    extras = [
        # High IoU with YOLO cup -> must be dropped
        {"label": "overlapping_non_yolo", "box_norm": [0.205, 0.205, 0.398, 0.398]},
        # Non-overlapping -> must be measured via measure_multiview
        {"label": "custom_block", "box_norm": [0.65, 0.60, 0.85, 0.80]},
    ]
    with open_arm(armd) as arm:
        bundle = capture_scene_bundle(tmp_path / "cap", arm=arm, extra_targets=extras)

    mv_calls = [b for p, b in armd.action_bodies if p == "/api/v1/action/measure_multiview"]
    assert [b["label"] for b in mv_calls] == ["cup", "custom_block"]
    assert mv_calls[1]["target"] == {"box_norm": [0.65, 0.6, 0.85, 0.8]}
    assert [o.label for o in bundle.objects] == ["cup", "custom_block"]


# ---- 3. Retry on TOO_FEW_POINTS + graceful skip on non-fatal failures --------


def test_retry_too_few_points_and_skip_nonfatal_failures(armd, tmp_path: Path):
    _setup_capture_armd(armd)
    armd.detections = [
        _det("plain_box", 0.30, 0.45, 0.14, 0.14, 0.95),
        _det("edge_cup", 0.88, 0.45, 0.10, 0.10, 0.88),
        _det("far_mug", 0.55, 0.85, 0.10, 0.10, 0.80),
    ]

    attempts: dict[str, int] = {}

    def router(body: dict) -> None:
        lbl = str(body.get("label") or "")
        attempts[lbl] = attempts.get(lbl, 0) + 1
        if lbl == "plain_box":
            if attempts[lbl] == 1:
                armd.action_reject = None
                armd.action_failure = ("TOO_FEW_POINTS", "insufficient texture along x")
            else:
                armd.action_reject = None
                armd.action_failure = None
                armd.multiview_measurement = {
                    "method": "motion_stereo",
                    "objects": [
                        {
                            "label": "plain_box",
                            "score": 0.95,
                            "centroid_m": [0.25, 0.0, 0.02],
                            "top_z_m": 0.04,
                            "height_m": 0.04,
                            "width_m": 0.05,
                            "length_m": 0.05,
                            "n_points": 95,
                            "reproj_rms_px": 1.1,
                            "views_used": 5,
                        }
                    ],
                    "table_check": {"n_points": 150, "median_abs_mm": 1.0},
                    "views": [{"frame_id": 41}],
                    "why": None,
                }
        elif lbl == "edge_cup":
            armd.action_reject = None
            armd.action_failure = ("OUT_OF_FRAME", "clipped at image border")
        elif lbl == "far_mug":
            armd.action_failure = None
            armd.action_reject = (422, "IK_UNREACHABLE")

    _install_multiview_router(armd, {"plain_box": router, "edge_cup": router, "far_mug": router})

    with open_arm(armd) as arm:
        bundle = capture_scene_bundle(
            tmp_path / "cap_retry",
            arm=arm,
            motion="orbit",
            axes="x",
            retry_translate_xy=True,
        )

    assert [o.label for o in bundle.objects] == ["plain_box"]
    mv_calls = [
        (b.get("label"), b.get("motion"), b.get("axes"))
        for p, b in armd.action_bodies
        if p.endswith("measure_multiview")
    ]
    # plain_box tried orbit/x, failed TOO_FEW_POINTS, retried translate/xy and succeeded
    assert ("plain_box", "orbit", "x") in mv_calls
    assert ("plain_box", "translate", "xy") in mv_calls

    assert len(bundle.failed_targets) == 2
    assert [(f["label"], f["code"]) for f in bundle.failed_targets] == [
        ("edge_cup", "OUT_OF_FRAME"),
        ("far_mug", "IK_UNREACHABLE"),
    ]


# ---- 4. single_view_only=True path using arm.measure() -----------------------


def test_single_view_only_uses_arm_measure_without_motion(armd, tmp_path: Path):
    _setup_capture_armd(armd, with_scan_pose=False)
    with open_arm(armd, enable=False, park_on_exit=False) as arm:
        bundle = capture_scene_bundle(
            tmp_path / "cap_sv",
            arm=arm,
            single_view_only=True,
            scan_pose=None,
        )

    assert len(armd.measure_bodies) == 1
    assert armd.action_bodies == []
    assert bundle.method == "single_view_depth"
    assert bundle.scan_pose is None
    assert bundle.table_check["ok"] is True
    assert [o.label for o in bundle.objects] == ["cup", "banana"]
    assert bundle.objects[1].height_m == pytest.approx(0.041)

    # single_view_only=True must fail-closed if scan_pose or sweep_poses is provided
    with open_arm(armd, enable=False, park_on_exit=False) as arm:
        with pytest.raises(ValueError, match="scan_pose"):
            capture_scene_bundle(tmp_path / "cap_sv_bad_scan", arm=arm, single_view_only=True, scan_pose="scan")
        with pytest.raises(ValueError, match="sweep_poses"):
            capture_scene_bundle(
                tmp_path / "cap_sv_bad_sweep",
                arm=arm,
                single_view_only=True,
                scan_pose=None,
                sweep_poses=["view_a"],
            )


# ---- 5. Safety negative tests ------------------------------------------------


def test_safety_validation_and_fault_propagation(armd, tmp_path: Path):
    _setup_capture_armd(armd)

    with pytest.raises(ValueError, match="speed_scale"):
        capture_scene_bundle(tmp_path / "bad_speed", speed_scale=0.8)
    with pytest.raises(ValueError, match="speed_scale"):
        capture_scene_bundle(tmp_path / "bad_speed_lo", speed_scale=0.05)
    with pytest.raises(ValueError, match="max_objects"):
        capture_scene_bundle(tmp_path / "bad_max", max_objects=50)
    with pytest.raises(ValueError, match="max_objects"):
        capture_scene_bundle(tmp_path / "bad_max_zero", max_objects=0)

    # Missing scan pose raises ValueError before moving
    with open_arm(armd) as arm:
        with pytest.raises(ValueError, match="missing_pose"):
            capture_scene_bundle(tmp_path / "bad_pose", arm=arm, scan_pose="missing_pose")
    assert armd.action_bodies == []

    # ArmFaultError must propagate immediately without being swallowed or cleared
    with open_arm(armd) as arm:
        armd.detections = [_det("banana", 0.5, 0.5, 0.1, 0.1, 0.9)]
        with armd.lock:
            armd.trigger_fault("ThermalTrip")
        with pytest.raises(ArmFaultError):
            capture_scene_bundle(tmp_path / "fault", arm=arm, scan_pose=None)


# ---- 6. CLI E2E test ---------------------------------------------------------


def test_cli_capture_build_verify_e2e(armd, tmp_path: Path, monkeypatch, capsys):
    _setup_capture_armd(armd)
    armd.detections = [_det("banana", 0.45, 0.50, 0.14, 0.12, 0.93)]
    _install_multiview_router(
        armd,
        {
            "banana": {
                "method": "motion_stereo",
                "objects": [
                    {
                        "label": "banana",
                        "score": 0.93,
                        "centroid_m": [0.25, 0.04, 0.02],
                        "top_z_m": 0.04,
                        "height_m": 0.04,
                        "width_m": 0.04,
                        "length_m": 0.16,
                        "yaw_deg": 10.0,
                        "n_points": 145,
                        "reproj_rms_px": 0.8,
                        "views_used": 5,
                    }
                ],
                "table_check": {"n_points": 210, "median_abs_mm": 1.2, "p90_abs_mm": 3.5},
                "views": [{"frame_id": 21}, {"frame_id": 22}],
                "why": None,
            }
        },
    )

    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    parsed = urlsplit(armd.url)
    out_dir = tmp_path / "cli_cap"
    pack_dir = tmp_path / "cli_pack"

    rc = real2sim_cli_main(
        [
            "capture",
            "--output",
            str(out_dir),
            "--host",
            parsed.hostname or "127.0.0.1",
            "--port",
            str(parsed.port),
            "--scan-pose",
            "scan",
            "--speed-scale",
            "0.3",
            "--build-pack",
            str(pack_dir),
            "--scene-id",
            "cli_table_scene",
            "--verify",
        ]
    )

    captured = capsys.readouterr()
    assert rc == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["bundle"]["method"] == "motion_stereo"
    assert len(payload["bundle"]["objects"]) == 1
    assert payload["pack"]["scene_id"] == "cli_table_scene"
    assert payload["verify"]["ok"] is True
    assert (out_dir / "capture_bundle.json").is_file()
    assert (pack_dir / "world.xml").is_file()


def test_capture_bundle_fields_max_objects_and_snapshot_propagation(armd, tmp_path: Path, monkeypatch):
    # Backwards-compatible robot_model validation & propagation
    with pytest.raises(ValueError, match="robot_model"):
        CaptureBundle(robot_model="bad/model")

    bundle = CaptureBundle(robot_model="so_arm101", scan_pose="table_top")
    spec = capture_bundle_to_scene_spec(bundle, scene_id="so_scene")
    assert spec.robots[0].model == "so_arm101"

    _setup_capture_armd(armd, with_scan_pose=False)
    armd.detections = [
        _det("obj_a", 0.2, 0.5, 0.1, 0.1, 0.95),
        _det("obj_b", 0.5, 0.5, 0.1, 0.1, 0.90),
        _det("obj_c", 0.8, 0.5, 0.1, 0.1, 0.85),
    ]
    # save_snapshot=False (default) succeeds without touching camera and caps measure_multiview calls
    with open_arm(armd) as arm:
        capped = capture_scene_bundle(
            tmp_path / "cap_no_snap",
            arm=arm,
            scan_pose=None,
            max_objects=2,
        )
    assert capped.snapshot_path is None
    mv_calls = [b for p, b in armd.action_bodies if p.endswith("measure_multiview")]
    assert len(mv_calls) == 2

    # B2: save_snapshot=True failure propagates immediately with zero subsequent motion/measure commands
    def failing_snapshot(*args, **kwargs):
        raise RuntimeError("snapshot camera unreachable")

    monkeypatch.setattr("rebot_companion.snapshot.snapshot_once", failing_snapshot)

    armd.action_bodies.clear()
    armd.measure_bodies.clear()
    with open_arm(armd) as arm:
        with pytest.raises(RuntimeError, match="snapshot camera unreachable"):
            capture_scene_bundle(
                tmp_path / "cap_snap_fail_mv",
                arm=arm,
                scan_pose=None,
                save_snapshot=True,
            )
    assert armd.action_bodies == []

    armd.action_bodies.clear()
    armd.measure_bodies.clear()
    with open_arm(armd, enable=False, park_on_exit=False) as arm:
        with pytest.raises(RuntimeError, match="snapshot camera unreachable"):
            capture_scene_bundle(
                tmp_path / "cap_snap_fail_sv",
                arm=arm,
                scan_pose=None,
                single_view_only=True,
                save_snapshot=True,
            )
    assert armd.measure_bodies == []
    assert armd.action_bodies == []


# ---- 7. Phase A: Calibrated sweep, rotated linear_rail, B2 exit, atomic staging ----


def _write_hand_eye_file(path: Path, setup: str, transform: Transform) -> Path:
    key = "T_cam_to_gripper" if setup == "eye_in_hand" else "T_cam_to_base"
    payload = {
        "setup": setup,
        "result": {key: transform.matrix.tolist()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _write_aruco_conf(path: Path) -> Path:
    path.write_text(
        "\n".join(
            [
                "# Camera intrinsics",
                "CAMERA_WIDTH=1280",
                "CAMERA_HEIGHT=720",
                "FX=912.5",
                "FY=911.25",
                "CX=640.0",
                "CY=360.0",
                "K1=0.01",
                "K2=-0.02",
                "P1=0.001",
                "P2=-0.002",
                "K3=0.003",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_calibrated_sweep_with_rotated_rail_world_transform_and_table_checks(armd, tmp_path: Path, monkeypatch):
    _setup_capture_armd(armd)
    q_view_a = [0.2, 0.3, -0.4, 0.1, -0.2, 0.15, 0.0]
    q_view_b = [-0.25, 0.4, -0.35, -0.1, 0.2, -0.1, 0.0]
    armd.poses["view_a"] = {
        "name": "view_a",
        "positions": list(q_view_a),
        "tcp": None,
        "saved_at_ms": 2,
    }
    armd.poses["view_b"] = {
        "name": "view_b",
        "positions": list(q_view_b),
        "tcp": None,
        "saved_at_ms": 3,
    }

    armd.detections = [_det("banana", 0.45, 0.50, 0.14, 0.12, 0.94)]
    _install_multiview_router(
        armd,
        {
            "banana": {
                "method": "motion_stereo",
                "objects": [
                    {
                        "label": "banana",
                        "score": 0.94,
                        "centroid_m": [0.20, 0.10, 0.02],
                        "top_z_m": 0.04,
                        "height_m": 0.04,
                        "width_m": 0.04,
                        "length_m": 0.16,
                        "yaw_deg": 15.0,
                        "n_points": 140,
                        "reproj_rms_px": 0.9,
                        "views_used": 5,
                    }
                ],
                "table_check": {"n_points": 200, "median_abs_mm": 1.3, "p90_abs_mm": 3.4},
                "views": [{"frame_id": 21}, {"frame_id": 22}],
                "why": None,
            }
        },
    )

    t_cam_to_gripper = Transform.from_translation_euler([0.04, 0.0, 0.05], 0.0, 0.0, 90.0)
    he_path = _write_hand_eye_file(tmp_path / "hand_eye.json", "eye_in_hand", t_cam_to_gripper)
    conf_path = _write_aruco_conf(tmp_path / "aruco-detector.conf")
    mount = RobotMountSpec(
        kind="linear_rail",
        origin_pose=[1.0, 2.0, 0.1, 0.0, 0.0, math.pi / 2.0],
        axis=[1.0, 0.0, 0.0],
        range_m=[0.0, 1.0],
        initial_pos_m=0.0,
    )

    snap_calls = {"n": 0}

    def fake_snapshot_once(url: str = "", **kwargs):
        snap_calls["n"] += 1
        return SimpleNamespace(
            jpeg=_make_jpeg_bytes(1280, 720, (10 + snap_calls["n"], 20, 30)),
            width=1280,
            height=720,
            device_ts_ms=1000 + snap_calls["n"],
            host_rx_ms=2000 + snap_calls["n"],
        )

    monkeypatch.setattr("rebot_companion.snapshot.snapshot_once", fake_snapshot_once)

    out_dir = tmp_path / "calibrated_cap"
    with open_arm(armd) as arm:
        bundle = capture_scene_bundle(
            out_dir,
            arm=arm,
            scan_pose="scan",
            sweep_poses=["view_a", "view_b"],
            hand_eye_path=he_path,
            intrinsics_path=conf_path,
            robot_mount=mount,
            rail_pos_m=0.4,
        )
        arm_schema = arm.schema

    # Verify T_base_to_world = Origin(1, 2, 0.1, yaw=pi/2) @ Translate(0.4 along +X_origin -> +Y_world)
    t_b2w_expected = mount.base_to_world_matrix(0.4)
    assert np.allclose(t_b2w_expected[:3, 3], [1.0, 2.4, 0.1], atol=1e-9)

    # Verify world-frame object transform (centroid_m, top_z_m, yaw_deg)
    # p_base = [0.20, 0.10, 0.02] rotated by +90 deg around Z -> [-0.10, 0.20, 0.02], + [1.0, 2.4, 0.1]
    obj = bundle.objects[0]
    assert obj.centroid_m == pytest.approx([0.90, 2.60, 0.12], abs=1e-6)
    assert obj.top_z_m == pytest.approx(0.14, abs=1e-6)
    assert obj.yaw_deg == pytest.approx(105.0, abs=1e-6)

    # Verify table_checks + backwards-compatible table_check
    assert bundle.table_check == {"n_points": 200, "median_abs_mm": 1.3, "p90_abs_mm": 3.4}
    assert bundle.table_checks == [{"n_points": 200, "median_abs_mm": 1.3, "p90_abs_mm": 3.4}]

    # Verify intrinsics parsed from aruco-detector.conf
    assert bundle.camera_intrinsics is not None
    assert bundle.camera_intrinsics.width == 1280
    assert bundle.camera_intrinsics.fx == pytest.approx(912.5)
    assert bundle.camera_intrinsics.dist == pytest.approx([0.01, -0.02, 0.001, -0.002, 0.003])

    # Verify frames and exact T_cam_to_world independently against target joint vectors
    assert len(bundle.frames) == 2
    he_res = HandEyeCalibration.load_result(he_path)
    for idx, (frame, pose_name, target_q) in enumerate(
        zip(bundle.frames, ["view_a", "view_b"], [q_view_a, q_view_b])
    ):
        assert frame.id == f"frame_{idx:03d}"
        assert frame.image_path.endswith(f"frame_{idx:03d}.jpg")
        assert frame.pose_name == pose_name
        assert frame.rail_pos_m == pytest.approx(0.4)
        assert frame.pose_valid is True
        assert frame.timestamp_source == "device_ts_ms"
        assert frame.joints == pytest.approx(target_q, abs=1e-6)
        assert (out_dir / frame.image_path).read_bytes() == _make_jpeg_bytes(1280, 720, (10 + idx + 1, 20, 30))
        expected_c2b = he_res.cam_to_base(target_q, schema=arm_schema).matrix
        expected_c2w = t_b2w_expected @ expected_c2b
        assert np.allclose(frame.t_base_to_world, t_b2w_expected, atol=1e-6)
        assert np.allclose(frame.t_cam_to_world, expected_c2w, atol=1e-6)
    assert not np.allclose(bundle.frames[0].t_cam_to_world, bundle.frames[1].t_cam_to_world)

    # capture_bundle_to_scene_spec does not double-translate objects and forwards updated mount
    scene_spec = capture_bundle_to_scene_spec(bundle, scene_id="rail_scene")
    assert scene_spec.objects[0].pose[0] == pytest.approx(0.90)
    assert scene_spec.objects[0].pose[1] == pytest.approx(2.60)
    assert scene_spec.objects[0].pose[5] == pytest.approx(math.radians(105.0))
    assert scene_spec.robots[0].mount is not None
    assert scene_spec.robots[0].mount.initial_pos_m == pytest.approx(0.4)


def test_pre_motion_rejections_and_b2_exception_exit_safety(armd, tmp_path: Path, monkeypatch):
    _setup_capture_armd(armd)
    he_e2h = _write_hand_eye_file(tmp_path / "e2h.json", "eye_to_hand", Transform())
    conf_path = _write_aruco_conf(tmp_path / "aruco.conf")
    rail = RobotMountSpec(kind="linear_rail", range_m=[0.0, 1.0], initial_pos_m=0.2)

    # 1. eye_to_hand + linear_rail rejected before moving
    with pytest.raises(ValueError, match="eye_to_hand"):
        capture_scene_bundle(tmp_path / "bad_e2h", hand_eye_path=he_e2h, robot_mount=rail)

    # 2. Both camera_intrinsics and intrinsics_path rejected
    with pytest.raises(ValueError, match="at most one"):
        capture_scene_bundle(
            tmp_path / "bad_intr",
            intrinsics_path=conf_path,
            camera_intrinsics=CameraIntrinsics(width=640, height=480, fx=500.0, fy=500.0, cx=320.0, cy=240.0),
        )

    # 3. Missing scan_pose / sweep_poses rejected before enabling torque or moving (M3)
    from rebot import Arm

    enable_calls: list[int] = []
    orig_enable = Arm.enable

    def tracked_enable(self, *args, **kwargs):
        enable_calls.append(1)
        return orig_enable(self, *args, **kwargs)

    monkeypatch.setattr(Arm, "enable", tracked_enable)
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    parsed = urlsplit(armd.url)
    with pytest.raises(ValueError, match="missing_scan"):
        capture_scene_bundle(
            tmp_path / "bad_scan",
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose="missing_scan",
        )
    assert armd.is_torqued is False
    assert enable_calls == []
    assert armd.action_bodies == []

    with pytest.raises(ValueError, match="missing_sweep"):
        capture_scene_bundle(
            tmp_path / "bad_sweep",
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            sweep_poses=["missing_sweep"],
        )
    # B2 + M3: no enable, no park, no recover, no move_to_pose executed on precheck failure
    assert armd.is_torqued is False
    assert enable_calls == []
    assert armd.action_bodies == []

    park_calls: list[int] = []
    recover_calls: list[int] = []
    orig_park = Arm.park
    orig_recover = Arm.recover

    def tracked_park(self, *args, **kwargs):
        park_calls.append(1)
        return orig_park(self, *args, **kwargs)

    def tracked_recover(self, *args, **kwargs):
        recover_calls.append(1)
        return orig_recover(self, *args, **kwargs)

    monkeypatch.setattr(Arm, "park", tracked_park)
    monkeypatch.setattr(Arm, "recover", tracked_recover)

    # 4. Normal completion when capture_scene_bundle owns Arm DOES park cleanly
    armd.detections = [_det("banana", 0.5, 0.5, 0.1, 0.1, 0.9)]
    _install_multiview_router(
        armd,
        {
            "banana": {
                "method": "motion_stereo",
                "objects": [
                    {
                        "label": "banana",
                        "score": 0.9,
                        "centroid_m": [0.25, 0.0, 0.02],
                        "top_z_m": 0.04,
                        "height_m": 0.04,
                        "width_m": 0.04,
                        "length_m": 0.15,
                        "n_points": 100,
                        "reproj_rms_px": 1.0,
                        "views_used": 5,
                    }
                ],
                "table_check": {"n_points": 100},
                "views": [],
                "why": None,
            }
        },
    )
    capture_scene_bundle(
        tmp_path / "ok_owned",
        host=parsed.hostname or "127.0.0.1",
        port=int(parsed.port),
        scan_pose="scan",
    )
    assert len(park_calls) == 1
    assert len(recover_calls) == 0
    assert armd.action is not None and armd.action["kind"] == "park"
    assert armd.is_torqued is False

    # 5. B2: Runtime failure mid-capture when capture_scene_bundle owns Arm -> zero park/recover/post-fault cmds!
    park_calls.clear()
    recover_calls.clear()
    enable_calls.clear()
    armd.action_bodies.clear()
    armd.measure_bodies.clear()
    event_log: list[str] = []

    def logged_enable(self, *args, **kwargs):
        event_log.append("enable")
        return orig_enable(self, *args, **kwargs)

    def logged_park(self, *args, **kwargs):
        event_log.append("park")
        park_calls.append(1)
        return orig_park(self, *args, **kwargs)

    def logged_recover(self, *args, **kwargs):
        event_log.append("recover")
        recover_calls.append(1)
        return orig_recover(self, *args, **kwargs)

    monkeypatch.setattr(Arm, "enable", logged_enable)
    monkeypatch.setattr(Arm, "park", logged_park)
    monkeypatch.setattr(Arm, "recover", logged_recover)

    orig_execute_action = armd.execute_action

    def logged_execute(path: str, body: dict):
        event_log.append(f"action:{path}")
        return orig_execute_action(path, body)

    monkeypatch.setattr(armd, "execute_action", logged_execute)

    def fault_mid_capture(body: dict) -> None:
        event_log.append("fault:ThermalTrip")
        with armd.lock:
            armd.trigger_fault("ThermalTrip")

    _install_multiview_router(armd, {"banana": fault_mid_capture})
    with pytest.raises(ArmFaultError):
        capture_scene_bundle(
            tmp_path / "fault_owned",
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose="scan",
        )
    assert event_log == [
        "enable",
        "action:/api/v1/action/move_to_pose",
        "fault:ThermalTrip",
        "action:/api/v1/action/measure_multiview",
    ]
    action_paths = [p for p, _ in armd.action_bodies]
    assert action_paths == ["/api/v1/action/move_to_pose"]
    assert armd.state == "Fault"
    assert armd.fault == "ThermalTrip"
    assert armd.measure_bodies == []
    assert len(park_calls) == 0
    assert len(recover_calls) == 0
    assert armd.action is None or armd.action["kind"] != "park"

    # 6. Borrowed-arm exception path: capture_scene_bundle does NOT call park() or close() on caller's arm
    park_calls.clear()
    close_calls: list[int] = []
    session_close_calls: list[int] = []
    orig_close = Arm.close

    def tracked_close(self, *args, **kwargs):
        close_calls.append(1)
        return orig_close(self, *args, **kwargs)

    monkeypatch.setattr(Arm, "close", tracked_close)
    with armd.lock:
        armd.state, armd.fault, armd.is_torqued = "Idle", None, False
    armd.action_bodies.clear()
    with open_arm(armd, park_on_exit=False) as borrowed_arm:
        orig_sess_close = borrowed_arm.session.close

        def tracked_sess_close(*args, **kwargs):
            session_close_calls.append(1)
            return orig_sess_close(*args, **kwargs)

        monkeypatch.setattr(borrowed_arm.session, "close", tracked_sess_close)
        with pytest.raises(ArmFaultError):
            capture_scene_bundle(tmp_path / "fault_borrowed", arm=borrowed_arm, scan_pose="scan")
        assert len(park_calls) == 0
        assert len(close_calls) == 0
        assert len(session_close_calls) == 0
    # Caller's `with` block handles exit cleanup once it exits
    assert len(session_close_calls) == 1


def test_sweep_validation_mutated_specs_resolution_mismatch_and_pose_valid(armd, tmp_path: Path, monkeypatch):
    _setup_capture_armd(armd)
    armd.poses["view_a"] = {"name": "view_a", "positions": list(HOME), "tcp": None, "saved_at_ms": 2}
    armd.detections = []

    # M6: sweep_poses with output_dir=None rejected before connecting or moving
    with pytest.raises(ValueError, match="output_dir"):
        capture_scene_bundle(None, sweep_poses=["view_a"])
    assert armd.action_bodies == []

    # m2: save_snapshot=True with output_dir=None rejected during precheck
    with pytest.raises(ValueError, match="output_dir"):
        capture_scene_bundle(None, save_snapshot=True)

    # M1 + M2: output_dir as regular file and escaping frames symlink rejected before connecting/moving
    file_out = tmp_path / "not_a_dir"
    file_out.write_text("file", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        capture_scene_bundle(file_out)

    outside_dir = tmp_path / "outside_frames"
    outside_dir.mkdir()
    escaped_out = tmp_path / "escaped_out"
    escaped_out.mkdir()
    (escaped_out / "frames").symlink_to(outside_dir)
    with pytest.raises(ValueError, match="symlink"):
        capture_scene_bundle(escaped_out)
    assert armd.action_bodies == []

    # Mutating returned copies does not mutate internal state; direct setter assignment rejects invalid values
    bad_mount = RobotMountSpec()
    bad_mount.origin_pose[3] = 0.1
    assert bad_mount.origin_pose[3] == 0.0
    with pytest.raises(ValueError, match="world-vertical"):
        bad_mount.origin_pose = [0.0, 0.0, 0.0, 0.1, 0.0, 0.0]

    bad_intr = CameraIntrinsics(width=1280, height=720, fx=900.0, fy=900.0, cx=640.0, cy=360.0)
    bad_intr.dist.append(99.0)
    assert bad_intr.dist == []
    with pytest.raises(ValueError, match="dist length"):
        bad_intr.dist = [99.0]
    assert armd.action_bodies == []

    mutated_frame = CaptureFrame(id="frame_000", image_path="frames/run_1/frame_000.jpg")
    mutated_frame.image_path = "../outside.jpg"
    with pytest.raises(ValueError, match="must not contain"):
        CaptureBundle(frames=[mutated_frame])
    with pytest.raises(ValueError, match="must not contain"):
        mutated_frame.to_dict()

    valid_bundle = CaptureBundle(frames=[CaptureFrame(id="frame_000", image_path="frames/run_1/frame_000.jpg")])
    valid_bundle.frames[0].image_path = "../outside.jpg"
    with pytest.raises(ValueError, match="must not contain"):
        valid_bundle.to_dict()

    with pytest.raises(ValueError, match="image_path must be a string"):
        CaptureFrame.from_dict({"id": "frame_000", "image_path": 42})

    # M3 / M4 / M-05: Snapshot dimension mismatch against CameraIntrinsics (even when metadata claims 1280x720)
    intr_1280 = CameraIntrinsics(width=1280, height=720, fx=900.0, fy=900.0, cx=640.0, cy=360.0)
    small_jpeg = _make_jpeg_bytes(640, 360, (10, 20, 30))
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=small_jpeg, width=1280, height=720, device_ts_ms=10, host_rx_ms=20),
    )
    with open_arm(armd) as arm:
        with pytest.raises(ValueError, match="640x360.*1280x720"):
            capture_scene_bundle(
                tmp_path / "res_mismatch",
                arm=arm,
                scan_pose="scan",
                sweep_poses=["view_a"],
                camera_intrinsics=intr_1280,
            )
        with pytest.raises(ValueError, match="640x360.*1280x720"):
            capture_scene_bundle(
                tmp_path / "res_mismatch_init_mv",
                arm=arm,
                scan_pose="scan",
                save_snapshot=True,
                camera_intrinsics=intr_1280,
            )
        with pytest.raises(ValueError, match="640x360.*1280x720"):
            capture_scene_bundle(
                tmp_path / "res_mismatch_init_sv",
                arm=arm,
                scan_pose=None,
                single_view_only=True,
                save_snapshot=True,
                camera_intrinsics=intr_1280,
            )

    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(
            jpeg=small_jpeg,
            width=0,
            height=0,
            device_ts_ms=10,
            host_rx_ms=20,
        ),
    )
    with open_arm(armd) as arm:
        with pytest.raises(ValueError, match="640x360.*1280x720"):
            capture_scene_bundle(
                tmp_path / "res_mismatch_jpeg_fallback",
                arm=arm,
                scan_pose="scan",
                save_snapshot=True,
                camera_intrinsics=intr_1280,
            )

    # M-05: Corrupt / non-JPEG bytes b"OK" rejected even when intrinsics is None or metadata claims 1280x720
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=b"OK", width=1280, height=720, device_ts_ms=10, host_rx_ms=20),
    )
    with open_arm(armd) as arm:
        with pytest.raises(ValueError, match="JPEG"):
            capture_scene_bundle(
                tmp_path / "corrupt_jpeg_with_intr",
                arm=arm,
                scan_pose="scan",
                sweep_poses=["view_a"],
                camera_intrinsics=intr_1280,
            )
        with pytest.raises(ValueError, match="JPEG"):
            capture_scene_bundle(
                tmp_path / "corrupt_jpeg_no_intr",
                arm=arm,
                scan_pose="scan",
                save_snapshot=True,
            )

    # M4 / M5 / M7 / M-06: Missing joints, is_moving=True, moved between obs_before/obs_after,
    # NaN velocities, missing stationary signals, and np.bool_(False)
    valid_jpeg = _make_jpeg_bytes(1280, 720, (50, 60, 70))
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=valid_jpeg, width=1280, height=720, device_ts_ms=10, host_rx_ms=20),
    )
    with open_arm(armd) as arm:
        monkeypatch.setattr(arm, "state", lambda: SimpleNamespace(positions=[], tcp=None, is_moving=False))
        bundle_no_pose = capture_scene_bundle(
            tmp_path / "missing_pose_obs",
            arm=arm,
            scan_pose="scan",
            sweep_poses=["view_a"],
            camera_intrinsics=intr_1280,
        )
        assert bundle_no_pose.frames[0].pose_valid is False

        monkeypatch.setattr(arm, "state", lambda: SimpleNamespace(positions=list(HOME), tcp=None, is_moving=True))
        bundle_moving = capture_scene_bundle(
            tmp_path / "moving_obs",
            arm=arm,
            scan_pose="scan",
            sweep_poses=["view_a"],
            camera_intrinsics=intr_1280,
        )
        assert bundle_moving.frames[0].pose_valid is False

        obs_seq = iter(
            [
                SimpleNamespace(positions=list(HOME), tcp=None, is_moving=False),
                SimpleNamespace(
                    positions=[HOME[0] + 0.01, *HOME[1:]],
                    tcp=None,
                    is_moving=False,
                ),
            ]
        )
        monkeypatch.setattr(arm, "state", lambda: next(obs_seq))
        bundle_drifted = capture_scene_bundle(
            tmp_path / "drifted_obs",
            arm=arm,
            scan_pose="scan",
            sweep_poses=["view_a"],
            camera_intrinsics=intr_1280,
        )
        assert bundle_drifted.frames[0].pose_valid is False

        monkeypatch.setattr(
            arm,
            "state",
            lambda: SimpleNamespace(
                positions=np.array(HOME, dtype=np.float64),
                velocities=np.zeros(len(HOME), dtype=np.float64),
                tcp=None,
                is_moving=np.bool_(False),
                **_fresh_fields(),
            ),
        )
        bundle_ndarray = capture_scene_bundle(
            tmp_path / "ndarray_obs",
            arm=arm,
            scan_pose="scan",
            sweep_poses=["view_a"],
            camera_intrinsics=intr_1280,
        )
        assert bundle_ndarray.frames[0].pose_valid is True
        assert bundle_ndarray.frames[0].joints == pytest.approx(HOME)

        # M-06: NaN velocity fails even if is_moving=False
        monkeypatch.setattr(
            arm,
            "state",
            lambda: SimpleNamespace(
                positions=list(HOME),
                velocities=[0.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0],
                tcp=None,
                is_moving=False,
            ),
        )
        bundle_nan_vel = capture_scene_bundle(
            tmp_path / "nan_vel_obs",
            arm=arm,
            scan_pose="scan",
            sweep_poses=["view_a"],
            camera_intrinsics=intr_1280,
        )
        assert bundle_nan_vel.frames[0].pose_valid is False

        # M-06: missing both is_moving and velocities -> pose_valid=False
        monkeypatch.setattr(
            arm,
            "state",
            lambda: SimpleNamespace(positions=list(HOME), tcp=None),
        )
        bundle_no_stationary = capture_scene_bundle(
            tmp_path / "no_stationary_obs",
            arm=arm,
            scan_pose="scan",
            sweep_poses=["view_a"],
            camera_intrinsics=intr_1280,
        )
        assert bundle_no_stationary.frames[0].pose_valid is False


def test_atomic_staging_preserves_unrelated_files_and_publishes_before_park(armd, tmp_path: Path, monkeypatch):
    _setup_capture_armd(armd)
    armd.poses["view_a"] = {"name": "view_a", "positions": list(HOME), "tcp": None, "saved_at_ms": 2}
    armd.detections = []

    out_dir = tmp_path / "existing_out"
    old_run_dir = out_dir / "frames" / "run_prev"
    old_run_dir.mkdir(parents=True)
    old_frame = old_run_dir / "frame_000.jpg"
    old_frame.write_bytes(b"OLD_FRAME_BYTES")
    sentinel = out_dir / "keep_me.txt"
    sentinel.write_bytes(b"unrelated-user-content-\x00\xff")
    old_bundle = out_dir / "capture_bundle.json"
    old_bundle_text = json.dumps(
        {
            "method": "motion_stereo",
            "objects": [],
            "table_check": {},
            "views": [],
            "why": None,
            "frames": [{"id": "frame_000", "image_path": "frames/run_prev/frame_000.jpg"}],
        }
    )
    old_bundle.write_text(old_bundle_text, encoding="utf-8")

    def failing_snapshot(*args, **kwargs):
        raise RuntimeError("camera stream disconnected")

    monkeypatch.setattr("rebot_companion.snapshot.snapshot_once", failing_snapshot)

    with open_arm(armd) as arm:
        with pytest.raises(RuntimeError, match="camera stream disconnected"):
            capture_scene_bundle(
                out_dir,
                arm=arm,
                scan_pose="scan",
                sweep_poses=["view_a"],
            )

    # Pre-existing files must remain completely untouched; no leftover staging dirs
    assert sentinel.read_bytes() == b"unrelated-user-content-\x00\xff"
    assert old_bundle.read_text(encoding="utf-8") == old_bundle_text
    assert old_frame.read_bytes() == b"OLD_FRAME_BYTES"
    assert sorted(p.name for p in (out_dir / "frames").iterdir()) == ["run_prev"]
    assert [p for p in tmp_path.iterdir() if ".staging." in p.name] == []

    # Successful capture into existing out_dir preserves keep_me.txt byte-for-byte
    new_jpg = _make_jpeg_bytes(1280, 720, (1, 2, 3))
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=new_jpg, width=1280, height=720, device_ts_ms=10, host_rx_ms=20),
    )
    with open_arm(armd) as arm:
        bundle_ok = capture_scene_bundle(
            out_dir,
            arm=arm,
            scan_pose="scan",
            sweep_poses=["view_a"],
        )
    assert sentinel.read_bytes() == b"unrelated-user-content-\x00\xff"
    assert (out_dir / bundle_ok.frames[0].image_path).read_bytes() == new_jpg
    assert CaptureBundle.load_json(old_bundle).frames[0].image_path == bundle_ok.frames[0].image_path

    # M2 + B1: Injected publish failure on owned arm -> zero park(), old bundle & old frame intact, no orphan dir
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    parsed = urlsplit(armd.url)
    import rebot_companion.real2sim.adapters.rebot_capture as cap_mod
    from rebot import Arm

    park_calls: list[int] = []
    orig_park = Arm.park

    def tracked_park(self, *args, **kwargs):
        park_calls.append(1)
        return orig_park(self, *args, **kwargs)

    monkeypatch.setattr(Arm, "park", tracked_park)

    pre_fail_bundle = old_bundle.read_bytes()
    pre_fail_frames = {p.name for p in (out_dir / "frames").iterdir()}

    def fail_write_temp(path, payload):
        raise OSError("simulated disk full")

    monkeypatch.setattr(cap_mod, "_write_json_temp", fail_write_temp)
    with pytest.raises(OSError, match="simulated disk full"):
        capture_scene_bundle(
            out_dir,
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose="scan",
            sweep_poses=["view_a"],
        )
    assert park_calls == []
    assert sentinel.read_bytes() == b"unrelated-user-content-\x00\xff"
    assert old_bundle.read_bytes() == pre_fail_bundle
    assert {p.name for p in (out_dir / "frames").iterdir()} == pre_fail_frames
    assert (out_dir / bundle_ok.frames[0].image_path).read_bytes() == new_jpg

    # m5: 2-pose sweep snapshot failure on 2nd pose with self-owned Arm -> zero park(), staging cleaned, out_dir intact
    armd.poses["view_b"] = {"name": "view_b", "positions": list(HOME), "tcp": None, "saved_at_ms": 3}
    monkeypatch.undo()
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    monkeypatch.setattr(Arm, "park", tracked_park)
    park_calls.clear()
    snap_counter = {"n": 0}
    first_pose_jpg = _make_jpeg_bytes(1280, 720, (4, 5, 6))

    def fail_second_pose_snapshot(url="", **kw):
        snap_counter["n"] += 1
        if snap_counter["n"] == 2:
            raise RuntimeError("camera stream lost on second pose")
        return SimpleNamespace(jpeg=first_pose_jpg, width=1280, height=720, device_ts_ms=10, host_rx_ms=20)

    monkeypatch.setattr("rebot_companion.snapshot.snapshot_once", fail_second_pose_snapshot)
    with pytest.raises(RuntimeError, match="camera stream lost on second pose"):
        capture_scene_bundle(
            out_dir,
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose="scan",
            sweep_poses=["view_a", "view_b"],
        )
    assert park_calls == []
    assert sentinel.read_bytes() == b"unrelated-user-content-\x00\xff"
    assert old_bundle.read_bytes() == pre_fail_bundle
    assert {p.name for p in (out_dir / "frames").iterdir()} == pre_fail_frames
    assert [p for p in tmp_path.iterdir() if ".staging." in p.name] == []

    # B1 / M-02: Interrupt BEFORE os.replace cleans frames/<run_id>; interrupt AFTER os.replace preserves both
    monkeypatch.undo()
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    pre_commit_jpg = _make_jpeg_bytes(1280, 720, (11, 12, 13))
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(
            jpeg=pre_commit_jpg,
            width=1280,
            height=720,
            device_ts_ms=10,
            host_rx_ms=20,
        ),
    )

    def interrupt_before_replace(path, payload):
        raise KeyboardInterrupt("simulated interrupt before os.replace")

    monkeypatch.setattr(cap_mod, "_write_json_temp", interrupt_before_replace)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt before os.replace"):
        capture_scene_bundle(
            out_dir,
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose="scan",
            sweep_poses=["view_a"],
        )
    assert old_bundle.read_bytes() == pre_fail_bundle
    assert {p.name for p in (out_dir / "frames").iterdir()} == pre_fail_frames

    monkeypatch.undo()
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    committed_jpg = _make_jpeg_bytes(1280, 720, (7, 8, 9))
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(
            jpeg=committed_jpg,
            width=1280,
            height=720,
            device_ts_ms=10,
            host_rx_ms=20,
        ),
    )
    import os as os_mod

    orig_os_replace = os_mod.replace

    def interrupt_after_bundle_replace(src, dst):
        orig_os_replace(src, dst)
        if Path(dst).name == "capture_bundle.json":
            raise KeyboardInterrupt("simulated interrupt right after os.replace")

    monkeypatch.setattr(cap_mod.os, "replace", interrupt_after_bundle_replace)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt right after os.replace"):
        capture_scene_bundle(
            out_dir,
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose="scan",
            sweep_poses=["view_a"],
        )
    committed_bundle = CaptureBundle.load_json(old_bundle)
    assert len(committed_bundle.frames) == 1
    committed_frame_path = out_dir / committed_bundle.frames[0].image_path
    assert committed_frame_path.is_file()
    assert committed_frame_path.read_bytes() == committed_jpg

    # M2: park() failure after publish -> bundle already published, exception propagates cleanly
    monkeypatch.undo()
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    after_pub_jpg = _make_jpeg_bytes(1280, 720, (14, 15, 16))
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(
            jpeg=after_pub_jpg,
            width=1280,
            height=720,
            device_ts_ms=10,
            host_rx_ms=20,
        ),
    )

    def failing_park(self, *args, **kwargs):
        raise RuntimeError("park motor fault")

    monkeypatch.setattr(Arm, "park", failing_park)
    with pytest.raises(RuntimeError, match="park motor fault"):
        capture_scene_bundle(
            out_dir,
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose="scan",
            sweep_poses=["view_a"],
        )
    published_after = CaptureBundle.load_json(old_bundle)
    assert (out_dir / published_after.frames[0].image_path).read_bytes() == after_pub_jpg


def test_cli_capture_with_sweep_hand_eye_intrinsics_and_rail(armd, tmp_path: Path, monkeypatch, capsys):
    _setup_capture_armd(armd)
    armd.poses["view_1"] = {"name": "view_1", "positions": list(HOME), "tcp": None, "saved_at_ms": 2}
    armd.detections = []

    he_path = _write_hand_eye_file(tmp_path / "he.json", "eye_in_hand", Transform())
    conf_path = _write_aruco_conf(tmp_path / "cam.conf")
    mount_path = tmp_path / "mount.json"
    mount_path.write_text(
        json.dumps({"kind": "linear_rail", "axis": [0.0, 1.0, 0.0], "range_m": [0.0, 1.0], "initial_pos_m": 0.0}),
        encoding="utf-8",
    )

    cli_jpg = _make_jpeg_bytes(1280, 720, (21, 22, 23))
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=cli_jpg, width=1280, height=720, device_ts_ms=0, host_rx_ms=5000),
    )
    parsed = urlsplit(armd.url)
    out_dir = tmp_path / "cli_sweep_out"

    rc = real2sim_cli_main(
        [
            "capture",
            "--output",
            str(out_dir),
            "--host",
            parsed.hostname or "127.0.0.1",
            "--port",
            str(parsed.port),
            "--sweep-poses",
            "view_1",
            "--hand-eye",
            str(he_path),
            "--intrinsics",
            str(conf_path),
            "--robot-mount",
            str(mount_path),
            "--rail-pos-m",
            "0.25",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["bundle"]["rail_pos_m"] == pytest.approx(0.25)
    assert len(payload["bundle"]["frames"]) == 1
    assert payload["bundle"]["frames"][0]["timestamp_source"] == "host_rx_ms"
    frame0_path = payload["bundle"]["frames"][0]["image_path"]
    assert frame0_path.endswith("frame_000.jpg")
    assert (out_dir / frame0_path).read_bytes() == cli_jpg

    # m5: CLI rejects --single-view-only + --scan-pose even when --no-move is also passed
    rc_bad = real2sim_cli_main(
        [
            "capture",
            "--output",
            str(tmp_path / "cli_bad"),
            "--single-view-only",
            "--scan-pose",
            "scan",
            "--no-move",
        ]
    )
    assert rc_bad != 0
    bad_captured = capsys.readouterr()
    assert "--single-view-only" in bad_captured.err

    # m1: CLI rejects empty tokens in --sweep-poses
    for bad_sweep in (",", "view_1,,view_2"):
        rc_empty_sweep = real2sim_cli_main(
            [
                "capture",
                "--output",
                str(tmp_path / "cli_empty_sweep"),
                "--sweep-poses",
                bad_sweep,
            ]
        )
        assert rc_empty_sweep != 0
        empty_err = capsys.readouterr()
        assert "empty pose name" in empty_err.err


def test_r3_symlink_bundle_dir_fault_mid_and_final_sweep_and_monotonic_ts(armd, tmp_path: Path, monkeypatch):
    from rebot import Arm

    _setup_capture_armd(armd)
    armd.poses["view_a"] = {"name": "view_a", "positions": list(HOME), "tcp": None, "saved_at_ms": 2}
    armd.poses["view_b"] = {"name": "view_b", "positions": list(HOME), "tcp": None, "saved_at_ms": 3}
    armd.poses["view_c"] = {"name": "view_c", "positions": list(HOME), "tcp": None, "saved_at_ms": 4}
    armd.detections = []

    enable_calls: list[int] = []
    park_calls: list[int] = []
    orig_enable = Arm.enable
    orig_park = Arm.park

    def tracked_enable(self, *args, **kwargs):
        enable_calls.append(1)
        return orig_enable(self, *args, **kwargs)

    def tracked_park(self, *args, **kwargs):
        park_calls.append(1)
        return orig_park(self, *args, **kwargs)

    monkeypatch.setattr(Arm, "enable", tracked_enable)
    monkeypatch.setattr(Arm, "park", tracked_park)
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    parsed = urlsplit(armd.url)

    # B-01: capture_bundle.json symlink pointing outside rejected before enable/motion; target untouched
    outside_target = tmp_path / "outside_secret.json"
    outside_target.write_text('{"keep": true}\n', encoding="utf-8")
    sym_out = tmp_path / "sym_bundle_out"
    sym_out.mkdir()
    (sym_out / "capture_bundle.json").symlink_to(outside_target)
    with pytest.raises(ValueError, match="symlink"):
        capture_scene_bundle(
            sym_out,
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose="scan",
        )
    assert enable_calls == []
    assert armd.action_bodies == []
    assert outside_target.read_text(encoding="utf-8") == '{"keep": true}\n'

    # M-01: capture_bundle.json as directory rejected before enable/motion
    dir_out = tmp_path / "dir_bundle_out"
    dir_out.mkdir()
    (dir_out / "capture_bundle.json").mkdir()
    with pytest.raises(ValueError, match="regular file"):
        capture_scene_bundle(
            dir_out,
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose="scan",
        )
    assert enable_calls == []
    assert armd.action_bodies == []

    # B-02: fault in arm.state() during mid-sweep stops immediately with zero subsequent move_to_pose;
    # fault on final frame stops with zero park()
    valid_jpg = _make_jpeg_bytes(1280, 720, (30, 40, 50))
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=valid_jpg, width=1280, height=720, device_ts_ms=10, host_rx_ms=20),
    )
    mid_states = iter(
        [
            SimpleNamespace(
                positions=list(HOME),
                tcp=None,
                is_moving=False,
                safety_state="Fault",
                fault={"code": "ThermalTrip"},
            ),
        ]
    )
    monkeypatch.setattr(Arm, "state", lambda self: next(mid_states))
    armd.action_bodies.clear()
    with pytest.raises(ArmFaultError):
        capture_scene_bundle(
            tmp_path / "fault_mid_sweep",
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose=None,
            sweep_poses=["view_a", "view_b"],
        )
    moved_poses = [b["name"] for p, b in armd.action_bodies if p.endswith("move_to_pose")]
    assert moved_poses == ["view_a"]
    assert park_calls == []

    # Fault on final frame's obs_after stops immediately with zero park()
    final_states = iter(
        [
            SimpleNamespace(
                positions=list(HOME),
                tcp=None,
                is_moving=False,
                safety_state="Armed",
                fault=None,
                is_stopped=False,
            ),
            SimpleNamespace(
                positions=list(HOME),
                tcp=None,
                is_moving=False,
                safety_state="EStop",
                fault=None,
                is_stopped=True,
            ),
        ]
    )
    monkeypatch.setattr(Arm, "state", lambda self: next(final_states))
    armd.action_bodies.clear()
    park_calls.clear()
    with pytest.raises(ArmFaultError):
        capture_scene_bundle(
            tmp_path / "fault_final_sweep",
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose=None,
            sweep_poses=["view_a"],
        )
    assert park_calls == []

    # M-07: non-monotonic device timestamps 100, 90, 95 -> frames 2 & 3 marked pose_valid=False
    monkeypatch.undo()
    ts_iter = iter([100, 90, 95])
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(
            jpeg=valid_jpg,
            width=1280,
            height=720,
            device_ts_ms=next(ts_iter),
            host_rx_ms=500,
        ),
    )
    with open_arm(armd) as arm:
        monkeypatch.setattr(
            arm,
            "state",
            lambda: SimpleNamespace(positions=list(HOME), tcp=None, is_moving=False, **_fresh_fields()),
        )
        bundle_ts = capture_scene_bundle(
            tmp_path / "nonmono_ts",
            arm=arm,
            scan_pose=None,
            sweep_poses=["view_a", "view_b", "view_c"],
        )
    assert [f.pose_valid for f in bundle_ts.frames] == [True, False, False]


def test_r4_capture_and_cli_fixes(armd, tmp_path: Path, monkeypatch, capsys):
    import errno

    import rebot_companion.real2sim.adapters.rebot_capture as cap_mod
    from rebot import Arm

    _setup_capture_armd(armd)
    armd.poses["view_a"] = {"name": "view_a", "positions": list(HOME), "tcp": None, "saved_at_ms": 2}
    armd.poses["view_b"] = {"name": "view_b", "positions": list(HOME), "tcp": None, "saved_at_ms": 3}
    armd.detections = []

    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    parsed = urlsplit(armd.url)

    # B1: CLI with symlink --output must fail and leave symlink target untouched
    sym_target = tmp_path / "cli_sym_target"
    sym_target.mkdir()
    target_keep = sym_target / "sentinel.txt"
    target_keep.write_text("keep", encoding="utf-8")
    sym_output = tmp_path / "cli_sym_link"
    sym_output.symlink_to(sym_target)

    rc_sym = real2sim_cli_main(
        [
            "capture",
            "--output",
            str(sym_output),
            "--host",
            parsed.hostname or "127.0.0.1",
            "--port",
            str(parsed.port),
            "--single-view-only",
            "--no-move",
        ]
    )
    assert rc_sym != 0
    sym_err = capsys.readouterr()
    assert "symlink" in sym_err.err.lower()
    assert sorted(p.name for p in sym_target.iterdir()) == ["sentinel.txt"]
    assert target_keep.read_text(encoding="utf-8") == "keep"
    assert armd.action_bodies == []

    # B2: is_stopped=np.bool_(True), is_moving=False raises ArmFaultError with zero subsequent move_to_pose or park()
    valid_jpg = _make_jpeg_bytes(1280, 720, (30, 40, 50))
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=valid_jpg, width=1280, height=720, device_ts_ms=10, host_rx_ms=20),
    )
    park_calls: list[int] = []
    monkeypatch.setattr(Arm, "park", lambda self, *a, **kw: park_calls.append(1))
    monkeypatch.setattr(
        Arm,
        "state",
        lambda self: SimpleNamespace(
            positions=list(HOME),
            tcp=None,
            is_moving=False,
            is_stopped=np.bool_(True),
            safety_state="Armed",
            fault=None,
        ),
    )
    armd.action_bodies.clear()
    with pytest.raises(ArmFaultError):
        capture_scene_bundle(
            tmp_path / "np_bool_stopped",
            host=parsed.hostname or "127.0.0.1",
            port=int(parsed.port),
            scan_pose=None,
            sweep_poses=["view_a", "view_b"],
        )
    moved_poses = [b["name"] for p, b in armd.action_bodies if p.endswith("move_to_pose")]
    assert moved_poses == ["view_a"]
    assert park_calls == []

    # M1: _publish_capture never deletes pre-existing target_run_dir (both on exists check and on OSError(ENOTEMPTY))
    monkeypatch.undo()
    run_id = "run_" + "a" * 32
    staging_dir = tmp_path / "m1_staging"
    staged_run = staging_dir / "frames" / run_id
    staged_run.mkdir(parents=True)
    (staged_run / "frame_000.jpg").write_bytes(valid_jpg)

    out_dir = tmp_path / "m1_out"
    existing_target = out_dir / "frames" / run_id
    existing_target.mkdir(parents=True)
    existing_file = existing_target / "existing.txt"
    existing_file.write_text("precious", encoding="utf-8")

    bundle_stub = CaptureBundle(method="motion_stereo", objects=[], table_check={}, views=[])
    with pytest.raises(FileExistsError):
        cap_mod._publish_capture(staging_dir, out_dir, bundle_stub, run_id)
    assert existing_target.is_dir()
    assert existing_file.read_text(encoding="utf-8") == "precious"

    def raise_enotempty(src, dst):
        raise OSError(errno.ENOTEMPTY, "Directory not empty")

    # Simulate TOCTOU race where target_run_dir exists at os.replace time
    orig_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda self: False if self == existing_target else orig_exists(self))
    monkeypatch.setattr(cap_mod.os, "replace", raise_enotempty)
    with pytest.raises(OSError) as exc_info:
        cap_mod._publish_capture(staging_dir, out_dir, bundle_stub, run_id)
    assert exc_info.value.errno == errno.ENOTEMPTY
    monkeypatch.undo()
    assert existing_target.is_dir()
    assert existing_file.read_text(encoding="utf-8") == "precious"

    # M2: is_moving="" and no velocities -> pose_valid is False
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=valid_jpg, width=1280, height=720, device_ts_ms=10, host_rx_ms=20),
    )
    with open_arm(armd) as arm:
        monkeypatch.setattr(arm, "state", lambda: SimpleNamespace(positions=list(HOME), tcp=None, is_moving=""))
        bundle_empty_moving = capture_scene_bundle(
            tmp_path / "empty_str_is_moving",
            arm=arm,
            scan_pose=None,
            sweep_poses=["view_a"],
        )
    assert bundle_empty_moving.frames[0].pose_valid is False

    # M3: _extract_joints rejects bytes/str/bool/complex inputs before float()
    with pytest.raises(ValueError):
        cap_mod._extract_joints(SimpleNamespace(positions=b"123"))
    with pytest.raises(ValueError):
        cap_mod._extract_joints(SimpleNamespace(positions="123"))
    with pytest.raises(ValueError):
        cap_mod._extract_joints(SimpleNamespace(positions=[True, 0.0]))
    with pytest.raises(ValueError):
        cap_mod._extract_joints(SimpleNamespace(positions=[np.bool_(False), 0.0]))
    with pytest.raises(ValueError):
        cap_mod._extract_joints(SimpleNamespace(positions=[1 + 2j, 0.0]))

    # m1: truncated JPEG with valid SOI+SOF header but missing scan data is rejected
    sof_only_jpeg = (
        b"\xff\xd8"
        b"\xff\xc0\x00\x11\x08\x02\xd0\x05\x00\x03\x01\x11\x00\x02\x11\x01\x03\x11\x01"
        b"\xff\xd9"
    )
    with pytest.raises(ValueError, match="JPEG|decode"):
        cap_mod._jpeg_dimensions(sof_only_jpeg)
    with pytest.raises(ValueError, match="JPEG|decode"):
        cap_mod._jpeg_dimensions(valid_jpg[: len(valid_jpg) // 2])


def test_r5_hand_eye_raw_se3_complex_vel_mapping_joints_and_obs_freshness(armd, tmp_path: Path, monkeypatch):
    import rebot_companion.real2sim.adapters.rebot_capture as cap_mod
    from rebot import Arm

    _setup_capture_armd(armd)
    armd.poses["view_a"] = {"name": "view_a", "positions": list(HOME), "tcp": None, "saved_at_ms": 2}
    armd.detections = []

    enable_calls: list[int] = []
    orig_enable = Arm.enable

    def tracked_enable(self, *args, **kwargs):
        enable_calls.append(1)
        return orig_enable(self, *args, **kwargs)

    monkeypatch.setattr(Arm, "enable", tracked_enable)
    monkeypatch.setattr("rebot._http.default_transport", armd.transport)
    parsed = urlsplit(armd.url)

    # 1. Raw hand-eye SE(3) validation rejects diag(2, 1, 1, 7) before load_result() and before moving the arm
    corrupt_mat = np.diag([2.0, 1.0, 1.0, 7.0]).tolist()
    bad_he_result = tmp_path / "bad_he_result.json"
    bad_he_result.write_text(
        json.dumps({"setup": "eye_in_hand", "result": {"T_cam_to_gripper": corrupt_mat}}),
        encoding="utf-8",
    )
    bad_he_legacy = tmp_path / "bad_he_legacy.json"
    bad_he_legacy.write_text(
        json.dumps({"setup": "eye_to_hand", "transform": {"matrix": corrupt_mat}}),
        encoding="utf-8",
    )
    bad_he_raw_matrix = tmp_path / "bad_he_matrix.json"
    bad_he_raw_matrix.write_text(
        json.dumps({"setup": "eye_to_hand", "matrix": corrupt_mat}),
        encoding="utf-8",
    )

    for bad_he_path in (bad_he_result, bad_he_legacy, bad_he_raw_matrix):
        armd.action_bodies.clear()
        enable_calls.clear()
        with pytest.raises(ValueError, match="hand_eye\\.raw_transform"):
            capture_scene_bundle(
                tmp_path / f"cap_{bad_he_path.stem}",
                host=parsed.hostname or "127.0.0.1",
                port=int(parsed.port),
                scan_pose="scan",
                sweep_poses=["view_a"],
                hand_eye_path=bad_he_path,
            )
        assert enable_calls == []
        assert armd.action_bodies == []

    # 2. Complex velocities (e.g. np.array([2j])) rejected in _obs_is_stationary -> pose_valid is False
    valid_jpg = _make_jpeg_bytes(1280, 720, (33, 44, 55))
    monkeypatch.setattr(
        "rebot_companion.snapshot.snapshot_once",
        lambda url="", **kw: SimpleNamespace(jpeg=valid_jpg, width=1280, height=720, device_ts_ms=10, host_rx_ms=20),
    )
    with open_arm(armd) as arm:
        monkeypatch.setattr(
            arm,
            "state",
            lambda: SimpleNamespace(
                positions=list(HOME),
                velocities=np.array([2j]),
                tcp=None,
                is_moving=False,
            ),
        )
        bundle_complex_vel = capture_scene_bundle(
            tmp_path / "complex_vel_obs",
            arm=arm,
            scan_pose=None,
            sweep_poses=["view_a"],
        )
        assert bundle_complex_vel.frames[0].pose_valid is False

    # 3. _extract_joints rejects mappings/sets/>1D arrays and is reused in hand-eye obs0 precheck
    with pytest.raises(ValueError, match="list, tuple, or 1D ndarray"):
        cap_mod._extract_joints(SimpleNamespace(positions={0: 1.5, 1: 2.5}))
    with pytest.raises(ValueError, match="list, tuple, or 1D ndarray"):
        cap_mod._extract_joints(SimpleNamespace(positions={1.5, 2.5}))
    with pytest.raises(ValueError, match="1D"):
        cap_mod._extract_joints(SimpleNamespace(positions=np.zeros((2, 3), dtype=np.float64)))

    good_he = _write_hand_eye_file(tmp_path / "good_he.json", "eye_in_hand", Transform())
    armd.action_bodies.clear()
    enable_calls.clear()
    with open_arm(armd, enable=False, park_on_exit=False) as arm:
        monkeypatch.setattr(
            arm, "state", lambda: SimpleNamespace(positions={0: 1.5, 1: 2.5}, tcp=None, is_moving=False)
        )
        with pytest.raises(ValueError, match="list, tuple, or 1D ndarray"):
            capture_scene_bundle(
                tmp_path / "mapping_obs0_precheck",
                arm=arm,
                scan_pose=None,
                sweep_poses=["view_a"],
                hand_eye_path=good_he,
            )
    assert armd.action_bodies == []

    # 4. Stale observation (exact same object with ts_ms=1000 returned twice) -> pose_valid is False
    stale_obs = SimpleNamespace(
        positions=list(HOME),
        velocities=[0.0] * len(HOME),
        tcp=None,
        is_moving=False,
        ts_ms=1000,
    )
    with open_arm(armd) as arm:
        monkeypatch.setattr(arm, "state", lambda: stale_obs)
        bundle_stale_obs = capture_scene_bundle(
            tmp_path / "stale_same_obs",
            arm=arm,
            scan_pose=None,
            sweep_poses=["view_a"],
        )
        assert bundle_stale_obs.frames[0].pose_valid is False

        # Distinct objects with non-advancing ts_ms=1000 twice -> pose_valid is False
        nonadv_seq = iter(
            [
                SimpleNamespace(positions=list(HOME), tcp=None, is_moving=False, ts_ms=1000),
                SimpleNamespace(positions=list(HOME), tcp=None, is_moving=False, ts_ms=1000),
            ]
        )
        monkeypatch.setattr(arm, "state", lambda: next(nonadv_seq))
        bundle_nonadv_obs = capture_scene_bundle(
            tmp_path / "nonadv_ts_obs",
            arm=arm,
            scan_pose=None,
            sweep_poses=["view_a"],
        )
        assert bundle_nonadv_obs.frames[0].pose_valid is False

        # Distinct objects with advancing ts_ms and valid feedback -> pose_valid is True
        adv_seq = iter(
            [
                SimpleNamespace(positions=list(HOME), tcp=None, is_moving=False, ts_ms=1000, feedback_valid=True),
                SimpleNamespace(positions=list(HOME), tcp=None, is_moving=False, ts_ms=1020, feedback_valid=True),
            ]
        )
        monkeypatch.setattr(arm, "state", lambda: next(adv_seq))
        bundle_adv_obs = capture_scene_bundle(
            tmp_path / "adv_ts_obs",
            arm=arm,
            scan_pose=None,
            sweep_poses=["view_a"],
        )
        assert bundle_adv_obs.frames[0].pose_valid is True

        # Advancing ArmStatus.timestamp but feedback_valid False (or missing) -> pose_valid is False
        for fv_before, fv_after in ((True, False), (False, True), (None, None)):
            extra_b = {} if fv_before is None else {"feedback_valid": fv_before}
            extra_a = {} if fv_after is None else {"feedback_valid": fv_after}
            fv_seq = iter(
                [
                    SimpleNamespace(positions=list(HOME), tcp=None, is_moving=False, timestamp=5.0, **extra_b),
                    SimpleNamespace(positions=list(HOME), tcp=None, is_moving=False, timestamp=5.1, **extra_a),
                ]
            )
            monkeypatch.setattr(arm, "state", lambda seq=fv_seq: next(seq))
            bundle_fv = capture_scene_bundle(
                tmp_path / f"fv_{fv_before}_{fv_after}",
                arm=arm,
                scan_pose=None,
                sweep_poses=["view_a"],
            )
            assert bundle_fv.frames[0].pose_valid is False

        # Valid feedback but ArmStatus.timestamp not advancing, or no timestamp at all -> pose_valid is False
        for ts_before, ts_after in ((5.0, 5.0), (5.0, 4.9), (None, None)):
            extra_b = {} if ts_before is None else {"timestamp": ts_before}
            extra_a = {} if ts_after is None else {"timestamp": ts_after}
            ts_seq = iter(
                [
                    SimpleNamespace(positions=list(HOME), tcp=None, is_moving=False, feedback_valid=True, **extra_b),
                    SimpleNamespace(positions=list(HOME), tcp=None, is_moving=False, feedback_valid=True, **extra_a),
                ]
            )
            monkeypatch.setattr(arm, "state", lambda seq=ts_seq: next(seq))
            bundle_ts_stale = capture_scene_bundle(
                tmp_path / f"ts_{ts_before}_{ts_after}",
                arm=arm,
                scan_pose=None,
                sweep_poses=["view_a"],
            )
            assert bundle_ts_stale.frames[0].pose_valid is False


