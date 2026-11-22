"""Tests for M2 arm-autonomous capture adapter, CLI ``capture`` subcommand, and E2E pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import trimesh
from fake_armd import HOME, open_arm

from rebot import ArmFaultError
from rebot_companion.real2sim.adapters.rebot_capture import (
    _dedupe_targets,
    box_iou,
    capture_scene_bundle,
)
from rebot_companion.real2sim.adapters.rebot_scene import validate_rebot_scene_pack
from rebot_companion.real2sim.cli import main as real2sim_cli_main
from rebot_companion.real2sim.compile_mujoco import compile_mujoco_scene_pack
from rebot_companion.real2sim.scan2sim import scan_to_sim_asset
from rebot_companion.real2sim.spec import CaptureBundle, capture_bundle_to_scene_spec
from rebot_companion.real2sim.verify import verify_scene_pack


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
            scan_pose="scan",
        )

    assert len(armd.measure_bodies) == 1
    assert armd.action_bodies == []
    assert bundle.method == "single_view_depth"
    assert bundle.scan_pose is None
    assert bundle.table_check["ok"] is True
    assert [o.label for o in bundle.objects] == ["cup", "banana"]
    assert bundle.objects[1].height_m == pytest.approx(0.041)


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


def test_capture_bundle_fields_max_objects_and_snapshot_graceful(armd, tmp_path: Path):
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
    with open_arm(armd) as arm:
        capped = capture_scene_bundle(
            tmp_path / "cap_snap",
            arm=arm,
            scan_pose=None,
            max_objects=2,
            save_snapshot=True,
            snapshot_url="ws://127.0.0.1:1/",
        )
    # Snapshot failure does not fail capture, and max_objects=2 caps measure_multiview calls
    assert capped.snapshot_path is None
    mv_calls = [b for p, b in armd.action_bodies if p.endswith("measure_multiview")]
    assert len(mv_calls) == 2

