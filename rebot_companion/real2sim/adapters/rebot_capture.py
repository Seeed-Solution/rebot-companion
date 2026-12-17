"""Arm-autonomous capture adapter bridging ``rebot.Arm`` measurements into ``CaptureBundle``."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from rebot import (
    ActionFailed,
    Arm,
    ArmCommandRejected,
    ArmFaultError,
    DetectorUnavailable,
    OperatorRequired,
    UnsupportedError,
)
from rebot.detection import make_generation
from rebot_companion.calibration import HandEyeCalibration, HandEyeResult
from rebot_companion.real2sim.adapters.armd_calibration import ArmdCameraCalibration
from rebot_companion.real2sim.adapters.armd_calibration import fetch as fetch_armd_calibration
from rebot_companion.real2sim.spec import (
    CameraIntrinsics,
    CaptureBundle,
    CaptureEntry,
    CaptureFrame,
    RobotMountSpec,
    _sanitize_id,
    validate_se3_matrix,
)

NON_FATAL_MEASURE_CODES = frozenset(
    {
        "TOO_FEW_POINTS",
        "TARGET_LOST",
        "OUT_OF_FRAME",
        "IK_UNREACHABLE",
        "IK_BRANCH_FLIP",
        "WORKSPACE_VIOLATION",
    }
)
FAULT_REJECTION_CODES = frozenset({"FAULT", "FAULT_ACTIVE", "ESTOP", "ESTOP_ACTIVE"})
MAX_SWEEP_POSES = 20
SIM_FOLLOWERS = ("mock", "sim")


class OperatorPresenceRequired(RuntimeError):
    """Raised before motion when armd drives a real arm and the operator did not confirm presence."""


def _armd_follower(arm: Any) -> str | None:
    """``device.follower`` from armd's safety description, or None when unknown."""
    safety = getattr(arm, "safety", None)
    if not callable(safety):
        return None
    try:
        describe = safety()
    except Exception:
        return None
    device = describe.get("device") if isinstance(describe, dict) else None
    follower = device.get("follower") if isinstance(device, dict) else None
    return follower if isinstance(follower, str) else None


def _require_operator_presence(arm: Any, operator_present: bool) -> None:
    follower = _armd_follower(arm)
    if follower in SIM_FOLLOWERS or operator_present:
        return
    raise OperatorPresenceRequired(
        f"armd follower is {follower or 'unknown'} (not mock/sim): capture turns torque on and moves a real arm "
        "through the scan, multi-view and sweep poses. Stand at the arm with a way to cut power and pass "
        "--i-am-at-the-arm (operator_present=True)."
    )


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute axis-aligned 2D IoU for two ``[x0, y0, x1, y1]`` normalized boxes."""
    ax0, ay0, ax1, ay1 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx0, by0, bx1, by1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _dedupe_targets(targets: Sequence[dict[str, Any]], iou_threshold: float = 0.7) -> list[dict[str, Any]]:
    """Keep targets in priority order while dropping overlapping boxes with IoU >= ``iou_threshold``."""
    kept: list[dict[str, Any]] = []
    for candidate in targets:
        box = candidate["box_norm"]
        if any(box_iou(box, prev["box_norm"]) >= iou_threshold for prev in kept):
            continue
        kept.append(candidate)
    return kept


def _validate_finite_range(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number within {lo}..{hi}, got {value!r}")
    f = float(value)
    if not math.isfinite(f) or not lo <= f <= hi:
        raise ValueError(f"{name} must be within {lo}..{hi}, got {value!r}")
    return f


def _validate_box_norm(box: Any, name: str = "box_norm") -> list[float]:
    if not isinstance(box, Sequence) or isinstance(box, (str, bytes)) or len(box) != 4:
        raise ValueError(f"{name} must be [x0, y0, x1, y1], got {box!r}")
    coords = [_validate_finite_range(v, f"{name}[{i}]", 0.0, 1.0) for i, v in enumerate(box)]
    if coords[0] >= coords[2] or coords[1] >= coords[3]:
        raise ValueError(f"{name} must satisfy x0 < x1 and y0 < y1, got {coords!r}")
    return coords


def _normalize_extra_targets(extra_targets: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not extra_targets:
        return []
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(extra_targets):
        if not isinstance(item, dict):
            raise ValueError(f"extra_targets[{idx}] must be a dict, got {type(item).__name__}")
        box = _validate_box_norm(item.get("box_norm"), f"extra_targets[{idx}].box_norm")
        raw_label = item.get("label")
        lbl = str(raw_label).strip() if raw_label is not None else ""
        if not lbl:
            lbl = f"object_{idx + 1}"
        frame_id = item.get("frame_id")
        mv_target: dict[str, Any] = {"box_norm": list(box)}
        if frame_id is not None:
            if isinstance(frame_id, bool) or not isinstance(frame_id, int):
                raise ValueError(f"extra_targets[{idx}].frame_id must be an integer, got {frame_id!r}")
            mv_target["frame_id"] = frame_id
        src = item["generation"] if isinstance(item.get("generation"), dict) else item
        gen = make_generation(src.get("instance_id"), src.get("frame_seq"))
        if gen is not None:  # armd with camera orientation refuses a box without its camera generation
            mv_target["generation"] = gen
        out.append(
            {
                "label": lbl,
                "score": item.get("score"),
                "box_norm": box,
                "frame_id": frame_id,
                "target": mv_target,
            }
        )
    return out


def _normalize_sweep_poses(sweep_poses: Sequence[str] | None) -> list[str]:
    if sweep_poses is None:
        return []
    if not isinstance(sweep_poses, Sequence) or isinstance(sweep_poses, (str, bytes)):
        raise ValueError(f"sweep_poses must be a sequence of pose names, got {type(sweep_poses).__name__}")
    out: list[str] = []
    for idx, item in enumerate(sweep_poses):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"sweep_poses[{idx}] must be a non-empty string, got {item!r}")
        out.append(item.strip())
    if len(out) > MAX_SWEEP_POSES:
        raise ValueError(f"sweep_poses must contain at most {MAX_SWEEP_POSES} poses, got {len(out)}")
    return out


def _load_intrinsics_file(path: str | Path) -> CameraIntrinsics:
    """Load and validate ``CameraIntrinsics`` from JSON or ``/etc/aruco-detector.conf``."""
    p = Path(path).expanduser().resolve()
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json" or text.lstrip().startswith("{"):
        return CameraIntrinsics.from_dict(json.loads(text))

    kv: dict[str, str] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{p}:{lineno}: expected KEY=VALUE line, got {raw_line!r}")
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        kv[key] = val

    required = ("CAMERA_WIDTH", "CAMERA_HEIGHT", "FX", "FY", "CX", "CY")
    missing = [k for k in required if k not in kv]
    if missing:
        raise ValueError(f"{p}: missing required intrinsics keys {missing}")

    def _parse_int(key: str) -> int:
        try:
            return int(kv[key])
        except ValueError as exc:
            raise ValueError(f"{p}: invalid integer for {key}: {kv[key]!r}") from exc

    def _parse_float(key: str) -> float:
        try:
            return float(kv[key])
        except ValueError as exc:
            raise ValueError(f"{p}: invalid float for {key}: {kv[key]!r}") from exc

    dist_keys_4 = ("K1", "K2", "P1", "P2")
    dist_keys_8 = ("K1", "K2", "P1", "P2", "K3", "K4", "K5", "K6")
    present_dist = [k for k in dist_keys_8 if k in kv]
    if not present_dist:
        dist: list[float] = []
    elif any(k not in kv for k in dist_keys_4):
        raise ValueError(f"{p}: partial distortion parameters {present_dist}; expected K1, K2, P1, P2")
    elif any(k in kv for k in ("K4", "K5", "K6")):
        if any(k not in kv for k in dist_keys_8):
            raise ValueError(f"{p}: 8-parameter distortion requires all of {dist_keys_8}")
        dist = [_parse_float(k) for k in dist_keys_8]
    elif "K3" in kv:
        dist = [_parse_float(k) for k in (*dist_keys_4, "K3")]
    else:
        dist = [_parse_float(k) for k in dist_keys_4]

    return CameraIntrinsics(
        width=_parse_int("CAMERA_WIDTH"),
        height=_parse_int("CAMERA_HEIGHT"),
        fx=_parse_float("FX"),
        fy=_parse_float("FY"),
        cx=_parse_float("CX"),
        cy=_parse_float("CY"),
        dist=dist,
    )


def _validate_output_dir_precheck(out_dir_raw: Path) -> None:
    if out_dir_raw.is_symlink():
        raise ValueError(f"output_dir {out_dir_raw} must not be a symlink")
    if out_dir_raw.exists() and not out_dir_raw.is_dir():
        raise ValueError(f"output_dir {out_dir_raw} exists and is not a directory")
    frames_dir = out_dir_raw / "frames"
    if frames_dir.is_symlink():
        raise ValueError(f"output_dir frames path {frames_dir} must not be a symlink")
    if frames_dir.exists() and not frames_dir.is_dir():
        raise ValueError(f"output_dir frames path {frames_dir} exists and is not a directory")
    bundle_path = out_dir_raw / "capture_bundle.json"
    if bundle_path.is_symlink():
        raise ValueError(f"capture_bundle.json path {bundle_path} must not be a symlink")
    if bundle_path.exists() and not bundle_path.is_file():
        raise ValueError(f"capture_bundle.json path {bundle_path} exists and is not a regular file")


def _validate_raw_hand_eye_json(path: str | Path) -> None:
    p = Path(path).expanduser()
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: hand-eye calibration JSON must be an object, got {type(raw).__name__}")

    candidates: list[Any] = []
    res = raw.get("result")
    if isinstance(res, dict):
        for key in ("T_cam_to_base", "T_cam_to_gripper", "matrix"):
            if res.get(key) is not None:
                candidates.append(res[key])
        res_tf = res.get("transform")
        if isinstance(res_tf, dict):
            if res_tf.get("matrix") is not None:
                candidates.append(res_tf["matrix"])
        elif res_tf is not None:
            candidates.append(res_tf)

    raw_tf = raw.get("transform")
    if isinstance(raw_tf, dict):
        if raw_tf.get("matrix") is not None:
            candidates.append(raw_tf["matrix"])
    elif raw_tf is not None:
        candidates.append(raw_tf)

    if raw.get("matrix") is not None:
        candidates.append(raw["matrix"])

    for mat in candidates:
        validate_se3_matrix(mat, "hand_eye.raw_transform")


def _validate_capture_args(
    *,
    output_dir: str | Path | None,
    speed_scale: float,
    max_objects: int,
    min_score: float,
    baseline_m: float,
    views: int | None,
    motion: str | None,
    axes: str | None,
    guard_timeout_s: float,
    table_z: float,
    extra_targets: Sequence[dict[str, Any]] | None,
    single_view_only: bool,
    save_snapshot: bool,
    scan_pose: str | None,
    sweep_poses: Sequence[str] | None,
    hand_eye_path: str | Path | None,
    intrinsics_path: str | Path | None,
    camera_intrinsics: CameraIntrinsics | dict[str, Any] | None,
    robot_mount: RobotMountSpec | dict[str, Any] | None,
    rail_pos_m: float | None,
) -> tuple[
    list[dict[str, Any]],
    list[str],
    HandEyeResult | None,
    CameraIntrinsics | None,
    RobotMountSpec | None,
    float | None,
]:
    _validate_finite_range(speed_scale, "speed_scale", 0.1, 0.5)
    if isinstance(max_objects, bool) or not isinstance(max_objects, int) or not 1 <= max_objects <= 30:
        raise ValueError(f"max_objects must be an integer within 1..30, got {max_objects!r}")
    _validate_finite_range(min_score, "min_score", 0.0, 1.0)
    _validate_finite_range(baseline_m, "baseline_m", 0.03, 0.12)
    if views is not None and (isinstance(views, bool) or not isinstance(views, int) or not 2 <= views <= 5):
        raise ValueError(f"views must be an integer within 2..5, got {views!r}")
    if motion is not None and motion not in ("orbit", "translate"):
        raise ValueError(f"motion must be 'orbit' or 'translate', got {motion!r}")
    if axes is not None and axes not in ("x", "xy"):
        raise ValueError(f"axes must be 'x' or 'xy', got {axes!r}")
    if isinstance(guard_timeout_s, bool) or not isinstance(guard_timeout_s, (int, float)):
        raise ValueError(f"guard_timeout_s must be a positive finite number, got {guard_timeout_s!r}")
    gt = float(guard_timeout_s)
    if not math.isfinite(gt) or gt <= 0.0:
        raise ValueError(f"guard_timeout_s must be > 0, got {guard_timeout_s!r}")
    if isinstance(table_z, bool) or not isinstance(table_z, (int, float)) or not math.isfinite(float(table_z)):
        raise ValueError(f"table_z must be a finite number, got {table_z!r}")

    parsed_sweep = _normalize_sweep_poses(sweep_poses)
    if single_view_only:
        if scan_pose is not None:
            raise ValueError("single_view_only=True cannot be combined with a non-None scan_pose")
        if sweep_poses is not None:
            raise ValueError("single_view_only=True cannot be combined with sweep_poses")
    if parsed_sweep and output_dir is None:
        raise ValueError("sweep_poses requires output_dir so captured frames can be saved")
    if save_snapshot and output_dir is None:
        raise ValueError("save_snapshot=True requires output_dir so snapshot.jpg can be saved")

    if camera_intrinsics is not None and intrinsics_path is not None:
        raise ValueError("Specify at most one of camera_intrinsics and intrinsics_path, not both")

    resolved_intrinsics: CameraIntrinsics | None = None
    if camera_intrinsics is not None:
        if isinstance(camera_intrinsics, CameraIntrinsics):
            resolved_intrinsics = CameraIntrinsics.from_dict(camera_intrinsics.to_dict())
        elif isinstance(camera_intrinsics, dict):
            resolved_intrinsics = CameraIntrinsics.from_dict(camera_intrinsics)
        else:
            raise ValueError(
                f"camera_intrinsics must be CameraIntrinsics or dict, got {type(camera_intrinsics).__name__}"
            )
    elif intrinsics_path is not None:
        resolved_intrinsics = _load_intrinsics_file(intrinsics_path)

    resolved_mount: RobotMountSpec | None = None
    if robot_mount is not None:
        if isinstance(robot_mount, RobotMountSpec):
            resolved_mount = RobotMountSpec.from_dict(robot_mount.to_dict())
        elif isinstance(robot_mount, dict):
            resolved_mount = RobotMountSpec.from_dict(robot_mount)
        else:
            raise ValueError(f"robot_mount must be RobotMountSpec or dict, got {type(robot_mount).__name__}")

    effective_rail_pos: float | None = None
    if rail_pos_m is not None:
        if (
            isinstance(rail_pos_m, bool)
            or not isinstance(rail_pos_m, (int, float))
            or not math.isfinite(float(rail_pos_m))
        ):
            raise ValueError(f"rail_pos_m must be a finite number, got {rail_pos_m!r}")
        if resolved_mount is None:
            raise ValueError("rail_pos_m requires robot_mount with kind='linear_rail'")
        resolved_mount.base_to_world_matrix(float(rail_pos_m))
        effective_rail_pos = float(rail_pos_m)
    elif resolved_mount is not None and resolved_mount.kind == "linear_rail":
        effective_rail_pos = resolved_mount.initial_pos_m

    resolved_hand_eye: HandEyeResult | None = None
    if hand_eye_path is not None:
        _validate_raw_hand_eye_json(hand_eye_path)
        resolved_hand_eye = HandEyeCalibration.load_result(hand_eye_path)
        validate_se3_matrix(resolved_hand_eye.transform.matrix, "hand_eye.transform")
        if (
            resolved_mount is not None
            and resolved_mount.kind == "linear_rail"
            and resolved_hand_eye.setup == "eye_to_hand"
        ):
            raise ValueError("eye_to_hand calibration cannot be combined with a linear_rail mount")

    return (
        _normalize_extra_targets(extra_targets),
        parsed_sweep,
        resolved_hand_eye,
        resolved_intrinsics,
        resolved_mount,
        effective_rail_pos,
    )


def _infer_robot_model(arm: Any) -> str:
    raw_profile = getattr(getattr(arm, "schema", None), "profile_id", None)
    if isinstance(raw_profile, str) and raw_profile.strip():
        return _sanitize_id(raw_profile, fallback="b601dm")
    return "b601dm"


def _resolve_camera_ws_url(arm: Any, host: str, snapshot_url: str | None) -> str:
    if snapshot_url is not None:
        return snapshot_url
    parsed_host = urlsplit(getattr(arm, "url", "") or "").hostname or host
    return f"ws://{parsed_host}:8001/"


def _jpeg_dimensions(jpeg_bytes: bytes) -> tuple[int, int]:
    if not isinstance(jpeg_bytes, (bytes, bytearray, memoryview)) or not jpeg_bytes:
        raise ValueError("Snapshot image bytes are empty")
    data = bytes(jpeg_bytes)
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        raise ValueError("Snapshot bytes are not a valid JPEG (missing SOI magic)")
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("Pillow (PIL) is required to decode snapshot JPEG bytes") from exc

    try:
        with Image.open(BytesIO(data)) as img:
            if img.format != "JPEG":
                raise ValueError(f"Snapshot image format must be JPEG, got {img.format!r}")
            img.load()
            w, h = img.size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid JPEG dimensions {w}x{h}")
            return int(w), int(h)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Unable to decode snapshot JPEG bytes: {exc}") from exc


def _validate_snapshot_resolution(
    snap: Any,
    intrinsics: CameraIntrinsics | None,
    *,
    context: str = "",
) -> None:
    actual_w, actual_h = _jpeg_dimensions(getattr(snap, "jpeg", b""))
    if intrinsics is not None and (actual_w, actual_h) != (intrinsics.width, intrinsics.height):
        where = f" ({context})" if context else ""
        raise ValueError(
            f"Snapshot resolution {actual_w}x{actual_h}{where} does not match CameraIntrinsics "
            f"{intrinsics.width}x{intrinsics.height}"
        )


def _save_snapshot(
    arm: Any,
    host: str,
    staging_dir: Path,
    run_id: str,
    snapshot_url: str | None,
    intrinsics: CameraIntrinsics | None = None,
) -> str:
    from rebot_companion.snapshot import snapshot_once

    ws_url = _resolve_camera_ws_url(arm, host, snapshot_url)
    snap = snapshot_once(url=ws_url)
    _validate_snapshot_resolution(snap, intrinsics, context="initial snapshot")
    run_dir = staging_dir / "frames" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "snapshot.jpg").write_bytes(snap.jpeg)
    return f"frames/{run_id}/snapshot.jpg"


def _write_json_temp(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".capture_bundle.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return Path(tmp_name)


def _publish_capture(staging_dir: Path, out_dir_raw: Path, bundle: CaptureBundle, run_id: str) -> None:
    """Publish staged run artifacts into ``out_dir_raw``, committing at ``os.replace`` of ``capture_bundle.json``."""
    _validate_output_dir_precheck(out_dir_raw)

    out_dir_existed = out_dir_raw.exists()
    out_dir_raw.mkdir(parents=True, exist_ok=True)

    frames_root = out_dir_raw / "frames"
    frames_existed = frames_root.exists()
    staging_run_dir = staging_dir / "frames" / run_id
    target_run_dir = frames_root / run_id
    bundle_path = out_dir_raw / "capture_bundle.json"
    tmp_json: Path | None = None

    moved_ours = False
    # Phase 1: move run frames into exclusive target_run_dir and write temp manifest.
    try:
        if staging_run_dir.is_dir():
            frames_root.mkdir(parents=True, exist_ok=True)
            if target_run_dir.exists() or target_run_dir.is_symlink():
                raise FileExistsError(f"Target run directory already exists: {target_run_dir}")
            os.replace(staging_run_dir, target_run_dir)
            moved_ours = True
        tmp_json = _write_json_temp(bundle_path, bundle.to_dict())
    except BaseException:
        if tmp_json is not None:
            try:
                tmp_json.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            if moved_ours and target_run_dir.exists():
                shutil.rmtree(target_run_dir, ignore_errors=True)
            if not frames_existed and frames_root.is_dir():
                frames_root.rmdir()
            if not out_dir_existed and out_dir_raw.is_dir():
                out_dir_raw.rmdir()
        except OSError:
            pass
        raise

    # Phase 2: commit point — never delete target_run_dir once entering os.replace.
    try:
        os.replace(tmp_json, bundle_path)
    except BaseException:
        try:
            tmp_json.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _record_failure(
    failed_targets: list[dict[str, Any]],
    tgt: dict[str, Any],
    code: str,
    message: str,
) -> None:
    failed_targets.append(
        {
            "label": tgt["label"],
            "box_norm": list(tgt["box_norm"]),
            "code": code,
            "message": message,
        }
    )


def _handle_command_rejected(
    arm: Any,
    exc: ArmCommandRejected,
    tgt: dict[str, Any],
    failed_targets: list[dict[str, Any]],
) -> None:
    if isinstance(exc, OperatorRequired):
        raise exc
    if exc.code in FAULT_REJECTION_CODES or getattr(exc, "safety_state", None) in ("Fault", "EStop"):
        obs = arm.session.latest_observation() if hasattr(arm, "session") else None
        raise ArmFaultError(obs, message=exc.message or str(exc), code=exc.code) from exc
    if exc.code == "EPOCH_MISMATCH" and hasattr(arm, "session"):
        try:
            obs = arm.session.wait_for_observation(timeout=0.5)
        except Exception:
            obs = arm.session.latest_observation()
        if obs is not None and getattr(obs, "is_stopped", False):
            raise ArmFaultError(obs) from exc
        raise exc
    if exc.code not in NON_FATAL_MEASURE_CODES:
        raise exc
    _record_failure(failed_targets, tgt, exc.code, exc.message or str(exc))


def _measure_target_with_retry(
    arm: Any,
    tgt: dict[str, Any],
    *,
    views: int | None,
    baseline_m: float,
    speed_scale: float,
    min_score: float,
    motion: str | None,
    axes: str | None,
    retry_translate_xy: bool,
    failed_targets: list[dict[str, Any]],
) -> Any | None:
    def _call(call_motion: str | None, call_axes: str | None, call_views: int | None) -> Any:
        return arm.measure_multiview(
            label=tgt["label"],
            target=tgt["target"],
            views=call_views,
            baseline_m=baseline_m,
            speed_scale=speed_scale,
            return_to_start=True,
            min_score=min_score,
            motion=call_motion,
            axes=call_axes,
        )

    try:
        return _call(motion, axes, views)
    except (ArmFaultError, OperatorRequired):
        raise
    except ActionFailed as exc:
        if exc.code not in NON_FATAL_MEASURE_CODES:
            raise
        if exc.code == "TOO_FEW_POINTS" and retry_translate_xy and (motion, axes) != ("translate", "xy"):
            retry_views = None if views is not None and views < 3 else views
            try:
                return _call("translate", "xy", retry_views)
            except (ArmFaultError, OperatorRequired):
                raise
            except ActionFailed as retry_exc:
                if retry_exc.code not in NON_FATAL_MEASURE_CODES:
                    raise
                _record_failure(failed_targets, tgt, retry_exc.code, retry_exc.message or str(retry_exc))
                return None
            except ArmCommandRejected as retry_exc:
                _handle_command_rejected(arm, retry_exc, tgt, failed_targets)
                return None
        _record_failure(failed_targets, tgt, exc.code, exc.message or str(exc))
        return None
    except ArmCommandRejected as exc:
        _handle_command_rejected(arm, exc, tgt, failed_targets)
        return None


def _transform_entry_to_world(entry: CaptureEntry, t_base_to_world: np.ndarray) -> CaptureEntry:
    if np.allclose(t_base_to_world, np.eye(4, dtype=np.float64), rtol=0.0, atol=1e-12):
        return entry
    rot = t_base_to_world[:3, :3]
    trans = t_base_to_world[:3, 3]
    mount_yaw_deg = math.degrees(math.atan2(float(rot[1, 0]), float(rot[0, 0])))
    centroid_w = (
        (rot @ np.asarray(entry.centroid_m, dtype=np.float64) + trans).tolist()
        if entry.centroid_m is not None
        else None
    )
    top_z_w = float(entry.top_z_m) + float(trans[2]) if entry.top_z_m is not None else None
    yaw_w = float(entry.yaw_deg) + mount_yaw_deg if entry.yaw_deg is not None else None
    return CaptureEntry(
        label=entry.label,
        score=entry.score,
        centroid_m=centroid_w,
        top_z_m=top_z_w,
        height_m=entry.height_m,
        width_m=entry.width_m,
        length_m=entry.length_m,
        yaw_deg=yaw_w,
        n_points=entry.n_points,
        reproj_rms_px=entry.reproj_rms_px,
        views_used=entry.views_used,
    )


def _extract_tcp_dict(obs: Any) -> dict[str, Any] | None:
    tcp_obj = getattr(obs, "tcp", None)
    if tcp_obj is None:
        return None
    if isinstance(tcp_obj, dict):
        return dict(tcp_obj)
    out: dict[str, Any] = {}
    xyz = getattr(tcp_obj, "xyz_m", None)
    if xyz is not None:
        out["xyz_m"] = [float(v) for v in xyz]
    rpy = getattr(tcp_obj, "rpy_rad", None)
    if rpy is not None:
        out["rpy_rad"] = [float(v) for v in rpy]
    quat = getattr(tcp_obj, "quat_wxyz", None)
    if quat is not None:
        out["quat_wxyz"] = [float(v) for v in quat]
    return out or None


def _check_obs_fault(obs: Any) -> None:
    raw_stopped = getattr(obs, "is_stopped", None)
    if (
        getattr(obs, "safety_state", None) in ("Fault", "EStop")
        or getattr(obs, "fault", None) is not None
        or (isinstance(raw_stopped, (bool, np.bool_)) and bool(raw_stopped))
    ):
        raise ArmFaultError(obs)


def _snapshot_timestamp_source(snap: Any) -> str:
    dev_ts = getattr(snap, "device_ts_ms", None)
    if (
        isinstance(dev_ts, (int, float, np.number))
        and not isinstance(dev_ts, (bool, np.bool_))
        and math.isfinite(float(dev_ts))
        and float(dev_ts) > 0.0
    ):
        return "device_ts_ms"
    host_ts = getattr(snap, "host_rx_ms", None)
    if (
        isinstance(host_ts, (int, float, np.number))
        and not isinstance(host_ts, (bool, np.bool_))
        and math.isfinite(float(host_ts))
        and float(host_ts) > 0.0
    ):
        return "host_rx_ms"
    return "none"


def _extract_joints(obs: Any) -> list[float] | None:
    positions = getattr(obs, "positions", None)
    if positions is None:
        return None
    if isinstance(positions, np.ndarray):
        if (
            positions.ndim != 1
            or positions.dtype == np.bool_
            or positions.dtype.kind in ("b", "S", "U", "c")
            or np.iscomplexobj(positions)
        ):
            raise ValueError(
                "obs.positions must be a 1D real-valued numeric ndarray, "
                f"got shape {positions.shape} dtype {positions.dtype}"
            )
        pos_list = positions.tolist()
    elif isinstance(positions, (list, tuple)):
        pos_list = list(positions)
    else:
        raise ValueError(f"obs.positions must be a list, tuple, or 1D ndarray, not {type(positions).__name__}")
    if len(pos_list) == 0:
        return None
    out: list[float] = []
    for idx, v in enumerate(pos_list):
        if isinstance(
            v, (bool, np.bool_, complex, np.complexfloating, str, bytes, bytearray, memoryview)
        ) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValueError(f"obs.positions[{idx}] must be a real number, got {v!r}")
        out.append(float(v))
    return out


def _obs_sample_stamp(obs: Any) -> float | None:
    # ``ArmStatus.timestamp`` (seconds since armd start) is armd's own sample time.
    for attr in ("timestamp", "ts_ms", "timestamp_ms", "seq", "frame_id"):
        val = getattr(obs, attr, None)
        if (
            val is not None
            and not isinstance(val, (bool, np.bool_))
            and isinstance(val, (int, float, np.integer, np.floating))
        ):
            f = float(val)
            if math.isfinite(f):
                return f
    return None


def _obs_feedback_valid(obs: Any) -> bool:
    """True only when armd marks the observation's joint feedback as valid (``ArmStatus.feedback_valid``)."""
    raw = getattr(obs, "feedback_valid", None)
    return isinstance(raw, (bool, np.bool_)) and bool(raw)


def _obs_is_stationary(obs: Any) -> bool:
    raw_stopped = getattr(obs, "is_stopped", None)
    if (
        getattr(obs, "safety_state", None) in ("Moving", "Fault", "EStop")
        or getattr(obs, "fault", None) is not None
        or (isinstance(raw_stopped, (bool, np.bool_)) and bool(raw_stopped))
    ):
        return False

    has_stationary_signal = False
    raw_is_moving = getattr(obs, "is_moving", None)
    if raw_is_moving is not None:
        if not isinstance(raw_is_moving, (bool, np.bool_)) or bool(raw_is_moving):
            return False
        has_stationary_signal = True

    velocities = getattr(obs, "velocities", None)
    if velocities is not None:
        if isinstance(velocities, np.ndarray):
            if (
                velocities.ndim != 1
                or velocities.dtype == np.bool_
                or velocities.dtype.kind in ("b", "c", "S", "U")
                or np.iscomplexobj(velocities)
            ):
                return False
            vel_list = velocities.tolist()
        elif isinstance(velocities, (list, tuple)):
            vel_list = list(velocities)
        else:
            return False
        if len(vel_list) > 0:
            for v in vel_list:
                if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
                    return False
            vel_arr = np.asarray(vel_list, dtype=np.float64)
            if not np.all(np.isfinite(vel_arr)) or float(np.max(np.abs(vel_arr))) >= 1e-2:
                return False
            has_stationary_signal = True

    return has_stationary_signal


def _capture_sweep_frames(
    arm: Any,
    *,
    sweep_poses: list[str],
    staging_dir: Path | None,
    run_id: str,
    host: str,
    snapshot_url: str | None,
    speed_scale: float,
    hand_eye: HandEyeResult | None,
    intrinsics: CameraIntrinsics | None,
    t_base_to_world: np.ndarray,
    rail_pos_m: float | None,
) -> list[CaptureFrame]:
    from rebot_companion.snapshot import snapshot_once

    ws_url = _resolve_camera_ws_url(arm, host, snapshot_url)
    t_b2w_list = validate_se3_matrix(t_base_to_world, "t_base_to_world").tolist()
    frames_dir = (staging_dir / "frames" / run_id) if staging_dir is not None else None
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)

    frames: list[CaptureFrame] = []
    schema = getattr(arm, "schema", None)
    max_device_ts_ms: float | None = None
    for idx, pose_name in enumerate(sweep_poses):
        arm.feed()
        arm.move_to_pose(pose_name, speed_scale=speed_scale)
        obs_before = arm.state()
        _check_obs_fault(obs_before)
        joints_before = _extract_joints(obs_before)
        tcp = _extract_tcp_dict(obs_before)

        snap = snapshot_once(url=ws_url)
        _validate_snapshot_resolution(snap, intrinsics, context=f"at pose {pose_name!r}")

        obs_after = arm.state()
        if (
            obs_after is obs_before
            and hasattr(arm, "session")
            and hasattr(arm.session, "latest_observation")
            and hasattr(arm.session, "wait_for_observation")
            and obs_before is arm.session.latest_observation()
        ):
            try:
                arm.session.wait_for_observation(timeout=0.5)
                obs_after = arm.state()
            except Exception:
                pass
        _check_obs_fault(obs_after)
        joints_after = _extract_joints(obs_after)
        if tcp is None:
            tcp = _extract_tcp_dict(obs_after)

        before_stamp = _obs_sample_stamp(obs_before)
        after_stamp = _obs_sample_stamp(obs_after)
        # Fresh: a later armd sample (strictly advancing timestamp) taken after the snapshot, and both
        # samples carry valid joint feedback. A missing timestamp or feedback flag does not qualify.
        obs_fresh = (
            obs_after is not obs_before
            and before_stamp is not None
            and after_stamp is not None
            and after_stamp > before_stamp
            and _obs_feedback_valid(obs_before)
            and _obs_feedback_valid(obs_after)
        )

        joints = joints_before if joints_before is not None else joints_after
        joints_match = (
            joints_before is not None
            and joints_after is not None
            and len(joints_before) == len(joints_after)
            and all(math.isfinite(v) for v in joints_before)
            and all(math.isfinite(v) for v in joints_after)
            and bool(np.allclose(joints_before, joints_after, atol=1e-3))
        )

        ts_valid = True
        raw_dev_ts = getattr(snap, "device_ts_ms", None)
        if (
            isinstance(raw_dev_ts, (int, float, np.number))
            and not isinstance(raw_dev_ts, (bool, np.bool_))
            and math.isfinite(float(raw_dev_ts))
            and float(raw_dev_ts) > 0.0
        ):
            dev_ts = float(raw_dev_ts)
            if max_device_ts_ms is not None and dev_ts <= max_device_ts_ms:
                ts_valid = False
            else:
                max_device_ts_ms = dev_ts

        frame_id = f"frame_{idx:03d}"
        image_rel = ""
        if frames_dir is not None:
            (frames_dir / f"{frame_id}.jpg").write_bytes(snap.jpeg)
            image_rel = f"frames/{run_id}/{frame_id}.jpg"

        t_c2w_list: list[list[float]] | None = None
        if hand_eye is not None and (joints is not None or not hand_eye.needs_joints):
            t_c2b = hand_eye.cam_to_base(joints, schema=schema).matrix
            t_c2w = validate_se3_matrix(t_base_to_world @ t_c2b, f"frames[{idx}].t_cam_to_world")
            t_c2w_list = t_c2w.tolist()

        pose_valid = bool(
            joints_match
            and ts_valid
            and obs_fresh
            and _obs_is_stationary(obs_before)
            and _obs_is_stationary(obs_after)
            and (hand_eye is None or t_c2w_list is not None)
        )

        frames.append(
            CaptureFrame(
                id=frame_id,
                image_path=image_rel,
                t_cam_to_world=t_c2w_list,
                t_base_to_world=t_b2w_list,
                rail_pos_m=rail_pos_m,
                intrinsics=intrinsics,
                pose_name=pose_name,
                tcp=tcp,
                joints=joints,
                pose_valid=pose_valid,
                timestamp_source=_snapshot_timestamp_source(snap),
            )
        )
    return frames


def _run_capture(
    arm: Any,
    *,
    staging_dir: Path | None,
    run_id: str,
    host: str,
    scan_pose: str | None,
    sweep_poses: list[str],
    label: str | None,
    min_score: float,
    max_objects: int,
    parsed_extras: list[dict[str, Any]],
    views: int | None,
    baseline_m: float,
    speed_scale: float,
    motion: str | None,
    axes: str | None,
    retry_translate_xy: bool,
    single_view_only: bool,
    save_snapshot: bool,
    snapshot_url: str | None,
    guard_timeout_s: float,
    table_z: float,
    hand_eye: HandEyeResult | None,
    intrinsics: CameraIntrinsics | None,
    robot_mount: RobotMountSpec | None,
    rail_pos_m: float | None,
    enable_before_motion: bool = False,
    operator_present: bool = False,
    on_motion_start: Any | None = None,
) -> CaptureBundle:
    robot_model = _infer_robot_model(arm)
    snapshot_path: str | None = None
    t_base_to_world = (
        robot_mount.base_to_world_matrix(rail_pos_m) if robot_mount is not None else np.eye(4, dtype=np.float64)
    )

    if single_view_only:
        if save_snapshot and staging_dir is not None:
            snapshot_path = _save_snapshot(arm, host, staging_dir, run_id, snapshot_url, intrinsics=intrinsics)
        res = arm.measure(label=label, min_score=min_score)
        entries = [
            _transform_entry_to_world(
                CaptureEntry(
                    label=o.label,
                    score=o.score,
                    height_m=o.height_m,
                    width_m=o.width_m,
                    length_m=o.length_m,
                ),
                t_base_to_world,
            )
            for o in res.objects[:max_objects]
        ]
        table_fit = res.to_dict().get("table_fit", {})
        tc = dict(table_fit) if isinstance(table_fit, dict) else {}
        return CaptureBundle(
            method="single_view_depth",
            objects=entries,
            table_check=tc,
            views=[],
            why=res.why,
            table_z=float(table_z),
            robot_model=robot_model,
            scan_pose=None,
            snapshot_path=snapshot_path,
            failed_targets=[],
            robot_mount=robot_mount,
            rail_pos_m=rail_pos_m,
            camera_intrinsics=intrinsics,
            frames=[],
            table_checks=[tc] if tc else [],
        )

    # Every path below moves the arm (scan pose, multi-view measurement, sweep poses).
    _require_operator_presence(arm, operator_present)

    # Pre-motion pose verification: verify scan_pose and all sweep_poses exist before moving.
    required_poses: list[str] = []
    if scan_pose is not None:
        required_poses.append(scan_pose)
    required_poses.extend(sweep_poses)
    if required_poses:
        poses = arm.poses()
        pose_names = [str(p.get("name", "")) for p in poses if isinstance(p, dict) and p.get("name")]
        missing = [p for p in required_poses if p not in pose_names]
        if missing:
            raise ValueError(f"Pose(s) {missing!r} not found on armd (available: {pose_names})")

    if sweep_poses and hand_eye is not None and hand_eye.needs_joints:
        obs0 = arm.state()
        _check_obs_fault(obs0)
        joints0 = _extract_joints(obs0)
        hand_eye.cam_to_base(joints0, schema=getattr(arm, "schema", None))

    if on_motion_start is not None:
        on_motion_start()
    if enable_before_motion:
        arm.enable()

    arm.guard(guard_timeout_s)

    if scan_pose is not None:
        arm.move_to_pose(scan_pose, speed_scale=speed_scale)

    if save_snapshot and staging_dir is not None:
        snapshot_path = _save_snapshot(arm, host, staging_dir, run_id, snapshot_url, intrinsics=intrinsics)

    try:
        detections = arm.detect(label=label, min_score=min_score)
    except (DetectorUnavailable, UnsupportedError):
        if not parsed_extras:
            raise
        detections = []

    raw_targets: list[dict[str, Any]] = [
        {
            "label": det.label,
            "score": det.score,
            "box_norm": list(det.box_norm),
            "frame_id": det.frame_id,
            "target": det,
        }
        for det in detections
    ]
    raw_targets.extend(parsed_extras)
    targets = _dedupe_targets(raw_targets, iou_threshold=0.7)[:max_objects]

    entries: list[CaptureEntry] = []
    failed_targets: list[dict[str, Any]] = []
    all_views: list[dict[str, Any]] = []
    table_check: dict[str, Any] = {}
    table_checks: list[dict[str, Any]] = []
    last_why: str | None = None

    for tgt in targets:
        arm.feed()
        mv = _measure_target_with_retry(
            arm,
            tgt,
            views=views,
            baseline_m=baseline_m,
            speed_scale=speed_scale,
            min_score=min_score,
            motion=motion,
            axes=axes,
            retry_translate_xy=retry_translate_xy,
            failed_targets=failed_targets,
        )
        if mv is None:
            continue
        if mv.table_check:
            tc = dict(mv.table_check)
            table_check = tc
            table_checks.append(tc)
        if mv.views:
            all_views.extend(dict(v) for v in mv.views)
        if not mv.objects:
            reason = mv.why or "no_measurement"
            last_why = reason
            _record_failure(failed_targets, tgt, reason, reason)
            continue
        for obj in mv.objects:
            entry = CaptureEntry(
                label=obj.label or tgt["label"],
                score=obj.score if obj.score is not None else tgt.get("score"),
                centroid_m=list(obj.centroid_m) if obj.centroid_m is not None else None,
                top_z_m=obj.top_z_m,
                height_m=obj.height_m,
                width_m=obj.width_m,
                length_m=obj.length_m,
                yaw_deg=obj.yaw_deg,
                n_points=obj.n_points,
                reproj_rms_px=obj.reproj_rms_px,
                views_used=obj.views_used,
            )
            entries.append(_transform_entry_to_world(entry, t_base_to_world))

    frames: list[CaptureFrame] = []
    if sweep_poses:
        frames = _capture_sweep_frames(
            arm,
            sweep_poses=sweep_poses,
            staging_dir=staging_dir,
            run_id=run_id,
            host=host,
            snapshot_url=snapshot_url,
            speed_scale=speed_scale,
            hand_eye=hand_eye,
            intrinsics=intrinsics,
            t_base_to_world=t_base_to_world,
            rail_pos_m=rail_pos_m,
        )

    bundle_why = "no_targets" if not targets else (last_why if not entries else None)
    return CaptureBundle(
        method="motion_stereo",
        objects=entries,
        table_check=table_check,
        views=all_views,
        why=bundle_why,
        table_z=float(table_z),
        robot_model=robot_model,
        scan_pose=scan_pose,
        snapshot_path=snapshot_path,
        failed_targets=failed_targets,
        robot_mount=robot_mount,
        rail_pos_m=rail_pos_m,
        camera_intrinsics=intrinsics,
        frames=frames,
        table_checks=table_checks,
    )


def capture_scene_bundle(
    output_dir: str | Path | None = None,
    *,
    arm: Any | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    scan_pose: str | None = "scan",
    label: str | None = None,
    min_score: float = 0.3,
    max_objects: int = 10,
    extra_targets: Sequence[dict[str, Any]] | None = None,
    views: int | None = None,
    baseline_m: float = 0.08,
    speed_scale: float = 0.3,
    motion: str | None = "translate",
    axes: str | None = "xy",
    retry_translate_xy: bool = True,
    single_view_only: bool = False,
    save_snapshot: bool = False,
    snapshot_url: str | None = None,
    guard_timeout_s: float = 120.0,
    table_z: float = 0.0,
    operator_token: str | None = None,
    operator_pin: str | None = None,
    allow_insecure_operator_auth: bool | None = None,
    sweep_poses: Sequence[str] | None = None,
    hand_eye_path: str | Path | None = None,
    intrinsics_path: str | Path | None = None,
    camera_intrinsics: CameraIntrinsics | dict[str, Any] | None = None,
    robot_mount: RobotMountSpec | dict[str, Any] | None = None,
    rail_pos_m: float | None = None,
    operator_present: bool = False,
    calibration_from_armd: bool = False,
    armd_calibration: ArmdCameraCalibration | None = None,
) -> CaptureBundle:
    """Capture a tabletop scene from a live or fake ``rebot-armd`` into a :class:`CaptureBundle`.

    ``calibration_from_armd=True`` reads the camera calibration armd holds (``GET /api/v1/calibration``
    at ``host:port``, :func:`armd_calibration.fetch`) instead of ``hand_eye_path`` / ``intrinsics_path``:
    intrinsics with distortion and an eye_in_hand mount on armd's corrected kinematics, so sweep frames get
    the camera pose armd computes. ``armd_calibration`` passes an already fetched one (implies the flag).

    Unless ``single_view_only``, the capture moves the arm. When armd's follower is not ``mock`` / ``sim``
    (or unknown), ``operator_present=True`` (CLI ``--i-am-at-the-arm``) is required, else
    :class:`OperatorPresenceRequired` is raised before any motion. With an arm opened here, once motion
    has started the arm is parked when the capture ends, also after an error, Ctrl+C or SIGTERM.
    """
    if armd_calibration is not None or calibration_from_armd:
        if hand_eye_path is not None or intrinsics_path is not None or camera_intrinsics is not None:
            raise ValueError(
                "calibration_from_armd cannot be combined with hand_eye_path, intrinsics_path or camera_intrinsics"
            )
        if armd_calibration is None:
            armd_calibration = fetch_armd_calibration(host, port)
        camera_intrinsics = armd_calibration.intrinsics
    (
        parsed_extras,
        parsed_sweep,
        hand_eye,
        resolved_intrinsics,
        resolved_mount,
        effective_rail_pos,
    ) = _validate_capture_args(
        output_dir=output_dir,
        speed_scale=speed_scale,
        max_objects=max_objects,
        min_score=min_score,
        baseline_m=baseline_m,
        views=views,
        motion=motion,
        axes=axes,
        guard_timeout_s=guard_timeout_s,
        table_z=table_z,
        extra_targets=extra_targets,
        single_view_only=single_view_only,
        save_snapshot=save_snapshot,
        scan_pose=scan_pose,
        sweep_poses=sweep_poses,
        hand_eye_path=hand_eye_path,
        intrinsics_path=intrinsics_path,
        camera_intrinsics=camera_intrinsics,
        robot_mount=robot_mount,
        rail_pos_m=rail_pos_m,
    )
    if armd_calibration is not None:
        hand_eye = armd_calibration.hand_eye
    out_dir = Path(os.path.abspath(Path(output_dir).expanduser())) if output_dir is not None else None
    run_id = f"run_{uuid.uuid4().hex}"
    staging_dir: Path | None = None
    if out_dir is not None:
        _validate_output_dir_precheck(out_dir)
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging.", dir=str(out_dir.parent)))

    try:
        if arm is not None:
            bundle = _run_capture(
                arm,
                staging_dir=staging_dir,
                run_id=run_id,
                host=host,
                scan_pose=scan_pose,
                sweep_poses=parsed_sweep,
                label=label,
                min_score=min_score,
                max_objects=max_objects,
                parsed_extras=parsed_extras,
                views=views,
                baseline_m=baseline_m,
                speed_scale=speed_scale,
                motion=motion,
                axes=axes,
                retry_translate_xy=retry_translate_xy,
                single_view_only=single_view_only,
                save_snapshot=save_snapshot,
                snapshot_url=snapshot_url,
                guard_timeout_s=guard_timeout_s,
                table_z=table_z,
                hand_eye=hand_eye,
                intrinsics=resolved_intrinsics,
                robot_mount=resolved_mount,
                rail_pos_m=effective_rail_pos,
                operator_present=operator_present,
            )
            if staging_dir is not None and out_dir is not None:
                _publish_capture(staging_dir, out_dir, bundle, run_id)
        else:
            with Arm(
                host=host,
                port=port,
                enable=False,
                park_on_exit=False,
                force=False,
                operator_token=operator_token,
                operator_pin=operator_pin,
                allow_insecure_operator_auth=allow_insecure_operator_auth,
            ) as opened_arm:

                def _park_on_exit_from_now() -> None:
                    # From the first motion on, leaving the ``with`` block for any reason (error,
                    # KeyboardInterrupt, SIGTERM -> SystemExit) parks the arm before control is released.
                    opened_arm.park_on_exit = True

                bundle = _run_capture(
                    opened_arm,
                    staging_dir=staging_dir,
                    run_id=run_id,
                    host=host,
                    scan_pose=scan_pose,
                    sweep_poses=parsed_sweep,
                    label=label,
                    min_score=min_score,
                    max_objects=max_objects,
                    parsed_extras=parsed_extras,
                    views=views,
                    baseline_m=baseline_m,
                    speed_scale=speed_scale,
                    motion=motion,
                    axes=axes,
                    retry_translate_xy=retry_translate_xy,
                    single_view_only=single_view_only,
                    save_snapshot=save_snapshot,
                    snapshot_url=snapshot_url,
                    guard_timeout_s=guard_timeout_s,
                    table_z=table_z,
                    hand_eye=hand_eye,
                    intrinsics=resolved_intrinsics,
                    robot_mount=resolved_mount,
                    rail_pos_m=effective_rail_pos,
                    enable_before_motion=not single_view_only,
                    operator_present=operator_present,
                    on_motion_start=_park_on_exit_from_now,
                )
                if staging_dir is not None and out_dir is not None:
                    _publish_capture(staging_dir, out_dir, bundle, run_id)
                if opened_arm.park_on_exit:
                    opened_arm.park()
    finally:
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)

    return bundle
