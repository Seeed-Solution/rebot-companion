"""Arm-autonomous capture adapter bridging ``rebot.Arm`` measurements into ``CaptureBundle``."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rebot import (
    ActionFailed,
    Arm,
    ArmCommandRejected,
    ArmFaultError,
    DetectorUnavailable,
    OperatorRequired,
    UnsupportedError,
)
from rebot_companion.real2sim.spec import CaptureBundle, CaptureEntry, _sanitize_id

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


def _validate_capture_args(
    *,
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
) -> list[dict[str, Any]]:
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
    return _normalize_extra_targets(extra_targets)


def _infer_robot_model(arm: Any) -> str:
    raw_profile = getattr(getattr(arm, "schema", None), "profile_id", None)
    if isinstance(raw_profile, str) and raw_profile.strip():
        return _sanitize_id(raw_profile, fallback="b601dm")
    return "b601dm"


def _maybe_save_snapshot(arm: Any, host: str, out_dir: Path, snapshot_url: str | None) -> str | None:
    if snapshot_url is not None:
        ws_url = snapshot_url
    else:
        parsed_host = urlsplit(getattr(arm, "url", "") or "").hostname or host
        ws_url = f"ws://{parsed_host}:8001/"
    try:
        from rebot_companion.snapshot import snapshot_once

        snap = snapshot_once(url=ws_url)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "snapshot.jpg").write_bytes(snap.jpeg)
        return "snapshot.jpg"
    except Exception:
        return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    resolved = path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".capture_bundle.", suffix=".tmp", dir=str(resolved.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, resolved)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return resolved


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


def _run_capture(
    arm: Any,
    *,
    out_dir: Path | None,
    host: str,
    scan_pose: str | None,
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
) -> CaptureBundle:
    robot_model = _infer_robot_model(arm)
    snapshot_path: str | None = None

    if single_view_only:
        if save_snapshot and out_dir is not None:
            snapshot_path = _maybe_save_snapshot(arm, host, out_dir, snapshot_url)
        res = arm.measure(label=label, min_score=min_score)
        entries = [
            CaptureEntry(
                label=o.label,
                score=o.score,
                height_m=o.height_m,
                width_m=o.width_m,
                length_m=o.length_m,
            )
            for o in res.objects[:max_objects]
        ]
        table_fit = res.to_dict().get("table_fit", {})
        return CaptureBundle(
            method="single_view_depth",
            objects=entries,
            table_check=dict(table_fit) if isinstance(table_fit, dict) else {},
            views=[],
            why=res.why,
            table_z=float(table_z),
            robot_model=robot_model,
            scan_pose=None,
            snapshot_path=snapshot_path,
            failed_targets=[],
        )

    arm.guard(guard_timeout_s)

    if scan_pose is not None:
        poses = arm.poses()
        pose_names = [str(p.get("name", "")) for p in poses if isinstance(p, dict) and p.get("name")]
        if scan_pose not in pose_names:
            raise ValueError(f"Scan pose {scan_pose!r} not found on armd (available: {pose_names})")
        arm.move_to_pose(scan_pose, speed_scale=speed_scale)

    if save_snapshot and out_dir is not None:
        snapshot_path = _maybe_save_snapshot(arm, host, out_dir, snapshot_url)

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
            table_check = dict(mv.table_check)
        if mv.views:
            all_views.extend(dict(v) for v in mv.views)
        if not mv.objects:
            reason = mv.why or "no_measurement"
            last_why = reason
            _record_failure(failed_targets, tgt, reason, reason)
            continue
        for obj in mv.objects:
            entries.append(
                CaptureEntry(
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
) -> CaptureBundle:
    """Capture a tabletop scene from a live or fake ``rebot-armd`` into a :class:`CaptureBundle`."""
    parsed_extras = _validate_capture_args(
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
    )
    out_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else None

    if arm is not None:
        bundle = _run_capture(
            arm,
            out_dir=out_dir,
            host=host,
            scan_pose=scan_pose,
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
        )
    else:
        with Arm(
            host=host,
            port=port,
            enable=not single_view_only,
            park_on_exit=not single_view_only,
            force=False,
            operator_token=operator_token,
            operator_pin=operator_pin,
            allow_insecure_operator_auth=allow_insecure_operator_auth,
        ) as opened_arm:
            bundle = _run_capture(
                opened_arm,
                out_dir=out_dir,
                host=host,
                scan_pose=scan_pose,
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
            )

    if out_dir is not None:
        _write_json_atomic(out_dir / "capture_bundle.json", bundle.to_dict())

    return bundle
