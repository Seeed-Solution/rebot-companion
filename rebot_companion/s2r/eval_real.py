"""Real-arm fixed-placement evaluation harness (Step 4: ``rebot-s2r eval-real``).

Runs a policy bundle across versioned fixed placements via :class:`PolicyRunner`:
1. Validates placements (``schema: 1``), policy hashes, operator presence (``--i-am-at-the-arm``),
   speed cap (<= 0.5 unless ``--allow-fast``), live-policy gate, and named ``scan_pose`` before
   opening any motion session.
2. Writes an initial ``completed: false`` checkpoint report before any motion.
3. Per trial (wrapped in bounded Ctrl+C / SIGTERM cleanup): confirms scene reset (``--yes`` only
   for mock/sim), moves to ``scan_pose``, executes ``PolicyRunner(..., park=False)``, records
   incomplete horizons separately as ``early_stop``, captures held-pose + fresh camera evidence
   and bounded-timeout rubric scores, rechecks safety & lease, then parks and atomically updates
   the report.
4. Stops immediately on safety faults, ``lease_lost``, or park failure (never clears faults; never
   reacquires lease after ``lease_lost``).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import math
import os
import signal
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rebot.client import ArmdClient, ArmSession, ArmStatus, ObservationSchema
from rebot.errors import LeaseError, RebotError

from ..lerobot_recorder import CameraStream, armd_url, camera_url
from ..onnx_policy import OnnxPolicyManifest
from ..policy_runner import (
    DEFAULT_LEAD_RAD,
    DEFAULT_MAX_VELOCITY_RAD_S,
    SIM_FOLLOWERS,
    OnnxPolicy,
    Policy,
    PolicyRunner,
    ReplayPolicy,
    RmlpPolicy,
    RunnerError,
    SinePolicy,
    parse_policy,
)
from .eval_report import (
    PLACEMENTS_SCHEMA_VERSION,
    STAGES,
    FixturePlacement,
    PlacementsConfig,
    ResetConfirmFn,
    RubricInputFn,
    S2REvalError,
    TrialPlan,
    _req_float,
    _req_int,
    build_eval_report,
    compute_policy_hash,
    expand_trial_plan,
    load_placements,
    load_rubric_file,
    make_rubric_file_provider,
    score_trial_evidence,
    write_eval_report_atomic,
)

__all__ = [
    "DEFAULT_EVAL_FPS", "DEFAULT_HORIZON_STEPS", "DEFAULT_MAX_FIRST_RUN_SPEED_SCALE",
    "DEFAULT_PARK_TIMEOUT_S", "DEFAULT_RUBRIC_TIMEOUT_S", "DEFAULT_SCAN_MOVE_TIMEOUT_S",
    "DEFAULT_SCAN_POSE_TOL_RAD", "DEFAULT_SERVO_HZ", "DEFAULT_SPEED_SCALE",
    "NO_REACQUIRE_ABORT_REASONS", "PLACEMENTS_SCHEMA_VERSION", "SAFETY_FAULT_REASONS",
    "FixturePlacement", "PlacementsConfig", "ResetConfirmFn", "RubricInputFn",
    "S2REvalError", "TrialPlan", "compute_policy_hash", "expand_trial_plan",
    "load_placements", "load_rubric_file", "make_rubric_file_provider",
    "prompt_operator_rubric", "prompt_reset_confirmation", "run_eval_real",
]

log = logging.getLogger("rebot_companion.s2r.eval_real")

DEFAULT_EVAL_FPS = 20
DEFAULT_HORIZON_STEPS = 200
DEFAULT_SERVO_HZ = 50.0
DEFAULT_SPEED_SCALE = 0.3
DEFAULT_MAX_FIRST_RUN_SPEED_SCALE = 0.5
DEFAULT_SCAN_POSE_TOL_RAD = 0.05
DEFAULT_SCAN_MOVE_TIMEOUT_S = 30.0
DEFAULT_PARK_TIMEOUT_S = 30.0
DEFAULT_RUBRIC_TIMEOUT_S = 120.0
SAFETY_FAULT_REASONS = frozenset({"fault", "estop", "collision_hold", "blocked"})
NO_REACQUIRE_ABORT_REASONS = SAFETY_FAULT_REASONS | frozenset({"lease_lost"})


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_obs_faulted(obs: ArmStatus | None) -> tuple[bool, str | None, str | None]:
    if obs is None:
        return False, None, None
    if obs.safety_state == "EStop":
        return True, "estop", "E-stop latched"
    if obs.safety_state == "Fault":
        return True, "fault", obs.fault_code or str(obs.fault_reason or "arm fault")
    if obs.collision and obs.collision.get("active"):
        return True, "collision_hold", f"collision hold on joint {obs.collision.get('joint')}"
    return False, None, None


def _check_client_fault(client: ArmdClient) -> tuple[bool, str | None, str | None]:
    try:
        return _is_obs_faulted(client.get_observation())
    except RebotError:
        return False, None, None


def _serialize_held_observation(
    obs: ArmStatus,
    *,
    trial_id: str,
    target_xy_m: tuple[float, float],
    captured_at_utc: str | None = None,
) -> dict[str, Any]:
    return {
        "trial_id": trial_id,
        "captured_at_utc": captured_at_utc or _utc_now_iso(),
        "captured_while_held": bool(obs.is_torqued and obs.is_operational and not obs.is_stopped),
        "safety_state": obs.safety_state,
        "is_torqued": bool(obs.is_torqued),
        "positions_rad": [round(float(p), 6) for p in obs.positions],
        "commanded_positions_rad": (
            [round(float(p), 6) for p in obs.commanded_positions] if obs.commanded_positions is not None else None
        ),
        "tcp": obs.tcp.to_dict() if obs.tcp is not None else None,
        "target_xy_m": [round(float(target_xy_m[0]), 6), round(float(target_xy_m[1]), 6)],
    }


def _parse_yes_no_optional(raw: str) -> bool | None:
    val = raw.strip().lower()
    if val in ("y", "yes", "1", "true"):
        return True
    if val in ("n", "no", "0", "false"):
        return False
    return None


def prompt_reset_confirmation(
    trial: TrialPlan,
    placements: PlacementsConfig,
    *,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
) -> bool:
    """Interactive operator confirmation for scene reset prior to arming."""
    reader = input_fn or input
    writer = output_fn or print
    label_part = f" ({trial.fixture.label})" if trial.fixture.label else ""
    writer(
        f"[eval-real] Trial {trial.trial_index + 1} ({trial.trial_id}): fixture #{trial.fixture.index} "
        f"'{trial.fixture.id}'{label_part}, repeat {trial.repeat_index + 1}/{trial.repeat_total}, "
        f"scan_pose='{placements.scan_pose}', start_pose_base={json.dumps(trial.fixture.start_pose_base)}"
    )
    try:
        answer = reader("Confirm scene is independently reset to this fixture and workspace is clear [y/N]: ")
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def prompt_operator_rubric(
    trial: TrialPlan,
    held_observation: Mapping[str, Any],
    *,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Prompt operator for stage rubric (grasp, mate, latch) and final bracket XY error (mm)."""
    reader = input_fn or input
    writer = output_fn or print
    target_xy = held_observation.get("target_xy_m")
    writer(
        f"[eval-real] Score held trial {trial.trial_index + 1} ({trial.trial_id}, "
        f"safety_state={held_observation.get('safety_state')}, torqued={held_observation.get('is_torqued')}, "
        f"target_xy_m={target_xy}):"
    )
    stages: dict[str, Any] = {}
    for stage in STAGES:
        try:
            raw = reader(f"  Stage '{stage}' passed? [y/n, blank=missing]: ")
        except EOFError:
            raw = ""
        parsed = _parse_yes_no_optional(raw)
        stages[stage] = None if parsed is None else {"passed": parsed, "source": "operator"}

    try:
        raw_xy = reader(f"  Final bracket XY error vs {target_xy} (mm, blank=missing): ")
    except EOFError:
        raw_xy = ""
    xy_val: float | None = None
    if raw_xy.strip():
        try:
            f = float(raw_xy.strip())
            if math.isfinite(f) and f >= 0.0:
                xy_val = f
        except ValueError:
            xy_val = None
    xy_entry = None if xy_val is None else {"value_mm": xy_val, "source": "operator", "target_xy_m": target_xy}
    return {
        "trial_id": trial.trial_id,
        "evidence_sha256": held_observation.get("evidence_sha256"),
        "stages": stages,
        "final_xy_err_mm": xy_entry,
    }


def _extract_rubric_parts(
    raw: Mapping[str, Any] | None,
) -> tuple[Mapping[str, Any] | None, Any, Any, Mapping[str, Any] | None, str]:
    if not isinstance(raw, Mapping):
        return None, None, None, None, "operator"
    src = raw.get("source")
    source = src.strip() if isinstance(src, str) and src.strip() else "operator"
    stages = raw["stages"] if isinstance(raw.get("stages"), Mapping) else {k: raw[k] for k in STAGES if k in raw}
    binding = raw.get("rubric_binding") if isinstance(raw.get("rubric_binding"), Mapping) else None
    return stages, raw.get("final_xy_err_mm"), raw.get("measured_xy_m"), binding, source


def _check_motion_authorization(
    *,
    follower: str | None,
    policy_obj: Policy,
    operator_present: bool,
    auto_confirm: bool,
    speed_scale: float,
    allow_fast: bool,
    release_gate: str | Path | None,
) -> None:
    """Enforce operator presence, speed cap, and live-policy gate BEFORE opening any motion session."""
    is_mock = follower in SIM_FOLLOWERS
    if auto_confirm and not is_mock:
        raise S2REvalError(
            f"--yes is only permitted on mock/sim followers (got follower={follower or 'unknown'!r}); "
            "remove --yes and confirm each scene reset interactively"
        )
    if speed_scale > DEFAULT_MAX_FIRST_RUN_SPEED_SCALE and not allow_fast:
        raise S2REvalError(
            f"speed_scale {speed_scale:g} exceeds the {DEFAULT_MAX_FIRST_RUN_SPEED_SCALE:g} safety cap; "
            "pass --allow-fast to authorize faster motion"
        )
    if is_mock:
        return
    if not operator_present:
        raise S2REvalError(
            f"armd follower is {follower or 'unknown'!r} (not mock/sim): moving a real arm requires "
            "--i-am-at-the-arm (stand at the arm with a way to cut power)"
        )
    if type(policy_obj) in (ReplayPolicy, SinePolicy):
        return
    manifest = getattr(policy_obj, "manifest", None)
    is_rmlp = isinstance(policy_obj, RmlpPolicy) or (
        isinstance(manifest, OnnxPolicyManifest) and str(manifest.model_file).lower().endswith(".rmlp")
    )
    is_video_emb = bool(getattr(policy_obj, "is_video_embedding", False)) or (
        isinstance(manifest, OnnxPolicyManifest) and manifest.is_video_embedding
    )
    if is_video_emb or is_rmlp:
        raise S2REvalError(
            f"armd follower is {follower or 'unknown'!r} (not mock/sim): PC live execution of "
            f"{policy_obj.name!r} (.rmlp / video_embedding) is forbidden"
        )
    if release_gate is None:
        raise S2REvalError(
            f"armd follower is {follower or 'unknown'!r} (not mock/sim): live execution of learned policy "
            f"{policy_obj.name!r} requires --release-gate"
        )
    if not isinstance(policy_obj, OnnxPolicy):
        raise S2REvalError(
            f"armd follower is {follower or 'unknown'!r} (not mock/sim): --release-gate only supports "
            f"OnnxPolicy, got {type(policy_obj).__name__}"
        )


def _verify_scan_pose_exists(client: ArmdClient, schema: ObservationSchema, scan_pose_name: str) -> list[float]:
    if not schema.has("poses"):
        raise S2REvalError("armd does not expose capability 'poses'; cannot verify scan_pose before arming")
    try:
        poses = client.get_poses()
    except RebotError as exc:
        raise S2REvalError(f"failed to read named poses from armd: {exc}") from exc
    matched = next((p for p in poses if isinstance(p, Mapping) and p.get("name") == scan_pose_name), None)
    if matched is None:
        avail = sorted(str(p.get("name")) for p in poses if isinstance(p, Mapping) and p.get("name"))
        raise S2REvalError(f"scan pose {scan_pose_name!r} not found on armd (available: {avail})")
    raw_pos = matched.get("positions")
    if not isinstance(raw_pos, (list, tuple)) or len(raw_pos) != schema.dof:
        raise S2REvalError(f"scan pose {scan_pose_name!r} joint count does not match schema dof={schema.dof}")
    positions = [_req_float(v, f"scan_pose[{i}]") for i, v in enumerate(raw_pos)]
    for i, (val, lim) in enumerate(zip(positions, schema.limits)):
        if val < lim.min_position - 1e-4 or val > lim.max_position + 1e-4:
            raise S2REvalError(
                f"scan pose {scan_pose_name!r} joint {i + 1} ({val:.4f}) "
                f"outside [{lim.min_position:.4f}, {lim.max_position:.4f}]"
            )
    return positions


def _build_limits_metadata(
    schema: ObservationSchema,
    safety_describe: Mapping[str, Any] | None,
    **runner_limits: Any,
) -> dict[str, Any]:
    timing = (safety_describe or {}).get("timing") if isinstance(safety_describe, Mapping) else None
    return {
        **runner_limits,
        "servo_max_lead_rad": float(schema.servo_max_lead_rad or DEFAULT_LEAD_RAD),
        "control_hz": timing.get("control_hz") if isinstance(timing, Mapping) else None,
        "joint_limits_rad": [[round(lim.min_position, 6), round(lim.max_position, 6)] for lim in schema.limits],
        "max_velocity_rad_s": [
            round(float(lim.max_velocity), 6) if lim.max_velocity is not None else DEFAULT_MAX_VELOCITY_RAD_S
            for lim in schema.limits
        ],
    }


def _recheck_session_safety_and_lease(
    session: ArmSession,
    client: ArmdClient,
    timeout_s: float,
) -> tuple[ArmStatus | None, tuple[str, str, bool] | None]:
    """Verify session still holds lease and arm has no fault/collision. Never clears faults."""
    if session.lease_lost is not None or not session.has_lease:
        detail = str((session.lease_lost or {}).get("reason") or "control lease lost")
        return None, ("lease_lost", detail, False)
    try:
        obs = session.wait_for_observation(min(timeout_s, 2.0))
    except LeaseError as exc:
        return None, ("lease_lost", str(exc), False)
    except RebotError as exc:
        faulted, f_reason, f_detail = _check_client_fault(client)
        if faulted:
            return None, (str(f_reason), str(f_detail), True)
        if session.lease_lost is not None or not session.has_lease:
            return None, ("lease_lost", str(exc), False)
        return None, ("observation_lost", str(exc), False)
    faulted, f_reason, f_detail = _is_obs_faulted(obs)
    if faulted:
        return obs, (str(f_reason), str(f_detail), True)
    if session.lease_lost is not None or not session.has_lease:
        detail = str((session.lease_lost or {}).get("reason") or "control lease lost")
        return obs, ("lease_lost", detail, False)
    return obs, None


def _park_session_strict(
    session: ArmSession,
    client: ArmdClient,
    obs: ArmStatus,
    *,
    timeout_s: float,
) -> tuple[dict[str, Any], tuple[str, str, bool] | None]:
    """Unload/park on an active leased session; any fault, lease loss, or park failure aborts the run."""
    if not obs.is_torqued:
        if not obs.is_operational:
            detail = f"unexpected state {obs.safety_state} with torque off"
            return {"requested": True, "parked": False, "detail": detail}, ("park_failed", detail, False)
        return {"requested": True, "parked": True, "detail": "already torque off"}, None
    if not obs.is_operational:
        detail = f"not parked: state {obs.safety_state}"
        return {"requested": True, "parked": False, "detail": detail}, ("park_failed", detail, False)
    try:
        res = session.unload(wait=True, timeout=timeout_s)
    except LeaseError as exc:
        return {"requested": True, "parked": False, "detail": f"park aborted: {exc}"}, ("lease_lost", str(exc), False)
    except RebotError as exc:
        if session.lease_lost is not None or not session.has_lease:
            return {"requested": True, "parked": False, "detail": f"lease lost during park: {exc}"}, (
                "lease_lost", str(exc), False
            )
        faulted, f_reason, f_detail = _check_client_fault(client)
        if faulted:
            return {"requested": True, "parked": False, "detail": f"safety fault during park: {f_reason}"}, (
                str(f_reason), str(f_detail), True
            )
        return {"requested": True, "parked": False, "detail": f"park failed: {exc}"}, ("park_failed", str(exc), False)

    after_obs, post_abort = _recheck_session_safety_and_lease(session, client, 2.0)
    if post_abort is not None:
        return {"requested": True, "parked": False, "detail": f"not parked: {post_abort[0]}"}, post_abort
    if (res is not None and hasattr(res, "ok") and not res.ok) or (after_obs is not None and after_obs.is_torqued):
        detail = "unload completed without releasing torque"
        if res is not None and getattr(res, "action", None) is not None:
            act = res.action
            detail = str(act.message or act.code or act.state or detail)
        return {"requested": True, "parked": False, "detail": detail}, ("park_failed", detail, False)
    return {"requested": True, "parked": True, "detail": "parked"}, None


def _safe_park_if_allowed(
    client: ArmdClient,
    *,
    reason: str | None,
    is_safety_fault: bool,
    no_park: bool,
    connect_timeout: float,
    park_timeout: float,
) -> dict[str, Any]:
    """Park via a bounded session ONLY when not faulted and not lease_lost."""
    if is_safety_fault or reason in NO_REACQUIRE_ABORT_REASONS:
        return {"requested": False, "parked": False, "detail": f"not parked: {reason or 'safety_fault'}"}
    if no_park:
        return {"requested": False, "parked": False, "detail": "holding (--no-park)"}
    try:
        obs = client.get_observation()
    except RebotError as exc:
        return {"requested": False, "parked": False, "detail": f"observation unavailable: {exc}"}
    faulted, f_reason, f_detail = _is_obs_faulted(obs)
    if faulted:
        return {"requested": False, "parked": False, "detail": f"not parked: safety fault {f_reason} ({f_detail})"}
    if not obs.is_torqued:
        return {"requested": False, "parked": True, "detail": "torque already off"}
    try:
        with ArmSession(
            client,
            client_id=f"rebot-s2r-eval-park-{os.getpid()}",
            safe_exit="off",
            connect_timeout=min(connect_timeout, 5.0),
        ) as session:
            cur_obs, chk_abort = _recheck_session_safety_and_lease(session, client, min(connect_timeout, 2.0))
            if chk_abort is not None or cur_obs is None:
                return {"requested": False, "parked": False, "detail": f"not parked: {chk_abort}"}
            park_info, _ = _park_session_strict(session, client, cur_obs, timeout_s=min(park_timeout, 15.0))
            return park_info
    except RebotError as exc:
        return {"requested": True, "parked": False, "detail": f"park failed: {exc}"}


class _BorrowedCamera:
    """Expose only ``latest()`` to PolicyRunner while recording time-indexed frame receipt times."""

    def __init__(self, camera: Any) -> None:
        self._camera = camera
        self._lock = threading.Lock()
        self.frame_timestamps_s: list[float] = []

    def reset_trial_frames(self) -> None:
        with self._lock:
            self.frame_timestamps_s = []

    def latest(self) -> Any:
        item = self._camera.latest()
        if item is not None:
            rx_s = float(item[0])
            with self._lock:
                if not self.frame_timestamps_s or self.frame_timestamps_s[-1] != rx_s:
                    self.frame_timestamps_s.append(rx_s)
        return item


def _capture_held_camera_evidence(
    camera: Any,
    borrowed: _BorrowedCamera | None,
    evidence_dir: Path,
    plan: TrialPlan,
    *,
    max_frame_age_s: float,
) -> dict[str, Any]:
    """Capture and verify a fresh held-pose frame + time-indexed frame log; failure marks trial invalid."""
    now = time.monotonic()
    item = camera.latest() if hasattr(camera, "latest") else None
    ts_list = list(borrowed.frame_timestamps_s) if borrowed is not None else []
    if item is None:
        return {"ok": False, "error": "camera_frame_missing", "frame_count": len(ts_list), "path": None, "sha256": None}
    rx_s, raw_frame = item
    age_s = now - float(rx_s)
    if not math.isfinite(age_s) or age_s > max_frame_age_s or age_s < -0.5:
        return {
            "ok": False,
            "error": "camera_frame_stale",
            "rx_monotonic_s": round(float(rx_s), 6),
            "age_s": round(age_s, 4) if math.isfinite(age_s) else None,
            "max_frame_age_s": max_frame_age_s,
            "frame_count": len(ts_list),
            "path": None,
            "sha256": None,
        }
    try:
        import numpy as np
        from PIL import Image

        frame_obj = getattr(raw_frame, "frame", raw_frame)
        arr = frame_obj if isinstance(frame_obj, np.ndarray) else frame_obj.to_ndarray(format="rgb24")
        evidence_dir.mkdir(parents=True, exist_ok=True)
        frame_path = evidence_dir / f"trial_{plan.trial_index:03d}_held.png"
        Image.fromarray(np.ascontiguousarray(arr[..., :3], dtype=np.uint8)).save(frame_path)
        png_bytes = frame_path.read_bytes()
        if not png_bytes:
            raise OSError("saved frame image is empty")
        sha256_hex = hashlib.sha256(png_bytes).hexdigest()
        index_path = evidence_dir / f"trial_{plan.trial_index:03d}_frames.jsonl"
        index_rec = {
            "trial_id": plan.trial_id,
            "trial_index": plan.trial_index,
            "captured_at_utc": _utc_now_iso(),
            "held_frame_rx_monotonic_s": round(float(rx_s), 6),
            "held_frame_age_s": round(age_s, 4),
            "held_frame_path": str(frame_path),
            "held_frame_sha256": sha256_hex,
            "observed_rx_timestamps_s": [round(t, 6) for t in ts_list[-256:]],
        }
        index_path.write_text(json.dumps(index_rec) + "\n", encoding="utf-8")
    except Exception as exc:
        return {
            "ok": False,
            "error": "camera_frame_write_failed",
            "capture_error": str(exc),
            "rx_monotonic_s": round(float(rx_s), 6),
            "age_s": round(age_s, 4),
            "frame_count": len(ts_list),
            "path": None,
            "sha256": None,
        }
    return {
        "ok": True,
        "error": None,
        "rx_monotonic_s": round(float(rx_s), 6),
        "age_s": round(age_s, 4),
        "frame_count": max(1, len(ts_list)),
        "path": str(frame_path),
        "sha256": sha256_hex,
        "frame_index_path": str(index_path),
    }


def _call_rubric_with_timeout(
    rubric_collector: RubricInputFn,
    plan: TrialPlan,
    held_dict: dict[str, Any],
    timeout_s: float,
) -> tuple[str, Mapping[str, Any] | None]:
    """Run ``rubric_collector`` with a bounded wall-clock timeout while staying Ctrl+C responsive."""
    done = threading.Event()
    box: dict[str, Any] = {}

    def _worker() -> None:
        try:
            box["result"] = rubric_collector(plan, held_dict)
        except BaseException as exc:  # noqa: BLE001
            box["exc"] = exc
        finally:
            done.set()

    threading.Thread(target=_worker, name=f"eval-rubric-{plan.trial_index}", daemon=True).start()
    deadline = time.monotonic() + timeout_s
    while not done.is_set():
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return "timeout", None
        done.wait(min(0.05, rem))

    if "exc" in box:
        exc = box["exc"]
        if isinstance(exc, KeyboardInterrupt):
            raise exc
        return "error", {"rubric_binding": {"verified": False, "error": f"rubric_error: {exc}"}}
    return "ok", box.get("result")


def _move_to_and_verify_scan_pose(
    client: ArmdClient,
    scan_pose_name: str,
    scan_positions: Sequence[float],
    *,
    speed_scale: float,
    tol_rad: float,
    connect_timeout: float,
    move_timeout: float,
) -> tuple[dict[str, Any], tuple[str, str, bool] | None]:
    """Arm (if needed), move to ``scan_pose_name``, and verify settled joint error <= ``tol_rad``."""
    fail_check = {"verified": False, "pose_name": scan_pose_name, "max_err_rad": None, "tol_rad": tol_rad}
    session = ArmSession(
        client, client_id=f"rebot-s2r-eval-scan-{os.getpid()}", safe_exit="off", connect_timeout=connect_timeout
    )
    try:
        session.open()
        obs, abort = _recheck_session_safety_and_lease(session, client, connect_timeout)
        if abort is not None or obs is None:
            return fail_check, abort or ("observation_lost", "no observation", False)
        if not (obs.is_torqued and obs.is_operational):
            session.torque(True)
            deadline = time.monotonic() + connect_timeout
            while not (obs.is_torqued and obs.is_operational):
                if time.monotonic() > deadline:
                    return fail_check, ("not_armed", f"torque on timed out (state {obs.safety_state})", False)
                obs, abort = _recheck_session_safety_and_lease(session, client, connect_timeout)
                if abort is not None or obs is None:
                    return fail_check, abort or ("observation_lost", "no observation", False)

        res = session.move_to_pose(scan_pose_name, speed_scale=speed_scale, include_gripper=True, timeout=move_timeout)
        obs, abort = _recheck_session_safety_and_lease(session, client, connect_timeout)
        if abort is not None or obs is None:
            return fail_check, abort or ("observation_lost", "no observation", False)
        if not res.ok:
            act = res.action
            if act and act.code == "LEASE_LOST":
                return fail_check, ("lease_lost", str(act.message or act.code), False)
            detail = (act.message or act.code or act.state) if act else "move_to_pose failed"
            return fail_check, ("scan_pose_failed", str(detail), False)
        max_err = max(abs(float(a) - float(b)) for a, b in zip(obs.positions, scan_positions))
        check = {
            "verified": max_err <= tol_rad,
            "pose_name": scan_pose_name,
            "max_err_rad": round(max_err, 6),
            "tol_rad": tol_rad,
        }
        if max_err > tol_rad:
            return check, ("scan_pose_mismatch", f"settled error {max_err:.4f} rad > {tol_rad:.4f} rad", False)
        return check, None
    except KeyboardInterrupt:
        try:
            if session.has_lease and session.lease_lost is None:
                session.stop()
        except Exception:
            pass
        raise
    except LeaseError as exc:
        return fail_check, ("lease_lost", str(exc), False)
    except RebotError as exc:
        if session.lease_lost is not None:
            return fail_check, ("lease_lost", str(exc), False)
        faulted, f_reason, f_detail = _check_client_fault(client)
        if faulted:
            return fail_check, (str(f_reason), str(f_detail), True)
        return fail_check, ("scan_pose_failed", str(exc), False)
    finally:
        try:
            session.close()
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("closing scan-pose setup session failed: %s", exc)


def _hold_score_and_park(
    client: ArmdClient,
    plan: TrialPlan,
    *,
    target_xy_m: tuple[float, float],
    cam_obj: Any,
    borrowed_cam: _BorrowedCamera | None,
    ev_dir: Path,
    max_frame_age_s: float,
    rubric_collector: RubricInputFn,
    rubric_timeout_s: float,
    no_park: bool,
    connect_timeout: float,
    park_timeout_s: float,
) -> tuple[dict[str, Any] | None, dict[str, Any], tuple[str, str, bool] | None, dict[str, Any] | None]:
    """Hold arm with active heartbeats, capture evidence + bounded rubric, recheck safety/lease, then park."""
    hold_session = ArmSession(
        client, client_id=f"rebot-s2r-eval-hold-{os.getpid()}", safe_exit="off", connect_timeout=connect_timeout
    )
    try:
        hold_session.open()
        held_obs, abort = _recheck_session_safety_and_lease(hold_session, client, connect_timeout)
        if abort is not None or held_obs is None:
            a = abort or ("observation_lost", "no held observation", False)
            return None, {"requested": False, "parked": False, "detail": f"not parked: {a[0]}"}, a, None

        held_dict = _serialize_held_observation(held_obs, trial_id=plan.trial_id, target_xy_m=target_xy_m)
        frame_meta: dict[str, Any] | None = None
        if cam_obj is not None:
            frame_meta = _capture_held_camera_evidence(
                cam_obj, borrowed_cam, ev_dir, plan, max_frame_age_s=max_frame_age_s
            )
            evidence_sha256 = frame_meta.get("sha256")
        else:
            canonical = json.dumps(held_dict, sort_keys=True, separators=(",", ":")).encode()
            evidence_sha256 = hashlib.sha256(canonical).hexdigest()
        held_dict["evidence_sha256"] = evidence_sha256

        r_status, raw_rubric = _call_rubric_with_timeout(rubric_collector, plan, held_dict, rubric_timeout_s)
        post_obs, post_abort = _recheck_session_safety_and_lease(hold_session, client, connect_timeout)

        if r_status == "timeout":
            if post_abort is not None or post_obs is None:
                a = post_abort or ("rubric_timeout", f"rubric input timed out after {rubric_timeout_s:g} s", False)
                return None, {"requested": False, "parked": False, "detail": f"not parked: {a[0]}"}, a, {
                    "held_observation": held_dict, "final_frame": frame_meta,
                }
            park_info = (
                {"requested": False, "parked": False, "detail": "holding (--no-park)"}
                if no_park
                else _park_session_strict(hold_session, client, post_obs, timeout_s=park_timeout_s)[0]
            )
            return None, park_info, ("rubric_timeout", f"rubric input timed out after {rubric_timeout_s:g} s", False), {
                "held_observation": held_dict, "final_frame": frame_meta,
            }

        if post_abort is not None or post_obs is None:
            a = post_abort or ("observation_lost", "post-rubric safety check failed", False)
            return None, {"requested": False, "parked": False, "detail": f"not parked: {a[0]}"}, a, {
                "held_observation": held_dict, "final_frame": frame_meta,
            }

        stages_in, xy_in, meas_xy, binding, default_src = _extract_rubric_parts(raw_rubric)
        scored = score_trial_evidence(
            stages=stages_in,
            final_xy_err_mm=xy_in,
            held_observation=held_dict,
            target_xy_m=target_xy_m,
            measured_xy_m=meas_xy,
            require_held_observation=True,
            camera_required=(cam_obj is not None),
            camera_evidence=frame_meta,
            rubric_binding=binding,
            default_source=default_src,
        )

        if no_park:
            return scored, {"requested": False, "parked": False, "detail": "holding (--no-park)"}, None, None

        park_info, park_abort = _park_session_strict(hold_session, client, post_obs, timeout_s=park_timeout_s)
        if park_abort is not None:
            return None, park_info, park_abort, scored["evidence"]
        return scored, park_info, None, None
    except KeyboardInterrupt:
        try:
            if hold_session.has_lease and hold_session.lease_lost is None:
                hold_session.stop()
        except Exception:
            pass
        raise
    except LeaseError as exc:
        return None, {"requested": False, "parked": False, "detail": f"not parked: {exc}"}, (
            "lease_lost", str(exc), False
        ), None
    except RebotError as exc:
        if hold_session.lease_lost is not None:
            return None, {"requested": False, "parked": False, "detail": f"not parked: {exc}"}, (
                "lease_lost", str(exc), False
            ), None
        faulted, f_reason, f_detail = _check_client_fault(client)
        if faulted:
            return None, {"requested": False, "parked": False, "detail": f"not parked: {f_reason}"}, (
                str(f_reason), str(f_detail), True
            ), None
        return None, {"requested": False, "parked": False, "detail": f"hold failed: {exc}"}, (
            "hold_error", str(exc), False
        ), None
    finally:
        try:
            hold_session.close()
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("closing held-evidence session failed: %s", exc)


def _park_after_early_stop(
    client: ArmdClient,
    *,
    no_park: bool,
    connect_timeout: float,
    park_timeout_s: float,
) -> tuple[dict[str, Any], tuple[str, str, bool] | None]:
    """Recheck safety/lease and park after an early-stopped trial; failures abort the run."""
    session = ArmSession(
        client, client_id=f"rebot-s2r-eval-early-{os.getpid()}", safe_exit="off", connect_timeout=connect_timeout
    )
    try:
        session.open()
        obs, abort = _recheck_session_safety_and_lease(session, client, connect_timeout)
        if abort is not None or obs is None:
            a = abort or ("observation_lost", "post-early-stop check failed", False)
            return {"requested": False, "parked": False, "detail": f"not parked: {a[0]}"}, a
        if no_park:
            return {"requested": False, "parked": False, "detail": "holding (--no-park)"}, None
        return _park_session_strict(session, client, obs, timeout_s=park_timeout_s)
    except KeyboardInterrupt:
        try:
            if session.has_lease and session.lease_lost is None:
                session.stop()
        except Exception:
            pass
        raise
    except LeaseError as exc:
        return {"requested": False, "parked": False, "detail": f"not parked: {exc}"}, ("lease_lost", str(exc), False)
    except RebotError as exc:
        if session.lease_lost is not None:
            return {"requested": False, "parked": False, "detail": f"not parked: {exc}"}, (
                "lease_lost", str(exc), False
            )
        faulted, f_reason, f_detail = _check_client_fault(client)
        if faulted:
            return {"requested": False, "parked": False, "detail": f"not parked: {f_reason}"}, (
                str(f_reason), str(f_detail), True
            )
        return {"requested": True, "parked": False, "detail": f"park failed: {exc}"}, ("park_failed", str(exc), False)
    finally:
        try:
            session.close()
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("closing early-stop session failed: %s", exc)


def _aborted_trial(
    trial_base: Mapping[str, Any],
    *,
    reason: str,
    detail: str | None,
    safety_fault: bool,
    **extra: Any,
) -> dict[str, Any]:
    return {
        **trial_base,
        "status": "aborted",
        "valid": False,
        "missing_evidence": [],
        "abort_reason": reason,
        "abort_detail": detail,
        "safety_fault": safety_fault,
        **extra,
    }


def run_eval_real(
    *,
    placements_path: str | Path,
    policy_spec: str,
    out_path: str | Path,
    client: ArmdClient | None = None,
    armd_host: str = "192.168.16.1",
    policy: Policy | None = None,
    camera: Any = None,
    camera_host: str | None = None,
    fps: int = DEFAULT_EVAL_FPS,
    horizon_steps: int = DEFAULT_HORIZON_STEPS,
    servo_hz: float = DEFAULT_SERVO_HZ,
    max_seconds: float | None = None,
    speed_scale: float = DEFAULT_SPEED_SCALE,
    allow_fast: bool = False,
    max_start_gap_rad: float = 0.5,
    ramp_seconds: float = 2.0,
    ema_alpha: float = 1.0,
    scan_pose_tol_rad: float = DEFAULT_SCAN_POSE_TOL_RAD,
    stall_s: float = 1.0,
    max_frame_age_s: float = 0.5,
    max_obs_age_s: float | None = None,
    connect_timeout: float = 5.0,
    scan_move_timeout_s: float = DEFAULT_SCAN_MOVE_TIMEOUT_S,
    park_timeout_s: float = DEFAULT_PARK_TIMEOUT_S,
    rubric_timeout_s: float = DEFAULT_RUBRIC_TIMEOUT_S,
    action_units: str = "auto",
    state_units: str = "auto",
    override_unit_mode: bool = False,
    lerobot_calib: str | Path | None = None,
    release_gate: str | Path | None = None,
    shadow_evidence: str | Path | None = None,
    scene_id: str | None = None,
    tool_id: str | None = None,
    calibration_digest: str | None = None,
    no_park: bool = False,
    auto_confirm: bool = False,
    operator_present: bool = False,
    confirm_reset_fn: ResetConfirmFn | None = None,
    rubric_fn: RubricInputFn | None = None,
    evidence_dir: str | Path | None = None,
    device: str | None = None,
    task: str = "",
) -> dict[str, Any]:
    """Execute fixed-placement evaluation and atomically persist the versioned JSON report."""
    placements = load_placements(placements_path)
    fps_val = _req_int(fps, "fps", min_value=1)
    horizon_val = _req_int(horizon_steps, "horizon_steps", min_value=1)
    servo_hz_val = _req_float(servo_hz, "servo_hz", positive=True)
    if servo_hz_val < 10.0:
        raise S2REvalError(f"servo_hz must be >= 10, got {servo_hz!r}")
    speed_val = _req_float(speed_scale, "speed_scale", positive=True)
    if not 0.1 <= speed_val <= 1.0:
        raise S2REvalError(f"speed_scale must be in [0.1, 1.0], got {speed_scale!r}")
    scan_tol_val = _req_float(scan_pose_tol_rad, "scan_pose_tol_rad", positive=True)
    ramp_val = _req_float(ramp_seconds, "ramp_seconds")
    if ramp_val < 0.0:
        raise S2REvalError(f"ramp_seconds must be >= 0, got {ramp_seconds!r}")
    rubric_to_val = _req_float(rubric_timeout_s, "rubric_timeout_s", positive=True)
    effective_max_seconds = (
        _req_float(max_seconds, "max_seconds", positive=True)
        if max_seconds is not None
        else max(30.0, float(horizon_val) / float(fps_val) + ramp_val + 10.0)
    )

    policy_sha256, policy_hash_kind = compute_policy_hash(policy_spec)
    policy_obj = policy
    if policy_obj is None:
        try:
            policy_obj = parse_policy(policy_spec, device=device, task=task)
        except (ValueError, RunnerError, RebotError, OSError) as exc:
            raise S2REvalError(f"failed to load policy {policy_spec!r}: {exc}") from exc

    armd_client = client if client is not None else ArmdClient(armd_url(armd_host))
    try:
        schema = armd_client.get_schema()
    except RebotError as exc:
        raise S2REvalError(f"failed to query armd observation schema: {exc}") from exc

    safety_describe: dict[str, Any] | None = None
    follower: str | None = None
    try:
        safety_describe = armd_client.get_safety_describe()
        follower = (safety_describe.get("device") or {}).get("follower")
    except (RebotError, OSError, ValueError) as exc:
        log.info("armd safety_describe unavailable (%s); follower unknown", exc)

    _check_motion_authorization(
        follower=follower,
        policy_obj=policy_obj,
        operator_present=operator_present,
        auto_confirm=auto_confirm,
        speed_scale=speed_val,
        allow_fast=allow_fast,
        release_gate=release_gate,
    )
    scan_positions = _verify_scan_pose_exists(armd_client, schema, placements.scan_pose)

    trial_plan = expand_trial_plan(placements)
    started_at_utc = _utc_now_iso()
    hashes = {
        "placements_sha256": placements.sha256,
        "policy_sha256": policy_sha256,
        "policy_hash_kind": policy_hash_kind,
        "policy_spec": policy_spec,
    }
    device_info = {
        "armd_url": getattr(armd_client, "base_url", armd_url(armd_host)),
        "follower": follower,
        "profile_id": schema.profile_id,
        "dof": schema.dof,
    }
    limits = _build_limits_metadata(
        schema,
        safety_describe,
        fps=fps_val,
        horizon_steps=horizon_val,
        servo_hz=servo_hz_val,
        max_seconds=effective_max_seconds,
        speed_scale=speed_val,
        speed_scale_cap=DEFAULT_MAX_FIRST_RUN_SPEED_SCALE,
        allow_fast=bool(allow_fast),
        operator_present=bool(operator_present),
        max_start_gap_rad=max_start_gap_rad,
        ramp_seconds=ramp_val,
        ema_alpha=ema_alpha,
        scan_pose_tol_rad=scan_tol_val,
        stall_s=stall_s,
        max_frame_age_s=max_frame_age_s,
        rubric_timeout_s=rubric_to_val,
        target_xy_m=[round(placements.target_xy_m[0], 6), round(placements.target_xy_m[1], 6)],
    )

    out_file = Path(out_path)
    ev_dir = Path(evidence_dir) if evidence_dir is not None else (out_file.parent / f"{out_file.stem}_evidence")
    trials: list[dict[str, Any]] = []
    cleaning_up = False

    def _persist(
        *,
        completed: bool,
        aborted: bool = False,
        abort_reason: str | None = None,
        abort_detail: str | None = None,
    ) -> dict[str, Any]:
        report = build_eval_report(
            scene=placements.scene,
            started_at_utc=started_at_utc,
            hashes=hashes,
            device=device_info,
            limits=limits,
            planned=len(trial_plan),
            trials=trials,
            completed=completed,
            aborted=aborted,
            abort_reason=abort_reason,
            abort_detail=abort_detail,
        )
        write_eval_report_atomic(out_file, report)
        return report

    def _abort(
        trial_base: Mapping[str, Any],
        reason: str,
        detail: str | None,
        *,
        safety_fault: bool,
        safe_park: bool = False,
        **extra: Any,
    ) -> dict[str, Any]:
        if safe_park and "park" not in extra:
            extra["park"] = _safe_park_if_allowed(
                armd_client,
                reason=reason,
                is_safety_fault=safety_fault,
                no_park=no_park,
                connect_timeout=connect_timeout,
                park_timeout=park_timeout_s,
            )
        trials.append(_aborted_trial(trial_base, reason=reason, detail=detail, safety_fault=safety_fault, **extra))
        return _persist(completed=False, aborted=True, abort_reason=reason, abort_detail=detail)

    try:
        initial_obs = armd_client.get_observation()
    except RebotError as exc:
        raise S2REvalError(f"failed to read initial armd observation: {exc}") from exc
    init_faulted, init_reason, init_detail = _is_obs_faulted(initial_obs)
    if init_faulted:
        return _persist(completed=False, aborted=True, abort_reason=init_reason, abort_detail=init_detail)

    # Write initial incomplete checkpoint BEFORE any motion or operator prompts.
    report = _persist(completed=False)

    old_sigterm: Any = None
    installed_sigterm = False

    def _sigterm_handler(_signum: int, _frame: Any) -> None:
        if not cleaning_up:
            raise KeyboardInterrupt

    try:
        old_sigterm = signal.signal(signal.SIGTERM, _sigterm_handler)
        installed_sigterm = True
    except ValueError:
        pass

    reset_checker = confirm_reset_fn or prompt_reset_confirmation
    rubric_collector = rubric_fn or prompt_operator_rubric
    cam_obj = camera if camera is not None else (CameraStream(camera_url(camera_host)) if camera_host else None)
    cam_started = False
    if cam_obj is not None and camera is None:
        if hasattr(cam_obj, "start"):
            cam_obj.start()
            cam_started = True
        if hasattr(cam_obj, "wait_first"):
            cam_obj.wait_first(connect_timeout)
    borrowed_cam = _BorrowedCamera(cam_obj) if cam_obj is not None else None
    runner_kwargs: dict[str, Any] = {
        "camera": borrowed_cam, "fps": fps_val, "servo_hz": servo_hz_val,
        "max_seconds": effective_max_seconds, "max_steps": horizon_val, "park": False,
        "operator_present": operator_present, "speed_scale": speed_val,
        "max_start_gap_rad": max_start_gap_rad, "ramp_seconds": ramp_val, "ema_alpha": ema_alpha,
        "stall_s": stall_s, "max_frame_age_s": max_frame_age_s, "max_obs_age_s": max_obs_age_s,
        "connect_timeout": connect_timeout, "action_units": action_units, "state_units": state_units,
        "override_unit_mode": override_unit_mode, "lerobot_calib": lerobot_calib,
        "release_gate": release_gate, "shadow_evidence": shadow_evidence,
        "scene_id": scene_id, "tool_id": tool_id, "calibration_digest": calibration_digest,
    }

    try:
        for plan in trial_plan:
            trial_base: dict[str, Any] = {
                "trial_index": plan.trial_index, "trial_id": plan.trial_id,
                "fixture_id": plan.fixture.id, "fixture_index": plan.fixture.index,
                "fixture_label": plan.fixture.label, "repeat_index": plan.repeat_index,
                "repeat_total": plan.repeat_total, "scan_pose": plan.scan_pose,
                "start_pose_base": dict(plan.fixture.start_pose_base),
            }
            reset_record: dict[str, Any] | None = None
            scan_check: dict[str, Any] | None = None
            run_res_dict: dict[str, Any] | None = None
            if borrowed_cam is not None:
                borrowed_cam.reset_trial_frames()

            try:
                try:
                    pre_obs = armd_client.get_observation()
                except RebotError as exc:
                    return _abort(trial_base, "connection_lost", str(exc), safety_fault=False)
                faulted, f_reason, f_detail = _is_obs_faulted(pre_obs)
                if faulted:
                    return _abort(trial_base, str(f_reason), f_detail, safety_fault=True)

                reset_confirmed = True if auto_confirm else bool(reset_checker(plan, placements))
                reset_record = {
                    "confirmed": reset_confirmed,
                    "source": "mock_auto_yes" if auto_confirm else "operator",
                    "at_utc": _utc_now_iso(),
                }
                if not reset_confirmed:
                    return _abort(
                        trial_base, "reset_refused", "operator refused scene reset confirmation",
                        safety_fault=False, reset_confirmation=reset_record,
                    )

                scan_check, scan_abort = _move_to_and_verify_scan_pose(
                    armd_client, plan.scan_pose, scan_positions,
                    speed_scale=speed_val, tol_rad=scan_tol_val,
                    connect_timeout=connect_timeout, move_timeout=scan_move_timeout_s,
                )
                if scan_abort is not None:
                    a_reason, a_detail, is_sf = scan_abort
                    return _abort(
                        trial_base, a_reason, a_detail, safety_fault=is_sf, safe_park=True,
                        reset_confirmation=reset_record, scan_pose_check=scan_check,
                    )

                try:
                    run_res = PolicyRunner(armd_client, policy_obj, **runner_kwargs).run()
                except LeaseError as exc:
                    return _abort(
                        trial_base, "lease_lost", str(exc), safety_fault=False,
                        reset_confirmation=reset_record, scan_pose_check=scan_check,
                        park={"requested": False, "parked": False, "detail": "not parked: lease_lost"},
                    )
                except (RunnerError, RebotError, ValueError) as exc:
                    faulted, f_reason, f_detail = _check_client_fault(armd_client)
                    return _abort(
                        trial_base, str(f_reason) if faulted else "runner_error",
                        f_detail if faulted else str(exc), safety_fault=faulted, safe_park=True,
                        reset_confirmation=reset_record, scan_pose_check=scan_check,
                    )

                run_res_dict = run_res.to_dict()
                if run_res.reason in NO_REACQUIRE_ABORT_REASONS:
                    return _abort(
                        trial_base, run_res.reason, run_res.detail,
                        safety_fault=(run_res.reason in SAFETY_FAULT_REASONS),
                        reset_confirmation=reset_record, scan_pose_check=scan_check, runner=run_res_dict,
                        park={"requested": False, "parked": False, "detail": f"not parked: {run_res.reason}"},
                    )
                if not run_res.ok:
                    faulted, f_reason, f_detail = _check_client_fault(armd_client)
                    return _abort(
                        trial_base, str(f_reason) if faulted else run_res.reason,
                        f_detail if faulted else run_res.detail, safety_fault=faulted, safe_park=True,
                        reset_confirmation=reset_record, scan_pose_check=scan_check, runner=run_res_dict,
                    )

                # Incomplete horizon trials are NOT scored; record separately as early_stop.
                if run_res.reason != "max_steps" or run_res.steps < horizon_val:
                    early_detail = (
                        f"stopped after {run_res.steps}/{horizon_val} steps ({run_res.reason}: {run_res.detail})"
                    )
                    park_info, p_abort = _park_after_early_stop(
                        armd_client, no_park=no_park, connect_timeout=connect_timeout, park_timeout_s=park_timeout_s
                    )
                    if p_abort is not None:
                        return _abort(
                            trial_base, p_abort[0], p_abort[1], safety_fault=p_abort[2],
                            reset_confirmation=reset_record, scan_pose_check=scan_check,
                            runner=run_res_dict, park=park_info,
                        )
                    trials.append({
                        **trial_base, "status": "early_stop", "valid": False, "early_stop": True,
                        "early_stop_reason": run_res.reason, "early_stop_detail": early_detail,
                        "missing_evidence": [], "grasped": None, "mated": None, "latched": None,
                        "success": None, "final_xy_err_mm": None, "abort_reason": None,
                        "abort_detail": None, "safety_fault": False, "reset_confirmation": reset_record,
                        "scan_pose_check": scan_check, "runner": run_res_dict, "park": park_info,
                    })
                    report = _persist(completed=(plan.trial_index == len(trial_plan) - 1))
                    continue

                scored, park_info, hold_abort, partial_ev = _hold_score_and_park(
                    armd_client, plan, target_xy_m=placements.target_xy_m, cam_obj=cam_obj,
                    borrowed_cam=borrowed_cam, ev_dir=ev_dir, max_frame_age_s=max_frame_age_s,
                    rubric_collector=rubric_collector, rubric_timeout_s=rubric_to_val,
                    no_park=no_park, connect_timeout=connect_timeout, park_timeout_s=park_timeout_s,
                )
                if hold_abort is not None or scored is None:
                    a_reason, a_detail, is_sf = hold_abort or ("hold_error", "missing scored output", False)
                    extra: dict[str, Any] = {
                        "reset_confirmation": reset_record, "scan_pose_check": scan_check,
                        "runner": run_res_dict, "park": park_info,
                    }
                    if partial_ev is not None:
                        extra["evidence"] = partial_ev
                    return _abort(trial_base, a_reason, a_detail, safety_fault=is_sf, **extra)

                trials.append({
                    **trial_base, **scored, "early_stop": False, "abort_reason": None,
                    "abort_detail": None, "safety_fault": False, "reset_confirmation": reset_record,
                    "scan_pose_check": scan_check, "runner": run_res_dict, "park": park_info,
                })
                report = _persist(completed=(plan.trial_index == len(trial_plan) - 1))

            except KeyboardInterrupt:
                cleaning_up = True
                faulted, f_reason, f_detail = _check_client_fault(armd_client)
                park_info = _safe_park_if_allowed(
                    armd_client,
                    reason=f_reason if faulted else "interrupted",
                    is_safety_fault=faulted,
                    no_park=no_park,
                    connect_timeout=min(connect_timeout, 5.0),
                    park_timeout=min(park_timeout_s, 15.0),
                )
                extra_int: dict[str, Any] = {"park": park_info}
                if reset_record is not None:
                    extra_int["reset_confirmation"] = reset_record
                if scan_check is not None:
                    extra_int["scan_pose_check"] = scan_check
                if run_res_dict is not None:
                    extra_int["runner"] = run_res_dict
                return _abort(
                    trial_base,
                    str(f_reason) if faulted else "interrupted",
                    f_detail if faulted else "Ctrl-C / SIGTERM",
                    safety_fault=faulted,
                    **extra_int,
                )

        return report
    finally:
        if installed_sigterm:
            try:
                signal.signal(signal.SIGTERM, old_sigterm)
            except ValueError:
                pass
        if cam_started and cam_obj is not None and hasattr(cam_obj, "close"):
            cam_obj.close()
