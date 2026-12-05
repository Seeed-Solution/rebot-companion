"""Real-arm fixed-placement evaluation harness (Step 4: ``rebot-s2r eval-real``).

Runs a policy bundle across versioned fixed placements via :class:`PolicyRunner`:
1. Validates the versioned placements JSON (``schema: 1``) and policy hashes up front.
2. Verifies ``armd`` safety state and named ``scan_pose`` before arming; rejects ``--yes`` on
   non-mock/sim followers.
3. Per trial: confirms scene reset (operator prompt, or ``--yes`` only on mock/sim), moves to and
   verifies ``scan_pose``, executes the policy with ``park=False`` for the configured horizon
   (default 200 steps at 20 Hz), captures held-pose evidence and rubric scores before parking,
   then parks and atomically updates the ``schema: 1`` JSON report.
4. Stops immediately on safety faults (never clears faults) and preserves partial results.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rebot.client import ArmdClient, ArmSession, ArmStatus, ObservationSchema
from rebot.errors import RebotError

from ..lerobot_recorder import CameraStream, armd_url, camera_url
from ..policy_runner import (
    DEFAULT_LEAD_RAD,
    DEFAULT_MAX_VELOCITY_RAD_S,
    SIM_FOLLOWERS,
    Policy,
    PolicyRunner,
    RunnerError,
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
    "DEFAULT_EVAL_FPS", "DEFAULT_HORIZON_STEPS", "DEFAULT_PARK_TIMEOUT_S",
    "DEFAULT_SCAN_MOVE_TIMEOUT_S", "DEFAULT_SCAN_POSE_TOL_RAD", "DEFAULT_SERVO_HZ",
    "DEFAULT_SPEED_SCALE", "PLACEMENTS_SCHEMA_VERSION", "SAFETY_FAULT_REASONS",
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
DEFAULT_SCAN_POSE_TOL_RAD = 0.05
DEFAULT_SCAN_MOVE_TIMEOUT_S = 30.0
DEFAULT_PARK_TIMEOUT_S = 30.0
SAFETY_FAULT_REASONS = frozenset({"fault", "estop", "collision_hold", "blocked"})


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


def _serialize_held_observation(obs: ArmStatus, *, captured_at_utc: str | None = None) -> dict[str, Any]:
    return {
        "captured_at_utc": captured_at_utc or _utc_now_iso(),
        "captured_while_held": bool(obs.is_torqued and obs.is_operational and not obs.is_stopped),
        "safety_state": obs.safety_state,
        "is_torqued": bool(obs.is_torqued),
        "positions_rad": [round(float(p), 6) for p in obs.positions],
        "commanded_positions_rad": (
            [round(float(p), 6) for p in obs.commanded_positions] if obs.commanded_positions is not None else None
        ),
        "tcp": obs.tcp.to_dict() if obs.tcp is not None else None,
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
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> bool:
    """Interactive operator confirmation for scene reset prior to arming."""
    label_part = f" ({trial.fixture.label})" if trial.fixture.label else ""
    output_fn(
        f"[eval-real] Trial {trial.trial_index + 1}: fixture #{trial.fixture.index} '{trial.fixture.id}'{label_part}, "
        f"repeat {trial.repeat_index + 1}/{trial.repeat_total}, scan_pose='{placements.scan_pose}', "
        f"start_pose_base={json.dumps(trial.fixture.start_pose_base)}"
    )
    try:
        answer = input_fn("Confirm scene is independently reset to this fixture and workspace is clear [y/N]: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes")


def prompt_operator_rubric(
    trial: TrialPlan,
    held_observation: Mapping[str, Any],
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Prompt operator for stage rubric (grasp, mate, latch) and final bracket XY error (mm)."""
    output_fn(
        f"[eval-real] Score held trial {trial.trial_index + 1} (fixture='{trial.fixture.id}', "
        f"safety_state={held_observation.get('safety_state')}, torqued={held_observation.get('is_torqued')}):"
    )
    stages: dict[str, Any] = {}
    for stage in STAGES:
        try:
            raw = input_fn(f"  Stage '{stage}' passed? [y/n, blank=missing]: ")
        except EOFError:
            raw = ""
        parsed = _parse_yes_no_optional(raw)
        stages[stage] = None if parsed is None else {"passed": parsed, "source": "operator"}

    try:
        raw_xy = input_fn("  Final bracket XY error (mm, blank=missing): ")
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
    return {
        "stages": stages,
        "final_xy_err_mm": None if xy_val is None else {"value_mm": xy_val, "source": "operator"},
    }


def _extract_rubric_parts(raw: Mapping[str, Any] | None) -> tuple[Mapping[str, Any] | None, Any, str]:
    if not isinstance(raw, Mapping):
        return None, None, "operator"
    src = raw.get("source")
    source = src.strip() if isinstance(src, str) and src.strip() else "operator"
    stages = raw["stages"] if isinstance(raw.get("stages"), Mapping) else {k: raw[k] for k in STAGES if k in raw}
    return stages, raw.get("final_xy_err_mm"), source


def _verify_scan_pose_exists(client: ArmdClient, schema: ObservationSchema, scan_pose_name: str) -> list[float]:
    """Verify named scan pose exists in armd and matches schema DOF and joint limits."""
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


def _try_park_session(session: ArmSession, *, timeout_s: float) -> dict[str, Any]:
    """Park via ``session.unload`` only when operational and torqued (never clears faults)."""
    try:
        obs = session.wait_for_observation(2.0)
    except RebotError as exc:
        return {"requested": True, "parked": False, "detail": f"park skipped: {exc}"}
    faulted, reason, detail = _is_obs_faulted(obs)
    if faulted:
        return {
            "requested": False,
            "parked": False,
            "detail": f"not parked: safety fault {reason} ({detail})",
            "safety_fault": True,
            "fault_reason": reason,
            "fault_detail": detail,
        }
    if not obs.is_torqued:
        return {"requested": True, "parked": True, "detail": "already torque off"}
    if not obs.is_operational:
        return {"requested": True, "parked": False, "detail": f"not parked: state {obs.safety_state}"}
    try:
        session.unload(wait=True, timeout=timeout_s)
        return {"requested": True, "parked": True, "detail": "parked"}
    except RebotError as exc:
        return {"requested": True, "parked": False, "detail": f"park failed: {exc}"}


def _safe_park_if_allowed(
    client: ArmdClient,
    *,
    is_safety_fault: bool,
    no_park: bool,
    connect_timeout: float,
    park_timeout: float,
) -> dict[str, Any]:
    if is_safety_fault:
        return {"requested": False, "parked": False, "detail": "not parked: safety fault"}
    if no_park:
        return {"requested": False, "parked": False, "detail": "holding (--no-park)"}
    try:
        obs = client.get_observation()
    except RebotError as exc:
        return {"requested": False, "parked": False, "detail": f"observation unavailable: {exc}"}
    faulted, reason, detail = _is_obs_faulted(obs)
    if faulted:
        return {"requested": False, "parked": False, "detail": f"not parked: safety fault {reason} ({detail})"}
    if not obs.is_torqued:
        return {"requested": False, "parked": True, "detail": "torque already off"}
    try:
        with ArmSession(
            client,
            client_id=f"rebot-s2r-eval-park-{os.getpid()}",
            safe_exit="off",
            connect_timeout=connect_timeout,
        ) as session:
            return _try_park_session(session, timeout_s=park_timeout)
    except RebotError as exc:
        return {"requested": True, "parked": False, "detail": f"park failed: {exc}"}


class _BorrowedCamera:
    """Expose only ``latest()`` to PolicyRunner so the harness owns camera start/close across trials."""

    def __init__(self, camera: Any) -> None:
        self._camera = camera

    def latest(self) -> Any:
        return self._camera.latest()


def _capture_final_camera_frame(camera: Any, evidence_dir: Path | None, trial_index: int) -> dict[str, Any] | None:
    """Capture newest frame metadata (and optional PNG file) while arm is held."""
    if camera is None or not hasattr(camera, "latest"):
        return None
    item = camera.latest()
    if item is None:
        return None
    rx_s, raw_frame = item
    meta: dict[str, Any] = {"rx_monotonic_s": round(float(rx_s), 6), "path": None}
    if evidence_dir is None:
        return meta
    try:
        import numpy as np
        from PIL import Image

        frame_obj = getattr(raw_frame, "frame", raw_frame)
        arr = frame_obj if isinstance(frame_obj, np.ndarray) else frame_obj.to_ndarray(format="rgb24")
        evidence_dir.mkdir(parents=True, exist_ok=True)
        frame_path = evidence_dir / f"trial_{trial_index:03d}_held.png"
        Image.fromarray(np.ascontiguousarray(arr[..., :3], dtype=np.uint8)).save(frame_path)
        meta["path"] = str(frame_path)
    except Exception as exc:
        meta["capture_error"] = str(exc)
    return meta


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
        obs = session.wait_for_observation(connect_timeout)
        faulted, f_reason, f_detail = _is_obs_faulted(obs)
        if faulted:
            return fail_check, (str(f_reason), str(f_detail), True)
        if not (obs.is_torqued and obs.is_operational):
            session.torque(True)
            deadline = time.monotonic() + connect_timeout
            while not (obs.is_torqued and obs.is_operational):
                if time.monotonic() > deadline:
                    return fail_check, ("not_armed", f"torque on timed out (state {obs.safety_state})", False)
                obs = session.wait_for_observation(connect_timeout)
                faulted, f_reason, f_detail = _is_obs_faulted(obs)
                if faulted:
                    return fail_check, (str(f_reason), str(f_detail), True)

        res = session.move_to_pose(scan_pose_name, speed_scale=speed_scale, include_gripper=True, timeout=move_timeout)
        obs = session.wait_for_observation(connect_timeout)
        faulted, f_reason, f_detail = _is_obs_faulted(obs)
        if faulted:
            return fail_check, (str(f_reason), str(f_detail), True)
        if not res.ok:
            action = res.action
            detail = (action.message or action.code or action.state) if action else "move_to_pose failed"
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
    except RebotError as exc:
        try:
            obs_after = client.get_observation()
        except RebotError:
            obs_after = None
        faulted, f_reason, f_detail = _is_obs_faulted(obs_after)
        if faulted:
            return fail_check, (str(f_reason), str(f_detail), True)
        return fail_check, ("scan_pose_failed", str(exc), False)
    finally:
        try:
            session.close()
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("closing scan-pose setup session failed: %s", exc)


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


def _hold_score_and_park(
    client: ArmdClient,
    plan: TrialPlan,
    *,
    cam_obj: Any,
    ev_dir: Path | None,
    rubric_collector: RubricInputFn,
    no_park: bool,
    connect_timeout: float,
    park_timeout_s: float,
) -> tuple[dict[str, Any] | None, dict[str, Any], tuple[str, str, bool] | None, dict[str, Any] | None]:
    """Hold arm with active heartbeats, capture final evidence + rubric, then park.

    Returns ``(scored_or_None, park_info, abort_tuple_or_None, partial_evidence_or_None)``.
    """
    hold_session = ArmSession(
        client, client_id=f"rebot-s2r-eval-hold-{os.getpid()}", safe_exit="off", connect_timeout=connect_timeout
    )
    try:
        hold_session.open()
        held_obs = hold_session.wait_for_observation(connect_timeout)
        faulted, f_reason, f_detail = _is_obs_faulted(held_obs)
        if faulted:
            park = {"requested": False, "parked": False, "detail": f"not parked: {f_reason}"}
            return None, park, (str(f_reason), str(f_detail), True), None

        held_dict = _serialize_held_observation(held_obs)
        frame_meta = _capture_final_camera_frame(cam_obj, ev_dir, plan.trial_index)
        try:
            raw_rubric = rubric_collector(plan, held_dict)
        except KeyboardInterrupt:
            park = (
                {"requested": False, "parked": False, "detail": "holding (--no-park)"}
                if no_park
                else _try_park_session(hold_session, timeout_s=park_timeout_s)
            )
            return None, park, ("interrupted", "interrupted during rubric input", False), {
                "held_observation": held_dict,
                "final_frame": frame_meta,
            }

        stages_in, xy_in, default_src = _extract_rubric_parts(raw_rubric)
        scored = score_trial_evidence(
            stages=stages_in,
            final_xy_err_mm=xy_in,
            held_observation=held_dict,
            require_held_observation=True,
            default_source=default_src,
            extra_evidence={"final_frame": frame_meta},
        )
        park = (
            {"requested": False, "parked": False, "detail": "holding (--no-park)"}
            if no_park
            else _try_park_session(hold_session, timeout_s=park_timeout_s)
        )
        if park.get("safety_fault"):
            abort = (
                str(park.get("fault_reason") or "fault"),
                str(park.get("fault_detail") or park.get("detail") or ""),
                True,
            )
            return None, park, abort, scored["evidence"]
        return scored, park, None, None
    except RebotError as exc:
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


def _check_client_fault(client: ArmdClient) -> tuple[bool, str | None, str | None]:
    try:
        return _is_obs_faulted(client.get_observation())
    except RebotError:
        return False, None, None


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

    if auto_confirm and follower not in SIM_FOLLOWERS:
        raise S2REvalError(
            f"--yes is only permitted on mock/sim followers (got follower={follower or 'unknown'!r}); "
            "remove --yes and confirm each scene reset interactively"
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
        max_start_gap_rad=max_start_gap_rad,
        ramp_seconds=ramp_val,
        ema_alpha=ema_alpha,
        scan_pose_tol_rad=scan_tol_val,
        stall_s=stall_s,
        max_frame_age_s=max_frame_age_s,
    )

    out_file = Path(out_path)
    ev_dir = Path(evidence_dir) if evidence_dir is not None else None
    trials: list[dict[str, Any]] = []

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
    runner_kwargs: dict[str, Any] = {
        "camera": _BorrowedCamera(cam_obj) if cam_obj is not None else None,
        "fps": fps_val, "servo_hz": servo_hz_val, "max_seconds": effective_max_seconds, "max_steps": horizon_val,
        "park": False, "operator_present": operator_present, "speed_scale": speed_val,
        "max_start_gap_rad": max_start_gap_rad, "ramp_seconds": ramp_val, "ema_alpha": ema_alpha,
        "stall_s": stall_s, "max_frame_age_s": max_frame_age_s, "max_obs_age_s": max_obs_age_s,
        "connect_timeout": connect_timeout, "action_units": action_units, "state_units": state_units,
        "override_unit_mode": override_unit_mode, "lerobot_calib": lerobot_calib, "release_gate": release_gate,
        "shadow_evidence": shadow_evidence, "scene_id": scene_id, "tool_id": tool_id,
        "calibration_digest": calibration_digest,
    }

    try:
        for plan in trial_plan:
            trial_base: dict[str, Any] = {
                "trial_index": plan.trial_index, "fixture_id": plan.fixture.id,
                "fixture_index": plan.fixture.index, "fixture_label": plan.fixture.label,
                "repeat_index": plan.repeat_index, "repeat_total": plan.repeat_total,
                "scan_pose": plan.scan_pose, "start_pose_base": dict(plan.fixture.start_pose_base),
            }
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
            except KeyboardInterrupt:
                return _abort(
                    trial_base, "interrupted", "Ctrl-C / SIGTERM", safety_fault=False, safe_park=True,
                    reset_confirmation=reset_record, scan_pose_check=scan_check,
                )
            except (RunnerError, RebotError, ValueError) as exc:
                faulted, f_reason, f_detail = _check_client_fault(armd_client)
                return _abort(
                    trial_base, str(f_reason) if faulted else "runner_error",
                    f_detail if faulted else str(exc), safety_fault=faulted, safe_park=True,
                    reset_confirmation=reset_record, scan_pose_check=scan_check,
                )

            if run_res.reason in SAFETY_FAULT_REASONS:
                return _abort(
                    trial_base, run_res.reason, run_res.detail, safety_fault=True,
                    reset_confirmation=reset_record, scan_pose_check=scan_check, runner=run_res.to_dict(),
                    park={"requested": False, "parked": False, "detail": f"not parked: {run_res.reason}"},
                )
            if not run_res.ok:
                faulted, f_reason, f_detail = _check_client_fault(armd_client)
                return _abort(
                    trial_base, str(f_reason) if faulted else run_res.reason,
                    f_detail if faulted else run_res.detail, safety_fault=faulted, safe_park=True,
                    reset_confirmation=reset_record, scan_pose_check=scan_check, runner=run_res.to_dict(),
                )

            scored, park_info, hold_abort, partial_ev = _hold_score_and_park(
                armd_client, plan, cam_obj=cam_obj, ev_dir=ev_dir, rubric_collector=rubric_collector,
                no_park=no_park, connect_timeout=connect_timeout, park_timeout_s=park_timeout_s,
            )
            if hold_abort is not None or scored is None:
                a_reason, a_detail, is_sf = hold_abort or ("hold_error", "missing scored output", False)
                extra: dict[str, Any] = {
                    "reset_confirmation": reset_record, "scan_pose_check": scan_check,
                    "runner": run_res.to_dict(), "park": park_info,
                }
                if partial_ev is not None:
                    extra["evidence"] = partial_ev
                return _abort(trial_base, a_reason, a_detail, safety_fault=is_sf, **extra)

            trials.append({
                **trial_base, **scored, "abort_reason": None, "abort_detail": None, "safety_fault": False,
                "reset_confirmation": reset_record, "scan_pose_check": scan_check,
                "runner": run_res.to_dict(), "park": park_info,
            })
            report = _persist(completed=(plan.trial_index == len(trial_plan) - 1))

        return report
    finally:
        if cam_started and cam_obj is not None and hasattr(cam_obj, "close"):
            cam_obj.close()
