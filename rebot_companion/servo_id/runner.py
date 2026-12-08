"""Public-SDK excitation runner for host-side servo identification."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any

from rebot.arm import Arm
from rebot.errors import RebotError

from .fit import fit_joint_episode
from .parquet_io import decode_episode_parquet
from .preflight import run_preflight, verify_measured_baseline
from .proposal import build_proposal
from .types import AbortError, JointFitResult, PreflightPlan, ServoIdConfig, ServoIdReport


def _check_obs(obs: Any, base: Sequence[float], aj: int | None, plan: PreflightPlan) -> None:
    bad = (
        obs.is_stopped
        or not obs.is_torqued
        or (obs.collision or {}).get("active")
        or obs.gravity_compensated
        or obs.disable_pending
        or not obs.feedback_valid
    )
    if bad:
        code = (
            "ABORT_ARM_STOPPED"
            if obs.is_stopped
            else ("ABORT_TORQUE_OFF" if not obs.is_torqued else "ABORT_UNSAFE_STATE")
        )
        raise AbortError(code, f"unsafe arm state ({obs.safety_state}, torqued={obs.is_torqued})")
    for k in range(plan.dof):
        if k != aj and abs(float(obs.positions[k]) - base[k]) > plan.off_axis_tol_rad + 1e-9:
            raise AbortError("ABORT_OFF_AXIS_DRIFT", f"idle joint {plan.joint_names[k]} drifted")
    if aj is not None and len(obs.commanded_positions) == plan.dof:
        err = abs(float(obs.positions[aj]) - float(obs.commanded_positions[aj]))
        if err > plan.following_error_max_rad + 1e-9:
            raise AbortError("ABORT_FOLLOWING_ERROR", f"joint {plan.joint_names[aj]} error {err:.4f} rad")


def _sleep_mon(arm: Arm, dur_s: float, base: Sequence[float], aj: int | None, plan: PreflightPlan) -> None:
    dl = time.monotonic() + max(0.0, float(dur_s))
    while time.monotonic() < dl:
        _check_obs(arm.session.wait_for_observation(timeout=min(1.0, max(0.05, dl - time.monotonic()))), base, aj, plan)


def _jog_leg(arm: Arm, tgt: Sequence[float], spd: float, base: Sequence[float], aj: int, plan: PreflightPlan) -> None:
    body = {"target_positions": [float(x) for x in tgt], "speed_scale": float(spd)}
    ack = arm.session.command("/api/v1/motion/jog", body)
    aid = ack.get("action_id") if isinstance(ack, dict) else None
    ed = ack.get("expected_duration_s") if isinstance(ack, dict) else None
    dur_ok = isinstance(ed, (int, float)) and not isinstance(ed, bool) and math.isfinite(ed)
    tmo = max(2.0 * float(ed) + 3.0, 5.0) if dur_ok else 10.0
    dl = time.monotonic() + tmo
    while True:
        rem = dl - time.monotonic()
        if rem <= 0:
            raise AbortError("ABORT_MOTION_TIMEOUT", f"jog leg timed out after {tmo:.1f}s")
        obs = arm.session.wait_for_observation(timeout=min(1.0, rem))
        _check_obs(obs, base, aj, plan)
        if isinstance(aid, int) and not isinstance(aid, bool):
            for c in (obs.action, obs.previous_action):
                if c is not None and c.id == aid:
                    if c.state == "done":
                        return
                    if c.state in ("failed", "cancelled"):
                        raise AbortError("ABORT_ACTION_FAILED", f"jog {aid} {c.state} ({c.code or c.message})")
        elif abs(float(obs.positions[aj]) - float(tgt[aj])) <= 0.005 and abs(float(obs.velocities[aj])) <= 0.05:
            return


def _check_post_state(arm: Arm) -> tuple[bool | None, str | None]:
    """Re-read arm.state() before building a proposal: require no fault, no collision, lease held."""
    if getattr(arm.session, "has_lease", True) is not True or getattr(arm, "_guard_tripped", False):
        return None, "post-run state check failed: control lease lost"
    try:
        st = arm.state()
    except Exception as exc:
        return None, f"post-run state check failed: {exc}"
    torqued = bool(getattr(st, "is_torqued", False))
    s_low = str(getattr(st, "safety_state", "")).lower()
    if (
        getattr(st, "is_stopped", False)
        or getattr(st, "fault", None)
        or getattr(st, "fault_reason", None)
        or s_low in ("fault", "estop", "e_stop")
    ):
        return torqued, f"post-run state check failed: fault/stopped ({getattr(st, 'safety_state', 'unknown')})"
    if (getattr(st, "collision", None) or {}).get("active"):
        return torqued, "post-run state check failed: collision active"
    return (
        (torqued, None)
        if getattr(arm.session, "has_lease", True) is True
        else (torqued, "post-run state check failed: control lease lost")
    )


def _stop_quiet(arm: Arm) -> None:
    try:
        arm.stop()
    except Exception:
        pass


def run_servo_id(
    config: ServoIdConfig,
    *,
    arm_factory: Callable[[ServoIdConfig], Arm] | None = None,
    progress_cb: Callable[[str], None] | None = None,
    warn_cb: Callable[[str], None] | None = None,
) -> ServoIdReport:
    """Run host-side servo identification using standard public ``rebot.Arm`` APIs (never parks/recovers)."""
    arm = (
        arm_factory(config)
        if arm_factory is not None
        else Arm(
            host=config.host,
            port=config.port,
            enable=False,
            park_on_exit=False,
            obs_hz=config.obs_hz,
            operator_pin=config.operator_pin,
            operator_token=config.operator_token,
            allow_insecure_operator_auth=config.allow_insecure_auth,
        )
    )
    arm.park_on_exit = False
    with arm:
        plan = run_preflight(arm, config)
        if warn_cb:
            for w in plan.warnings:
                warn_cb(w)
        results: list[JointFitResult] = []
        stopped = False
        try:
            obs = arm.session.latest_observation() or arm.session.wait_for_observation(timeout=2.0)
            if not obs.is_torqued:
                arm.enable()
            obs = arm.session.wait_for_observation(timeout=2.0)
            base = verify_measured_baseline(obs, plan, check_cmd_match=True)
            _check_obs(obs, base, None, plan)
            for n_i, j in enumerate(plan.axes, start=1):
                jname = plan.joint_names[j]
                if progress_cb is not None:
                    progress_cb(f"[{n_i}/{len(plan.axes)}] exciting {jname} (index {j})")
                with arm.record(dataset=config.dataset, task=f"servo_id_{jname}") as rec:
                    try:
                        _sleep_mon(arm, plan.pre_roll_s, base, j, plan)
                        for _ in range(plan.repeats):
                            for sgn in (1.0, -1.0):
                                tgt = list(base)
                                tgt[j] = base[j] + sgn * plan.amplitude_rad
                                _jog_leg(arm, tgt, plan.speed_scale, base, j, plan)
                                _sleep_mon(arm, plan.settle_s, base, j, plan)
                                _jog_leg(arm, base, plan.speed_scale, base, j, plan)
                                _sleep_mon(arm, max(0.5 * plan.settle_s, 0.5), base, j, plan)
                        _sleep_mon(arm, plan.post_roll_s, base, j, plan)
                    except BaseException:
                        _stop_quiet(arm)
                        stopped = True
                        raise
                if not rec.episode_id:
                    raise AbortError("ABORT_RECORD_SAVE_FAILED", f"no episode id for {jname}")
                ep = decode_episode_parquet(arm.client.get_episode_data(rec.episode_id, schema=arm.schema))
                results.append(
                    fit_joint_episode(
                        ep,
                        joint_index=j,
                        joint_name=jname,
                        expected_amplitude_rad=plan.amplitude_rad,
                        expected_repeats=plan.repeats,
                        tick_period_s=plan.tick_period_s,
                        served_period_s=plan.served_period_s,
                        episode_id=rec.episode_id,
                        same_tick_feedback=(plan.follower == "mock"),
                        max_rx_age_s=plan.max_feedback_age_s,
                    )
                )
            tev = "strong" if results and all(r.timing_evidence == "strong" for r in results) else "weak"
            final_torqued, post_err = _check_post_state(arm)
            prop, lerr = (
                (None, post_err)
                if post_err is not None
                else build_proposal(
                    joints=results,
                    baseline=plan.baseline_lag,
                    tick_period_s=plan.tick_period_s,
                    arm_dof=plan.arm_dof,
                    arm_joints=plan.arm_joints,
                    complete=True,
                    diagnostic_only=plan.diagnostic_only,
                    baseline_reason=plan.baseline_reason,
                )
            )
            return ServoIdReport(
                True,
                None,
                None,
                tev,
                plan.profile_id,
                plan.follower,
                plan.tick_period_s,
                plan.diagnostic_only,
                final_torqued,
                f"holding_at_{plan.start_pose}",
                plan.start_pose,
                list(plan.warnings),
                results,
                lerr,
                prop,
            )
        except BaseException as exc:
            if not stopped:
                _stop_quiet(arm)
            code = (
                exc.code
                if isinstance(exc, (AbortError, RebotError)) and getattr(exc, "code", None)
                else ("ABORT_SIGNAL" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "ABORT_ERROR")
            )
            tev = "strong" if results and all(r.timing_evidence == "strong" for r in results) else "weak"
            return ServoIdReport(
                False,
                str(code),
                str(getattr(exc, "message", None) or exc or type(exc).__name__),
                tev,
                plan.profile_id,
                plan.follower,
                plan.tick_period_s,
                plan.diagnostic_only,
                None,
                "aborted",
                plan.start_pose,
                list(plan.warnings),
                results,
                None,
                None,
            )
