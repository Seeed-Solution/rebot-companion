"""Pre-motion safety checks and post-enable measured baseline verification."""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rebot.arm import Arm
from rebot.errors import ArmCommandRejected, RebotError, UnsupportedError

from . import types as T
from .proposal import resolve_baseline_from_kinematics
from .types import AbortError, PreflightError, PreflightPlan, ServoIdConfig

_EPS = 1e-9
_GRIPPER_CLOSED_EMPTY_RAD = 0.05  # measured within this of closed_rad = closed on nothing


def _num(v: Any) -> float | None:
    return float(v) if (not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))) else None


def _pos_int(v: Any) -> int | None:
    return int(v) if (not isinstance(v, bool) and isinstance(v, int) and v > 0) else None


def _hard_excluded(profile_id: str | None, gripper: int | None) -> dict[int, str]:
    out: dict[int, str] = {}
    if profile_id:
        low = profile_id.lower()
        out.update(T.HARD_EXCLUDED_AXES.get(low) or (T.HARD_EXCLUDED_AXES["rebot_b601dm"] if "b601" in low else {}))
    if gripper is not None:
        out[gripper] = "gripper"
    return out


def _parse_axes(
    raw: Sequence[str | int] | None, allowed: list[int], excluded: dict[int, str], dof: int, names: list[str]
) -> list[int]:
    if raw is None:
        return list(allowed)
    if not raw:
        raise PreflightError("INVALID_AXES", "axes list must not be empty")
    by_name, out = {n.lower(): i for i, n in enumerate(names)}, []
    for item in raw:
        if isinstance(item, bool):
            raise PreflightError("INVALID_AXES", f"invalid axis {item!r}")
        tok = str(item).strip()
        if isinstance(item, int):
            idx = item - 1 if 1 <= item <= dof else -1
        elif tok.lstrip("+-").isdigit():
            idx = int(tok, 10) - 1 if 1 <= int(tok, 10) <= dof else -1
        else:
            idx = by_name.get(tok.lower(), -1)
        if idx in excluded:
            raise PreflightError("EXCLUDED_AXIS", f"axis {item!r} ({names[idx]}) is hard-excluded: {excluded[idx]}")
        if idx < 0 or idx not in allowed:
            raise PreflightError("INVALID_AXES", f"axis {item!r} not allowed")
        if idx not in out:
            out.append(idx)
    return out


def _pose_vec(raw: Any, dof: int, arm_j: list[int]) -> list[float] | None:
    raw = raw.get("positions") if isinstance(raw, dict) else raw
    if not isinstance(raw, list):
        return None
    seq = [raw[j] for j in arm_j] if len(raw) == dof else (raw if len(raw) == len(arm_j) else None)
    vals = [_num(v) for v in seq] if seq is not None else []
    return [float(v) for v in vals] if (seq is not None and all(v is not None for v in vals)) else None


def _pose_ok(
    pos: Sequence[float], arm_j: Sequence[int], tgt: Sequence[float] | None, tols: Sequence[float], mt: float | None
) -> bool:
    if tgt is None:
        return False
    ds = [abs(float(pos[j]) - float(tgt[k])) for k, j in enumerate(arm_j)]
    return all(d <= float(tols[k]) + _EPS for k, d in enumerate(ds)) and (mt is None or sum(ds) <= mt + _EPS)


def _check_limits(
    pos: Sequence[float],
    axes: Sequence[int],
    amp: float,
    bounds: Sequence[Sequence[float | None]],
    names: Sequence[str],
    err_cls: type[PreflightError] | type[AbortError],
) -> None:
    for j in axes:
        hl, hh, pl, ph = bounds[j]
        lo, hi = float(pos[j]) - amp, float(pos[j]) + amp
        if hl is None or hh is None or hl >= hh:
            raise err_cls("LIMITS_MISSING", f"joint {names[j]} missing hard limits")
        out_h = lo < hl - _EPS or hi > hh + _EPS
        if out_h or (pl is not None and lo < pl - _EPS) or (ph is not None and hi > ph + _EPS):
            code = "LIMIT_VIOLATION" if err_cls is PreflightError else "ABORT_LIMIT_VIOLATION"
            raise err_cls(code, f"joint {names[j]} excitation exceeds limits")


def verify_measured_baseline(obs: Any, plan: PreflightPlan, *, check_cmd_match: bool = True) -> list[float]:
    """Re-verify start pose, joint limits, and pending command match on fresh measured state."""
    if not obs.feedback_valid or len(obs.positions) != plan.dof:
        raise AbortError("ABORT_FEEDBACK_INVALID", "invalid measured feedback after enable")
    if not _pose_ok(obs.positions, plan.arm_joints, plan.start_target, plan.start_tols, plan.start_max_total_dev):
        raise AbortError("ABORT_POSE_MISMATCH", f"measured state drifted from {plan.start_pose} pose after enable")
    _check_limits(obs.positions, plan.axes, plan.amplitude_rad, plan.joint_bounds, plan.joint_names, AbortError)
    if check_cmd_match and len(obs.commanded_positions) == plan.dof:
        ds = [abs(float(obs.commanded_positions[j]) - float(obs.positions[j])) for j in plan.arm_joints]
        mt = plan.start_max_total_dev
        if any(d > plan.start_tols[k] + _EPS for k, d in enumerate(ds)) or (mt is not None and sum(ds) > mt + _EPS):
            raise AbortError("ABORT_COMMAND_MISMATCH", "commanded vs measured position exceeds start tolerance")
    return [float(x) for x in obs.positions]


def run_preflight(arm: Arm, config: ServoIdConfig) -> PreflightPlan:
    """Validate capabilities, operator gates, bounds, pose, gripper, limits, and authoritative lag baseline."""
    try:
        importlib.import_module("pyarrow.parquet")
    except ImportError as exc:
        raise PreflightError("PYARROW_MISSING", "pyarrow required (`uv sync --extra record`)") from exc

    schema = arm.schema
    if not schema.has_teach("episodes"):
        raise PreflightError("UNSUPPORTED", "armd lacks teach.episodes capability")
    if hasattr(arm, "auth_status"):
        try:
            st = arm.auth_status()
            if isinstance(st, dict) and st.get("auth_enforced") and st.get("role") != "operator":
                has_pin = bool(config.operator_pin or getattr(getattr(arm.client, "auth", None), "has_pin", False))
                if not (has_pin and hasattr(arm, "unlock")):
                    raise PreflightError("OPERATOR_REQUIRED", "armd enforces operator PIN")
                arm.unlock(config.operator_pin)
        except (UnsupportedError, ArmCommandRejected) as exc:
            if isinstance(exc, ArmCommandRejected) and exc.status not in (404, 405, 501):
                raise PreflightError(exc.code or "AUTH_ERROR", str(exc)) from exc
    if config.dataset and config.dataset not in {d.get("name") for d in arm.datasets() if isinstance(d, dict)}:
        raise PreflightError("DATASET_NOT_FOUND", f"dataset {config.dataset!r} not found")

    raw_schema, safety = arm.client.request("GET", "/api/v1/observation/schema").json(), arm.safety()
    if not isinstance(raw_schema, dict) or not isinstance(safety, dict):
        raise PreflightError("SCHEMA_ERROR", "invalid observation schema or safety description")
    profile: dict[str, Any] | None = None
    if config.profile_path:
        try:
            profile = json.loads(Path(config.profile_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise PreflightError("PROFILE_INVALID", f"cannot load profile: {exc}") from exc
        pid_p = profile.get("profile_id", profile.get("id")) if isinstance(profile, dict) else None
        jn_p = profile.get("joint_names") if isinstance(profile, dict) else None
        if (
            not isinstance(profile, dict)
            or (pid_p is not None and pid_p != schema.profile_id)
            or ("dof" in profile and profile["dof"] != schema.dof)
            or (isinstance(jn_p, list) and [str(n) for n in jn_p] != list(schema.joint_names))
            or ("gripper_joint" in profile and profile["gripper_joint"] != schema.gripper_joint)
        ):
            raise PreflightError("PROFILE_MISMATCH", "profile metadata mismatch")

    follower = str((safety.get("device") or {}).get("follower") or "unknown")
    if follower not in ("mock", "sim") and not config.i_am_at_the_arm:
        raise PreflightError("OPERATOR_CONFIRMATION_REQUIRED", "real arm requires --i-am-at-the-arm")
    warnings = (
        []
        if (safety.get("hardware") or {}).get("physical_estop") is True
        else ["Arm has no physical E-stop (software stops only); keep power cut-off handy."]
    )

    caps, pid = schema.capabilities or {}, schema.profile_id
    is_dm = bool(caps.get("damiao_ranges") or (pid and "b601" in pid.lower()))
    is_ft = bool(schema.feetech_joints or (pid and "so_arm" in pid.lower()))
    dof, gripper = schema.dof, schema.gripper_joint
    arm_j = [j for j in range(dof) if j != gripper]
    arm_dof = len(arm_j)
    names = list(schema.joint_names) if len(schema.joint_names) == dof else [f"joint_{i + 1}" for i in range(dof)]
    excluded = _hard_excluded(pid, gripper)

    timing = safety.get("timing") if isinstance(safety.get("timing"), dict) else {}
    hz = (
        _pos_int(timing.get("control_hz"))
        or _pos_int(timing.get("tick_hz"))
        or _pos_int(raw_schema.get("control_hz"))
        or 100
    )
    tick_s = 1.0 / float(hz)
    served_s = max(tick_s, T.FEETECH_SERVED_PERIOD_S) if is_ft else tick_s

    sid = raw_schema.get("servo_identification") if isinstance(raw_schema.get("servo_identification"), dict) else {}
    psid = profile.get("servo_identification") if isinstance(profile, dict) else None
    for src_al in (sid.get("axes"), psid.get("axes") if isinstance(psid, dict) else None):
        if isinstance(src_al, list):
            for a in src_al:
                if isinstance(a, bool) or not isinstance(a, int) or not (0 <= a < dof):
                    raise PreflightError("INVALID_AXES", f"invalid servo_identification.axes: {src_al!r}")
                if a in excluded:
                    raise PreflightError("EXCLUDED_AXIS", f"axis {a + 1} ({names[a]}) hard-excluded: {excluded[a]}")
    raw_al = sid.get("axes", psid.get("axes") if isinstance(psid, dict) else None)
    if isinstance(raw_al, list) and raw_al:
        allowed = [j for j in dict.fromkeys(raw_al) if j not in excluded]
    elif is_dm and arm_dof == 6:
        allowed = [j for j in T.B601DM_DEFAULT_AXES if j in arm_j and j not in excluded]
    elif is_ft and arm_dof == 5:
        allowed = [j for j in T.SO_ARM101_DEFAULT_AXES if j in arm_j and j not in excluded]
    else:
        raise PreflightError("SERVO_ID_NOT_QUALIFIED", f"profile {pid!r} lacks servo_identification.axes")
    axes = _parse_axes(config.axes, allowed, excluded, dof, names)

    fe_d = timing.get("following_error") if isinstance(timing.get("following_error"), dict) else {}
    fe_max = _num(sid.get("following_error_max_rad")) or _num(fe_d.get("max_error_rad")) or 0.15
    caps_src = (sid, psid if isinstance(psid, dict) else {})
    amp_cap = min([T.MAX_AMPLITUDE_RAD] + [v for s in caps_src if (v := _num(s.get("max_amplitude_rad"))) and v > 0])
    amp = T.DEFAULT_AMPLITUDE_RAD if config.amplitude_rad is None else _num(config.amplitude_rad)
    if amp is None or not (T.MIN_AMPLITUDE_RAD <= amp <= amp_cap) or not (amp < fe_max):
        raise PreflightError("INVALID_AMPLITUDE", f"amplitude {config.amplitude_rad!r} out of range (max={amp_cap})")
    spd_ceil = min(
        [T.DM_MAX_SPEED_SCALE if is_dm else T.MAX_SPEED_SCALE]
        + [v for s in caps_src if (v := _num(s.get("max_speed_scale"))) and v > 0]
    )
    spd = spd_ceil if config.speed_scale is None else _num(config.speed_scale)
    if spd is None or not (T.MIN_SPEED_SCALE <= spd <= spd_ceil):
        raise PreflightError("INVALID_SPEED_SCALE", f"speed_scale must be in [{T.MIN_SPEED_SCALE}, {spd_ceil}]")
    rep_ok = not isinstance(config.repeats, bool) and isinstance(config.repeats, int)
    if not rep_ok or not (T.MIN_REPEATS <= config.repeats <= T.MAX_REPEATS):
        raise PreflightError("INVALID_REPEATS", f"repeats must be in {T.MIN_REPEATS}..{T.MAX_REPEATS}")
    settle = _num(config.settle_s)
    if settle is None or not (T.MIN_SETTLE_S <= settle <= T.MAX_SETTLE_S):
        raise PreflightError("INVALID_SETTLE_S", f"settle_s must be in [{T.MIN_SETTLE_S}, {T.MAX_SETTLE_S}]")
    if config.repeats == 1:
        warnings.append("repeats=1 is diagnostic-only: no proposal will be built.")
    if caps.get("collision_guard") is True and (arm.collision_guard() or {}).get("enabled") is not True:
        raise PreflightError("COLLISION_GUARD_REQUIRED", "collision guard is disabled")

    obs = arm.session.wait_for_observation(timeout=2.0)
    rp = raw_schema.get("resting_pose") if isinstance(raw_schema.get("resting_pose"), dict) else {}
    max_age = _pos_int(rp.get("feedback_max_age_ms")) or 200
    if obs.is_stopped or (obs.collision or {}).get("active") or obs.gravity_compensated or obs.disable_pending:
        raise PreflightError("ARM_NOT_READY", f"arm not ready ({obs.safety_state})")
    if not obs.feedback_valid or len(obs.positions) != dof or len(obs.velocities) != dof:
        raise PreflightError("FEEDBACK_INVALID", "invalid actuator feedback")
    ages = obs.feedback_age_ms[:dof]
    if len(ages) < dof or any(_num(a) is None or not (0.0 <= float(a) <= max_age) for a in ages):
        raise PreflightError("FEEDBACK_STALE", f"feedback_age_ms > {max_age} ms")
    if any(abs(float(v)) > (_num(rp.get("max_velocity")) or 0.05) + _EPS for v in obs.velocities):
        raise PreflightError("ARM_MOVING", "arm must be stationary")

    cmd = obs.commanded_positions if (obs.is_torqued and len(obs.commanded_positions) == dof) else obs.positions
    if gripper is not None:
        gp = raw_schema.get("gripper_policy")
        c_r, o_r = (_num(gp.get("closed_rad")), _num(gp.get("open_rad"))) if isinstance(gp, dict) else (None, None)
        if c_r is None or o_r is None or abs(o_r - c_r) <= 1e-4:
            raise PreflightError("GRIPPER_POLICY_INVALID", "invalid gripper_policy")
        span, sgn = abs(o_r - c_r), (1.0 if o_r >= c_r else -1.0)
        min_o = max(span - max(_num(gp.get("holding_gap_rad")) or 0.0, 0.0), 0.5 * span)  # type: ignore[union-attr]
        # empty = fully open, or closed onto its own stop (an object between the jaws keeps it from closing)
        closed_empty = all(
            abs(float(v) - c_r) <= _GRIPPER_CLOSED_EMPTY_RAD for v in (obs.positions[gripper], cmd[gripper])
        )
        if not closed_empty and any(
            (float(v) - c_r) * sgn < min_o - _EPS for v in (obs.positions[gripper], cmd[gripper])
        ):
            raise PreflightError(
                "GRIPPER_NOT_EMPTY", "gripper must be fully open or fully closed on nothing before starting"
            )

    tol = _num(sid.get("rest_pose_tolerance_rad")) or _num(raw_schema.get("rest_pose_tolerance_rad")) or 0.12
    rest_t = _pose_vec(rp.get("positions"), dof, arm_j) or _pose_vec(raw_schema.get("home_positions"), dof, arm_j)
    rt = rp.get("position_tolerances")
    valid_rt = isinstance(rt, list) and len(rt) == dof and all((_num(rt[j]) or 0.0) > 0.0 for j in arm_j)
    rest_tols = [float(rt[j]) for j in arm_j] if valid_rt else [tol] * arm_dof
    rest_mt = _num(rp.get("max_total_deviation"))
    insp_t = None
    for src in (raw_schema, profile or {}):
        pr = (src.get("ui") or {}).get("presets") if isinstance(src.get("ui"), dict) else None
        if isinstance(pr, dict) and "inspect" in pr and (insp_t := _pose_vec(pr["inspect"], dof, arm_j)) is not None:
            break

    ok_r = config.pose in (None, "rest") and _pose_ok(obs.positions, arm_j, rest_t, rest_tols, rest_mt)
    ok_i = config.pose in (None, "inspect") and _pose_ok(obs.positions, arm_j, insp_t, [tol] * arm_dof, None)
    if not (ok_r or ok_i):
        raise PreflightError("POSE_MISMATCH", "arm not at rest/inspect start pose")
    start_pose, start_mt = ("rest", rest_mt) if ok_r else ("inspect", None)
    start_target, start_tols = list(rest_t if ok_r else insp_t), (rest_tols if ok_r else [tol] * arm_dof)  # type: ignore[arg-type]

    bounds: list[list[float | None]] = [[None, None, None, None] for _ in range(dof)]
    raw_lim = raw_schema.get("limits")
    entries: list[tuple[int, Any]] = list(enumerate(raw_lim[:dof])) if isinstance(raw_lim, list) else []
    sj = (safety.get("limits") or {}).get("joints") if isinstance(safety.get("limits"), dict) else None
    if isinstance(sj, list):
        by_n = {n: i for i, n in enumerate(names)}
        entries.extend(
            (by_n[e["name"]] if isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"] in by_n else i, e)
            for i, e in enumerate(sj)
        )
    for i, e in entries:
        if 0 <= i < dof and isinstance(e, dict):
            for key, slot, fn in (
                ("min_position", 0, max),
                ("min", 0, max),
                ("max_position", 1, min),
                ("max", 1, min),
                ("planning_min", 2, max),
                ("planning_max", 3, min),
            ):
                if (v := _num(e.get(key))) is not None:
                    cur = bounds[i][slot]
                    bounds[i][slot] = v if cur is None else fn(cur, v)
    _check_limits(obs.positions, axes, amp, bounds, names, PreflightError)

    kin, kst = None, "invalid"
    try:
        res = arm.client.request("GET", "/api/v1/kinematics/model")
        if getattr(res, "status", None) in (404, 405, 501):
            kst = "unsupported"
        elif getattr(res, "ok", False) and isinstance((d := res.json()), dict):
            kin, kst = d, "ok"
    except (UnsupportedError, ArmCommandRejected) as exc:
        if isinstance(exc, UnsupportedError) or exc.status in (404, 405, 501) or exc.code == "UNSUPPORTED":
            kst = "unsupported"
    except ValueError:
        pass
    except RebotError as exc:
        raise PreflightError(exc.code or "KINEMATICS_ERROR", str(exc)) from exc
    base = resolve_baseline_from_kinematics(kin, arm_dof=arm_dof) if (kst == "ok" and kin is not None) else None
    base_reason = (
        None
        if base is not None
        else (f"authoritative armd jog_lag baseline unavailable (/api/v1/kinematics/model {kst})")
    )
    return PreflightPlan(
        pid,
        follower,
        dof,
        arm_dof,
        arm_j,
        gripper,
        names,
        axes,
        amp,
        config.repeats,
        config.repeats == 1,
        spd,
        settle,
        float(config.pre_roll_s),
        float(config.post_roll_s),
        tick_s,
        base.served_period_s if base is not None else served_s,
        fe_max,
        0.05,
        base,
        base_reason,
        start_pose,
        start_target,
        start_tols,
        start_mt,
        [tuple(b) for b in bounds],
        warnings,
        float(max_age) / 1000.0,
    )
