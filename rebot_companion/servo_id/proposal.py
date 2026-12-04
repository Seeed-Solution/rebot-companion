"""Lag-model speed cap derivation, baseline resolution, and jog_lag proposal builder."""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import ROUND_CEILING, Decimal
from typing import Any

from . import types as T
from .types import EffectiveLagBaseline, JointFitResult, ServoIdProposal

_DM_J13_TAU, _DM_J46_TAU = 0.70, 0.185
_FT_TAU, _FT_DB, _FT_BUS, _SCHED_AGE = 0.12, 0.03, 0.04, 0.03


def _fin(v: Any) -> float | None:
    return float(v) if (not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))) else None


def _nonneg_list(v: Any, n: int) -> list[float] | None:
    if not isinstance(v, list) or len(v) != n:
        return None
    vals = [_fin(x) for x in v]
    return [float(x) for x in vals] if all(x is not None and x >= 0.0 for x in vals) else None


def derive_joint_lag_cap(
    tau_s: float, dead_band_rad: float, feedback_age_s: float, period_s: float, servo_max_lead_rad: float
) -> float | None:
    """Derive one joint's lag-model speed cap v_lag (rad/s); exact port of armd/src/jog/lag.rs."""
    vals = (tau_s, dead_band_rad, feedback_age_s, period_s, servo_max_lead_rad)
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in vals):
        raise ValueError("non-finite or out-of-range jog_lag input")
    if tau_s < 0.0 or dead_band_rad < 0.0 or feedback_age_s < 0.0 or period_s <= 0.0 or servo_max_lead_rad <= 0.0:
        raise ValueError("non-finite or out-of-range jog_lag input")
    if tau_s == 0.0 and dead_band_rad == 0.0:
        return None
    num = T.LAG_HOLD_FRAC * servo_max_lead_rad - T.LAG_MARGIN_RAD - dead_band_rad
    den = tau_s + feedback_age_s + period_s
    if num <= 0.0 or den <= 0.0 or not math.isfinite(num / den) or (num / den) <= 0.0:
        raise ValueError("jog_lag headroom or derived velocity invalid")
    return num / den


def _caps(tau: list[float], db: list[float], age: float, per: float, lead: float) -> list[float | None]:
    return [derive_joint_lag_cap(t, b, age, per, lead) for t, b in zip(tau, db)]

def resolve_baseline_from_kinematics(kin_model: dict[str, Any], *, arm_dof: int) -> EffectiveLagBaseline | None:
    """Extract and validate authoritative jog_lag baseline from GET /api/v1/kinematics/model."""
    if not isinstance(kin_model, dict) or arm_dof <= 0:
        return None
    snap = kin_model["snapshot"] if isinstance(kin_model.get("snapshot"), dict) else kin_model
    raw_rev = kin_model.get("model_rev")
    rev = raw_rev if isinstance(raw_rev, str) and raw_rev else None
    jl = snap.get("jog_lag")
    if (snap.get("arm_dof") is not None and snap.get("arm_dof") != arm_dof) or not isinstance(jl, dict):
        return None
    tau, db = _nonneg_list(jl.get("tau_s"), arm_dof), _nonneg_list(jl.get("dead_band_rad"), arm_dof)
    age = _fin(jl.get("feedback_age_s"))
    per = _fin(jl.get("period_s") if jl.get("period_s") is not None else snap.get("served_period_s"))
    lead = _fin(snap.get("servo_max_lead_rad"))
    bad_v = tau is None or db is None or age is None or age < 0.0 or per is None or per <= 0.0
    if bad_v or lead is None or lead <= 0.0:
        return None
    raw_mv = jl.get("max_velocity")
    if raw_mv is not None and (not isinstance(raw_mv, list) or len(raw_mv) != arm_dof):
        return None
    try:
        caps = _caps(tau, db, age, per, lead)
    except ValueError:
        return None
    if raw_mv is not None:
        for gr, exp in zip(raw_mv, caps):
            g = _fin(gr)
            if (exp is None and gr is not None) or (
                exp is not None and (g is None or g <= 0.0 or abs(g - exp) > 1e-6 * max(1.0, exp))
            ):
                return None
    return EffectiveLagBaseline("kinematics_model", tau, db, age, per, lead, caps, rev)


def resolve_baseline_fallback(
    *, raw_schema: dict[str, Any], profile_overlay: dict[str, Any] | None,
    is_damiao: bool, is_feetech: bool, arm_dof: int, tick_period_s: float, servo_max_lead_rad: float,
) -> EffectiveLagBaseline | None:
    """Fallback baseline resolution when /api/v1/kinematics/model is unsupported."""
    tick, lead = _fin(tick_period_s), _fin(servo_max_lead_rad)
    if arm_dof <= 0 or tick is None or tick <= 0.0 or lead is None or lead <= 0.0:
        return None
    per = max(tick, T.FEETECH_SERVED_PERIOD_S) if is_feetech else tick
    def_age = per + (_FT_BUS if is_feetech else 0.0) + _SCHED_AGE
    blk = raw_schema.get("jog_lag") if isinstance(raw_schema, dict) else None
    if not isinstance(blk, dict) and isinstance(profile_overlay, dict):
        blk = profile_overlay.get("jog_lag")
    if isinstance(blk, dict):
        tau = _nonneg_list(blk.get("tau_s"), arm_dof)
        db = [0.0] * arm_dof if blk.get("dead_band_rad") is None else _nonneg_list(blk.get("dead_band_rad"), arm_dof)
        age = def_age if blk.get("feedback_age_s") is None else _fin(blk.get("feedback_age_s"))
        if tau is None or db is None or age is None or age < 0.0:
            return None
        src = "profile_jog_lag"
    elif is_damiao and is_feetech:
        return None
    elif is_feetech:
        tau, db, age, src = [_FT_TAU] * arm_dof, [_FT_DB] * arm_dof, def_age, "feetech_defaults"
    elif is_damiao:
        tau = [_DM_J13_TAU if j < 3 else _DM_J46_TAU for j in range(arm_dof)]
        db, age, src = [0.0] * arm_dof, def_age, "damiao_defaults"
    else:
        return None
    try:
        return EffectiveLagBaseline(src, tau, db, age, per, lead, _caps(tau, db, age, per, lead), None)
    except ValueError:
        return None


def build_proposal(
    *, joints: list[JointFitResult], baseline: EffectiveLagBaseline | None, tick_period_s: float,
    arm_dof: int, complete: bool, diagnostic_only: bool = False, arm_joints: Sequence[int] | None = None,
) -> tuple[ServoIdProposal | None, str | None]:
    """Build a validated jog_lag proposal from per-joint fits and the effective baseline."""
    if not complete or diagnostic_only:
        return None, None
    res_j = list(range(arm_dof)) if arm_joints is None else list(arm_joints)
    bad_j = arm_dof <= 0 or len(res_j) != arm_dof or len(set(res_j)) != arm_dof or any(
        isinstance(j, bool) or not isinstance(j, int) or j < 0 for j in res_j
    )
    if bad_j:
        return None, "invalid arm_dof/arm_joints mapping"

    j2p = {j: p for p, j in enumerate(res_j)}
    by_i = {jf.joint_index: jf for jf in joints if jf.joint_index in j2p}
    ident = sorted(i for i, jf in by_i.items() if jf.status == "identified")
    refused = sorted(i for i, jf in by_i.items() if jf.status != "identified")
    untested = sorted(i for i in res_j if i not in by_i)
    if not ident:
        return None, None
    if baseline is None or len(baseline.tau_s) != arm_dof or len(baseline.dead_band_rad) != arm_dof:
        return None, "effective jog_lag baseline unavailable or mismatched"

    ex_t, ex_db = [float(x) for x in baseline.tau_s], [float(x) for x in baseline.dead_band_rad]
    ex_age, per = float(baseline.feedback_age_s), float(baseline.served_period_s)
    lead = float(baseline.servo_max_lead_rad)
    try:
        ex_caps = _caps(ex_t, ex_db, ex_age, per, lead)
    except ValueError as exc:
        return None, f"existing baseline invalid: {exc}"

    nt, ndb, max_age = list(ex_t), list(ex_db), ex_age
    for idx in ident:
        jf = by_i[idx]
        tv, dv, uv = _fin(jf.tau_s), _fin(jf.delay_s), _fin(jf.delay_uncertainty_s)
        bv = 0.0 if jf.dead_band_rad is None else _fin(jf.dead_band_rad)
        if any(x is None or x < 0.0 for x in (tv, dv, uv, bv)):
            return None, f"identified joint {idx} has invalid fitted values"
        assert tv is not None and dv is not None and uv is not None and bv is not None
        p = j2p[idx]
        nt[p], ndb[p] = round(tv, 4), round(bv, 4)
        if (tv > 0.0 or bv > 0.0) and nt[p] == 0.0 and ndb[p] == 0.0:
            nt[p] = 0.0001
        max_age = max(max_age, dv + uv + per)

    new_age = float(Decimal.from_float(max_age).quantize(Decimal("0.0001"), rounding=ROUND_CEILING))
    try:
        new_caps = _caps(nt, ndb, new_age, per, lead)
    except ValueError as exc:
        return None, f"proposed jog_lag invalid: {exc}"

    tev = "strong" if all(by_i[i].timing_evidence == "strong" for i in ident) else "weak"
    return ServoIdProposal(
        jog_lag={"tau_s": nt, "dead_band_rad": ndb, "feedback_age_s": new_age},
        derived_caps={"max_velocity": new_caps, "period_s": per, "servo_max_lead_rad": lead},
        existing_jog_lag={"tau_s": ex_t, "dead_band_rad": ex_db, "feedback_age_s": ex_age},
        existing_derived_caps={"max_velocity": ex_caps, "period_s": per, "servo_max_lead_rad": lead},
        baseline_source=baseline.source, model_rev=baseline.model_rev, timing_evidence=tev,
        tick_period_s=float(tick_period_s), served_period_s=per, partial_axes=len(ident) < arm_dof,
        identified_axes=ident, refused_axes=refused, untested_axes=untested,
        rounding_notes="tau_s/dead_band_rad 4dp; feedback_age_s rounded up 4dp; untested/refused keep baseline.",
    ), None
