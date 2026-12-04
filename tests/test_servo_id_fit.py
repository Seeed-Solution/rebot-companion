"""Unit tests for servo_id Parquet I/O, dynamics fitter (20-seed noisy), and jog_lag proposal."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rebot_companion.servo_id import (
    V2A_COLUMNS,
    audit_axis_capture,
    build_proposal,
    decode_episode_parquet,
    derive_joint_lag_cap,
    fit_joint_episode,
    resolve_baseline_fallback,
    resolve_baseline_from_kinematics,
)
from rebot_companion.servo_id import types as T


def write_test_episode_parquet(
    timestamps: np.ndarray | list[float],
    state: np.ndarray | list[list[float]],
    action: np.ndarray | list[list[float]],
    *,
    release_seq: list[int | None] | None = None,
    fb_rx_t: list[list[float | None] | None] | None = None,
    fb_seq: list[list[int | None] | None] | None = None,
    include_v2a: bool = True,
) -> bytes:
    """Serialize an episode matching armd-servo-id2's 6-column or legacy 3-column Parquet schema."""
    ts_list = [float(x) for x in timestamps]
    st_list = [[float(v) for v in row] for row in state]
    ac_list = [[float(v) for v in row] for row in action]
    cols: dict[str, pa.Array] = {
        "timestamp": pa.array(ts_list, type=pa.float64()),
        "observation.state": pa.array(st_list, type=pa.list_(pa.float32())),
        "action": pa.array(ac_list, type=pa.list_(pa.float32())),
    }
    if include_v2a:
        n = len(ts_list)
        cols["release_seq"] = pa.array(
            release_seq if release_seq is not None else [None] * n, type=pa.uint64()
        )
        cols["fb_rx_t"] = pa.array(
            fb_rx_t if fb_rx_t is not None else [None] * n, type=pa.list_(pa.float64())
        )
        cols["fb_seq"] = pa.array(
            fb_seq if fb_seq is not None else [None] * n, type=pa.list_(pa.uint64())
        )
    table = pa.table(cols)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    return sink.getvalue().to_pybytes()


def _build_ramp_command(
    *,
    dt: float = 0.02,
    baseline: float = 0.2,
    amp: float = 0.02,
    repeats: int = 2,
    speed_rad_s: float = 0.12,
    pre_s: float = 0.5,
    settle_s: float = 1.5,
    post_s: float = 0.5,
) -> np.ndarray:
    u: list[float] = [baseline] * max(5, int(round(pre_s / dt)))
    ramp_steps = max(4, int(math.ceil(amp / (speed_rad_s * dt))))
    settle_steps = max(10, int(round(settle_s / dt)))
    ret_steps = max(10, int(round(max(0.5 * settle_s, 0.5) / dt)))
    for _ in range(repeats):
        for sgn in (1.0, -1.0):
            tgt = baseline + sgn * amp
            for k in range(1, ramp_steps + 1):
                u.append(baseline + (tgt - baseline) * (k / ramp_steps))
            u.extend([tgt] * settle_steps)
            for k in range(1, ramp_steps + 1):
                u.append(tgt + (baseline - tgt) * (k / ramp_steps))
            u.extend([baseline] * ret_steps)
    u.extend([baseline] * max(5, int(round(post_s / dt))))
    return np.asarray(u, dtype=np.float64)


def simulate_episode(
    *,
    tau_s: float | list[float],
    delay_ticks: int = 2,
    dead_band_rad: float = 0.0,
    break_away_rad: float = 0.0,
    dt: float = 0.02,
    amp: float = 0.02,
    repeats: int = 2,
    sigma_rad: float = 0.0,
    quantum_rad: float = 0.0,
    feedback_hold_ticks: int = 1,
    seed: int = 0,
    dof: int = 7,
    joint: int = 0,
    include_v2a: bool = True,
    all_null_v2a: bool = False,
    same_tick_feedback: bool = False,
    settle_s: float = 1.5,
    speed_rad_s: float = 0.12,
) -> bytes:
    rng = np.random.default_rng(seed)
    u = _build_ramp_command(dt=dt, amp=amp, repeats=repeats, speed_rad_s=speed_rad_s, settle_s=settle_s)
    n = len(u)
    ts = np.arange(n, dtype=np.float64) * dt
    q = float(u[0])
    stuck = dead_band_rad > 0.0 or break_away_rad > 0.0
    st = max(break_away_rad, dead_band_rad)
    y_true = np.empty(n, dtype=np.float64)
    y_true[0] = q
    if isinstance(tau_s, list):
        tau_sched = tau_s
    else:
        tau_sched = [float(tau_s)] * repeats
    # Split total active duration roughly by repeat for non-repeatability testing.
    rep_len = max(1, n // max(1, len(tau_sched)))
    for k in range(1, n):
        rep_i = min(len(tau_sched) - 1, k // rep_len)
        tk = tau_sched[rep_i]
        u_idx = max(0, (k if same_tick_feedback else k - 1) - delay_ticks)
        uk = float(u[u_idx])
        err = uk - q
        if dead_band_rad > 0.0 or break_away_rad > 0.0:
            if stuck and abs(err) > st + 1e-6:
                stuck = False
            elif not stuck and abs(err) <= dead_band_rad:
                stuck = True
            if not stuck:
                if tk <= 1e-9:
                    q = uk - math.copysign(dead_band_rad, err)
                    stuck = True
                else:
                    q += (1.0 - math.exp(-dt / tk)) * err
                    if abs(uk - q) <= dead_band_rad:
                        stuck = True
        else:
            q = uk if tk <= 1e-9 else q + (1.0 - math.exp(-dt / tk)) * err
        y_true[k] = q

    y_meas = y_true.copy()
    if sigma_rad > 0.0:
        y_meas += rng.normal(0.0, sigma_rad, size=n)
    if quantum_rad > 0.0:
        y_meas = np.round(y_meas / quantum_rad) * quantum_rad

    # Sample-and-hold feedback every feedback_hold_ticks ticks.
    y_rec = np.empty(n, dtype=np.float64)
    fb_rx_t: list[list[float | None]] = []
    fb_seq: list[list[int | None]] = []
    seq = 0
    last_y = float(y_meas[0])
    last_rx = float(ts[0]) - (0.0 if same_tick_feedback else 0.002)
    for k in range(n):
        if k % max(1, feedback_hold_ticks) == 0:
            last_y = float(y_meas[k])
            last_rx = float(ts[k]) - (0.0 if same_tick_feedback else 0.002)
            seq += 1
        y_rec[k] = last_y
        fb_rx_t.append([last_rx] * dof)
        fb_seq.append([seq] * dof)

    state = np.full((n, dof), 0.2, dtype=np.float64)
    action = np.full((n, dof), 0.2, dtype=np.float64)
    state[:, joint] = y_rec
    action[:, joint] = u
    rel = list(range(1, n + 1))
    if all_null_v2a:
        return write_test_episode_parquet(ts, state, action, include_v2a=True)
    if include_v2a:
        return write_test_episode_parquet(
            ts, state, action, release_seq=rel, fb_rx_t=fb_rx_t, fb_seq=fb_seq, include_v2a=True
        )
    return write_test_episode_parquet(ts, state, action, include_v2a=False)


def test_parquet_roundtrip_6col_v2a_and_weak_fallback() -> None:
    raw_v2a = simulate_episode(tau_s=0.70, delay_ticks=2, dt=0.02, include_v2a=True)
    ep_v2a = decode_episode_parquet(raw_v2a)
    assert ep_v2a.v2a_columns_present == V2A_COLUMNS
    audit, *_ = audit_axis_capture(ep_v2a, 0, 0.02)
    assert audit.timing_evidence == "strong"
    assert audit.capture_complete is True
    assert audit.issues == []

    # Legacy 3-column and all-null 6-column both downgrade to weak and add served_period_s to delay uncertainty.
    for kw in ({"include_v2a": False}, {"include_v2a": True, "all_null_v2a": True}):
        raw_w = simulate_episode(tau_s=0.70, delay_ticks=1, dt=0.02, **kw)
        ep_w = decode_episode_parquet(raw_w)
        res = fit_joint_episode(
            ep_w, joint_index=0, joint_name="joint_1", expected_amplitude_rad=0.02,
            expected_repeats=2, tick_period_s=0.02, served_period_s=0.02,
        )
        assert res.timing_evidence == "weak"
        assert res.status == "identified", f"weak mode unexpectedly refused: {res.quality_codes}"
        assert res.delay_uncertainty_s is not None
        assert res.delay_uncertainty_s >= 0.03 - 1e-9  # 0.5*dt + served_period_s
        base = resolve_baseline_fallback(
            raw_schema={}, profile_overlay=None, is_damiao=True, is_feetech=False,
            arm_dof=6, tick_period_s=0.02, servo_max_lead_rad=0.35,
        )
        prop, err = build_proposal(joints=[res], baseline=base, tick_period_s=0.02, arm_dof=6, complete=True)
        assert err is None and prop is not None
        assert prop.timing_evidence == "weak"


def test_corrupt_telemetry_refuses_fit() -> None:
    raw = simulate_episode(tau_s=0.185, delay_ticks=2, dt=0.02, include_v2a=True)
    ep = decode_episode_parquet(raw)
    n = len(ep.timestamps)

    # 1. release_seq gap
    bad_rel = list(ep.release_seq or [])
    bad_rel[n // 2] = int(bad_rel[n // 2] or 0) + 5
    ep_gap = ep._replace(release_seq=bad_rel)
    res_gap = fit_joint_episode(
        ep_gap, joint_index=0, joint_name="j1", expected_amplitude_rad=0.02, expected_repeats=2, tick_period_s=0.02
    )
    assert res_gap.status == "refused"
    assert T.CODE_FEEDBACK_CAPTURE_INCOMPLETE in res_gap.quality_codes

    # 2. fb_seq coalesced jump (>1)
    bad_seq = [list(r) if r is not None else None for r in (ep.fb_seq or [])]
    assert bad_seq[10] is not None
    bad_seq[10][0] = int(bad_seq[9][0] or 0) + 3  # type: ignore[index]
    ep_seq = ep._replace(fb_seq=bad_seq)
    res_seq = fit_joint_episode(
        ep_seq, joint_index=0, joint_name="j1", expected_amplitude_rad=0.02, expected_repeats=2, tick_period_s=0.02
    )
    assert res_seq.status == "refused"
    assert T.CODE_FEEDBACK_CAPTURE_INCOMPLETE in res_seq.quality_codes

    # 3. fb_rx_t future timestamp (> release timestamp)
    bad_rx = [list(r) if r is not None else None for r in (ep.fb_rx_t or [])]
    assert bad_rx[15] is not None
    bad_rx[15][0] = float(ep.timestamps[15]) + 0.05
    ep_rx = ep._replace(fb_rx_t=bad_rx)
    res_rx = fit_joint_episode(
        ep_rx, joint_index=0, joint_name="j1", expected_amplitude_rad=0.02, expected_repeats=2, tick_period_s=0.02
    )
    assert res_rx.status == "refused"
    assert T.CODE_FEEDBACK_CAPTURE_INCOMPLETE in res_rx.quality_codes


@pytest.mark.parametrize(
    ("true_tau", "true_d", "max_rel_err"),
    [(0.70, 2, 0.08), (0.185, 3, 0.12)],
)
def test_synthetic_damiao_20_seeds_noisy(true_tau: float, true_d: int, max_rel_err: float) -> None:
    dt = 0.02
    quantum = 2.0 * math.pi / 65536.0
    for seed in range(20):
        raw = simulate_episode(
            tau_s=true_tau, delay_ticks=true_d, dt=dt, amp=0.02, repeats=2,
            sigma_rad=5e-4, quantum_rad=quantum, seed=seed, include_v2a=True,
        )
        ep = decode_episode_parquet(raw)
        res = fit_joint_episode(
            ep, joint_index=0, joint_name="j1", expected_amplitude_rad=0.02,
            expected_repeats=2, tick_period_s=dt, served_period_s=dt,
        )
        assert res.status == "identified", f"seed {seed} refused: {res.quality_codes}"
        assert res.timing_evidence == "strong"
        assert res.tau_s is not None and abs(res.tau_s - true_tau) / true_tau < max_rel_err
        assert res.delay_ticks is not None and abs(res.delay_ticks - true_d) <= 1
        assert res.delay_s is not None and res.delay_uncertainty_s is not None
        assert res.delay_s + res.delay_uncertainty_s >= true_d * dt - 1e-6
        assert res.dead_band_rad is not None and res.dead_band_rad < 0.002


def test_so_like_deadband_refusal_and_recovery() -> None:
    dt = 0.02
    # Amplitude below break-away -> insufficient excitation refusal.
    raw_small = simulate_episode(
        tau_s=0.06, delay_ticks=1, dead_band_rad=0.02, break_away_rad=0.024,
        dt=dt, amp=0.015, repeats=2, feedback_hold_ticks=2, include_v2a=True,
    )
    res_small = fit_joint_episode(
        decode_episode_parquet(raw_small), joint_index=0, joint_name="j1",
        expected_amplitude_rad=0.015, expected_repeats=2, tick_period_s=dt, served_period_s=0.04,
    )
    assert res_small.status == "refused"
    assert T.CODE_INSUFFICIENT_EXCITATION in res_small.quality_codes

    # Amplitude well above break-away -> stick-slip model recovers dead_band and tau.
    raw_big = simulate_episode(
        tau_s=0.12, delay_ticks=1, dead_band_rad=0.015, break_away_rad=0.018,
        dt=dt, amp=0.05, repeats=2, speed_rad_s=0.6, feedback_hold_ticks=2, sigma_rad=2e-4, seed=7, include_v2a=True,
    )
    res_big = fit_joint_episode(
        decode_episode_parquet(raw_big), joint_index=0, joint_name="j1",
        expected_amplitude_rad=0.05, expected_repeats=2, tick_period_s=dt, served_period_s=0.04,
    )
    assert res_big.status == "identified", f"unexpected refusal: {res_big.quality_codes}"
    assert res_big.dead_band_rad is not None and abs(res_big.dead_band_rad - 0.015) < 0.005
    assert res_big.tau_s is not None and abs(res_big.tau_s - 0.12) < 0.04


def test_refusal_gates_non_repeatable_poor_fit_and_unidentifiable_delay() -> None:
    dt = 0.02
    # Non-repeatable tau across repeats
    raw_nr = simulate_episode(tau_s=[0.12, 0.65], delay_ticks=1, dt=dt, amp=0.025, repeats=2, include_v2a=True)
    res_nr = fit_joint_episode(
        decode_episode_parquet(raw_nr), joint_index=0, joint_name="j1",
        expected_amplitude_rad=0.025, expected_repeats=2, tick_period_s=dt,
    )
    assert res_nr.status == "refused"
    assert T.CODE_NON_REPEATABLE in res_nr.quality_codes

    # Huge measurement noise -> POOR_FIT
    raw_pf = simulate_episode(tau_s=0.25, delay_ticks=1, dt=dt, amp=0.02, repeats=2, sigma_rad=0.008, seed=11)
    res_pf = fit_joint_episode(
        decode_episode_parquet(raw_pf), joint_index=0, joint_name="j1",
        expected_amplitude_rad=0.02, expected_repeats=2, tick_period_s=dt,
    )
    assert res_pf.status == "refused"
    assert T.CODE_POOR_FIT in res_pf.quality_codes

    # Delay at upper grid cap -> UNIDENTIFIABLE_DELAY
    raw_ud = simulate_episode(tau_s=0.185, delay_ticks=T.MAX_FIT_DELAY_TICKS, dt=dt, amp=0.02, repeats=2)
    res_ud = fit_joint_episode(
        decode_episode_parquet(raw_ud), joint_index=0, joint_name="j1",
        expected_amplitude_rad=0.02, expected_repeats=2, tick_period_s=dt,
    )
    assert res_ud.status == "refused"
    assert T.CODE_UNIDENTIFIABLE_DELAY in res_ud.quality_codes


def test_derive_joint_lag_cap_and_baselines() -> None:
    assert derive_joint_lag_cap(0.0, 0.0, 0.05, 0.02, 0.35) is None
    expected = (1.0 * 0.35 - 0.005 - 0.0) / (0.70 + 0.05 + 0.02)
    assert derive_joint_lag_cap(0.70, 0.0, 0.05, 0.02, 0.35) == pytest.approx(expected, rel=1e-12)
    with pytest.raises(ValueError):
        derive_joint_lag_cap(-0.1, 0.0, 0.05, 0.02, 0.35)
    with pytest.raises(ValueError):
        derive_joint_lag_cap(0.1, 0.35, 0.05, 0.02, 0.35)  # dead_band exceeds headroom

    # Kinematics baseline valid vs mismatched max_velocity
    tau = [0.70, 0.70, 0.70, 0.185, 0.185, 0.185]
    db = [0.0] * 6
    caps = [derive_joint_lag_cap(t, b, 0.05, 0.02, 0.35) for t, b in zip(tau, db)]
    kin: dict[str, Any] = {
        "model_rev": "rev-42",
        "snapshot": {
            "arm_dof": 6,
            "servo_max_lead_rad": 0.35,
            "served_period_s": 0.02,
            "jog_lag": {"tau_s": tau, "dead_band_rad": db, "feedback_age_s": 0.05, "max_velocity": caps},
        },
    }
    b_kin = resolve_baseline_from_kinematics(kin, arm_dof=6)
    assert b_kin is not None and b_kin.source == "kinematics_model" and b_kin.model_rev == "rev-42"

    bad_kin = {"snapshot": {**kin["snapshot"], "jog_lag": {**kin["snapshot"]["jog_lag"], "max_velocity": [9.9] * 6}}}
    assert resolve_baseline_from_kinematics(bad_kin, arm_dof=6) is None

    # Fallback: Feetech, Damiao, ambiguous
    b_ft = resolve_baseline_fallback(
        raw_schema={}, profile_overlay=None, is_damiao=False, is_feetech=True,
        arm_dof=5, tick_period_s=0.02, servo_max_lead_rad=0.35,
    )
    assert b_ft is not None and b_ft.source == "feetech_defaults" and b_ft.served_period_s == 0.04
    assert resolve_baseline_fallback(
        raw_schema={}, profile_overlay=None, is_damiao=True, is_feetech=True,
        arm_dof=6, tick_period_s=0.02, servo_max_lead_rad=0.35,
    ) is None


def test_build_proposal_partial_rounding_and_nonfinal_gripper() -> None:
    base = resolve_baseline_fallback(
        raw_schema={}, profile_overlay=None, is_damiao=True, is_feetech=False,
        arm_dof=6, tick_period_s=0.02, servo_max_lead_rad=0.35,
    )
    assert base is not None
    # Suppose gripper is at joint index 2 -> arm_joints = [0, 1, 3, 4, 5, 6].
    arm_joints = [0, 1, 3, 4, 5, 6]
    jf_ok = T.JointFitResult(
        joint_index=3, joint_name="j4", status="identified", timing_evidence="strong",
        tau_s=0.61234, delay_s=0.04001, delay_uncertainty_s=0.01001, dead_band_rad=0.0,
    )
    jf_ref = T.JointFitResult(
        joint_index=0, joint_name="j1", status="refused", timing_evidence="strong",
        quality_codes=[T.CODE_POOR_FIT],
    )
    prop, err = build_proposal(
        joints=[jf_ok, jf_ref], baseline=base, tick_period_s=0.02, arm_dof=6,
        arm_joints=arm_joints, complete=True,
    )
    assert err is None and prop is not None
    assert prop.partial_axes is True
    assert prop.identified_axes == [3]
    assert prop.refused_axes == [0]
    assert prop.untested_axes == [1, 4, 5, 6]
    # Joint index 3 maps to arm-index 2; others keep baseline.
    assert prop.jog_lag["tau_s"][2] == pytest.approx(0.6123)
    assert prop.jog_lag["tau_s"][0] == pytest.approx(base.tau_s[0])
    # feedback_age_s = ceil_4dp(0.04001 + 0.01001 + 0.02) = 0.0701 (strictly >= exact sum)
    assert prop.jog_lag["feedback_age_s"] == pytest.approx(0.0701)
    assert prop.jog_lag["feedback_age_s"] >= 0.04001 + 0.01001 + 0.02

    # Incomplete or diagnostic_only returns (None, None); invalid fitted NaN returns error.
    assert build_proposal(joints=[jf_ok], baseline=base, tick_period_s=0.02, arm_dof=6, complete=False) == (None, None)
    assert build_proposal(
        joints=[jf_ok], baseline=base, tick_period_s=0.02, arm_dof=6, complete=True, diagnostic_only=True
    ) == (None, None)
    jf_nan = T.JointFitResult(
        joint_index=0, joint_name="j1", status="identified", timing_evidence="strong",
        tau_s=float("nan"), delay_s=0.02, delay_uncertainty_s=0.01, dead_band_rad=0.0,
    )
    p_bad, e_bad = build_proposal(joints=[jf_nan], baseline=base, tick_period_s=0.02, arm_dof=6, complete=True)
    assert p_bad is None and e_bad is not None
