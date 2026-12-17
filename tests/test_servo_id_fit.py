"""Unit tests for servo_id Parquet I/O, receive-time dynamics fitter (20-seed noisy), and jog_lag proposal."""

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
    cmd_submit_t: list[float | None] | None = None,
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
        cols["release_seq"] = pa.array(release_seq if release_seq is not None else [None] * n, type=pa.uint64())
        cols["fb_rx_t"] = pa.array(fb_rx_t if fb_rx_t is not None else [None] * n, type=pa.list_(pa.float64()))
        cols["fb_seq"] = pa.array(fb_seq if fb_seq is not None else [None] * n, type=pa.list_(pa.uint64()))
        if cmd_submit_t is not None:
            cols["cmd_submit_t"] = pa.array(cmd_submit_t, type=pa.float64())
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


def _authoritative_b601_baseline() -> T.EffectiveLagBaseline:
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
    base = resolve_baseline_from_kinematics(kin, arm_dof=6)
    assert base is not None
    return base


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
    omit_fb_seq: bool = False,
    omit_fb_rx_t: bool = False,
    rx_offset_s: float = 0.002,
    same_tick_feedback: bool = False,
    settle_s: float = 1.5,
    speed_rad_s: float = 0.12,
) -> bytes:
    """Simulate a continuous-time first-order + delay + stick-slip plant sampled at fb_rx_t."""
    rng = np.random.default_rng(seed)
    u = _build_ramp_command(dt=dt, amp=amp, repeats=repeats, speed_rad_s=speed_rad_s, settle_s=settle_s)
    n = len(u)
    ts = np.arange(n, dtype=np.float64) * dt
    tau_sched = tau_s if isinstance(tau_s, list) else [float(tau_s)] * repeats
    rep_len = max(1, n // max(1, len(tau_sched)))
    has_fric = dead_band_rad > 0.0 or break_away_rad > 0.0
    st = max(break_away_rad, dead_band_rad)

    # Integrate on fine sub-steps (1 ms) so feedback sampled at arbitrary sub-tick rx_offset_s is exact.
    use_cont = include_v2a and not all_null_v2a and not omit_fb_rx_t and not same_tick_feedback
    if use_cont:
        sub = max(1, int(round(dt / 0.001)))
        h = dt / sub
        rx_times = np.maximum(0.0, ts - rx_offset_s)
        t_fine = np.linspace(0.0, ts[-1], (n - 1) * sub + 1)
        u_fine = np.interp(t_fine - delay_ticks * dt, ts, u)
        q_fine = np.empty_like(t_fine)
        q, stuck = float(u[0]), has_fric
        q_fine[0] = q
        for m in range(1, len(t_fine)):
            tk = tau_sched[min(len(tau_sched) - 1, int(t_fine[m] / dt) // rep_len)]
            um = 0.5 * (float(u_fine[m - 1]) + float(u_fine[m]))
            err = um - q
            if has_fric:
                if stuck and abs(err) > st + 1e-6:
                    stuck = False
                elif not stuck and abs(err) <= dead_band_rad:
                    stuck = True
                if not stuck:
                    if tk <= 1e-9:
                        q, stuck = float(u_fine[m]) - math.copysign(dead_band_rad, err), True
                    else:
                        q += (1.0 - math.exp(-h / tk)) * err
                        if abs(um - q) <= dead_band_rad:
                            stuck = True
            else:
                q = float(u_fine[m]) if tk <= 1e-9 else q + (1.0 - math.exp(-h / tk)) * err
            q_fine[m] = q
        y_true = np.interp(rx_times, t_fine, q_fine)
    else:
        q, stuck = float(u[0]), has_fric
        y_true = np.empty(n, dtype=np.float64)
        y_true[0] = q
        for k in range(1, n):
            tk = tau_sched[min(len(tau_sched) - 1, k // rep_len)]
            u_idx = max(0, (k if same_tick_feedback else k - 1) - delay_ticks)
            uk = float(u[u_idx])
            err = uk - q
            if has_fric:
                if stuck and abs(err) > st + 1e-6:
                    stuck = False
                elif not stuck and abs(err) <= dead_band_rad:
                    stuck = True
                if not stuck:
                    if tk <= 1e-9:
                        q, stuck = uk - math.copysign(dead_band_rad, err), True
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

    y_rec = np.empty(n, dtype=np.float64)
    fb_rx_t: list[list[float | None]] = []
    fb_seq: list[list[int | None]] = []
    seq, last_y = 0, float(y_meas[0])
    last_rx = max(0.0, float(ts[0]) - (0.0 if same_tick_feedback else rx_offset_s))
    for k in range(n):
        if k % max(1, feedback_hold_ticks) == 0:
            last_y = float(y_meas[k])
            last_rx = max(0.0, float(ts[k]) - (0.0 if same_tick_feedback else rx_offset_s))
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
            ts,
            state,
            action,
            release_seq=rel,
            fb_rx_t=None if omit_fb_rx_t else fb_rx_t,
            fb_seq=None if omit_fb_seq else fb_seq,
            include_v2a=True,
        )
    return write_test_episode_parquet(ts, state, action, include_v2a=False)


def test_parquet_roundtrip_strong_requires_both_rx_and_seq_and_mid_interval_scoring() -> None:
    # M2: strong timing requires BOTH fb_rx_t and fb_seq for the fitted axis.
    raw_v2a = simulate_episode(tau_s=0.70, delay_ticks=2, dt=0.02, include_v2a=True)
    ep_v2a = decode_episode_parquet(raw_v2a)
    assert ep_v2a.v2a_columns_present == V2A_COLUMNS
    audit, *_ = audit_axis_capture(ep_v2a, 0, 0.02)
    assert audit.timing_evidence == "strong" and audit.capture_complete is True

    # Missing fb_seq (even with release_seq + fb_rx_t), missing fb_rx_t, 3-col, or all-null -> weak + served_period pad
    base = _authoritative_b601_baseline()
    for kw in (
        {"include_v2a": False},
        {"include_v2a": True, "all_null_v2a": True},
        {"include_v2a": True, "omit_fb_seq": True},
        {"include_v2a": True, "omit_fb_rx_t": True},
    ):
        raw_w = simulate_episode(tau_s=0.70, delay_ticks=1, dt=0.02, **kw)
        res = fit_joint_episode(
            decode_episode_parquet(raw_w),
            joint_index=0,
            joint_name="joint_1",
            expected_amplitude_rad=0.02,
            expected_repeats=2,
            tick_period_s=0.02,
            served_period_s=0.02,
        )
        assert res.timing_evidence == "weak"
        assert res.status == "identified", f"weak mode refused ({kw}): {res.quality_codes}"
        assert res.delay_uncertainty_s is not None and res.delay_uncertainty_s >= 0.03 - 1e-9
        prop, err = build_proposal(joints=[res], baseline=base, tick_period_s=0.02, arm_dof=6, complete=True)
        assert err is None and prop is not None and prop.timing_evidence == "weak"

    # M2: mid-interval fb_rx_t (12 ms before release end on 20 ms tick) scored at exact receive time, not interval end.
    raw_mid = simulate_episode(
        tau_s=0.185, delay_ticks=2, dt=0.02, amp=0.02, repeats=2, rx_offset_s=0.012, include_v2a=True
    )
    res_mid = fit_joint_episode(
        decode_episode_parquet(raw_mid),
        joint_index=0,
        joint_name="joint_4",
        expected_amplitude_rad=0.02,
        expected_repeats=2,
        tick_period_s=0.02,
        served_period_s=0.02,
    )
    assert res_mid.status == "identified", f"mid-interval fit refused: {res_mid.quality_codes}"
    assert res_mid.timing_evidence == "strong"
    assert res_mid.delay_ticks == 2
    assert res_mid.tau_s is not None and abs(res_mid.tau_s - 0.185) / 0.185 < 0.02
    assert res_mid.held_out_rms_rad is not None and res_mid.held_out_rms_rad < 2e-4


def test_corrupt_telemetry_refuses_fit() -> None:
    raw = simulate_episode(tau_s=0.185, delay_ticks=2, dt=0.02, include_v2a=True)
    ep = decode_episode_parquet(raw)
    n = len(ep.timestamps)

    bad_rel = list(ep.release_seq or [])
    bad_rel[n // 2] = int(bad_rel[n // 2] or 0) + 5
    res_gap = fit_joint_episode(
        ep._replace(release_seq=bad_rel),
        joint_index=0,
        joint_name="j1",
        expected_amplitude_rad=0.02,
        expected_repeats=2,
        tick_period_s=0.02,
    )
    assert res_gap.status == "refused" and T.CODE_FEEDBACK_CAPTURE_INCOMPLETE in res_gap.quality_codes

    bad_seq = [list(r) if r is not None else None for r in (ep.fb_seq or [])]
    assert bad_seq[10] is not None
    bad_seq[10][0] = int(bad_seq[9][0] or 0) + 3  # type: ignore[index]
    res_seq = fit_joint_episode(
        ep._replace(fb_seq=bad_seq),
        joint_index=0,
        joint_name="j1",
        expected_amplitude_rad=0.02,
        expected_repeats=2,
        tick_period_s=0.02,
    )
    assert res_seq.status == "refused" and T.CODE_FEEDBACK_CAPTURE_INCOMPLETE in res_seq.quality_codes

    bad_rx = [list(r) if r is not None else None for r in (ep.fb_rx_t or [])]
    assert bad_rx[15] is not None
    bad_rx[15][0] = float(ep.timestamps[15]) + 0.05
    res_rx = fit_joint_episode(
        ep._replace(fb_rx_t=bad_rx),
        joint_index=0,
        joint_name="j1",
        expected_amplitude_rad=0.02,
        expected_repeats=2,
        tick_period_s=0.02,
    )
    assert res_rx.status == "refused" and T.CODE_FEEDBACK_CAPTURE_INCOMPLETE in res_rx.quality_codes


@pytest.mark.parametrize(("true_tau", "true_d", "max_rel_err"), [(0.70, 2, 0.08), (0.185, 3, 0.12)])
def test_synthetic_damiao_20_seeds_noisy(true_tau: float, true_d: int, max_rel_err: float) -> None:
    dt, quantum = 0.02, 2.0 * math.pi / 65536.0
    for seed in range(20):
        raw = simulate_episode(
            tau_s=true_tau,
            delay_ticks=true_d,
            dt=dt,
            amp=0.02,
            repeats=2,
            sigma_rad=5e-4,
            quantum_rad=quantum,
            seed=seed,
            include_v2a=True,
        )
        res = fit_joint_episode(
            decode_episode_parquet(raw),
            joint_index=0,
            joint_name="j1",
            expected_amplitude_rad=0.02,
            expected_repeats=2,
            tick_period_s=dt,
            served_period_s=dt,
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
    raw_small = simulate_episode(
        tau_s=0.06,
        delay_ticks=1,
        dead_band_rad=0.02,
        break_away_rad=0.024,
        dt=dt,
        amp=0.015,
        repeats=2,
        feedback_hold_ticks=2,
        include_v2a=True,
    )
    res_small = fit_joint_episode(
        decode_episode_parquet(raw_small),
        joint_index=0,
        joint_name="j1",
        expected_amplitude_rad=0.015,
        expected_repeats=2,
        tick_period_s=dt,
        served_period_s=0.04,
    )
    assert res_small.status == "refused" and T.CODE_INSUFFICIENT_EXCITATION in res_small.quality_codes

    raw_big = simulate_episode(
        tau_s=0.12,
        delay_ticks=1,
        dead_band_rad=0.015,
        break_away_rad=0.018,
        dt=dt,
        amp=0.05,
        repeats=2,
        speed_rad_s=0.6,
        feedback_hold_ticks=2,
        sigma_rad=2e-4,
        seed=7,
        include_v2a=True,
    )
    res_big = fit_joint_episode(
        decode_episode_parquet(raw_big),
        joint_index=0,
        joint_name="j1",
        expected_amplitude_rad=0.05,
        expected_repeats=2,
        tick_period_s=dt,
        served_period_s=0.04,
    )
    assert res_big.status == "identified", f"unexpected refusal: {res_big.quality_codes}"
    assert res_big.dead_band_rad is not None and abs(res_big.dead_band_rad - 0.015) < 0.005
    assert res_big.tau_s is not None and abs(res_big.tau_s - 0.12) < 0.04


def test_refusal_gates_non_repeatable_poor_fit_and_unidentifiable_delay() -> None:
    dt = 0.02
    raw_nr = simulate_episode(tau_s=[0.12, 0.65], delay_ticks=1, dt=dt, amp=0.025, repeats=2, include_v2a=True)
    res_nr = fit_joint_episode(
        decode_episode_parquet(raw_nr),
        joint_index=0,
        joint_name="j1",
        expected_amplitude_rad=0.025,
        expected_repeats=2,
        tick_period_s=dt,
    )
    assert res_nr.status == "refused" and T.CODE_NON_REPEATABLE in res_nr.quality_codes

    raw_pf = simulate_episode(tau_s=0.25, delay_ticks=1, dt=dt, amp=0.02, repeats=2, sigma_rad=0.008, seed=11)
    res_pf = fit_joint_episode(
        decode_episode_parquet(raw_pf),
        joint_index=0,
        joint_name="j1",
        expected_amplitude_rad=0.02,
        expected_repeats=2,
        tick_period_s=dt,
    )
    assert res_pf.status == "refused" and T.CODE_POOR_FIT in res_pf.quality_codes

    raw_ud = simulate_episode(tau_s=0.185, delay_ticks=T.MAX_FIT_DELAY_TICKS, dt=dt, amp=0.02, repeats=2)
    res_ud = fit_joint_episode(
        decode_episode_parquet(raw_ud),
        joint_index=0,
        joint_name="j1",
        expected_amplitude_rad=0.02,
        expected_repeats=2,
        tick_period_s=dt,
    )
    assert res_ud.status == "refused" and T.CODE_UNIDENTIFIABLE_DELAY in res_ud.quality_codes


def test_derive_joint_lag_cap_and_authoritative_baseline() -> None:
    assert derive_joint_lag_cap(0.0, 0.0, 0.05, 0.02, 0.35) is None
    expected = (1.0 * 0.35 - 0.005 - 0.0) / (0.70 + 0.05 + 0.02)
    assert derive_joint_lag_cap(0.70, 0.0, 0.05, 0.02, 0.35) == pytest.approx(expected, rel=1e-12)
    with pytest.raises(ValueError):
        derive_joint_lag_cap(-0.1, 0.0, 0.05, 0.02, 0.35)
    with pytest.raises(ValueError):
        derive_joint_lag_cap(0.1, 0.35, 0.05, 0.02, 0.35)

    b_kin = _authoritative_b601_baseline()
    assert b_kin.source == "kinematics_model" and b_kin.model_rev == "rev-42"

    bad_kin = {
        "snapshot": {
            "arm_dof": 6,
            "servo_max_lead_rad": 0.35,
            "served_period_s": 0.02,
            "jog_lag": {
                "tau_s": [0.7] * 6,
                "dead_band_rad": [0.0] * 6,
                "feedback_age_s": 0.05,
                "max_velocity": [9.9] * 6,
            },
        }
    }
    assert resolve_baseline_from_kinematics(bad_kin, arm_dof=6) is None


def test_build_proposal_partial_rounding_nonfinal_gripper_and_m3_no_baseline() -> None:
    base = _authoritative_b601_baseline()
    arm_joints = [0, 1, 3, 4, 5, 6]
    jf_ok = T.JointFitResult(
        joint_index=3,
        joint_name="j4",
        status="identified",
        timing_evidence="strong",
        tau_s=0.61234,
        delay_s=0.04001,
        delay_uncertainty_s=0.01001,
        dead_band_rad=0.0,
    )
    jf_ref = T.JointFitResult(
        joint_index=0,
        joint_name="j1",
        status="refused",
        timing_evidence="strong",
        quality_codes=[T.CODE_POOR_FIT],
    )
    prop, err = build_proposal(
        joints=[jf_ok, jf_ref],
        baseline=base,
        tick_period_s=0.02,
        arm_dof=6,
        arm_joints=arm_joints,
        complete=True,
    )
    assert err is None and prop is not None
    assert prop.partial_axes is True and prop.identified_axes == [3]
    assert prop.refused_axes == [0] and prop.untested_axes == [1, 4, 5, 6]
    assert prop.jog_lag["tau_s"][2] == pytest.approx(0.6123)
    assert prop.jog_lag["tau_s"][0] == pytest.approx(base.tau_s[0])
    assert prop.jog_lag["feedback_age_s"] == pytest.approx(0.0701)

    # M3: without authoritative armd baseline, proposal is None with explicit reason.
    p_none, e_none = build_proposal(
        joints=[jf_ok],
        baseline=None,
        tick_period_s=0.02,
        arm_dof=6,
        complete=True,
        baseline_reason="authoritative armd jog_lag baseline unavailable",
    )
    assert p_none is None and e_none == "authoritative armd jog_lag baseline unavailable"
    assert build_proposal(joints=[jf_ok], baseline=base, tick_period_s=0.02, arm_dof=6, complete=False) == (None, None)
    assert build_proposal(
        joints=[jf_ok], baseline=base, tick_period_s=0.02, arm_dof=6, complete=True, diagnostic_only=True
    ) == (None, None)


def test_audit_accepts_legal_hold_and_refuses_expired_hold_with_continuous_release_seq() -> None:
    dt = 0.02
    raw = simulate_episode(tau_s=0.185, delay_ticks=1, dt=dt, include_v2a=True)
    ep = decode_episode_parquet(raw)
    n = len(ep.timestamps)
    hold_start = 20

    def _with_hold(hold_ticks: int) -> T.DecodedEpisode:
        rx = [list(r) if r is not None else None for r in (ep.fb_rx_t or [])]
        seq = [list(r) if r is not None else None for r in (ep.fb_seq or [])]
        assert rx[hold_start] is not None and seq[hold_start] is not None
        held_rx = rx[hold_start][0]
        held_seq = int(seq[hold_start][0] or 0)
        cur_seq = held_seq
        for k in range(hold_start, n):
            assert rx[k] is not None and seq[k] is not None
            if k < hold_start + hold_ticks:
                rx[k][0] = held_rx
                seq[k][0] = held_seq
            else:
                cur_seq += 1
                seq[k][0] = cur_seq
        return ep._replace(fb_rx_t=rx, fb_seq=seq)

    # Legal 3-tick hold (~42 ms <= 200 ms budget): passes completeness audit.
    ep_legal = _with_hold(3)
    audit_legal, *_ = audit_axis_capture(ep_legal, 0, dt)
    assert audit_legal.capture_complete is True, f"legal hold rejected: {audit_legal.issues}"
    res_legal = fit_joint_episode(
        ep_legal,
        joint_index=0,
        joint_name="j1",
        expected_amplitude_rad=0.02,
        expected_repeats=2,
        tick_period_s=dt,
    )
    assert T.CODE_FEEDBACK_CAPTURE_INCOMPLETE not in res_legal.quality_codes

    # Expired 15-tick hold (~282 ms > 200 ms budget) with continuous release_seq and no seq jump > 1:
    # must fail completeness with FEEDBACK_CAPTURE_INCOMPLETE.
    ep_expired = _with_hold(15)
    audit_exp, *_ = audit_axis_capture(ep_expired, 0, dt)
    assert audit_exp.capture_complete is False, "expired stale RX hold must fail capture audit"
    res_exp = fit_joint_episode(
        ep_expired,
        joint_index=0,
        joint_name="j1",
        expected_amplitude_rad=0.02,
        expected_repeats=2,
        tick_period_s=dt,
    )
    assert res_exp.status == "refused"
    assert T.CODE_FEEDBACK_CAPTURE_INCOMPLETE in res_exp.quality_codes


def test_pre_submit_cmd_submit_t_selects_prior_command_and_legacy_fallback_noted_in_proposal() -> None:
    # Row 1 submits at 20 ms and returns at 25 ms; Row 2 polls RX at 22 ms.
    # Using pre-submit cmd_submit_t selects row 1 (prior command), whereas post-submit timestamp skips to row 0.
    raw = write_test_episode_parquet(
        timestamps=[0.005, 0.025, 0.045, 0.065],
        state=[[0.0], [0.0], [0.02], [0.04]],
        action=[[0.0], [0.02], [0.04], [0.04]],
        release_seq=[1, 2, 3, 4],
        fb_rx_t=[[0.000], [0.019], [0.022], [0.042]],
        fb_seq=[[1], [2], [3], [4]],
        cmd_submit_t=[0.000, 0.020, 0.040, 0.060],
        include_v2a=True,
    )
    ep = decode_episode_parquet(raw)
    audit, _u, _y, _fresh, _t_rx, _dt, causal, _eff_dt, t_rel, _dup = audit_axis_capture(ep, 0, 0.020)
    assert audit.capture_complete is True, f"unexpected issues: {audit.issues}"
    assert t_rel[1] == pytest.approx(0.020)
    assert causal[2] == 1, f"expected prior command row 1 for RX=22ms, got {causal[2]}"
    assert getattr(audit, "cmd_time_source", None) == "cmd_submit_t"

    # Legacy recording without cmd_submit_t falls back to timestamp and notes it in the proposal output.
    base = _authoritative_b601_baseline()
    raw_legacy = simulate_episode(tau_s=0.70, delay_ticks=1, dt=0.02, include_v2a=True)
    res_legacy = fit_joint_episode(
        decode_episode_parquet(raw_legacy),
        joint_index=0,
        joint_name="j1",
        expected_amplitude_rad=0.02,
        expected_repeats=2,
        tick_period_s=0.02,
        served_period_s=0.02,
    )
    assert res_legacy.status == "identified", f"legacy fit refused: {res_legacy.quality_codes}"
    assert getattr(res_legacy, "cmd_time_source", None) == "timestamp"
    prop, err = build_proposal(joints=[res_legacy], baseline=base, tick_period_s=0.02, arm_dof=6, complete=True)
    assert err is None and prop is not None
    assert getattr(prop, "cmd_time_source", None) == "timestamp"
    assert "cmd_submit_t" in prop.rounding_notes and "timestamp" in prop.rounding_notes
