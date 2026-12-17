"""Recorder-side trial segmentation and continuous first-order + delay + stick-slip fitter."""

from __future__ import annotations

import math
from collections import namedtuple

import numpy as np
from scipy.signal import lfilter

from . import types as T
from .parquet_io import audit_axis_capture
from .types import DecodedEpisode, JointFitResult, TrialFitSummary, TrialSegment

_PHI, _STICK_EPS = 0.6180339887498949, 1e-6
_TAU_GRID: tuple[float, ...] = tuple(
    [0.0] + [math.exp(math.log(0.005) + (i / 35.0) * (math.log(2.5) - math.log(0.005))) for i in range(36)]
)


_Plant = namedtuple("_Plant", "tau d db st")
_Target = namedtuple("_Target", "r_np y_np r_t y_t steps")


class _Sim:
    def __init__(
        self,
        u_acc: np.ndarray,
        y_full: np.ndarray,
        fresh: np.ndarray,
        dt_step: np.ndarray,
        causal: list[int | None],
        s0: int,
        s1: int,
        same_tick: bool,
        t_rel: np.ndarray,
        t_rx: np.ndarray,
        eff_dt: float,
        use_rx: bool,
    ) -> None:
        self.u_acc, self.y_full, self.fresh, self.causal = u_acc, y_full, fresh, causal
        self.s0, self.s1, self.same_tick, self.t_rel, self.t_rx = s0, s1, same_tick, t_rel, t_rx
        self.eff_dt, self.use_rx = eff_dt, use_rx
        pre = [i for i in range(s0 + 1) if fresh[i]]
        self.q0 = float(np.median(y_full[pre])) if pre else float(y_full[s0])
        if use_rx:
            t0 = float(t_rel[s0])
            rx_ts = sorted({float(t_rx[i]) for i in range(s0 + 1, s1) if fresh[i] and float(t_rx[i]) > t0 + 1e-12})
            coarse = not rx_ts or max(np.diff(np.asarray([t0, *rx_ts], dtype=np.float64))) > 1.25 * eff_dt
            pts = sorted(set(rx_ts) | ({float(t) for t in t_rel[s0:s1] if float(t) > t0 + 1e-12} if coarse else set()))
            self.t_eval = np.asarray([t0, *pts], dtype=np.float64)
            self.dts = np.diff(self.t_eval)
            d1 = self.dts[1:]
            self.udt: float | None = (
                float(d1[0])
                if d1.size and np.allclose(d1, d1[0], rtol=1e-6, atol=1e-9)
                else (float(self.dts[0]) if self.dts.size == 1 else None)
            )
            self._unp, self._uend = [], []
            for d in range(T.MAX_FIT_DELAY_TICKS + 1):
                ua = np.interp(self.t_eval - d * eff_dt, t_rel, u_acc).astype(np.float64, copy=False)
                self._uend.append(ua[1:].copy())
                self._unp.append((0.5 * (ua[:-1] + ua[1:])).astype(np.float64, copy=False))
        else:
            self.t_eval = t_rel[s0:s1]
            self.dts = dt_step[s0 + 1 : s1].astype(np.float64, copy=True)
            self.udt = (
                float(self.dts[0])
                if self.dts.size and np.allclose(self.dts, self.dts[0], rtol=1e-9, atol=1e-12)
                else None
            )
            base = np.arange(s0 + int(same_tick), s1 - int(not same_tick), dtype=np.int64)
            self._unp = [
                u_acc[np.maximum(0, base - d)].astype(np.float64, copy=True) for d in range(T.MAX_FIT_DELAY_TICKS + 1)
            ]
            self._uend = self._unp
        self._ul = [a.tolist() for a in self._unp]
        self._uel = [a.tolist() for a in self._uend]

    def target(self, mask: np.ndarray) -> _Target:
        off, pairs = (0 if self.same_tick else 1), []
        for idx in range(self.s0 + 1, self.s1):
            if self.fresh[idx] and mask[idx]:
                if self.use_rx:
                    tx = float(self.t_rx[idx])
                    rel = (
                        0
                        if tx <= float(self.t_eval[0]) + 1e-12
                        else min(int(np.searchsorted(self.t_eval, tx, side="left")), int(self.t_eval.shape[0]) - 1)
                    )
                else:
                    c = self.causal[idx]
                    rel = min(c + off - self.s0, idx - self.s0) if (c is not None and c + off >= self.s0) else 0
                pairs.append((rel, float(self.y_full[idx])))
        if not pairs:
            return _Target(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), (), (), 0)
        pairs.sort(key=lambda x: x[0])
        sr, sy = [p[0] for p in pairs], [p[1] for p in pairs]
        return _Target(np.asarray(sr, dtype=np.int64), np.asarray(sy, dtype=np.float64), tuple(sr), tuple(sy), sr[-1])

    def sse(self, tgt: _Target, p: _Plant) -> tuple[float, int]:
        n, steps = int(tgt.r_np.shape[0]), tgt.steps
        if n == 0:
            return math.inf, 0
        if p.db <= 0.0 and p.st <= 0.0:
            qh = np.empty(steps + 1, dtype=np.float64)
            qh[0] = self.q0
            if steps:
                us = self._unp[p.d][:steps]
                if p.tau <= 1e-9:
                    qh[1:] = self._uend[p.d][:steps]
                elif self.udt is not None:
                    q1 = self.q0 + (1.0 - math.exp(-float(self.dts[0]) / p.tau)) * (float(us[0]) - self.q0)
                    qh[1] = q1
                    if steps > 1:
                        a = 1.0 - math.exp(-self.udt / p.tau)
                        qh[2:], _ = lfilter([a], [1.0, -(1.0 - a)], us[1:], zi=[q1 * (1.0 - a)])
                else:
                    al, ul, q = (1.0 - np.exp(-self.dts[:steps] / p.tau)).tolist(), self._ul[p.d], self.q0
                    for i in range(steps):
                        q += al[i] * (ul[i] - q)
                        qh[i + 1] = q
            diff = qh[tgt.r_np] - tgt.y_np
            return float(np.dot(diff, diff)), n

        ul = self._uel[p.d] if p.tau <= 1e-9 else self._ul[p.d]
        rt, yt = tgt.r_t, tgt.y_t
        db, ndb, st, nst = p.db, -p.db, p.st + _STICK_EPS, -(p.st + _STICK_EPS)
        q, stuck, err_sq, j = self.q0, True, 0.0, 0
        while j < n and rt[j] == 0:
            err_sq += (q - yt[j]) ** 2
            j += 1
        nxt_r = rt[j] - 1 if j < n else -1
        al = None if (p.tau <= 1e-9 or self.udt is not None) else (1.0 - np.exp(-self.dts[:steps] / p.tau)).tolist()
        ac = 1.0 if (p.tau <= 1e-9 or self.udt is None) else (1.0 - math.exp(-self.udt / p.tau))
        a0 = 1.0 if (p.tau <= 1e-9 or not steps) else (1.0 - math.exp(-float(self.dts[0]) / p.tau))
        for i in range(steps):
            u = ul[i]
            e = u - q
            if stuck and (e > st or e < nst):
                stuck = False
            elif not stuck and ndb <= e <= db:
                stuck = True
            if not stuck:
                if p.tau <= 1e-9:
                    stuck, q = True, u - (db if e > 0.0 else (ndb if e < 0.0 else 0.0))
                else:
                    q += ((a0 if i == 0 else ac) if al is None else al[i]) * e
                    if ndb <= (u - q) <= db:
                        stuck = True
            if i == nxt_r:
                while j < n and rt[j] - 1 == i:
                    err_sq += (q - yt[j]) ** 2
                    j += 1
                nxt_r = rt[j] - 1 if j < n else -1
        return err_sq, n

    def rms(self, tgt: _Target, p: _Plant) -> float:
        s, n = self.sse(tgt, p)
        return math.sqrt(s / n) if (n > 0 and math.isfinite(s)) else math.inf


def estimate_encoder_quantum(y_full: np.ndarray, fresh: np.ndarray) -> float:
    """Estimate encoder quantization quantum from consecutive fresh position steps."""
    diffs, prev = [], None
    for yv, ok in zip(y_full, fresh):
        if ok and math.isfinite(float(yv)):
            y = float(yv)
            if prev is not None and abs(y - prev) > 1e-6:
                diffs.append(abs(y - prev))
            prev = y
    if len(diffs) < 5:
        return 0.0
    diffs.sort()
    qc = diffs[0]
    if qc < 2e-4:
        return 0.0
    est = [d / round(d / qc) for d in diffs if round(d / qc) >= 1 and abs(d / qc - round(d / qc)) <= 0.08]
    return sorted(est)[len(est) // 2] if (len(est) * 100 >= len(diffs) * 85 and est) else 0.0


def segment_recorded_trials(
    u_accepted: np.ndarray,
    *,
    joint: int,
    expected_amplitude_rad: float,
    expected_repeats: int,
    min_prehistory: int = T.MAX_FIT_DELAY_TICKS + 1,
) -> tuple[list[TrialSegment], str | None]:
    """Locate excitation legs purely from recorded accepted command transitions."""
    u = np.asarray(u_accepted, dtype=np.float64)
    n = int(u.shape[0])
    if not math.isfinite(expected_amplitude_rad) or expected_amplitude_rad <= 0.0:
        return [], "invalid_expected_amplitude"
    if expected_repeats < 1 or n < min_prehistory + 9:
        return [], "insufficient_samples"
    act = np.flatnonzero(np.abs(np.diff(u)) > max(1e-5, 1e-3 * expected_amplitude_rad)) + 1
    if not act.size:
        return [], "no_command_motion"
    ivs, s0, e0 = [], int(act[0]), int(act[0])
    for kv in act[1:]:
        k = int(kv)
        if k - e0 - 1 <= 3:
            e0 = k
        else:
            ivs.append((s0, e0))
            s0 = e0 = k
    ivs.append((s0, e0))
    if max(0, ivs[0][0] - 1) < min_prehistory:
        return [], "truncated_prehistory"
    if len(ivs) != 4 * expected_repeats:
        return [], f"expected_{4 * expected_repeats}_legs_found_{len(ivs)}"
    pat, segs = (("step_pos", 1.0), ("return", -1.0), ("step_neg", -1.0), ("return", 1.0)), []
    for m, (ms, me) in enumerate(ivs):
        si, ei = max(0, ms - 1), (ivs[m + 1][0] if m + 1 < len(ivs) else n)
        if ei <= si + 1:
            return [], f"degenerate_leg_{m}"
        kind, sgn = pat[m % 4]
        b0, t0 = float(u[si]), float(u[ei - 1])
        if (t0 - b0) * sgn <= 0.0 or not (0.6 * expected_amplitude_rad <= abs(t0 - b0) <= 1.4 * expected_amplitude_rad):
            return [], f"invalid_leg_{m}"
        segs.append(TrialSegment(joint, kind, m // 4, b0, t0, si, ei, me))
    return (segs, None) if ((n - 1) - segs[-1].motion_end_idx >= 5) else ([], "truncated_post_roll")


def _opt_tau(ctx: _Sim, tgt: _Target, d: int, db: float, st: float) -> tuple[float, float]:
    def ev(t: float) -> float:
        return ctx.sse(tgt, _Plant(t, d, db, st))[0]

    bi, bs = min(((i, ev(t)) for i, t in enumerate(_TAU_GRID)), key=lambda x: x[1])
    lo = 0.0 if bi == 0 else _TAU_GRID[bi - 1]
    hi = _TAU_GRID[bi + 1] if bi + 1 < len(_TAU_GRID) else _TAU_GRID[bi] * 1.5
    c, g = hi - _PHI * (hi - lo), lo + _PHI * (hi - lo)
    fc, fg = ev(c), ev(g)
    for _ in range(24):
        if fc < fg:
            hi, g, fg = g, c, fc
            c, fc = hi - _PHI * (hi - lo), ev(hi - _PHI * (hi - lo))
        else:
            lo, c, fc = c, g, fg
            g, fg = lo + _PHI * (hi - lo), ev(lo + _PHI * (hi - lo))
    bt = 0.5 * (lo + hi)
    rs = ev(bt)
    return (bt, rs) if rs <= bs else (_TAU_GRID[bi], bs)


def _fric_seeds(ctx: _Sim, segs: list[TrialSegment], d: int, q: float, span: float) -> tuple[float, float]:
    mt, dbs, sts = max(1.5 * q, 1.5e-4), [], []

    def _u_at(idx: int) -> float:
        if ctx.use_rx:
            return float(np.interp(float(ctx.t_rx[idx]) - d * ctx.eff_dt, ctx.t_rel, ctx.u_acc))
        return float(ctx.u_acc[max(0, (ctx.causal[idx] or 0) - d)])

    for seg in segs:
        if seg.end_idx <= seg.start_idx + 4:
            continue
        y0, pf = float(ctx.y_full[seg.start_idx]), seg.start_idx
        for idx in range(seg.start_idx + 1, seg.end_idx):
            if ctx.fresh[idx]:
                if abs(float(ctx.y_full[idx]) - y0) > mt:
                    lo, hi = abs(_u_at(pf) - y0), abs(_u_at(idx) - y0)
                    if 0.0 < 0.5 * (lo + hi) < span:
                        sts.append(0.5 * (lo + hi))
                    break
                pf = idx
        ti = [i for i in range(seg.end_idx - 1, seg.start_idx - 1, -1) if ctx.fresh[i]][:5]
        if len(ti) >= 4:
            ty = [float(ctx.y_full[i]) for i in ti]
            if max(ty) - min(ty) <= max(q, 1e-4):
                u_end = (
                    _u_at(ti[0])
                    if ctx.use_rx
                    else float(ctx.u_acc[ctx.causal[ti[0]] if ctx.causal[ti[0]] is not None else seg.end_idx - 1])
                )
                r = abs(u_end - ty[0])
                if math.isfinite(r) and r < 0.9 * span:
                    dbs.append(r)
    dbs.sort()
    sts.sort()
    db = max(0.0, min(dbs[len(dbs) // 2] if dbs else 0.0, 0.9 * span))
    return db, max(db, min(sts[len(sts) // 2] if sts else db, 0.95 * span))


def _refine_fric(ctx: _Sim, tgt: _Target, d: int, init: tuple[float, float, float], mth: float) -> tuple[_Plant, float]:
    tau, db = max(0.0, min(init[0], 4.0)), max(0.0, min(init[1], mth))
    st = max(db, min(init[2], mth))
    bs = ctx.sse(tgt, _Plant(tau, d, db, st))[0]
    dt, dbs, ds = max(tau * 0.25, 0.04), max(mth * 0.15, 0.002), max(mth * 0.15, 0.002)
    for _ in range(9):
        for _ in range(8):
            imp = False
            for sg in (-1.0, 1.0):
                nb2 = max(0.0, min(db + sg * dbs, mth))
                for nt, nb, ns in (
                    (max(0.0, min(tau + sg * dt, 4.0)), db, st),
                    (tau, max(0.0, min(db + sg * dbs, st)), st),
                    (tau, db, max(db, min(st + sg * ds, mth))),
                    (tau, nb2, max(nb2, min(st + sg * dbs, mth))),
                ):
                    if (nt, nb, ns) != (tau, db, st) and (s := ctx.sse(tgt, _Plant(nt, d, nb, ns))[0]) + 1e-12 < bs:
                        tau, db, st, bs, imp = nt, nb, ns, s, True
            if not imp:
                break
        dt, dbs, ds = dt * 0.5, dbs * 0.5, ds * 0.5
    return _Plant(tau, d, db, st), bs


def _fit_fric_d(
    ctx: _Sim, tr: _Target, ho: _Target, segs: list[TrialSegment], d: int, tf: float, fp: _Plant, q: float, span: float
) -> tuple[_Plant, float]:
    dbs, sts = _fric_seeds(ctx, segs, d, q, span)
    bp, bs = fp, math.inf
    seeds = (
        (max(tf, 0.04), dbs, sts),
        (0.12, dbs, sts),
        (max(tf, 0.04), 0.15 * span, 0.30 * span),
        (0.12, 0.20 * span, 0.40 * span),
    )
    for seed in seeds:
        c, s = _refine_fric(ctx, tr, d, seed, 0.95 * span)
        if s < bs:
            bp, bs = c, s
    return bp, ctx.rms(ho, bp)


def _seg_mask(segs: list[TrialSegment], n: int) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for s in segs:
        if min(s.end_idx, n) > min(s.start_idx + 1, n):
            m[min(s.start_idx + 1, n) : min(s.end_idx, n)] = True
    return m


def _delay_stats(t_rel: np.ndarray, aidx: np.ndarray, d: int, eff_dt: float) -> tuple[float, float]:
    if d <= 0:
        return 0.0, 0.0
    v = aidx[aidx >= d]
    lags = t_rel[v] - t_rel[v - d] if v.size else np.array([d * eff_dt])
    return float(np.median(lags)), float(np.percentile(lags, 95))


def fit_joint_episode(
    ep: DecodedEpisode,
    *,
    joint_index: int,
    joint_name: str,
    expected_amplitude_rad: float,
    expected_repeats: int,
    tick_period_s: float,
    served_period_s: float | None = None,
    episode_id: str | None = None,
    same_tick_feedback: bool = False,
    max_rx_age_s: float = T.DEFAULT_MAX_RX_AGE_S,
) -> JointFitResult:
    """Audit, segment, and fit first-order + dead-time + stick-slip dynamics for one joint."""
    audit, u_acc, y_full, fresh, t_rx, dt_step, causal, eff_dt, t_rel, dup_ts = audit_axis_capture(
        ep, joint_index, tick_period_s, same_tick_feedback=same_tick_feedback, max_rx_age_s=max_rx_age_s
    )
    n = int(u_acc.shape[0])
    segs, seg_err = segment_recorded_trials(
        u_acc, joint=joint_index, expected_amplitude_rad=expected_amplitude_rad, expected_repeats=expected_repeats
    )
    cap_ok, cap_issues = audit.capture_complete, list(audit.issues)
    if segs:
        s0, s1 = segs[0].start_idx, segs[-1].end_idx
        if np.any(dt_step[s0 + 1 : s1] > 3.0 * eff_dt) or np.any(dup_ts[s0:s1]):
            cap_ok = False
            cap_issues.append("timestamp gap or duplicate inside attributed trial span")

    res = JointFitResult(
        joint_index,
        joint_name,
        "refused",
        audit.timing_evidence,
        [T.CODE_FEEDBACK_CAPTURE_INCOMPLETE] if not cap_ok else [],
        capture_complete=cap_ok,
        capture_issues=cap_issues,
        episode_id=episode_id,
        cmd_time_source=audit.cmd_time_source,
    )
    if seg_err or not segs:
        res.capture_issues.append(f"segmentation failed: {seg_err or 'no_segments'}")
        res.quality_codes.append(T.CODE_INSUFFICIENT_EXCITATION)
        return res

    max_span = max(float(np.max(np.abs(u_acc[s.start_idx : s.end_idx] - u_acc[s.start_idx]))) for s in segs)
    obs_m = [
        float(np.max(np.abs(y_full[s.start_idx : s.end_idx][fresh[s.start_idx : s.end_idx]] - y_full[s.start_idx])))
        for s in segs
        if np.any(fresh[s.start_idx : s.end_idx])
    ]
    max_obs, quant = (max(obs_m) if obs_m else 0.0), estimate_encoder_quantum(y_full, fresh)
    if max_span < 1e-4 or max_obs < max(2.0 * quant, 0.003, 0.08 * max_span):
        res.quality_codes.append(T.CODE_INSUFFICIENT_EXCITATION)
        return res

    tr_s = [s for s in segs if s.repeat == 0] if expected_repeats >= 2 else segs[:2]
    ho_s = [s for s in segs if s.repeat >= 1] if expected_repeats >= 2 else segs[2:]
    ctx = _Sim(
        u_acc,
        y_full,
        fresh,
        dt_step,
        causal,
        segs[0].start_idx,
        segs[-1].end_idx,
        same_tick_feedback,
        t_rel,
        t_rx,
        eff_dt,
        audit.timing_evidence == "strong",
    )
    tr_t, ho_t, all_t = ctx.target(_seg_mask(tr_s, n)), ctx.target(_seg_mask(ho_s, n)), ctx.target(_seg_mask(segs, n))
    if not tr_t.r_np.size or not ho_t.r_np.size:
        res.quality_codes.append(T.CODE_INSUFFICIENT_EXCITATION)
        return res

    free_p = [_Plant(_opt_tau(ctx, tr_t, d, 0.0, 0.0)[0], d, 0.0, 0.0) for d in range(T.MAX_FIT_DELAY_TICKS + 1)]
    free_rms = [ctx.rms(ho_t, p) for p in free_p]
    d_free = min(range(len(free_rms)), key=free_rms.__getitem__)
    hi_scr = min(T.MAX_FIT_DELAY_TICKS, d_free + 1)
    fric_p: list[_Plant | None] = [None] * (T.MAX_FIT_DELAY_TICKS + 1)
    fric_rms = [math.inf] * (T.MAX_FIT_DELAY_TICKS + 1)
    for d in range(hi_scr + 1):
        fric_p[d], fric_rms[d] = _fit_fric_d(ctx, tr_t, ho_t, tr_s, d, free_p[d].tau, free_p[d], quant, max_span)
    d_fr = min(range(hi_scr + 1), key=fric_rms.__getitem__)
    bfp = fric_p[d_fr]
    assert bfp is not None
    if (
        (bfp.db > 1e-4 or bfp.st > 1e-4)
        and fric_rms[d_fr] < free_rms[d_free] * 0.90
        and (free_rms[d_free] - fric_rms[d_fr]) > max(0.5 * quant, 2e-4)
    ):
        for d in range(hi_scr + 1, T.MAX_FIT_DELAY_TICKS + 1):
            fric_p[d], fric_rms[d] = _fit_fric_d(ctx, tr_t, ho_t, tr_s, d, free_p[d].tau, free_p[d], quant, max_span)
        ho_rms_l, d_best = fric_rms, min(range(len(fric_rms)), key=fric_rms.__getitem__)
        sp = fric_p[d_best]
        assert sp is not None
    else:
        ho_rms_l, d_best, sp = free_rms, d_free, free_p[d_free]
    best_ho = ho_rms_l[d_best]

    if sp.db > 0.0 or sp.st > 0.0:
        dbs, sts = _fric_seeds(ctx, segs, d_best, quant, max_span)
        fp_fin, bs = sp, math.inf
        for seed in ((sp.tau, sp.db, sp.st), (max(sp.tau, 0.04), dbs, sts)):
            c, s = _refine_fric(ctx, all_t, d_best, seed, 0.95 * max_span)
            if s < bs:
                fp_fin, bs = c, s
    else:
        fp_fin = _Plant(_opt_tau(ctx, all_t, d_best, 0.0, 0.0)[0], d_best, 0.0, 0.0)

    step_segs = [s for s in segs if s.kind in ("step_pos", "step_neg")]
    tau_trials, trial_ds, trials, insuff_t = [], [], [], not step_segs
    for seg in step_segs:
        tt = ctx.target(_seg_mask([seg], n))
        cnt = int(tt.r_np.shape[0])
        if cnt < 5:
            insuff_t = True
            trials.append(TrialFitSummary(seg.repeat, seg.kind, seg.start_idx, seg.end_idx, None, None, None))
            continue
        t0, s0_v = _opt_tau(ctx, tt, d_best, fp_fin.db, fp_fin.st)
        tau_trials.append(t0)
        bd, bt, bsse = d_best, t0, s0_v
        for dc in range(T.MAX_FIT_DELAY_TICKS + 1):
            if dc != d_best:
                tc, sc = _opt_tau(ctx, tt, dc, fp_fin.db, fp_fin.st)
                if sc < bsse:
                    bd, bt, bsse = dc, tc, sc
        trial_ds.append(bd)
        trials.append(TrialFitSummary(seg.repeat, seg.kind, seg.start_idx, seg.end_idx, bt, bd, math.sqrt(bsse / cnt)))
    if insuff_t:
        res.quality_codes.append(T.CODE_INSUFFICIENT_EXCITATION)

    fb_p = max(audit.period_p50_s, eff_dt)
    uth = max(best_ho * math.sqrt(1.0 + 4.0 / max(int(ho_t.r_np.shape[0]), 1)), best_ho + 5e-5)
    supp = [d for d, r in enumerate(ho_rms_l) if r <= uth] or [d_best]
    d_lo, d_hi = min(supp), max(supp)
    if not insuff_t and trial_ds:
        d_lo, d_hi = min(d_lo, min(trial_ds)), max(d_hi, max(trial_ds))

    aidx = np.flatnonzero(_seg_mask(segs, n))
    d_s, p95_l = _delay_stats(t_rel, aidx, d_best, eff_dt)
    dl_s, _ = _delay_stats(t_rel, aidx, d_lo, eff_dt)
    dh_s, _ = _delay_stats(t_rel, aidx, d_hi, eff_dt)
    jitter = (p95_l - d_s) if (p95_l - d_s) > 1e-9 else 0.0
    base_per = float(served_period_s if served_period_s is not None else tick_period_s)
    w_pad = base_per if audit.timing_evidence == "weak" else 0.0
    d_unc = max(max(0.0, dh_s - d_s), max(0.0, d_s - dl_s), 0.5 * fb_p) + jitter + w_pad
    if d_unc > T.DELAY_UNCERTAINTY_MAX_PERIODS * max(fb_p, w_pad) + 1e-9 or d_hi == T.MAX_FIT_DELAY_TICKS:
        res.quality_codes.append(T.CODE_UNIDENTIFIABLE_DELAY)

    spread: float | None = None
    if tau_trials:
        mdev = max(abs(t - fp_fin.tau) for t in tau_trials)
        spread = (mdev / fp_fin.tau) if fp_fin.tau > 1e-4 else (1.0 if mdev > 1e-3 else 0.0)
    if best_ho > max(2.0 * quant, 0.10 * max_span, 0.002):
        res.quality_codes.append(T.CODE_POOR_FIT)
    if spread is not None and spread > T.REPEATABILITY_TAU_MAX_SPREAD:
        res.quality_codes.append(T.CODE_NON_REPEATABLE)

    res.tau_s, res.tau_trials_s, res.tau_spread_ratio = fp_fin.tau, tau_trials, spread
    res.delay_s, res.delay_ticks, res.delay_uncertainty_s = d_s, d_best, d_unc
    res.delay_interval_ticks = (d_lo, d_hi)
    res.dead_band_rad, res.break_away_rad = fp_fin.db, fp_fin.st
    res.held_out_rms_rad, res.trials = best_ho, trials
    res.status = "identified" if not res.quality_codes else "refused"
    return res
