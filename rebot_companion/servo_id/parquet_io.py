"""Parquet episode decoding and per-axis timing audit (6-column v2a + legacy 3-column)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import types as T
from .types import AxisCaptureAudit, DecodedEpisode, PreflightError

V2A_COLUMNS: tuple[str, ...] = ("release_seq", "fb_rx_t", "fb_seq")


def _extract_matrix(column: Any, name: str, num_rows: int) -> np.ndarray:
    rows = column.to_pylist()
    if len(rows) != num_rows or num_rows == 0 or not isinstance(rows[0], (list, tuple)) or not rows[0]:
        raise ValueError(f"column '{name}' invalid or empty")
    dof = len(rows[0])
    for r in rows:
        if not isinstance(r, (list, tuple)) or len(r) != dof or any(v is None or isinstance(v, bool) for v in r):
            raise ValueError(f"column '{name}' has invalid/null row")
    arr = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"column '{name}' contains non-finite values")
    return arr


def decode_episode_parquet(data: bytes) -> DecodedEpisode:
    """Decode an episode Parquet payload into numpy arrays plus optional v2a timing columns."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise PreflightError("PYARROW_MISSING", "pyarrow required (`uv sync --extra record`)") from exc
    if not data:
        raise ValueError("empty parquet payload")
    try:
        table = pq.read_table(pa.BufferReader(data))
    except Exception as exc:
        raise ValueError(f"failed to read parquet episode: {exc}") from exc
    cols, n = set(table.column_names), table.num_rows
    if n <= 0 or not {"timestamp", "observation.state", "action"}.issubset(cols):
        raise ValueError("missing required parquet columns or empty table")
    ts_raw = table["timestamp"].to_pylist()
    if any(v is None or isinstance(v, bool) for v in ts_raw):
        raise ValueError("timestamp contains null/bool")
    timestamps = np.asarray(ts_raw, dtype=np.float64)
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("timestamp contains non-finite value")
    state = _extract_matrix(table["observation.state"], "observation.state", n)
    action = _extract_matrix(table["action"], "action", n)
    if state.shape != action.shape:
        raise ValueError(f"state shape {state.shape} != action shape {action.shape}")

    def _nested(col: str, cast: Any) -> list[list[Any] | None] | None:
        if col not in cols:
            return None
        return [None if r is None else [None if v is None else cast(v) for v in r] for r in table[col].to_pylist()]

    rel = [None if v is None else int(v) for v in table["release_seq"].to_pylist()] if "release_seq" in cols else None
    cmd_submit: list[float | None] | None = None
    if "cmd_submit_t" in cols:
        raw_cs = table["cmd_submit_t"].to_pylist()
        if any(isinstance(v, bool) for v in raw_cs):
            raise ValueError("cmd_submit_t contains bool")
        cmd_submit = [None if v is None else float(v) for v in raw_cs]
    meta = {
        (k.decode("utf-8", "replace") if isinstance(k, bytes) else str(k)): (
            v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)
        )
        for k, v in (table.schema.metadata or {}).items()
    }
    return DecodedEpisode(
        timestamps,
        state,
        action,
        rel,
        _nested("fb_rx_t", float),
        _nested("fb_seq", int),
        tuple(c for c in V2A_COLUMNS if c in cols),
        meta,
        cmd_submit,
    )


def audit_axis_capture(
    ep: DecodedEpisode,
    joint: int,
    tick_period_s: float,
    *,
    same_tick_feedback: bool = False,
    max_rx_age_s: float = T.DEFAULT_MAX_RX_AGE_S,
) -> tuple[
    AxisCaptureAudit,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[int | None],
    float,
    np.ndarray,
    np.ndarray,
]:
    """Audit per-axis capture integrity and build causal fitting series for one joint."""
    ts = np.asarray(ep.timestamps, dtype=np.float64)
    state, action = np.asarray(ep.state, dtype=np.float64), np.asarray(ep.action, dtype=np.float64)
    n = int(ts.shape[0])
    bad = n == 0 or state.ndim != 2 or action.shape != state.shape or not (0 <= joint < state.shape[1])
    if (
        bad
        or not (math.isfinite(tick_period_s) and tick_period_s > 0.0)
        or not (math.isfinite(max_rx_age_s) and max_rx_age_s > 0.0)
    ):
        raise ValueError("invalid episode arrays, joint index, tick_period_s, or max_rx_age_s")

    y_full, u_acc = state[:, joint].astype(np.float64, copy=True), action[:, joint].astype(np.float64, copy=True)
    issues, cap_ok = [], True
    rx_vals: list[float | None] = [None] * n
    seq_vals: list[int | None] = [None] * n
    for src, dst, is_f, lbl in ((ep.fb_rx_t, rx_vals, True, "fb_rx_t"), (ep.fb_seq, seq_vals, False, "fb_seq")):
        for k, row in enumerate(src or ()):
            if row is not None:
                if joint >= len(row):
                    cap_ok = False
                    issues.append(f"{lbl} short at row {k}")
                elif row[joint] is not None:
                    v = float(row[joint]) if is_f else int(row[joint])
                    if is_f and not math.isfinite(v):
                        cap_ok = False
                        issues.append(f"{lbl} non-finite at row {k}")
                    else:
                        dst[k] = v  # type: ignore[assignment]

    has_rel = ep.release_seq is not None and any(v is not None for v in ep.release_seq)
    has_rx, has_seq = any(v is not None for v in rx_vals), any(v is not None for v in seq_vals)
    timing_ev = "strong" if (has_rx and has_seq) else "weak"
    if has_rel and ep.release_seq is not None:
        prev_r, bad_rel = None, False
        for s in ep.release_seq:
            if s is None or (prev_r is not None and ((prev_r > 0 and s != prev_r + 1) or s < prev_r)):
                bad_rel = True
            prev_r = s
        if bad_rel:
            cap_ok = False
            issues.append("release_seq null/gap/non-monotonic")

    has_cmd_submit = ep.cmd_submit_t is not None and any(v is not None for v in ep.cmd_submit_t)
    cmd_time_source = "cmd_submit_t" if has_cmd_submit else "timestamp"
    raw_cmd_t = np.empty(n, dtype=np.float64)
    if has_cmd_submit and ep.cmd_submit_t is not None:
        if len(ep.cmd_submit_t) != n:
            cap_ok = False
            issues.append("cmd_submit_t length mismatch")
        for k in range(n):
            v = ep.cmd_submit_t[k] if k < len(ep.cmd_submit_t) else None
            if v is None or isinstance(v, bool) or not math.isfinite(float(v)):
                cap_ok = False
                issues.append(f"cmd_submit_t missing/non-finite at row {k}")
                raw_cmd_t[k] = float(ts[k])
            else:
                fv = float(v)
                if fv > float(ts[k]) + 1e-6:
                    cap_ok = False
                    issues.append(f"cmd_submit_t after timestamp at row {k}")
                raw_cmd_t[k] = fv
    else:
        raw_cmd_t[:] = ts

    t_rel, dup_ts = np.empty(n, dtype=np.float64), np.zeros(n, dtype=bool)
    for k in range(n):
        c = float(raw_cmd_t[k])
        if k > 0 and (c <= raw_cmd_t[k - 1] or c <= t_rel[k - 1]):
            dup_ts[k], t_rel[k] = True, t_rel[k - 1] + tick_period_s
            if c < raw_cmd_t[k - 1]:
                cap_ok = False
                issues.append(f"{cmd_time_source} decreased at row {k}")
        else:
            t_rel[k] = c

    diffs = np.diff(t_rel)
    valid_dt = diffs[np.isfinite(diffs) & (diffs > 1e-6)]
    eff_dt = float(np.median(valid_dt)) if valid_dt.size else tick_period_s
    dt_step = np.empty(n, dtype=np.float64)
    dt_step[0], dt_step[1:] = tick_period_s, np.where(np.isfinite(diffs) & (diffs > 1e-6), diffs, tick_period_s)

    if has_rx:
        seen_rx, prev_rx = False, None
        for k, rx in enumerate(rx_vals):
            if rx is None:
                cap_ok = cap_ok and not seen_rx
            else:
                seen_rx = True
                age = t_rel[k] - rx
                if rx > t_rel[k] + 1e-6 or (prev_rx is not None and rx < prev_rx - 1e-9):
                    cap_ok = False
                    issues.append(f"fb_rx_t invalid at row {k}")
                elif age > max_rx_age_s + 1e-6:
                    cap_ok = False
                    issues.append(f"fb_rx_t stale at row {k} (age {age:.3f}s > {max_rx_age_s:.3f}s)")
                prev_rx = rx

    fresh = np.zeros(n, dtype=bool)
    if has_seq:
        seen_s, prev_s, last_fresh_t = False, None, None
        for k, s in enumerate(seq_vals):
            if s is None:
                cap_ok = cap_ok and not seen_s
            elif not seen_s:
                seen_s, fresh[k], prev_s, last_fresh_t = True, True, s, float(t_rel[k])
            elif prev_s is not None:
                if s < prev_s or s - prev_s > 1:
                    cap_ok = False
                    issues.append(f"fb_seq non-monotonic/coalesced at row {k}")
                if s > prev_s:
                    fresh[k], last_fresh_t = True, float(t_rel[k])
                elif not has_rx and last_fresh_t is not None and (t_rel[k] - last_fresh_t) > max_rx_age_s + 1e-6:
                    cap_ok = False
                    issues.append(
                        f"fb_seq stale at row {k} (hold {t_rel[k] - last_fresh_t:.3f}s > {max_rx_age_s:.3f}s)"
                    )
                prev_s = s
    elif has_rx:
        prev_rf: float | None = None
        for k, rx in enumerate(rx_vals):
            if rx is not None and (prev_rf is None or rx > prev_rf + 1e-9):
                fresh[k], prev_rf = True, rx
    else:
        fresh[:] = True

    t_rx, causal = np.empty(n, dtype=np.float64), [None] * n
    for k in range(n):
        rx = rx_vals[k]
        if rx is not None:
            t_rx[k] = rx
            lim = k + 1 if same_tick_feedback else k
            hi = int(np.searchsorted(t_rel[:lim], rx, side="right")) if lim > 0 else 0
            causal[k] = (hi - 1) if hi > 0 else None
        else:
            t_rx[k], causal[k] = t_rel[k], (k if same_tick_feedback else ((k - 1) if k > 0 else None))

    fidx = np.flatnonzero(fresh)
    if len(fidx) >= 2:
        hold = max(1, int(round(float(np.median(np.diff(fidx))))))
        src = t_rx if has_rx else t_rel
        pdiffs = [
            float(src[b] - src[a])
            for a, b in zip(fidx[:-1], fidx[1:])
            if (not has_rx or (rx_vals[int(a)] is not None and rx_vals[int(b)] is not None))
            and (src[b] - src[a]) > 1e-9
        ]
        p50 = float(np.percentile(pdiffs, 50)) if pdiffs else eff_dt * hold
        p95 = float(np.percentile(pdiffs, 95)) if pdiffs else p50
    else:
        hold, p50, p95 = 1, eff_dt, eff_dt
    audit = AxisCaptureAudit(joint, timing_ev, cap_ok, issues, int(len(fidx)), p50, p95, hold, cmd_time_source)
    return audit, u_acc, y_full, fresh, t_rx, dt_step, causal, eff_dt, t_rel, dup_ts
