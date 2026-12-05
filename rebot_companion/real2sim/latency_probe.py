"""Host-side optical-onset vs decoded-frame-ready latency probe statistics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .spec import read_json_bounded

DEFAULT_MAX_LATENCY_S = 0.5
DEFAULT_MAX_UNCERTAINTY_MS = 50.0


class LatencyProbeError(ValueError):
    """Raised when latency pair data is invalid, ambiguous, or unbounded (fail-closed)."""


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise LatencyProbeError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise LatencyProbeError(f"{label} must be finite, got {value!r}")
    return out


def _finite_ms(seconds: float, label: str) -> float:
    ms = seconds * 1000.0
    if not math.isfinite(ms):
        raise LatencyProbeError(f"unbounded timing error: {label} overflowed when converted to ms")
    return ms


def _opt_nonneg_int(value: Any, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise LatencyProbeError(f"{label} must be an integer, got {value!r}")
    iv = int(value)
    if iv < 0:
        raise LatencyProbeError(f"{label} must be >= 0, got {iv}")
    return iv


def _single_alias(mapping: dict[str, Any], keys: tuple[str, ...], label: str) -> Any:
    present = [k for k in keys if k in mapping and mapping[k] is not None]
    if len(present) > 1:
        raise LatencyProbeError(f"{label}: conflicting keys {present}; specify at most one")
    if not present:
        return None
    return mapping[present[0]]


@dataclass(frozen=True)
class LatencySample:
    """One optical onset event paired with its decoded frame readiness timestamp on the host clock."""

    onset_s: float
    frame_ready_s: float | None
    frame_seq: int | None = None
    receive_s: float | None = None
    eval_s: float | None = None
    preprocess_ms: float | None = None
    uncertainty_ms: float | None = None
    dropped: bool = False
    dropped_frames: int = 0
    repeated: bool = False
    repeat_count: int = 0


@dataclass(frozen=True)
class LatencyReport:
    """Summary statistics for host-side optical-onset to decoded-frame-ready latency pairs."""

    count: int
    total_onsets: int
    drops: int
    missing_edges: int
    repeats: int
    p50_ms: float
    p95_ms: float
    max_ms: float
    min_ms: float
    mean_ms: float
    max_latency_s: float
    receive_to_ready_ms: dict[str, float | int] | None = None
    receive_age_ms: dict[str, float | int] | None = None
    preprocess_ms: dict[str, float | int] | None = None
    uncertainty_ms: dict[str, float | int] | None = None
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "count": self.count,
            "total_onsets": self.total_onsets,
            "drops": self.drops,
            "missing_edges": self.missing_edges,
            "repeats": self.repeats,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "max_ms": self.max_ms,
            "min_ms": self.min_ms,
            "mean_ms": self.mean_ms,
            "max_latency_s": self.max_latency_s,
            "receive_to_ready_ms": dict(self.receive_to_ready_ms) if self.receive_to_ready_ms is not None else None,
            "receive_age_ms": dict(self.receive_age_ms) if self.receive_age_ms is not None else None,
            "preprocess_ms": dict(self.preprocess_ms) if self.preprocess_ms is not None else None,
            "uncertainty_ms": dict(self.uncertainty_ms) if self.uncertainty_ms is not None else None,
        }


def _ms_summary(values_ms: Sequence[float]) -> dict[str, float | int]:
    arr = np.asarray(values_ms, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise LatencyProbeError("timing summary contains empty or non-finite values")
    out = {
        "count": int(arr.size),
        "min_ms": round(float(np.min(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "max_ms": round(float(np.max(arr)), 4),
    }
    for k, v in out.items():
        if k != "count" and not math.isfinite(float(v)):
            raise LatencyProbeError(f"timing summary field {k!r} is non-finite")
    return out


def _coerce_sample(item: Any, idx: int) -> LatencySample:
    if isinstance(item, LatencySample):
        onset_s = _finite_float(item.onset_s, f"pair[{idx}].onset_s")
        ready_s = (
            None
            if item.frame_ready_s is None
            else _finite_float(item.frame_ready_s, f"pair[{idx}].frame_ready_s")
        )
        if item.dropped and ready_s is not None:
            raise LatencyProbeError(f"pair[{idx}] cannot set both dropped=True and frame_ready_s={ready_s}")
        return LatencySample(
            onset_s=onset_s,
            frame_ready_s=ready_s,
            frame_seq=_opt_nonneg_int(item.frame_seq, f"pair[{idx}].frame_seq"),
            receive_s=None if item.receive_s is None else _finite_float(item.receive_s, f"pair[{idx}].receive_s"),
            eval_s=None if item.eval_s is None else _finite_float(item.eval_s, f"pair[{idx}].eval_s"),
            preprocess_ms=(
                None if item.preprocess_ms is None else _finite_float(item.preprocess_ms, f"pair[{idx}].preprocess_ms")
            ),
            uncertainty_ms=(
                None
                if item.uncertainty_ms is None
                else _finite_float(item.uncertainty_ms, f"pair[{idx}].uncertainty_ms")
            ),
            dropped=bool(item.dropped or ready_s is None),
            dropped_frames=_opt_nonneg_int(item.dropped_frames, f"pair[{idx}].dropped_frames") or 0,
            repeated=bool(item.repeated),
            repeat_count=_opt_nonneg_int(item.repeat_count, f"pair[{idx}].repeat_count") or 0,
        )

    if isinstance(item, (tuple, list)):
        if len(item) != 2:
            raise LatencyProbeError(
                f"pair[{idx}] tuple/list must have length 2 (onset_s, frame_ready_s), got {len(item)}"
            )
        onset_s = _finite_float(item[0], f"pair[{idx}][0]")
        ready_s = None if item[1] is None else _finite_float(item[1], f"pair[{idx}][1]")
        return LatencySample(onset_s=onset_s, frame_ready_s=ready_s, dropped=(ready_s is None))

    if isinstance(item, dict):
        raw_onset = _single_alias(item, ("onset_s", "optical_onset_s"), f"pair[{idx}]")
        if raw_onset is None:
            raise LatencyProbeError(f"pair[{idx}] missing required 'onset_s' (or 'optical_onset_s')")
        onset_s = _finite_float(raw_onset, f"pair[{idx}].onset_s")

        raw_ready = _single_alias(item, ("frame_ready_s", "decoded_ready_s", "ready_s"), f"pair[{idx}]")
        ready_s = None if raw_ready is None else _finite_float(raw_ready, f"pair[{idx}].frame_ready_s")

        dropped_flag = item.get("dropped", False)
        if not isinstance(dropped_flag, bool):
            raise LatencyProbeError(f"pair[{idx}].dropped must be a bool, got {dropped_flag!r}")
        if dropped_flag and ready_s is not None:
            raise LatencyProbeError(f"pair[{idx}] cannot set both dropped=True and frame_ready_s={ready_s}")

        raw_pre_ms = item.get("preprocess_ms")
        raw_pre_s = item.get("preprocess_s")
        if raw_pre_ms is not None and raw_pre_s is not None:
            raise LatencyProbeError(f"pair[{idx}] cannot specify both preprocess_ms and preprocess_s")
        preprocess_ms = (
            _finite_float(raw_pre_ms, f"pair[{idx}].preprocess_ms")
            if raw_pre_ms is not None
            else (
                _finite_ms(_finite_float(raw_pre_s, f"pair[{idx}].preprocess_s"), f"pair[{idx}].preprocess_s")
                if raw_pre_s is not None
                else None
            )
        )

        raw_unc_ms = item.get("uncertainty_ms")
        raw_unc_s = item.get("uncertainty_s")
        if raw_unc_ms is not None and raw_unc_s is not None:
            raise LatencyProbeError(f"pair[{idx}] cannot specify both uncertainty_ms and uncertainty_s")
        uncertainty_ms = (
            _finite_float(raw_unc_ms, f"pair[{idx}].uncertainty_ms")
            if raw_unc_ms is not None
            else (
                _finite_ms(_finite_float(raw_unc_s, f"pair[{idx}].uncertainty_s"), f"pair[{idx}].uncertainty_s")
                if raw_unc_s is not None
                else None
            )
        )

        repeated_flag = item.get("repeated", False)
        if not isinstance(repeated_flag, bool):
            raise LatencyProbeError(f"pair[{idx}].repeated must be a bool, got {repeated_flag!r}")

        raw_receive = item.get("receive_s")
        receive_s = None if raw_receive is None else _finite_float(raw_receive, f"pair[{idx}].receive_s")

        raw_eval = _single_alias(item, ("eval_s", "policy_eval_s", "observed_at_s"), f"pair[{idx}]")
        eval_s = None if raw_eval is None else _finite_float(raw_eval, f"pair[{idx}].eval_s")

        return LatencySample(
            onset_s=onset_s,
            frame_ready_s=ready_s,
            frame_seq=_opt_nonneg_int(item.get("frame_seq"), f"pair[{idx}].frame_seq"),
            receive_s=receive_s,
            eval_s=eval_s,
            preprocess_ms=preprocess_ms,
            uncertainty_ms=uncertainty_ms,
            dropped=bool(dropped_flag or ready_s is None),
            dropped_frames=_opt_nonneg_int(item.get("dropped_frames", 0), f"pair[{idx}].dropped_frames") or 0,
            repeated=repeated_flag,
            repeat_count=_opt_nonneg_int(item.get("repeat_count", 0), f"pair[{idx}].repeat_count") or 0,
        )

    raise LatencyProbeError(f"pair[{idx}] must be a (onset_s, frame_ready_s) pair, dict, or LatencySample")


def pair_onset_and_ready_edges(
    onsets_s: Sequence[float],
    decoded_events: Sequence[float | dict[str, Any]],
    *,
    max_latency_s: float = DEFAULT_MAX_LATENCY_S,
    max_uncertainty_ms: float = DEFAULT_MAX_UNCERTAINTY_MS,
) -> list[LatencySample]:
    """Pair sorted optical onset host times with decoded LED-edge ready events, rejecting ambiguity."""
    max_lat = _finite_float(max_latency_s, "max_latency_s")
    if max_lat <= 0.0:
        raise LatencyProbeError(f"max_latency_s must be > 0, got {max_lat}")
    _finite_ms(max_lat, "max_latency_s")
    max_unc = _finite_float(max_uncertainty_ms, "max_uncertainty_ms")
    if max_unc < 0.0:
        raise LatencyProbeError(f"max_uncertainty_ms must be >= 0, got {max_unc}")
    if isinstance(onsets_s, (str, bytes)) or not isinstance(onsets_s, Sequence) or len(onsets_s) == 0:
        raise LatencyProbeError("onsets_s must be a non-empty sequence of timestamps")
    if isinstance(decoded_events, (str, bytes)) or not isinstance(decoded_events, Sequence):
        raise LatencyProbeError("decoded_events must be a sequence")

    onsets = [_finite_float(t, f"onsets_s[{i}]") for i, t in enumerate(onsets_s)]
    for i in range(1, len(onsets)):
        if onsets[i] <= onsets[i - 1]:
            raise LatencyProbeError(
                f"ambiguous pairing: onsets_s must be strictly increasing "
                f"(onsets_s[{i}]={onsets[i]} <= onsets_s[{i - 1}]={onsets[i - 1]})"
            )

    events: list[dict[str, Any]] = []
    for i, ev in enumerate(decoded_events):
        if isinstance(ev, dict):
            if "onset_s" in ev or "optical_onset_s" in ev:
                raise LatencyProbeError(
                    f"decoded_events[{i}] must not specify onset_s/optical_onset_s; use 'pairs' for pre-paired input"
                )
            raw_ready = _single_alias(ev, ("frame_ready_s", "decoded_ready_s", "ready_s"), f"decoded_events[{i}]")
            if raw_ready is None:
                raise LatencyProbeError(f"decoded_events[{i}] missing 'frame_ready_s'")
            ready = _finite_float(raw_ready, f"decoded_events[{i}].frame_ready_s")
            dropped_flag = ev.get("dropped", False)
            if not isinstance(dropped_flag, bool):
                raise LatencyProbeError(f"decoded_events[{i}].dropped must be a bool, got {dropped_flag!r}")
            if dropped_flag:
                raise LatencyProbeError(
                    f"decoded_events[{i}] cannot set both dropped=True and frame_ready_s={ready}"
                )
            parsed = dict(ev)
            for k in ("decoded_ready_s", "ready_s"):
                parsed.pop(k, None)
            parsed["frame_ready_s"] = ready
            # Validate every event field before coalescing repeats
            validated_ev = _coerce_sample({**parsed, "onset_s": 0.0}, i)
            if validated_ev.uncertainty_ms is not None and (
                validated_ev.uncertainty_ms < 0.0 or validated_ev.uncertainty_ms > max_unc
            ):
                raise LatencyProbeError(
                    f"unbounded timing error: decoded_events[{i}].uncertainty_ms={validated_ev.uncertainty_ms} "
                    f"outside [0, {max_unc}]"
                )
            if validated_ev.preprocess_ms is not None and (
                validated_ev.preprocess_ms < 0.0 or validated_ev.preprocess_ms > _finite_ms(max_lat, "max_latency_s")
            ):
                raise LatencyProbeError(
                    f"unbounded timing error: decoded_events[{i}].preprocess_ms={validated_ev.preprocess_ms}"
                )
            parsed["_validated"] = validated_ev
            events.append(parsed)
        else:
            ready = _finite_float(ev, f"decoded_events[{i}]")
            events.append(
                {
                    "frame_ready_s": ready,
                    "_validated": LatencySample(onset_s=0.0, frame_ready_s=ready),
                }
            )

    for i in range(1, len(events)):
        if events[i]["frame_ready_s"] < events[i - 1]["frame_ready_s"]:
            raise LatencyProbeError(
                f"ambiguous pairing: decoded_events must be non-decreasing "
                f"(idx {i}: {events[i]['frame_ready_s']} < {events[i - 1]['frame_ready_s']})"
            )

    if events and events[0]["frame_ready_s"] < onsets[0]:
        raise LatencyProbeError(
            f"ambiguous pairing: decoded event at {events[0]['frame_ready_s']} precedes first optical onset {onsets[0]}"
        )

    samples: list[LatencySample] = []
    ev_idx = 0
    n_events = len(events)
    n_onsets = len(onsets)

    for i, onset in enumerate(onsets):
        next_onset = onsets[i + 1] if i + 1 < n_onsets else float("inf")
        window_end = min(onset + max_lat, next_onset)

        in_window: list[dict[str, Any]] = []
        while ev_idx < n_events and events[ev_idx]["frame_ready_s"] < window_end:
            if events[ev_idx]["frame_ready_s"] < onset:
                raise LatencyProbeError(
                    f"ambiguous pairing: unmatched decoded event at {events[ev_idx]['frame_ready_s']} "
                    f"before onset[{i}]={onset}"
                )
            in_window.append(events[ev_idx])
            ev_idx += 1

        while (
            ev_idx < n_events
            and events[ev_idx]["frame_ready_s"] <= onset + max_lat
            and events[ev_idx]["frame_ready_s"] < next_onset
        ):
            in_window.append(events[ev_idx])
            ev_idx += 1

        if not in_window:
            if ev_idx < n_events:
                cand_ev = events[ev_idx]
                cand_unc_s = (cand_ev["_validated"].uncertainty_ms or 0.0) / 1000.0
                if cand_ev["frame_ready_s"] - cand_unc_s <= onset + max_lat:
                    raise LatencyProbeError(
                        f"ambiguous pairing: onset[{i}]={onset} has no edge before onset[{i + 1}]={next_onset}, "
                        f"and decoded event at {cand_ev['frame_ready_s']} falls within both windows"
                    )
            samples.append(LatencySample(onset_s=onset, frame_ready_s=None, dropped=True))
            continue

        if len(in_window) > 1:
            seqs = [ev["_validated"].frame_seq for ev in in_window]
            if all(s is not None and s == seqs[0] for s in seqs):
                first = in_window[0]
                base_repeats = first["_validated"].repeat_count
                repeat_cnt = base_repeats + (len(in_window) - 1)
            else:
                raise LatencyProbeError(
                    f"ambiguous pairing: {len(in_window)} distinct decoded edges in window for onset[{i}]={onset}"
                )
        else:
            first = in_window[0]
            repeat_cnt = first["_validated"].repeat_count

        candidate_dict = {k: v for k, v in first.items() if k != "_validated"}
        candidate_dict["onset_s"] = onset
        candidate_dict["repeat_count"] = repeat_cnt
        if repeat_cnt > 0:
            candidate_dict["repeated"] = True
        samples.append(_coerce_sample(candidate_dict, i))

    if ev_idx < n_events:
        raise LatencyProbeError(
            f"unbounded timing error: unmatched decoded event at {events[ev_idx]['frame_ready_s']} "
            f"exceeds max_latency_s={max_lat} after final onset {onsets[-1]}"
        )

    # Validate cross-onset pairing invariants (seq reuse, uncertainty overlap, causality) before returning
    if any(not s.dropped and s.frame_ready_s is not None for s in samples):
        analyze_latency_pairs(samples, max_latency_s=max_lat, max_uncertainty_ms=max_unc)

    return samples


def analyze_latency_pairs(
    pairs: Sequence[LatencySample | tuple[float, float | None] | list[Any] | dict[str, Any]],
    *,
    max_latency_s: float = DEFAULT_MAX_LATENCY_S,
    max_uncertainty_ms: float = DEFAULT_MAX_UNCERTAINTY_MS,
    source_path: str | None = None,
) -> LatencyReport:
    """Compute host-side p50/p95/max latency, count, drops, repeats, and reject ambiguous/unbounded pairs."""
    max_lat = _finite_float(max_latency_s, "max_latency_s")
    if max_lat <= 0.0:
        raise LatencyProbeError(f"max_latency_s must be > 0, got {max_lat}")
    max_lat_ms = _finite_ms(max_lat, "max_latency_s")
    max_unc = _finite_float(max_uncertainty_ms, "max_uncertainty_ms")
    if max_unc < 0.0:
        raise LatencyProbeError(f"max_uncertainty_ms must be >= 0, got {max_unc}")

    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, Sequence) or len(pairs) == 0:
        raise LatencyProbeError("no latency pairs provided")

    samples = [_coerce_sample(item, idx) for idx, item in enumerate(pairs)]

    for i in range(1, len(samples)):
        if samples[i].onset_s <= samples[i - 1].onset_s:
            raise LatencyProbeError(
                f"ambiguous pairing: optical onset timestamps must be strictly increasing "
                f"(pair[{i}].onset_s={samples[i].onset_s} <= pair[{i - 1}].onset_s={samples[i - 1].onset_s})"
            )

    latencies_ms: list[float] = []
    receive_to_ready_vals_ms: list[float] = []
    receive_ages_ms: list[float] = []
    preprocess_vals_ms: list[float] = []
    uncertainty_vals_ms: list[float] = []
    missing_edges = 0
    extra_dropped_frames = 0
    repeats = 0
    prev_ready_s: float | None = None
    prev_seq: int | None = None
    unmatched_missing_onsets: list[tuple[int, float, float]] = []

    for i, sample in enumerate(samples):
        extra_dropped_frames += sample.dropped_frames
        unc_s = 0.0
        if sample.uncertainty_ms is not None:
            if sample.uncertainty_ms < 0.0 or sample.uncertainty_ms > max_unc:
                raise LatencyProbeError(
                    f"unbounded timing error: pair[{i}].uncertainty_ms={sample.uncertainty_ms} "
                    f"outside [0, {max_unc}]"
                )
            unc_s = sample.uncertainty_ms / 1000.0
            uncertainty_vals_ms.append(sample.uncertainty_ms)

        if sample.preprocess_ms is not None:
            if sample.preprocess_ms < 0.0 or sample.preprocess_ms > max_lat_ms:
                raise LatencyProbeError(
                    f"unbounded timing error: pair[{i}].preprocess_ms={sample.preprocess_ms} "
                    f"outside [0, {max_lat_ms}]"
                )
            preprocess_vals_ms.append(sample.preprocess_ms)

        if sample.dropped or sample.frame_ready_s is None:
            if (
                sample.receive_s is not None
                or sample.eval_s is not None
                or sample.frame_seq is not None
                or sample.repeated
                or sample.repeat_count > 0
            ):
                raise LatencyProbeError(
                    f"pair[{i}] is dropped/missing but sets contradictory frame fields "
                    f"(receive_s/eval_s/frame_seq/repeated/repeat_count)"
                )
            missing_edges += 1
            unmatched_missing_onsets.append((i, sample.onset_s, unc_s))
            continue

        ready_s = sample.frame_ready_s
        latency_s = ready_s - sample.onset_s
        if ready_s < sample.onset_s or (unc_s > 0.0 and ready_s - unc_s < sample.onset_s):
            raise LatencyProbeError(
                f"causality violation: pair[{i}] frame_ready_s={ready_s} vs onset_s={sample.onset_s} "
                f"(uncertainty={sample.uncertainty_ms} ms)"
            )
        if ready_s + unc_s > sample.onset_s + max_lat:
            raise LatencyProbeError(
                f"unbounded timing error: pair[{i}] latency+uncertainty "
                f"{_finite_ms(latency_s + unc_s, f'pair[{i}].latency'):.2f} ms exceeds max_latency_s={max_lat} s"
            )

        if i + 1 < len(samples):
            next_unc_s = (samples[i + 1].uncertainty_ms or 0.0) / 1000.0
            if ready_s + unc_s >= samples[i + 1].onset_s - next_unc_s:
                raise LatencyProbeError(
                    f"ambiguous pairing: pair[{i}] frame_ready_s={ready_s} (+{unc_s}s) overlaps next optical onset "
                    f"pair[{i + 1}].onset_s={samples[i + 1].onset_s} (-{next_unc_s}s)"
                )

        if prev_ready_s is not None and ready_s < prev_ready_s:
            raise LatencyProbeError(
                f"ambiguous pairing: pair[{i}] frame_ready_s={ready_s} precedes previous frame_ready_s={prev_ready_s}"
            )

        for miss_idx, miss_onset, miss_unc_s in unmatched_missing_onsets:
            if (ready_s - unc_s) - (miss_onset + miss_unc_s) <= max_lat:
                raise LatencyProbeError(
                    f"ambiguous pairing: pair[{i}] frame_ready_s={ready_s} falls within max_latency_s={max_lat} s "
                    f"of earlier missing onset pair[{miss_idx}].onset_s={miss_onset}"
                )
        unmatched_missing_onsets.clear()

        if sample.receive_s is not None:
            if sample.receive_s < sample.onset_s:
                raise LatencyProbeError(
                    f"causality violation: pair[{i}] receive_s={sample.receive_s} precedes onset_s={sample.onset_s}"
                )
            if sample.receive_s > ready_s:
                raise LatencyProbeError(
                    f"causality violation: pair[{i}] receive_s={sample.receive_s} exceeds frame_ready_s={ready_s}"
                )
            receive_to_ready_vals_ms.append(_finite_ms(ready_s - sample.receive_s, f"pair[{i}].receive_to_ready"))

        if sample.eval_s is not None:
            if sample.eval_s < ready_s:
                raise LatencyProbeError(
                    f"causality violation: pair[{i}] eval_s={sample.eval_s} precedes frame_ready_s={ready_s}"
                )
            if sample.receive_s is None:
                raise LatencyProbeError(f"pair[{i}] specifies eval_s without receive_s")
            age_s = sample.eval_s - sample.receive_s
            if age_s > max_lat:
                raise LatencyProbeError(
                    f"unbounded timing error: pair[{i}] receive age {age_s} s exceeds max_latency_s={max_lat} s"
                )
            receive_ages_ms.append(_finite_ms(age_s, f"pair[{i}].receive_age"))

        if sample.frame_seq is not None:
            if prev_seq is not None:
                if sample.frame_seq < prev_seq:
                    raise LatencyProbeError(
                        f"ambiguous pairing: pair[{i}] frame_seq={sample.frame_seq} < previous frame_seq={prev_seq}"
                    )
                if sample.frame_seq == prev_seq:
                    raise LatencyProbeError(
                        f"ambiguous pairing: frame_seq={sample.frame_seq} reused across distinct optical onsets"
                    )
            prev_seq = sample.frame_seq

        if sample.repeat_count > 0:
            repeats += sample.repeat_count
        elif sample.repeated:
            repeats += 1

        latencies_ms.append(_finite_ms(latency_s, f"pair[{i}].latency"))
        prev_ready_s = ready_s

    if not latencies_ms:
        raise LatencyProbeError("no valid latency pairs (all edges missing/dropped)")

    summary = _ms_summary(latencies_ms)
    return LatencyReport(
        count=int(summary["count"]),
        total_onsets=len(samples),
        drops=missing_edges + extra_dropped_frames,
        missing_edges=missing_edges,
        repeats=repeats,
        p50_ms=float(summary["p50_ms"]),
        p95_ms=float(summary["p95_ms"]),
        max_ms=float(summary["max_ms"]),
        min_ms=float(summary["min_ms"]),
        mean_ms=float(summary["mean_ms"]),
        max_latency_s=max_lat,
        receive_to_ready_ms=_ms_summary(receive_to_ready_vals_ms) if receive_to_ready_vals_ms else None,
        receive_age_ms=_ms_summary(receive_ages_ms) if receive_ages_ms else None,
        preprocess_ms=_ms_summary(preprocess_vals_ms) if preprocess_vals_ms else None,
        uncertainty_ms=_ms_summary(uncertainty_vals_ms) if uncertainty_vals_ms else None,
        source_path=source_path,
    )


def load_and_analyze_latency_pairs(
    path: str | Path,
    *,
    max_latency_s: float | None = None,
    max_uncertainty_ms: float | None = None,
) -> LatencyReport:
    """Load latency pairs or raw onset/decoded edge lists from JSON and compute ``LatencyReport``."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise LatencyProbeError(f"latency pairs file not found: {p}")
    try:
        raw = read_json_bounded(p)
    except (OSError, ValueError) as exc:
        raise LatencyProbeError(f"failed to read latency pairs {p}: {exc}") from exc

    eff_max_lat = DEFAULT_MAX_LATENCY_S if max_latency_s is None else max_latency_s
    eff_max_unc = DEFAULT_MAX_UNCERTAINTY_MS if max_uncertainty_ms is None else max_uncertainty_ms

    if isinstance(raw, list):
        return analyze_latency_pairs(
            raw,
            max_latency_s=eff_max_lat,
            max_uncertainty_ms=eff_max_unc,
            source_path=str(p),
        )

    if isinstance(raw, dict):
        if max_latency_s is None and raw.get("max_latency_s") is not None:
            eff_max_lat = _finite_float(raw["max_latency_s"], "max_latency_s")
        if max_uncertainty_ms is None and raw.get("max_uncertainty_ms") is not None:
            eff_max_unc = _finite_float(raw["max_uncertainty_ms"], "max_uncertainty_ms")

        has_pairs = "pairs" in raw
        has_edges = "onsets_s" in raw or "decoded_ready_s" in raw
        if has_pairs and has_edges:
            raise LatencyProbeError(
                f"{p}: latency pairs JSON object cannot specify both 'pairs' and 'onsets_s'/'decoded_ready_s'"
            )
        if has_pairs:
            return analyze_latency_pairs(
                raw["pairs"],
                max_latency_s=eff_max_lat,
                max_uncertainty_ms=eff_max_unc,
                source_path=str(p),
            )
        if "onsets_s" in raw and "decoded_ready_s" in raw:
            paired = pair_onset_and_ready_edges(
                raw["onsets_s"],
                raw["decoded_ready_s"],
                max_latency_s=eff_max_lat,
                max_uncertainty_ms=eff_max_unc,
            )
            return analyze_latency_pairs(
                paired,
                max_latency_s=eff_max_lat,
                max_uncertainty_ms=eff_max_unc,
                source_path=str(p),
            )
        raise LatencyProbeError(
            "latency pairs JSON object must contain 'pairs' or both 'onsets_s' and 'decoded_ready_s'"
        )

    raise LatencyProbeError(f"latency pairs JSON must be a list or object, got {type(raw).__name__}")
