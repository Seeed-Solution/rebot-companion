"""Action-chunk ring, temporal ensemble, provenance pruning, and single final commit gate."""

from __future__ import annotations

import collections
import hashlib
import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def _elapsed_period(now_s: float, origin_s: float, period_s: float) -> int:
    """Floor elapsed control periods ``floor((now_s - origin_s) / period_s)`` using nanosecond integer math."""
    period_ns = max(1, int(round(float(period_s) * 1_000_000_000.0)))
    elapsed_ns = max(0, int(round((float(now_s) - float(origin_s)) * 1_000_000_000.0)))
    return elapsed_ns // period_ns



DETECTOR_TARGET_SAME_IOU_MIN: float = 0.5


def _box_iou_f32(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = (float(np.float32(v)) for v in a)
    bx1, by1, bx2, by2 = (float(np.float32(v)) for v in b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(np.float32(inter / union))


@dataclass(frozen=True)
class DetectorTargetIdentity:
    """Fixed-size identity of the top-1 detector target behind a cached chunk (mirrors armd).

    Uses ``track_id`` when reported; otherwise identifies by 128-bit SHA-256 label digest +
    normalized bounding box ``[x1, y1, x2, y2]`` matched via ``IoU >= 0.5`` (``frame_id`` is
    excluded so a stationary target stays identical across new frames), or ``absent``.
    """

    kind: str  # "absent" | "track_id" | "detection"
    track_id: int | None = None
    label_digest: bytes = b""
    box_norm: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    @classmethod
    def absent(cls) -> DetectorTargetIdentity:
        return cls(kind="absent")

    @classmethod
    def from_detection(
        cls,
        track_id: int | None,
        label: str,
        box_norm: Sequence[float],
    ) -> DetectorTargetIdentity:
        if track_id is not None:
            return cls(kind="track_id", track_id=int(track_id))
        digest = hashlib.sha256(str(label).encode("utf-8")).digest()[:16]
        coords = tuple(float(np.float32(min(1.0, max(0.0, float(v))))) for v in box_norm[:4])
        if len(coords) != 4:
            raise ValueError(f"box_norm must have 4 elements, got {box_norm!r}")
        return cls(
            kind="detection",
            label_digest=digest,
            box_norm=(coords[0], coords[1], coords[2], coords[3]),
        )

    def matches(self, other: DetectorTargetIdentity) -> bool:
        """Return True when ``self`` and ``other`` refer to the same target."""
        if self.kind != other.kind:
            return False
        if self.kind == "absent":
            return True
        if self.kind == "track_id":
            return self.track_id == other.track_id
        if self.kind == "detection":
            return (
                self.label_digest == other.label_digest
                and _box_iou_f32(self.box_norm, other.box_norm) >= DETECTOR_TARGET_SAME_IOU_MIN
            )
        return False


@dataclass(frozen=True)
class ChunkEmbeddingLiveContext:
    """Live embedding publisher state verified against cached chunk embedding provenance."""

    encoder_artifact_sha256: str | None = None
    preprocess_config_sha256: str | None = None
    invalidation_generation: int = 0
    now_ms: float | None = None  # When None inside commit_gate, derived from commit_gate's single `now_s * 1000.0`.


@dataclass(frozen=True)
class ChunkEmbeddingProvenance:
    """PC-side equivalent of armd's ``InferenceTicket`` for video-embedding chunk provenance."""

    encoder_artifact_sha256: str | None = None
    preprocess_config_sha256: str | None = None
    invalidation_generation: int = 0
    window_newest_deadline_ms: float | None = None
    window_oldest_deadline_ms: float | None = None

    def is_hard_mismatch(self, live: ChunkEmbeddingLiveContext) -> bool:
        if (
            self.encoder_artifact_sha256 is not None
            and live.encoder_artifact_sha256 is not None
            and self.encoder_artifact_sha256 != live.encoder_artifact_sha256
        ):
            return True
        if (
            self.preprocess_config_sha256 is not None
            and live.preprocess_config_sha256 is not None
            and self.preprocess_config_sha256 != live.preprocess_config_sha256
        ):
            return True
        return self.invalidation_generation != live.invalidation_generation

    def verify_identity_and_horizon(
        self,
        live: ChunkEmbeddingLiveContext,
        horizon_ms: float,
        *,
        fallback_now_ms: float | None = None,
    ) -> bool:
        if self.is_hard_mismatch(live):
            return False
        now_ms = live.now_ms if live.now_ms is not None else fallback_now_ms
        if now_ms is not None:
            if (
                self.window_newest_deadline_ms is not None
                and now_ms > self.window_newest_deadline_ms + float(horizon_ms)
            ):
                return False
            if (
                self.window_oldest_deadline_ms is not None
                and now_ms > self.window_oldest_deadline_ms + float(horizon_ms)
            ):
                return False
        return True


@dataclass(frozen=True)
class ChunkSource:
    """Provenance metadata for the observation behind an inferred action chunk."""

    joint_captured_at: float
    joint_base_age_ms: float = 0.0
    vision_captured_at: float | None = None
    vision_generation: int | None = None
    vision_target: DetectorTargetIdentity | None = None
    embedding_provenance: ChunkEmbeddingProvenance | None = None
    infer_seq: int = 0

    def joint_age_ms(self, now_s: float) -> float:
        return self.joint_base_age_ms + max(0.0, float(now_s) - self.joint_captured_at) * 1000.0

    def vision_age_ms(self, now_s: float) -> float | None:
        if self.vision_captured_at is None:
            return None
        return max(0.0, float(now_s) - self.vision_captured_at) * 1000.0


@dataclass(frozen=True)
class ChunkRunContext:
    """Execution-state snapshot used to clear the chunk ring on stop/E-stop, fault, lease, epoch, or mode switch."""

    mode: str  # "shadow" | "live"
    epoch_id: int
    lease_generation: int | None
    active_ok: bool


@dataclass(frozen=True)
class ChunkFreshnessLimits:
    """Freshness and provenance bounds enforced when pruning cached chunk entries."""

    now_s: float
    max_source_joint_age_ms: float
    max_source_vision_age_ms: float | None = None
    horizon_ms: float = 0.0
    vision_generation: int | None = None
    vision_target: DetectorTargetIdentity | None = None
    live_embedding_ctx: ChunkEmbeddingLiveContext | None = None


@dataclass(frozen=True)
class CommitGateParams:
    """Parameters for the single final ``commit_gate(now)`` check immediately before target submission."""

    max_fresh_joint_age_ms: float
    max_cached_joint_age_ms: float
    max_fresh_vision_age_ms: float | None = None
    max_cached_vision_age_ms: float | None = None
    horizon_ms: float = 0.0
    vision_generation: int | None = None
    vision_target: DetectorTargetIdentity | None = None
    live_embedding_ctx: ChunkEmbeddingLiveContext | None = None


@dataclass(frozen=True)
class CommitGateDecision:
    """Decision returned by ``commit_gate`` / ``commit_gate_now``."""

    submit: bool
    commit_period: int
    target: np.ndarray | None = None


class _ActionChunker:
    """Action-chunk ring, temporal ensemble, provenance pruning, and single final commit gate."""

    def __init__(
        self,
        *,
        action_dim: int,
        chunk_size: int,
        replan_every: int,
        temporal_ensemble_k: float | None,
        control_fps: float,
    ) -> None:
        self.action_dim = int(action_dim)
        self.chunk_size = int(chunk_size)
        self.replan_every = int(replan_every)
        self.temporal_ensemble_k = float(temporal_ensemble_k) if temporal_ensemble_k is not None else None
        self.control_fps = float(control_fps)
        self._lock = threading.RLock()
        self._slots: collections.deque[list[tuple[np.ndarray, ChunkSource]]] = collections.deque()
        self._front_period: int | None = None
        self._next_infer_seq: int = 1
        self._last_replan_period: int | None = None
        self._staged_period: int | None = None
        self._staged_infer_seq: int | None = None
        self._staged_target_norm: np.ndarray | None = None
        self._staged_ready: bool = False
        self._single_step_source: ChunkSource | None = None
        self._single_step_seq: int = 1
        self._last_step_sources: list[ChunkSource] = []
        self._last_run_ctx: ChunkRunContext | None = None

    def set_control_fps(self, fps: float) -> None:
        val = float(fps)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"control_fps must be a finite number > 0, got {fps!r}")
        with self._lock:
            self.control_fps = val

    def clear(self) -> None:
        with self._lock:
            self._slots.clear()
            self._front_period = None
            self._last_replan_period = None
            self._staged_period = None
            self._staged_infer_seq = None
            self._staged_target_norm = None
            self._staged_ready = False
            self._single_step_source = None
            self._last_step_sources.clear()

    def reset(self) -> None:
        with self._lock:
            self.clear()
            self._last_run_ctx = None

    def buffer_len(self) -> int:
        with self._lock:
            return len(self._slots)

    def last_step_sources(self) -> list[ChunkSource]:
        with self._lock:
            return list(self._last_step_sources)

    def sync_run_context(self, ctx: ChunkRunContext) -> bool:
        with self._lock:
            must_clear = (
                not ctx.active_ok
                or ctx.lease_generation is None
                or (
                    self._last_run_ctx is not None
                    and (
                        self._last_run_ctx.mode != ctx.mode
                        or self._last_run_ctx.epoch_id != ctx.epoch_id
                        or self._last_run_ctx.lease_generation != ctx.lease_generation
                    )
                )
            )
            self._last_run_ctx = ctx
            if must_clear:
                self.clear()
                return True
            return False

    def period_index(self, t: float) -> int:
        if not math.isfinite(t) or t <= 0.0:
            return 0
        return int(math.floor(t * self.control_fps + 1e-6))

    def _discard_front(self, count: int) -> None:
        drop_n = min(count, len(self._slots))
        for _ in range(drop_n):
            self._slots.popleft()
        if not self._slots:
            self._front_period = None
        elif self._front_period is not None:
            self._front_period += drop_n

    def _advance_to_period(self, target_period: int) -> None:
        if self._front_period is not None and target_period > self._front_period:
            self._discard_front(target_period - self._front_period)

    def prune_invalid_or_stale(self, limits: ChunkFreshnessLimits) -> bool:
        with self._lock:
            if not self._slots:
                return False
            # Pass 1: hard invalidation clears the entire ring immediately.
            for slot in self._slots:
                for _, src in slot:
                    if limits.vision_generation is not None and src.vision_generation != limits.vision_generation:
                        self.clear()
                        return True
                    if limits.vision_target is not None and (
                        src.vision_target is None or not src.vision_target.matches(limits.vision_target)
                    ):
                        self.clear()
                        return True
                    if (
                        src.embedding_provenance is not None
                        and limits.live_embedding_ctx is not None
                        and src.embedding_provenance.is_hard_mismatch(limits.live_embedding_ctx)
                    ):
                        self.clear()
                        return True

            # Pass 2: drop predictions whose source age or embedding horizon expired.
            dropped_any = False
            fallback_now_ms = limits.now_s * 1000.0
            for slot in self._slots:
                kept: list[tuple[np.ndarray, ChunkSource]] = []
                for pred, src in slot:
                    fresh = True
                    if src.joint_age_ms(limits.now_s) > limits.max_source_joint_age_ms:
                        fresh = False
                    elif limits.max_source_vision_age_ms is not None:
                        v_age = src.vision_age_ms(limits.now_s)
                        if v_age is not None and v_age > limits.max_source_vision_age_ms:
                            fresh = False
                    if fresh and src.embedding_provenance is not None and limits.live_embedding_ctx is not None:
                        if not src.embedding_provenance.verify_identity_and_horizon(
                            limits.live_embedding_ctx,
                            limits.horizon_ms,
                            fallback_now_ms=fallback_now_ms,
                        ):
                            fresh = False
                    if fresh:
                        kept.append((pred, src))
                    else:
                        dropped_any = True
                slot[:] = kept

            if not self._slots[0]:
                self.clear()
                return True
            while self._slots and not self._slots[-1]:
                self._slots.pop()
            if not self._slots:
                self.clear()
                return True
            return dropped_any

    def _push_chunk(
        self,
        chunk_2d: np.ndarray,
        chunk_start_period: int,
        source: ChunkSource,
        *,
        clear_existing: bool,
    ) -> int:
        seq = self._next_infer_seq
        self._next_infer_seq += 1
        stamped = ChunkSource(
            joint_captured_at=source.joint_captured_at,
            joint_base_age_ms=source.joint_base_age_ms,
            vision_captured_at=source.vision_captured_at,
            vision_generation=source.vision_generation,
            vision_target=source.vision_target,
            embedding_provenance=source.embedding_provenance,
            infer_seq=seq,
        )
        if clear_existing or not self._slots:
            self._slots.clear()
            self._front_period = chunk_start_period
        else:
            self._advance_to_period(chunk_start_period)
            if self._slots and self._front_period != chunk_start_period:
                self._slots.clear()
            if not self._slots:
                self._front_period = chunk_start_period
        while len(self._slots) < self.chunk_size:
            self._slots.append([])
        for offset in range(self.chunk_size):
            self._slots[offset].append((chunk_2d[offset].copy(), stamped))
        return seq

    def _collect_front_sources(self) -> list[ChunkSource]:
        if not self._slots or not self._slots[0]:
            return []
        slot = self._slots[0]
        if self.temporal_ensemble_k is not None and len(slot) > 1:
            return [src for _, src in slot]
        return [slot[-1][1]]

    def _reduce_front(self) -> tuple[np.ndarray, list[ChunkSource]]:
        if not self._slots or not self._slots[0]:
            raise RuntimeError("action chunk buffer unexpectedly empty")
        slot = self._slots[0]
        if self.temporal_ensemble_k is not None and len(slot) > 1:
            k = self.temporal_ensemble_k
            acc = np.zeros(self.action_dim, dtype=np.float64)
            w_sum = 0.0
            sources: list[ChunkSource] = []
            for age_idx, (pred, src) in enumerate(slot):
                w = math.exp(-k * float(age_idx))
                w_sum += w
                acc += w * pred.astype(np.float64)
                sources.append(src)
            out = acc / w_sum if w_sum > 0.0 else slot[-1][0].astype(np.float64)
            return out, sources
        pred, src = slot[-1]
        return pred.astype(np.float64), [src]

    def plan_step(
        self,
        sample_period: int,
        infer_fn: Any,
        *,
        source: ChunkSource,
        freshness: ChunkFreshnessLimits | None = None,
    ) -> tuple[int | None, np.ndarray]:
        """Stage the candidate normalized action for ``sample_period`` without consuming the ring slot."""
        p = max(0, int(sample_period))
        if self.chunk_size <= 1:
            new_chunk = infer_fn()
            step_norm = new_chunk[0].astype(np.float64, copy=True)
            with self._lock:
                seq = self._single_step_seq
                self._single_step_seq += 1
                stamped = ChunkSource(
                    joint_captured_at=source.joint_captured_at,
                    joint_base_age_ms=source.joint_base_age_ms,
                    vision_captured_at=source.vision_captured_at,
                    vision_generation=source.vision_generation,
                    vision_target=source.vision_target,
                    embedding_provenance=source.embedding_provenance,
                    infer_seq=seq,
                )
                self._single_step_source = stamped
                self._last_step_sources = [stamped]
                self._staged_period = p
                self._staged_infer_seq = seq
                self._staged_target_norm = step_norm
                self._staged_ready = True
                return seq, step_norm

        with self._lock:
            if freshness is not None:
                self.prune_invalid_or_stale(freshness)
            front_after = self._front_period
            remaining = len(self._slots)
            if front_after is not None and p > front_after:
                drop_n = min(p - front_after, remaining)
                remaining -= drop_n
                front_after = None if remaining == 0 else front_after + drop_n
            need_replan = (
                remaining == 0
                or front_after != p
                or self._last_replan_period is None
                or p < self._last_replan_period
                or (p - self._last_replan_period) >= self.replan_every
            )

        # Run inference outside lock so stop/ring-clear callers never block on slow inference.
        new_chunk = infer_fn() if need_replan else None

        with self._lock:
            if freshness is not None:
                self.prune_invalid_or_stale(freshness)
            self._advance_to_period(p)
            fresh_seq: int | None = None
            if new_chunk is not None:
                fresh_seq = self._push_chunk(
                    new_chunk,
                    p,
                    source,
                    clear_existing=(self.temporal_ensemble_k is None),
                )
                self._last_replan_period = p
            elif not self._slots or self._front_period != p:
                # Ring was cleared concurrently while inference wasn't run; do not stage.
                self._staged_ready = False
                self._staged_period = None
                self._staged_infer_seq = None
                self._staged_target_norm = None
                return None, np.zeros(self.action_dim, dtype=np.float64)

            step_norm, sources = self._reduce_front()
            self._last_step_sources = sources
            self._staged_period = p
            self._staged_infer_seq = fresh_seq
            self._staged_target_norm = step_norm
            self._staged_ready = True
            return fresh_seq, step_norm

    def commit_gate(
        self,
        now_s: float,
        interval_origin_s: float,
        period_s: float,
        last_committed_period: int | None,
        params: CommitGateParams,
        denorm_fn: Any,
    ) -> CommitGateDecision:
        """Single final commit gate right before submission using one monotonic clock reading ``now_s``."""
        with self._lock:
            commit_period = _elapsed_period(now_s, interval_origin_s, period_s)

            if self.chunk_size <= 1:
                if (
                    not self._staged_ready
                    or self._single_step_source is None
                    or self._staged_target_norm is None
                ):
                    self._staged_ready = False
                    return CommitGateDecision(submit=False, commit_period=commit_period)
                src = self._single_step_source
                now_ms = now_s * 1000.0
                if params.vision_generation is not None and src.vision_generation != params.vision_generation:
                    self.clear()
                    return CommitGateDecision(submit=False, commit_period=commit_period)
                if src.embedding_provenance is not None and params.live_embedding_ctx is not None:
                    if not src.embedding_provenance.verify_identity_and_horizon(
                        params.live_embedding_ctx,
                        0.0,
                        fallback_now_ms=now_ms,
                    ):
                        self.clear()
                        return CommitGateDecision(submit=False, commit_period=commit_period)
                step_norm = self._staged_target_norm
                self._staged_ready = False
                self._staged_period = None
                self._staged_infer_seq = None
                self._staged_target_norm = None
                self._single_step_source = None
                target = denorm_fn(step_norm)
                return CommitGateDecision(submit=True, commit_period=commit_period, target=target)

            # (a) Select the slot for commit_period; skip if already committed/passed or missing.
            if last_committed_period is not None and commit_period <= last_committed_period:
                self._staged_ready = False
                return CommitGateDecision(submit=False, commit_period=commit_period)
            if not self._slots or self._front_period is None:
                self._staged_ready = False
                return CommitGateDecision(submit=False, commit_period=commit_period)
            if commit_period < self._front_period:
                self._staged_ready = False
                return CommitGateDecision(submit=False, commit_period=commit_period)
            offset = commit_period - self._front_period
            if offset >= len(self._slots):
                self.clear()
                return CommitGateDecision(submit=False, commit_period=commit_period)
            if offset > 0:
                self._discard_front(offset)
                self._staged_ready = False

            # (b) & (c) Enforce source freshness and provenance on every contributing source at `now_s`.
            sources = self._collect_front_sources()
            self._last_step_sources = list(sources)
            if not sources:
                self.clear()
                return CommitGateDecision(submit=False, commit_period=commit_period)

            fresh_seq = self._staged_infer_seq
            now_ms = now_s * 1000.0
            for src in sources:
                if params.vision_generation is not None and src.vision_generation != params.vision_generation:
                    self.clear()
                    return CommitGateDecision(submit=False, commit_period=commit_period)
                if params.vision_target is not None and (
                    src.vision_target is None or not src.vision_target.matches(params.vision_target)
                ):
                    self.clear()
                    return CommitGateDecision(submit=False, commit_period=commit_period)
                is_fresh = fresh_seq is not None and src.infer_seq == fresh_seq
                joint_limit = params.max_fresh_joint_age_ms if is_fresh else params.max_cached_joint_age_ms
                if src.joint_age_ms(now_s) > joint_limit:
                    self.clear()
                    return CommitGateDecision(submit=False, commit_period=commit_period)
                vision_limit = params.max_fresh_vision_age_ms if is_fresh else params.max_cached_vision_age_ms
                if vision_limit is not None:
                    v_age = src.vision_age_ms(now_s)
                    if v_age is not None and v_age > vision_limit:
                        self.clear()
                        return CommitGateDecision(submit=False, commit_period=commit_period)
                if src.embedding_provenance is not None and params.live_embedding_ctx is not None:
                    ticket_horizon = 0.0 if is_fresh else params.horizon_ms
                    if not src.embedding_provenance.verify_identity_and_horizon(
                        params.live_embedding_ctx,
                        ticket_horizon,
                        fallback_now_ms=now_ms,
                    ):
                        self.clear()
                        return CommitGateDecision(submit=False, commit_period=commit_period)

            if self._staged_ready and self._staged_period == commit_period and self._staged_target_norm is not None:
                step_norm = self._staged_target_norm
                self._discard_front(1)
            else:
                step_norm, used_sources = self._reduce_front()
                self._last_step_sources = used_sources
                self._discard_front(1)

            self._staged_ready = False
            self._staged_period = None
            self._staged_infer_seq = None
            self._staged_target_norm = None
            target = denorm_fn(step_norm)
            return CommitGateDecision(submit=True, commit_period=commit_period, target=target)

    def step(
        self,
        t: float,
        infer_fn: Any,
        *,
        source: ChunkSource | None = None,
        freshness: ChunkFreshnessLimits | None = None,
    ) -> np.ndarray:
        """Direct single-call step (used by ``Policy.select``): plan and consume ``period_index(t)``."""
        p = self.period_index(t)
        src = source if source is not None else ChunkSource(joint_captured_at=time.monotonic())
        with self._lock:
            if freshness is not None:
                self.prune_invalid_or_stale(freshness)
            front_after = self._front_period
            remaining = len(self._slots)
            if front_after is not None and p > front_after:
                drop_n = min(p - front_after, remaining)
                remaining -= drop_n
                front_after = None if remaining == 0 else front_after + drop_n
            need_replan = (
                remaining == 0
                or front_after != p
                or self._last_replan_period is None
                or p < self._last_replan_period
                or (p - self._last_replan_period) >= self.replan_every
            )
            if need_replan:
                new_chunk = infer_fn()
                self._advance_to_period(p)
                self._push_chunk(
                    new_chunk,
                    p,
                    src,
                    clear_existing=(self.temporal_ensemble_k is None),
                )
                self._last_replan_period = p
            else:
                self._advance_to_period(p)
            step_norm, sources = self._reduce_front()
            self._last_step_sources = sources
            # Note: do NOT pop if called repeatedly at same period? Wait: direct select() advances t each call;
            # popping matches armd's step_infer_with_source and keeps chunk_buffer_len() accurate!
            self._discard_front(1)
            return step_norm

