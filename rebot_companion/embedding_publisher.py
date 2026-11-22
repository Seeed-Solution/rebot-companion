"""Frozen visual encoder publisher for ``video_embedding`` (``embedding_v1``) policies.

Provides deterministic RGB preprocessing from ``preprocess.json``, SHA-256 artifact
digest pinning (``encoder_artifact_sha256``, ``preprocess_config_sha256``), HTTP push
delivery to ``armd`` (``POST /api/v1/vision/clock-handshake`` + ``POST /api/v1/vision/embedding``),
and a thread-safe ``T``-frame ring buffer with bilateral staleness/window checks for
in-process PC ``sim`` / ``shadow`` evaluation via ``rebot-policy``.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .onnx_policy import MAX_EMBEDDING_STALENESS_MS, MAX_EMBEDDING_WINDOW_SPAN_MS

DEFAULT_MAX_FUTURE_SKEW_MS = 25.0


class EmbeddingError(RuntimeError):
    """Base error for frozen embedding encoding, transport, or window assembly."""


class EmbeddingHttpError(EmbeddingError):
    """HTTP transport error carrying status code and structured server error code."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class EmbeddingConfigError(EmbeddingError, ValueError):
    """Raised when encoder/preprocess configuration or manifest bindings are invalid."""


class EmbeddingDigestMismatchError(EmbeddingError, ValueError):
    """Raised when loaded encoder or preprocess SHA-256 digests mismatch expected values."""


class EmbeddingStaleError(EmbeddingError):
    """Raised when embeddings fail bilateral freshness or timestamp ordering checks."""


class EmbeddingWindowError(EmbeddingError):
    """Raised when the ``T``-frame embedding ring buffer is incomplete or exceeds ``max_window_span_ms``."""


@dataclass(frozen=True)
class PreprocessConfig:
    """Validated deterministic RGB preprocessing configuration loaded from ``preprocess.json``."""

    height: int
    width: int
    layout: str = "NCHW"
    scale: float = 1.0 / 255.0
    mean: tuple[float, ...] = (0.0, 0.0, 0.0)
    std: tuple[float, ...] = (1.0, 1.0, 1.0)
    color_order: str = "RGB"
    resize_method: str = "bilinear"
    temporal_frames: int = 1


@dataclass(frozen=True)
class TimedEmbedding:
    """Immutable single embedding frame stamped with monotonic capture time and frame id."""

    frame_id: int
    captured_at_ms: float
    embedding: np.ndarray
    window_start_ms: float | None = None
    window_end_ms: float | None = None


def _require_pos_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise EmbeddingConfigError(f"{label} must be a positive integer (>= 1), got {val!r}")
    return int(val)


def _require_nonneg_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise EmbeddingConfigError(f"{label} must be a non-negative integer (>= 0), got {val!r}")
    return int(val)


def _require_pos_finite(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise EmbeddingConfigError(f"{label} must be a finite number > 0, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise EmbeddingConfigError(f"{label} must be a finite number > 0, got {val!r}")
    return fval


def _parse_hw(data: dict[str, Any]) -> tuple[int, int]:
    if "height" in data or "width" in data:
        if "height" not in data or "width" not in data:
            raise EmbeddingConfigError("preprocess.json must declare both 'height' and 'width'")
        return _require_pos_int(data["height"], "height"), _require_pos_int(data["width"], "width")

    for key in ("input_size", "size", "image_size"):
        if key not in data or data[key] is None:
            continue
        raw = data[key]
        if isinstance(raw, dict):
            return _require_pos_int(raw.get("height"), f"{key}.height"), _require_pos_int(
                raw.get("width"), f"{key}.width"
            )
        if isinstance(raw, (list, tuple)):
            if len(raw) == 2:
                return _require_pos_int(raw[0], f"{key}[0]"), _require_pos_int(raw[1], f"{key}[1]")
            if len(raw) == 3:
                return _require_pos_int(raw[1], f"{key}[1]"), _require_pos_int(raw[2], f"{key}[2]")
            if len(raw) == 4:
                layout_hint = str(data.get("layout", "NCHW")).upper()
                if layout_hint == "NHWC":
                    return _require_pos_int(raw[1], f"{key}[1]"), _require_pos_int(raw[2], f"{key}[2]")
                return _require_pos_int(raw[2], f"{key}[2]"), _require_pos_int(raw[3], f"{key}[3]")
        raise EmbeddingConfigError(f"Unsupported {key} format in preprocess.json: {raw!r}")

    raise EmbeddingConfigError("preprocess.json must declare 'height'/'width' or 'input_size'/'size'")


def parse_preprocess_config(data: dict[str, Any]) -> PreprocessConfig:
    """Parse and validate a ``preprocess.json`` dictionary."""
    if not isinstance(data, dict):
        raise EmbeddingConfigError(f"preprocess.json must be a JSON object, got {type(data).__name__}")

    height, width = _parse_hw(data)

    layout_raw = data.get("layout", "NCHW")
    if not isinstance(layout_raw, str) or layout_raw.upper() not in ("NCHW", "NHWC"):
        raise EmbeddingConfigError(f"preprocess.json layout must be 'NCHW' or 'NHWC', got {layout_raw!r}")
    layout = layout_raw.upper()

    scale = _require_pos_finite(data.get("scale", 1.0 / 255.0), "scale")

    raw_mean = data.get("mean", [0.0, 0.0, 0.0])
    raw_std = data.get("std", [1.0, 1.0, 1.0])
    if not isinstance(raw_mean, (list, tuple, np.ndarray)) or not isinstance(raw_std, (list, tuple, np.ndarray)):
        raise EmbeddingConfigError("preprocess.json mean and std must be sequences")
    arr_mean = np.asarray(raw_mean, dtype=np.float32).reshape(-1)
    arr_std = np.asarray(raw_std, dtype=np.float32).reshape(-1)
    if arr_mean.shape[0] not in (1, 3):
        raise EmbeddingConfigError(f"preprocess.json mean length ({arr_mean.shape[0]}) must be 1 or 3")
    if arr_std.shape[0] not in (1, 3):
        raise EmbeddingConfigError(f"preprocess.json std length ({arr_std.shape[0]}) must be 1 or 3")
    if arr_mean.shape[0] != arr_std.shape[0]:
        raise EmbeddingConfigError(
            f"preprocess.json mean ({arr_mean.shape[0]}) and std ({arr_std.shape[0]}) lengths must match"
        )
    if not np.all(np.isfinite(arr_mean)) or not np.all(np.isfinite(arr_std)):
        raise EmbeddingConfigError("preprocess.json mean and std values must be finite")
    if np.any(arr_std <= 0.0):
        raise EmbeddingConfigError("preprocess.json std values must be strictly positive (> 0)")

    color_raw = str(data.get("color_order", data.get("channel_order", "RGB"))).upper()
    if color_raw not in ("RGB", "BGR"):
        raise EmbeddingConfigError(f"preprocess.json color_order must be 'RGB' or 'BGR', got {color_raw!r}")

    interp_raw = str(data.get("resize_method", data.get("interpolation", "bilinear"))).lower()
    if interp_raw not in ("bilinear", "nearest"):
        raise EmbeddingConfigError(
            f"preprocess.json resize_method must be 'bilinear' or 'nearest', got {interp_raw!r}"
        )

    temporal_frames = _require_pos_int(data.get("temporal_frames", data.get("clip_len", 1)), "temporal_frames")

    return PreprocessConfig(
        height=height,
        width=width,
        layout=layout,
        scale=scale,
        mean=tuple(float(v) for v in arr_mean.tolist()),
        std=tuple(float(v) for v in arr_std.tolist()),
        color_order=color_raw,
        resize_method=interp_raw,
        temporal_frames=temporal_frames,
    )


def load_preprocess_config(path: str | Path) -> tuple[PreprocessConfig, str]:
    """Load ``preprocess.json`` from disk and return ``(PreprocessConfig, sha256_hex)``."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"preprocess.json not found: {p}")
    raw_bytes = p.read_bytes()
    if not raw_bytes:
        raise EmbeddingConfigError(f"preprocess.json is empty: {p}")
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EmbeddingConfigError(f"Invalid JSON in {p}: {exc}") from exc
    return parse_preprocess_config(parsed), sha256_hex


def _resize_hwc_float32(img: np.ndarray, target_h: int, target_w: int, method: str) -> np.ndarray:
    h_in, w_in, _ = img.shape
    if h_in == target_h and w_in == target_w:
        return img

    if method == "nearest":
        if target_h == 1 or h_in == 1:
            yi = np.zeros((target_h,), dtype=np.intp)
        else:
            yi = np.clip(
                np.floor((np.arange(target_h, dtype=np.float32) + 0.5) * (h_in / float(target_h))).astype(np.intp),
                0,
                h_in - 1,
            )
        if target_w == 1 or w_in == 1:
            xi = np.zeros((target_w,), dtype=np.intp)
        else:
            xi = np.clip(
                np.floor((np.arange(target_w, dtype=np.float32) + 0.5) * (w_in / float(target_w))).astype(np.intp),
                0,
                w_in - 1,
            )
        return np.ascontiguousarray(img[yi[:, None], xi[None, :], :], dtype=np.float32)

    if target_h == 1 or h_in == 1:
        y = np.zeros((target_h,), dtype=np.float32)
    else:
        y = np.clip((np.arange(target_h, dtype=np.float32) + 0.5) * (h_in / float(target_h)) - 0.5, 0.0, h_in - 1.0)
    if target_w == 1 or w_in == 1:
        x = np.zeros((target_w,), dtype=np.float32)
    else:
        x = np.clip((np.arange(target_w, dtype=np.float32) + 0.5) * (w_in / float(target_w)) - 0.5, 0.0, w_in - 1.0)

    y0 = np.floor(y).astype(np.intp)
    y1 = np.minimum(y0 + 1, h_in - 1)
    wy = (y - y0).astype(np.float32)[:, None, None]

    x0 = np.floor(x).astype(np.intp)
    x1 = np.minimum(x0 + 1, w_in - 1)
    wx = (x - x0).astype(np.float32)[None, :, None]

    top = (1.0 - wx) * img[y0[:, None], x0[None, :], :] + wx * img[y0[:, None], x1[None, :], :]
    bot = (1.0 - wx) * img[y1[:, None], x0[None, :], :] + wx * img[y1[:, None], x1[None, :], :]
    return np.ascontiguousarray((1.0 - wy) * top + wy * bot, dtype=np.float32)


def _extract_rgb_hwc(frame: Any) -> np.ndarray:
    raw = getattr(frame, "frame", frame)
    if isinstance(raw, np.ndarray):
        arr = raw
    elif hasattr(raw, "to_ndarray") and callable(raw.to_ndarray):
        arr = raw.to_ndarray(format="rgb24")
    else:
        arr = np.asarray(raw)

    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise EmbeddingConfigError(f"Expected RGB/RGBA frame shape (H, W, 3|4), got {arr.shape}")
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    return arr


def preprocess_rgb_frame(frame: Any, config: PreprocessConfig) -> np.ndarray:
    """Deterministically resize and normalize an RGB frame according to ``config``.

    Returns a contiguous ``float32`` tensor with batch=1 in ``NCHW`` or ``NHWC`` layout.
    """
    arr = _extract_rgb_hwc(frame)
    scale = config.scale if np.issubdtype(arr.dtype, np.integer) else 1.0
    arr_f = np.ascontiguousarray(arr, dtype=np.float32) * np.float32(scale)
    if not np.all(np.isfinite(arr_f)):
        raise EmbeddingConfigError("Input frame contains non-finite values")

    if config.color_order == "BGR":
        arr_f = arr_f[..., ::-1]

    resized = _resize_hwc_float32(arr_f, config.height, config.width, config.resize_method)

    mean = np.asarray(config.mean, dtype=np.float32).reshape((1, 1, -1))
    std = np.asarray(config.std, dtype=np.float32).reshape((1, 1, -1))
    normed = (resized - mean) / std

    if config.layout == "NCHW":
        out = np.transpose(normed, (2, 0, 1))[np.newaxis, ...]
    else:
        out = normed[np.newaxis, ...]
    return np.ascontiguousarray(out, dtype=np.float32)


def assemble_embedding_input(
    state_norm: np.ndarray | Sequence[float],
    embeddings: np.ndarray | Sequence[np.ndarray | Sequence[float]],
    *,
    embedding_dim: int,
    history_len: int,
    embedding_norm: dict[str, Any] | None = None,
) -> np.ndarray:
    """Assemble ``[state_norm, emb_0, ..., emb_{T-1}]`` as a 1D contiguous ``float32`` vector."""
    state_arr = np.asarray(state_norm, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(state_arr)):
        raise ValueError("state_norm contains non-finite values")

    emb_arr = np.asarray(embeddings, dtype=np.float32)
    expected_total = int(history_len) * int(embedding_dim)
    if emb_arr.size != expected_total:
        raise ValueError(
            f"Embedding size ({emb_arr.size}) does not match history_len * embedding_dim ({expected_total})"
        )
    if not np.all(np.isfinite(emb_arr)):
        raise ValueError("Embedding vector contains non-finite values")

    emb_2d = emb_arr.reshape((int(history_len), int(embedding_dim)))
    if embedding_norm is not None:
        mean = np.asarray(embedding_norm["mean"], dtype=np.float32).reshape((1, int(embedding_dim)))
        std = np.asarray(embedding_norm["std"], dtype=np.float32).reshape((1, int(embedding_dim)))
        emb_2d = (emb_2d - mean) / std
    return np.ascontiguousarray(np.concatenate([state_arr, emb_2d.reshape(-1)], axis=0), dtype=np.float32)


class EmbeddingRingBuffer:
    """Thread-safe ``T``-frame ring buffer with bilateral staleness and window-span enforcement."""

    def __init__(
        self,
        embedding_dim: int,
        history_len: int,
        *,
        max_staleness_ms: float = MAX_EMBEDDING_STALENESS_MS,
        max_window_span_ms: float = MAX_EMBEDDING_WINDOW_SPAN_MS,
        max_future_skew_ms: float = DEFAULT_MAX_FUTURE_SKEW_MS,
    ) -> None:
        self.embedding_dim = _require_pos_int(embedding_dim, "embedding_dim")
        self.history_len = _require_pos_int(history_len, "history_len")
        self.max_staleness_ms = _require_pos_finite(max_staleness_ms, "max_staleness_ms")
        if self.max_staleness_ms > MAX_EMBEDDING_STALENESS_MS:
            raise EmbeddingConfigError(
                f"max_staleness_ms ({self.max_staleness_ms}) exceeds limit {MAX_EMBEDDING_STALENESS_MS:g}"
            )
        self.max_window_span_ms = _require_pos_finite(max_window_span_ms, "max_window_span_ms")
        if self.max_window_span_ms > MAX_EMBEDDING_WINDOW_SPAN_MS:
            raise EmbeddingConfigError(
                f"max_window_span_ms ({self.max_window_span_ms}) exceeds limit {MAX_EMBEDDING_WINDOW_SPAN_MS:g}"
            )
        if isinstance(max_future_skew_ms, bool) or not isinstance(max_future_skew_ms, (int, float)):
            raise EmbeddingConfigError(f"max_future_skew_ms must be numeric, got {max_future_skew_ms!r}")
        self.max_future_skew_ms = float(max_future_skew_ms)
        if not math.isfinite(self.max_future_skew_ms) or self.max_future_skew_ms < 0.0:
            raise EmbeddingConfigError(f"max_future_skew_ms must be finite >= 0, got {max_future_skew_ms!r}")

        self._lock = threading.RLock()
        self._buf: collections.deque[TimedEmbedding] = collections.deque(maxlen=self.history_len)
        self._last_frame_id = 0
        self._last_captured_at_ms = -math.inf

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()

    def _validate_candidate(
        self,
        embedding: np.ndarray | Sequence[float],
        *,
        frame_id: int | None,
        captured_at_ms: float | None,
        now_ms: float | None,
        window_start_ms: float | None,
        window_end_ms: float | None,
    ) -> TimedEmbedding:
        vec = np.array(embedding, dtype=np.float32, copy=True)
        if vec.ndim == 2 and vec.shape[0] == 1:
            vec = vec.reshape(-1)
        if vec.ndim != 1 or vec.shape[0] != self.embedding_dim:
            raise EmbeddingConfigError(
                f"Expected 1D embedding of length {self.embedding_dim}, got shape {vec.shape}"
            )
        if not np.all(np.isfinite(vec)):
            raise EmbeddingConfigError("Embedding contains non-finite values")
        vec.setflags(write=False)

        now = time.monotonic() * 1000.0 if now_ms is None else float(now_ms)
        if not math.isfinite(now) or now < 0.0:
            raise EmbeddingConfigError(f"now_ms must be finite >= 0, got {now_ms!r}")

        cap_ms = now if captured_at_ms is None else float(captured_at_ms)
        if not math.isfinite(cap_ms) or cap_ms < 0.0:
            raise EmbeddingConfigError(f"captured_at_ms must be finite >= 0, got {captured_at_ms!r}")

        if cap_ms > now + self.max_future_skew_ms:
            raise EmbeddingStaleError(
                f"Embedding captured_at_ms is {cap_ms - now:.1f} ms in the future "
                f"(> tolerance {self.max_future_skew_ms:g} ms)"
            )
        if now - cap_ms > self.max_staleness_ms:
            raise EmbeddingStaleError(
                f"Embedding capture age {now - cap_ms:.1f} ms exceeds max_staleness_ms {self.max_staleness_ms:g}"
            )

        if frame_id is None:
            fid = self._last_frame_id + 1
        else:
            fid = _require_pos_int(frame_id, "frame_id")
            if fid <= self._last_frame_id:
                raise EmbeddingStaleError(
                    f"Non-monotonic frame_id {fid} <= last frame_id {self._last_frame_id}"
                )
        if cap_ms < self._last_captured_at_ms:
            raise EmbeddingStaleError(
                f"Non-monotonic captured_at_ms {cap_ms:.2f} < previous {self._last_captured_at_ms:.2f}"
            )

        w_start = cap_ms if window_start_ms is None else float(window_start_ms)
        w_end = cap_ms if window_end_ms is None else float(window_end_ms)
        if not math.isfinite(w_start) or not math.isfinite(w_end) or w_start < 0.0 or w_end < w_start:
            raise EmbeddingConfigError(f"Invalid clip bounds ({w_start}, {w_end})")
        if w_start > now + self.max_future_skew_ms or w_end > now + self.max_future_skew_ms:
            future_ms = max(w_start - now, w_end - now)
            raise EmbeddingStaleError(
                f"Clip bounds ({w_start:.1f}, {w_end:.1f}) are {future_ms:.1f} ms in the future "
                f"(> tolerance {self.max_future_skew_ms:g} ms)"
            )
        if now - w_start > self.max_window_span_ms or w_end - w_start > self.max_window_span_ms:
            raise EmbeddingWindowError(
                f"Clip span ({w_end - w_start:.1f} ms) or oldest age ({now - w_start:.1f} ms) "
                f"exceeds max_window_span_ms {self.max_window_span_ms:g}"
            )

        return TimedEmbedding(
            frame_id=fid,
            captured_at_ms=cap_ms,
            embedding=vec,
            window_start_ms=w_start,
            window_end_ms=w_end,
        )

    def validate_push(
        self,
        embedding: np.ndarray | Sequence[float],
        *,
        frame_id: int | None = None,
        captured_at_ms: float | None = None,
        now_ms: float | None = None,
        window_start_ms: float | None = None,
        window_end_ms: float | None = None,
    ) -> TimedEmbedding:
        """Validate a push candidate without mutating buffer state."""
        with self._lock:
            return self._validate_candidate(
                embedding,
                frame_id=frame_id,
                captured_at_ms=captured_at_ms,
                now_ms=now_ms,
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
            )

    def push(
        self,
        embedding: np.ndarray | Sequence[float],
        *,
        frame_id: int | None = None,
        captured_at_ms: float | None = None,
        now_ms: float | None = None,
        window_start_ms: float | None = None,
        window_end_ms: float | None = None,
    ) -> TimedEmbedding:
        """Validate and append a single ``D``-dim embedding to the ring buffer atomically."""
        with self._lock:
            entry = self._validate_candidate(
                embedding,
                frame_id=frame_id,
                captured_at_ms=captured_at_ms,
                now_ms=now_ms,
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
            )
            self._buf.append(entry)
            self._last_frame_id = entry.frame_id
            self._last_captured_at_ms = entry.captured_at_ms
            return entry

    def assemble(
        self,
        *,
        now_ms: float | None = None,
        state_captured_at_ms: float | None = None,
        max_staleness_ms: float | None = None,
        max_window_span_ms: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return concatenated ``[emb_0, ..., emb_{T-1}]`` (shape ``(T * D,)``) and timing metadata.

        Performs bilateral staleness checks (newest embedding age vs ``now_ms``, future-skew guard,
        optional ``|state_captured_at_ms - newest_ms| <= eff_staleness``) and window-span /
        oldest-frame age checks (both ``newest_ms - oldest_ms`` and ``now_ms - oldest_ms <= eff_span``).
        """
        now = time.monotonic() * 1000.0 if now_ms is None else float(now_ms)
        if not math.isfinite(now) or now < 0.0:
            raise EmbeddingConfigError(f"now_ms must be finite >= 0, got {now_ms!r}")

        eff_staleness = self.max_staleness_ms
        if max_staleness_ms is not None:
            eff_staleness = min(eff_staleness, _require_pos_finite(max_staleness_ms, "max_staleness_ms"))
        eff_span = self.max_window_span_ms
        if max_window_span_ms is not None:
            eff_span = min(eff_span, _require_pos_finite(max_window_span_ms, "max_window_span_ms"))

        with self._lock:
            if len(self._buf) < self.history_len:
                raise EmbeddingWindowError(
                    f"Embedding ring buffer incomplete: {len(self._buf)}/{self.history_len} frames"
                )
            entries = list(self._buf)

        oldest_ms = min(e.window_start_ms if e.window_start_ms is not None else e.captured_at_ms for e in entries)
        newest_ms = max(e.window_end_ms if e.window_end_ms is not None else e.captured_at_ms for e in entries)
        newest_clip_oldest_ms = float(
            entries[-1].window_start_ms if entries[-1].window_start_ms is not None else entries[-1].captured_at_ms
        )

        age_ms = now - newest_ms
        if age_ms > eff_staleness:
            raise EmbeddingStaleError(
                f"Newest embedding age {age_ms:.1f} ms exceeds max_staleness_ms {eff_staleness:g}"
            )
        if -age_ms > self.max_future_skew_ms:
            raise EmbeddingStaleError(
                f"Newest embedding timestamp is {-age_ms:.1f} ms in the future "
                f"(> tolerance {self.max_future_skew_ms:g} ms)"
            )
        if state_captured_at_ms is not None:
            state_ms = float(state_captured_at_ms)
            if not math.isfinite(state_ms) or state_ms < 0.0:
                raise EmbeddingConfigError(
                    f"state_captured_at_ms must be finite >= 0, got {state_captured_at_ms!r}"
                )
            skew_ms = abs(state_ms - newest_ms)
            if skew_ms > eff_staleness:
                raise EmbeddingStaleError(
                    f"State-to-embedding bilateral skew {skew_ms:.1f} ms exceeds max_staleness_ms {eff_staleness:g}"
                )

        span_ms = newest_ms - oldest_ms
        oldest_age_ms = now - oldest_ms
        if span_ms > eff_span:
            raise EmbeddingWindowError(
                f"Embedding window span {span_ms:.1f} ms exceeds max_window_span_ms {eff_span:g}"
            )
        if oldest_age_ms > eff_span:
            raise EmbeddingWindowError(
                f"Oldest embedding age {oldest_age_ms:.1f} ms exceeds max_window_span_ms {eff_span:g}"
            )

        concat = np.ascontiguousarray(np.concatenate([e.embedding for e in entries], axis=0), dtype=np.float32)
        meta = {
            "frame_ids": [e.frame_id for e in entries],
            "oldest_ms": oldest_ms,
            "newest_ms": newest_ms,
            "newest_clip_oldest_ms": newest_clip_oldest_ms,
            "age_ms": age_ms,
            "oldest_age_ms": oldest_age_ms,
            "span_ms": span_ms,
        }
        return concat, meta

    def assemble_with_state(
        self,
        state_norm: np.ndarray | Sequence[float],
        *,
        embedding_norm: dict[str, Any] | None = None,
        now_ms: float | None = None,
        state_captured_at_ms: float | None = None,
        max_staleness_ms: float | None = None,
        max_window_span_ms: float | None = None,
    ) -> np.ndarray:
        """Assemble ``[state_norm, emb_0, ..., emb_{T-1}]`` after validating bilateral freshness/window."""
        emb_flat, _ = self.assemble(
            now_ms=now_ms,
            state_captured_at_ms=state_captured_at_ms,
            max_staleness_ms=max_staleness_ms,
            max_window_span_ms=max_window_span_ms,
        )
        return assemble_embedding_input(
            state_norm,
            emb_flat,
            embedding_dim=self.embedding_dim,
            history_len=self.history_len,
            embedding_norm=embedding_norm,
        )


class EmbeddingPublisher:
    """Frozen visual encoder runtime supporting HTTP push to ``armd`` and in-process ring-buffer feed."""

    def __init__(
        self,
        *,
        encoder_path: str | Path | None = None,
        encoder_bytes: bytes | bytearray | memoryview | None = None,
        encoder_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        allow_test_encoder_http: bool = False,
        preprocess_path: str | Path | None = None,
        preprocess_config: dict[str, Any] | PreprocessConfig | None = None,
        embedding_dim: int | None = None,
        history_len: int = 1,
        max_staleness_ms: float = MAX_EMBEDDING_STALENESS_MS,
        max_window_span_ms: float = MAX_EMBEDDING_WINDOW_SPAN_MS,
        max_future_skew_ms: float = DEFAULT_MAX_FUTURE_SKEW_MS,
        expected_encoder_sha256: str | None = None,
        expected_preprocess_sha256: str | None = None,
        client: Any = None,
        armd_url: str | None = None,
        transport: Any = None,
        producer_epoch: int | None = None,
        producer_uncertainty_ms: int = 1,
        handshake_ttl_margin_ms: float = 500.0,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        if (encoder_path is not None or encoder_bytes is not None) and encoder_fn is not None:
            raise EmbeddingConfigError(
                "CANNOT_MIX_ENCODER_PATH_AND_FN: pass either encoder_path/encoder_bytes or encoder_fn, not both"
            )
        if encoder_path is not None and encoder_bytes is not None:
            raise EmbeddingConfigError("Pass either encoder_path or encoder_bytes, not both")

        if preprocess_path is not None and preprocess_config is not None:
            raise EmbeddingConfigError("Pass either preprocess_path or preprocess_config, not both")
        if preprocess_path is not None:
            self.preprocess_config, self.preprocess_config_sha256 = load_preprocess_config(preprocess_path)
        elif isinstance(preprocess_config, PreprocessConfig):
            self.preprocess_config = preprocess_config
            canonical = json.dumps(
                {
                    "height": preprocess_config.height,
                    "width": preprocess_config.width,
                    "layout": preprocess_config.layout,
                    "scale": preprocess_config.scale,
                    "mean": list(preprocess_config.mean),
                    "std": list(preprocess_config.std),
                    "color_order": preprocess_config.color_order,
                    "resize_method": preprocess_config.resize_method,
                    "temporal_frames": preprocess_config.temporal_frames,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            self.preprocess_config_sha256 = hashlib.sha256(canonical).hexdigest()
        elif isinstance(preprocess_config, dict):
            self.preprocess_config = parse_preprocess_config(preprocess_config)
            canonical = json.dumps(preprocess_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
            self.preprocess_config_sha256 = hashlib.sha256(canonical).hexdigest()
        else:
            raise EmbeddingConfigError("preprocess_path or preprocess_config is required")

        self._session = None
        self._enc_in_name = ""
        self._enc_out_name = ""
        self._encoder_fn = encoder_fn
        self._allow_test_encoder_http = bool(allow_test_encoder_http)
        self._has_live_armd_url = armd_url is not None
        inferred_dim: int | None = None

        if encoder_fn is not None:
            if armd_url is not None or self._is_live_armd_client(client):
                raise EmbeddingConfigError(
                    "ENCODER_FN_HTTP_FORBIDDEN: callable encoder_fn cannot push embeddings to a real armd URL/client"
                )
            if client is not None and not self._allow_test_encoder_http:
                raise EmbeddingConfigError(
                    "ENCODER_FN_HTTP_FORBIDDEN: callable encoder_fn cannot push embeddings over HTTP to armd"
                )
            # Never stamp an approved file's encoder_artifact_sha256 onto test callback output.
            self.encoder_artifact_sha256 = hashlib.sha256(
                f"ephemeral-test-encoder-fn:{id(encoder_fn)}".encode()
            ).hexdigest()
        else:
            if encoder_path is not None:
                ep = Path(encoder_path).expanduser().resolve()
                if not ep.is_file():
                    raise FileNotFoundError(f"Encoder artifact not found: {ep}")
                raw_enc = ep.read_bytes()
            elif encoder_bytes is not None:
                raw_enc = bytes(encoder_bytes)
            else:
                raise EmbeddingConfigError("encoder_path or encoder_bytes is required to pin encoder_artifact_sha256")
            if not raw_enc:
                raise EmbeddingConfigError("Encoder artifact bytes must not be empty")
            self.encoder_artifact_sha256 = hashlib.sha256(raw_enc).hexdigest()

            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise EmbeddingConfigError(
                    "onnxruntime is required to run encoder.onnx (or pass encoder_fn for tests)"
                ) from exc
            try:
                session = ort.InferenceSession(raw_enc, providers=["CPUExecutionProvider"])
            except Exception as exc:
                raise EmbeddingConfigError(f"onnxruntime failed to load encoder artifact: {exc}") from exc
            ins = session.get_inputs()
            outs = session.get_outputs()
            if len(ins) != 1 or len(outs) != 1:
                raise EmbeddingConfigError(
                    f"Encoder ONNX must have 1 input and 1 output, got {len(ins)} inputs, {len(outs)} outputs"
                )
            self._session = session
            self._enc_in_name = ins[0].name
            self._enc_out_name = outs[0].name
            out_shape = outs[0].shape
            if out_shape and isinstance(out_shape[-1], int) and not isinstance(out_shape[-1], bool):
                inferred_dim = int(out_shape[-1])

        if expected_encoder_sha256 is not None:
            if self.encoder_artifact_sha256 != str(expected_encoder_sha256).strip().lower():
                raise EmbeddingDigestMismatchError(
                    f"Encoder SHA-256 mismatch: loaded {self.encoder_artifact_sha256}, "
                    f"expected {expected_encoder_sha256}"
                )
        if expected_preprocess_sha256 is not None:
            if self.preprocess_config_sha256 != str(expected_preprocess_sha256).strip().lower():
                raise EmbeddingDigestMismatchError(
                    f"Preprocess config SHA-256 mismatch: loaded {self.preprocess_config_sha256}, "
                    f"expected {expected_preprocess_sha256}"
                )

        if embedding_dim is not None:
            self.embedding_dim = _require_pos_int(embedding_dim, "embedding_dim")
            if inferred_dim is not None and inferred_dim != self.embedding_dim:
                raise EmbeddingConfigError(
                    f"Encoder output dim ({inferred_dim}) does not match embedding_dim ({self.embedding_dim})"
                )
        elif inferred_dim is not None:
            self.embedding_dim = inferred_dim
        else:
            raise EmbeddingConfigError("embedding_dim must be provided when it cannot be inferred from encoder")

        self.history_len = _require_pos_int(history_len, "history_len")
        self.ring_buffer = EmbeddingRingBuffer(
            embedding_dim=self.embedding_dim,
            history_len=self.history_len,
            max_staleness_ms=max_staleness_ms,
            max_window_span_ms=max_window_span_ms,
            max_future_skew_ms=max_future_skew_ms,
        )

        if client is not None:
            self.client = client
        elif armd_url is not None:
            from rebot.client import ArmdClient

            self.client = ArmdClient(armd_url, transport=transport)
        else:
            self.client = None

        if producer_epoch is None:
            self.producer_epoch = int(time.time_ns() & ((1 << 63) - 1)) or 1
        else:
            self.producer_epoch = _require_pos_int(producer_epoch, "producer_epoch")

        self.producer_uncertainty_ms = _require_nonneg_int(producer_uncertainty_ms, "producer_uncertainty_ms")

        self.handshake_ttl_margin_ms = float(handshake_ttl_margin_ms)
        if not math.isfinite(self.handshake_ttl_margin_ms) or self.handshake_ttl_margin_ms < 0.0:
            raise EmbeddingConfigError(
                f"handshake_ttl_margin_ms must be finite >= 0, got {handshake_ttl_margin_ms!r}"
            )

        self._has_custom_clock = clock_fn is not None
        if clock_fn is not None:
            if not callable(clock_fn):
                raise EmbeddingConfigError("clock_fn must be callable")
            self._clock_fn: Callable[[], float] = clock_fn
        else:
            self._clock_fn = lambda: time.monotonic() * 1000.0

        self._lock = threading.RLock()
        self._frame_id = 0
        self._last_http_captured_at_ms = -math.inf
        self._handshake_generation: int | None = None
        self._handshake_expires_at_ms: float | None = None
        self._handshake_ttl_ms: float | None = None
        self._handshake_effective_uncertainty_ms: float | None = None
        self._last_handshake_rtt_ms: float = 0.0
        self._clip_frames: collections.deque[tuple[np.ndarray, float]] = collections.deque(
            maxlen=self.preprocess_config.temporal_frames
        )
        self._last_clip_captured_at_ms = -math.inf

    @property
    def handshake_generation(self) -> int | None:
        with self._lock:
            return self._handshake_generation

    @staticmethod
    def _is_live_armd_client(client: Any) -> bool:
        if client is None:
            return False
        from rebot.client import ArmdClient

        return isinstance(client, ArmdClient) or isinstance(getattr(client, "base_url", None), str)

    def _require_http_allowed(self) -> None:
        if self._encoder_fn is not None:
            if (
                not self._allow_test_encoder_http
                or self._has_live_armd_url
                or self._is_live_armd_client(self.client)
            ):
                raise EmbeddingConfigError(
                    "ENCODER_FN_HTTP_FORBIDDEN: callable encoder_fn cannot push embeddings to a real armd URL/client"
                )
        if self.client is None:
            raise EmbeddingConfigError("HTTP delivery requires client or armd_url")

    def _clock_ms(self) -> float:
        val = float(self._clock_fn())
        if not math.isfinite(val) or val < 0.0:
            raise EmbeddingConfigError(f"clock_fn must return a finite number >= 0, got {val!r}")
        return val

    def preprocess(self, frame: Any) -> np.ndarray:
        """Deterministically preprocess an RGB frame using ``self.preprocess_config``."""
        return preprocess_rgb_frame(frame, self.preprocess_config)

    def _encode_frame_with_bounds(
        self,
        frame: Any,
        *,
        captured_at_ms: float | None = None,
        now_ms: float | None = None,
        commit_clip: bool = True,
    ) -> tuple[np.ndarray, float, float, tuple[list[tuple[np.ndarray, float]], np.ndarray, float] | None]:
        """Preprocess and encode ``frame``, validating temporal clip bounds atomically."""
        tensor = self.preprocess(frame)
        t_frames = self.preprocess_config.temporal_frames
        if t_frames > 1:
            pre_now = self._clock_ms() if now_ms is None else float(now_ms)
            cap_ms = pre_now if captured_at_ms is None else float(captured_at_ms)
            if not math.isfinite(cap_ms) or cap_ms < 0.0:
                raise EmbeddingConfigError(f"captured_at_ms must be finite >= 0, got {captured_at_ms!r}")
            if cap_ms > pre_now + self.ring_buffer.max_future_skew_ms:
                raise EmbeddingStaleError(
                    f"Clip frame captured_at_ms is {cap_ms - pre_now:.1f} ms in the future "
                    f"(> tolerance {self.ring_buffer.max_future_skew_ms:g} ms)"
                )
            if pre_now - cap_ms > self.ring_buffer.max_staleness_ms:
                raise EmbeddingStaleError(
                    f"Clip frame age {pre_now - cap_ms:.1f} ms exceeds "
                    f"max_staleness_ms {self.ring_buffer.max_staleness_ms:g}"
                )

            with self._lock:
                if cap_ms < self._last_clip_captured_at_ms:
                    raise EmbeddingStaleError(
                        f"Non-monotonic clip captured_at_ms {cap_ms:.2f} "
                        f"< previous {self._last_clip_captured_at_ms:.2f}"
                    )
                # Evict stale clip frames older than now_ms - max_window_span_ms so recovery after outages works.
                cutoff_ms = pre_now - self.ring_buffer.max_window_span_ms
                fresh_clip = [(t, ts) for (t, ts) in self._clip_frames if ts >= cutoff_ms]
                cand = (fresh_clip + [(tensor[0], cap_ms)])[-t_frames:]
                clip_oldest_ms = cand[0][1]
                clip_newest_ms = cand[-1][1]
                if (
                    clip_newest_ms - clip_oldest_ms > self.ring_buffer.max_window_span_ms
                    or pre_now - clip_oldest_ms > self.ring_buffer.max_window_span_ms
                ):
                    raise EmbeddingWindowError(
                        f"Temporal clip span ({clip_newest_ms - clip_oldest_ms:.1f} ms) or oldest age "
                        f"({pre_now - clip_oldest_ms:.1f} ms) exceeds "
                        f"max_window_span_ms {self.ring_buffer.max_window_span_ms:g}"
                    )
                padded_tensors = [cand[0][0]] * (t_frames - len(cand)) + [t for t, _ in cand]
                model_input = np.ascontiguousarray(np.stack(padded_tensors, axis=0)[np.newaxis, ...], dtype=np.float32)

                arr = self._run_model_input(model_input)
                pending = (fresh_clip, tensor[0], cap_ms)
                if commit_clip:
                    self._commit_clip_state(pending)
                    pending = None
                return arr, clip_oldest_ms, clip_newest_ms, pending

        fallback_now = self._clock_ms() if now_ms is None else float(now_ms)
        cap_ms = fallback_now if captured_at_ms is None else float(captured_at_ms)
        arr = self._run_model_input(tensor)
        return arr, cap_ms, cap_ms, None

    def _commit_clip_state(
        self,
        pending: tuple[list[tuple[np.ndarray, float]], np.ndarray, float] | None,
    ) -> None:
        if pending is None:
            return
        fresh_clip, tensor_chw, cap_ms = pending
        with self._lock:
            self._clip_frames.clear()
            for item in fresh_clip:
                self._clip_frames.append(item)
            self._clip_frames.append((tensor_chw, cap_ms))
            self._last_clip_captured_at_ms = cap_ms

    def _run_model_input(self, model_input: np.ndarray) -> np.ndarray:
        if self._encoder_fn is not None:
            raw_out = self._encoder_fn(model_input)
        else:
            assert self._session is not None
            raw_out = self._session.run([self._enc_out_name], {self._enc_in_name: model_input})[0]

        arr = np.asarray(raw_out, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 1 or arr.shape[0] != self.embedding_dim:
            raise EmbeddingConfigError(
                f"Encoder output shape {np.asarray(raw_out).shape} incompatible with embedding_dim {self.embedding_dim}"
            )
        if not np.all(np.isfinite(arr)):
            raise EmbeddingConfigError("Encoder produced non-finite embedding values")
        return np.ascontiguousarray(arr, dtype=np.float32)

    def encode_frame(
        self,
        frame: Any,
        *,
        captured_at_ms: float | None = None,
        now_ms: float | None = None,
    ) -> np.ndarray:
        """Preprocess ``frame`` and run the frozen encoder to obtain a 1D ``float32`` embedding."""
        arr, _, _, _ = self._encode_frame_with_bounds(
            frame, captured_at_ms=captured_at_ms, now_ms=now_ms, commit_clip=True
        )
        return arr

    @staticmethod
    def _extract_http_error_fields(res: Any) -> tuple[int | None, str | None, str | None]:
        status_raw = getattr(res, "status_code", getattr(res, "status", None))
        status_code = int(status_raw) if isinstance(status_raw, int) and not isinstance(status_raw, bool) else None
        error_code: str | None = None
        err_msg: str | None = None
        if hasattr(res, "json") and callable(res.json):
            try:
                body = res.json()
            except Exception:
                body = None
            if isinstance(body, dict):
                raw_code = body.get("code", body.get("error_code"))
                if isinstance(raw_code, str) and raw_code.strip():
                    error_code = raw_code.strip()
                raw_err = body.get("error", body.get("message", body.get("detail")))
                if isinstance(raw_err, dict):
                    if error_code is None and isinstance(raw_err.get("code"), str):
                        error_code = raw_err["code"].strip() or None
                    if isinstance(raw_err.get("message"), str):
                        err_msg = raw_err["message"]
                elif isinstance(raw_err, str) and raw_err.strip():
                    err_msg = raw_err.strip()
        return status_code, error_code, err_msg

    def _post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        self._require_http_allowed()
        try:
            res = self.client.request("POST", path, json=body)
            status_code, error_code, err_msg = self._extract_http_error_fields(res)
            if status_code is not None and status_code >= 400:
                detail = f": {err_msg}" if err_msg else ""
                raise EmbeddingHttpError(
                    f"POST {path} failed with HTTP {status_code}{detail}",
                    status_code=status_code,
                    error_code=error_code,
                )
            if hasattr(res, "raise_for_status") and callable(res.raise_for_status):
                res.raise_for_status()
            if hasattr(res, "json") and callable(res.json):
                data = res.json()
                return dict(data) if isinstance(data, dict) else {}
            return {}
        except EmbeddingError:
            raise
        except Exception as exc:
            resp = getattr(exc, "response", None)
            if resp is not None:
                status_code, error_code, err_msg = self._extract_http_error_fields(resp)
                if status_code is not None:
                    detail = f": {err_msg}" if err_msg else f": {exc}"
                    raise EmbeddingHttpError(
                        f"POST {path} failed with HTTP {status_code}{detail}",
                        status_code=status_code,
                        error_code=error_code,
                    ) from exc
            raise EmbeddingError(f"POST {path} failed: {exc}") from exc

    def clock_handshake(self, *, now_ms: float | None = None) -> int:
        """Perform 2-step timed ``POST /api/v1/vision/clock-handshake`` and update generation + TTL."""
        self._require_http_allowed()
        with self._lock:
            wall_t0 = self._clock_ms()
            t0 = wall_t0 if now_ms is None else float(now_ms)
            if not math.isfinite(t0) or t0 < 0.0:
                raise EmbeddingConfigError(f"now_ms must be finite >= 0, got {now_ms!r}")

            init_payload = {
                "phase": "init",
                "producer_epoch": self.producer_epoch,
                "producer_monotonic_ms": int(round(t0)),
                "producer_uncertainty_ms": self.producer_uncertainty_ms,
                "encoder_artifact_sha256": self.encoder_artifact_sha256,
                "preprocess_config_sha256": self.preprocess_config_sha256,
                "embedding_dim": self.embedding_dim,
            }
            reply = self._post_json("/api/v1/vision/clock-handshake", init_payload)
            wall_t1 = self._clock_ms()

            challenge_id = reply.get("challenge_id")
            if (
                reply.get("phase") != "challenge"
                or not isinstance(challenge_id, str)
                or not challenge_id.strip()
            ):
                raise EmbeddingError(f"Clock handshake server did not issue a timed challenge: {reply!r}")

            if now_ms is None:
                t1 = wall_t1
            elif self._has_custom_clock:
                t1 = max(t0, wall_t1)
            else:
                t1 = t0 + max(0.0, wall_t1 - wall_t0)
            rtt_ms = max(0, int(math.ceil(t1 - t0)))
            confirm_payload = {
                "phase": "confirm",
                "challenge_id": challenge_id,
                "producer_epoch": self.producer_epoch,
                "producer_monotonic_ms": int(round(t1)),
                "producer_uncertainty_ms": self.producer_uncertainty_ms,
                "rtt_ms": rtt_ms,
                "encoder_artifact_sha256": self.encoder_artifact_sha256,
                "preprocess_config_sha256": self.preprocess_config_sha256,
                "embedding_dim": self.embedding_dim,
            }
            reply = self._post_json("/api/v1/vision/clock-handshake", confirm_payload)

            gen = reply.get("handshake_generation")
            if isinstance(gen, bool) or not isinstance(gen, int) or gen < 1:
                raise EmbeddingError(f"Invalid handshake_generation in clock-handshake reply: {reply!r}")
            ttl_ms = reply.get("ttl_ms", reply.get("expires_in_ms"))
            if ttl_ms is None and reply.get("expires_in_s") is not None:
                ttl_ms = float(reply["expires_in_s"]) * 1000.0
            if ttl_ms is None and reply.get("ttl_s") is not None:
                ttl_ms = float(reply["ttl_s"]) * 1000.0
            ttl_val = 5000.0 if ttl_ms is None else _require_pos_finite(ttl_ms, "handshake ttl_ms")

            raw_eff_unc = reply.get("effective_uncertainty_ms")
            if isinstance(raw_eff_unc, bool) or not isinstance(raw_eff_unc, (int, float)):
                raise EmbeddingError(
                    f"Invalid or missing effective_uncertainty_ms in clock-handshake reply: {reply!r}"
                )
            eff_unc = float(raw_eff_unc)
            if not math.isfinite(eff_unc) or eff_unc < 1.0:
                raise EmbeddingError(f"Invalid effective_uncertainty_ms in clock-handshake reply: {reply!r}")

            self._handshake_generation = int(gen)
            self._handshake_ttl_ms = ttl_val
            self._handshake_expires_at_ms = t0 + ttl_val
            self._handshake_effective_uncertainty_ms = eff_unc
            self._last_handshake_rtt_ms = float(rtt_ms)
            return int(gen)

    def ensure_handshake(self, *, force: bool = False, now_ms: float | None = None) -> int:
        """Ensure an active clock handshake exists and refresh proactively before TTL expiry."""
        self._require_http_allowed()
        with self._lock:
            now = self._clock_ms() if now_ms is None else float(now_ms)
            hs_now = None if now_ms is None else now
            if (
                force
                or self._handshake_generation is None
                or self._handshake_expires_at_ms is None
                or self._handshake_ttl_ms is None
            ):
                return self.clock_handshake(now_ms=hs_now)
            margin = min(
                max(self.handshake_ttl_margin_ms, 2.0 * self._last_handshake_rtt_ms),
                self._handshake_ttl_ms * 0.25,
            )
            if now >= self._handshake_expires_at_ms - margin:
                return self.clock_handshake(now_ms=hs_now)
            return self._handshake_generation

    def _effective_uncertainty_ms(self) -> float:
        unc = float(self.producer_uncertainty_ms)
        if self._handshake_effective_uncertainty_ms is not None:
            unc = max(unc, float(self._handshake_effective_uncertainty_ms))
        return unc

    def _validate_http_candidate(
        self,
        embedding: np.ndarray | Sequence[float],
        *,
        captured_at_ms: float | None,
        oldest_captured_at_ms: float | None = None,
        now_ms: float | None,
    ) -> tuple[np.ndarray, int, int, float]:
        self._require_http_allowed()
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.embedding_dim or not np.all(np.isfinite(vec)):
            raise EmbeddingConfigError(f"Expected finite embedding of length {self.embedding_dim}, got {vec.shape}")

        now = self._clock_ms() if now_ms is None else float(now_ms)
        if not math.isfinite(now) or now < 0.0:
            raise EmbeddingConfigError(f"now_ms must be finite >= 0, got {now_ms!r}")

        raw_cap = now if captured_at_ms is None else float(captured_at_ms)
        if not math.isfinite(raw_cap) or raw_cap < 0.0:
            raise EmbeddingConfigError(f"captured_at_ms must be finite >= 0, got {captured_at_ms!r}")
        cap_ms = int(round(raw_cap))

        if oldest_captured_at_ms is None:
            if self.preprocess_config.temporal_frames > 1:
                raise EmbeddingConfigError(
                    "oldest_captured_at_ms is required for temporal clip encoders (temporal_frames > 1)"
                )
            raw_oldest = raw_cap
        else:
            raw_oldest = float(oldest_captured_at_ms)
        if not math.isfinite(raw_oldest) or raw_oldest < 0.0:
            raise EmbeddingConfigError(
                f"oldest_captured_at_ms must be finite >= 0, got {oldest_captured_at_ms!r}"
            )
        oldest_cap_ms = int(round(raw_oldest))
        if oldest_cap_ms > cap_ms:
            raise EmbeddingConfigError(
                f"oldest_captured_at_ms ({oldest_cap_ms}) must be <= captured_at_ms ({cap_ms})"
            )

        self._check_http_freshness(cap_ms, oldest_cap_ms, now)
        if cap_ms < self._last_http_captured_at_ms:
            raise EmbeddingStaleError(
                f"Non-monotonic captured_at_ms {cap_ms} < previous {self._last_http_captured_at_ms}"
            )
        return vec, cap_ms, oldest_cap_ms, now

    @staticmethod
    def _is_retryable_handshake_409(exc: EmbeddingHttpError) -> bool:
        if exc.status_code != 409:
            return False
        if exc.error_code is not None:
            return exc.error_code in ("HANDSHAKE_MISMATCH", "HANDSHAKE_EXPIRED")
        msg = str(exc).lower()
        return (
            "handshake_generation" in msg
            or "handshake expired" in msg
            or "handshake mismatch" in msg
            or "handshake missing" in msg
        )

    def _clear_handshake_cache(self) -> None:
        self._handshake_generation = None
        self._handshake_expires_at_ms = None
        self._handshake_ttl_ms = None
        self._handshake_effective_uncertainty_ms = None

    def _check_http_freshness(self, cap_ms: int, oldest_ms: int, now: float) -> None:
        if cap_ms > now + self.ring_buffer.max_future_skew_ms:
            raise EmbeddingStaleError(
                f"Embedding captured_at_ms is {cap_ms - now:.1f} ms in the future "
                f"(> tolerance {self.ring_buffer.max_future_skew_ms:g} ms)"
            )
        unc = self._effective_uncertainty_ms()
        oldest_age_ms = now - oldest_ms
        if oldest_age_ms + unc > self.ring_buffer.max_staleness_ms:
            raise EmbeddingStaleError(
                f"Embedding oldest plausible age {oldest_age_ms + unc:.1f} ms "
                f"(age {oldest_age_ms:.1f} + uncertainty {unc:.1f}) exceeds "
                f"max_staleness_ms {self.ring_buffer.max_staleness_ms:g}"
            )
        if (
            oldest_age_ms + unc > self.ring_buffer.max_window_span_ms
            or (cap_ms - oldest_ms) > self.ring_buffer.max_window_span_ms
        ):
            raise EmbeddingWindowError(
                f"Embedding clip span ({cap_ms - oldest_ms:.1f} ms) or oldest plausible age "
                f"({oldest_age_ms + unc:.1f} ms) exceeds max_window_span_ms "
                f"{self.ring_buffer.max_window_span_ms:g}"
            )

    def _transmit_http_embedding(
        self,
        vec: np.ndarray,
        fid: int,
        cap_ms: int,
        now: float,
        *,
        oldest_cap_ms: int | None = None,
        use_live_clock_on_renew: bool = True,
        tx_wall_t0: float | None = None,
    ) -> dict[str, Any]:
        if tx_wall_t0 is None:
            tx_wall_t0 = self._clock_ms()
        oldest_ms = cap_ms if oldest_cap_ms is None else int(oldest_cap_ms)
        if use_live_clock_on_renew:
            gen = self.ensure_handshake(now_ms=None)
            post_hs_now = self._clock_ms()
        else:
            effective_now = now + max(0.0, self._clock_ms() - tx_wall_t0)
            gen = self.ensure_handshake(now_ms=effective_now)
            post_hs_now = now + max(0.0, self._clock_ms() - tx_wall_t0)
        self._check_http_freshness(cap_ms, oldest_ms, post_hs_now)
        payload = {
            "frame_id": fid,
            "captured_at_ms": cap_ms,
            "oldest_captured_at_ms": oldest_ms,
            "producer_epoch": self.producer_epoch,
            "handshake_generation": gen,
            "encoder_artifact_sha256": self.encoder_artifact_sha256,
            "preprocess_config_sha256": self.preprocess_config_sha256,
            "embedding": [float(v) for v in vec.tolist()],
        }
        # Reserve frame_id once transmitted over HTTP so timeouts/lost ACKs never reuse an accepted id.
        self._frame_id = fid
        try:
            return self._post_json("/api/v1/vision/embedding", payload)
        except EmbeddingHttpError as exc:
            if not self._is_retryable_handshake_409(exc):
                raise
            self._clear_handshake_cache()
            if use_live_clock_on_renew:
                new_gen = self.clock_handshake()
                post_renew_now = self._clock_ms()
            else:
                renew_now = now + max(0.0, self._clock_ms() - tx_wall_t0)
                new_gen = self.clock_handshake(now_ms=renew_now)
                post_renew_now = now + max(0.0, self._clock_ms() - tx_wall_t0)
            self._check_http_freshness(cap_ms, oldest_ms, post_renew_now)
            retry_fid = self._frame_id + 1
            self._frame_id = retry_fid
            payload["frame_id"] = retry_fid
            payload["handshake_generation"] = new_gen
            return self._post_json("/api/v1/vision/embedding", payload)

    def push_http(
        self,
        embedding: np.ndarray | Sequence[float],
        *,
        captured_at_ms: float | None = None,
        oldest_captured_at_ms: float | None = None,
        now_ms: float | None = None,
    ) -> dict[str, Any]:
        """Push a single embedding frame to ``armd`` via ``POST /api/v1/vision/embedding``."""
        with self._lock:
            tx_wall_t0 = self._clock_ms()
            vec, cap_ms, oldest_cap_ms, now = self._validate_http_candidate(
                embedding,
                captured_at_ms=captured_at_ms,
                oldest_captured_at_ms=oldest_captured_at_ms,
                now_ms=now_ms,
            )
            fid = self._frame_id + 1
            use_live = self._has_custom_clock or now_ms is None
            resp = self._transmit_http_embedding(
                vec,
                fid,
                cap_ms,
                now,
                oldest_cap_ms=oldest_cap_ms,
                use_live_clock_on_renew=use_live,
                tx_wall_t0=tx_wall_t0,
            )
            self._last_http_captured_at_ms = cap_ms
            return resp

    def push_inprocess(
        self,
        embedding: np.ndarray | Sequence[float],
        *,
        captured_at_ms: float | None = None,
        now_ms: float | None = None,
        window_start_ms: float | None = None,
        window_end_ms: float | None = None,
    ) -> TimedEmbedding:
        """Push a single embedding frame into the thread-safe in-process ring buffer atomically."""
        with self._lock:
            fid = self._frame_id + 1
            entry = self.ring_buffer.push(
                embedding,
                frame_id=fid,
                captured_at_ms=captured_at_ms,
                now_ms=now_ms,
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
            )
            self._frame_id = fid
            return entry

    def publish_frame(
        self,
        frame: Any,
        *,
        captured_at_ms: float | None = None,
        now_ms: float | None = None,
        mode: str = "inprocess",
    ) -> Any:
        """Encode ``frame`` and deliver via ``inprocess``, ``http``, or ``both``.

        Re-samples ``now_ms`` after encoding completes when ``now_ms is None`` so encoder latency
        counts against the staleness budget. Temporal clip history is committed only after
        delivery/ring validation succeeds.
        """
        if mode not in ("inprocess", "http", "both"):
            raise ValueError(f"Unknown delivery mode {mode!r}; expected 'inprocess', 'http', or 'both'")
        if mode in ("http", "both"):
            self._require_http_allowed()

        pre_now = self._clock_ms() if now_ms is None else float(now_ms)
        cap_ms = pre_now if captured_at_ms is None else float(captured_at_ms)
        enc_wall_t0 = self._clock_ms()
        vec, clip_start_ms, clip_end_ms, pending_clip = self._encode_frame_with_bounds(
            frame, captured_at_ms=cap_ms, now_ms=pre_now, commit_clip=False
        )
        enc_wall_t1 = self._clock_ms()
        if now_ms is None:
            post_now = enc_wall_t1
        elif self._has_custom_clock:
            post_now = max(float(now_ms), enc_wall_t1)
        else:
            post_now = float(now_ms) + max(0.0, enc_wall_t1 - enc_wall_t0)

        if mode == "inprocess":
            te = self.push_inprocess(
                vec,
                captured_at_ms=clip_end_ms,
                now_ms=post_now,
                window_start_ms=clip_start_ms,
                window_end_ms=clip_end_ms,
            )
            self._commit_clip_state(pending_clip)
            return te
        if mode == "http":
            resp = self.push_http(
                vec,
                captured_at_ms=clip_end_ms,
                oldest_captured_at_ms=clip_start_ms,
                now_ms=None if now_ms is None else post_now,
            )
            self._commit_clip_state(pending_clip)
            return resp

        with self._lock:
            fid = self._frame_id + 1
            vec_http, cap_int_ms, oldest_int_ms, now_checked = self._validate_http_candidate(
                vec,
                captured_at_ms=clip_end_ms,
                oldest_captured_at_ms=clip_start_ms,
                now_ms=post_now,
            )
            self.ring_buffer.validate_push(
                vec,
                frame_id=fid,
                captured_at_ms=clip_end_ms,
                now_ms=post_now,
                window_start_ms=clip_start_ms,
                window_end_ms=clip_end_ms,
            )
            resp = self._transmit_http_embedding(
                vec_http,
                fid,
                cap_int_ms,
                now_checked,
                oldest_cap_ms=oldest_int_ms,
                use_live_clock_on_renew=self._has_custom_clock or now_ms is None,
                tx_wall_t0=enc_wall_t1,
            )
            te = self.ring_buffer.push(
                vec,
                frame_id=self._frame_id,
                captured_at_ms=clip_end_ms,
                now_ms=post_now,
                window_start_ms=clip_start_ms,
                window_end_ms=clip_end_ms,
            )
            self._last_http_captured_at_ms = cap_int_ms
            self._commit_clip_state(pending_clip)
            return {"timed_embedding": te, "http_response": resp}

    def get_window(
        self,
        *,
        now_ms: float | None = None,
        state_captured_at_ms: float | None = None,
        max_staleness_ms: float | None = None,
        max_window_span_ms: float | None = None,
    ) -> np.ndarray:
        """Read the validated ``(T * D,)`` embedding window from the in-process ring buffer."""
        vec, _ = self.ring_buffer.assemble(
            now_ms=now_ms,
            state_captured_at_ms=state_captured_at_ms,
            max_staleness_ms=max_staleness_ms,
            max_window_span_ms=max_window_span_ms,
        )
        return vec

    def get_window_with_meta(
        self,
        *,
        now_ms: float | None = None,
        state_captured_at_ms: float | None = None,
        max_staleness_ms: float | None = None,
        max_window_span_ms: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Read the validated ``(T * D,)`` embedding window and timing metadata."""
        return self.ring_buffer.assemble(
            now_ms=now_ms,
            state_captured_at_ms=state_captured_at_ms,
            max_staleness_ms=max_staleness_ms,
            max_window_span_ms=max_window_span_ms,
        )


__all__ = [
    "DEFAULT_MAX_FUTURE_SKEW_MS",
    "EmbeddingConfigError",
    "EmbeddingDigestMismatchError",
    "EmbeddingError",
    "EmbeddingHttpError",
    "EmbeddingPublisher",
    "EmbeddingRingBuffer",
    "EmbeddingStaleError",
    "EmbeddingWindowError",
    "PreprocessConfig",
    "TimedEmbedding",
    "assemble_embedding_input",
    "load_preprocess_config",
    "parse_preprocess_config",
    "preprocess_rgb_frame",
]
