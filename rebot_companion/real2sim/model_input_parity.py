"""Model-input image path parity: compare s2r bridge crop/resize against policy_runner.to_image."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..policy_runner import to_image as runner_to_image
from ..s2r.images import center_crop_resize_rgb
from .camera_parity_landmarks import CameraParityError, compute_center_crop_box
from .images import MAX_IMAGE_PIXELS

BRIDGE_FN_QUALNAME = "rebot_companion.s2r.images.center_crop_resize_rgb"
RUNNER_FN_QUALNAME = "rebot_companion.policy_runner.to_image"
RUNNER_RESIZE_METHOD = "av_reformat_default"


@dataclass
class ModelInputParityResult:
    """Outputs and pixel-difference statistics comparing bridge vs runner image paths on one frame."""

    bridge_rgb: np.ndarray
    runner_rgb: np.ndarray
    diff_hist: np.ndarray
    compare_strip_rgb: np.ndarray
    stats: dict[str, Any]


def _stats_from_uint8_histogram(hist: np.ndarray) -> dict[str, float | int]:
    """Compute exact mean, RMS, p95, max, and non-zero fractions from a 256-bin uint8 diff histogram."""
    counts = np.asarray(hist, dtype=np.int64)
    total = int(counts.sum())
    if total <= 0:
        raise CameraParityError("cannot compute pixel diff statistics on empty histogram")
    vals = np.arange(256, dtype=np.float64)
    mean_abs = float(np.dot(counts, vals) / total)
    rms = math.sqrt(float(np.dot(counts, vals * vals) / total))

    nz_bins = np.flatnonzero(counts)
    max_abs = int(nz_bins[-1]) if nz_bins.size > 0 else 0
    frac_nz = float(counts[1:].sum() / total)
    frac_gt1 = float(counts[2:].sum() / total)

    # Linear interpolation percentile matching numpy.percentile(..., 95) exactly
    cumsum = np.cumsum(counts)
    rank = 0.95 * (total - 1)
    lo_idx = int(math.floor(rank))
    hi_idx = int(math.ceil(rank))
    lo_val = float(np.searchsorted(cumsum, lo_idx, side="right"))
    hi_val = float(np.searchsorted(cumsum, hi_idx, side="right"))
    p95 = lo_val + (rank - lo_idx) * (hi_val - lo_val)

    return {
        "identical": bool(max_abs == 0),
        "mean_abs_diff": round(mean_abs, 6),
        "rms_diff": round(rms, 6),
        "p95_abs_diff": round(p95, 6),
        "max_abs_diff": max_abs,
        "fraction_nonzero": round(frac_nz, 6),
        "fraction_gt_1": round(frac_gt1, 6),
    }


def compare_model_input_paths(
    frame: Any,
    target_h: int,
    target_w: int,
    *,
    resize_method: str = "bilinear",
    diff_gain: float = 4.0,
) -> ModelInputParityResult:
    """Compare ``s2r.images.center_crop_resize_rgb`` against ``policy_runner.to_image`` on one frame.

    Accepts either an ``(H, W, 3)`` ``uint8`` RGB array (``runner_input_mode="rgb24_array_proxy"``) or
    a native decoded ``av.VideoFrame`` (``runner_input_mode="native_av_video_frame"``).
    """
    if isinstance(target_h, bool) or not isinstance(target_h, int) or target_h < 1:
        raise CameraParityError(f"target_h must be a positive int, got {target_h!r}")
    if isinstance(target_w, bool) or not isinstance(target_w, int) or target_w < 1:
        raise CameraParityError(f"target_w must be a positive int, got {target_w!r}")
    if target_h * target_w > MAX_IMAGE_PIXELS:
        raise CameraParityError(
            f"target size {target_w}x{target_h} = {target_w * target_h} pixels exceeds {MAX_IMAGE_PIXELS} pixel limit"
        )
    if resize_method not in ("bilinear", "nearest"):
        raise CameraParityError(f"resize_method must be 'bilinear' or 'nearest', got {resize_method!r}")
    if isinstance(diff_gain, bool) or not math.isfinite(float(diff_gain)) or float(diff_gain) <= 0.0:
        raise CameraParityError(f"diff_gain must be finite > 0, got {diff_gain!r}")

    if isinstance(frame, np.ndarray):
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise CameraParityError(f"frame_rgb must be an (H, W, 3) uint8 RGB array, got shape={frame.shape}")
        if frame.dtype != np.uint8:
            raise CameraParityError(f"frame_rgb must have dtype uint8, got {frame.dtype}")
        rgb_contig = np.ascontiguousarray(frame, dtype=np.uint8)
        runner_input: Any = rgb_contig
        runner_input_mode = "rgb24_array_proxy"
    elif hasattr(frame, "to_ndarray") and hasattr(frame, "reformat"):
        raw_w = getattr(frame, "width", None)
        raw_h = getattr(frame, "height", None)
        if isinstance(raw_w, int) and isinstance(raw_h, int) and (raw_w < 1 or raw_h < 1):
            raise CameraParityError(f"frame dimensions must be >= 1, got {(raw_h, raw_w)}")
        if isinstance(raw_w, int) and isinstance(raw_h, int) and raw_w * raw_h > MAX_IMAGE_PIXELS:
            raise CameraParityError(
                f"source frame size {raw_w}x{raw_h} = {raw_w * raw_h} pixels exceeds {MAX_IMAGE_PIXELS} pixel limit"
            )
        rgb_contig = np.ascontiguousarray(frame.to_ndarray(format="rgb24"), dtype=np.uint8)
        runner_input = frame
        runner_input_mode = "native_av_video_frame"
    else:
        raise CameraParityError(
            f"frame must be an (H, W, 3) uint8 RGB array or av.VideoFrame, got {type(frame).__name__}"
        )

    src_h, src_w, _ = rgb_contig.shape
    if src_h < 1 or src_w < 1:
        raise CameraParityError(f"frame dimensions must be >= 1, got {(src_h, src_w)}")
    if src_h * src_w > MAX_IMAGE_PIXELS:
        raise CameraParityError(
            f"source frame size {src_w}x{src_h} = {src_w * src_h} pixels exceeds {MAX_IMAGE_PIXELS} pixel limit"
        )

    bridge_rgb = center_crop_resize_rgb(rgb_contig, target_h, target_w, resize_method=resize_method)
    runner_rgb = np.ascontiguousarray(runner_to_image(runner_input, (target_h, target_w)), dtype=np.uint8)

    if bridge_rgb.shape != (target_h, target_w, 3) or runner_rgb.shape != (target_h, target_w, 3):
        raise CameraParityError(
            f"model-input path shape mismatch: bridge={bridge_rgb.shape}, runner={runner_rgb.shape}, "
            f"expected={(target_h, target_w, 3)}"
        )

    abs_diff = np.abs(bridge_rgb.astype(np.int16) - runner_rgb.astype(np.int16)).astype(np.uint8)
    diff_hist = np.bincount(abs_diff.reshape(-1), minlength=256).astype(np.int64)
    hist_stats = _stats_from_uint8_histogram(diff_hist)
    per_ch = [round(float(np.mean(abs_diff[..., c], dtype=np.float64)), 6) for c in range(3)]

    diff_vis = np.clip(abs_diff.astype(np.float32) * float(diff_gain), 0.0, 255.0).astype(np.uint8)
    compare_strip = np.concatenate([bridge_rgb, runner_rgb, diff_vis], axis=1)

    stats: dict[str, Any] = {
        "bridge_fn": BRIDGE_FN_QUALNAME,
        "runner_fn": RUNNER_FN_QUALNAME,
        "runner_input_mode": runner_input_mode,
        "source_width": int(src_w),
        "source_height": int(src_h),
        "target_width": int(target_w),
        "target_height": int(target_h),
        "bridge_resize_method": resize_method,
        "runner_resize_method": RUNNER_RESIZE_METHOD,
        "bridge_crop": compute_center_crop_box(src_h, src_w, target_h, target_w),
        "runner_crop": {
            "x0": 0,
            "y0": 0,
            "width": int(src_w),
            "height": int(src_h),
            "aspect_cropped": False,
        },
        "aspect_mismatch": bool(src_w * target_h != target_w * src_h),
        **hist_stats,
        "per_channel_mean_abs_diff": per_ch,
    }
    return ModelInputParityResult(
        bridge_rgb=bridge_rgb,
        runner_rgb=runner_rgb,
        diff_hist=diff_hist,
        compare_strip_rgb=compare_strip,
        stats=stats,
    )


def summarize_model_input_parity(
    frame_results: list[tuple[str, ModelInputParityResult] | tuple[str, np.ndarray, dict[str, Any]]],
    *,
    target_h: int,
    target_w: int,
    resize_method: str,
) -> dict[str, Any]:
    """Aggregate exact pixel-difference statistics across frames using O(256) uint8 histograms."""
    if not frame_results:
        raise CameraParityError("cannot summarize empty model_input_parity results")
    total_hist = np.zeros(256, dtype=np.int64)
    normalized: list[tuple[str, dict[str, Any]]] = []
    for entry in frame_results:
        if len(entry) == 2:
            fid, res = entry
            total_hist += res.diff_hist
            normalized.append((fid, res.stats))
        else:
            fid, diff_hist, stats = entry
            total_hist += diff_hist
            normalized.append((fid, stats))
    agg_stats = _stats_from_uint8_histogram(total_hist)
    modes = sorted({st["runner_input_mode"] for _, st in normalized})
    return {
        "bridge_fn": BRIDGE_FN_QUALNAME,
        "runner_fn": RUNNER_FN_QUALNAME,
        "runner_input_mode": modes[0] if len(modes) == 1 else "mixed",
        "target_width": int(target_w),
        "target_height": int(target_h),
        "bridge_resize_method": resize_method,
        "runner_resize_method": RUNNER_RESIZE_METHOD,
        "frame_count": len(normalized),
        "all_identical": all(st["identical"] for _, st in normalized),
        "any_aspect_mismatch": any(st["aspect_mismatch"] for _, st in normalized),
        "mean_abs_diff": agg_stats["mean_abs_diff"],
        "rms_diff": agg_stats["rms_diff"],
        "p95_abs_diff": agg_stats["p95_abs_diff"],
        "max_abs_diff": agg_stats["max_abs_diff"],
        "fraction_nonzero": agg_stats["fraction_nonzero"],
        "fraction_gt_1": agg_stats["fraction_gt_1"],
        "per_frame": [{"frame_id": fid, **st} for fid, st in normalized],
    }
