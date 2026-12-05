"""Model-input image path parity: compare s2r bridge crop/resize against policy_runner.to_image."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..policy_runner import to_image as runner_to_image
from ..s2r.images import center_crop_resize_rgb
from .camera_parity import CameraParityError, compute_center_crop_box

BRIDGE_FN_QUALNAME = "rebot_companion.s2r.images.center_crop_resize_rgb"
RUNNER_FN_QUALNAME = "rebot_companion.policy_runner.to_image"


@dataclass
class ModelInputParityResult:
    """Outputs and pixel-difference statistics comparing bridge vs runner image paths on one frame."""

    bridge_rgb: np.ndarray
    runner_rgb: np.ndarray
    abs_diff: np.ndarray
    compare_strip_rgb: np.ndarray
    stats: dict[str, Any]


def compare_model_input_paths(
    frame_rgb: np.ndarray,
    target_h: int,
    target_w: int,
    *,
    resize_method: str = "bilinear",
    diff_gain: float = 4.0,
) -> ModelInputParityResult:
    """Run ``s2r.images.center_crop_resize_rgb`` and ``policy_runner.to_image`` on the same RGB frame."""
    if not isinstance(frame_rgb, np.ndarray) or frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise CameraParityError(
            f"frame_rgb must be an (H, W, 3) uint8 RGB array, got shape={getattr(frame_rgb, 'shape', None)}"
        )
    if frame_rgb.dtype != np.uint8:
        raise CameraParityError(f"frame_rgb must have dtype uint8, got {frame_rgb.dtype}")
    src_h, src_w, _ = frame_rgb.shape
    if src_h < 1 or src_w < 1:
        raise CameraParityError(f"frame_rgb dimensions must be >= 1, got {(src_h, src_w)}")
    if isinstance(target_h, bool) or not isinstance(target_h, int) or target_h < 1:
        raise CameraParityError(f"target_h must be a positive int, got {target_h!r}")
    if isinstance(target_w, bool) or not isinstance(target_w, int) or target_w < 1:
        raise CameraParityError(f"target_w must be a positive int, got {target_w!r}")
    if resize_method not in ("bilinear", "nearest"):
        raise CameraParityError(f"resize_method must be 'bilinear' or 'nearest', got {resize_method!r}")
    if isinstance(diff_gain, bool) or not math.isfinite(float(diff_gain)) or float(diff_gain) <= 0.0:
        raise CameraParityError(f"diff_gain must be finite > 0, got {diff_gain!r}")

    rgb_contig = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
    bridge_rgb = center_crop_resize_rgb(rgb_contig, target_h, target_w, resize_method=resize_method)
    runner_rgb = np.ascontiguousarray(runner_to_image(rgb_contig, (target_h, target_w)), dtype=np.uint8)

    if bridge_rgb.shape != (target_h, target_w, 3) or runner_rgb.shape != (target_h, target_w, 3):
        raise CameraParityError(
            f"model-input path shape mismatch: bridge={bridge_rgb.shape}, runner={runner_rgb.shape}, "
            f"expected={(target_h, target_w, 3)}"
        )

    abs_diff = np.abs(bridge_rgb.astype(np.int16) - runner_rgb.astype(np.int16)).astype(np.uint8)
    abs_f64 = abs_diff.astype(np.float64)
    mean_abs = float(np.mean(abs_f64))
    rms = math.sqrt(float(np.mean(abs_f64 * abs_f64)))
    p95 = float(np.percentile(abs_f64, 95))
    max_abs = int(abs_diff.max())
    frac_nz = float(np.mean(abs_diff > 0))
    frac_gt1 = float(np.mean(abs_diff > 1))
    per_ch = [round(float(np.mean(abs_f64[..., c])), 6) for c in range(3)]

    diff_vis = np.clip(abs_diff.astype(np.float32) * float(diff_gain), 0.0, 255.0).astype(np.uint8)
    compare_strip = np.concatenate([bridge_rgb, runner_rgb, diff_vis], axis=1)

    stats: dict[str, Any] = {
        "bridge_fn": BRIDGE_FN_QUALNAME,
        "runner_fn": RUNNER_FN_QUALNAME,
        "source_width": int(src_w),
        "source_height": int(src_h),
        "target_width": int(target_w),
        "target_height": int(target_h),
        "resize_method": resize_method,
        "bridge_crop": compute_center_crop_box(src_h, src_w, target_h, target_w),
        "runner_crop": {
            "x0": 0,
            "y0": 0,
            "width": int(src_w),
            "height": int(src_h),
            "aspect_cropped": False,
        },
        "aspect_mismatch": bool(src_w * target_h != target_w * src_h),
        "identical": bool(max_abs == 0),
        "mean_abs_diff": round(mean_abs, 6),
        "rms_diff": round(rms, 6),
        "p95_abs_diff": round(p95, 6),
        "max_abs_diff": max_abs,
        "fraction_nonzero": round(frac_nz, 6),
        "fraction_gt_1": round(frac_gt1, 6),
        "per_channel_mean_abs_diff": per_ch,
    }
    return ModelInputParityResult(
        bridge_rgb=bridge_rgb,
        runner_rgb=runner_rgb,
        abs_diff=abs_diff,
        compare_strip_rgb=compare_strip,
        stats=stats,
    )


def summarize_model_input_parity(
    frame_results: list[tuple[str, ModelInputParityResult]],
    *,
    target_h: int,
    target_w: int,
    resize_method: str,
) -> dict[str, Any]:
    """Aggregate exact pixel-difference statistics across all compared frames."""
    if not frame_results:
        raise CameraParityError("cannot summarize empty model_input_parity results")
    all_diffs = np.concatenate([res.abs_diff.reshape(-1) for _, res in frame_results], axis=0).astype(np.float64)
    mean_abs = float(np.mean(all_diffs))
    rms = math.sqrt(float(np.mean(all_diffs * all_diffs)))
    p95 = float(np.percentile(all_diffs, 95))
    max_abs = int(np.max(all_diffs))
    return {
        "bridge_fn": BRIDGE_FN_QUALNAME,
        "runner_fn": RUNNER_FN_QUALNAME,
        "target_width": int(target_w),
        "target_height": int(target_h),
        "resize_method": resize_method,
        "frame_count": len(frame_results),
        "all_identical": all(res.stats["identical"] for _, res in frame_results),
        "any_aspect_mismatch": any(res.stats["aspect_mismatch"] for _, res in frame_results),
        "mean_abs_diff": round(mean_abs, 6),
        "rms_diff": round(rms, 6),
        "p95_abs_diff": round(p95, 6),
        "max_abs_diff": max_abs,
        "fraction_nonzero": round(float(np.mean(all_diffs > 0)), 6),
        "fraction_gt_1": round(float(np.mean(all_diffs > 1)), 6),
        "per_frame": [{"frame_id": fid, **res.stats} for fid, res in frame_results],
    }
