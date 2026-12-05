"""Unit-bound resolution, radian conversion, and episode temporal resampling."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import units
from . import images
from ._common import _PASSTHROUGH_TS_ATOL_S, S2RBridgeError, _require_finite_float, _validate_limits_list
from .profiles import PROFILES, ProfileSpec, _align_limits_to_names


def _resolve_unit_bounds(
    resolved_mode: str,
    *,
    dof: int,
    perm: Sequence[int],
    target_names: Sequence[str],
    gripper_joint: int | None,
    matched_profile_gripper: bool,
    calib_json: str | Path | None,
    info: dict[str, Any],
    profile: ProfileSpec,
) -> tuple[list[tuple[float, float]] | None, float | None, float | None]:
    if resolved_mode == "rad":
        return None, None, None
    limits: list[tuple[float, float]] | None = None
    closed_rad: float | None = None
    open_rad: float | None = None

    if calib_json is not None:
        try:
            c_limits, closed_rad, open_rad = units.load_lerobot_norm_bounds(calib_json)
        except ValueError as exc:
            raise S2RBridgeError(f"failed to load calibration JSON {calib_json}: {exc}") from exc
        limits = _align_limits_to_names(
            c_limits, PROFILES["so-arm101"], target_names, f"calibration JSON {calib_json}"
        )
    elif isinstance(info.get("normalization_bounds"), dict):
        nb = info["normalization_bounds"]
        if nb.get("limits") is not None:
            parsed = _validate_limits_list(nb["limits"], dof, "info.normalization_bounds.limits")
            limits = [parsed[p] for p in perm]
        if nb.get("closed_rad") is not None:
            closed_rad = _require_finite_float(nb["closed_rad"], "info.normalization_bounds.closed_rad")
        if nb.get("open_rad") is not None:
            open_rad = _require_finite_float(nb["open_rad"], "info.normalization_bounds.open_rad")
    elif profile.limits is not None or profile.closed_rad is not None or profile.open_rad is not None:
        if profile.limits is not None:
            limits = _align_limits_to_names(profile.limits, profile, target_names, f"profile {profile.name!r}")
        if matched_profile_gripper:
            closed_rad, open_rad = profile.closed_rad, profile.open_rad

    if resolved_mode == "so101_norm" and (limits is None or len(limits) != dof):
        raise S2RBridgeError(
            "unit_mode 'so101_norm' requires normalization bounds "
            "(pass --calib-json, meta/info.json normalization_bounds, or a profile with limits)"
        )
    if resolved_mode == "deg" and gripper_joint is not None:
        has_gripper = (closed_rad is not None and open_rad is not None) or (
            limits is not None and 0 <= gripper_joint < len(limits)
        )
        if not has_gripper:
            raise S2RBridgeError(
                "unit_mode 'deg' with a gripper joint requires gripper bounds "
                "(pass --calib-json, meta/info.json normalization_bounds, or a profile with bounds)"
            )
    return limits, closed_rad, open_rad


def _convert_rows_to_rad(
    arr: np.ndarray,
    *,
    perm: Sequence[int],
    resolved_mode: str,
    limits: Sequence[tuple[float, float]] | None,
    gripper_joint: int | None,
    closed_rad: float | None,
    open_rad: float | None,
) -> np.ndarray:
    reordered = arr[:, list(perm)]
    if resolved_mode == "rad":
        return reordered
    try:
        rows = [
            units.to_armd(
                row, resolved_mode, limits=limits, gripper_joint=gripper_joint, closed_rad=closed_rad, open_rad=open_rad
            )
            for row in reordered
        ]
    except ValueError as exc:
        raise S2RBridgeError(f"unit conversion ({resolved_mode} -> rad) failed: {exc}") from exc
    out = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise S2RBridgeError(f"unit conversion ({resolved_mode} -> rad) produced non-finite values")
    return out


def _resample_episode(
    *,
    ep_idx: int,
    data_rel_ts: np.ndarray,
    states_rad: np.ndarray,
    actions_rad: np.ndarray,
    video_rel_ts: np.ndarray,
    raw_frames: list[np.ndarray],
    src_fps: float,
    target_fps: int,
    target_h: int,
    target_w: int,
    resize_method: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(video_rel_ts) != len(data_rel_ts) or len(raw_frames) != len(data_rel_ts):
        raise S2RBridgeError(
            f"episode {ep_idx}: video frame count ({len(video_rel_ts)}) != parquet row count ({len(data_rel_ts)})"
        )
    if not np.all(np.isfinite(video_rel_ts)):
        raise S2RBridgeError(f"episode {ep_idx}: video timestamps contain non-finite values")
    if len(video_rel_ts) > 1 and not np.all(np.diff(video_rel_ts) > 0.0):
        raise S2RBridgeError(f"episode {ep_idx}: video timestamps are not strictly increasing")

    n_in = len(data_rel_ts)
    expected_grid = np.arange(n_in, dtype=np.float64) / float(target_fps)
    is_passthrough = n_in == 1 or bool(
        np.allclose(data_rel_ts, expected_grid, atol=_PASSTHROUGH_TS_ATOL_S, rtol=0.0)
    )
    with np.errstate(over="ignore", invalid="ignore"):
        if is_passthrough:
            grid = expected_grid
            out_states = np.ascontiguousarray(states_rad, dtype=np.float32)
            out_actions = np.ascontiguousarray(actions_rad, dtype=np.float32)
        else:
            n_out = int(math.floor(float(data_rel_ts[-1]) * float(target_fps) + 1e-4)) + 1
            grid = np.arange(n_out, dtype=np.float64) / float(target_fps)
            dof = states_rad.shape[1]
            out_states = np.stack([np.interp(grid, data_rel_ts, states_rad[:, j]) for j in range(dof)], axis=1).astype(
                np.float32
            )
            out_actions = np.stack(
                [np.interp(grid, data_rel_ts, actions_rad[:, j]) for j in range(dof)], axis=1
            ).astype(np.float32)

    if not (np.all(np.isfinite(out_states)) and np.all(np.isfinite(out_actions))):
        raise S2RBridgeError(f"episode {ep_idx}: resampled states/actions overflow float32 range")

    hi = np.searchsorted(video_rel_ts, grid, side="left")
    hi_c, lo_c = np.clip(hi, 0, n_in - 1), np.clip(hi - 1, 0, n_in - 1)
    frame_indices = np.where(
        np.abs(grid - video_rel_ts[lo_c]) <= np.abs(video_rel_ts[hi_c] - grid) + 1e-12, lo_c, hi_c
    )

    cache: dict[int, np.ndarray] = {}
    resized_frames: list[np.ndarray] = []
    for i in frame_indices.tolist():
        if i not in cache:
            cache[i] = images.center_crop_resize_rgb(raw_frames[i], target_h, target_w, resize_method=resize_method)
        resized_frames.append(cache[i])
    out_images = np.stack(resized_frames, axis=0)
    return out_states, out_actions, out_images
