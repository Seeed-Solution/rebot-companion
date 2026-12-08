from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .onnx_residual import (
    ALLOWED_RESIDUAL_KEYS as ALLOWED_RESIDUAL_KEYS,
)
from .onnx_residual import (
    ALLOWED_RESIDUAL_NORM_KEYS as ALLOWED_RESIDUAL_NORM_KEYS,
)
from .onnx_residual import (
    ResidualActionNorm,
    ResidualPolicySpec,
    is_rmlp_path,
    validate_lexical_relative_path,
    validate_residual_file_in_dir,
    validate_residual_spec,
)
from .onnx_residual import (
    parse_residual_spec as parse_residual_spec,
)

ONNX_POLICY_FORMAT = "rebot-onnx-policy/v1"
SUPPORTED_ROBOTS = ("b601dm", "so-arm101")
SUPPORTED_UNIT_MODES = ("rad", "so101_norm")
SUPPORTED_ACTION_DIMS = (6, 7)
MAX_POLICY_INPUT_DIM = 1024
MAX_POLICY_OUTPUT_DIM = 1024
MAX_CHUNK_SIZE = 128
MAX_TEMPORAL_ENSEMBLE_K = 100.0
MAX_OPEN_LOOP_HORIZON_MS = 1000.0
VIDEO_EMBEDDING_SOURCE = "video_embedding"
EMBEDDING_V1_LAYOUT = "embedding_v1"
TOP1_BOX_NORM_V1_LAYOUT = "top1_box_norm_v1"
MAX_EMBEDDING_STALENESS_MS = 500.0
MAX_EMBEDDING_WINDOW_SPAN_MS = 2000.0
_SHA256_HEX_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")

ROBOT_ALIASES: dict[str, str] = {
    "b601dm": "b601dm",
    "b601-dm": "b601dm",
    "b601_dm": "b601dm",
    "rebot-dm": "b601dm",
    "rebot_dm": "b601dm",
    "rebot-b601dm": "b601dm",
    "rebot_b601dm": "b601dm",
    "rebot-b601-dm": "b601dm",
    "rebot_b601_dm": "b601dm",
    "so-arm101": "so-arm101",
    "so_arm101": "so-arm101",
    "soarm101": "so-arm101",
    "so101": "so-arm101",
    "so-101": "so-arm101",
    "so_101": "so-arm101",
}


def canonical_robot_id(raw: str | None) -> str | None:
    """Normalize a robot or schema ``profile_id`` string via ``ROBOT_ALIASES``."""
    if raw is None:
        return None
    norm = str(raw).strip().lower()
    if not norm:
        return None
    if norm in ROBOT_ALIASES:
        return ROBOT_ALIASES[norm]
    collapsed = norm.replace("_", "-")
    return ROBOT_ALIASES.get(collapsed, collapsed)


def _parse_joint_names(raw: Any, label: str) -> tuple[str, ...]:
    """Validate a sequence of non-empty unique joint name strings."""
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"{label} must be a non-empty list of strings, got {raw!r}")
    out: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{label}[{idx}] must be a non-empty string, got {item!r}")
        out.append(item)
    if len(set(out)) != len(out):
        raise ValueError(f"{label} must not contain duplicate joint names: {out!r}")
    return tuple(out)


def validate_image_spec(image_spec: dict[str, Any]) -> None:
    """Validate image input specification according to the rebot-onnx-policy contract.

    - Must declare a non-empty name string.
    - Shape must be a 4-element list with positive integers.
    - Layout must be 'NCHW' or 'NHWC'.
    - Scale, if provided, must be a finite positive number (> 0).
    - Mean and std, if provided, must be paired, have length equal to channel count (or 1),
      be finite numbers, and all std values must be strictly > 0.
    """
    if not isinstance(image_spec, dict):
        raise ValueError(f"inputs.image must be a dictionary, got {type(image_spec).__name__}")
    name = image_spec.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("inputs.image must have a non-empty 'name' string")

    shape = image_spec.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 4:
        raise ValueError("inputs.image shape must be a 4-element list [batch, dim1, dim2, dim3]")
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"inputs.image shape elements must be positive integers, got {shape!r}")

    layout_raw = image_spec.get("layout", "NCHW")
    if not isinstance(layout_raw, str) or layout_raw.upper() not in ("NCHW", "NHWC"):
        raise ValueError(f"inputs.image layout must be 'NCHW' or 'NHWC', got {layout_raw!r}")
    layout = layout_raw.upper()

    channels = shape[1] if layout == "NCHW" else shape[3]

    if "scale" in image_spec:
        scale = image_spec["scale"]
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"inputs.image scale must be a finite positive number (> 0), got {scale!r}")

    has_mean = "mean" in image_spec and image_spec["mean"] is not None
    has_std = "std" in image_spec and image_spec["std"] is not None
    if has_mean != has_std:
        raise ValueError("Both image mean and std must be provided together")

    if has_mean and has_std:
        mean = image_spec["mean"]
        std = image_spec["std"]
        if not isinstance(mean, (list, tuple, np.ndarray)) or not isinstance(std, (list, tuple, np.ndarray)):
            raise ValueError("inputs.image mean and std must be sequences")
        arr_mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        arr_std = np.asarray(std, dtype=np.float32).reshape(-1)
        if arr_mean.shape[0] not in (1, channels):
            raise ValueError(
                f"inputs.image mean length ({arr_mean.shape[0]}) must match channel count ({channels}) or 1"
            )
        if arr_std.shape[0] not in (1, channels):
            raise ValueError(f"inputs.image std length ({arr_std.shape[0]}) must match channel count ({channels}) or 1")
        if arr_mean.shape[0] != arr_std.shape[0]:
            raise ValueError(
                f"inputs.image mean and std lengths must match ({arr_mean.shape[0]} != {arr_std.shape[0]})"
            )
        if not np.all(np.isfinite(arr_mean)):
            raise ValueError("All inputs.image mean values must be finite numbers")
        if not np.all(np.isfinite(arr_std)):
            raise ValueError("All inputs.image std values must be finite numbers")
        if np.any(arr_std <= 0.0):
            raise ValueError(f"All inputs.image std values must be strictly positive (> 0), got {std!r}")


def validate_normalization_stats(
    normalization: dict[str, Any],
    state_dim: int,
    action_dim: int,
) -> None:
    """Validate normalization dictionary according to the rebot-onnx-policy contract.

    - Both mean and std must be provided together (not half-specified).
    - Lengths must match state_dim / action_dim.
    - All values must be finite.
    - All std values must be strictly > 0.
    """
    has_state_mean = "state_mean" in normalization and normalization["state_mean"] is not None
    has_state_std = "state_std" in normalization and normalization["state_std"] is not None
    if has_state_mean != has_state_std:
        raise ValueError("Both state_mean and state_std must be provided together in normalization")
    if has_state_mean:
        sm = normalization["state_mean"]
        ss = normalization["state_std"]
        if not isinstance(sm, (list, tuple, np.ndarray)) or not isinstance(ss, (list, tuple, np.ndarray)):
            raise ValueError("state_mean and state_std must be sequences")
        arr_sm = np.asarray(sm, dtype=np.float32).reshape(-1)
        arr_ss = np.asarray(ss, dtype=np.float32).reshape(-1)
        if arr_sm.shape[0] != state_dim:
            raise ValueError(f"state_mean length ({arr_sm.shape[0]}) does not match state_dim ({state_dim})")
        if arr_ss.shape[0] != state_dim:
            raise ValueError(f"state_std length ({arr_ss.shape[0]}) does not match state_dim ({state_dim})")
        if not np.all(np.isfinite(arr_sm)):
            raise ValueError("All state_mean values must be finite")
        if not np.all(np.isfinite(arr_ss)):
            raise ValueError("All state_std values must be finite")
        if np.any(arr_ss <= 0.0):
            raise ValueError("All state_std values must be strictly positive (> 0)")

    has_action_mean = "action_mean" in normalization and normalization["action_mean"] is not None
    has_action_std = "action_std" in normalization and normalization["action_std"] is not None
    if has_action_mean != has_action_std:
        raise ValueError("Both action_mean and action_std must be provided together in normalization")
    if has_action_mean:
        am = normalization["action_mean"]
        astd = normalization["action_std"]
        if not isinstance(am, (list, tuple, np.ndarray)) or not isinstance(astd, (list, tuple, np.ndarray)):
            raise ValueError("action_mean and action_std must be sequences")
        arr_am = np.asarray(am, dtype=np.float32).reshape(-1)
        arr_astd = np.asarray(astd, dtype=np.float32).reshape(-1)
        if arr_am.shape[0] != action_dim:
            raise ValueError(f"action_mean length ({arr_am.shape[0]}) does not match action_dim ({action_dim})")
        if arr_astd.shape[0] != action_dim:
            raise ValueError(f"action_std length ({arr_astd.shape[0]}) does not match action_dim ({action_dim})")
        if not np.all(np.isfinite(arr_am)):
            raise ValueError("All action_mean values must be finite")
        if not np.all(np.isfinite(arr_astd)):
            raise ValueError("All action_std values must be finite")
        if np.any(arr_astd <= 0.0):
            raise ValueError("All action_std values must be strictly positive (> 0)")


def _require_pos_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{label} must be a positive integer (>= 1), got {val!r}")
    return int(val)


def _require_bounded_ms(val: Any, label: str, max_ms: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0 or val > int(max_ms):
        raise ValueError(f"{label} must be an integer in [1, {int(max_ms)}], got {val!r}")
    return int(val)


def _require_sha256_hex(val: Any, label: str) -> str:
    if not isinstance(val, str) or not _SHA256_HEX_RE.fullmatch(val.strip()):
        raise ValueError(f"{label} must be a 64-character SHA-256 hex digest, got {val!r}")
    return val.strip().lower()


def validate_vision_spec(vision_spec: Any, *, state_dim: int | None = None) -> dict[str, Any]:
    """Validate the ``vision`` section of a ``rebot-onnx-policy/v1`` manifest.

    Supports legacy ``top1_box_norm_v1`` (``source`` omitted or ``"detector"``) and
    Contract C ``video_embedding`` (``embedding_v1``), enforcing the width budget
    ``state_dim + embedding_dim * history_len <= 1024``.
    """
    if not isinstance(vision_spec, dict):
        raise ValueError(f"vision must be a dictionary, got {type(vision_spec).__name__}")

    source = vision_spec.get("source")
    layout = vision_spec.get("layout")

    if source in (None, "detector") and layout == TOP1_BOX_NORM_V1_LAYOUT:
        if state_dim is not None and state_dim + 6 > MAX_POLICY_INPUT_DIM:
            raise ValueError(
                f"Policy input width budget exceeded: state_dim ({state_dim}) + 6 > {MAX_POLICY_INPUT_DIM}"
            )
        return copy.deepcopy(vision_spec)

    if source != VIDEO_EMBEDDING_SOURCE and layout != EMBEDDING_V1_LAYOUT:
        raise ValueError(
            f"Unsupported vision specification (source={source!r}, layout={layout!r}); "
            f"expected layout={TOP1_BOX_NORM_V1_LAYOUT!r} or "
            f"(source={VIDEO_EMBEDDING_SOURCE!r}, layout={EMBEDDING_V1_LAYOUT!r})"
        )

    if source != VIDEO_EMBEDDING_SOURCE:
        raise ValueError(
            f"vision.source must be {VIDEO_EMBEDDING_SOURCE!r} when layout is {EMBEDDING_V1_LAYOUT!r}, "
            f"got {source!r}"
        )
    if layout != EMBEDDING_V1_LAYOUT:
        raise ValueError(
            f"vision.layout must be {EMBEDDING_V1_LAYOUT!r} when source is {VIDEO_EMBEDDING_SOURCE!r}, "
            f"got {layout!r}"
        )

    embedding_dim = _require_pos_int(vision_spec.get("embedding_dim"), "vision.embedding_dim")
    history_len = _require_pos_int(vision_spec.get("history_len"), "vision.history_len")
    max_staleness_ms = _require_bounded_ms(
        vision_spec.get("max_staleness_ms"), "vision.max_staleness_ms", int(MAX_EMBEDDING_STALENESS_MS)
    )
    max_window_span_ms = _require_bounded_ms(
        vision_spec.get("max_window_span_ms"), "vision.max_window_span_ms", int(MAX_EMBEDDING_WINDOW_SPAN_MS)
    )
    if history_len > 1 and max_window_span_ms < max_staleness_ms:
        raise ValueError(
            f"vision.max_window_span_ms ({max_window_span_ms}) must be >= "
            f"vision.max_staleness_ms ({max_staleness_ms}) when history_len > 1"
        )
    fps_budget_ms: int | None = None
    if vision_spec.get("fps_staleness_budget_ms") is not None:
        fps_budget_ms = _require_pos_int(vision_spec["fps_staleness_budget_ms"], "vision.fps_staleness_budget_ms")

    encoder_sha = _require_sha256_hex(
        vision_spec.get("encoder_artifact_sha256"), "vision.encoder_artifact_sha256"
    )
    preprocess_sha = _require_sha256_hex(
        vision_spec.get("preprocess_config_sha256"), "vision.preprocess_config_sha256"
    )

    if state_dim is not None:
        total_width = int(state_dim) + embedding_dim * history_len
        if total_width > MAX_POLICY_INPUT_DIM:
            raise ValueError(
                f"Policy input width budget exceeded: state_dim ({state_dim}) + "
                f"embedding_dim ({embedding_dim}) * history_len ({history_len}) = {total_width} "
                f"> {MAX_POLICY_INPUT_DIM}"
            )

    normalized: dict[str, Any] = copy.deepcopy(vision_spec)
    normalized["source"] = VIDEO_EMBEDDING_SOURCE
    normalized["layout"] = EMBEDDING_V1_LAYOUT
    normalized["embedding_dim"] = embedding_dim
    normalized["history_len"] = history_len
    normalized["max_staleness_ms"] = max_staleness_ms
    normalized["max_window_span_ms"] = max_window_span_ms
    if fps_budget_ms is not None:
        normalized["fps_staleness_budget_ms"] = fps_budget_ms
    normalized["encoder_artifact_sha256"] = encoder_sha
    normalized["preprocess_config_sha256"] = preprocess_sha

    if vision_spec.get("embedding_norm") is not None:
        emb_norm = vision_spec["embedding_norm"]
        if not isinstance(emb_norm, dict):
            raise ValueError(f"vision.embedding_norm must be a dictionary, got {type(emb_norm).__name__}")
        mean = emb_norm.get("mean")
        std = emb_norm.get("std")
        if mean is None or std is None:
            raise ValueError("vision.embedding_norm must provide both 'mean' and 'std'")
        if not isinstance(mean, (list, tuple, np.ndarray)) or not isinstance(std, (list, tuple, np.ndarray)):
            raise ValueError("vision.embedding_norm mean and std must be sequences")
        arr_mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        arr_std = np.asarray(std, dtype=np.float32).reshape(-1)
        for name, arr in (("mean", arr_mean), ("std", arr_std)):
            if arr.shape[0] != embedding_dim:
                raise ValueError(
                    f"vision.embedding_norm {name} length ({arr.shape[0]}) does not match "
                    f"embedding_dim ({embedding_dim})"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"All vision.embedding_norm {name} values must be finite")
        if np.any(arr_std <= 0.0):
            raise ValueError("All vision.embedding_norm std values must be strictly positive (> 0)")
        normalized["embedding_norm"] = {
            "mean": [float(v) for v in arr_mean.tolist()],
            "std": [float(v) for v in arr_std.tolist()],
        }

    return normalized


def validate_chunking_spec(chunking_spec: Any, *, action_dim: int | None = None) -> dict[str, Any]:
    """Validate the optional ``chunking`` section of a ``rebot-onnx-policy/v1`` manifest.

    Matches armd's ``parse_chunking_section`` limits:
    - ``chunk_size``: integer in ``1..=128`` (default ``1``); ``chunk_size * action_dim <= 1024``.
    - ``replan_every``: integer in ``1..=chunk_size`` (default ``chunk_size``).
    - ``temporal_ensemble_k``: finite ``f32`` in ``0.0..=100.0`` or omitted/``None``.
    """
    if not isinstance(chunking_spec, dict):
        raise ValueError(f"chunking must be a dictionary, got {type(chunking_spec).__name__}")

    raw_chunk_size = chunking_spec.get("chunk_size")
    if raw_chunk_size is None:
        chunk_size = 1
    else:
        if (
            isinstance(raw_chunk_size, bool)
            or not isinstance(raw_chunk_size, int)
            or not (1 <= raw_chunk_size <= MAX_CHUNK_SIZE)
        ):
            raise ValueError(
                f"chunking.chunk_size must be an integer in 1..={MAX_CHUNK_SIZE}, got {raw_chunk_size!r}"
            )
        chunk_size = int(raw_chunk_size)

    if action_dim is not None:
        total_out = chunk_size * int(action_dim)
        if total_out > MAX_POLICY_OUTPUT_DIM:
            raise ValueError(
                f"chunking.chunk_size * action_dim ({chunk_size} * {action_dim} = {total_out}) "
                f"exceeds budget ({MAX_POLICY_OUTPUT_DIM})"
            )

    raw_replan_every = chunking_spec.get("replan_every")
    if raw_replan_every is None:
        replan_every = chunk_size
    else:
        if (
            isinstance(raw_replan_every, bool)
            or not isinstance(raw_replan_every, int)
            or not (1 <= raw_replan_every <= chunk_size)
        ):
            raise ValueError(
                f"chunking.replan_every must be an integer in 1..={chunk_size}, got {raw_replan_every!r}"
            )
        replan_every = int(raw_replan_every)

    raw_k = chunking_spec.get("temporal_ensemble_k")
    temporal_ensemble_k: float | None = None
    if raw_k is not None:
        if isinstance(raw_k, bool) or not isinstance(raw_k, (int, float)):
            raise ValueError(
                f"chunking.temporal_ensemble_k must be a finite f32 in 0..={MAX_TEMPORAL_ENSEMBLE_K:g}, got {raw_k!r}"
            )
        fk = float(raw_k)
        with np.errstate(over="ignore", invalid="ignore"):
            fk32 = float(np.float32(fk))
        if (
            not math.isfinite(fk)
            or not math.isfinite(fk32)
            or not (0.0 <= fk <= MAX_TEMPORAL_ENSEMBLE_K)
            or not (0.0 <= fk32 <= MAX_TEMPORAL_ENSEMBLE_K)
        ):
            raise ValueError(
                f"chunking.temporal_ensemble_k must be a finite f32 in 0..={MAX_TEMPORAL_ENSEMBLE_K:g}, got {raw_k!r}"
            )
        temporal_ensemble_k = fk

    normalized: dict[str, Any] = {
        "chunk_size": chunk_size,
        "replan_every": replan_every,
    }
    if temporal_ensemble_k is not None:
        normalized["temporal_ensemble_k"] = temporal_ensemble_k
    return normalized


def validate_chunking_horizon(chunking_spec: dict[str, Any] | None, fps: float | int) -> None:
    """Validate that open-loop chunk horizon ``replan_every * (1000 / fps) <= 1000 ms``.

    Single-step policies (``chunk_size <= 1`` or ``chunking_spec is None``) are exempt.
    """
    if chunking_spec is None:
        return
    chunk_size = int(chunking_spec.get("chunk_size", 1))
    if chunk_size <= 1:
        return
    if isinstance(fps, bool) or not isinstance(fps, (int, float)):
        raise ValueError(f"chunking.replan_every horizon requires positive finite fps, got {fps!r}")
    fps_f = float(fps)
    if not math.isfinite(fps_f) or fps_f <= 0.0:
        raise ValueError(f"chunking.replan_every horizon requires positive finite fps, got {fps!r}")
    replan_every = int(chunking_spec.get("replan_every", chunk_size))
    if float(replan_every) * 1000.0 > MAX_OPEN_LOOP_HORIZON_MS * fps_f:
        horizon_ms = float(replan_every) * (1000.0 / fps_f)
        raise ValueError(
            f"chunking.replan_every ({replan_every}) at fps {fps_f:g} yields open-loop horizon "
            f"{horizon_ms:.1f} ms > {MAX_OPEN_LOOP_HORIZON_MS:g} ms"
        )


def validate_action_output_shape(shape: Any, *, action_dim: int, chunk_size: int = 1) -> tuple[int, ...]:
    """Validate ``outputs.action.shape`` against ``(action_dim, chunk_size)``.

    Matches armd: flattened ``[N]`` or ``[1, N]`` only, where ``N == chunk_size * action_dim``.
    Unflattened ``[K, D]`` and ``[1, K, D]`` shapes are rejected with instructions to export
    ``[1, K*D]``.
    """
    if not isinstance(shape, (list, tuple)) or len(shape) == 0:
        raise ValueError(f"outputs.action.shape must be a non-empty list of positive integers, got {shape!r}")
    dims: list[int] = []
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"outputs.action.shape elements must be positive integers, got {shape!r}")
        dims.append(int(dim))

    d = int(action_dim)
    k = int(chunk_size)
    expected_flat = k * d
    t_dims = tuple(dims)

    if t_dims in ((expected_flat,), (1, expected_flat)):
        return t_dims
    if k > 1 and t_dims in ((k, d), (1, k, d)):
        raise ValueError(
            f"outputs.action.shape {dims!r} is not supported; "
            f"export flattened [1, {expected_flat}] (chunk_size * action_dim)"
        )
    if k <= 1:
        raise ValueError(
            f"outputs.action.shape {dims!r} is incompatible with action_dim={d}; "
            f"expected [{expected_flat}] or [1, {expected_flat}]"
        )
    raise ValueError(
        f"outputs.action.shape {dims!r} is not supported; "
        f"export flattened [1, {expected_flat}] (or [{expected_flat}])"
    )


def _is_valid_onnx_batch_dim(dim: Any) -> bool:
    if isinstance(dim, bool):
        return False
    if isinstance(dim, int):
        return dim == 1
    return dim is None or isinstance(dim, str)


def _onnx_dim_matches(dim: Any, expected: int) -> bool:
    if isinstance(dim, bool):
        return False
    if isinstance(dim, int):
        return dim == expected
    return dim is None or isinstance(dim, str)


def is_unflattened_chunk_onnx_shape(shape: Sequence[Any], action_dim: int, chunk_size: int) -> bool:
    """Return True if ``shape`` is an unflattened ``[K, D]`` or ``[1, K, D]`` chunk tensor shape."""
    d = int(action_dim)
    k = int(chunk_size)
    if k <= 1:
        return False
    rank = len(shape)
    if rank == 2:
        return (
            isinstance(shape[0], int)
            and not isinstance(shape[0], bool)
            and shape[0] == k
            and _onnx_dim_matches(shape[1], d)
        )
    if rank == 3:
        return _is_valid_onnx_batch_dim(shape[0]) and _onnx_dim_matches(shape[1], k) and _onnx_dim_matches(shape[2], d)
    return False


def is_compatible_onnx_action_shape(shape: Sequence[Any], action_dim: int, chunk_size: int = 1) -> bool:
    """Return True if an ONNX Runtime output tensor shape is flattened ``[N]`` or ``[1, N]``."""
    expected_flat = int(action_dim) * int(chunk_size)
    rank = len(shape)
    if rank == 1:
        return _onnx_dim_matches(shape[0], expected_flat)
    if rank == 2:
        return _is_valid_onnx_batch_dim(shape[0]) and _onnx_dim_matches(shape[1], expected_flat)
    return False


def allowed_concrete_action_shapes(action_dim: int, chunk_size: int = 1) -> tuple[tuple[int, ...], ...]:
    """Allowed concrete NumPy output shapes for a single policy step: flattened ``(N,)`` or ``(1, N)``."""
    n = int(action_dim) * int(chunk_size)
    return ((n,), (1, n))


def format_expected_action_shapes(action_dim: int, chunk_size: int = 1) -> str:
    """Human-readable description of accepted concrete action output shapes."""
    n = int(action_dim) * int(chunk_size)
    return f"({n},) or (1, {n})"


@dataclass
class OnnxPolicyManifest:
    """Metadata manifest matching the rebot-onnx-policy/v1 contract."""

    format: str = ONNX_POLICY_FORMAT
    name: str = ""
    robot: str = "b601dm"
    fps: int = 30
    action_dim: int = 7
    unit_mode: str = "rad"
    model_file: str = "model.onnx"
    inputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    normalization: dict[str, list[float]] = field(default_factory=dict)
    description: str = ""
    action_space: str = "joint_positions"
    image_y_up: bool = False
    joint_names: tuple[str, ...] | None = None
    vision: dict[str, Any] | None = None
    chunking: dict[str, Any] | None = None
    residual: dict[str, Any] | None = None
    has_explicit_action_space: bool = field(default=True, repr=False, compare=False)
    has_explicit_unit_mode: bool = field(default=True, repr=False, compare=False)
    has_explicit_fps: bool = field(default=True, repr=False, compare=False)
    has_explicit_inputs: bool = field(default=True, repr=False, compare=False)
    has_explicit_outputs: bool = field(default=True, repr=False, compare=False)

    @property
    def is_residual(self) -> bool:
        return isinstance(self.residual, dict)

    @property
    def residual_spec(self) -> ResidualPolicySpec | None:
        if not isinstance(self.residual, dict):
            return None
        norm_raw = self.residual.get("normalization")
        norm = (
            ResidualActionNorm(
                action_mean=tuple(float(v) for v in norm_raw["action_mean"]),
                action_std=tuple(float(v) for v in norm_raw["action_std"]),
            )
            if isinstance(norm_raw, dict)
            else None
        )
        return ResidualPolicySpec(
            model_file=str(self.residual["model_file"]),
            scale=tuple(float(v) for v in self.residual["scale"]),
            max_residual=tuple(float(v) for v in self.residual["max_residual"]),
            input_includes_base_action=bool(self.residual["input_includes_base_action"]),
            normalization=norm,
        )

    @property
    def state_dim(self) -> int:
        state_spec = self.inputs.get("state") if isinstance(self.inputs, dict) else None
        shape = state_spec.get("shape", []) if isinstance(state_spec, dict) else []
        return int(shape[-1]) if shape else int(self.action_dim)

    @property
    def expected_base_input_dim(self) -> int:
        return self.state_dim + self.vision_dim

    @property
    def residual_expected_input_dim(self) -> int | None:
        spec = self.residual_spec
        if spec is None:
            return None
        return spec.expected_input_dim(self.expected_base_input_dim, self.action_dim)

    @property
    def is_video_embedding(self) -> bool:
        return isinstance(self.vision, dict) and self.vision.get("source") == VIDEO_EMBEDDING_SOURCE

    @property
    def vision_dim(self) -> int:
        if self.is_video_embedding:
            assert self.vision is not None
            return int(self.vision["embedding_dim"]) * int(self.vision["history_len"])
        if isinstance(self.vision, dict) and self.vision.get("layout") == TOP1_BOX_NORM_V1_LAYOUT:
            return 6
        return 0

    @property
    def chunk_size(self) -> int:
        if isinstance(self.chunking, dict):
            return int(self.chunking.get("chunk_size", 1))
        return 1

    @property
    def replan_every(self) -> int:
        if isinstance(self.chunking, dict):
            return int(self.chunking.get("replan_every", self.chunk_size))
        return 1

    @property
    def temporal_ensemble_k(self) -> float | None:
        if isinstance(self.chunking, dict):
            val = self.chunking.get("temporal_ensemble_k")
            return float(val) if val is not None else None
        return None

    @property
    def expected_output_dim(self) -> int:
        return int(self.action_dim) * self.chunk_size

    def to_dict(self) -> dict[str, Any]:
        """Convert manifest to a plain JSON-serializable dictionary."""
        excluded = {
            "has_explicit_action_space",
            "has_explicit_unit_mode",
            "has_explicit_fps",
            "has_explicit_inputs",
            "has_explicit_outputs",
            "joint_names",
            "vision",
            "chunking",
            "residual",
        }
        if not self.has_explicit_action_space:
            excluded.add("action_space")
        if not self.has_explicit_unit_mode:
            excluded.add("unit_mode")
        if not self.has_explicit_fps:
            excluded.add("fps")
        if not self.has_explicit_inputs:
            excluded.add("inputs")
        if not self.has_explicit_outputs:
            excluded.add("outputs")
        d = {k: v for k, v in asdict(self).items() if k not in excluded}
        if self.joint_names is not None:
            d["joint_names"] = list(self.joint_names)
        if self.vision is not None:
            d["vision"] = copy.deepcopy(self.vision)
        if self.chunking is not None:
            d["chunking"] = copy.deepcopy(self.chunking)
        if self.residual is not None:
            d["residual"] = copy.deepcopy(self.residual)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OnnxPolicyManifest:
        """Create and validate an OnnxPolicyManifest from a dictionary."""
        if not isinstance(data, dict):
            raise ValueError(f"Manifest data must be a dictionary, got {type(data).__name__}")

        fmt = data.get("format")
        if fmt != ONNX_POLICY_FORMAT:
            raise ValueError(f"Invalid format {fmt!r}, expected {ONNX_POLICY_FORMAT!r}")

        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"name must be a non-empty string, got {name!r}")

        robot = data.get("robot")
        if robot not in SUPPORTED_ROBOTS:
            raise ValueError(f"robot must be one of {SUPPORTED_ROBOTS}, got {robot!r}")

        has_explicit_fps = "fps" in data and data["fps"] is not None
        if has_explicit_fps:
            raw_fps = data["fps"]
            if isinstance(raw_fps, bool):
                raise ValueError(f"fps must be a positive integer, got {raw_fps!r}")
            if isinstance(raw_fps, int):
                if raw_fps <= 0:
                    raise ValueError(f"fps must be a positive integer, got {raw_fps!r}")
                fps = raw_fps
            elif isinstance(raw_fps, float):
                if not math.isfinite(raw_fps) or raw_fps <= 0.0 or not raw_fps.is_integer():
                    raise ValueError(f"fps must be a positive integer, got {raw_fps!r}")
                fps = int(raw_fps)
            else:
                raise ValueError(f"fps must be a positive integer, got {raw_fps!r}")
        else:
            fps = 30

        action_dim = data.get("action_dim", 7)
        if action_dim not in SUPPORTED_ACTION_DIMS:
            raise ValueError(f"action_dim must be one of {SUPPORTED_ACTION_DIMS}, got {action_dim!r}")

        has_explicit_unit_mode = "unit_mode" in data and data["unit_mode"] is not None
        if "unit_mode" in data:
            unit_mode = data["unit_mode"]
            if unit_mode not in SUPPORTED_UNIT_MODES:
                raise ValueError(f"unit_mode must be one of {SUPPORTED_UNIT_MODES}, got {unit_mode!r}")
        else:
            unit_mode = "rad"

        model_file = data.get("model_file", "model.onnx")
        if not isinstance(model_file, str) or not model_file.strip():
            raise ValueError(f"model_file must be a non-empty string, got {model_file!r}")
        model_path = Path(model_file)
        if model_path.is_absolute() or any(part == ".." for part in model_path.parts):
            raise ValueError(f"model_file must be a safe relative path, got {model_file!r}")

        has_explicit_inputs = "inputs" in data and data["inputs"] is not None
        if not has_explicit_inputs and is_rmlp_path(model_file):
            inputs: dict[str, Any] = {"state": {"name": "observation.state", "shape": [1, action_dim]}}
        else:
            inputs = data.get("inputs")
            if not isinstance(inputs, dict):
                raise ValueError("inputs must be a dictionary")
        if "state" not in inputs or not isinstance(inputs["state"], dict):
            raise ValueError("inputs must declare a 'state' dictionary")
        state_in = inputs["state"]
        if "name" not in state_in or not isinstance(state_in["name"], str) or not state_in["name"].strip():
            raise ValueError("inputs.state must have a non-empty 'name' string")
        if "shape" not in state_in or not isinstance(state_in["shape"], (list, tuple)):
            raise ValueError("inputs.state must have a 'shape' list")

        if "image" in inputs:
            validate_image_spec(inputs["image"])

        chunking_raw = data.get("chunking")
        chunking: dict[str, Any] | None = None
        if chunking_raw is not None:
            chunking = validate_chunking_spec(chunking_raw, action_dim=action_dim)
            if has_explicit_fps:
                validate_chunking_horizon(chunking, fps)
        chunk_size = int(chunking["chunk_size"]) if chunking is not None else 1

        has_explicit_outputs = "outputs" in data and data["outputs"] is not None
        if not has_explicit_outputs and is_rmlp_path(model_file):
            outputs: dict[str, Any] = {"action": {"name": "action", "shape": [1, action_dim * chunk_size]}}
        else:
            outputs = data.get("outputs")
            if not isinstance(outputs, dict):
                raise ValueError("outputs must be a dictionary")
        if "action" not in outputs or not isinstance(outputs["action"], dict):
            raise ValueError("outputs must declare an 'action' dictionary")
        act_out = outputs["action"]
        if "name" not in act_out or not isinstance(act_out["name"], str) or not act_out["name"].strip():
            raise ValueError("outputs.action must have a non-empty 'name' string")
        if "shape" not in act_out or not isinstance(act_out["shape"], (list, tuple)):
            raise ValueError("outputs.action must have a 'shape' list")
        validate_action_output_shape(act_out["shape"], action_dim=action_dim, chunk_size=chunk_size)

        if "io" in outputs:
            io_out = outputs["io"]
            if not isinstance(io_out, dict):
                raise ValueError("outputs.io must be a dictionary")
            if "name" not in io_out or not isinstance(io_out["name"], str) or not io_out["name"].strip():
                raise ValueError("outputs.io must have a non-empty 'name' string")
            if "channels" in io_out and not isinstance(io_out["channels"], (list, tuple)):
                raise ValueError("outputs.io channels must be a list")

        normalization = data.get("normalization", {})
        if not isinstance(normalization, dict):
            raise ValueError("normalization must be a dictionary")

        state_shape = state_in.get("shape", [])
        state_dim = int(state_shape[-1]) if state_shape else action_dim
        validate_normalization_stats(normalization, state_dim=state_dim, action_dim=action_dim)

        vision_raw = data.get("vision")
        vision: dict[str, Any] | None = None
        if vision_raw is not None:
            vision = validate_vision_spec(vision_raw, state_dim=state_dim)
            if vision.get("source") == VIDEO_EMBEDDING_SOURCE and "image" in inputs:
                raise ValueError("inputs.image cannot be combined with vision.source='video_embedding'")

        if "embedding" in inputs:
            emb_in = inputs["embedding"]
            if not isinstance(emb_in, dict):
                raise ValueError("inputs.embedding must be a dictionary")
            if "name" not in emb_in or not isinstance(emb_in["name"], str) or not emb_in["name"].strip():
                raise ValueError("inputs.embedding must have a non-empty 'name' string")
            if emb_in["name"].strip() == state_in["name"].strip():
                raise ValueError(
                    f"inputs.embedding name {emb_in['name']!r} must differ from inputs.state name"
                )
            emb_shape = emb_in.get("shape")
            if not isinstance(emb_shape, (list, tuple)) or len(emb_shape) < 2:
                raise ValueError("inputs.embedding must have a 'shape' list [1, ...]")
            for dim in emb_shape:
                if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
                    raise ValueError(f"inputs.embedding shape elements must be positive integers, got {emb_shape!r}")
            if emb_shape[0] != 1:
                raise ValueError(f"inputs.embedding batch dimension must be 1, got {emb_shape!r}")
            if vision is not None and vision.get("source") == VIDEO_EMBEDDING_SOURCE:
                expected_emb_numel = int(vision["embedding_dim"]) * int(vision["history_len"])
                if math.prod(int(d) for d in emb_shape[1:]) != expected_emb_numel:
                    raise ValueError(
                        f"inputs.embedding shape {emb_shape} does not match "
                        f"embedding_dim * history_len ({expected_emb_numel})"
                    )

        state_jn_raw = state_in.get("joint_names")
        top_jn_raw = data.get("joint_names")
        state_jn = _parse_joint_names(state_jn_raw, "inputs.state.joint_names") if state_jn_raw is not None else None
        top_jn = _parse_joint_names(top_jn_raw, "joint_names") if top_jn_raw is not None else None
        if state_jn is not None and top_jn is not None and state_jn != top_jn:
            raise ValueError(
                f"Conflicting joint_names between top-level {list(top_jn)!r} "
                f"and inputs.state.joint_names {list(state_jn)!r}"
            )
        joint_names = state_jn if state_jn is not None else top_jn
        if joint_names is not None and state_shape and len(joint_names) != state_dim:
            raise ValueError(f"joint_names length ({len(joint_names)}) does not match state_dim ({state_dim})")

        description = str(data.get("description", ""))
        has_explicit_action_space = "action_space" in data and data["action_space"] is not None
        if has_explicit_action_space:
            raw_as = data["action_space"]
            if not isinstance(raw_as, str) or not raw_as.strip():
                raise ValueError(f"action_space must be a non-empty string, got {raw_as!r}")
            action_space = raw_as.strip()
        elif "action_space" in data and data["action_space"] is None:
            raise ValueError("action_space must be a non-empty string, got None")
        else:
            action_space = "joint_positions"
        image_y_up = bool(data.get("image_y_up", False))

        vision_dim = 0
        if isinstance(vision, dict):
            if vision.get("source") == VIDEO_EMBEDDING_SOURCE:
                vision_dim = int(vision["embedding_dim"]) * int(vision["history_len"])
            elif vision.get("layout") == TOP1_BOX_NORM_V1_LAYOUT:
                vision_dim = 6

        residual_raw = data.get("residual")
        residual: dict[str, Any] | None = None
        if residual_raw is not None:
            validate_lexical_relative_path(model_file, "model_file")
            residual = validate_residual_spec(
                residual_raw,
                base_model_file=model_file,
                action_dim=action_dim,
                action_space=action_space,
                chunk_size=chunk_size,
                base_expected_input_dim=state_dim + vision_dim,
            )

        return cls(
            format=fmt,
            name=name,
            robot=robot,
            fps=fps,
            action_dim=action_dim,
            unit_mode=unit_mode,
            model_file=model_file,
            inputs=inputs,
            outputs=outputs,
            normalization=normalization,
            description=description,
            action_space=action_space,
            image_y_up=image_y_up,
            joint_names=joint_names,
            vision=vision,
            chunking=chunking,
            residual=residual,
            has_explicit_action_space=has_explicit_action_space,
            has_explicit_unit_mode=has_explicit_unit_mode,
            has_explicit_fps=has_explicit_fps,
            has_explicit_inputs=has_explicit_inputs,
            has_explicit_outputs=has_explicit_outputs,
        )

    def save(self, path: str | Path) -> Path:
        """Save manifest to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target


def validate_execution_contract(
    manifest: OnnxPolicyManifest,
    schema: Any,
    *,
    follower: str | None = None,
    strict: bool | None = None,
) -> None:
    """Validate an ONNX policy manifest against a live/target arm schema before execution.

    Always rejects non-``joint_positions`` action spaces, mismatched ``action_dim``,
    mismatched ``joint_names`` (when declared), and mismatched non-empty ``schema.profile_id``.
    In strict mode (default whenever ``follower not in ("mock", "sim")`` or ``strict=True``),
    additionally requires explicit ``action_space``, explicit ``unit_mode``, non-empty
    ``joint_names`` matching ``schema.joint_names`` in exact order, and a non-empty
    ``schema.profile_id`` matching ``manifest.robot`` via ``ROBOT_ALIASES``.
    """
    if manifest.action_space != "joint_positions":
        raise ValueError(
            f"ONNX policy {manifest.name!r} declares action_space={manifest.action_space!r}; "
            "only 'joint_positions' is supported by joint-servo execution"
        )

    schema_dof = getattr(schema, "dof", None)
    if schema_dof is not None and manifest.action_dim != int(schema_dof):
        raise ValueError(f"ONNX policy action_dim ({manifest.action_dim}) does not match arm DOF ({schema_dof})")

    schema_joint_names = tuple(getattr(schema, "joint_names", None) or ())
    if manifest.joint_names is not None:
        if not schema_joint_names:
            raise ValueError(
                f"ONNX policy {manifest.name!r} declares joint_names={list(manifest.joint_names)!r}, "
                "but arm schema does not report joint_names"
            )
        if tuple(manifest.joint_names) != schema_joint_names:
            raise ValueError(
                f"ONNX policy {manifest.name!r} joint_names {list(manifest.joint_names)!r} "
                f"do not match arm schema joint_names {list(schema_joint_names)!r}"
            )

    profile_id = getattr(schema, "profile_id", None)
    canon_profile = canonical_robot_id(profile_id)
    canon_robot = canonical_robot_id(manifest.robot)
    if canon_profile is not None and canon_robot != canon_profile:
        raise ValueError(
            f"ONNX policy {manifest.name!r} targets robot {manifest.robot!r} ({canon_robot}), "
            f"which does not match arm schema profile_id {profile_id!r} ({canon_profile})"
        )

    is_strict = (follower not in ("mock", "sim")) or bool(strict)
    if is_strict:
        if not manifest.has_explicit_action_space:
            raise ValueError(
                f"ONNX policy {manifest.name!r} must explicitly declare action_space='joint_positions' "
                f"for follower {follower or 'unknown'!r}"
            )
        if not manifest.has_explicit_unit_mode:
            raise ValueError(
                f"ONNX policy {manifest.name!r} must explicitly declare 'unit_mode' "
                f"for follower {follower or 'unknown'!r}"
            )
        if manifest.joint_names is None:
            raise ValueError(
                f"ONNX policy {manifest.name!r} must declare 'joint_names' "
                f"for follower {follower or 'unknown'!r}"
            )
        if canon_profile is None:
            raise ValueError(
                f"Arm schema must report a non-empty 'profile_id' to verify ONNX policy "
                f"{manifest.name!r} (robot={manifest.robot!r}) on follower {follower or 'unknown'!r}"
            )


def load_onnx_manifest(path: str | Path) -> OnnxPolicyManifest:
    """Load and validate an OnnxPolicyManifest from a policy directory or JSON file.

    Rejects directory traversal in ``model_file`` and verifies file existence when
    given a directory.
    """
    p = Path(path).resolve()
    if p.is_dir():
        manifest_file = p / "policy.json"
        policy_dir = p
    elif p.is_file():
        manifest_file = p
        policy_dir = p.parent
    else:
        raise FileNotFoundError(f"Path does not exist: {p}")

    if not manifest_file.is_file():
        raise FileNotFoundError(f"Policy manifest not found: {manifest_file}")

    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Failed to read {manifest_file}: {exc}") from exc

    manifest = OnnxPolicyManifest.from_dict(data)

    # Verify model_file does not escape policy_dir
    model_path = (policy_dir / manifest.model_file).resolve()
    try:
        model_path.relative_to(policy_dir)
    except ValueError:
        raise ValueError(f"model_file {manifest.model_file!r} resolves outside policy dir {policy_dir}") from None

    if p.is_dir() and not model_path.is_file():
        raise FileNotFoundError(f"Model file declared in manifest not found: {model_path}")

    if manifest.is_residual:
        assert manifest.residual is not None
        validate_residual_file_in_dir(
            policy_dir,
            manifest.model_file,
            str(manifest.residual["model_file"]),
            must_exist=p.is_dir(),
        )

    return manifest


def validate_policy_dir(path: str | Path, *, check_runtime: bool = True) -> OnnxPolicyManifest:
    """Validate that a directory contains a valid ONNX policy package.

    Loads manifest, verifies ``model_file`` exists within ``path`` and is non-empty,
    and when ``check_runtime=True`` and ``onnxruntime`` is installed, checks that
    declared inputs and outputs exist in the ONNX model.
    """
    dir_path = Path(path).resolve()
    if not dir_path.is_dir():
        raise ValueError(f"Not a directory: {dir_path}")

    manifest = load_onnx_manifest(dir_path)
    model_path = (dir_path / manifest.model_file).resolve()
    if dir_path not in model_path.parents:
        raise ValueError(f"Model file {manifest.model_file!r} escapes policy directory {dir_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file does not exist: {model_path}")
    if model_path.stat().st_size == 0:
        raise ValueError(f"Model file is empty: {model_path}")

    if manifest.is_residual:
        assert manifest.residual is not None
        res_path, _ = validate_residual_file_in_dir(
            dir_path,
            manifest.model_file,
            str(manifest.residual["model_file"]),
            must_exist=True,
        )
        if res_path.stat().st_size == 0:
            raise ValueError(f"Residual model file is empty: {res_path}")

    if not check_runtime or manifest.is_residual:
        return manifest

    try:
        import onnxruntime as ort
    except ImportError:
        ort = None

    if ort is not None:
        try:
            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ValueError(f"onnxruntime failed to load {model_path}: {exc}") from exc

        sess_in_names = {inp.name for inp in session.get_inputs()}
        sess_out_names = {out.name for out in session.get_outputs()}

        state_name = manifest.inputs["state"]["name"]
        if state_name not in sess_in_names:
            raise ValueError(f"Model inputs {sess_in_names} do not contain declared state input {state_name!r}")

        if "image" in manifest.inputs:
            img_name = manifest.inputs["image"]["name"]
            if img_name not in sess_in_names:
                raise ValueError(f"Model inputs {sess_in_names} do not contain declared image input {img_name!r}")

        if "embedding" in manifest.inputs:
            emb_name = manifest.inputs["embedding"]["name"]
            if emb_name not in sess_in_names:
                raise ValueError(f"Model inputs {sess_in_names} do not contain declared embedding input {emb_name!r}")

        action_name = manifest.outputs["action"]["name"]
        if action_name not in sess_out_names:
            raise ValueError(f"Model outputs {sess_out_names} do not contain declared action output {action_name!r}")

        if "io" in manifest.outputs:
            io_name = manifest.outputs["io"].get("name")
            if io_name and io_name not in sess_out_names:
                raise ValueError(f"Model outputs {sess_out_names} do not contain declared io output {io_name!r}")

    return manifest
