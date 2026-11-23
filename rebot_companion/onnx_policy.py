"""Unified ONNX Policy runtime, validator and scaffolder for reBot companion.

Contract specification: ``policy.json`` + ``model.onnx``.
Usable in both Python (onnxruntime) and browser / web cockpit (onnxruntime-web).
"""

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
    has_explicit_action_space: bool = field(default=True, repr=False, compare=False)
    has_explicit_unit_mode: bool = field(default=True, repr=False, compare=False)
    has_explicit_fps: bool = field(default=True, repr=False, compare=False)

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
            "joint_names",
            "vision",
            "chunking",
        }
        if not self.has_explicit_action_space:
            excluded.add("action_space")
        if not self.has_explicit_unit_mode:
            excluded.add("unit_mode")
        if not self.has_explicit_fps:
            excluded.add("fps")
        d = {k: v for k, v in asdict(self).items() if k not in excluded}
        if self.joint_names is not None:
            d["joint_names"] = list(self.joint_names)
        if self.vision is not None:
            d["vision"] = copy.deepcopy(self.vision)
        if self.chunking is not None:
            d["chunking"] = copy.deepcopy(self.chunking)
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
            has_explicit_action_space=has_explicit_action_space,
            has_explicit_unit_mode=has_explicit_unit_mode,
            has_explicit_fps=has_explicit_fps,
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

    if not check_runtime:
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


# ---------------------------------------------------------------------------
# Pure-Python Minimal ONNX Protobuf Wire-Format Serializer
# ---------------------------------------------------------------------------


def _encode_varint(value: int) -> bytes:
    """Encode an integer as a standard protobuf varint (64-bit safe)."""
    bits = value & 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = bits & 0x7F
        bits >>= 7
        if bits:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _encode_tag(field_number: int, wire_type: int) -> bytes:
    return _encode_varint((field_number << 3) | wire_type)


def _encode_int(field_number: int, val: int) -> bytes:
    return _encode_tag(field_number, 0) + _encode_varint(val)


def _encode_string(field_number: int, s: str) -> bytes:
    b = s.encode("utf-8")
    return _encode_tag(field_number, 2) + _encode_varint(len(b)) + b


def _encode_bytes(field_number: int, b: bytes) -> bytes:
    return _encode_tag(field_number, 2) + _encode_varint(len(b)) + b


def _encode_message(field_number: int, msg: bytes) -> bytes:
    return _encode_tag(field_number, 2) + _encode_varint(len(msg)) + msg


def _make_dim(d: int | str) -> bytes:
    # Dimension: 1=dim_value (int64), 2=dim_param (string)
    if isinstance(d, int):
        return _encode_int(1, d)
    return _encode_string(2, str(d))


def _make_shape(dims: Sequence[int | str]) -> bytes:
    # TensorShapeProto: repeated Dimension dim = 1
    return b"".join(_encode_message(1, _make_dim(d)) for d in dims)


def _make_tensor_type(elem_type: int, dims: Sequence[int | str]) -> bytes:
    # TypeProto.Tensor: elem_type=1, shape=2
    t = _encode_int(1, elem_type) + _encode_message(2, _make_shape(dims))
    # TypeProto: tensor_type = 1
    return _encode_message(1, t)


def _make_value_info(name: str, elem_type: int, dims: Sequence[int | str]) -> bytes:
    # ValueInfoProto: name=1, type=2
    return _encode_string(1, name) + _encode_message(2, _make_tensor_type(elem_type, dims))


def _make_tensor(name: str, array: np.ndarray) -> bytes:
    # TensorProto: dims=1, data_type=2 (FLOAT=1), name=8, raw_data=9
    arr_f32 = np.ascontiguousarray(array, dtype=np.float32)
    b_dims = b"".join(_encode_int(1, int(d)) for d in arr_f32.shape)
    b_dtype = _encode_int(2, 1)  # FLOAT
    b_name = _encode_string(8, name)
    b_raw = _encode_bytes(9, arr_f32.tobytes())
    return b_dims + b_dtype + b_name + b_raw


def _make_node(op_type: str, inputs: Sequence[str], outputs: Sequence[str], name: str = "") -> bytes:
    # NodeProto: input=1, output=2, name=3, op_type=4
    parts = []
    for inp in inputs:
        parts.append(_encode_string(1, inp))
    for out in outputs:
        parts.append(_encode_string(2, out))
    if name:
        parts.append(_encode_string(3, name))
    parts.append(_encode_string(4, op_type))
    return b"".join(parts)


def build_linear_onnx_bytes(
    input_name: str,
    output_name: str,
    weight: np.ndarray,
    bias: np.ndarray,
    ir_version: int = 8,
    opset_version: int = 13,
) -> bytes:
    """Build a minimal valid ONNX ModelProto bytes representing ``output = input @ weight + bias``.

    Uses ONLY Python standard library + numpy with zero dependency on the onnx or torch
    packages. Produces a ModelProto compatible with both onnxruntime and onnxruntime-web.

    Args:
        input_name: Name of the input tensor (e.g. "observation.state").
        output_name: Name of the output tensor (e.g. "action").
        weight: 2D numpy array of shape (in_dim, out_dim).
        bias: 1D numpy array of shape (out_dim,).
        ir_version: ONNX IR version (default 8).
        opset_version: ONNX operator set version (default 13).
    """
    w = np.asarray(weight, dtype=np.float32)
    b = np.asarray(bias, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"weight must be a 2D array, got shape {w.shape}")
    in_dim, out_dim = w.shape
    if b.ndim == 2 and b.shape[0] == 1:
        b = b.squeeze(0)
    if b.ndim != 1 or b.shape[0] != out_dim:
        raise ValueError(f"bias shape must match out_dim {out_dim}, got {b.shape}")

    t_w = _make_tensor("W_weight", w)
    t_b = _make_tensor("B_bias", b)

    node_matmul = _make_node("MatMul", [input_name, "W_weight"], ["linear_mm_out"], "node_matmul")
    node_add = _make_node("Add", ["linear_mm_out", "B_bias"], [output_name], "node_add")

    vi_in = _make_value_info(input_name, 1, [1, in_dim])
    vi_out = _make_value_info(output_name, 1, [1, out_dim])

    # GraphProto: node=1, name=2, initializer=5, input=11, output=12
    graph_parts = [
        _encode_message(1, node_matmul),
        _encode_message(1, node_add),
        _encode_string(2, "linear_policy_graph"),
        _encode_message(5, t_w),
        _encode_message(5, t_b),
        _encode_message(11, vi_in),
        _encode_message(12, vi_out),
    ]
    graph = b"".join(graph_parts)

    # OperatorSetIdProto: domain=1, version=2
    opset = _encode_string(1, "") + _encode_int(2, opset_version)

    # ModelProto: ir_version=1, producer_name=2, graph=7, opset_import=8
    model = (
        _encode_int(1, ir_version)
        + _encode_string(2, "rebot-companion")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )
    return model


def _build_multimodal_linear_onnx_bytes(
    state_input_name: str,
    image_input_name: str,
    output_name: str,
    action_dim: int,
    image_shape: tuple[int, int, int] = (3, 224, 224),
    image_layout: str = "NCHW",
    ir_version: int = 8,
    opset_version: int = 13,
) -> bytes:
    """Build a minimal valid multimodal ONNX ModelProto bytes with state and wrist image.

    Graph (NCHW):
        state_mm = MatMul(state, I)
        gap_out = GlobalAveragePool(image)
        flat_out = Flatten(gap_out)
        img_mm = MatMul(flat_out, zeros)
        state_b = Add(state_mm, zeros)
        action = Add(state_b, img_mm)

    Graph (NHWC):
        state_mm = MatMul(state, I)
        flat_out = Flatten(image)
        img_mm = MatMul(flat_out, zeros)
        state_b = Add(state_mm, zeros)
        action = Add(state_b, img_mm)
    """
    w_state = np.eye(action_dim, dtype=np.float32)
    b_state = np.zeros(action_dim, dtype=np.float32)

    is_nhwc = image_layout.upper() == "NHWC"
    if is_nhwc:
        in_img_features = int(np.prod(image_shape))
        w_img = np.zeros((in_img_features, action_dim), dtype=np.float32)
    else:
        w_img = np.zeros((image_shape[0], action_dim), dtype=np.float32)

    t_w = _make_tensor("W_state", w_state)
    t_b = _make_tensor("B_state", b_state)
    t_w_img = _make_tensor("W_img", w_img)

    n_state_mm = _make_node("MatMul", [state_input_name, "W_state"], ["state_mm"], "n_state_mm")
    if is_nhwc:
        n_flat = _make_node("Flatten", [image_input_name], ["flat_out"], "n_flat")
        img_nodes = [n_flat]
    else:
        n_gap = _make_node("GlobalAveragePool", [image_input_name], ["gap_out"], "n_gap")
        n_flat = _make_node("Flatten", ["gap_out"], ["flat_out"], "n_flat")
        img_nodes = [n_gap, n_flat]
    n_img_mm = _make_node("MatMul", ["flat_out", "W_img"], ["img_mm"], "n_img_mm")
    n_state_b = _make_node("Add", ["state_mm", "B_state"], ["state_b"], "n_state_b")
    n_out = _make_node("Add", ["state_b", "img_mm"], [output_name], "n_out")

    vi_state = _make_value_info(state_input_name, 1, [1, action_dim])
    vi_image = _make_value_info(image_input_name, 1, [1, *image_shape])
    vi_out = _make_value_info(output_name, 1, [1, action_dim])

    graph_parts = [
        _encode_message(1, n_state_mm),
        *[_encode_message(1, node) for node in img_nodes],
        _encode_message(1, n_img_mm),
        _encode_message(1, n_state_b),
        _encode_message(1, n_out),
        _encode_string(2, "multimodal_policy_graph"),
        _encode_message(5, t_w),
        _encode_message(5, t_b),
        _encode_message(5, t_w_img),
        _encode_message(11, vi_state),
        _encode_message(11, vi_image),
        _encode_message(12, vi_out),
    ]
    graph = b"".join(graph_parts)
    opset = _encode_string(1, "") + _encode_int(2, opset_version)

    model = (
        _encode_int(1, ir_version)
        + _encode_string(2, "rebot-companion")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )
    return model


def resolve_scaffold_joint_names(
    joint_names: Sequence[str] | None,
    host: str | None,
    action_dim: int,
    *,
    transport: Any = None,
) -> tuple[str, ...]:
    """``joint_names`` for a scaffolded policy: given explicitly, or read from armd's observation schema."""
    if joint_names is not None and host is not None:
        raise ValueError("pass either joint_names or host, not both")
    source = "joint_names"
    if joint_names is None:
        if host is None:
            raise ValueError(
                "joint_names is required for a policy package (armd refuses one without them): pass "
                "joint_names=[...] in armd's joint order, or host=<armd address> to read them from "
                "GET /api/v1/observation/schema (rebot-scene init --kind policy --host / --joint-names)"
            )
        from rebot._http import host_url
        from rebot.client import ArmdClient

        url = host_url("http", host, 8765)
        joint_names = ArmdClient(url, transport=transport).get_schema().joint_names
        source = f"armd at {url}"
        if not joint_names:
            raise ValueError(f"{source} reports no joint_names in its observation schema")
    names = _parse_joint_names(list(joint_names), "joint_names")
    if len(names) != action_dim:
        raise ValueError(f"{source} gives {len(names)} joint names, but action_dim is {action_dim}")
    return names


def scaffold_onnx_policy(
    target_dir: str | Path,
    policy_id: str,
    action_dim: int = 7,
    robot: str = "b601dm",
    include_image: bool = False,
    overwrite: bool = False,
    image_layout: str = "NCHW",
    *,
    joint_names: Sequence[str] | None = None,
    host: str | None = None,
    transport: Any = None,
) -> Path:
    """Scaffold a new valid ONNX policy package directory with ``policy.json`` and ``model.onnx``.

    ``policy.json`` always carries ``joint_names`` (armd rc12 refuses a policy without them): pass them
    (armd's joint order, as in ``GET /api/v1/observation/schema``) or ``host`` to read them from that armd.
    Without either, or with a count other than ``action_dim``, it raises ``ValueError``.

    Args:
        target_dir: Directory where the policy package will be created.
        policy_id: Unique identifier / name for the policy.
        action_dim: Number of action degrees of freedom (6 or 7).
        robot: Target robot ("b601dm" or "so-arm101").
        include_image: Whether to wire a wrist camera image input into the manifest and model.
        overwrite: Whether to overwrite existing files if target_dir exists.
        image_layout: Tensor layout for the image input ("NCHW" or "NHWC").
        joint_names: Joint names in armd's order, one per action dimension.
        host: armd address (``192.168.42.1``, ``host:port`` or a URL) to read ``joint_names`` from instead.
        transport: HTTP transport for ``host`` (tests).

    Returns:
        The Path to the created policy directory.
    """
    names = resolve_scaffold_joint_names(joint_names, host, action_dim, transport=transport)
    dest = Path(target_dir).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Target directory {dest} already exists and overwrite is False")

    dest.mkdir(parents=True, exist_ok=True)

    state_input_name = "observation.state"
    image_input_name = "observation.images.wrist"
    action_output_name = "action"

    inputs: dict[str, dict[str, Any]] = {
        "state": {
            "name": state_input_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        }
    }
    if include_image:
        layout_upper = image_layout.upper()
        if layout_upper not in ("NCHW", "NHWC"):
            raise ValueError(f"image_layout must be 'NCHW' or 'NHWC', got {image_layout!r}")
        shape = [1, 3, 224, 224] if layout_upper == "NCHW" else [1, 224, 224, 3]
        inputs["image"] = {
            "name": image_input_name,
            "shape": shape,
            "dtype": "float32",
            "layout": layout_upper,
            "scale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        }

    outputs: dict[str, dict[str, Any]] = {
        "action": {
            "name": action_output_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        }
    }

    manifest = OnnxPolicyManifest(
        format=ONNX_POLICY_FORMAT,
        name=policy_id,
        robot=robot,
        fps=30,
        action_dim=action_dim,
        unit_mode="rad",
        model_file="model.onnx",
        inputs=inputs,
        outputs=outputs,
        normalization={},
        description=f"Scaffolded ONNX policy {policy_id}",
        joint_names=names,
    )
    manifest.save(dest / "policy.json")

    if include_image:
        onnx_bytes = _build_multimodal_linear_onnx_bytes(
            state_input_name=state_input_name,
            image_input_name=image_input_name,
            output_name=action_output_name,
            action_dim=action_dim,
            image_shape=(3, 224, 224) if layout_upper == "NCHW" else (224, 224, 3),
            image_layout=layout_upper,
        )
    else:
        w = np.eye(action_dim, dtype=np.float32)
        b = np.zeros(action_dim, dtype=np.float32)
        onnx_bytes = build_linear_onnx_bytes(state_input_name, action_output_name, w, b)

    (dest / "model.onnx").write_bytes(onnx_bytes)
    return dest


DEFAULT_CLOSED_LOOP_TARGET_Q = [0.08, -0.35, 0.55, 0.0, 1.15, 0.0, 0.0]
DEFAULT_CLOSED_LOOP_W_IMG = np.array(
    [
        [0.02, -0.02, 0.01, 0.0, 0.01, 0.0, 0.0],
        [-0.03, 0.03, 0.02, 0.0, -0.02, 0.0, 0.0],
        [0.01, -0.01, 0.0, 0.0, 0.01, 0.0, 0.0],
    ],
    dtype=np.float32,
)


def build_closed_loop_multimodal_onnx_bytes(
    state_input_name: str = "observation.state",
    image_input_name: str = "observation.images.wrist",
    output_name: str = "action",
    action_dim: int = 7,
    target_q: Sequence[float] | None = None,
    state_gain: float = 0.88,
    image_layout: str = "NCHW",
    image_hw: tuple[int, int] = (64, 64),
    w_img: np.ndarray | None = None,
    ir_version: int = 8,
    opset_version: int = 13,
) -> bytes:
    """Build an ONNX ModelProto for closed-loop contraction + camera control.

    The model computes:
        action = state @ W_state + B_state + image_features @ W_img
    where W_state = state_gain * I, B_state = (1.0 - state_gain) * target_q.
    """
    if target_q is None:
        target_arr = np.array(DEFAULT_CLOSED_LOOP_TARGET_Q[:action_dim], dtype=np.float32)
    else:
        target_arr = np.asarray(target_q, dtype=np.float32).reshape(-1)
        if target_arr.shape[0] != action_dim:
            raise ValueError(f"target_q length ({target_arr.shape[0]}) must match action_dim ({action_dim})")

    w_state = (float(state_gain) * np.eye(action_dim)).astype(np.float32)
    b_state = ((1.0 - float(state_gain)) * target_arr).astype(np.float32)

    if w_img is None:
        base_w_img = DEFAULT_CLOSED_LOOP_W_IMG[:, :action_dim]
    else:
        base_w_img = np.asarray(w_img, dtype=np.float32)

    layout = image_layout.upper()
    h, w = int(image_hw[0]), int(image_hw[1])
    is_nhwc = layout == "NHWC"

    if is_nhwc:
        img_shape = (h, w, 3)
        w_img_tensor = np.tile(base_w_img / float(h * w), (h * w, 1)).astype(np.float32)
    else:
        img_shape = (3, h, w)
        w_img_tensor = base_w_img.astype(np.float32)

    t_w = _make_tensor("W_state", w_state)
    t_b = _make_tensor("B_state", b_state)
    t_w_img = _make_tensor("W_img", w_img_tensor)

    n_state_mm = _make_node("MatMul", [state_input_name, "W_state"], ["state_mm"], "n_state_mm")
    if is_nhwc:
        n_flat = _make_node("Flatten", [image_input_name], ["flat_out"], "n_flat")
        img_nodes = [n_flat]
    else:
        n_gap = _make_node("GlobalAveragePool", [image_input_name], ["gap_out"], "n_gap")
        n_flat = _make_node("Flatten", ["gap_out"], ["flat_out"], "n_flat")
        img_nodes = [n_gap, n_flat]
    n_img_mm = _make_node("MatMul", ["flat_out", "W_img"], ["img_mm"], "n_img_mm")
    n_state_b = _make_node("Add", ["state_mm", "B_state"], ["state_b"], "n_state_b")
    n_out = _make_node("Add", ["state_b", "img_mm"], [output_name], "n_out")

    vi_state = _make_value_info(state_input_name, 1, [1, action_dim])
    vi_image = _make_value_info(image_input_name, 1, [1, *img_shape])
    vi_out = _make_value_info(output_name, 1, [1, action_dim])

    graph_parts = [
        _encode_message(1, n_state_mm),
        *[_encode_message(1, node) for node in img_nodes],
        _encode_message(1, n_img_mm),
        _encode_message(1, n_state_b),
        _encode_message(1, n_out),
        _encode_string(2, "closed_loop_multimodal_policy_graph"),
        _encode_message(5, t_w),
        _encode_message(5, t_b),
        _encode_message(5, t_w_img),
        _encode_message(11, vi_state),
        _encode_message(11, vi_image),
        _encode_message(12, vi_out),
    ]
    graph = b"".join(graph_parts)
    opset = _encode_string(1, "") + _encode_int(2, opset_version)

    model = (
        _encode_int(1, ir_version)
        + _encode_string(2, "rebot-companion")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )
    return model


def scaffold_closed_loop_demo_policy(
    target_dir: str | Path,
    policy_id: str = "pcb_visual_servo",
    action_dim: int = 7,
    robot: str = "b601dm",
    target_q: Sequence[float] | None = None,
    state_gain: float = 0.88,
    image_layout: str = "NCHW",
    image_hw: tuple[int, int] = (64, 64),
    overwrite: bool = False,
) -> Path:
    """Scaffold a Level-5 closed-loop multimodal policy with camera and proprioceptive state inputs."""
    dest = Path(target_dir).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Target directory {dest} already exists and overwrite is False")

    dest.mkdir(parents=True, exist_ok=True)

    state_input_name = "observation.state"
    image_input_name = "observation.images.wrist"
    action_output_name = "action"

    layout_upper = image_layout.upper()
    if layout_upper not in ("NCHW", "NHWC"):
        raise ValueError(f"image_layout must be 'NCHW' or 'NHWC', got {image_layout!r}")
    h, w = int(image_hw[0]), int(image_hw[1])
    shape = [1, 3, h, w] if layout_upper == "NCHW" else [1, h, w, 3]

    inputs: dict[str, dict[str, Any]] = {
        "state": {
            "name": state_input_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        },
        "image": {
            "name": image_input_name,
            "shape": shape,
            "dtype": "float32",
            "layout": layout_upper,
            "scale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
    }

    outputs: dict[str, dict[str, Any]] = {
        "action": {
            "name": action_output_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        }
    }

    manifest = OnnxPolicyManifest(
        format=ONNX_POLICY_FORMAT,
        name=policy_id,
        robot=robot,
        fps=30,
        action_dim=action_dim,
        unit_mode="rad",
        model_file="model.onnx",
        inputs=inputs,
        outputs=outputs,
        normalization={},
        description=f"Closed-loop Level 5 multimodal policy {policy_id}",
    )
    manifest.save(dest / "policy.json")

    onnx_bytes = build_closed_loop_multimodal_onnx_bytes(
        state_input_name=state_input_name,
        image_input_name=image_input_name,
        output_name=action_output_name,
        action_dim=action_dim,
        target_q=target_q,
        state_gain=state_gain,
        image_layout=layout_upper,
        image_hw=(h, w),
    )
    (dest / "model.onnx").write_bytes(onnx_bytes)
    return dest


def build_pcb_visual_servo_onnx_bytes(
    image_input_name: str = "observation.images.policy_cam",
    state_input_name: str = "observation.state",
    output_name: str = "action",
    action_dim: int = 7,
    cam_pos: tuple[float, float, float] = (0.23, -0.14, 0.34),
    fovy_deg: float = 45.0,
    plane_z: float = 0.011,
    image_hw: tuple[int, int] = (64, 64),
    image_y_up: bool = False,
    ir_version: int = 8,
    opset_version: int = 13,
) -> bytes:
    """Build an opset-13 ONNX ModelProto computing spatial visual-servo target from policy_cam.

    Computes:
      1) Green-excess per-pixel mask via 1x1 Conv (W=[[-0.6, 1.0, -0.6]], B=[-0.06]) -> Relu -> Flatten -> [1, 4096].
      2) Metric spatial coordinates from camera extrinsics:
         d = cam_z - plane_z = 0.34 - 0.011 = 0.329 m.
         S = d * tan(fovy / 2) = 0.13627638 m.
         dx = (col - 31.5) / 32.0 * S.
         dy = (31.5 - row) / 32.0 * S (when image_y_up is False).
         Centroid = (sum(M * dx) / (sum(M) + eps), sum(M * dy) / (sum(M) + eps)).
      3) Cartesian target [cam_x + dx, cam_y + dy, plane_z, 0, 0, 0, 1.0].
      4) Adds state @ 0 to link observation.state without altering action.
    """
    h, w = int(image_hw[0]), int(image_hw[1])
    n_pixels = h * w
    cam_x, cam_y, cam_z = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
    d = cam_z - float(plane_z)
    fovy_rad = math.radians(float(fovy_deg))
    s_half = d * math.tan(fovy_rad / 2.0)

    cols = np.tile(np.arange(w, dtype=np.float32), h)
    rows = np.repeat(np.arange(h, dtype=np.float32), w)

    half_w = float(w) / 2.0
    half_h = float(h) / 2.0
    dx_grid = ((cols - (half_w - 0.5)) / half_w * s_half).astype(np.float32)
    if image_y_up:
        dy_grid = ((rows - (half_h - 0.5)) / half_h * s_half).astype(np.float32)
    else:
        dy_grid = (((half_h - 0.5) - rows) / half_h * s_half).astype(np.float32)

    w_uv = np.column_stack([dx_grid, dy_grid]).astype(np.float32)
    w_ones = np.ones((n_pixels, 1), dtype=np.float32)

    # Conv 1x1: W=[1, 3, 1, 1], B=[1]
    w_conv = np.array([[[[-0.6]], [[1.0]], [[-0.6]]]], dtype=np.float32)
    b_conv = np.array([-0.06], dtype=np.float32)

    eps_val = np.array([[1e-6]], dtype=np.float32)

    w_act = np.zeros((2, action_dim), dtype=np.float32)
    w_act[0, 0] = 1.0
    w_act[1, 1] = 1.0

    b_act = np.zeros((action_dim,), dtype=np.float32)
    b_act[0] = cam_x
    b_act[1] = cam_y
    if action_dim > 2:
        b_act[2] = float(plane_z)
    if action_dim > 6:
        b_act[6] = 1.0  # vacuum tool activate

    w_state = np.zeros((action_dim, action_dim), dtype=np.float32)

    t_w_conv = _make_tensor("W_conv", w_conv)
    t_b_conv = _make_tensor("B_conv", b_conv)
    t_w_uv = _make_tensor("W_uv", w_uv)
    t_w_ones = _make_tensor("W_ones", w_ones)
    t_eps = _make_tensor("Eps", eps_val)
    t_w_act = _make_tensor("W_act", w_act)
    t_b_act = _make_tensor("B_act", b_act)
    t_w_state = _make_tensor("W_state", w_state)

    n_conv = _make_node("Conv", [image_input_name, "W_conv", "B_conv"], ["conv_out"], "n_conv")
    n_relu = _make_node("Relu", ["conv_out"], ["relu_out"], "n_relu")
    n_flat = _make_node("Flatten", ["relu_out"], ["M_flat"], "n_flat")

    n_num = _make_node("MatMul", ["M_flat", "W_uv"], ["dxy_num"], "n_num")
    n_den = _make_node("MatMul", ["M_flat", "W_ones"], ["den_raw"], "n_den")
    n_den_eps = _make_node("Add", ["den_raw", "Eps"], ["den_safe"], "n_den_eps")
    n_dxy = _make_node("Div", ["dxy_num", "den_safe"], ["dxy"], "n_dxy")

    n_act_mm = _make_node("MatMul", ["dxy", "W_act"], ["act_xy_dim"], "n_act_mm")
    n_act_base = _make_node("Add", ["act_xy_dim", "B_act"], ["act_base"], "n_act_base")

    n_state_mm = _make_node("MatMul", [state_input_name, "W_state"], ["state_dummy"], "n_state_mm")
    n_action = _make_node("Add", ["act_base", "state_dummy"], [output_name], "n_action")

    vi_img = _make_value_info(image_input_name, 1, [1, 3, h, w])
    vi_state = _make_value_info(state_input_name, 1, [1, action_dim])
    vi_action = _make_value_info(output_name, 1, [1, action_dim])

    graph_parts = [
        _encode_message(1, n_conv),
        _encode_message(1, n_relu),
        _encode_message(1, n_flat),
        _encode_message(1, n_num),
        _encode_message(1, n_den),
        _encode_message(1, n_den_eps),
        _encode_message(1, n_dxy),
        _encode_message(1, n_act_mm),
        _encode_message(1, n_act_base),
        _encode_message(1, n_state_mm),
        _encode_message(1, n_action),
        _encode_string(2, "pcb_visual_servo_graph"),
        _encode_message(5, t_w_conv),
        _encode_message(5, t_b_conv),
        _encode_message(5, t_w_uv),
        _encode_message(5, t_w_ones),
        _encode_message(5, t_eps),
        _encode_message(5, t_w_act),
        _encode_message(5, t_b_act),
        _encode_message(5, t_w_state),
        _encode_message(11, vi_img),
        _encode_message(11, vi_state),
        _encode_message(12, vi_action),
    ]
    graph = b"".join(graph_parts)
    opset = _encode_string(1, "") + _encode_int(2, opset_version)

    return (
        _encode_int(1, ir_version)
        + _encode_string(2, "rebot-companion")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )


def scaffold_pcb_visual_servo_policy(
    target_dir: str | Path,
    policy_id: str = "pcb_visual_servo",
    action_dim: int = 7,
    robot: str = "b601dm",
    cam_pos: tuple[float, float, float] = (0.23, -0.14, 0.34),
    fovy_deg: float = 45.0,
    plane_z: float = 0.011,
    image_hw: tuple[int, int] = (64, 64),
    image_y_up: bool = False,
    overwrite: bool = False,
) -> Path:
    """Scaffold a visual-servo policy estimating PCB world centroid from overhead camera."""
    dest = Path(target_dir).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Target directory {dest} already exists and overwrite is False")

    dest.mkdir(parents=True, exist_ok=True)

    image_input_name = "observation.images.policy_cam"
    state_input_name = "observation.state"
    action_output_name = "action"

    h, w = int(image_hw[0]), int(image_hw[1])
    inputs: dict[str, dict[str, Any]] = {
        "state": {
            "name": state_input_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        },
        "image": {
            "name": image_input_name,
            "shape": [1, 3, h, w],
            "dtype": "float32",
            "layout": "NCHW",
            "scale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
    }

    outputs: dict[str, dict[str, Any]] = {
        "action": {
            "name": action_output_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        }
    }

    manifest = OnnxPolicyManifest(
        format=ONNX_POLICY_FORMAT,
        name=policy_id,
        robot=robot,
        fps=30,
        action_dim=action_dim,
        unit_mode="rad",
        model_file="model.onnx",
        inputs=inputs,
        outputs=outputs,
        normalization={},
        description=f"Overhead visual servo policy {policy_id} for PCB centroid alignment",
        action_space="cartesian_xy_target",
        image_y_up=image_y_up,
    )
    manifest.save(dest / "policy.json")

    onnx_bytes = build_pcb_visual_servo_onnx_bytes(
        image_input_name=image_input_name,
        state_input_name=state_input_name,
        output_name=action_output_name,
        action_dim=action_dim,
        cam_pos=cam_pos,
        fovy_deg=fovy_deg,
        plane_z=plane_z,
        image_hw=(h, w),
        image_y_up=image_y_up,
    )
    (dest / "model.onnx").write_bytes(onnx_bytes)
    return dest


def export_pytorch_to_onnx(
    model: Any,
    dummy_inputs: Any,
    output_path: str | Path,
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    dynamic_axes: dict[str, Any] | None = None,
    opset_version: int = 13,
    **kwargs: Any,
) -> Path:
    """Export a PyTorch model to an ONNX file.

    Requires PyTorch. Lazy imports torch so importing this module never requires PyTorch.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(f"PyTorch is required for ONNX export: {exc}") from exc

    dest = Path(output_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_inputs,
        str(dest),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        **kwargs,
    )
    return dest
