"""Export LeRobot v3.0 datasets and models into ``rebot-onnx-policy/v1`` packages.

Provides zero-PyTorch-dependency ONNX packaging from LeRobot ``meta/info.json`` and
``meta/stats.json``, optional PyTorch export + numerical parity verification when
``torch`` is installed, and the ``rebot-policy-export`` CLI entry point.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .onnx_policy import (
    ONNX_POLICY_FORMAT,
    SUPPORTED_ACTION_DIMS,
    SUPPORTED_ROBOTS,
    SUPPORTED_UNIT_MODES,
    VIDEO_EMBEDDING_SOURCE,
    OnnxPolicyManifest,
    _is_valid_onnx_batch_dim,
    _onnx_dim_matches,
    _parse_joint_names,
    allowed_concrete_action_shapes,
    canonical_robot_id,
    export_pytorch_to_onnx,
    format_expected_action_shapes,
    is_compatible_onnx_action_shape,
    validate_chunking_spec,
    validate_execution_contract,
    validate_normalization_stats,
    validate_policy_dir,
    validate_vision_spec,
)

DEFAULT_MAX_ABS_ERR = 1e-4
DEFAULT_MIN_STD = 1e-6


@dataclass(frozen=True)
class _ContractSchema:
    dof: int
    joint_names: tuple[str, ...]
    profile_id: str


@dataclass(frozen=True)
class DatasetMetadata:
    """Validated metadata and normalization statistics from a LeRobot v3.0 dataset."""

    fps: int
    robot: str | None
    unit_mode: str
    joint_names: tuple[str, ...]
    state_dim: int
    action_dim: int
    state_mean: tuple[float, ...]
    state_std: tuple[float, ...]
    action_mean: tuple[float, ...]
    action_std: tuple[float, ...]
    image_features: dict[str, dict[str, Any]]
    codebase_version: str | None = None
    raw_robot_hint: str | None = None


@dataclass(frozen=True)
class ExportResult:
    """Result of exporting a ``rebot-onnx-policy/v1`` policy package."""

    out_dir: Path
    manifest: OnnxPolicyManifest
    policy_sha256: str
    model_sha256: str
    max_observed_err: float | None = None
    num_samples_checked: int = 0

    def __fspath__(self) -> str:
        return str(self.out_dir)

    def __truediv__(self, other: str | Path) -> Path:
        return self.out_dir / other


def _validate_positive_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {val!r}")
    return fval


def _parse_fps(raw_fps: Any) -> int:
    if isinstance(raw_fps, bool):
        raise ValueError(f"Dataset fps must be a positive integer, got {raw_fps!r}")
    if isinstance(raw_fps, int):
        if raw_fps <= 0:
            raise ValueError(f"Dataset fps must be a positive integer, got {raw_fps!r}")
        return raw_fps
    if isinstance(raw_fps, float):
        if not math.isfinite(raw_fps) or raw_fps <= 0.0 or not raw_fps.is_integer():
            raise ValueError(f"Dataset fps must be a positive integer, got {raw_fps!r}")
        return int(raw_fps)
    raise ValueError(f"Dataset fps must be a positive integer, got {raw_fps!r}")


def _parse_dim_from_shape(raw_shape: Any, label: str) -> int | None:
    if raw_shape is None:
        return None
    if not isinstance(raw_shape, (list, tuple)) or len(raw_shape) != 1:
        raise ValueError(f"{label} shape must be a 1-element list [dim], got {raw_shape!r}")
    dim = raw_shape[0]
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"{label} shape element must be a positive integer, got {raw_shape!r}")
    return int(dim)


def _extract_stats_pair(
    stats: dict[str, Any],
    key: str,
    expected_dim: int,
    *,
    min_std: float,
    allow_scalar_or_channel: bool = False,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    entry = stats.get(key)
    if not isinstance(entry, dict):
        raise ValueError(f"Dataset meta/stats.json is missing statistics for {key!r}")
    raw_mean = entry.get("mean")
    raw_std = entry.get("std")
    if raw_mean is None or raw_std is None:
        raise ValueError(f"Dataset meta/stats.json entry for {key!r} must include both 'mean' and 'std'")
    if not isinstance(raw_mean, (list, tuple, np.ndarray)) or not isinstance(raw_std, (list, tuple, np.ndarray)):
        raise ValueError(f"Dataset meta/stats.json mean/std for {key!r} must be sequences")

    arr_mean = np.asarray(raw_mean, dtype=np.float64).reshape(-1)
    arr_std = np.asarray(raw_std, dtype=np.float64).reshape(-1)

    valid_lengths = (1, expected_dim) if allow_scalar_or_channel else (expected_dim,)
    if arr_mean.shape[0] not in valid_lengths:
        raise ValueError(f"{key} mean length ({arr_mean.shape[0]}) does not match expected dim ({expected_dim})")
    if arr_std.shape[0] != arr_mean.shape[0]:
        raise ValueError(f"{key} std length ({arr_std.shape[0]}) does not match mean length ({arr_mean.shape[0]})")

    if not np.all(np.isfinite(arr_mean)):
        raise ValueError(f"All {key} mean values must be finite")
    if not np.all(np.isfinite(arr_std)):
        raise ValueError(f"All {key} std values must be finite")
    if np.any(arr_std < 0.0):
        raise ValueError(f"All {key} std values must be non-negative (>= 0), got {arr_std.tolist()!r}")

    safe_std = np.maximum(arr_std, float(min_std))
    return (
        tuple(float(v) for v in arr_mean.tolist()),
        tuple(float(v) for v in safe_std.tolist()),
    )


def _extract_robot_from_info(info: dict[str, Any]) -> tuple[str | None, str | None]:
    explicit_robot = info.get("robot")
    explicit_profile = info.get("profile_id")
    robot_type = info.get("robot_type")

    canon_explicit_robot = canonical_robot_id(explicit_robot) if explicit_robot else None
    canon_explicit_profile = canonical_robot_id(explicit_profile) if explicit_profile else None

    if explicit_robot and canon_explicit_robot not in SUPPORTED_ROBOTS:
        raise ValueError(
            f"Unsupported dataset 'robot' {explicit_robot!r} ({canon_explicit_robot}); "
            f"expected one of {SUPPORTED_ROBOTS}"
        )
    if explicit_profile and canon_explicit_profile not in SUPPORTED_ROBOTS:
        raise ValueError(
            f"Unsupported dataset 'profile_id' {explicit_profile!r} ({canon_explicit_profile}); "
            f"expected one of {SUPPORTED_ROBOTS}"
        )
    if canon_explicit_robot and canon_explicit_profile and canon_explicit_robot != canon_explicit_profile:
        raise ValueError(
            f"Conflicting dataset 'robot' {explicit_robot!r} ({canon_explicit_robot}) "
            f"and 'profile_id' {explicit_profile!r} ({canon_explicit_profile})"
        )

    if canon_explicit_robot:
        return canon_explicit_robot, str(explicit_robot)
    if canon_explicit_profile:
        return canon_explicit_profile, str(explicit_profile)
    if isinstance(robot_type, str) and robot_type.strip():
        canon_rt = canonical_robot_id(robot_type)
        if canon_rt in SUPPORTED_ROBOTS:
            return canon_rt, robot_type
        return None, robot_type
    return None, None


def _parse_image_hwc(feat: dict[str, Any], key: str) -> tuple[int, int, int]:
    shape = feat.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 3:
        raise ValueError(f"Image feature {key!r} must have a 3-element shape, got {shape!r}")
    dims: list[int] = []
    for d in shape:
        if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
            raise ValueError(f"Image feature {key!r} shape elements must be positive ints, got {shape!r}")
        dims.append(int(d))

    names = feat.get("names")
    if isinstance(names, (list, tuple)) and len(names) == 3:
        norm_names = [str(n).strip().lower() for n in names]
        if norm_names == ["height", "width", "channels"]:
            return dims[0], dims[1], dims[2]
        if norm_names == ["channels", "height", "width"]:
            return dims[1], dims[2], dims[0]
    if dims[2] in (1, 3, 4):
        return dims[0], dims[1], dims[2]
    if dims[0] in (1, 3, 4):
        return dims[1], dims[2], dims[0]
    raise ValueError(f"Cannot infer (height, width, channels) for image feature {key!r} with shape {shape!r}")


def parse_lerobot_metadata_dicts(
    info: dict[str, Any],
    stats: dict[str, Any],
    *,
    min_std: float = DEFAULT_MIN_STD,
) -> DatasetMetadata:
    """Parse and strictly validate LeRobot v3.0 ``info`` and ``stats`` dictionaries."""
    safe_min_std = _validate_positive_finite(min_std, "min_std")
    if not isinstance(info, dict):
        raise ValueError(f"meta/info.json must be a JSON object, got {type(info).__name__}")
    if not isinstance(stats, dict):
        raise ValueError(f"meta/stats.json must be a JSON object, got {type(stats).__name__}")

    codebase_version = info.get("codebase_version")
    if codebase_version is not None and (not isinstance(codebase_version, str) or not codebase_version.strip()):
        raise ValueError(f"Invalid codebase_version in meta/info.json: {codebase_version!r}")

    fps = _parse_fps(info.get("fps"))

    if "unit_mode" not in info:
        raise ValueError("Dataset meta/info.json is missing required 'unit_mode'")
    unit_mode = info["unit_mode"]
    if unit_mode not in SUPPORTED_UNIT_MODES:
        raise ValueError(f"Dataset 'unit_mode' must be one of {SUPPORTED_UNIT_MODES}, got {unit_mode!r}")

    features = info.get("features")
    if not isinstance(features, dict):
        raise ValueError("Dataset meta/info.json must declare a 'features' object")

    state_feat = features.get("observation.state")
    if not isinstance(state_feat, dict):
        raise ValueError("Dataset meta/info.json features must declare 'observation.state'")
    if "names" not in state_feat or state_feat["names"] is None:
        raise ValueError(
            "Dataset meta/info.json features['observation.state'] is missing required 'names' (joint_names)"
        )
    joint_names = _parse_joint_names(state_feat["names"], "features['observation.state']['names']")

    state_shape_dim = _parse_dim_from_shape(state_feat.get("shape"), "features['observation.state']")
    state_dim = len(joint_names)
    if state_shape_dim is not None and state_shape_dim != state_dim:
        raise ValueError(
            f"features['observation.state'] shape [{state_shape_dim}] does not match "
            f"joint_names length ({state_dim})"
        )

    action_feat = features.get("action")
    if not isinstance(action_feat, dict):
        raise ValueError("Dataset meta/info.json features must declare 'action'")
    action_shape_dim = _parse_dim_from_shape(action_feat.get("shape"), "features['action']")
    action_names_raw = action_feat.get("names")
    if action_names_raw is not None:
        action_names = _parse_joint_names(action_names_raw, "features['action']['names']")
        if action_names != joint_names:
            raise ValueError(
                f"features['action']['names'] {list(action_names)!r} does not match "
                f"features['observation.state']['names'] {list(joint_names)!r}"
            )
        action_dim = action_shape_dim if action_shape_dim is not None else len(action_names)
        if action_dim != len(action_names):
            raise ValueError(
                f"features['action'] shape [{action_dim}] does not match names length ({len(action_names)})"
            )
    elif action_shape_dim is not None:
        action_dim = action_shape_dim
    else:
        raise ValueError("features['action'] must declare 'shape' or 'names'")

    if action_dim not in SUPPORTED_ACTION_DIMS:
        raise ValueError(f"Dataset action_dim must be one of {SUPPORTED_ACTION_DIMS}, got {action_dim!r}")
    if state_dim != action_dim:
        raise ValueError(f"Dataset state_dim ({state_dim}) must match action_dim ({action_dim})")

    state_mean, state_std = _extract_stats_pair(
        stats, "observation.state", state_dim, min_std=safe_min_std, allow_scalar_or_channel=False
    )
    action_mean, action_std = _extract_stats_pair(
        stats, "action", action_dim, min_std=safe_min_std, allow_scalar_or_channel=False
    )

    image_features: dict[str, dict[str, Any]] = {}
    for feat_key, feat_spec in features.items():
        if not isinstance(feat_spec, dict):
            continue
        if feat_key.startswith("observation.images.") or feat_spec.get("dtype") in ("video", "image"):
            h, w, c = _parse_image_hwc(feat_spec, feat_key)
            img_entry: dict[str, Any] = {
                "shape_hwc": (h, w, c),
                "dtype": str(feat_spec.get("dtype", "video")),
            }
            if feat_key in stats and isinstance(stats[feat_key], dict):
                img_mean, img_std = _extract_stats_pair(
                    stats, feat_key, c, min_std=safe_min_std, allow_scalar_or_channel=True
                )
                img_entry["mean"] = list(img_mean)
                img_entry["std"] = list(img_std)
            image_features[feat_key] = img_entry

    robot, raw_robot_hint = _extract_robot_from_info(info)

    return DatasetMetadata(
        fps=fps,
        robot=robot,
        unit_mode=unit_mode,
        joint_names=joint_names,
        state_dim=state_dim,
        action_dim=action_dim,
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
        image_features=image_features,
        codebase_version=codebase_version,
        raw_robot_hint=raw_robot_hint,
    )


def load_lerobot_dataset_metadata(
    dataset_dir: str | Path,
    *,
    min_std: float = DEFAULT_MIN_STD,
) -> DatasetMetadata:
    """Load and validate ``meta/info.json`` and ``meta/stats.json`` from a LeRobot v3.0 dataset."""
    root = Path(dataset_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Dataset meta/info.json not found: {info_path}")

    stats_path = root / "meta" / "stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Dataset meta/stats.json not found: {stats_path}")

    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Failed to read {info_path}: {exc}") from exc

    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Failed to read {stats_path}: {exc}") from exc

    return parse_lerobot_metadata_dicts(info, stats, min_std=min_std)


def _coerce_dataset_metadata(
    dataset_meta: DatasetMetadata | str | Path | dict[str, Any],
    *,
    min_std: float = DEFAULT_MIN_STD,
) -> DatasetMetadata:
    if isinstance(dataset_meta, DatasetMetadata):
        if dataset_meta.unit_mode not in SUPPORTED_UNIT_MODES:
            raise ValueError(f"unit_mode must be one of {SUPPORTED_UNIT_MODES}, got {dataset_meta.unit_mode!r}")
        _parse_joint_names(dataset_meta.joint_names, "joint_names")
        validate_normalization_stats(
            {
                "state_mean": list(dataset_meta.state_mean),
                "state_std": list(dataset_meta.state_std),
                "action_mean": list(dataset_meta.action_mean),
                "action_std": list(dataset_meta.action_std),
            },
            state_dim=dataset_meta.state_dim,
            action_dim=dataset_meta.action_dim,
        )
        return dataset_meta
    if isinstance(dataset_meta, (str, Path)):
        return load_lerobot_dataset_metadata(dataset_meta, min_std=min_std)
    if isinstance(dataset_meta, dict):
        if "info" in dataset_meta or "stats" in dataset_meta:
            if "info" not in dataset_meta or "stats" not in dataset_meta:
                raise ValueError("dataset_meta dict with 'info'/'stats' must provide both keys")
            return parse_lerobot_metadata_dicts(dataset_meta["info"], dataset_meta["stats"], min_std=min_std)
        # Treat as serialized info/stats or flat metadata mapping; require explicit unit_mode & joint_names
        if "unit_mode" not in dataset_meta or dataset_meta["unit_mode"] not in SUPPORTED_UNIT_MODES:
            raise ValueError(
                f"dataset_meta must include a valid 'unit_mode' in {SUPPORTED_UNIT_MODES}, "
                f"got {dataset_meta.get('unit_mode')!r}"
            )
        if "joint_names" not in dataset_meta or dataset_meta["joint_names"] is None:
            raise ValueError("dataset_meta is missing required 'joint_names'")
        joint_names = _parse_joint_names(dataset_meta["joint_names"], "joint_names")
        fps = _parse_fps(dataset_meta.get("fps"))
        action_dim = dataset_meta.get("action_dim", len(joint_names))
        if action_dim not in SUPPORTED_ACTION_DIMS:
            raise ValueError(f"action_dim must be one of {SUPPORTED_ACTION_DIMS}, got {action_dim!r}")
        if len(joint_names) != action_dim:
            raise ValueError(f"joint_names length ({len(joint_names)}) must match action_dim ({action_dim})")
        norm = dataset_meta.get("normalization")
        if not isinstance(norm, dict):
            norm = {
                "state_mean": dataset_meta.get("state_mean"),
                "state_std": dataset_meta.get("state_std"),
                "action_mean": dataset_meta.get("action_mean"),
                "action_std": dataset_meta.get("action_std"),
            }
        safe_min_std = _validate_positive_finite(min_std, "min_std")
        fake_stats = {
            "observation.state": {"mean": norm.get("state_mean"), "std": norm.get("state_std")},
            "action": {"mean": norm.get("action_mean"), "std": norm.get("action_std")},
        }
        state_mean, state_std = _extract_stats_pair(
            fake_stats, "observation.state", len(joint_names), min_std=safe_min_std
        )
        action_mean, action_std = _extract_stats_pair(fake_stats, "action", action_dim, min_std=safe_min_std)
        raw_robot = dataset_meta.get("robot") or dataset_meta.get("profile_id")
        canon_robot = canonical_robot_id(raw_robot) if raw_robot else None
        if raw_robot and canon_robot not in SUPPORTED_ROBOTS:
            raise ValueError(f"Unsupported robot {raw_robot!r}; expected one of {SUPPORTED_ROBOTS}")
        return DatasetMetadata(
            fps=fps,
            robot=canon_robot,
            unit_mode=dataset_meta["unit_mode"],
            joint_names=joint_names,
            state_dim=len(joint_names),
            action_dim=action_dim,
            state_mean=state_mean,
            state_std=state_std,
            action_mean=action_mean,
            action_std=action_std,
            image_features=dict(dataset_meta.get("image_features") or {}),
            raw_robot_hint=str(raw_robot) if raw_robot else None,
        )
    raise TypeError(f"dataset_meta must be DatasetMetadata, Path/str, or dict, got {type(dataset_meta).__name__}")


def compute_policy_sha256(policy_dir: str | Path) -> str:
    """Compute a deterministic SHA-256 digest over ``policy.json`` and its ``model_file``.

    Delegates to :func:`rebot_companion.release_gate.compute_policy_digest` so exported
    digests match ``rebot-release-gate/v1`` verification byte-for-byte.
    """
    from .release_gate import compute_policy_digest

    pdir = Path(policy_dir).resolve()
    validate_policy_dir(pdir, check_runtime=False)
    return compute_policy_digest(pdir)


def _resolve_image_input_spec(
    meta: DatasetMetadata,
    image_role: str,
    image_layout: str,
) -> tuple[str, dict[str, Any]]:
    if not isinstance(image_role, str) or not image_role.strip():
        raise ValueError(f"image_role must be a non-empty string, got {image_role!r}")
    role_clean = image_role.strip()
    image_key = role_clean if role_clean.startswith("observation.images.") else f"observation.images.{role_clean}"
    if image_key not in meta.image_features:
        raise ValueError(
            f"Requested image_role {image_role!r} ({image_key}) not found in dataset image features "
            f"{sorted(meta.image_features)}"
        )

    layout = image_layout.upper()
    if layout not in ("NCHW", "NHWC"):
        raise ValueError(f"image_layout must be 'NCHW' or 'NHWC', got {image_layout!r}")

    feat = meta.image_features[image_key]
    h, w, c = feat["shape_hwc"]
    shape = [1, c, h, w] if layout == "NCHW" else [1, h, w, c]
    mean = list(feat.get("mean") or ([0.0] * c))
    std = list(feat.get("std") or ([1.0] * c))
    spec: dict[str, Any] = {
        "name": image_key,
        "shape": shape,
        "dtype": "float32",
        "layout": layout,
        "scale": 1.0 / 255.0,
        "mean": mean,
        "std": std,
    }
    return image_key, spec


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    """Decode a protobuf base-128 varint starting at ``pos``."""
    val = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("Invalid ONNX protobuf: truncated varint")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift >= 70:
            raise ValueError("Invalid ONNX protobuf: varint overflow")


def _iter_protobuf_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    """Parse top-level fields of a protobuf message into ``(field_num, wire_type, value)``."""
    fields: list[tuple[int, int, Any]] = []
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0:
            raise ValueError("Invalid ONNX protobuf: field number 0")
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == 1:
            if pos + 8 > end:
                raise ValueError("Invalid ONNX protobuf: truncated 64-bit field")
            fields.append((field_num, wire_type, buf[pos : pos + 8]))
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            if pos + length > end:
                raise ValueError("Invalid ONNX protobuf: truncated length-delimited field")
            fields.append((field_num, wire_type, buf[pos : pos + length]))
            pos += length
        elif wire_type == 5:
            if pos + 4 > end:
                raise ValueError("Invalid ONNX protobuf: truncated 32-bit field")
            fields.append((field_num, wire_type, buf[pos : pos + 4]))
            pos += 4
        else:
            raise ValueError(f"Invalid ONNX protobuf: unsupported wire type {wire_type}")
    return fields


def _inspect_tensor_proto_for_external_data(tensor_bytes: bytes) -> None:
    """Reject a TensorProto if it uses external data (``data_location == 1`` or ``external_data``)."""
    name = ""
    data_location = 0
    has_external_data = False
    for field_num, wire_type, val in _iter_protobuf_fields(tensor_bytes):
        if field_num == 8 and wire_type == 2:
            name = bytes(val).decode("utf-8", errors="replace")
        elif field_num == 13 and wire_type == 2:
            has_external_data = True
        elif field_num == 14 and wire_type == 0:
            data_location = int(val)
    if data_location == 1 or has_external_data:
        raise ValueError(
            f"ONNX model references external tensor data in tensor {name!r}; "
            "external weight files are not supported (self-contained model.onnx required)"
        )


def _inspect_attribute_proto_for_external_data(attr_bytes: bytes, depth: int) -> None:
    for attr_num, attr_wire, attr_val in _iter_protobuf_fields(attr_bytes):
        if attr_num in (5, 6) and attr_wire == 2:  # AttributeProto.t / tensors
            _inspect_tensor_proto_for_external_data(attr_val)
        elif attr_num in (7, 8) and attr_wire == 2:  # AttributeProto.g / graphs
            _inspect_graph_proto_for_external_data(attr_val, depth + 1)


def _inspect_node_proto_for_external_data(node_bytes: bytes, depth: int) -> None:
    for field_num, wire_type, val in _iter_protobuf_fields(node_bytes):
        if field_num == 5 and wire_type == 2:  # NodeProto.attribute (AttributeProto)
            _inspect_attribute_proto_for_external_data(val, depth)


def _inspect_graph_proto_for_external_data(graph_bytes: bytes, depth: int = 0) -> None:
    if depth > 16:
        raise ValueError("ONNX subgraph nesting exceeds maximum depth (16)")
    for field_num, wire_type, val in _iter_protobuf_fields(graph_bytes):
        if field_num == 1 and wire_type == 2:  # GraphProto.node
            _inspect_node_proto_for_external_data(val, depth)
        elif field_num == 5 and wire_type == 2:  # GraphProto.initializer
            _inspect_tensor_proto_for_external_data(val)
        elif field_num == 15 and wire_type == 2:  # GraphProto.sparse_initializer
            for sp_num, sp_wire, sp_val in _iter_protobuf_fields(val):
                if sp_num in (1, 2) and sp_wire == 2:
                    _inspect_tensor_proto_for_external_data(sp_val)


def _reject_external_tensor_data(onnx_bytes: bytes) -> None:
    """Inspect ONNX ModelProto bytes and fail closed if any tensor uses external data."""
    found_graph = False
    for field_num, wire_type, val in _iter_protobuf_fields(onnx_bytes):
        if field_num == 7 and wire_type == 2:  # ModelProto.graph
            found_graph = True
            _inspect_graph_proto_for_external_data(val, depth=0)
        elif field_num == 25 and wire_type == 2:  # ModelProto.functions (FunctionProto)
            for fn_num, fn_wire, fn_val in _iter_protobuf_fields(val):
                if fn_num == 7 and fn_wire == 2:  # FunctionProto.node
                    _inspect_node_proto_for_external_data(fn_val, depth=0)
                elif fn_num == 11 and fn_wire == 2:  # FunctionProto.attribute_proto
                    _inspect_attribute_proto_for_external_data(fn_val, depth=0)
    if not found_graph:
        raise ValueError("Invalid ONNX ModelProto: missing top-level graph")


def _is_valid_batch_dim(dim: Any) -> bool:
    if isinstance(dim, bool):
        return False
    if isinstance(dim, int):
        return dim == 1
    return dim is None or isinstance(dim, str)


def _validate_onnx_runtime_contract(model_path: Path, manifest: OnnxPolicyManifest) -> None:
    """Strictly require ``onnxruntime``, validate runner feed contract, and run a batch=1 smoke inference."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required to validate exported ONNX policy packages; "
            "install the 'onnx' extra"
        ) from exc

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    sess_inputs = session.get_inputs()
    sess_outputs = session.get_outputs()
    in_map = {inp.name: inp for inp in sess_inputs}
    out_map = {out.name: out for out in sess_outputs}

    state_spec = manifest.inputs["state"]
    state_name = str(state_spec["name"])
    state_dim = int(state_spec["shape"][-1])
    if manifest.is_video_embedding and "embedding" not in manifest.inputs:
        expected_state_dim = state_dim + manifest.vision_dim
    else:
        expected_state_dim = state_dim

    declared_inputs: set[str] = {state_name}
    if "image" in manifest.inputs:
        declared_inputs.add(str(manifest.inputs["image"]["name"]))
    if "embedding" in manifest.inputs:
        declared_inputs.add(str(manifest.inputs["embedding"]["name"]))

    undeclared = sorted(name for name in in_map if name not in declared_inputs)
    if undeclared:
        raise ValueError(
            f"ONNX model requires undeclared input(s) {undeclared}; "
            f"manifest only declares {sorted(declared_inputs)}"
        )

    for inp in sess_inputs:
        if inp.type != "tensor(float)":
            raise ValueError(
                f"ONNX input {inp.name!r} has unsupported element type {inp.type!r}; "
                "expected 'tensor(float)' (float32)"
            )

    state_inp = in_map.get(state_name)
    if state_inp is None:
        raise ValueError(f"ONNX model inputs {sorted(in_map)} do not contain declared state input {state_name!r}")
    state_shape = state_inp.shape
    if (
        len(state_shape) != 2
        or not _is_valid_batch_dim(state_shape[0])
        or (isinstance(state_shape[1], int) and state_shape[1] != expected_state_dim)
    ):
        raise ValueError(
            f"ONNX state input {state_name!r} shape {state_shape} "
            f"is incompatible with runner feed [1, {expected_state_dim}]"
        )

    smoke_feed: dict[str, np.ndarray] = {
        state_name: np.zeros((1, expected_state_dim), dtype=np.float32),
    }

    if "image" in manifest.inputs:
        img_spec = manifest.inputs["image"]
        img_name = str(img_spec["name"])
        expected_img_shape = [int(v) for v in img_spec["shape"]]
        img_inp = in_map.get(img_name)
        if img_inp is None:
            raise ValueError(f"ONNX model inputs {sorted(in_map)} do not contain declared image input {img_name!r}")
        img_shape = img_inp.shape
        if len(img_shape) != 4 or not _is_valid_batch_dim(img_shape[0]):
            raise ValueError(
                f"ONNX image input {img_name!r} shape {img_shape} "
                f"is incompatible with runner feed {expected_img_shape}"
            )
        for idx in (1, 2, 3):
            if isinstance(img_shape[idx], int) and img_shape[idx] != expected_img_shape[idx]:
                raise ValueError(
                    f"ONNX image input {img_name!r} shape {img_shape} does not match expected {expected_img_shape}"
                )
        smoke_feed[img_name] = np.zeros(tuple(expected_img_shape), dtype=np.float32)

    if "embedding" in manifest.inputs:
        emb_spec = manifest.inputs["embedding"]
        emb_name = str(emb_spec["name"])
        expected_emb_shape = [int(v) for v in emb_spec["shape"]]
        emb_inp = in_map.get(emb_name)
        if emb_inp is None:
            raise ValueError(f"ONNX model inputs {sorted(in_map)} do not contain declared embedding input {emb_name!r}")
        emb_shape = emb_inp.shape
        if len(emb_shape) != len(expected_emb_shape) or not _is_valid_batch_dim(emb_shape[0]):
            raise ValueError(
                f"ONNX embedding input {emb_name!r} shape {emb_shape} "
                f"is incompatible with runner feed {expected_emb_shape}"
            )
        for idx in range(1, len(expected_emb_shape)):
            if isinstance(emb_shape[idx], int) and emb_shape[idx] != expected_emb_shape[idx]:
                raise ValueError(
                    f"ONNX embedding input {emb_name!r} shape {emb_shape} does not match expected {expected_emb_shape}"
                )
        smoke_feed[emb_name] = np.zeros(tuple(expected_emb_shape), dtype=np.float32)

    action_spec = manifest.outputs["action"]
    action_name = str(action_spec["name"])
    action_dim = int(manifest.action_dim)
    chunk_size = int(manifest.chunk_size)
    action_out = out_map.get(action_name)
    if action_out is None:
        raise ValueError(f"ONNX model outputs {sorted(out_map)} do not contain declared action output {action_name!r}")
    if action_out.type != "tensor(float)":
        raise ValueError(
            f"ONNX action output {action_name!r} has unsupported element type {action_out.type!r}; "
            "expected 'tensor(float)' (float32)"
        )
    action_shape = action_out.shape
    shape_desc = format_expected_action_shapes(action_dim, chunk_size)
    if not is_compatible_onnx_action_shape(action_shape, action_dim, chunk_size):
        raise ValueError(
            f"ONNX action output {action_name!r} shape {action_shape} is incompatible with {shape_desc}"
        )

    # Single-sample batch=1 smoke inference matching OnnxPolicy.select() feed shape
    outs = session.run([action_name], smoke_feed)
    raw_action = np.asarray(outs[0], dtype=np.float32)
    allowed_shapes = allowed_concrete_action_shapes(action_dim, chunk_size)
    if raw_action.shape not in allowed_shapes:
        raise ValueError(f"ONNX smoke inference output shape {raw_action.shape} must be {shape_desc}")
    if not np.all(np.isfinite(raw_action)):
        raise ValueError("ONNX smoke inference output contains non-finite values")


def _coerce_sample_tensor(raw: Any, expected_shape: tuple[int, ...], label: str) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == len(expected_shape) - 1:
        arr = arr.reshape(1, *arr.shape)
    if arr.shape != expected_shape:
        raise ValueError(f"{label} must have shape {expected_shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite values")
    return arr


def _verify_onnx_against_reference(
    model_path: Path,
    manifest: OnnxPolicyManifest,
    *,
    reference_fn: Callable[..., Any],
    sample_states: Sequence[Sequence[float]] | np.ndarray,
    sample_images: Sequence[Any] | np.ndarray | None,
    sample_embeddings: Sequence[Any] | np.ndarray | None = None,
    max_abs_err: float,
) -> tuple[float, int]:
    threshold = _validate_positive_finite(max_abs_err, "max_abs_err")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(f"onnxruntime is required to verify numerical equivalence: {exc}") from exc

    state_name = str(manifest.inputs["state"]["name"])
    state_dim = int(manifest.inputs["state"]["shape"][-1])
    action_name = str(manifest.outputs["action"]["name"])
    action_dim = int(manifest.action_dim)
    chunk_size = int(manifest.chunk_size)
    allowed_shapes = allowed_concrete_action_shapes(action_dim, chunk_size)
    shape_desc = format_expected_action_shapes(action_dim, chunk_size)

    has_sep_embedding = "embedding" in manifest.inputs
    combined_dim = (
        state_dim + manifest.vision_dim
        if (manifest.is_video_embedding and not has_sep_embedding)
        else state_dim
    )

    states_arr = np.asarray(sample_states, dtype=np.float32)
    if states_arr.ndim == 1:
        states_arr = states_arr.reshape(1, -1)
    if states_arr.ndim != 2 or states_arr.shape[0] < 1:
        raise ValueError(f"sample_states must have shape (N, D) with N >= 1, got {states_arr.shape}")
    if not np.all(np.isfinite(states_arr)):
        raise ValueError("sample_states must contain only finite values")

    n_samples = int(states_arr.shape[0])
    embs_arr: np.ndarray | None = None
    emb_name = ""
    if manifest.is_video_embedding and not has_sep_embedding:
        if states_arr.shape[1] == combined_dim and sample_embeddings is None:
            pass
        elif states_arr.shape[1] == state_dim and sample_embeddings is not None:
            embs_arr = _coerce_sample_tensor(sample_embeddings, (n_samples, manifest.vision_dim), "sample_embeddings")
            states_arr = np.concatenate([states_arr, embs_arr], axis=1)
            embs_arr = None
        else:
            raise ValueError(
                f"sample_states must have shape (N, {combined_dim}) (or (N, {state_dim}) with sample_embeddings), "
                f"got {states_arr.shape}"
            )
    else:
        if states_arr.shape[1] != state_dim:
            raise ValueError(
                f"sample_states must have shape (N, {state_dim}) with N >= 1, got {states_arr.shape}"
            )
        if has_sep_embedding:
            if sample_embeddings is None:
                raise ValueError("sample_embeddings must be provided to verify a two-input embedding ONNX policy")
            emb_spec = manifest.inputs["embedding"]
            emb_name = str(emb_spec["name"])
            emb_tail = tuple(int(v) for v in emb_spec["shape"][1:])
            embs_arr = _coerce_sample_tensor(sample_embeddings, (n_samples, *emb_tail), "sample_embeddings")

    has_image = "image" in manifest.inputs
    images_arr: np.ndarray | None = None
    img_name = ""
    if has_image:
        if sample_images is None:
            raise ValueError("sample_images must be provided to verify a multimodal ONNX policy")
        img_spec = manifest.inputs["image"]
        img_name = str(img_spec["name"])
        d1, d2, d3 = (int(v) for v in img_spec["shape"][1:])
        images_arr = _coerce_sample_tensor(sample_images, (n_samples, d1, d2, d3), "sample_images")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    worst_err = 0.0
    for idx in range(n_samples):
        state_batch = np.ascontiguousarray(states_arr[idx : idx + 1], dtype=np.float32)
        feed: dict[str, np.ndarray] = {state_name: state_batch}
        if has_image and images_arr is not None:
            img_batch = np.ascontiguousarray(images_arr[idx : idx + 1], dtype=np.float32)
            feed[img_name] = img_batch
            ref_raw = reference_fn(state_batch, img_batch)
        elif has_sep_embedding and embs_arr is not None:
            emb_batch = np.ascontiguousarray(embs_arr[idx : idx + 1], dtype=np.float32)
            feed[emb_name] = emb_batch
            ref_raw = reference_fn(state_batch, emb_batch)
        else:
            ref_raw = reference_fn(state_batch)

        ort_outs = session.run([action_name], feed)
        ort_arr = np.asarray(ort_outs[0], dtype=np.float32)
        ref_arr = np.asarray(ref_raw, dtype=np.float32)

        if ort_arr.shape not in allowed_shapes:
            raise ValueError(f"ONNX output shape {ort_arr.shape} must be {shape_desc}")
        if ref_arr.shape not in allowed_shapes:
            raise ValueError(f"Reference output shape {ref_arr.shape} must be {shape_desc}")

        ort_flat = ort_arr.reshape(-1)
        ref_flat = ref_arr.reshape(-1)
        if not np.all(np.isfinite(ort_flat)) or not np.all(np.isfinite(ref_flat)):
            raise ValueError(f"Non-finite output detected during numerical parity check at sample {idx}")

        err = float(np.max(np.abs(ort_flat - ref_flat)))
        worst_err = max(worst_err, err)
        if err >= threshold:
            raise ValueError(
                f"ONNX numerical consistency check failed at sample {idx}: "
                f"max_abs_err={err:.6g} >= threshold={threshold:.6g}"
            )

    return worst_err, n_samples


def _compute_export_file_sha256(path: str | Path, label: str, *, require_json_dict: bool = False) -> str:
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"{label} file not found: {p}")
    data = p.read_bytes()
    if not data:
        raise ValueError(f"{label} file is empty: {p}")
    if require_json_dict:
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"{label} must contain a JSON object: {p}")
    return hashlib.sha256(data).hexdigest()


def _infer_action_output_shape(
    onnx_bytes: bytes,
    action_output_name: str,
    action_dim: int,
    chunk_size: int,
) -> list[int]:
    """Choose the manifest ``outputs.action.shape`` matching the ONNX model's output layout."""
    d = int(action_dim)
    k = int(chunk_size)
    if k <= 1:
        return [1, d]
    expected_flat = k * d
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
        out_map = {out.name: out for out in session.get_outputs()}
        action_out = out_map.get(action_output_name)
        if action_out is not None:
            s = action_out.shape
            if (
                len(s) == 3
                and _is_valid_onnx_batch_dim(s[0])
                and _onnx_dim_matches(s[1], k)
                and _onnx_dim_matches(s[2], d)
            ):
                return [1, k, d]
            if (
                len(s) == 2
                and isinstance(s[0], int)
                and not isinstance(s[0], bool)
                and s[0] == k
                and _onnx_dim_matches(s[1], d)
            ):
                return [k, d]
            if len(s) == 1 and _onnx_dim_matches(s[0], expected_flat):
                return [expected_flat]
    except Exception:
        pass
    return [1, expected_flat]


def export_onnx_policy_package(
    out_dir: str | Path,
    onnx_bytes_or_path: bytes | bytearray | memoryview | str | Path,
    dataset_meta: DatasetMetadata | str | Path | dict[str, Any],
    *,
    robot: str | None = None,
    policy_id: str,
    action_space: str = "joint_positions",
    image_role: str | None = None,
    vision: dict[str, Any] | None = None,
    chunking: dict[str, Any] | None = None,
    encoder_path: str | Path | None = None,
    preprocess_path: str | Path | None = None,
    embedding_input_name: str | None = None,
    reference_fn: Callable[..., Any] | None = None,
    sample_states: Sequence[Sequence[float]] | np.ndarray | None = None,
    sample_images: Sequence[Any] | np.ndarray | None = None,
    sample_embeddings: Sequence[Any] | np.ndarray | None = None,
    max_abs_err: float = DEFAULT_MAX_ABS_ERR,
    state_input_name: str = "observation.state",
    action_output_name: str = "action",
    image_layout: str = "NCHW",
    description: str = "",
    overwrite: bool = False,
    min_std: float = DEFAULT_MIN_STD,
) -> ExportResult:
    """Package an ONNX model + LeRobot dataset metadata into a validated ``rebot-onnx-policy/v1`` directory.

    Performs staging validation with ``validate_policy_dir`` and strict
    ``validate_execution_contract(..., strict=True)``, plus optional ``onnxruntime``
    numerical consistency verification against ``reference_fn``. Fails closed without
    leaving unverified artifacts in ``out_dir``.
    """
    if not isinstance(policy_id, str) or not policy_id.strip():
        raise ValueError(f"policy_id must be a non-empty string, got {policy_id!r}")
    clean_policy_id = policy_id.strip()

    if not isinstance(action_space, str) or not action_space.strip():
        raise ValueError(f"action_space must be a non-empty string, got {action_space!r}")
    clean_action_space = action_space.strip()

    meta = _coerce_dataset_metadata(dataset_meta, min_std=min_std)

    if robot is not None:
        canon_robot = canonical_robot_id(robot)
        if canon_robot not in SUPPORTED_ROBOTS:
            raise ValueError(f"Unsupported robot {robot!r}; expected one of {SUPPORTED_ROBOTS}")
        if meta.robot is not None and meta.robot in SUPPORTED_ROBOTS and canon_robot != meta.robot:
            raise ValueError(
                f"Requested robot {robot!r} ({canon_robot}) conflicts with dataset robot {meta.robot!r}"
            )
    else:
        if meta.robot is None or meta.robot not in SUPPORTED_ROBOTS:
            raise ValueError(
                "robot must be specified when dataset metadata does not declare a supported robot/profile_id"
            )
        canon_robot = meta.robot

    if isinstance(onnx_bytes_or_path, (bytes, bytearray, memoryview)):
        onnx_bytes = bytes(onnx_bytes_or_path)
    else:
        src_onnx = Path(onnx_bytes_or_path).expanduser().resolve()
        if not src_onnx.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {src_onnx}")
        onnx_bytes = src_onnx.read_bytes()
    if len(onnx_bytes) == 0:
        raise ValueError("ONNX model bytes must not be empty")
    _reject_external_tensor_data(onnx_bytes)

    if (reference_fn is None) != (sample_states is None):
        raise ValueError("Both reference_fn and sample_states must be provided together")
    if (encoder_path is not None) != (preprocess_path is not None):
        raise ValueError("Both encoder_path and preprocess_path must be provided together")

    validated_vision: dict[str, Any] | None = None
    if vision is not None:
        if not isinstance(vision, dict):
            raise ValueError(f"vision must be a dictionary, got {type(vision).__name__}")
        vision_cfg = copy.deepcopy(vision)
        if encoder_path is not None and preprocess_path is not None:
            if vision_cfg.get("source") != VIDEO_EMBEDDING_SOURCE and vision_cfg.get("layout") != "embedding_v1":
                raise ValueError(
                    "encoder_path and preprocess_path require vision.source='video_embedding'"
                )
            enc_sha = _compute_export_file_sha256(encoder_path, "encoder_artifact")
            prep_sha = _compute_export_file_sha256(preprocess_path, "preprocess_config", require_json_dict=True)
            for key, actual_sha, src_path in (
                ("encoder_artifact_sha256", enc_sha, encoder_path),
                ("preprocess_config_sha256", prep_sha, preprocess_path),
            ):
                if vision_cfg.get(key) is not None and str(vision_cfg[key]).strip().lower() != actual_sha:
                    raise ValueError(
                        f"Provided vision.{key} ({vision_cfg[key]}) does not match {src_path} ({actual_sha})"
                    )
                vision_cfg[key] = actual_sha
        validated_vision = validate_vision_spec(vision_cfg, state_dim=meta.state_dim)
        if validated_vision.get("source") == VIDEO_EMBEDDING_SOURCE and image_role is not None:
            raise ValueError("image_role cannot be combined with vision.source='video_embedding'")
    elif encoder_path is not None:
        raise ValueError("encoder_path and preprocess_path require vision={source: 'video_embedding', ...}")

    if embedding_input_name is not None:
        if not isinstance(embedding_input_name, str) or not embedding_input_name.strip():
            raise ValueError("embedding_input_name must be a non-empty string when provided")
        if embedding_input_name.strip() == state_input_name.strip():
            raise ValueError(
                f"embedding_input_name {embedding_input_name!r} must differ from state_input_name"
            )
        if validated_vision is None or validated_vision.get("source") != VIDEO_EMBEDDING_SOURCE:
            raise ValueError("embedding_input_name requires vision.source='video_embedding'")

    inputs: dict[str, dict[str, Any]] = {
        "state": {
            "name": state_input_name,
            "shape": [1, meta.state_dim],
            "dtype": "float32",
            "joint_names": list(meta.joint_names),
        }
    }
    if image_role is not None:
        _, img_spec = _resolve_image_input_spec(meta, image_role, image_layout)
        inputs["image"] = img_spec
    if embedding_input_name is not None and validated_vision is not None:
        inputs["embedding"] = {
            "name": embedding_input_name.strip(),
            "shape": [1, int(validated_vision["embedding_dim"]) * int(validated_vision["history_len"])],
            "dtype": "float32",
        }

    validated_chunking: dict[str, Any] | None = None
    if chunking is not None:
        validated_chunking = validate_chunking_spec(chunking, action_dim=meta.action_dim)
    chunk_size = int(validated_chunking["chunk_size"]) if validated_chunking is not None else 1

    action_shape = _infer_action_output_shape(onnx_bytes, action_output_name, meta.action_dim, chunk_size)
    outputs: dict[str, dict[str, Any]] = {
        "action": {
            "name": action_output_name,
            "shape": action_shape,
            "dtype": "float32",
        }
    }

    manifest = OnnxPolicyManifest(
        format=ONNX_POLICY_FORMAT,
        name=clean_policy_id,
        robot=canon_robot,
        fps=meta.fps,
        action_dim=meta.action_dim,
        unit_mode=meta.unit_mode,
        model_file="model.onnx",
        inputs=inputs,
        outputs=outputs,
        normalization={
            "state_mean": list(meta.state_mean),
            "state_std": list(meta.state_std),
            "action_mean": list(meta.action_mean),
            "action_std": list(meta.action_std),
        },
        description=description or f"Exported LeRobot ONNX policy {clean_policy_id}",
        action_space=clean_action_space,
        joint_names=meta.joint_names,
        vision=validated_vision,
        chunking=validated_chunking,
        has_explicit_action_space=True,
        has_explicit_unit_mode=True,
    )

    dest = Path(out_dir).expanduser().resolve()
    if dest.parent == dest:
        raise ValueError(f"out_dir cannot be filesystem root: {dest}")
    if dest.exists():
        if not dest.is_dir():
            raise ValueError(f"out_dir exists and is not a directory: {dest}")
        if any(dest.iterdir()) and not overwrite:
            raise FileExistsError(f"Target directory {dest} already exists and is not empty; pass overwrite=True")

    worst_err: float | None = None
    checked = 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dest.name}.staging-", dir=str(dest.parent)))
    try:
        staging_model = staging / "model.onnx"
        staging_manifest = staging / "policy.json"

        staging_model.write_bytes(onnx_bytes)
        manifest.save(staging_manifest)

        validated = validate_policy_dir(staging, check_runtime=True)
        _validate_onnx_runtime_contract(staging_model, validated)
        schema = _ContractSchema(dof=meta.action_dim, joint_names=meta.joint_names, profile_id=canon_robot)
        validate_execution_contract(validated, schema, follower=canon_robot, strict=True)

        if reference_fn is not None and sample_states is not None:
            worst_err, checked = _verify_onnx_against_reference(
                staging_model,
                validated,
                reference_fn=reference_fn,
                sample_states=sample_states,
                sample_images=sample_images,
                sample_embeddings=sample_embeddings,
                max_abs_err=max_abs_err,
            )

        model_sha256 = hashlib.sha256(onnx_bytes).hexdigest()
        policy_sha256 = compute_policy_sha256(staging)

        lock_path = dest.parent / ".rebot-policy-export.lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if dest.exists() and any(dest.iterdir()):
                    if not overwrite:
                        raise FileExistsError(
                            f"Target directory {dest} already exists and is not empty; pass overwrite=True"
                        )
                    backup = dest.parent / f".{dest.name}.backup-{uuid.uuid4().hex}"
                    os.replace(dest, backup)
                    try:
                        os.replace(staging, dest)
                    except BaseException:
                        if backup.exists() and not dest.exists():
                            os.replace(backup, dest)
                        raise
                    shutil.rmtree(backup, ignore_errors=True)
                else:
                    os.replace(staging, dest)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    return ExportResult(
        out_dir=dest,
        manifest=validated,
        policy_sha256=policy_sha256,
        model_sha256=model_sha256,
        max_observed_err=worst_err,
        num_samples_checked=checked,
    )


def export_pytorch_policy_from_dataset(
    model: Any,
    dataset_dir: str | Path,
    out_dir: str | Path,
    *,
    policy_id: str,
    robot: str | None = None,
    action_space: str = "joint_positions",
    image_role: str | None = None,
    chunking: dict[str, Any] | None = None,
    sample_states: Sequence[Sequence[float]] | np.ndarray | None = None,
    sample_images: Sequence[Any] | np.ndarray | None = None,
    max_abs_err: float = DEFAULT_MAX_ABS_ERR,
    opset_version: int = 13,
    state_input_name: str = "observation.state",
    action_output_name: str = "action",
    image_layout: str = "NCHW",
    description: str = "",
    overwrite: bool = False,
    min_std: float = DEFAULT_MIN_STD,
    num_random_samples: int = 8,
    seed: int = 0,
) -> ExportResult:
    """Export a PyTorch model + LeRobot v3.0 dataset metadata to a validated ``rebot-onnx-policy/v1`` package.

    Requires PyTorch (lazy-imported). Automatically loads ``meta/info.json`` and
    ``meta/stats.json``, exports to ONNX via :func:`export_pytorch_to_onnx`, and
    verifies PyTorch vs ``onnxruntime`` numerical parity within ``max_abs_err``.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(f"PyTorch is required for export_pytorch_policy_from_dataset: {exc}") from exc

    meta = load_lerobot_dataset_metadata(dataset_dir, min_std=min_std)
    rng = np.random.default_rng(seed)

    if sample_states is None:
        if num_random_samples < 1:
            raise ValueError(f"num_random_samples must be >= 1, got {num_random_samples}")
        states_arr = rng.normal(loc=0.0, scale=1.0, size=(num_random_samples, meta.state_dim)).astype(np.float32)
    else:
        states_arr = np.asarray(sample_states, dtype=np.float32)
        if states_arr.ndim == 1:
            states_arr = states_arr.reshape(1, -1)

    images_arr: np.ndarray | None = None
    input_names = [state_input_name]
    dynamic_axes: dict[str, Any] = {
        state_input_name: {0: "batch"},
        action_output_name: {0: "batch"},
    }

    if image_role is not None:
        image_key, img_spec = _resolve_image_input_spec(meta, image_role, image_layout)
        d1, d2, d3 = (int(v) for v in img_spec["shape"][1:])
        if sample_images is None:
            images_arr = rng.uniform(0.0, 1.0, size=(states_arr.shape[0], d1, d2, d3)).astype(np.float32)
        else:
            images_arr = np.asarray(sample_images, dtype=np.float32)
            if images_arr.ndim == 3:
                images_arr = images_arr.reshape(1, *images_arr.shape)
        input_names.append(image_key)
        dynamic_axes[image_key] = {0: "batch"}

    if hasattr(model, "eval") and callable(model.eval):
        model.eval()

    if images_arr is not None:
        dummy_inputs: Any = (
            torch.from_numpy(np.ascontiguousarray(states_arr[:1], dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(images_arr[:1], dtype=np.float32)),
        )

        def _torch_ref(state_batch: np.ndarray, image_batch: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                out = model(
                    torch.from_numpy(np.ascontiguousarray(state_batch, dtype=np.float32)),
                    torch.from_numpy(np.ascontiguousarray(image_batch, dtype=np.float32)),
                )
                if isinstance(out, (tuple, list)):
                    out = out[0]
                return np.asarray(out.detach().cpu().numpy(), dtype=np.float32)
    else:
        dummy_inputs = torch.from_numpy(np.ascontiguousarray(states_arr[:1], dtype=np.float32))

        def _torch_ref(state_batch: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                out = model(torch.from_numpy(np.ascontiguousarray(state_batch, dtype=np.float32)))
                if isinstance(out, (tuple, list)):
                    out = out[0]
                return np.asarray(out.detach().cpu().numpy(), dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix=".rebot-torch-export-") as tmp_str:
        tmp_onnx = Path(tmp_str) / "model.onnx"
        export_pytorch_to_onnx(
            model,
            dummy_inputs,
            tmp_onnx,
            input_names=input_names,
            output_names=[action_output_name],
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
        )
        return export_onnx_policy_package(
            out_dir,
            tmp_onnx,
            meta,
            robot=robot,
            policy_id=policy_id,
            action_space=action_space,
            image_role=image_role,
            chunking=chunking,
            reference_fn=_torch_ref,
            sample_states=states_arr,
            sample_images=images_arr,
            max_abs_err=max_abs_err,
            state_input_name=state_input_name,
            action_output_name=action_output_name,
            image_layout=image_layout,
            description=description,
            overwrite=overwrite,
            min_std=min_std,
        )


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the ``rebot-policy-export`` CLI."""
    parser = argparse.ArgumentParser(
        prog="rebot-policy-export",
        description="Package an ONNX model and a LeRobot v3.0 dataset into a rebot-onnx-policy/v1 directory.",
    )
    parser.add_argument("--onnx", required=True, help="Path to existing .onnx model file")
    parser.add_argument("--dataset", required=True, help="Path to LeRobot v3.0 dataset directory")
    parser.add_argument("--out", "-o", required=True, help="Output policy package directory")
    parser.add_argument(
        "--policy-id",
        default=None,
        help="Policy identifier written to policy.json (default: output directory name)",
    )
    parser.add_argument(
        "--robot",
        default=None,
        help="Target robot id or alias (e.g. b601dm, so-arm101); required if omitted in dataset meta/info.json",
    )
    parser.add_argument(
        "--action-space",
        default="joint_positions",
        help="Explicit action_space written to policy.json (default: joint_positions)",
    )
    parser.add_argument(
        "--image-role",
        default=None,
        help="Optional camera role or observation.images.<role> feature key to bind from dataset",
    )
    parser.add_argument(
        "--image-layout",
        default="NCHW",
        choices=("NCHW", "NHWC"),
        help="Tensor layout for image input when --image-role is set (default: NCHW)",
    )
    parser.add_argument(
        "--vision-source",
        default=None,
        choices=(VIDEO_EMBEDDING_SOURCE,),
        help="Optional vision source mode (e.g. video_embedding)",
    )
    parser.add_argument("--embedding-dim", type=int, default=None, help="Embedding dimension D for video_embedding")
    parser.add_argument("--history-len", type=int, default=None, help="Embedding history length T >= 1")
    parser.add_argument(
        "--max-staleness-ms",
        type=int,
        default=None,
        help="Max embedding staleness in ms (integer in [1, 500])",
    )
    parser.add_argument(
        "--max-window-span-ms",
        type=int,
        default=None,
        help="Max embedding window span in ms (integer in [1, 2000])",
    )
    parser.add_argument(
        "--fps-staleness-budget-ms",
        type=int,
        default=None,
        help="Optional FPS-derived staleness budget in ms (integer >= 1)",
    )
    parser.add_argument("--encoder", default=None, help="Path to frozen encoder.onnx for SHA-256 binding")
    parser.add_argument("--preprocess-config", default=None, help="Path to preprocess.json for SHA-256 binding")
    parser.add_argument(
        "--embedding-input-name",
        default=None,
        help="Optional separate ONNX embedding input tensor name (omit for concatenated [state, emb] input)",
    )
    parser.add_argument("--state-input-name", default="observation.state", help="ONNX state input tensor name")
    parser.add_argument("--action-output-name", default="action", help="ONNX action output tensor name")
    parser.add_argument("--chunk-size", type=int, default=None, help="Action chunk size in 1..=128")
    parser.add_argument(
        "--replan-every",
        type=int,
        default=None,
        help="Control periods between replans in 1..=chunk_size (default: chunk_size)",
    )
    parser.add_argument(
        "--temporal-ensemble-k",
        type=float,
        default=None,
        help="Optional temporal ensemble exponential decay k >= 0",
    )
    parser.add_argument("--description", default="", help="Optional human-readable policy description")
    parser.add_argument(
        "--min-std",
        type=float,
        default=DEFAULT_MIN_STD,
        help=f"Lower-bound clamp for zero std entries in stats.json (default: {DEFAULT_MIN_STD:g})",
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing non-empty output dir")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON summary including policy_sha256",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``rebot-policy-export``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    policy_id = args.policy_id if args.policy_id is not None else Path(args.out).name

    vision_arg: dict[str, Any] | None = None
    if args.vision_source == VIDEO_EMBEDDING_SOURCE:
        vision_arg = {
            "source": VIDEO_EMBEDDING_SOURCE,
            "layout": "embedding_v1",
            "embedding_dim": args.embedding_dim,
            "history_len": args.history_len,
            "max_staleness_ms": args.max_staleness_ms,
            "max_window_span_ms": args.max_window_span_ms,
        }
        if args.fps_staleness_budget_ms is not None:
            vision_arg["fps_staleness_budget_ms"] = args.fps_staleness_budget_ms

    chunking_arg: dict[str, Any] | None = None
    if args.chunk_size is not None or args.replan_every is not None or args.temporal_ensemble_k is not None:
        chunking_arg = {}
        if args.chunk_size is not None:
            chunking_arg["chunk_size"] = args.chunk_size
        if args.replan_every is not None:
            chunking_arg["replan_every"] = args.replan_every
        if args.temporal_ensemble_k is not None:
            chunking_arg["temporal_ensemble_k"] = args.temporal_ensemble_k

    try:
        result = export_onnx_policy_package(
            args.out,
            args.onnx,
            args.dataset,
            robot=args.robot,
            policy_id=policy_id,
            action_space=args.action_space,
            image_role=args.image_role,
            vision=vision_arg,
            chunking=chunking_arg,
            encoder_path=args.encoder,
            preprocess_path=args.preprocess_config,
            embedding_input_name=args.embedding_input_name,
            state_input_name=args.state_input_name,
            action_output_name=args.action_output_name,
            image_layout=args.image_layout,
            description=args.description,
            overwrite=args.overwrite,
            min_std=args.min_std,
        )
    except (FileNotFoundError, FileExistsError, ValueError, TypeError, RuntimeError) as exc:
        print(f"rebot-policy-export: error: {exc}", file=sys.stderr)
        return 1

    summary: dict[str, Any] = {
        "out_dir": str(result.out_dir),
        "policy_id": result.manifest.name,
        "robot": result.manifest.robot,
        "unit_mode": result.manifest.unit_mode,
        "action_space": result.manifest.action_space,
        "action_dim": result.manifest.action_dim,
        "fps": result.manifest.fps,
        "joint_names": list(result.manifest.joint_names or ()),
        "policy_sha256": result.policy_sha256,
        "model_sha256": result.model_sha256,
    }
    if result.manifest.chunking is not None:
        summary["chunking"] = result.manifest.chunking
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(
            f"Exported {result.manifest.format} package '{result.manifest.name}' -> {result.out_dir}\n"
            f"  robot={result.manifest.robot} unit_mode={result.manifest.unit_mode} "
            f"action_space={result.manifest.action_space} fps={result.manifest.fps} "
            f"action_dim={result.manifest.action_dim}\n"
            f"  policy_sha256={result.policy_sha256}\n"
            f"  model_sha256={result.model_sha256}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
