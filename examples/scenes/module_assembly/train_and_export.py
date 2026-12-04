"""Train single-wrist-camera ACT-lite (MobileNetV3-Small + SpatialSoftmax 128-d INT8 + 1.41M RMLP head)
for the de-sensitized built-in `module_assembly` sandbox scene, and export BOTH:
  1. SG2002 reCamera bundle: model.rmlp + vision_encoder_cv181x_int8.cvimodel + policy.json + preprocess.json
  2. Browser Playground single-file ONNX: browser_policy.onnx (self-contained, for onnxruntime-web)
"""

from __future__ import annotations

import argparse
import copy
import errno
import fcntl
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import time
import uuid
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Sampler

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
RMLP_MAGIC = b"RMLP\x01"
ACT_NONE = 0
ACT_GELU = 3
EXPECTED_STATE_DIM = 7
EXPECTED_IMAGE_HW = (224, 224)
_B601_ARM_JOINT_ALIASES: tuple[frozenset[str], ...] = tuple(
    frozenset({f"joint{i}", f"joint_{i}"}) for i in range(1, 7)
)
BUNDLE_OUTPUT_FILES = (
    "model.rmlp",
    "vision_encoder.onnx",
    "browser_policy.onnx",
    "preprocess.json",
    "policy.json",
    "export_report.json",
    "vision_encoder_cv181x_int8.cvimodel",
    "tpu_export.log",
)
BUNDLE_OUTPUT_SUBDIRS = ("cali_images", "tpu_work")


def _parse_positive_int(raw: Any, label: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be a positive integer, got {raw!r}")
    if isinstance(raw, int):
        if raw <= 0:
            raise ValueError(f"{label} must be a positive integer, got {raw!r}")
        return int(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw) or raw <= 0.0 or not raw.is_integer():
            raise ValueError(f"{label} must be a positive integer, got {raw!r}")
        return int(raw)
    raise ValueError(f"{label} must be a positive integer, got {raw!r}")


def _parse_non_negative_int(raw: Any, label: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"{label} must be a non-negative integer, got {raw!r}")
    return int(raw)


def _parse_joint_names(raw: Any, label: str) -> list[str]:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"{label} must be a non-empty list of strings, got {raw!r}")
    out: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{label}[{idx}] must be a non-empty string, got {item!r}")
        out.append(item)
    if len(set(out)) != len(out):
        raise ValueError(f"{label} must not contain duplicate joint names: {out!r}")
    return out


def _validate_b601_joint_order(joint_names: Sequence[str], source_label: str) -> None:
    if len(joint_names) != EXPECTED_STATE_DIM:
        raise ValueError(
            f"{source_label} joint_names length must be {EXPECTED_STATE_DIM}, "
            f"got {len(joint_names)}: {list(joint_names)!r}"
        )
    for idx, (name, allowed) in enumerate(zip(joint_names[:6], _B601_ARM_JOINT_ALIASES), start=1):
        if name not in allowed:
            raise ValueError(
                f"{source_label} arm joint_names {list(joint_names[:6])!r} must match B601-DM order "
                f"(position {idx} got {name!r}, expected one of {sorted(allowed)!r})"
            )
    gripper_joint = joint_names[6].lower()
    if not (
        gripper_joint in {"gripper", "joint7", "joint_7", "jaw"}
        or "gripper" in gripper_joint
        or "jaw" in gripper_joint
    ):
        raise ValueError(
            f"{source_label} 7th joint {joint_names[6]!r} must be a gripper joint "
            f"(expected e.g. 'gripper', 'joint7', 'joint_7', or 'jaw')"
        )


def _parse_float_vector(
    raw: Any,
    expected_dim: int,
    label: str,
    *,
    require_positive: bool = False,
) -> list[float]:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise ValueError(f"{label} must be a 1-D sequence of length {expected_dim}, got shape {raw.shape}")
        items = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise ValueError(f"{label} must be a sequence of length {expected_dim}, got {type(raw).__name__}")
    if len(items) != expected_dim:
        raise ValueError(f"{label} length ({len(items)}) does not match expected_dim ({expected_dim})")
    out: list[float] = []
    for idx, val in enumerate(items):
        if (
            isinstance(val, bool)
            or isinstance(val, (complex, np.complexfloating))
            or not isinstance(val, (int, float, np.number))
        ):
            raise ValueError(f"{label}[{idx}] must be a finite float, got {val!r}")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"{label}[{idx}] must be finite, got {val!r}")
        with np.errstate(over="ignore", under="ignore"):
            f32 = float(np.float32(fval))
        if not math.isfinite(f32):
            raise ValueError(f"{label}[{idx}] must be finite in float32, got {val!r}")
        if require_positive and (fval <= 0.0 or f32 <= 0.0):
            raise ValueError(f"{label}[{idx}] must be strictly positive in float32 (> 0), got {val!r}")
        out.append(fval)
    return out


def _validate_canonical_stats(
    state_mean: Any,
    state_std: Any,
    action_mean: Any,
    action_std: Any,
    *,
    expected_dim: int = EXPECTED_STATE_DIM,
    source_label: str = "stats",
) -> dict[str, dict[str, list[float]]]:
    return {
        "observation.state": {
            "mean": _parse_float_vector(state_mean, expected_dim, f"{source_label} observation.state.mean"),
            "std": _parse_float_vector(
                state_std, expected_dim, f"{source_label} observation.state.std", require_positive=True
            ),
        },
        "action": {
            "mean": _parse_float_vector(action_mean, expected_dim, f"{source_label} action.mean"),
            "std": _parse_float_vector(action_std, expected_dim, f"{source_label} action.std", require_positive=True),
        },
    }


def _validate_stats_dict(
    stats: Any,
    *,
    expected_dim: int = EXPECTED_STATE_DIM,
    source_label: str = "stats",
) -> dict[str, dict[str, list[float]]]:
    if not isinstance(stats, dict):
        raise ValueError(f"{source_label} must be a dictionary, got {type(stats).__name__}")
    obs_state = stats.get("observation.state")
    act = stats.get("action")
    if not isinstance(obs_state, dict) or not isinstance(act, dict):
        raise ValueError(f"{source_label} must contain 'observation.state' and 'action' dictionaries")
    return _validate_canonical_stats(
        obs_state.get("mean"),
        obs_state.get("std"),
        act.get("mean"),
        act.get("std"),
        expected_dim=expected_dim,
        source_label=source_label,
    )


def _check_optional_meta_compatibility(
    *,
    source_label: str,
    unit_mode: Any = None,
    joint_names: Any = None,
    fps: Any = None,
    expected_joint_names: Sequence[str] | None = None,
    expected_fps: int | None = None,
) -> None:
    if unit_mode is not None and unit_mode != "rad":
        raise ValueError(f"{source_label} declares unit_mode={unit_mode!r}, expected 'rad'")
    if joint_names is not None:
        parsed_jn = _parse_joint_names(joint_names, f"{source_label}.joint_names")
        if expected_joint_names is not None and parsed_jn != list(expected_joint_names):
            raise ValueError(
                f"{source_label} joint_names {parsed_jn!r} do not match expected {list(expected_joint_names)!r}"
            )
    if fps is not None:
        parsed_fps = _parse_positive_int(fps, f"{source_label}.fps")
        if expected_fps is not None and parsed_fps != int(expected_fps):
            raise ValueError(f"{source_label} fps ({parsed_fps}) does not match expected fps ({int(expected_fps)})")


def parse_data_specs(raw_items: Sequence[str]) -> list[tuple[Path, float]]:
    """Parse repeatable / comma-separated ``<path>[:<weight>]`` dataset specs."""
    if not raw_items:
        raise ValueError("--data requires at least one dataset specification")
    specs: list[tuple[Path, float]] = []
    for raw in raw_items:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"Empty --data entry: {raw!r}")
        for part in raw.split(","):
            tok = part.strip()
            if not tok:
                raise ValueError(f"Empty dataset entry in --data specification: {raw!r}")
            if ":" in tok:
                path_str, weight_str = tok.rsplit(":", 1)
                if not weight_str:
                    if Path(tok).exists():
                        specs.append((Path(tok), 1.0))
                        continue
                    raise ValueError(f"Empty weight in --data spec: {tok!r}")
                try:
                    weight = float(weight_str)
                except ValueError:
                    if Path(tok).exists():
                        specs.append((Path(tok), 1.0))
                        continue
                    raise ValueError(
                        f"Invalid --data spec {tok!r}: weight {weight_str!r} is not a positive finite float "
                        "and path does not exist"
                    ) from None
                if not path_str.strip():
                    raise ValueError(f"Empty path in --data spec: {tok!r}")
                if not math.isfinite(weight) or weight <= 0.0:
                    raise ValueError(f"Weight in --data spec {tok!r} must be finite and > 0, got {weight!r}")
                specs.append((Path(path_str.strip()), weight))
            else:
                specs.append((Path(tok), 1.0))
    if not specs:
        raise ValueError("--data requires at least one dataset specification")
    return specs


def load_stats_from(
    source: Path,
    *,
    expected_dim: int = EXPECTED_STATE_DIM,
    expected_joint_names: Sequence[str] | None = None,
    expected_fps: int | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Load and validate canonical normalization stats from a ``.pt`` checkpoint,
    ``policy.json``, ``stats.json``, or directory containing one of them.
    """
    src = Path(source)
    if not src.exists():
        raise FileNotFoundError(f"Stats source does not exist: {src}")

    if src.is_dir():
        candidates = (src / "meta" / "stats.json", src / "policy.json", src / "stats.json")
        resolved = next((p for p in candidates if p.is_file()), None)
        if resolved is None:
            raise FileNotFoundError(
                f"No stats file found in directory {src} (checked meta/stats.json, policy.json, stats.json)"
            )
        src = resolved

    if src.suffix.lower() in {".pt", ".pth"}:
        ckpt = torch.load(src, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or not isinstance(ckpt.get("meta"), dict):
            raise ValueError(f"Checkpoint {src} does not contain a valid 'meta' dictionary")
        meta = ckpt["meta"]
        _check_optional_meta_compatibility(
            source_label=str(src),
            unit_mode=meta.get("unit_mode"),
            joint_names=meta.get("joint_names"),
            fps=meta.get("fps"),
            expected_joint_names=expected_joint_names,
            expected_fps=expected_fps,
        )
        return _validate_stats_dict(meta.get("stats"), expected_dim=expected_dim, source_label=str(src))

    payload = json.loads(src.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Stats JSON {src} must be an object, got {type(payload).__name__}")

    if "normalization" in payload or src.name == "policy.json":
        norm = payload.get("normalization")
        if not isinstance(norm, dict):
            raise ValueError(f"Policy manifest {src} must contain a 'normalization' dictionary")
        top_jn = payload.get("joint_names")
        state_jn = None
        inputs = payload.get("inputs")
        if isinstance(inputs, dict) and isinstance(inputs.get("state"), dict):
            state_jn = inputs["state"].get("joint_names")
        if top_jn is not None and state_jn is not None and list(top_jn) != list(state_jn):
            raise ValueError(
                f"Policy manifest {src} has conflicting joint_names between top-level {top_jn!r} "
                f"and inputs.state.joint_names {state_jn!r}"
            )
        manifest_jn = top_jn if top_jn is not None else state_jn
        _check_optional_meta_compatibility(
            source_label=str(src),
            unit_mode=payload.get("unit_mode"),
            joint_names=manifest_jn,
            fps=payload.get("fps"),
            expected_joint_names=expected_joint_names,
            expected_fps=expected_fps,
        )
        return _validate_canonical_stats(
            norm.get("state_mean"),
            norm.get("state_std"),
            norm.get("action_mean"),
            norm.get("action_std"),
            expected_dim=expected_dim,
            source_label=str(src),
        )

    if "observation.state" in payload and "action" in payload:
        _check_optional_meta_compatibility(
            source_label=str(src),
            unit_mode=payload.get("unit_mode"),
            joint_names=payload.get("joint_names"),
            fps=payload.get("fps"),
            expected_joint_names=expected_joint_names,
            expected_fps=expected_fps,
        )
        sibling_info_path: Path | None = None
        for cand_src in (src, src.resolve()):
            if (
                cand_src.name == "stats.json"
                and cand_src.parent.name == "meta"
                and (cand_src.parent / "info.json").is_file()
            ):
                sibling_info_path = cand_src.parent / "info.json"
                break
        if sibling_info_path is not None:
            sibling_info = json.loads(sibling_info_path.read_text())
            if not isinstance(sibling_info, dict):
                raise ValueError(f"{sibling_info_path} must be a JSON object")
            _check_optional_meta_compatibility(
                source_label=str(sibling_info_path),
                unit_mode=sibling_info.get("unit_mode"),
                joint_names=sibling_info.get("joint_names"),
                fps=sibling_info.get("fps"),
                expected_joint_names=expected_joint_names,
                expected_fps=expected_fps,
            )
        return _validate_stats_dict(payload, expected_dim=expected_dim, source_label=str(src))

    raise ValueError(
        f"Unrecognized stats format in {src}: expected a .pt checkpoint, policy.json with 'normalization', "
        "or stats.json with 'observation.state' and 'action'"
    )


def validate_dataset_info(
    dataset_dir: Path,
    *,
    expected_dim: int = EXPECTED_STATE_DIM,
    check_b601_joint_order: bool = False,
    strict_s2r: bool = False,
) -> dict[str, Any]:
    """Validate ``meta/info.json`` for a single dataset root."""
    info_path = dataset_dir / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Dataset metadata missing: {info_path}")
    info = json.loads(info_path.read_text())
    if not isinstance(info, dict):
        raise ValueError(f"{info_path} must be a JSON object")

    if strict_s2r:
        unit_mode = info.get("unit_mode")
        if unit_mode != "rad":
            raise ValueError(f"{info_path} must declare unit_mode='rad', got {unit_mode!r}")
    elif "unit_mode" in info and info["unit_mode"] != "rad":
        raise ValueError(f"{info_path} must declare unit_mode='rad', got {info['unit_mode']!r}")

    fps = _parse_positive_int(info.get("fps"), f"{info_path}.fps")
    joint_names = _parse_joint_names(info.get("joint_names"), f"{info_path}.joint_names")
    if len(joint_names) != expected_dim:
        raise ValueError(
            f"{info_path} joint_names length ({len(joint_names)}) does not match expected_dim ({expected_dim})"
        )
    if strict_s2r or check_b601_joint_order:
        _validate_b601_joint_order(joint_names, str(info_path))

    raw_hw = info.get("image_size_hw")
    if strict_s2r and raw_hw is None:
        raise ValueError(f"{info_path} must declare image_size_hw={list(EXPECTED_IMAGE_HW)}, got {raw_hw!r}")
    if raw_hw is not None:
        if (
            not isinstance(raw_hw, (list, tuple))
            or len(raw_hw) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in raw_hw)
            or (int(raw_hw[0]), int(raw_hw[1])) != EXPECTED_IMAGE_HW
        ):
            raise ValueError(f"{info_path} image_size_hw must be {list(EXPECTED_IMAGE_HW)}, got {raw_hw!r}")

    normalized = dict(info)
    normalized["fps"] = fps
    normalized["unit_mode"] = "rad"
    normalized["joint_names"] = joint_names
    return normalized


def validate_cross_root_infos(
    dataset_dirs: Sequence[Path],
    *,
    expected_dim: int = EXPECTED_STATE_DIM,
    check_b601_joint_order: bool = False,
    strict_s2r: bool = False,
) -> list[dict[str, Any]]:
    """Validate every dataset root's ``meta/info.json`` and enforce cross-root compatibility."""
    if not dataset_dirs:
        raise ValueError("At least one dataset directory is required")
    infos = [
        validate_dataset_info(
            root,
            expected_dim=expected_dim,
            check_b601_joint_order=check_b601_joint_order,
            strict_s2r=strict_s2r,
        )
        for root in dataset_dirs
    ]
    ref = infos[0]
    for root, info in zip(dataset_dirs[1:], infos[1:]):
        if info["fps"] != ref["fps"]:
            raise ValueError(
                f"Cross-root fps mismatch: {root} has fps={info['fps']}, "
                f"but primary root {dataset_dirs[0]} has fps={ref['fps']}"
            )
        if info["joint_names"] != ref["joint_names"]:
            raise ValueError(
                f"Cross-root joint_names mismatch: {root} has {info['joint_names']!r}, "
                f"but primary root {dataset_dirs[0]} has {ref['joint_names']!r}"
            )
    return infos


def _load_and_validate_resume_checkpoint(
    resume_path: Path,
    *,
    chunk_size: int,
    hidden_dim: int,
    primary_info: dict[str, Any],
) -> dict[str, Any]:
    if not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
    ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model_state"), dict):
        raise ValueError(f"Resume checkpoint {resume_path} must be a dict containing 'model_state'")

    model_state = ckpt["model_state"]
    if not model_state:
        raise ValueError(f"Resume checkpoint {resume_path} has an empty 'model_state'")
    for key, tensor in model_state.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"Resume checkpoint {resume_path} model_state[{key!r}] must be a Tensor, got {type(tensor).__name__}"
            )
        if tensor.is_complex():
            raise ValueError(
                f"Resume checkpoint {resume_path} model_state[{key!r}] must not be complex ({tensor.dtype})"
            )
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Resume checkpoint {resume_path} model_state[{key!r}] contains non-finite values")

    meta = ckpt.get("meta")
    if not isinstance(meta, dict):
        raise ValueError(f"Resume checkpoint {resume_path} must contain a 'meta' dictionary")

    if meta.get("chunk_size") is None:
        raise ValueError(f"Resume checkpoint {resume_path} meta is missing required 'chunk_size'")
    ckpt_chunk = _parse_positive_int(meta["chunk_size"], f"{resume_path} meta.chunk_size")
    if ckpt_chunk != int(chunk_size):
        raise ValueError(
            f"Resume checkpoint {resume_path} chunk_size ({ckpt_chunk}) does not match --chunk-size ({chunk_size})"
        )

    if meta.get("hidden_dim") is None:
        raise ValueError(f"Resume checkpoint {resume_path} meta is missing required 'hidden_dim'")
    ckpt_hidden = _parse_positive_int(meta["hidden_dim"], f"{resume_path} meta.hidden_dim")
    if ckpt_hidden != int(hidden_dim):
        raise ValueError(
            f"Resume checkpoint {resume_path} hidden_dim ({ckpt_hidden}) does not match --hidden-dim ({hidden_dim})"
        )

    if meta.get("stats") is not None:
        meta["stats"] = _validate_stats_dict(
            meta["stats"], expected_dim=len(primary_info["joint_names"]), source_label=f"{resume_path} meta.stats"
        )

    _check_optional_meta_compatibility(
        source_label=str(resume_path),
        unit_mode=meta.get("unit_mode"),
        joint_names=meta.get("joint_names"),
        fps=meta.get("fps"),
        expected_joint_names=primary_info["joint_names"],
        expected_fps=primary_info["fps"],
    )

    missing_legacy = [k for k in ("joint_names", "fps", "unit_mode") if meta.get(k) is None]
    if missing_legacy:
        warnings.warn(
            f"Resume checkpoint {resume_path} is missing legacy metadata fields {missing_legacy}; "
            "proceeding after chunk_size/hidden_dim validation.",
            UserWarning,
            stacklevel=2,
        )
    return ckpt


def _validate_output_dir(path: Path, label: str) -> None:
    if (path.exists() or path.is_symlink()) and not path.is_dir():
        raise ValueError(f"{label} exists and is not a directory: {path}")
    for parent in path.parents:
        if parent.exists() or parent.is_symlink():
            if not parent.is_dir():
                raise ValueError(f"{label} parent path exists and is not a directory: {parent}")
            break


def _paths_same_file(a: Path, b: Path) -> bool:
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        return False
    return False


def _is_same_or_within(candidate: Path, directory: Path) -> bool:
    return candidate == directory or directory in candidate.parents


def _check_output_collisions(
    *,
    resume_path: Path | None,
    stats_source: Path,
    ckpt_path: Path,
    bundle_dir: Path,
    dataset_dirs: Sequence[Path] = (),
) -> None:
    if ckpt_path.exists() and ckpt_path.is_dir():
        raise ValueError(f"Output checkpoint path exists and is a directory: {ckpt_path}")

    resolved_ckpt = ckpt_path.resolve()
    resolved_ckpt_dir = ckpt_path.parent.resolve()
    resolved_bundle = bundle_dir.resolve()
    bundle_targets = [bundle_dir / name for name in (*BUNDLE_OUTPUT_FILES, *BUNDLE_OUTPUT_SUBDIRS)]

    if _is_same_or_within(resolved_bundle, resolved_ckpt) or _paths_same_file(bundle_dir, ckpt_path):
        raise ValueError(
            f"Output bundle directory {bundle_dir} collides with output checkpoint {ckpt_path}; "
            "pass separate --ckpt-dir and --bundle-dir"
        )
    for target in bundle_targets:
        target_candidates = [resolved_bundle / target.name]
        if target.exists() or target.is_symlink():
            target_candidates.append(target.resolve())
        for cand in target_candidates:
            if (
                _is_same_or_within(resolved_ckpt, cand)
                or _is_same_or_within(resolved_ckpt_dir, cand)
                or _paths_same_file(ckpt_path, target)
                or _paths_same_file(ckpt_path.parent, target)
            ):
                raise ValueError(
                    f"Output checkpoint {ckpt_path} collides with bundle output target {target}; "
                    "pass separate --ckpt-dir and --bundle-dir"
                )

    protected: list[tuple[str, Path, Path]] = []
    if resume_path is not None:
        protected.append(("--resume", resume_path, resume_path))
    protected.append(("stats source", stats_source, stats_source))
    if stats_source.is_dir():
        for cand in (
            stats_source / "meta" / "stats.json",
            stats_source / "policy.json",
            stats_source / "stats.json",
        ):
            if cand.is_file():
                protected.append(("stats source", stats_source, cand))
                break
    for ds_dir in dataset_dirs:
        protected.append(("input dataset", ds_dir, ds_dir))
        for ds_meta in (ds_dir / "meta" / "info.json", ds_dir / "meta" / "stats.json"):
            if ds_meta.exists() or ds_meta.is_symlink():
                protected.append(("input dataset", ds_dir, ds_meta))

    for label, display_src, prot_path in protected:
        resolved_prot = prot_path.resolve()
        prot_parent_resolved = prot_path.parent.resolve()

        if (
            resolved_prot == resolved_ckpt
            or _is_same_or_within(resolved_ckpt, resolved_prot)
            or _is_same_or_within(resolved_prot, resolved_ckpt)
            or _paths_same_file(ckpt_path, prot_path)
        ):
            raise ValueError(
                f"Output checkpoint {ckpt_path} collides with {label} {display_src}; pass a separate --ckpt-dir"
            )

        if (
            _is_same_or_within(resolved_prot, resolved_bundle)
            or _is_same_or_within(resolved_bundle, resolved_prot)
            or _is_same_or_within(prot_parent_resolved, resolved_bundle)
            or _paths_same_file(bundle_dir, prot_path)
        ):
            raise ValueError(
                f"Output bundle directory {bundle_dir} would overwrite {label} {display_src} "
                f"(collides with {label}); pass a separate --bundle-dir"
            )

        for target in bundle_targets:
            if target.exists() or target.is_symlink():
                target_res = target.resolve()
                if (
                    target_res == resolved_prot
                    or _is_same_or_within(resolved_prot, target_res)
                    or _is_same_or_within(target_res, resolved_prot)
                    or _paths_same_file(target, prot_path)
                ):
                    raise ValueError(
                        f"Output bundle target {target} would overwrite {label} {display_src} "
                        f"(collides with {label}); pass a separate --bundle-dir"
                    )


class WeightedBatchSampler(Sampler[list[int]]):
    """Per-batch weighted sampler across concatenated datasets with cyclic small-dataset wrap."""

    def __init__(
        self,
        lengths: Sequence[int],
        weights: Sequence[float],
        batch_size: int,
        num_batches: int | None = None,
        seed: int | None = None,
    ) -> None:
        if not lengths:
            raise ValueError("WeightedBatchSampler requires at least one dataset")
        if len(lengths) != len(weights):
            raise ValueError(f"lengths ({len(lengths)}) and weights ({len(weights)}) must have the same length")
        self.lengths = [_parse_positive_int(n, f"lengths[{i}]") for i, n in enumerate(lengths)]
        raw_w: list[float] = []
        for i, w in enumerate(weights):
            if isinstance(w, bool) or not isinstance(w, (int, float, np.number)):
                raise ValueError(f"weights[{i}] must be a positive finite float, got {w!r}")
            fw = float(w)
            if not math.isfinite(fw) or fw <= 0.0:
                raise ValueError(f"weights[{i}] must be finite and > 0, got {w!r}")
            raw_w.append(fw)
        self.batch_size = _parse_positive_int(batch_size, "batch_size")
        total_len = sum(self.lengths)
        if num_batches is None:
            self.num_batches = max(1, math.ceil(total_len / self.batch_size))
        else:
            self.num_batches = _parse_positive_int(num_batches, "num_batches")

        w_arr = np.asarray(raw_w, dtype=np.float64)
        w_arr = w_arr / w_arr.max()
        self.probs = w_arr / w_arr.sum()
        self.offsets: list[int] = []
        acc = 0
        for n in self.lengths:
            self.offsets.append(acc)
            acc += n

        self._rng = np.random.default_rng(seed)
        self._streams: list[np.ndarray] = [self._rng.permutation(n) for n in self.lengths]
        self._cursors: list[int] = [0 for _ in self.lengths]

    def __len__(self) -> int:
        return self.num_batches

    def _draw_local(self, ds_idx: int, count: int) -> np.ndarray:
        if count <= 0:
            return np.empty(0, dtype=np.int64)
        length = self.lengths[ds_idx]
        out = np.empty(count, dtype=np.int64)
        filled = 0
        while filled < count:
            pos = self._cursors[ds_idx]
            if pos >= length:
                self._streams[ds_idx] = self._rng.permutation(length)
                pos = 0
            avail = length - pos
            take = min(avail, count - filled)
            out[filled : filled + take] = self._streams[ds_idx][pos : pos + take]
            self._cursors[ds_idx] = pos + take
            filled += take
        return out

    def _batch_counts(self) -> np.ndarray:
        raw = self.batch_size * self.probs
        counts = np.floor(raw).astype(np.int64)
        rem = int(self.batch_size - int(counts.sum()))
        if rem > 0:
            frac = np.clip(raw - counts, 0.0, None)
            nz_idx = np.flatnonzero(frac > 0.0)
            if len(nz_idx) > 0:
                nz_frac = frac[nz_idx]
                cdf = np.cumsum(nz_frac * (rem / float(nz_frac.sum())))
                cdf[-1] = float(rem)
                u = float(self._rng.random())
                targets = np.minimum(np.arange(rem, dtype=np.float64) + u, np.nextafter(float(rem), 0.0))
                chosen_pos = np.minimum(np.searchsorted(cdf, targets, side="right"), len(nz_idx) - 1)
                picks = np.bincount(chosen_pos, minlength=len(nz_idx))
                counts[nz_idx] += picks
            else:
                chosen = self._rng.choice(len(self.lengths), size=rem, replace=True, p=self.probs)
                for idx in chosen:
                    counts[int(idx)] += 1
        assert int(counts.sum()) == self.batch_size and bool(np.all(counts >= 0))
        return counts

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.num_batches):
            counts = self._batch_counts()
            parts = [
                self._draw_local(m, int(c)) + self.offsets[m]
                for m, c in enumerate(counts)
                if int(c) > 0
            ]
            batch = np.concatenate(parts, axis=0)
            self._rng.shuffle(batch)
            yield batch.tolist()


class EpisodeChunkDataset(Dataset):
    def __init__(
        self,
        dataset_dir: Path,
        chunk_size: int = 24,
        stats: dict[str, dict[str, list[float]]] | None = None,
        *,
        _stats_validated: bool = False,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.chunk_size = _parse_positive_int(chunk_size, "chunk_size")
        if stats is None:
            resolved_stats = load_stats_from(self.dataset_dir / "meta" / "stats.json", expected_dim=EXPECTED_STATE_DIM)
        elif _stats_validated:
            resolved_stats = stats
        else:
            resolved_stats = _validate_stats_dict(stats, expected_dim=EXPECTED_STATE_DIM, source_label="provided stats")
        self.stats = copy.deepcopy(resolved_stats)
        self.state_mean = np.asarray(self.stats["observation.state"]["mean"], dtype=np.float32)
        self.state_std = np.asarray(self.stats["observation.state"]["std"], dtype=np.float32)
        self.action_mean = np.asarray(self.stats["action"]["mean"], dtype=np.float32)
        self.action_std = np.asarray(self.stats["action"]["std"], dtype=np.float32)

        ep_files = sorted((self.dataset_dir / "episodes").glob("ep_*.npz"))
        if not ep_files:
            raise ValueError(f"No episode files (ep_*.npz) found in {self.dataset_dir / 'episodes'}")

        self.episodes: list[dict[str, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []
        for ep_idx, p in enumerate(ep_files):
            with np.load(p) as d:
                for key in ("states", "actions", "images"):
                    if key not in d:
                        raise ValueError(f"Episode {p} is missing required array {key!r}")
                raw_states = np.asarray(d["states"])
                raw_actions = np.asarray(d["actions"])
                images = np.asarray(d["images"])
            if not np.issubdtype(raw_states.dtype, np.floating):
                raise ValueError(f"Episode {p} states dtype must be real floating-point, got {raw_states.dtype}")
            if not np.issubdtype(raw_actions.dtype, np.floating):
                raise ValueError(f"Episode {p} actions dtype must be real floating-point, got {raw_actions.dtype}")
            if raw_states.ndim != 2 or raw_states.shape[0] < 1 or raw_states.shape[1] != EXPECTED_STATE_DIM:
                raise ValueError(
                    f"Episode {p} states shape {raw_states.shape} must be (T>=1, {EXPECTED_STATE_DIM})"
                )
            if raw_actions.shape != raw_states.shape:
                raise ValueError(
                    f"Episode {p} actions shape {raw_actions.shape} does not match states shape {raw_states.shape}"
                )
            if (
                images.ndim != 4
                or images.shape[0] != raw_states.shape[0]
                or images.shape[1:] != (EXPECTED_IMAGE_HW[0], EXPECTED_IMAGE_HW[1], 3)
            ):
                raise ValueError(
                    f"Episode {p} images shape {images.shape} must be "
                    f"({raw_states.shape[0]}, {EXPECTED_IMAGE_HW[0]}, {EXPECTED_IMAGE_HW[1]}, 3)"
                )
            if images.dtype != np.uint8:
                raise ValueError(f"Episode {p} images dtype must be uint8, got {images.dtype}")
            if not np.all(np.isfinite(raw_states)) or not np.all(np.isfinite(raw_actions)):
                raise ValueError(f"Episode {p} contains non-finite values in states or actions")
            with np.errstate(over="ignore", under="ignore"):
                states = raw_states.astype(np.float32, copy=False)
                actions = raw_actions.astype(np.float32, copy=False)
            if not np.all(np.isfinite(states)) or not np.all(np.isfinite(actions)):
                raise ValueError(f"Episode {p} contains non-finite float32 values in states or actions")
            with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
                norm_states = (states - self.state_mean) / self.state_std
                norm_actions = (actions - self.action_mean) / self.action_std
            if not np.all(np.isfinite(norm_states)) or not np.all(np.isfinite(norm_actions)):
                raise ValueError(
                    f"Episode {p} produces non-finite values after normalization with provided stats"
                )
            self.episodes.append({"states": states, "actions": actions, "images": images})
            for t in range(len(states)):
                self.index.append((ep_idx, t))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, t = self.index[idx]
        ep = self.episodes[ep_idx]
        T = len(ep["states"])
        s = (ep["states"][t] - self.state_mean) / self.state_std

        end = min(t + self.chunk_size, T)
        a_slice = ep["actions"][t:end]
        pad_len = self.chunk_size - len(a_slice)
        if pad_len > 0:
            pad = np.repeat(ep["actions"][-1:], pad_len, axis=0)
            a_chunk = np.concatenate([a_slice, pad], axis=0)
            is_pad = np.zeros(self.chunk_size, dtype=np.float32)
            is_pad[len(a_slice) :] = 1.0
        else:
            a_chunk = a_slice
            is_pad = np.zeros(self.chunk_size, dtype=np.float32)
        a_norm = (a_chunk - self.action_mean) / self.action_std

        img = torch.from_numpy(ep["images"][t]).permute(2, 0, 1).float().div_(255.0)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return {
            "image": img,
            "state": torch.from_numpy(s),
            "action_chunk": torch.from_numpy(a_norm),
            "is_pad": torch.from_numpy(is_pad),
        }


def fake_quantize_int8(x: torch.Tensor) -> torch.Tensor:
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale
    return x + (q - x).detach()


class SpatialSoftmax(nn.Module):
    def __init__(self, height: int = 7, width: int = 7) -> None:
        super().__init__()
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        attn = F.softmax(feat.reshape(B, C, H * W), dim=-1)
        exp_x = torch.sum(attn * self.pos_x.view(1, 1, -1), dim=-1)
        exp_y = torch.sum(attn * self.pos_y.view(1, 1, -1), dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class PolicyHeadMLP(nn.Module):
    def __init__(self, input_dim: int = 135, hidden_dim: int = 768, chunk_size: int = 24, action_dim: int = 7) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, chunk_size * action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(x.shape[0], self.chunk_size, self.action_dim)


class ModuleAssemblyACTLite(nn.Module):
    def __init__(
        self,
        state_dim: int = 7,
        action_dim: int = 7,
        chunk_size: int = 24,
        embedding_dim: int = 128,
        hidden_dim: int = 768,
        pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        weights = tvm.MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
        mb = tvm.mobilenet_v3_small(weights=weights)
        self.vision_features = mb.features
        self.spatial_conv = nn.Conv2d(576, 32, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax(height=7, width=7)
        self.vision_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.semantic_proj = nn.Sequential(
            nn.Linear(576, embedding_dim - 64),
            nn.LayerNorm(embedding_dim - 64),
            nn.Tanh(),
        )
        self.head = PolicyHeadMLP(
            input_dim=state_dim + embedding_dim,
            hidden_dim=hidden_dim,
            chunk_size=chunk_size,
            action_dim=action_dim,
        )

    def encode_vision(self, image: torch.Tensor, quantize: bool = True) -> torch.Tensor:
        fmap = self.vision_features(image)
        kp = self.spatial_softmax(self.spatial_conv(fmap))
        sem = self.semantic_proj(self.vision_pool(fmap).flatten(1))
        emb = torch.cat([kp, sem], dim=-1)
        return fake_quantize_int8(emb) if quantize else emb

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        emb = self.encode_vision(image, quantize=True)
        return self.head(torch.cat([state, emb], dim=-1))


class _VisionExportWrapper(nn.Module):
    def __init__(self, policy: ModuleAssemblyACTLite) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.policy.encode_vision(image, quantize=False)


class _BrowserExportWrapper(nn.Module):
    """Single-file browser ONNX wrapper: (image [1,3,224,224], state [1,7]) -> action_chunk [1, K*7]."""

    def __init__(self, policy: ModuleAssemblyACTLite) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        emb = self.policy.encode_vision(image, quantize=False)
        out = self.policy.head(torch.cat([state, emb], dim=-1))
        return out.reshape(state.shape[0], -1)


def _gelu_exact_np(x: np.ndarray) -> np.ndarray:
    vec_erf = np.vectorize(math.erf, otypes=[np.float64])
    x64 = x.astype(np.float64)
    return (0.5 * x64 * (1.0 + vec_erf(x64 / math.sqrt(2.0)))).astype(np.float32)


def export_head_rmlp(policy: ModuleAssemblyACTLite, out_path: Path) -> tuple[float, int]:
    modules = list(policy.head.net.children())
    layers: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    i = 0
    while i < len(modules):
        mod = modules[i]
        assert isinstance(mod, nn.Linear)
        act = ACT_NONE
        if i + 1 < len(modules) and isinstance(modules[i + 1], nn.GELU):
            act = ACT_GELU
            i += 2
        else:
            i += 1
        w = np.ascontiguousarray(mod.weight.detach().cpu().numpy(), dtype="<f4")
        b = np.ascontiguousarray(mod.bias.detach().cpu().numpy(), dtype="<f4")
        layers.append((int(mod.in_features), int(mod.out_features), act, w, b))

    chunks = [RMLP_MAGIC, struct.pack("<I", len(layers))]
    for in_d, out_d, act, w, b in layers:
        chunks.append(struct.pack("<IIB", in_d, out_d, act))
        chunks.append(w.tobytes(order="C"))
        chunks.append(b.tobytes(order="C"))
    rmlp_bytes = b"".join(chunks)
    out_path.write_bytes(rmlp_bytes)

    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((16, layers[0][0])).astype(np.float32)
    with torch.no_grad():
        ref = policy.head.cpu().eval()(torch.from_numpy(x_np)).numpy().reshape(16, -1)
    max_err = 0.0
    for k in range(16):
        h = x_np[k]
        for _, _, act, w, b in layers:
            h = (w @ h + b).astype(np.float32)
            if act == ACT_GELU:
                h = _gelu_exact_np(h)
        max_err = max(max_err, float(np.max(np.abs(h - ref[k]))))
    return max_err, len(rmlp_bytes)


def _validate_model_finite(model: nn.Module, context: str) -> None:
    for name, param in model.named_parameters():
        if param.is_floating_point() and not bool(torch.isfinite(param).all()):
            raise ValueError(f"{context}: parameter {name!r} contains non-finite values ({param.dtype})")
    for name, buf in model.named_buffers():
        if buf.is_floating_point() and not bool(torch.isfinite(buf).all()):
            raise ValueError(f"{context}: buffer {name!r} contains non-finite values ({buf.dtype})")


def _commit_staged_dir(stage_dir: Path, bundle_dir: Path) -> None:
    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = bundle_dir.parent / f".{bundle_dir.name}.export.lock"
    with lock_path.open("a+") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if (bundle_dir.exists() or bundle_dir.is_symlink()) and not bundle_dir.is_dir():
                raise ValueError(f"--bundle-dir exists and is not a directory: {bundle_dir}")

            if not bundle_dir.exists() and not bundle_dir.is_symlink():
                os.replace(stage_dir, bundle_dir)
                return

            if not bundle_dir.is_symlink() and bundle_dir.is_dir() and not any(bundle_dir.iterdir()):
                try:
                    os.replace(stage_dir, bundle_dir)
                    return
                except OSError as exc:
                    if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                        raise

            tail = {"policy.json", "export_report.json"}
            entries = sorted(stage_dir.iterdir(), key=lambda p: (p.name in tail, p.name))

            # Pre-validate type compatibility for every staged entry before touching anything.
            for src_entry in entries:
                dst_entry = bundle_dir / src_entry.name
                if not (dst_entry.exists() or dst_entry.is_symlink()):
                    continue
                src_is_dir = src_entry.is_dir() and not src_entry.is_symlink()
                if src_is_dir:
                    if dst_entry.is_symlink() or not dst_entry.is_dir():
                        raise ValueError(
                            f"Cannot publish staged directory {src_entry.name!r} to {dst_entry}: "
                            "existing target is not a directory"
                        )
                else:
                    if dst_entry.is_dir():
                        raise ValueError(
                            f"Cannot publish staged file {src_entry.name!r} to {dst_entry}: "
                            "existing target is a directory"
                        )

            backup_dir = bundle_dir.parent / f".{bundle_dir.name}.bundle-bak-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            backup_dir.mkdir(parents=False, exist_ok=False)
            backed_up: list[str] = []
            moved_in: list[str] = []
            try:
                for src_entry in entries:
                    dst_entry = bundle_dir / src_entry.name
                    if dst_entry.exists() or dst_entry.is_symlink():
                        os.replace(dst_entry, backup_dir / src_entry.name)
                        backed_up.append(src_entry.name)

                for src_entry in entries:
                    dst_entry = bundle_dir / src_entry.name
                    os.replace(src_entry, dst_entry)
                    moved_in.append(src_entry.name)
            except BaseException:
                for name in reversed(moved_in):
                    dst_entry = bundle_dir / name
                    try:
                        if dst_entry.is_symlink() or dst_entry.is_file():
                            dst_entry.unlink()
                        elif dst_entry.is_dir():
                            shutil.rmtree(dst_entry)
                    except OSError:
                        pass
                restore_ok = True
                for name in reversed(backed_up):
                    bak_entry = backup_dir / name
                    if bak_entry.exists() or bak_entry.is_symlink():
                        try:
                            os.replace(bak_entry, bundle_dir / name)
                        except OSError:
                            restore_ok = False
                if restore_ok:
                    shutil.rmtree(backup_dir, ignore_errors=True)
                raise

            shutil.rmtree(backup_dir, ignore_errors=True)
            shutil.rmtree(stage_dir, ignore_errors=True)
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def export_bundles(
    policy: ModuleAssemblyACTLite,
    dataset_dir: Path,
    bundle_dir: Path,
    *,
    chunk_size: int,
    replan_every: int = 2,
    temporal_ensemble_k: float = 0.01,
    compile_cvimodel: bool = True,
    stats: dict[str, dict[str, list[float]]] | None = None,
    dataset_dirs: Sequence[Path] | None = None,
    primary_info: dict[str, Any] | None = None,
    _stats_validated: bool = False,
) -> dict[str, Any]:
    _validate_output_dir(bundle_dir, "--bundle-dir")
    info = (
        primary_info
        if primary_info is not None
        else validate_dataset_info(dataset_dir, expected_dim=EXPECTED_STATE_DIM)
    )
    joint_names = list(info["joint_names"])
    action_dim = len(joint_names)
    if stats is None:
        resolved_stats = load_stats_from(
            dataset_dir / "meta" / "stats.json",
            expected_dim=action_dim,
            expected_joint_names=joint_names,
            expected_fps=info["fps"],
        )
    elif _stats_validated:
        resolved_stats = stats
    else:
        resolved_stats = _validate_stats_dict(stats, expected_dim=action_dim, source_label="export stats")

    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = bundle_dir.parent / f".{bundle_dir.name}.bundle-tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    try:
        policy_cpu = policy.cpu().eval()

        rmlp_path = stage_dir / "model.rmlp"
        rmlp_err, rmlp_bytes = export_head_rmlp(policy_cpu, rmlp_path)
        print(f"[export] model.rmlp: {rmlp_bytes / (1024 * 1024):.2f} MB, max_err={rmlp_err:.2e}", flush=True)

        # Vision encoder ONNX (opset 13 for TPU-MLIR)
        vis_onnx = stage_dir / "vision_encoder.onnx"
        torch.onnx.export(
            _VisionExportWrapper(policy_cpu),
            torch.zeros((1, 3, 224, 224), dtype=torch.float32),
            str(vis_onnx),
            input_names=["image"],
            output_names=["embedding"],
            opset_version=13,
            dynamo=False,
        )

        # Single-file browser ONNX (opset 13, self-contained for onnxruntime-web)
        browser_onnx = stage_dir / "browser_policy.onnx"
        torch.onnx.export(
            _BrowserExportWrapper(policy_cpu),
            (torch.zeros((1, 3, 224, 224), dtype=torch.float32), torch.zeros((1, 7), dtype=torch.float32)),
            str(browser_onnx),
            input_names=["observation.images.wrist", "observation.state"],
            output_names=["action_chunk"],
            opset_version=13,
            dynamo=False,
        )
        print(f"[export] browser_policy.onnx: {browser_onnx.stat().st_size / (1024 * 1024):.2f} MB", flush=True)

        preprocess = {
            "height": 224,
            "width": 224,
            "layout": "NCHW",
            "color_order": "RGB",
            "resize_method": "bilinear",
            "scale": 1.0 / 255.0,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "temporal_frames": 1,
        }
        preprocess_path = stage_dir / "preprocess.json"
        preprocess_path.write_text(json.dumps(preprocess, indent=2) + "\n")
        preprocess_sha = hashlib.sha256(preprocess_path.read_bytes()).hexdigest()

        cvimodel_path = stage_dir / "vision_encoder_cv181x_int8.cvimodel"
        if compile_cvimodel:
            cali_dir = stage_dir / "cali_images"
            cali_dir.mkdir(parents=True, exist_ok=True)
            roots = list(dataset_dirs) if dataset_dirs else [dataset_dir]
            saved = 0
            if len(roots) == 1:
                ep_files = sorted((roots[0] / "episodes").glob("ep_*.npz"))
                for ep_p in ep_files[:: max(1, len(ep_files) // 20)]:
                    with np.load(ep_p) as d:
                        imgs = d["images"]
                    for fidx in (0, len(imgs) // 3, (2 * len(imgs)) // 3):
                        if saved >= 40:
                            break
                        Image.fromarray(imgs[fidx]).save(cali_dir / f"cali_{saved:03d}.png")
                        saved += 1
                    if saved >= 40:
                        break
            else:
                per_root_frames: list[list[np.ndarray]] = []
                for root in roots:
                    frames: list[np.ndarray] = []
                    ep_files = sorted((root / "episodes").glob("ep_*.npz"))
                    for ep_p in ep_files[:: max(1, len(ep_files) // 20)]:
                        with np.load(ep_p) as d:
                            imgs = d["images"]
                        for fidx in (0, len(imgs) // 3, (2 * len(imgs)) // 3):
                            frames.append(imgs[fidx])
                            if len(frames) >= 40:
                                break
                        if len(frames) >= 40:
                            break
                    per_root_frames.append(frames)
                idx = 0
                while saved < 40 and any(idx < len(f) for f in per_root_frames):
                    for frames in per_root_frames:
                        if idx < len(frames) and saved < 40:
                            Image.fromarray(frames[idx]).save(cali_dir / f"cali_{saved:03d}.png")
                            saved += 1
                    idx += 1
            work_dir = stage_dir / "tpu_work"
            work_dir.mkdir(parents=True, exist_ok=True)
            cmd = """
set -euo pipefail
cd /work/tpu_work
model_transform.py --model_name vision_encoder --model_def /work/vision_encoder.onnx \
  --input_shapes [[1,3,224,224]] --mean 123.675,116.28,103.53 \
  --scale 0.01712475,0.01750700,0.01742919 --pixel_format rgb --mlir vision_encoder.mlir
run_calibration.py vision_encoder.mlir --dataset /work/cali_images --input_num 40 -o vision_encoder_cali_table
model_deploy.py --mlir vision_encoder.mlir --quantize INT8 --calibration_table vision_encoder_cali_table \
  --chip cv181x --model /work/vision_encoder_cv181x_int8.cvimodel
"""
            proc = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--platform",
                    "linux/amd64",
                    "-v",
                    f"{stage_dir.resolve()}:/work",
                    "recamera-tpu-mlir:1.7",
                    "bash",
                    "-lc",
                    cmd,
                ],
                capture_output=True,
                text=True,
            )
            (stage_dir / "tpu_export.log").write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
            if proc.returncode != 0:
                raise RuntimeError(f"TPU-MLIR export failed (exit {proc.returncode}): {proc.stderr[-1000:]}")
            encoder_sha = hashlib.sha256(cvimodel_path.read_bytes()).hexdigest()
            print(
                f"[export] vision_encoder_cv181x_int8.cvimodel: {cvimodel_path.stat().st_size / (1024 * 1024):.2f} MB",
                flush=True,
            )
        else:
            encoder_sha = hashlib.sha256(vis_onnx.read_bytes()).hexdigest()

        manifest = {
            "format": "rebot-onnx-policy/v1",
            "name": "module_assembly_act_lite",
            "robot": "b601dm",
            "fps": int(info["fps"]),
            "action_dim": action_dim,
            "action_space": "joint_positions",
            "unit_mode": "rad",
            "model_file": "model.rmlp",
            "joint_names": joint_names,
            "inputs": {
                "state": {
                    "name": "observation.state",
                    "shape": [1, action_dim],
                    "dtype": "float32",
                    "joint_names": joint_names,
                }
            },
            "outputs": {
                "action": {
                    "name": "action_chunk",
                    "shape": [1, chunk_size * action_dim],
                    "dtype": "float32",
                }
            },
            "chunking": {
                "chunk_size": chunk_size,
                "replan_every": replan_every,
                "temporal_ensemble_k": temporal_ensemble_k,
            },
            "normalization": {
                "state_mean": list(resolved_stats["observation.state"]["mean"]),
                "state_std": list(resolved_stats["observation.state"]["std"]),
                "action_mean": list(resolved_stats["action"]["mean"]),
                "action_std": list(resolved_stats["action"]["std"]),
            },
            "vision": {
                "source": "video_embedding",
                "layout": "embedding_v1",
                "embedding_dim": 128,
                "history_len": 1,
                "max_staleness_ms": 200,
                "max_window_span_ms": 500,
                "encoder_artifact_sha256": encoder_sha,
                "preprocess_config_sha256": preprocess_sha,
            },
            "description": "Original MIT module_assembly ACT-lite policy for reCamera SG2002 & Playground.",
        }
        (stage_dir / "policy.json").write_text(json.dumps(manifest, indent=2) + "\n")
        report = {
            "rmlp_mb": round(rmlp_bytes / (1024 * 1024), 2),
            "rmlp_max_err": rmlp_err,
            "browser_onnx_mb": round(browser_onnx.stat().st_size / (1024 * 1024), 2),
            "cvimodel_mb": round(cvimodel_path.stat().st_size / (1024 * 1024), 2) if cvimodel_path.is_file() else None,
            "encoder_sha256": encoder_sha,
            "preprocess_sha256": preprocess_sha,
        }
        (stage_dir / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
        _commit_staged_dir(stage_dir, bundle_dir)
        return report
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path(__file__).resolve().parent / "dataset")
    parser.add_argument(
        "--data",
        action="append",
        default=None,
        help="Repeatable and/or comma-separated <path>[:<weight>] specs (e.g. sim:0.7,real:0.3)",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Base checkpoint (.pt) to resume/fine-tune from")
    parser.add_argument(
        "--stats-from",
        type=Path,
        default=None,
        help="Normalization stats source (.pt, policy.json, stats.json, or directory); defaults to --resume when set",
    )
    parser.add_argument("--ckpt-dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints")
    parser.add_argument("--bundle-dir", type=Path, default=Path(__file__).resolve().parent / "bundle")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=24)
    parser.add_argument("--hidden-dim", type=int, default=768)
    parser.add_argument("--skip-tpu", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    _parse_positive_int(args.epochs, "--epochs")
    _parse_positive_int(args.batch_size, "--batch-size")
    _parse_positive_int(args.chunk_size, "--chunk-size")
    _parse_positive_int(args.hidden_dim, "--hidden-dim")
    _parse_non_negative_int(args.num_workers, "--num-workers")
    if not math.isfinite(args.lr_scale) or args.lr_scale <= 0.0:
        raise ValueError(f"--lr-scale must be finite and > 0, got {args.lr_scale!r}")

    if args.data:
        data_specs = parse_data_specs(args.data)
    else:
        data_specs = [(args.dataset_dir, 1.0)]
    dataset_dirs = [p for p, _ in data_specs]
    weights = [w for _, w in data_specs]
    primary_root = dataset_dirs[0]

    _validate_output_dir(args.ckpt_dir, "--ckpt-dir")
    _validate_output_dir(args.bundle_dir, "--bundle-dir")

    ckpt_path = args.ckpt_dir / "module_assembly_act_lite.pt"
    if args.stats_from is not None:
        stats_source = args.stats_from
    elif args.resume is not None:
        stats_source = args.resume
    else:
        stats_source = primary_root / "meta" / "stats.json"

    _check_output_collisions(
        resume_path=args.resume,
        stats_source=stats_source,
        ckpt_path=ckpt_path,
        bundle_dir=args.bundle_dir,
        dataset_dirs=dataset_dirs,
    )

    strict_s2r = bool(args.data) or (args.resume is not None) or (args.stats_from is not None)
    infos = validate_cross_root_infos(
        dataset_dirs,
        expected_dim=EXPECTED_STATE_DIM,
        check_b601_joint_order=strict_s2r,
        strict_s2r=strict_s2r,
    )
    primary_info = infos[0]

    resume_ckpt: dict[str, Any] | None = None
    if args.resume is not None:
        resume_ckpt = _load_and_validate_resume_checkpoint(
            args.resume,
            chunk_size=args.chunk_size,
            hidden_dim=args.hidden_dim,
            primary_info=primary_info,
        )

    if resume_ckpt is not None and (
        stats_source.resolve() == args.resume.resolve() or _paths_same_file(stats_source, args.resume)
    ):
        resume_stats = resume_ckpt["meta"].get("stats")
        if resume_stats is None:
            raise ValueError(f"{args.resume} meta is missing required 'stats' dictionary")
        stats = copy.deepcopy(resume_stats)
    else:
        stats = load_stats_from(
            stats_source,
            expected_dim=len(primary_info["joint_names"]),
            expected_joint_names=primary_info["joint_names"],
            expected_fps=primary_info["fps"],
        )

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = [
        EpisodeChunkDataset(root, chunk_size=args.chunk_size, stats=stats, _stats_validated=True)
        for root in dataset_dirs
    ]
    pin_memory = device.type == "cuda"
    if len(datasets) == 1:
        ds = datasets[0]
        generator = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            generator=generator,
        )
        print(f"Training module_assembly ACT-lite on {device}: {len(ds.episodes)} eps, {len(ds)} frames", flush=True)
    else:
        concat_ds: ConcatDataset = ConcatDataset(datasets)
        sampler = WeightedBatchSampler(
            lengths=[len(d) for d in datasets],
            weights=weights,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        loader = DataLoader(
            concat_ds,
            batch_sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        )
        parts = ", ".join(
            f"{root.name}({len(d.episodes)} eps/{len(d)} frames, w={w:g})"
            for (root, w), d in zip(data_specs, datasets)
        )
        print(f"Training module_assembly ACT-lite on {device} [mixed]: {parts}", flush=True)

    pretrained_backbone = (args.resume is None) and (not args.no_pretrained)
    model = ModuleAssemblyACTLite(
        chunk_size=args.chunk_size,
        hidden_dim=args.hidden_dim,
        pretrained_backbone=pretrained_backbone,
    ).to(device)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state"], strict=True)
        _validate_model_finite(model, f"Loaded resume checkpoint {args.resume}")

    backbone_p, other_p = [], []
    for n, p in model.named_parameters():
        (backbone_p if n.startswith("vision_features.") else other_p).append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_p, "lr": 1e-4 * args.lr_scale},
            {"params": other_p, "lr": 3e-4 * args.lr_scale},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=6e-6 * args.lr_scale
    )
    use_bf16 = device.type == "cuda"

    t0 = time.perf_counter()
    final_l1 = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        nb = 0
        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            st = batch["state"].to(device, non_blocking=True)
            tgt = batch["action_chunk"].to(device, non_blocking=True)
            is_pad = batch["is_pad"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = model(img, st)
                mask = (1.0 - is_pad).unsqueeze(-1)
                loss = (F.l1_loss(pred, tgt, reduction="none") * mask).sum() / (mask.sum() * tgt.shape[-1] + 1e-6)
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise ValueError(f"Non-finite training loss ({loss_val!r}) encountered at epoch {ep}, batch {nb + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot += loss_val
            nb += 1
        scheduler.step()
        final_l1 = tot / max(1, nb)
        if ep == 1 or ep % 25 == 0 or ep == args.epochs:
            elapsed = time.perf_counter() - t0
            print(
                f"[module_assembly_lite] epoch {ep:03d}/{args.epochs}  l1={final_l1:.4f}  elapsed={elapsed:.1f}s",
                flush=True,
            )

    if not math.isfinite(final_l1):
        raise ValueError(f"Non-finite final_l1 ({final_l1!r}) before saving checkpoint")
    _validate_model_finite(model, "Trained model before saving checkpoint")

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "arch": "module_assembly_act_lite",
        "chunk_size": args.chunk_size,
        "hidden_dim": args.hidden_dim,
        "stats": copy.deepcopy(stats),
        "joint_names": list(primary_info["joint_names"]),
        "fps": int(primary_info["fps"]),
        "unit_mode": str(primary_info["unit_mode"]),
        "data_sources": [{"path": str(p), "weight": float(w)} for p, w in data_specs],
        "resumed_from": str(args.resume) if args.resume is not None else None,
        "stats_source": str(stats_source),
        "final_l1": round(final_l1, 5),
        "train_time_s": round(time.perf_counter() - t0, 1),
    }
    ckpt_tmp = args.ckpt_dir / f".{ckpt_path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        torch.save({"model_state": model.state_dict(), "meta": meta}, ckpt_tmp)
        os.replace(ckpt_tmp, ckpt_path)
    except BaseException:
        ckpt_tmp.unlink(missing_ok=True)
        raise
    report = export_bundles(
        model,
        primary_root,
        args.bundle_dir,
        chunk_size=args.chunk_size,
        compile_cvimodel=not args.skip_tpu,
        stats=stats,
        dataset_dirs=dataset_dirs,
        primary_info=primary_info,
        _stats_validated=True,
    )
    print("Export report:", json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
