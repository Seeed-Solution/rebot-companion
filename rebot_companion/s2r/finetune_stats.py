"""Dataset metadata, normalization statistics, and episode validation helpers for S2R fine-tuning."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_STATE_DIM = 7
EXPECTED_IMAGE_HW = (224, 224)
_B601_ARM_JOINT_ALIASES: tuple[frozenset[str], ...] = tuple(
    frozenset({f"joint{i}", f"joint_{i}"}) for i in range(1, 7)
)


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
        import torch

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


def load_validated_episode_npz(
    ep_path: Path,
    *,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    expected_dim: int = EXPECTED_STATE_DIM,
    expected_image_hw: tuple[int, int] = EXPECTED_IMAGE_HW,
) -> dict[str, np.ndarray]:
    """Load and validate a single ``ep_*.npz`` episode against stats and expected tensor shapes."""
    with np.load(ep_path) as d:
        for key in ("states", "actions", "images"):
            if key not in d:
                raise ValueError(f"Episode {ep_path} is missing required array {key!r}")
        raw_states = np.asarray(d["states"])
        raw_actions = np.asarray(d["actions"])
        images = np.asarray(d["images"])
    if not np.issubdtype(raw_states.dtype, np.floating):
        raise ValueError(f"Episode {ep_path} states dtype must be real floating-point, got {raw_states.dtype}")
    if not np.issubdtype(raw_actions.dtype, np.floating):
        raise ValueError(f"Episode {ep_path} actions dtype must be real floating-point, got {raw_actions.dtype}")
    if raw_states.ndim != 2 or raw_states.shape[0] < 1 or raw_states.shape[1] != expected_dim:
        raise ValueError(f"Episode {ep_path} states shape {raw_states.shape} must be (T>=1, {expected_dim})")
    if raw_actions.shape != raw_states.shape:
        raise ValueError(
            f"Episode {ep_path} actions shape {raw_actions.shape} does not match states shape {raw_states.shape}"
        )
    if (
        images.ndim != 4
        or images.shape[0] != raw_states.shape[0]
        or images.shape[1:] != (expected_image_hw[0], expected_image_hw[1], 3)
    ):
        raise ValueError(
            f"Episode {ep_path} images shape {images.shape} must be "
            f"({raw_states.shape[0]}, {expected_image_hw[0]}, {expected_image_hw[1]}, 3)"
        )
    if images.dtype != np.uint8:
        raise ValueError(f"Episode {ep_path} images dtype must be uint8, got {images.dtype}")
    if not np.all(np.isfinite(raw_states)) or not np.all(np.isfinite(raw_actions)):
        raise ValueError(f"Episode {ep_path} contains non-finite values in states or actions")
    with np.errstate(over="ignore", under="ignore"):
        states = raw_states.astype(np.float32, copy=False)
        actions = raw_actions.astype(np.float32, copy=False)
    if not np.all(np.isfinite(states)) or not np.all(np.isfinite(actions)):
        raise ValueError(f"Episode {ep_path} contains non-finite float32 values in states or actions")
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        norm_states = (states - state_mean) / state_std
        norm_actions = (actions - action_mean) / action_std
    if not np.all(np.isfinite(norm_states)) or not np.all(np.isfinite(norm_actions)):
        raise ValueError(f"Episode {ep_path} produces non-finite values after normalization with provided stats")
    return {"states": states, "actions": actions, "images": images}


def resolve_dataset_stats(
    dataset_dir: Path,
    stats: dict[str, dict[str, list[float]]] | None = None,
    *,
    expected_dim: int = EXPECTED_STATE_DIM,
    _stats_validated: bool = False,
) -> dict[str, dict[str, list[float]]]:
    """Resolve and validate normalization stats for dataset loading (with single-validation fast path)."""
    if stats is None:
        resolved = load_stats_from(Path(dataset_dir) / "meta" / "stats.json", expected_dim=expected_dim)
    elif _stats_validated:
        resolved = stats
    else:
        resolved = _validate_stats_dict(stats, expected_dim=expected_dim, source_label="provided stats")
    return copy.deepcopy(resolved)


def resolve_export_stats(
    dataset_dir: Path,
    *,
    stats: dict[str, dict[str, list[float]]] | None = None,
    primary_info: dict[str, Any] | None = None,
    expected_dim: int = EXPECTED_STATE_DIM,
    _stats_validated: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, list[float]]]]:
    """Resolve primary dataset info and validated normalization stats for bundle export."""
    info = (
        primary_info
        if primary_info is not None
        else validate_dataset_info(dataset_dir, expected_dim=expected_dim)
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
    return info, resolved_stats
