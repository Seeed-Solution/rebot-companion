"""Shared constants, validation helpers, atomic staging, and running stats for the s2r bridge."""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import math
import os
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

BRIDGE_FORMAT = "rebot-s2r-bridge/v1"
_VIDEO_TS_EPS_S = 1e-4
_PASSTHROUGH_TS_ATOL_S = 1e-4
_MIN_STATS_STD = 1e-4
_RESERVED_LEROBOT_FEATURE_KEYS = frozenset(
    {
        "observation.state",
        "action",
        "observation.velocity",
        "observation.effort",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    }
)


class S2RBridgeError(RuntimeError):
    """Raised when Sim .npz <-> LeRobot v3.0 conversion or validation fails."""


def _is_bool(val: Any) -> bool:
    return isinstance(val, bool) or (
        type(val).__name__ in ("bool", "bool_") and type(val).__module__.split(".")[0] == "numpy"
    )


def _require_pos_int(val: Any, label: str) -> int:
    if _is_bool(val) or not isinstance(val, int) or val < 1:
        raise S2RBridgeError(f"{label} must be a positive integer (>= 1), got {val!r}")
    return int(val)


def _require_strict_int(val: Any, label: str, *, non_negative: bool = False) -> int:
    if _is_bool(val) or not isinstance(val, (int, np.integer)):
        raise S2RBridgeError(f"{label} must be an integer, got {val!r}")
    iv = int(val)
    if non_negative and iv < 0:
        raise S2RBridgeError(f"{label} must be a non-negative integer, got {iv!r}")
    if iv > (1 << 63) - 1 or iv < -(1 << 63):
        raise S2RBridgeError(f"{label} overflows int64 range: {iv!r}")
    return iv


def _require_fps_int(val: Any, label: str) -> int:
    if not _is_bool(val):
        if isinstance(val, int) and val > 0:
            return int(val)
        if isinstance(val, float) and math.isfinite(val) and val > 0.0 and val.is_integer():
            return int(val)
    raise S2RBridgeError(f"{label} must be a positive integer, got {val!r}")


def _require_finite_float(val: Any, label: str) -> float:
    if _is_bool(val) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise S2RBridgeError(f"{label} must be a finite number, got {val!r}")
    return float(val)


def _validate_joint_names(raw: Any, label: str) -> list[str]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise S2RBridgeError(f"{label} must be a non-empty list of strings, got {raw!r}")
    out: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise S2RBridgeError(f"{label}[{idx}] must be a non-empty string, got {item!r}")
        out.append(item.strip())
    if len(set(out)) != len(out):
        raise S2RBridgeError(f"{label} contains duplicate joint names: {out!r}")
    return out


def _validate_limits_list(raw: Any, dof: int, label: str) -> list[tuple[float, float]]:
    if not isinstance(raw, (list, tuple)) or len(raw) != dof:
        raise S2RBridgeError(f"{label} must be a list of length {dof}, got {raw!r}")
    out: list[tuple[float, float]] = []
    for i, item in enumerate(raw):
        if isinstance(item, dict) and "min_position" in item and "max_position" in item:
            lo = _require_finite_float(item["min_position"], f"{label}[{i}].min_position")
            hi = _require_finite_float(item["max_position"], f"{label}[{i}].max_position")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            lo = _require_finite_float(item[0], f"{label}[{i}][0]")
            hi = _require_finite_float(item[1], f"{label}[{i}][1]")
        else:
            raise S2RBridgeError(f"{label}[{i}] must be a [lo, hi] pair, got {item!r}")
        if abs(hi - lo) <= 1e-9:
            raise S2RBridgeError(f"{label}[{i}] has zero span: [{lo}, {hi}]")
        out.append((lo, hi))
    return out


def _read_json_dict(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise S2RBridgeError(f"{label} not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise S2RBridgeError(f"failed to parse {label} ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise S2RBridgeError(f"{label} ({path}) must be a JSON object, got {type(data).__name__}")
    return data


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_dst_ready(dst_dir: Path) -> None:
    if dst_dir.exists():
        if not dst_dir.is_dir():
            raise S2RBridgeError(f"destination path exists and is not a directory: {dst_dir}")
        if any(dst_dir.iterdir()):
            raise S2RBridgeError(f"destination directory exists and is not empty: {dst_dir}")


@contextlib.contextmanager
def _atomic_stage(dst_dir: Path) -> Iterator[Path]:
    """Stage writes in a sibling temp dir and atomically replace ``dst_dir`` on success."""
    _check_dst_ready(dst_dir)
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = dst_dir.parent / f".{dst_dir.name}.s2r-tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    try:
        yield stage_dir
        _check_dst_ready(dst_dir)
        try:
            os.replace(stage_dir, dst_dir)
        except (IsADirectoryError, PermissionError) as exc:
            raise S2RBridgeError(f"failed to atomically replace destination directory {dst_dir}: {exc}") from exc
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def _format_path_template(tmpl: str, label: str, **kwargs: Any) -> str:
    try:
        return tmpl.format(**kwargs)
    except (KeyError, ValueError, IndexError, AttributeError) as exc:
        raise S2RBridgeError(f"invalid {label} template {tmpl!r}: {exc}") from exc


def _resolve_safe_subpath(root: Path, rel_path: str, label: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise S2RBridgeError(f"{label} must be a non-empty relative path, got {rel_path!r}")
    p = Path(rel_path)
    if p.is_absolute() or ".." in p.parts:
        raise S2RBridgeError(f"{label} must be a safe relative path inside {root}, got {rel_path!r}")
    resolved_root = root.resolve()
    candidate = (resolved_root / p).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise S2RBridgeError(f"{label} escapes dataset root {root}: {rel_path!r}") from exc
    return candidate


class _RunningStats:
    """Numerically stable incremental mean/std accumulator in float64 (Chan's algorithm)."""

    def __init__(self, dof: int) -> None:
        self.count: int = 0
        self.mean = np.zeros(dof, dtype=np.float64)
        self.m2 = np.zeros(dof, dtype=np.float64)

    def update(self, batch: np.ndarray) -> None:
        x = np.asarray(batch, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.mean.shape[0]:
            raise S2RBridgeError(f"stats batch shape mismatch: {x.shape}, expected (*, {self.mean.shape[0]})")
        n_b = int(x.shape[0])
        if n_b == 0:
            return
        if not np.all(np.isfinite(x)):
            raise S2RBridgeError("non-finite values encountered while computing dataset stats")
        with np.errstate(over="ignore", invalid="ignore"):
            mean_b = x.mean(axis=0, dtype=np.float64)
            diff_b = x - mean_b
            m2_b = np.sum(diff_b * diff_b, axis=0, dtype=np.float64)
            if self.count == 0:
                self.count = n_b
                self.mean = mean_b
                self.m2 = m2_b
            else:
                new_count = self.count + n_b
                delta = mean_b - self.mean
                self.mean = self.mean + delta * (n_b / float(new_count))
                self.m2 = self.m2 + m2_b + (delta * delta) * (self.count * n_b / float(new_count))
                self.count = new_count
        if not (np.all(np.isfinite(self.mean)) and np.all(np.isfinite(self.m2))):
            raise S2RBridgeError("dataset stats overflowed float64 precision")

    def finalize(self) -> dict[str, list[float]]:
        if self.count < 1:
            raise S2RBridgeError("cannot finalize stats with zero frames")
        with np.errstate(over="ignore", invalid="ignore"):
            std = np.maximum(np.sqrt(np.maximum(self.m2 / float(self.count), 0.0)), _MIN_STATS_STD)
        if not (np.all(np.isfinite(self.mean)) and np.all(np.isfinite(std))):
            raise S2RBridgeError("computed dataset stats contain non-finite values")
        return {"mean": self.mean.tolist(), "std": std.tolist()}
