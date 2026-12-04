"""Bidirectional dataset format bridge between Sim ``.npz`` demos and LeRobot v3.0.

Zero new dependencies: uses Python stdlib, ``numpy``, lazy ``av`` / ``pyarrow``
(``--extra record``), and existing ``rebot_companion`` primitives.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import math
import os
import shutil
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import units
from ..embedding_publisher import EmbeddingConfigError, _resize_hwc_float32, load_preprocess_config
from ..lerobot_recorder import DATA_PATH, VIDEO_PATH, LeRobotRecorder, RecorderError, VideoSettings
from ..onnx_policy import canonical_robot_id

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


@dataclass(frozen=True)
class ProfileSpec:
    """Robot kinematic & joint-naming profile for Sim <-> LeRobot conversion."""

    name: str
    dof: int
    arm_dof: int
    gripper_joint: int | None
    robot_type: str
    joint_names: tuple[str, ...]
    sim_joint_names: tuple[str, ...]
    aliases: Mapping[str, str] = field(default_factory=dict)
    limits: tuple[tuple[float, float], ...] | None = None
    closed_rad: float | None = None
    open_rad: float | None = None


_SO101_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
PROFILES: dict[str, ProfileSpec] = {
    "b601dm": ProfileSpec(
        name="b601dm",
        dof=7,
        arm_dof=6,
        gripper_joint=6,
        robot_type="rebot_b601_dm",
        joint_names=("joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"),
        sim_joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"),
        aliases={f"joint{i}": f"joint_{i}" for i in range(1, 7)},
    ),
    "so-arm101": ProfileSpec(
        name="so-arm101",
        dof=6,
        arm_dof=5,
        gripper_joint=5,
        robot_type="so_arm101",
        joint_names=_SO101_NAMES,
        sim_joint_names=_SO101_NAMES,
        aliases={
            k: name
            for i, name in enumerate(_SO101_NAMES, 1)
            for k in (f"joint_{i}", f"joint{i}")
        },
    ),
}


# --------------------------------------------------------------------------- validation & staging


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


# --------------------------------------------------------------------------- profiles & joint order


def load_profile_json(path: str | Path) -> ProfileSpec:
    """Load and validate a custom robot profile JSON file."""
    p = Path(path).expanduser()
    data = _read_json_dict(p, "profile JSON")
    raw_name = data.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise S2RBridgeError(f"profile JSON ({p}) requires non-empty string 'name'")
    name = canonical_robot_id(raw_name) or raw_name.strip()

    joint_names = tuple(_validate_joint_names(data.get("joint_names"), "profile.joint_names"))
    dof = len(joint_names)
    raw_sim = data.get("sim_joint_names")
    if raw_sim is None:
        sim_joint_names = joint_names
    else:
        sim_list = _validate_joint_names(raw_sim, "profile.sim_joint_names")
        if len(sim_list) != dof:
            raise S2RBridgeError(f"profile.sim_joint_names length ({len(sim_list)}) != joint_names ({dof})")
        sim_joint_names = tuple(sim_list)

    raw_gj = data.get("gripper_joint")
    if raw_gj is None:
        gripper_joint: int | None = None
    elif _is_bool(raw_gj) or not isinstance(raw_gj, int) or not (0 <= raw_gj < dof):
        raise S2RBridgeError(f"profile.gripper_joint must be in 0..{dof - 1} or null, got {raw_gj!r}")
    else:
        gripper_joint = int(raw_gj)

    raw_arm_dof = data.get("arm_dof")
    if raw_arm_dof is None:
        arm_dof = dof - 1 if gripper_joint is not None else dof
    elif _is_bool(raw_arm_dof) or not isinstance(raw_arm_dof, int) or not (0 <= raw_arm_dof <= dof):
        raise S2RBridgeError(f"profile.arm_dof must be in 0..{dof}, got {raw_arm_dof!r}")
    else:
        arm_dof = int(raw_arm_dof)

    raw_rt = data.get("robot_type")
    if raw_rt is None:
        robot_type = name
    elif isinstance(raw_rt, str) and raw_rt.strip():
        robot_type = raw_rt.strip()
    else:
        raise S2RBridgeError(f"profile.robot_type must be a non-empty string, got {raw_rt!r}")

    aliases = {s: c for s, c in zip(sim_joint_names, joint_names) if s != c and s not in joint_names}
    if data.get("aliases") is not None:
        if not isinstance(data["aliases"], dict):
            raise S2RBridgeError(f"profile.aliases must be a JSON object, got {type(data['aliases']).__name__}")
        for k, v in data["aliases"].items():
            if not isinstance(k, str) or not k.strip() or not isinstance(v, str) or v.strip() not in joint_names:
                raise S2RBridgeError(f"profile.aliases entry {k!r} -> {v!r} must target one of {joint_names!r}")
            aliases[k.strip()] = v.strip()

    raw_limits = data.get("limits")
    limits = tuple(_validate_limits_list(raw_limits, dof, "profile.limits")) if raw_limits is not None else None
    closed_rad = (
        _require_finite_float(data["closed_rad"], "profile.closed_rad") if data.get("closed_rad") is not None else None
    )
    open_rad = (
        _require_finite_float(data["open_rad"], "profile.open_rad") if data.get("open_rad") is not None else None
    )
    if closed_rad is not None and open_rad is not None and abs(open_rad - closed_rad) <= 1e-9:
        raise S2RBridgeError(f"profile.closed_rad ({closed_rad}) and open_rad ({open_rad}) cannot be equal")

    return ProfileSpec(
        name=name,
        dof=dof,
        arm_dof=arm_dof,
        gripper_joint=gripper_joint,
        robot_type=robot_type,
        joint_names=joint_names,
        sim_joint_names=sim_joint_names,
        aliases=aliases,
        limits=limits,
        closed_rad=closed_rad,
        open_rad=open_rad,
    )


def _profile_canonical_map(profile: ProfileSpec) -> dict[str, str]:
    cmap: dict[str, str] = {n: n for n in profile.joint_names}
    for sim_n, canon_n in zip(profile.sim_joint_names, profile.joint_names):
        cmap.setdefault(sim_n, canon_n)
    for alias, canon_n in profile.aliases.items():
        cmap.setdefault(alias, canon_n)
    return cmap


def _matches_profile_canonical_order(names: Sequence[str], profile: ProfileSpec) -> bool:
    if len(names) != profile.dof:
        return False
    cmap = _profile_canonical_map(profile)
    return all(cmap.get(n) == expected for n, expected in zip(names, profile.joint_names))


def _resolve_gripper_joint(
    target_names: Sequence[str],
    profile: ProfileSpec,
    *,
    explicit_joint_names: Sequence[str] | None,
) -> tuple[int | None, bool]:
    """Return ``(gripper_joint_index, matched_profile_gripper)`` for ``target_names``."""
    if explicit_joint_names is None:
        return profile.gripper_joint, profile.gripper_joint is not None
    cmap = _profile_canonical_map(profile)
    if profile.gripper_joint is not None:
        prof_grip_name = profile.joint_names[profile.gripper_joint]
        matches = [j for j, name in enumerate(target_names) if cmap.get(name) == prof_grip_name]
        if len(matches) == 1:
            return matches[0], True
        if len(matches) > 1:
            raise S2RBridgeError(
                f"explicit joint_names {list(target_names)!r} maps multiple joints to "
                f"profile {profile.name!r} gripper {prof_grip_name!r}"
            )
    if "gripper" in target_names:
        return list(target_names).index("gripper"), False
    return None, False


def _align_limits_to_names(
    source_limits: Sequence[tuple[float, float]],
    source_profile: ProfileSpec,
    target_names: Sequence[str],
    label: str,
) -> list[tuple[float, float]]:
    if len(source_limits) != len(target_names):
        raise S2RBridgeError(f"{label} bounds length ({len(source_limits)}) != dataset DOF ({len(target_names)})")
    cmap = _profile_canonical_map(source_profile)
    idx_by_canon = {name: i for i, name in enumerate(source_profile.joint_names)}
    perm_idx: list[int] = []
    seen: set[int] = set()
    for name in target_names:
        canon = cmap.get(name)
        if canon is None or canon not in idx_by_canon:
            raise S2RBridgeError(
                f"cannot align {label} bounds to joint_names {list(target_names)!r}: "
                f"joint {name!r} is not in {source_profile.name!r} joints {list(source_profile.joint_names)!r}"
            )
        src_i = idx_by_canon[canon]
        if src_i in seen:
            raise S2RBridgeError(
                f"cannot align {label} bounds to joint_names {list(target_names)!r}: "
                f"duplicate mapping to {canon!r}"
            )
        seen.add(src_i)
        perm_idx.append(src_i)
    return [source_limits[i] for i in perm_idx]


def _infer_profile_from_info(info: dict[str, Any] | None) -> ProfileSpec | None:
    if not isinstance(info, dict):
        return None
    for key in ("profile_id", "robot", "robot_type"):
        raw = info.get(key)
        if isinstance(raw, str) and raw.strip():
            cid = canonical_robot_id(raw)
            if cid in PROFILES:
                return PROFILES[cid]

    feats = info.get("features")
    cand = (
        feats["observation.state"].get("names")
        if isinstance(feats, dict) and isinstance(feats.get("observation.state"), dict)
        else info.get("joint_names")
    )
    if isinstance(cand, (list, tuple)) and cand:
        matches = [
            prof
            for prof in PROFILES.values()
            if len(cand) == prof.dof
            and all(isinstance(n, str) and n.strip() in _profile_canonical_map(prof) for n in cand)
            and {_profile_canonical_map(prof)[n.strip()] for n in cand} == set(prof.joint_names)
        ]
        if len(matches) == 1:
            return matches[0]
    return None


def resolve_profile(profile: str | Path | ProfileSpec, *, info: dict[str, Any] | None = None) -> ProfileSpec:
    """Resolve a profile name (``b601dm``, ``so-arm101``, ``auto``), JSON path, or :class:`ProfileSpec`."""
    if isinstance(profile, ProfileSpec):
        return profile
    raw = str(profile).strip()
    if not raw:
        raise S2RBridgeError("profile must not be empty")
    if raw.lower() == "auto":
        inferred = _infer_profile_from_info(info)
        if inferred is None:
            raise S2RBridgeError("cannot infer robot profile under 'auto'; pass --profile explicitly")
        return inferred
    cid = canonical_robot_id(raw)
    if cid in PROFILES:
        return PROFILES[cid]
    p = Path(raw).expanduser()
    if p.is_file() or raw.lower().endswith(".json") or os.sep in raw or (os.altsep and os.altsep in raw):
        return load_profile_json(p)
    raise S2RBridgeError(f"unknown robot profile {profile!r}; choose from {sorted(PROFILES)}, 'auto', or a JSON path")


def check_joint_order(
    dataset_names: Any,
    profile: ProfileSpec,
    *,
    reorder_joints: bool = False,
    explicit_joint_names: Sequence[str] | None = None,
    action_names: Any = None,
) -> tuple[list[int], list[str]]:
    """Verify dataset joint names against ``profile`` (or ``explicit_joint_names``).

    Returns ``(perm, canonical_names)`` where ``out[:, j] = raw[:, perm[j]]``.
    """
    if explicit_joint_names is not None:
        expected = _validate_joint_names(list(explicit_joint_names), "joint_names")
        cmap = {n: n for n in expected}
    else:
        expected = list(profile.joint_names)
        cmap = _profile_canonical_map(profile)

    if not isinstance(dataset_names, (list, tuple)):
        raise S2RBridgeError(f"dataset observation.state names must be a list of strings, got {dataset_names!r}")
    raw_names = _validate_joint_names(dataset_names, "observation.state.names")

    if action_names is not None:
        if not isinstance(action_names, (list, tuple)):
            raise S2RBridgeError(f"dataset action names must be a list of strings, got {action_names!r}")
        raw_action = _validate_joint_names(action_names, "action.names")
        if raw_action != raw_names:
            raise S2RBridgeError(f"observation.state names {raw_names!r} do not match action names {raw_action!r}")

    if len(raw_names) != len(expected):
        raise S2RBridgeError(f"joint count mismatch: dataset has {len(raw_names)} {raw_names!r}, expected {expected!r}")

    unknown = [n for n in raw_names if n not in cmap]
    if unknown:
        raise S2RBridgeError(f"unknown joint name(s) {unknown!r} for profile {profile.name!r}; expected {expected!r}")

    mapped = [cmap[n] for n in raw_names]
    if len(set(mapped)) != len(mapped):
        raise S2RBridgeError(f"duplicate canonical joint names after alias resolution: {raw_names!r} -> {mapped!r}")
    missing = [n for n in expected if n not in set(mapped)]
    if missing:
        raise S2RBridgeError(f"missing expected joint(s) {missing!r}; dataset mapped to {mapped!r}")
    if mapped == expected:
        return list(range(len(expected))), list(expected)
    if not reorder_joints:
        raise S2RBridgeError(
            f"joint order mismatch: dataset has {raw_names!r} (canonical {mapped!r}), "
            f"expected {expected!r}; pass --reorder-joints to permute columns"
        )
    idx_by_canon = {name: i for i, name in enumerate(mapped)}
    return [idx_by_canon[name] for name in expected], list(expected)


# --------------------------------------------------------------------------- image preprocessing & detection


def center_crop_resize_rgb(
    img: np.ndarray,
    target_h: int,
    target_w: int,
    *,
    resize_method: str = "bilinear",
) -> np.ndarray:
    """Center-crop to ``target_w / target_h`` aspect ratio, then resize to ``(target_h, target_w, 3)`` uint8."""
    th, tw = _require_pos_int(target_h, "target_h"), _require_pos_int(target_w, "target_w")
    if resize_method not in ("bilinear", "nearest"):
        raise S2RBridgeError(f"resize_method must be 'bilinear' or 'nearest', got {resize_method!r}")
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise S2RBridgeError(
            f"expected uint8 RGB image (H, W, 3), got shape={getattr(img, 'shape', None)} "
            f"dtype={getattr(img, 'dtype', None)}"
        )
    h, w, _ = img.shape
    if h < 1 or w < 1:
        raise S2RBridgeError(f"image dimensions must be >= 1, got {(h, w)}")
    if h == th and w == tw:
        return np.ascontiguousarray(img, dtype=np.uint8)

    target_aspect = tw / float(th)
    if w * th > tw * h:
        crop_w = max(1, min(w, int(round(h * target_aspect))))
        x0 = (w - crop_w) // 2
        cropped = img[:, x0 : x0 + crop_w, :]
    elif w * th < tw * h:
        crop_h = max(1, min(h, int(round(w / target_aspect))))
        y0 = (h - crop_h) // 2
        cropped = img[y0 : y0 + crop_h, :, :]
    else:
        cropped = img

    if cropped.shape[0] == th and cropped.shape[1] == tw:
        return np.ascontiguousarray(cropped, dtype=np.uint8)
    resized = _resize_hwc_float32(np.ascontiguousarray(cropped, dtype=np.float32), th, tw, resize_method)
    return np.ascontiguousarray(np.clip(np.rint(resized), 0.0, 255.0).astype(np.uint8))


def _resolve_image_spec(
    preprocess_path: str | Path | None,
    image_size: tuple[int, int] | None,
) -> tuple[int, int, str, str | None]:
    req_wh: tuple[int, int] | None = None
    if image_size is not None:
        if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
            raise S2RBridgeError(f"image_size must be a (W, H) tuple of positive integers, got {image_size!r}")
        req_w = _require_pos_int(image_size[0], "image_size.width")
        req_h = _require_pos_int(image_size[1], "image_size.height")
        req_wh = (req_w, req_h)

    if preprocess_path is not None:
        try:
            cfg, sha256 = load_preprocess_config(preprocess_path)
        except (FileNotFoundError, EmbeddingConfigError, ValueError) as exc:
            raise S2RBridgeError(f"invalid preprocess config: {exc}") from exc
        if cfg.color_order != "RGB":
            raise S2RBridgeError(f"preprocess.json color_order must be 'RGB', got {cfg.color_order!r}")
        if req_wh is not None and (req_wh[1], req_wh[0]) != (cfg.height, cfg.width):
            raise S2RBridgeError(
                f"conflicting image size: image_size gives (W={req_wh[0]}, H={req_wh[1]}) "
                f"but preprocess.json specifies (W={cfg.width}, H={cfg.height})"
            )
        return cfg.height, cfg.width, cfg.resize_method, sha256

    return (req_wh[1], req_wh[0], "bilinear", None) if req_wh is not None else (224, 224, "bilinear", None)


def detect_direction(src_dir: str | Path) -> str:
    """Auto-detect conversion direction: ``'lerobot-to-npz'`` or ``'npz-to-lerobot'``."""
    src = Path(src_dir)
    if not src.is_dir():
        raise S2RBridgeError(f"source directory not found: {src}")
    info_path = src / "meta" / "info.json"
    if info_path.is_file() and "codebase_version" in _read_json_dict(info_path, "meta/info.json"):
        return "lerobot-to-npz"
    if (src / "data").is_dir() and any((src / "data").glob("chunk-*/*.parquet")):
        return "lerobot-to-npz"
    if ((src / "episodes").is_dir() and any((src / "episodes").glob("ep_*.npz"))) or any(src.glob("ep_*.npz")):
        return "npz-to-lerobot"
    raise S2RBridgeError(
        f"cannot auto-detect dataset format in {src}: expected LeRobot v3 "
        "(meta/info.json with codebase_version or data/chunk-*/*.parquet) or sim .npz (episodes/ep_*.npz)"
    )


# --------------------------------------------------------------------------- forward: npz -> LeRobot v3.0


def _locate_npz_episodes(src: Path, max_episodes: int | None) -> list[Path]:
    ep_dir = src / "episodes"
    files = sorted(ep_dir.glob("ep_*.npz")) if ep_dir.is_dir() else []
    if not files:
        files = sorted(src.glob("ep_*.npz"))
    if not files:
        raise S2RBridgeError(f"no ep_*.npz files found in {ep_dir} or {src}")
    return files[:max_episodes] if max_episodes is not None else files


def _validate_npz_episode(
    ep_path: Path, expected_dof: int, expected_hw: tuple[int, int] | None
) -> tuple[int, tuple[int, int]]:
    try:
        with np.load(ep_path, allow_pickle=False) as z:
            missing = {"states", "actions", "images"} - set(z.files)
            if missing:
                raise S2RBridgeError(f"{ep_path.name} missing required arrays: {sorted(missing)}")
            states, actions, images = z["states"], z["actions"], z["images"]
    except S2RBridgeError:
        raise
    except Exception as exc:
        raise S2RBridgeError(f"failed to load {ep_path}: {exc}") from exc

    if states.ndim != 2 or states.shape[0] < 1 or actions.shape != states.shape or states.shape[1] != expected_dof:
        raise S2RBridgeError(
            f"{ep_path.name}: invalid states/actions shape {states.shape}/{actions.shape} for DOF {expected_dof}"
        )
    if not (np.issubdtype(states.dtype, np.floating) and np.issubdtype(actions.dtype, np.floating)):
        raise S2RBridgeError(
            f"{ep_path.name}: states and actions must have floating-point dtype, "
            f"got states={states.dtype} actions={actions.dtype}"
        )
    if not (np.all(np.isfinite(states)) and np.all(np.isfinite(actions))):
        raise S2RBridgeError(f"{ep_path.name}: states/actions contain non-finite values")
    with np.errstate(over="ignore", invalid="ignore"):
        s32 = states.astype(np.float32)
        a32 = actions.astype(np.float32)
    if not (np.all(np.isfinite(s32)) and np.all(np.isfinite(a32))):
        raise S2RBridgeError(f"{ep_path.name}: states/actions overflow float32 range")
    for arr_name, arr, arr32 in (("states", states, s32), ("actions", actions, a32)):
        if arr.dtype != np.float32:
            max_loss = float(np.max(np.abs(arr - arr32)))
            if max_loss > 1e-6:
                raise S2RBridgeError(
                    f"{ep_path.name}: {arr_name} ({arr.dtype}) loses {max_loss:.3e} > 1e-6 "
                    "precision when cast to float32"
                )
    if images.ndim != 4 or images.shape[0] != states.shape[0] or images.shape[3] != 3 or images.dtype != np.uint8:
        raise S2RBridgeError(
            f"{ep_path.name}: images must be uint8 ({states.shape[0]}, H, W, 3), "
            f"got shape={images.shape} dtype={images.dtype}"
        )
    h, w = int(images.shape[1]), int(images.shape[2])
    if h < 1 or w < 1:
        raise S2RBridgeError(f"{ep_path.name}: invalid image dimensions {(h, w)}")
    if h % 2 != 0 or w % 2 != 0:
        raise S2RBridgeError(
            f"{ep_path.name}: image dimensions {(h, w)} must have even height and width for yuv420p video encoding"
        )
    if expected_hw is not None and (h, w) != expected_hw:
        raise S2RBridgeError(f"{ep_path.name}: image size {(h, w)} differs from earlier episode size {expected_hw}")
    return int(states.shape[0]), (h, w)


def npz_to_lerobot(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    camera_key: str = "observation.images.wrist",
    fps: int | None = None,
    profile: str | Path | ProfileSpec = "b601dm",
    joint_names: Sequence[str] | None = None,
    repo_id: str | None = None,
    task: str | None = None,
    vcodec: str = "auto",
    max_episodes: int | None = None,
) -> dict[str, Any]:
    """Convert a Sim ``.npz`` dataset directory into a LeRobot v3.0 dataset directory."""
    src, dst = Path(src_dir), Path(dst_dir)
    _check_dst_ready(dst)
    if not src.is_dir():
        raise S2RBridgeError(f"source directory not found: {src}")
    if not isinstance(camera_key, str) or not camera_key.strip():
        raise S2RBridgeError(f"camera_key must be a non-empty string, got {camera_key!r}")
    camera_key = camera_key.strip()
    if (
        camera_key in (".", "..")
        or "/" in camera_key
        or "\\" in camera_key
        or ".." in camera_key
        or "\x00" in camera_key
    ):
        raise S2RBridgeError(f"camera_key must not contain path separators or '..': {camera_key!r}")
    if camera_key in _RESERVED_LEROBOT_FEATURE_KEYS:
        raise S2RBridgeError(f"camera_key {camera_key!r} collides with reserved LeRobot feature name")
    if max_episodes is not None:
        max_episodes = _require_pos_int(max_episodes, "max_episodes")

    ep_files = _locate_npz_episodes(src, max_episodes)
    info_path = src / "meta" / "info.json"
    info = _read_json_dict(info_path, "meta/info.json") if info_path.is_file() else {}
    for ukey in ("unit_mode", "rebot_unit_mode"):
        raw_u = info.get(ukey)
        if raw_u is not None and str(raw_u).strip() != "rad":
            raise S2RBridgeError(f"npz_to_lerobot requires unit_mode 'rad', found {ukey}={raw_u!r} in {info_path}")

    info_fps = _require_fps_int(info["fps"], "info.json fps") if info.get("fps") is not None else None
    if fps is None:
        resolved_fps = info_fps if info_fps is not None else 20
    else:
        resolved_fps = _require_fps_int(fps, "fps")
        if info_fps is not None and resolved_fps != info_fps:
            raise S2RBridgeError(f"fps mismatch: requested fps={resolved_fps} disagrees with info.json fps={info_fps}")

    prof = resolve_profile(profile, info=info)
    if joint_names is not None:
        resolved_joint_names = _validate_joint_names(list(joint_names), "joint_names")
    elif info.get("joint_names") is not None:
        resolved_joint_names = _validate_joint_names(info["joint_names"], "info.json joint_names")
        if len(resolved_joint_names) != prof.dof:
            raise S2RBridgeError(
                f"info.json joint_names has {len(resolved_joint_names)} joints {resolved_joint_names!r}, "
                f"which does not match profile {prof.name!r} DOF {prof.dof}; "
                "pass matching --profile or explicit --joint-names"
            )
    else:
        resolved_joint_names = list(prof.joint_names)

    expected_dof = len(resolved_joint_names)
    matches_prof = _matches_profile_canonical_order(resolved_joint_names, prof)
    if matches_prof:
        effective_profile_id: str | None = prof.name
        effective_profile_label = prof.name
        effective_robot_type = prof.robot_type
        effective_arm_dof: int | None = prof.arm_dof
        effective_gripper_joint: int | None = prof.gripper_joint
    else:
        effective_profile_id = None
        effective_profile_label = "custom"
        effective_robot_type = "custom"
        effective_arm_dof = None
        effective_gripper_joint = (
            resolved_joint_names.index("gripper") if "gripper" in resolved_joint_names else None
        )
    expected_hw: tuple[int, int] | None = None
    total_frames = 0
    for ep_path in ep_files:
        n_frames, expected_hw = _validate_npz_episode(ep_path, expected_dof, expected_hw)
        total_frames += n_frames
    assert expected_hw is not None

    resolved_repo_id = repo_id if repo_id is not None else f"local/{info.get('scene') or src.name}"
    resolved_task = task if task is not None else str(info.get("task") or info.get("scene") or "sim_demo")

    with _atomic_stage(dst) as stage_dir:
        try:
            rec = LeRobotRecorder(
                stage_dir,
                repo_id=resolved_repo_id,
                fps=resolved_fps,
                camera_url=None,
                armd_host=None,
                task=resolved_task,
                camera_key=camera_key,
                video=VideoSettings(vcodec=vcodec),
                robot_type=effective_robot_type,
                joint_names=resolved_joint_names,
                with_camera=True,
                unit_mode="rad",
            )
            rec.profile_id = effective_profile_id
            rec.arm_dof = effective_arm_dof
            rec.gripper_joint = effective_gripper_joint
            try:
                for ep_path in ep_files:
                    with np.load(ep_path, allow_pickle=False) as z:
                        states, actions, images = (
                            np.asarray(z["states"], dtype=np.float32),
                            np.asarray(z["actions"], dtype=np.float32),
                            z["images"],
                        )
                    rec.start_episode(sample=False)
                    for i in range(states.shape[0]):
                        rec.add_frame(states[i], actions[i], images[i])
                    rec.profile_id = effective_profile_id
                    rec.arm_dof = effective_arm_dof
                    rec.gripper_joint = effective_gripper_joint
                    rec.stop_episode()
                    rec.save()
            finally:
                rec.close()
        except S2RBridgeError:
            raise
        except (RecorderError, ValueError, ImportError) as exc:
            raise S2RBridgeError(f"failed writing LeRobot dataset: {exc}") from exc

        summary: dict[str, Any] = {
            "direction": "npz-to-lerobot",
            "src": str(src),
            "dst": str(dst),
            "episodes": len(ep_files),
            "total_frames": int(total_frames),
            "fps": int(resolved_fps),
            "camera_key": camera_key,
            "profile": effective_profile_label,
            "unit_mode": "rad",
            "joint_names": list(resolved_joint_names),
            "image_size_hw": [expected_hw[0], expected_hw[1]],
        }
        _write_json(
            stage_dir / "meta" / "s2r_bridge.json",
            {
                **summary,
                "format": BRIDGE_FORMAT,
                "created_at": _utc_now_iso(),
                "source_dir": str(src),
                "source_episodes": [p.name for p in ep_files],
                "robot_type": effective_robot_type,
                "vcodec": rec.video.vcodec,
                "repo_id": resolved_repo_id,
                "task": resolved_task,
            },
        )
    return summary


# --------------------------------------------------------------------------- reverse: LeRobot v3.0 -> npz


def _resolve_camera_key(features: dict[str, Any], camera_key: str | None) -> str:
    video_keys = [k for k, ft in features.items() if isinstance(ft, dict) and ft.get("dtype") == "video"]
    if camera_key is not None:
        if camera_key not in video_keys:
            raise S2RBridgeError(f"camera_key {camera_key!r} not found in dataset video features {video_keys!r}")
        return camera_key
    if len(video_keys) == 1:
        return video_keys[0]
    if not video_keys:
        raise S2RBridgeError("dataset has no video features (dtype='video')")
    raise S2RBridgeError(f"dataset has multiple video features {video_keys!r}; pass --camera-key to select one")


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


def _check_parquet_scalar_int_col(col: Any, label: str) -> None:
    import pyarrow as pa

    if not pa.types.is_integer(col.type):
        raise S2RBridgeError(f"{label} must have integer type, got {col.type}")
    if col.null_count > 0:
        raise S2RBridgeError(f"{label} contains {col.null_count} null value(s)")


def _read_episode_metadata(src: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    ep_dir = src / "meta" / "episodes"
    files = sorted(ep_dir.glob("chunk-*/*.parquet")) if ep_dir.is_dir() else []
    if not files:
        raise S2RBridgeError(f"no meta/episodes/chunk-*/*.parquet files found in {src}")
    rows: list[dict[str, Any]] = []
    for f in files:
        try:
            tbl = pq.read_table(f)
        except Exception as exc:
            raise S2RBridgeError(f"failed to read episode metadata {f}: {exc}") from exc
        if "episode_index" not in tbl.schema.names:
            raise S2RBridgeError(f"meta/episodes file {f} missing 'episode_index' column")
        for col_name in tbl.schema.names:
            if col_name in ("episode_index", "data/chunk_index", "data/file_index") or (
                col_name.startswith("videos/")
                and (col_name.endswith("/chunk_index") or col_name.endswith("/file_index"))
            ):
                _check_parquet_scalar_int_col(tbl.column(col_name), f"{f.name}:{col_name}")
        rows.extend(tbl.to_pylist())
    if not rows:
        raise S2RBridgeError(f"meta/episodes parquet files in {src} contain no episode rows")
    seen: set[int] = set()
    for row in rows:
        ep_idx = _require_strict_int(row.get("episode_index"), "meta/episodes episode_index", non_negative=True)
        if ep_idx in seen:
            raise S2RBridgeError(f"duplicate episode_index {ep_idx} in meta/episodes")
        seen.add(ep_idx)
    rows.sort(key=lambda r: _require_strict_int(r["episode_index"], "meta/episodes episode_index", non_negative=True))
    return rows


def _extract_parquet_int_1d(table: Any, col_name: str, label: str) -> np.ndarray:
    import pyarrow as pa

    col = table.column(col_name)
    if col.null_count > 0:
        raise S2RBridgeError(f"{label} contains {col.null_count} null value(s)")
    t = col.type
    if pa.types.is_integer(t):
        vals = col.to_pylist()
    elif (pa.types.is_fixed_size_list(t) and t.list_size == 1 and pa.types.is_integer(t.value_type)) or (
        (pa.types.is_list(t) or pa.types.is_large_list(t)) and pa.types.is_integer(t.value_type)
    ):
        raw = col.to_pylist()
        vals = []
        for idx, item in enumerate(raw):
            if not isinstance(item, list) or len(item) != 1:
                raise S2RBridgeError(f"{label}[{idx}] must be a 1-element integer list, got {item!r}")
            vals.append(item[0])
    else:
        raise S2RBridgeError(f"{label} must have integer type, got {t}")

    out = [_require_strict_int(v, f"{label}[{idx}]", non_negative=True) for idx, v in enumerate(vals)]
    return np.asarray(out, dtype=np.int64)


def _extract_parquet_float_1d(table: Any, col_name: str, label: str) -> np.ndarray:
    import pyarrow as pa

    col = table.column(col_name)
    if col.null_count > 0:
        raise S2RBridgeError(f"{label} contains {col.null_count} null value(s)")
    t = col.type
    if pa.types.is_floating(t) or pa.types.is_integer(t):
        vals = col.to_pylist()
    elif (
        pa.types.is_fixed_size_list(t)
        and t.list_size == 1
        and (pa.types.is_floating(t.value_type) or pa.types.is_integer(t.value_type))
    ) or (
        (pa.types.is_list(t) or pa.types.is_large_list(t))
        and (pa.types.is_floating(t.value_type) or pa.types.is_integer(t.value_type))
    ):
        raw = col.to_pylist()
        vals = []
        for idx, item in enumerate(raw):
            if not isinstance(item, list) or len(item) != 1:
                raise S2RBridgeError(f"{label}[{idx}] must be a 1-element numeric list, got {item!r}")
            vals.append(item[0])
    else:
        raise S2RBridgeError(f"{label} must have numeric type, got {t}")

    out = [_require_finite_float(v, f"{label}[{idx}]") for idx, v in enumerate(vals)]
    return np.asarray(out, dtype=np.float64)


def _load_data_file_episodes(
    data_file: Path, wanted_ep_indices: set[int], expected_dof: int
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not data_file.is_file():
        raise S2RBridgeError(f"data parquet file not found: {data_file}")
    required = ("episode_index", "frame_index", "timestamp", "observation.state", "action")
    try:
        missing = [c for c in required if c not in pq.read_schema(data_file).names]
        if missing:
            raise S2RBridgeError(f"{data_file} missing required columns: {missing}")
        tbl = pq.read_table(data_file, columns=list(required))
    except S2RBridgeError:
        raise
    except Exception as exc:
        raise S2RBridgeError(f"failed to read data parquet {data_file}: {exc}") from exc

    ep_col = _extract_parquet_int_1d(tbl, "episode_index", f"{data_file.name}:episode_index")
    fi_col = _extract_parquet_int_1d(tbl, "frame_index", f"{data_file.name}:frame_index")
    ts_col = _extract_parquet_float_1d(tbl, "timestamp", f"{data_file.name}:timestamp")
    for vec_col_name in ("observation.state", "action"):
        vcol = tbl.column(vec_col_name)
        if vcol.null_count > 0:
            raise S2RBridgeError(f"{data_file.name}:{vec_col_name} contains {vcol.null_count} null value(s)")
        vt = vcol.type
        if not (
            (pa.types.is_fixed_size_list(vt) or pa.types.is_list(vt) or pa.types.is_large_list(vt))
            and (pa.types.is_floating(vt.value_type) or pa.types.is_integer(vt.value_type))
        ):
            raise S2RBridgeError(f"{data_file.name}:{vec_col_name} must be a numeric list column, got {vt}")

    st_list = tbl.column("observation.state").to_pylist()
    ac_list = tbl.column("action").to_pylist()

    grouped: dict[int, list[int]] = {}
    for row_i, ep_val in enumerate(ep_col.tolist()):
        if ep_val in wanted_ep_indices:
            grouped.setdefault(ep_val, []).append(row_i)

    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for ep_idx in sorted(wanted_ep_indices):
        idxs = grouped.get(ep_idx)
        if not idxs:
            raise S2RBridgeError(f"episode {ep_idx} has no rows in {data_file}")
        fi = fi_col[idxs]
        order = np.argsort(fi, kind="stable")
        fi_sorted = fi[order]
        if not np.array_equal(fi_sorted, np.arange(len(fi_sorted), dtype=np.int64)):
            raise S2RBridgeError(
                f"episode {ep_idx} frame_index must be contiguous 0..{len(fi_sorted) - 1} in {data_file}"
            )
        ordered = [idxs[o] for o in order.tolist()]
        ts = ts_col[ordered]
        try:
            st = np.asarray([st_list[i] for i in ordered], dtype=np.float64)
            ac = np.asarray([ac_list[i] for i in ordered], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise S2RBridgeError(f"episode {ep_idx} invalid state/action rows in {data_file}: {exc}") from exc
        if st.ndim != 2 or ac.shape != st.shape or st.shape[1] != expected_dof:
            raise S2RBridgeError(f"episode {ep_idx} invalid shape: {st.shape}/{ac.shape}, expected DOF={expected_dof}")
        if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(st)) and np.all(np.isfinite(ac))):
            raise S2RBridgeError(f"episode {ep_idx} contains non-finite timestamps, states, or actions")
        if len(ts) > 1 and not np.all(np.diff(ts) > 0.0):
            raise S2RBridgeError(f"episode {ep_idx} timestamps are not strictly increasing")
        out[ep_idx] = (ts, st, ac)
    return out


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
            cache[i] = center_crop_resize_rgb(raw_frames[i], target_h, target_w, resize_method=resize_method)
        resized_frames.append(cache[i])
    out_images = np.stack(resized_frames, axis=0)
    return out_states, out_actions, out_images


@dataclass
class _PendingVideoEpisode:
    out_idx: int
    ep_idx: int
    from_ts: float
    to_ts: float
    data_rel_ts: np.ndarray
    states_rad: np.ndarray
    actions_rad: np.ndarray


def _prepare_video_groups(
    src: Path,
    all_ep_rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    *,
    camera_key: str,
    data_path_tmpl: str,
    video_path_tmpl: str,
    dof: int,
    conv_kw: dict[str, Any],
) -> tuple[dict[Path, list[_PendingVideoEpisode]], dict[Path, int]]:
    vc_col, vf_col = f"videos/{camera_key}/chunk_index", f"videos/{camera_key}/file_index"
    vfrom_col, vto_col = f"videos/{camera_key}/from_timestamp", f"videos/{camera_key}/to_timestamp"
    req_cols = ("episode_index", "data/chunk_index", "data/file_index", vc_col, vf_col, vfrom_col, vto_col)

    all_rows_by_vpath: dict[Path, list[tuple[int, dict[str, Any]]]] = {}
    for row in all_ep_rows:
        missing = [c for c in req_cols if row.get(c) is None]
        if missing:
            raise S2RBridgeError(f"meta/episodes row for ep {row.get('episode_index')} missing columns: {missing}")
        ep_idx = _require_strict_int(row["episode_index"], "meta/episodes episode_index", non_negative=True)
        _require_strict_int(row["data/chunk_index"], f"ep {ep_idx} data/chunk_index", non_negative=True)
        _require_strict_int(row["data/file_index"], f"ep {ep_idx} data/file_index", non_negative=True)
        v_chunk = _require_strict_int(row[vc_col], f"ep {ep_idx} {vc_col}", non_negative=True)
        v_file = _require_strict_int(row[vf_col], f"ep {ep_idx} {vf_col}", non_negative=True)
        rel_v = _format_path_template(
            video_path_tmpl, "video_path", video_key=camera_key, chunk_index=v_chunk, file_index=v_file
        )
        vpath = _resolve_safe_subpath(src, rel_v, "video_path")
        all_rows_by_vpath.setdefault(vpath, []).append((ep_idx, row))
    video_ref_counts = {vp: len(items) for vp, items in all_rows_by_vpath.items()}

    data_groups: dict[Path, set[int]] = {}
    for row in selected_rows:
        ep_idx = _require_strict_int(row["episode_index"], "meta/episodes episode_index", non_negative=True)
        d_chunk = _require_strict_int(row["data/chunk_index"], f"ep {ep_idx} data/chunk_index", non_negative=True)
        d_file = _require_strict_int(row["data/file_index"], f"ep {ep_idx} data/file_index", non_negative=True)
        rel_d = _format_path_template(data_path_tmpl, "data_path", chunk_index=d_chunk, file_index=d_file)
        data_groups.setdefault(_resolve_safe_subpath(src, rel_d, "data_path"), set()).add(ep_idx)

    loaded_data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for dpath, ep_ids in data_groups.items():
        loaded_data.update(_load_data_file_episodes(dpath, ep_ids, dof))

    video_groups: dict[Path, list[_PendingVideoEpisode]] = {}
    for out_idx, row in enumerate(selected_rows):
        ep_idx = _require_strict_int(row["episode_index"], "meta/episodes episode_index", non_negative=True)
        from_ts = _require_finite_float(row[vfrom_col], f"ep {ep_idx} from_timestamp")
        to_ts = _require_finite_float(row[vto_col], f"ep {ep_idx} to_timestamp")
        if to_ts <= from_ts:
            raise S2RBridgeError(f"episode {ep_idx} has invalid video interval [{from_ts}, {to_ts}]")
        v_chunk = _require_strict_int(row[vc_col], f"ep {ep_idx} {vc_col}", non_negative=True)
        v_file = _require_strict_int(row[vf_col], f"ep {ep_idx} {vf_col}", non_negative=True)
        rel_v = _format_path_template(
            video_path_tmpl, "video_path", video_key=camera_key, chunk_index=v_chunk, file_index=v_file
        )
        vpath = _resolve_safe_subpath(src, rel_v, "video_path")
        if not vpath.is_file():
            raise S2RBridgeError(f"video file not found for episode {ep_idx}: {vpath}")
        ts, st_raw, ac_raw = loaded_data[ep_idx]
        video_groups.setdefault(vpath, []).append(
            _PendingVideoEpisode(
                out_idx=out_idx,
                ep_idx=ep_idx,
                from_ts=from_ts,
                to_ts=to_ts,
                data_rel_ts=ts - ts[0],
                states_rad=_convert_rows_to_rad(st_raw, **conv_kw),
                actions_rad=_convert_rows_to_rad(ac_raw, **conv_kw),
            )
        )

    for vpath, group in video_groups.items():
        all_intervals: list[tuple[float, float, int]] = []
        for ep_idx, row in all_rows_by_vpath.get(vpath, []):
            f_ts = _require_finite_float(row[vfrom_col], f"ep {ep_idx} from_timestamp")
            t_ts = _require_finite_float(row[vto_col], f"ep {ep_idx} to_timestamp")
            if t_ts <= f_ts:
                raise S2RBridgeError(f"episode {ep_idx} has invalid video interval [{f_ts}, {t_ts}]")
            all_intervals.append((f_ts, t_ts, ep_idx))
        all_intervals.sort(key=lambda item: (item[0], item[2]))
        for (prev_from, prev_to, prev_ep), (next_from, next_to, next_ep) in zip(all_intervals, all_intervals[1:]):
            if prev_to > next_from + _VIDEO_TS_EPS_S:
                raise S2RBridgeError(
                    f"overlapping video intervals in {vpath}: ep {prev_ep} "
                    f"[{prev_from}, {prev_to}] vs ep {next_ep} [{next_from}, {next_to}]"
                )
        group.sort(key=lambda e: (e.from_ts, e.ep_idx))
    return video_groups, video_ref_counts


def _decode_video_group(
    vpath: Path,
    group: list[_PendingVideoEpisode],
    *,
    is_packed: bool,
    src_fps: float,
    target_fps: int,
    target_h: int,
    target_w: int,
    resize_method: str,
    ep_out_dir: Path,
    state_stats: _RunningStats,
    action_stats: _RunningStats,
    written_out_indices: set[int],
) -> None:
    import av

    def _flush(ep: _PendingVideoEpisode, pts: list[float], frames: list[np.ndarray]) -> None:
        out_s, out_a, out_img = _resample_episode(
            ep_idx=ep.ep_idx,
            data_rel_ts=ep.data_rel_ts,
            states_rad=ep.states_rad,
            actions_rad=ep.actions_rad,
            video_rel_ts=np.asarray(pts, dtype=np.float64) - ep.from_ts,
            raw_frames=frames,
            src_fps=src_fps,
            target_fps=target_fps,
            target_h=target_h,
            target_w=target_w,
            resize_method=resize_method,
        )
        np.savez_compressed(ep_out_dir / f"ep_{ep.out_idx:04d}.npz", states=out_s, actions=out_a, images=out_img)
        state_stats.update(out_s)
        action_stats.update(out_a)
        written_out_indices.add(ep.out_idx)

    g_pos = 0
    cur_pts: list[float] = []
    cur_frames: list[np.ndarray] = []
    try:
        with av.open(str(vpath)) as container:
            if not container.streams.video:
                raise S2RBridgeError(f"video file {vpath} has no video stream")
            for frame_i, frame in enumerate(container.decode(video=0)):
                if g_pos >= len(group):
                    break
                if frame.time is None:
                    if is_packed:
                        raise S2RBridgeError(
                            f"packed video {vpath} yielded frame without timestamp (frame.time is None)"
                        )
                    t = frame_i / float(src_fps)
                else:
                    t = float(frame.time)
                    if not math.isfinite(t):
                        raise S2RBridgeError(f"video {vpath} yielded non-finite frame.time={frame.time!r}")

                while g_pos < len(group) and t >= group[g_pos].to_ts - _VIDEO_TS_EPS_S:
                    _flush(group[g_pos], cur_pts, cur_frames)
                    cur_pts, cur_frames = [], []
                    g_pos += 1
                if g_pos < len(group) and t >= group[g_pos].from_ts - _VIDEO_TS_EPS_S:
                    cur_pts.append(t)
                    cur_frames.append(frame.to_ndarray(format="rgb24"))
    except S2RBridgeError:
        raise
    except Exception as exc:
        raise S2RBridgeError(f"failed decoding video {vpath}: {exc}") from exc

    while g_pos < len(group):
        _flush(group[g_pos], cur_pts, cur_frames)
        cur_pts, cur_frames = [], []
        g_pos += 1


def lerobot_to_npz(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    camera_key: str | None = None,
    target_fps: int = 20,
    profile: str | Path | ProfileSpec = "b601dm",
    joint_names: Sequence[str] | None = None,
    reorder_joints: bool = False,
    unit_mode: str = "auto",
    calib_json: str | Path | None = None,
    preprocess_path: str | Path | None = None,
    image_size: tuple[int, int] | None = None,
    max_episodes: int | None = None,
) -> dict[str, Any]:
    """Convert a LeRobot v3.0 dataset directory into a Sim ``.npz`` dataset directory."""
    src, dst = Path(src_dir), Path(dst_dir)
    _check_dst_ready(dst)
    if not src.is_dir():
        raise S2RBridgeError(f"source directory not found: {src}")
    target_fps = _require_pos_int(target_fps, "target_fps")
    if max_episodes is not None:
        max_episodes = _require_pos_int(max_episodes, "max_episodes")
    target_h, target_w, resize_method, preprocess_sha256 = _resolve_image_spec(preprocess_path, image_size)

    info = _read_json_dict(src / "meta" / "info.json", "meta/info.json")
    ver = info.get("codebase_version")
    if not isinstance(ver, str) or not ver.startswith("v3.") or len(ver) <= 3:
        raise S2RBridgeError(f"unsupported LeRobot codebase_version {ver!r}; expected 'v3.x'")
    src_fps = _require_finite_float(info.get("fps"), "meta/info.json fps")
    if src_fps <= 0.0:
        raise S2RBridgeError(f"meta/info.json fps must be positive, got {src_fps!r}")
    features = info.get("features")
    if not isinstance(features, dict):
        raise S2RBridgeError("meta/info.json missing 'features' object")

    resolved_camera_key = _resolve_camera_key(features, camera_key)
    prof = resolve_profile(profile, info=info)
    state_feat, action_feat = features.get("observation.state"), features.get("action")
    if not isinstance(state_feat, dict) or not isinstance(action_feat, dict):
        raise S2RBridgeError("meta/info.json missing 'observation.state' or 'action' feature")
    state_names, action_names = state_feat.get("names"), action_feat.get("names")
    if action_names is None:
        raise S2RBridgeError("meta/info.json feature 'action' is missing 'names'")

    perm, canonical_names = check_joint_order(
        state_names, prof, reorder_joints=reorder_joints, explicit_joint_names=joint_names, action_names=action_names
    )
    dof = len(canonical_names)
    out_joint_names = (
        _validate_joint_names(list(joint_names), "joint_names")
        if joint_names is not None
        else list(prof.sim_joint_names)
    )

    try:
        resolved_mode = units.resolve_unit_mode(unit_mode, info, require_metadata=True)
    except ValueError as exc:
        msg = str(exc).replace("--action-units / --state-units", "--unit-mode")
        raise S2RBridgeError(msg) from exc

    gripper_joint, matched_profile_gripper = _resolve_gripper_joint(
        canonical_names, prof, explicit_joint_names=joint_names
    )
    effective_profile_label = prof.name if _matches_profile_canonical_order(canonical_names, prof) else "custom"
    limits, closed_rad, open_rad = _resolve_unit_bounds(
        resolved_mode,
        dof=dof,
        perm=perm,
        target_names=canonical_names,
        gripper_joint=gripper_joint,
        matched_profile_gripper=matched_profile_gripper,
        calib_json=calib_json,
        info=info,
        profile=prof,
    )

    data_path_tmpl, video_path_tmpl = info.get("data_path") or DATA_PATH, info.get("video_path") or VIDEO_PATH
    if not isinstance(data_path_tmpl, str) or not isinstance(video_path_tmpl, str):
        raise S2RBridgeError("meta/info.json must provide string 'data_path' and 'video_path'")

    all_ep_rows = _read_episode_metadata(src)
    selected_rows = all_ep_rows[:max_episodes] if max_episodes is not None else all_ep_rows
    conv_kw = dict(
        perm=perm,
        resolved_mode=resolved_mode,
        limits=limits,
        gripper_joint=gripper_joint,
        closed_rad=closed_rad,
        open_rad=open_rad,
    )
    video_groups, video_ref_counts = _prepare_video_groups(
        src,
        all_ep_rows,
        selected_rows,
        camera_key=resolved_camera_key,
        data_path_tmpl=data_path_tmpl,
        video_path_tmpl=video_path_tmpl,
        dof=dof,
        conv_kw=conv_kw,
    )

    state_stats = _RunningStats(dof)
    action_stats = _RunningStats(dof)
    written_out_indices: set[int] = set()
    with _atomic_stage(dst) as stage_dir:
        ep_out_dir = stage_dir / "episodes"
        ep_out_dir.mkdir(parents=True, exist_ok=True)
        for vpath, group in video_groups.items():
            is_packed = (
                video_ref_counts.get(vpath, 1) > 1
                or len(group) > 1
                or any(abs(e.from_ts) > _VIDEO_TS_EPS_S for e in group)
            )
            _decode_video_group(
                vpath,
                group,
                is_packed=is_packed,
                src_fps=src_fps,
                target_fps=target_fps,
                target_h=target_h,
                target_w=target_w,
                resize_method=resize_method,
                ep_out_dir=ep_out_dir,
                state_stats=state_stats,
                action_stats=action_stats,
                written_out_indices=written_out_indices,
            )

        num_episodes = len(selected_rows)
        if len(written_out_indices) != num_episodes:
            raise S2RBridgeError(f"wrote {len(written_out_indices)} episode(s), expected {num_episodes}")
        total_frames = int(state_stats.count)

        meta_dir = stage_dir / "meta"
        _write_json(
            meta_dir / "stats.json",
            {
                "observation.state": state_stats.finalize(),
                "action": action_stats.finalize(),
            },
        )
        _write_json(
            meta_dir / "info.json",
            {
                "scene": str(info.get("scene") or src.name),
                "robot": effective_profile_label,
                "fps": int(target_fps),
                "unit_mode": "rad",
                "joint_names": list(out_joint_names),
                "image_size_hw": [target_h, target_w],
                "num_episodes": num_episodes,
                "total_frames": total_frames,
                "source_format": "lerobot_v3",
                "camera_key": resolved_camera_key,
                "aspect_ratio_handling": "center_crop",
                "resize_method": resize_method,
            },
        )
        summary: dict[str, Any] = {
            "direction": "lerobot-to-npz",
            "src": str(src),
            "dst": str(dst),
            "episodes": num_episodes,
            "total_frames": total_frames,
            "source_fps": float(src_fps),
            "fps": int(target_fps),
            "camera_key": resolved_camera_key,
            "profile": effective_profile_label,
            "source_unit_mode": resolved_mode,
            "unit_mode": "rad",
            "joint_names": list(out_joint_names),
            "joint_permutation": list(perm),
            "image_size_hw": [target_h, target_w],
            "resize_method": resize_method,
        }
        _write_json(
            meta_dir / "s2r_bridge.json",
            {
                **summary,
                "format": BRIDGE_FORMAT,
                "created_at": _utc_now_iso(),
                "source_dir": str(src),
                "target_fps": int(target_fps),
                "source_joint_names": list(state_names),
                "reordered_joints": bool(perm != list(range(len(perm)))),
                "aspect_ratio_handling": "center_crop",
                "preprocess_path": str(preprocess_path) if preprocess_path is not None else None,
                "preprocess_config_sha256": preprocess_sha256,
            },
        )
    return summary
