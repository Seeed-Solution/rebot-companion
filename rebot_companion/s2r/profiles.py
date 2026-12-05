"""Robot kinematic & joint-naming profiles and joint-order checks for the s2r bridge."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..onnx_policy import canonical_robot_id
from ._common import (
    S2RBridgeError,
    _is_bool,
    _read_json_dict,
    _require_finite_float,
    _validate_joint_names,
    _validate_limits_list,
)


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
