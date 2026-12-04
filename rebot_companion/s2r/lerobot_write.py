"""Direction detection and forward Sim ``.npz`` -> LeRobot v3.0 conversion."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..lerobot_recorder import LeRobotRecorder, RecorderError, VideoSettings
from ._common import (
    _RESERVED_LEROBOT_FEATURE_KEYS,
    BRIDGE_FORMAT,
    S2RBridgeError,
    _atomic_stage,
    _check_dst_ready,
    _read_json_dict,
    _require_fps_int,
    _require_pos_int,
    _utc_now_iso,
    _validate_joint_names,
    _write_json,
)
from .profiles import ProfileSpec, _matches_profile_canonical_order, resolve_profile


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
