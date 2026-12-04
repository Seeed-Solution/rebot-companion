"""Shared dataset builders and frame helpers for s2r bridge tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rebot_companion.lerobot_recorder import LeRobotRecorder, VideoSettings
from rebot_companion.s2r import PROFILES


def _make_solid_frame(h: int, w: int, rgb: tuple[int, int, int]) -> np.ndarray:
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[..., 0] = rgb[0]
    img[..., 1] = rgb[1]
    img[..., 2] = rgb[2]
    return img


def _write_sim_npz_dataset(
    root: Path,
    *,
    num_episodes: int = 2,
    frames_per_ep: int = 10,
    dof: int = 7,
    fps: int = 20,
    hw: tuple[int, int] = (224, 224),
    joint_names: list[str] | None = None,
    robot: str = "b601dm",
    unit_mode: str = "rad",
    write_info: bool = True,
    nested: bool = True,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Create a deterministic Sim .npz dataset and return {ep_idx: (states, actions, images)}."""
    ep_dir = root / "episodes" if nested else root
    ep_dir.mkdir(parents=True, exist_ok=True)
    h, w = hw
    data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    all_s, all_a = [], []

    for ep in range(num_episodes):
        t = np.arange(frames_per_ep, dtype=np.float32) / float(fps)
        states = np.stack(
            [np.sin(t * (j + 1) + 0.3 * ep) * 0.5 - 0.1 * j for j in range(dof)],
            axis=1,
        ).astype(np.float32)
        actions = (states + 0.05).astype(np.float32)
        images = np.stack(
            [
                _make_solid_frame(h, w, ((30 + ep * 80 + i * 10) % 256, (50 + i * 15) % 256, (200 - ep * 60) % 256))
                for i in range(frames_per_ep)
            ],
            axis=0,
        )
        np.savez_compressed(ep_dir / f"ep_{ep:04d}.npz", states=states, actions=actions, images=images)
        data[ep] = (states, actions, images)
        all_s.append(states)
        all_a.append(actions)

    if write_info:
        meta_dir = root / "meta"
        meta_dir.mkdir(parents=True, exist_ok=True)
        cat_s = np.concatenate(all_s, axis=0)
        cat_a = np.concatenate(all_a, axis=0)
        info = {
            "scene": "test_scene",
            "robot": robot,
            "fps": fps,
            "unit_mode": unit_mode,
            "joint_names": joint_names
            or (list(PROFILES["b601dm"].sim_joint_names) if dof == 7 else list(PROFILES["so-arm101"].sim_joint_names)),
            "image_size_hw": [h, w],
            "num_episodes": num_episodes,
            "total_frames": int(cat_s.shape[0]),
        }
        stats = {
            "observation.state": {
                "mean": cat_s.mean(axis=0).tolist(),
                "std": np.maximum(cat_s.std(axis=0), 1e-4).tolist(),
            },
            "action": {
                "mean": cat_a.mean(axis=0).tolist(),
                "std": np.maximum(cat_a.std(axis=0), 1e-4).tolist(),
            },
        }
        (meta_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    return data


def _write_lerobot_dataset(
    root: Path,
    episodes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    fps: int = 20,
    camera_key: str = "observation.images.wrist",
    joint_names: list[str] | None = None,
    robot_type: str = "rebot_b601_dm",
    profile_id: str = "b601dm",
    unit_mode: str = "rad",
    limits: list[tuple[float, float]] | None = None,
    closed_rad: float | None = None,
    open_rad: float | None = None,
    vcodec: str = "h264",
) -> None:
    """Write a LeRobot v3.0 dataset via LeRobotRecorder (with optional raw non-rad values)."""
    jnames = joint_names or list(PROFILES["b601dm"].joint_names)
    # Use rad in recorder and patch info.json when testing pre-converted non-rad datasets
    rec = LeRobotRecorder(
        root,
        repo_id="local/test",
        fps=fps,
        camera_url=None,
        armd_host=None,
        task="test_task",
        camera_key=camera_key,
        video=VideoSettings(vcodec=vcodec, crf=10),
        robot_type=robot_type,
        joint_names=jnames,
        with_camera=True,
        unit_mode="rad",
    )
    rec.profile_id = profile_id
    try:
        for states, actions, images in episodes:
            rec.start_episode(sample=False)
            for i in range(len(states)):
                rec.add_frame(states[i], actions[i], images[i])
            rec.stop_episode()
            rec.save()
    finally:
        rec.close()

    if unit_mode != "rad" or limits is not None or closed_rad is not None or open_rad is not None:
        info_path = root / "meta" / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info["unit_mode"] = unit_mode
        info["rebot_unit_mode"] = unit_mode
        if limits is not None or closed_rad is not None or open_rad is not None:
            nb: dict[str, Any] = {}
            if limits is not None:
                nb["limits"] = [[float(lo), float(hi)] for lo, hi in limits]
            if closed_rad is not None:
                nb["closed_rad"] = float(closed_rad)
            if open_rad is not None:
                nb["open_rad"] = float(open_rad)
            info["normalization_bounds"] = nb
        info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")


def _write_packed_lerobot_dataset(
    root: Path,
    episodes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    fps: int = 20,
    camera_key: str = "observation.images.wrist",
    joint_names: list[str] | None = None,
    vcodec: str = "h264",
) -> None:
    """Write multiple episodes packed into a SINGLE data parquet and a SINGLE mp4 video."""
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq

    jnames = joint_names or list(PROFILES["b601dm"].joint_names)
    dof = len(jnames)
    h, w = episodes[0][2].shape[1], episodes[0][2].shape[2]

    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "videos" / camera_key / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)

    # 1. Pack all frames into one mp4
    video_path = root / "videos" / camera_key / "chunk-000" / "file-000.mp4"
    pts = 0
    with av.open(str(video_path), "w") as out:
        stream = out.add_stream(vcodec, rate=fps, options={"g": "2", "crf": "12"})
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for _, _, imgs in episodes:
            for img in imgs:
                vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24").reformat(
                    width=w, height=h, format="yuv420p"
                )
                vf.pts = pts
                pts += 1
                for pkt in stream.encode(vf):
                    out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)

    # 2. Pack all rows into one parquet
    all_state: list[np.ndarray] = []
    all_action: list[np.ndarray] = []
    all_ts: list[np.ndarray] = []
    all_fi: list[np.ndarray] = []
    all_ep: list[np.ndarray] = []
    all_idx: list[np.ndarray] = []
    all_ti: list[np.ndarray] = []

    ep_meta_rows: list[dict[str, Any]] = []
    cursor = 0
    for ep_idx, (st, ac, _) in enumerate(episodes):
        n = len(st)
        fi = np.arange(n, dtype=np.int64)
        all_state.append(st.astype(np.float32))
        all_action.append(ac.astype(np.float32))
        all_ts.append((fi / float(fps)).astype(np.float32))
        all_fi.append(fi)
        all_ep.append(np.full(n, ep_idx, dtype=np.int64))
        all_idx.append(np.arange(cursor, cursor + n, dtype=np.int64))
        all_ti.append(np.zeros(n, dtype=np.int64))

        ep_meta_rows.append(
            {
                "episode_index": ep_idx,
                "tasks": ["packed_task"],
                "length": n,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": cursor,
                "dataset_to_index": cursor + n,
                f"videos/{camera_key}/chunk_index": 0,
                f"videos/{camera_key}/file_index": 0,
                f"videos/{camera_key}/from_timestamp": cursor / float(fps),
                f"videos/{camera_key}/to_timestamp": (cursor + n) / float(fps),
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
            }
        )
        cursor += n

    cat_s = np.concatenate(all_state, axis=0)
    cat_a = np.concatenate(all_action, axis=0)
    table = pa.table(
        {
            "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(cat_s.reshape(-1)), dof),
            "action": pa.FixedSizeListArray.from_arrays(pa.array(cat_a.reshape(-1)), dof),
            "timestamp": pa.array(np.concatenate(all_ts)),
            "frame_index": pa.array(np.concatenate(all_fi)),
            "episode_index": pa.array(np.concatenate(all_ep)),
            "index": pa.array(np.concatenate(all_idx)),
            "task_index": pa.array(np.concatenate(all_ti)),
        }
    )
    pq.write_table(table, root / "data" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.Table.from_pylist(ep_meta_rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "features": {
            "observation.state": {"dtype": "float32", "shape": [dof], "names": jnames},
            "action": {"dtype": "float32", "shape": [dof], "names": jnames},
            camera_key: {
                "dtype": "video",
                "shape": [h, w, 3],
                "names": ["height", "width", "channels"],
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
        "total_episodes": len(episodes),
        "total_frames": cursor,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "robot_type": "rebot_b601_dm",
        "unit_mode": "rad",
        "profile_id": "b601dm",
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
