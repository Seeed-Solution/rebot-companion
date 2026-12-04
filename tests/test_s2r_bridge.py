"""Tests for Sim .npz <-> LeRobot v3.0 format bridge and ``rebot-s2r`` CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_companion import units
from rebot_companion.lerobot_recorder import LeRobotRecorder, VideoSettings
from rebot_companion.s2r import (
    PROFILES,
    S2RBridgeError,
    center_crop_resize_rgb,
    check_joint_order,
    detect_direction,
    lerobot_to_npz,
    npz_to_lerobot,
    resolve_profile,
)
from rebot_companion.s2r.cli import main as s2r_main

# --------------------------------------------------------------------------- helpers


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


# --------------------------------------------------------------------------- 1. Round-trip & layout


def test_roundtrip_npz_lerobot_npz_exact_and_layout(tmp_path: Path):
    src_npz = tmp_path / "sim_src"
    mid_lerobot = tmp_path / "lerobot_mid"
    dst_npz = tmp_path / "sim_dst"

    orig = _write_sim_npz_dataset(src_npz, num_episodes=2, frames_per_ep=12, dof=7, fps=20, hw=(224, 224))

    fwd = npz_to_lerobot(
        src_npz,
        mid_lerobot,
        camera_key="observation.images.wrist",
        profile="b601dm",
        repo_id="local/roundtrip",
        task="module_assembly",
        vcodec="h264",
    )
    assert fwd["direction"] == "npz-to-lerobot"
    assert fwd["episodes"] == 2
    assert fwd["total_frames"] == 24
    assert fwd["fps"] == 20
    assert fwd["unit_mode"] == "rad"
    assert fwd["image_size_hw"] == [224, 224]

    # Verify LeRobot v3 layout matches rebot-record
    assert (mid_lerobot / "meta" / "info.json").is_file()
    assert (mid_lerobot / "meta" / "stats.json").is_file()
    assert (mid_lerobot / "meta" / "tasks.parquet").is_file()
    assert (mid_lerobot / "meta" / "episodes" / "chunk-000" / "file-000.parquet").is_file()
    assert (mid_lerobot / "meta" / "s2r_bridge.json").is_file()
    assert (mid_lerobot / "data" / "chunk-000" / "file-000.parquet").is_file()
    assert (mid_lerobot / "data" / "chunk-000" / "file-001.parquet").is_file()
    assert (mid_lerobot / "videos" / "observation.images.wrist" / "chunk-000" / "file-000.mp4").is_file()
    assert (mid_lerobot / "videos" / "observation.images.wrist" / "chunk-000" / "file-001.mp4").is_file()

    lr_info = json.loads((mid_lerobot / "meta" / "info.json").read_text(encoding="utf-8"))
    assert lr_info["codebase_version"] == "v3.0"
    assert lr_info["profile_id"] == "b601dm"
    assert lr_info["arm_dof"] == 6
    assert lr_info["gripper_joint"] == 6
    assert lr_info["unit_mode"] == "rad"

    rev = lerobot_to_npz(mid_lerobot, dst_npz, target_fps=20, profile="b601dm")
    assert rev["direction"] == "lerobot-to-npz"
    assert rev["episodes"] == 2
    assert rev["total_frames"] == 24
    assert rev["fps"] == 20
    assert rev["camera_key"] == "observation.images.wrist"
    assert rev["image_size_hw"] == [224, 224]

    out_info = json.loads((dst_npz / "meta" / "info.json").read_text(encoding="utf-8"))
    out_stats = json.loads((dst_npz / "meta" / "stats.json").read_text(encoding="utf-8"))
    out_prov = json.loads((dst_npz / "meta" / "s2r_bridge.json").read_text(encoding="utf-8"))
    assert out_info["fps"] == 20
    assert out_info["unit_mode"] == "rad"
    assert out_info["joint_names"] == list(PROFILES["b601dm"].sim_joint_names)
    assert out_info["source_format"] == "lerobot_v3"
    assert out_info["aspect_ratio_handling"] == "center_crop"
    assert out_info["resize_method"] == "bilinear"
    assert len(out_stats["observation.state"]["mean"]) == 7
    assert all(s >= 1e-4 for s in out_stats["observation.state"]["std"])
    assert out_prov["direction"] == "lerobot-to-npz"

    max_state_diff = 0.0
    max_action_diff = 0.0
    for ep in range(2):
        with np.load(dst_npz / "episodes" / f"ep_{ep:04d}.npz") as z:
            st, ac, img = z["states"], z["actions"], z["images"]
        orig_s, orig_a, orig_img = orig[ep]
        assert st.dtype == np.float32 and ac.dtype == np.float32
        assert img.shape == (12, 224, 224, 3) and img.dtype == np.uint8
        max_state_diff = max(max_state_diff, float(np.max(np.abs(st - orig_s))))
        max_action_diff = max(max_action_diff, float(np.max(np.abs(ac - orig_a))))
        # Solid RGB frames survive h264 yuv420p encoding within small color quantization error
        assert float(np.mean(np.abs(img.astype(np.float32) - orig_img.astype(np.float32)))) < 8.0

    assert max_state_diff <= 1e-6, f"state round-trip drift {max_state_diff}"
    assert max_action_diff <= 1e-6, f"action round-trip drift {max_action_diff}"


def test_npz_to_lerobot_custom_camera_key_and_validation(tmp_path: Path):
    src = tmp_path / "src_flat"
    _write_sim_npz_dataset(src, num_episodes=3, frames_per_ep=4, fps=20, hw=(64, 64), nested=False, write_info=False)

    dst = tmp_path / "dst_overhead"
    res = npz_to_lerobot(
        src,
        dst,
        camera_key="observation.images.overhead",
        fps=25,
        max_episodes=2,
        vcodec="h264",
    )
    assert res["episodes"] == 2
    assert res["fps"] == 25
    assert (dst / "videos" / "observation.images.overhead" / "chunk-000" / "file-001.mp4").is_file()
    assert not (dst / "videos" / "observation.images.overhead" / "chunk-000" / "file-002.mp4").exists()

    # Non-rad unit_mode in info.json rejected
    src_deg = tmp_path / "src_deg"
    _write_sim_npz_dataset(src_deg, num_episodes=1, frames_per_ep=3, unit_mode="deg", hw=(64, 64))
    with pytest.raises(S2RBridgeError, match="unit_mode 'rad'"):
        npz_to_lerobot(src_deg, tmp_path / "dst_deg")

    # Conflicting fps rejected
    src_fps = tmp_path / "src_fps"
    _write_sim_npz_dataset(src_fps, num_episodes=1, frames_per_ep=3, fps=20, hw=(64, 64))
    with pytest.raises(S2RBridgeError, match="fps mismatch"):
        npz_to_lerobot(src_fps, tmp_path / "dst_fps", fps=30)

    # Non-finite state rejected before creating dst
    bad_src = tmp_path / "src_nan"
    _write_sim_npz_dataset(bad_src, num_episodes=1, frames_per_ep=3, hw=(64, 64))
    with np.load(bad_src / "episodes" / "ep_0000.npz") as z:
        s, a, im = z["states"].copy(), z["actions"].copy(), z["images"].copy()
    s[1, 2] = np.nan
    np.savez_compressed(bad_src / "episodes" / "ep_0000.npz", states=s, actions=a, images=im)
    with pytest.raises(S2RBridgeError, match="non-finite"):
        npz_to_lerobot(bad_src, tmp_path / "dst_nan")
    assert not (tmp_path / "dst_nan").exists()


# --------------------------------------------------------------------------- 2. Resampling 30 -> 20 fps


def test_resample_30fps_to_20fps_interpolation_and_nearest_images(tmp_path: Path):
    src_lr = tmp_path / "lr_30fps"
    dst_npz = tmp_path / "npz_20fps"

    n_in = 16  # t = 0/30 .. 15/30 = 0.50 s -> at 20 fps: t = 0.00, 0.05, ..., 0.50 (11 frames)
    t_in = np.arange(n_in, dtype=np.float64) / 30.0
    # Linear functions of time so linear interpolation is analytically exact
    slopes_s = np.array([0.4, -0.3, 0.2, 0.1, -0.5, 0.25, -1.0], dtype=np.float64)
    offsets_s = np.array([0.1, 0.2, -0.1, 0.0, 0.3, -0.2, -0.5], dtype=np.float64)
    states_in = (t_in[:, None] * slopes_s[None, :] + offsets_s[None, :]).astype(np.float32)
    actions_in = (states_in + 0.15).astype(np.float32)

    # Distinct gray levels (16, 31, 46, ..., 241) so each frame is uniquely identifiable after h264
    grays_in = [16 + i * 15 for i in range(n_in)]
    images_in = np.stack([_make_solid_frame(64, 64, (g, g, g)) for g in grays_in], axis=0)

    _write_lerobot_dataset(src_lr, [(states_in, actions_in, images_in)], fps=30, vcodec="h264")
    summary = lerobot_to_npz(src_lr, dst_npz, target_fps=20, image_size=(64, 64))
    assert summary["total_frames"] == 11

    with np.load(dst_npz / "episodes" / "ep_0000.npz") as z:
        st_out, ac_out, img_out = z["states"], z["actions"], z["images"]

    t_out = np.arange(11, dtype=np.float64) / 20.0
    expected_s = (t_out[:, None] * slopes_s[None, :] + offsets_s[None, :]).astype(np.float32)
    expected_a = (expected_s + 0.15).astype(np.float32)

    assert float(np.max(np.abs(st_out - expected_s))) < 1e-5
    assert float(np.max(np.abs(ac_out - expected_a))) < 1e-5

    # Expected nearest frame indices at 30 fps for t_out = k / 20:
    # k=0 (0.00): 0
    # k=1 (0.05 = 1.5/30): exact tie between 1 and 2 -> tie goes to idx_lo = 1!
    # k=2 (0.10 = 3.0/30): 3
    # k=3 (0.15 = 4.5/30): tie -> 4
    # k=4 (0.20 = 6.0/30): 6
    # k=5 (0.25 = 7.5/30): tie -> 7
    # k=6 (0.30 = 9.0/30): 9
    # k=7 (0.35 = 10.5/30): tie -> 10
    # k=8 (0.40 = 12.0/30): 12
    # k=9 (0.45 = 13.5/30): tie -> 13
    # k=10 (0.50 = 15.0/30): 15
    expected_idx = [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15]
    for out_i, src_i in enumerate(expected_idx):
        got_gray = float(img_out[out_i].mean())
        exp_gray = float(grays_in[src_i])
        assert abs(got_gray - exp_gray) < 4.0, (
            f"out frame {out_i} (t={t_out[out_i]:.2f}s): got gray {got_gray:.1f}, "
            f"expected src frame {src_i} gray {exp_gray:.1f}"
        )


# --------------------------------------------------------------------------- 3. Aspect crop & preprocess.json


def test_center_crop_16x9_and_preprocess_configs(tmp_path: Path):
    # 320x180 (16:9): left strip [0:70] red, center [70:250] green, right strip [250:320] blue
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    frame[:, :70, :] = (230, 20, 20)
    frame[:, 70:250, :] = (20, 220, 20)
    frame[:, 250:, :] = (20, 20, 230)

    src_lr = tmp_path / "lr_wide"
    states = np.zeros((4, 7), dtype=np.float32)
    actions = np.zeros((4, 7), dtype=np.float32)
    images = np.stack([frame] * 4, axis=0)
    _write_lerobot_dataset(src_lr, [(states, actions, images)], fps=20, vcodec="h264")

    pp_bilin = tmp_path / "preprocess_bilinear.json"
    pp_bilin.write_text(
        json.dumps({"height": 224, "width": 224, "color_order": "RGB", "resize_method": "bilinear"}),
        encoding="utf-8",
    )
    dst_npz = tmp_path / "npz_224"
    res = lerobot_to_npz(src_lr, dst_npz, target_fps=20, preprocess_path=pp_bilin)
    assert res["image_size_hw"] == [224, 224]
    assert res["resize_method"] == "bilinear"

    with np.load(dst_npz / "episodes" / "ep_0000.npz") as z:
        out_img = z["images"]
    assert out_img.shape == (4, 224, 224, 3)
    assert out_img.dtype == np.uint8
    # Red and blue side strips must be cropped away; image should be strongly green across entire width
    mean_rgb = out_img.mean(axis=(0, 1, 2))
    assert mean_rgb[1] > 200.0 and mean_rgb[0] < 40.0 and mean_rgb[2] < 40.0, f"unexpected mean RGB {mean_rgb}"

    # Verify nearest vs bilinear produce measurably different outputs on a sharp step image
    step_img = np.zeros((8, 12, 3), dtype=np.uint8)
    step_img[:, 2:6, :] = 0
    step_img[:, 6:10, :] = 255  # sharp vertical edge inside center 8x8 crop
    out_near = center_crop_resize_rgb(step_img, 16, 16, resize_method="nearest")
    out_bil = center_crop_resize_rgb(step_img, 16, 16, resize_method="bilinear")
    assert set(np.unique(out_near).tolist()) <= {0, 255}
    assert any(0 < int(v) < 255 for v in np.unique(out_bil))

    # Verify tall portrait crop (320x180 -> H=320, W=180) crops top/bottom strips
    tall = np.zeros((320, 180, 3), dtype=np.uint8)
    tall[:70, :, :] = (230, 20, 20)
    tall[70:250, :, :] = (20, 220, 20)
    tall[250:, :, :] = (20, 20, 230)
    tall_out = center_crop_resize_rgb(tall, 64, 64, resize_method="bilinear")
    assert tall_out.shape == (64, 64, 3)
    assert tall_out[..., 1].mean() > 215.0 and tall_out[..., 0].mean() < 25.0

    # Conflicting --image-size + --preprocess rejected
    with pytest.raises(S2RBridgeError, match="conflicting image size"):
        lerobot_to_npz(src_lr, tmp_path / "dst_conflict", preprocess_path=pp_bilin, image_size=(128, 128))

    # BGR preprocess.json rejected
    pp_bgr = tmp_path / "preprocess_bgr.json"
    pp_bgr.write_text(
        json.dumps({"height": 224, "width": 224, "color_order": "BGR", "resize_method": "bilinear"}),
        encoding="utf-8",
    )
    with pytest.raises(S2RBridgeError, match="color_order must be 'RGB'"):
        lerobot_to_npz(src_lr, tmp_path / "dst_bgr", preprocess_path=pp_bgr)


# --------------------------------------------------------------------------- 4. Unit conversion


def test_unit_conversion_deg_and_so101_norm_with_reordered_limits(tmp_path: Path):
    # Canonical B601-DM asymmetric limits so wrong limit ordering is immediately caught
    canon_limits = [
        (-1.0, 2.0),
        (-2.5, 0.5),
        (-3.0, 1.0),
        (-1.5, 1.5),
        (-2.0, 2.5),
        (-0.8, 1.2),
        (0.0, -5.7),
    ]
    closed_rad, open_rad = 0.0, -5.7
    rad_states = np.array(
        [
            [0.5, -1.0, -0.5, 0.2, 0.7, 0.4, -2.85],
            [-0.2, 0.1, 0.3, -0.6, -1.1, -0.3, -1.14],
            [1.1, -2.0, -2.1, 1.0, 1.8, 0.9, -4.56],
        ],
        dtype=np.float32,
    )
    rad_actions = (rad_states * 0.9).astype(np.float32)
    imgs = np.stack([_make_solid_frame(64, 64, (100, 120, 140))] * 3, axis=0)

    # 1) deg -> rad
    deg_s = np.asarray(
        [
            units.from_armd(r, "deg", limits=canon_limits, gripper_joint=6, closed_rad=closed_rad, open_rad=open_rad)
            for r in rad_states
        ],
        dtype=np.float32,
    )
    deg_a = np.asarray(
        [
            units.from_armd(r, "deg", limits=canon_limits, gripper_joint=6, closed_rad=closed_rad, open_rad=open_rad)
            for r in rad_actions
        ],
        dtype=np.float32,
    )
    lr_deg = tmp_path / "lr_deg"
    _write_lerobot_dataset(
        lr_deg,
        [(deg_s, deg_a, imgs)],
        fps=20,
        unit_mode="deg",
        limits=canon_limits,
        closed_rad=closed_rad,
        open_rad=open_rad,
    )
    dst_deg = tmp_path / "npz_from_deg"
    res_deg = lerobot_to_npz(lr_deg, dst_deg, target_fps=20, image_size=(64, 64))
    assert res_deg["source_unit_mode"] == "deg"
    with np.load(dst_deg / "episodes" / "ep_0000.npz") as z:
        assert np.allclose(z["states"], rad_states, atol=1e-5)
        assert np.allclose(z["actions"], rad_actions, atol=1e-5)

    # 2) so101_norm -> rad WITH swapped joints (dataset order swaps j0 <-> j1 and moves gripper to index 2)
    norm_s = np.asarray(
        [
            units.from_armd(
                r, "so101_norm", limits=canon_limits, gripper_joint=6, closed_rad=closed_rad, open_rad=open_rad
            )
            for r in rad_states
        ],
        dtype=np.float32,
    )
    norm_a = np.asarray(
        [
            units.from_armd(
                r, "so101_norm", limits=canon_limits, gripper_joint=6, closed_rad=closed_rad, open_rad=open_rad
            )
            for r in rad_actions
        ],
        dtype=np.float32,
    )
    ds_order = [1, 0, 6, 2, 3, 4, 5]
    canon_names = list(PROFILES["b601dm"].joint_names)
    swapped_names = [canon_names[i] for i in ds_order]
    swapped_limits = [canon_limits[i] for i in ds_order]

    lr_norm = tmp_path / "lr_norm_swapped"
    _write_lerobot_dataset(
        lr_norm,
        [(norm_s[:, ds_order], norm_a[:, ds_order], imgs)],
        fps=20,
        joint_names=swapped_names,
        unit_mode="so101_norm",
        limits=swapped_limits,
        closed_rad=closed_rad,
        open_rad=open_rad,
    )
    # Without --reorder-joints must fail
    with pytest.raises(S2RBridgeError, match="--reorder-joints"):
        lerobot_to_npz(lr_norm, tmp_path / "fail_no_reorder", target_fps=20, image_size=(64, 64))

    # With --reorder-joints succeeds and reorders limits accurately
    dst_norm = tmp_path / "npz_from_norm"
    res_norm = lerobot_to_npz(lr_norm, dst_norm, target_fps=20, reorder_joints=True, image_size=(64, 64))
    assert res_norm["source_unit_mode"] == "so101_norm"
    assert res_norm["joint_permutation"] == [1, 0, 3, 4, 5, 6, 2]
    with np.load(dst_norm / "episodes" / "ep_0000.npz") as z:
        assert np.allclose(z["states"], rad_states, atol=1e-5)
        assert np.allclose(z["actions"], rad_actions, atol=1e-5)

    # 3) Fail-closed when unit_mode missing under auto
    lr_missing_unit = tmp_path / "lr_missing_unit"
    _write_lerobot_dataset(lr_missing_unit, [(rad_states, rad_actions, imgs)], fps=20)
    info_p = lr_missing_unit / "meta" / "info.json"
    info_d = json.loads(info_p.read_text(encoding="utf-8"))
    info_d.pop("unit_mode", None)
    info_d.pop("rebot_unit_mode", None)
    info_p.write_text(json.dumps(info_d, indent=2), encoding="utf-8")
    with pytest.raises(S2RBridgeError, match="unit_mode"):
        lerobot_to_npz(lr_missing_unit, tmp_path / "dst_missing_unit", unit_mode="auto", image_size=(64, 64))

    # 4) Fail-closed when so101_norm missing bounds
    lr_no_bounds = tmp_path / "lr_no_bounds"
    _write_lerobot_dataset(lr_no_bounds, [(norm_s, norm_a, imgs)], fps=20, unit_mode="so101_norm")
    with pytest.raises(S2RBridgeError, match="requires normalization bounds"):
        lerobot_to_npz(lr_no_bounds, tmp_path / "dst_no_bounds", image_size=(64, 64))

    # 5) Fail-closed when deg with gripper missing bounds
    lr_deg_no_bounds = tmp_path / "lr_deg_no_bounds"
    _write_lerobot_dataset(lr_deg_no_bounds, [(deg_s, deg_a, imgs)], fps=20, unit_mode="deg")
    with pytest.raises(S2RBridgeError, match="gripper bounds"):
        lerobot_to_npz(lr_deg_no_bounds, tmp_path / "dst_deg_no_bounds", image_size=(64, 64))


def test_so101_calib_json_and_profile_auto(tmp_path: Path):
    calib = {
        "shoulder_pan": {"range_min": 1024, "range_max": 3072, "homing_offset": 0},
        "shoulder_lift": {"range_min": 1024, "range_max": 3072, "homing_offset": 0},
        "elbow_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 0},
        "wrist_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 0},
        "wrist_roll": {"range_min": 1024, "range_max": 3072, "homing_offset": 0},
        "gripper": {"range_min": 2048, "range_max": 3072, "homing_offset": 0},
    }
    calib_path = tmp_path / "so101_calib.json"
    calib_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")

    # Midpoint 0.0 for arm joints -> 0.0 rad; +100 -> +pi/2 rad; gripper 50.0 -> pi/4 rad
    norm_s = np.array(
        [
            [0.0, 100.0, -100.0, 50.0, -50.0, 50.0],
            [25.0, -25.0, 0.0, 100.0, 0.0, 100.0],
        ],
        dtype=np.float32,
    )
    norm_a = norm_s.copy()
    imgs = np.stack([_make_solid_frame(64, 64, (80, 90, 100))] * 2, axis=0)

    lr_so101 = tmp_path / "lr_so101"
    _write_lerobot_dataset(
        lr_so101,
        [(norm_s, norm_a, imgs)],
        fps=20,
        joint_names=list(PROFILES["so-arm101"].joint_names),
        robot_type="so_arm101",
        profile_id="so-arm101",
        unit_mode="so101_norm",
    )

    dst = tmp_path / "npz_so101"
    res = lerobot_to_npz(lr_so101, dst, target_fps=20, profile="auto", calib_json=calib_path, image_size=(64, 64))
    assert res["profile"] == "so-arm101"
    assert res["joint_names"] == list(PROFILES["so-arm101"].sim_joint_names)

    with np.load(dst / "episodes" / "ep_0000.npz") as z:
        got = z["states"]
    expected_row0 = np.array([0.0, math.pi / 2, -math.pi / 2, math.pi / 4, -math.pi / 4, math.pi / 4], dtype=np.float32)
    expected_row1 = np.array([math.pi / 8, -math.pi / 8, 0.0, math.pi / 2, 0.0, math.pi / 2], dtype=np.float32)
    assert np.allclose(got[0], expected_row0, atol=1e-5)
    assert np.allclose(got[1], expected_row1, atol=1e-5)


# --------------------------------------------------------------------------- 5. Joint order & custom profiles


def test_joint_order_checks_and_custom_profiles(tmp_path: Path):
    b601 = PROFILES["b601dm"]
    so101 = PROFILES["so-arm101"]

    # Alias matching in order
    perm, canon = check_joint_order(["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"], b601)
    assert perm == [0, 1, 2, 3, 4, 5, 6]
    assert canon == list(b601.joint_names)

    # SO-101 aliases joint_1..joint_6
    perm_so, canon_so = check_joint_order(["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"], so101)
    assert perm_so == [0, 1, 2, 3, 4, 5]
    assert canon_so == list(so101.joint_names)

    # Swapped rejected by default, accepted with reorder_joints=True
    swapped = ["joint_2", "joint_1", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"]
    with pytest.raises(S2RBridgeError, match="--reorder-joints"):
        check_joint_order(swapped, b601)
    perm_sw, _ = check_joint_order(swapped, b601, reorder_joints=True)
    assert perm_sw == [1, 0, 2, 3, 4, 5, 6]

    # Unknown name rejected even with reorder_joints=True
    with pytest.raises(S2RBridgeError, match="unknown joint"):
        check_joint_order(
            ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "mystery_jaw"],
            b601,
            reorder_joints=True,
        )

    # Missing/non-list/duplicate/wrong-length rejected
    bad_names = (
        None,
        "joint_1",
        [],
        ["joint_1", "joint_1", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"],
        ["joint_1", "joint_2"],
    )
    for bad in bad_names:
        with pytest.raises(S2RBridgeError):
            check_joint_order(bad, b601, reorder_joints=True)

    # state vs action mismatch rejected even with reorder_joints=True
    with pytest.raises(S2RBridgeError, match="do not match action names"):
        check_joint_order(
            list(b601.joint_names),
            b601,
            reorder_joints=True,
            action_names=swapped,
        )

    # Custom --joint-names override (microduck_assembly_archive style) round-trip
    duck_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "duck_jaw_left"]
    src_duck = tmp_path / "src_duck"
    _write_sim_npz_dataset(src_duck, num_episodes=1, frames_per_ep=5, dof=7, hw=(64, 64), joint_names=duck_names)
    mid_duck = tmp_path / "mid_duck"
    dst_duck = tmp_path / "dst_duck"
    npz_to_lerobot(src_duck, mid_duck, joint_names=duck_names, vcodec="h264")
    rev_duck = lerobot_to_npz(mid_duck, dst_duck, joint_names=duck_names, image_size=(64, 64))
    assert rev_duck["joint_names"] == duck_names

    # Custom JSON profile file
    prof_json = tmp_path / "custom_arm.json"
    prof_json.write_text(
        json.dumps(
            {
                "name": "custom-4dof",
                "robot_type": "custom_arm_4",
                "joint_names": ["j_a", "j_b", "j_c", "claw"],
                "sim_joint_names": ["ja", "jb", "jc", "claw"],
                "arm_dof": 3,
                "gripper_joint": 3,
                "limits": [[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], [0.0, 1.0]],
                "closed_rad": 0.0,
                "open_rad": 1.0,
            }
        ),
        encoding="utf-8",
    )
    resolved = resolve_profile(prof_json)
    assert resolved.dof == 4 and resolved.gripper_joint == 3
    assert check_joint_order(["ja", "jb", "jc", "claw"], resolved) == ([0, 1, 2, 3], ["j_a", "j_b", "j_c", "claw"])


# --------------------------------------------------------------------------- 6. Packed multi-episode video & parquet


def test_packed_multi_episode_video_and_parquet_no_bleed(tmp_path: Path):
    ep0_s = np.full((6, 7), 0.1, dtype=np.float32)
    ep0_a = np.full((6, 7), 0.2, dtype=np.float32)
    ep0_img = np.stack([_make_solid_frame(64, 64, (220, 25, 25))] * 6, axis=0)  # bright red

    ep1_s = np.full((8, 7), -0.4, dtype=np.float32)
    ep1_a = np.full((8, 7), -0.3, dtype=np.float32)
    ep1_img = np.stack([_make_solid_frame(64, 64, (25, 25, 220))] * 8, axis=0)  # bright blue

    packed_src = tmp_path / "packed_lr"
    _write_packed_lerobot_dataset(packed_src, [(ep0_s, ep0_a, ep0_img), (ep1_s, ep1_a, ep1_img)], fps=20)

    dst = tmp_path / "packed_npz"
    summary = lerobot_to_npz(packed_src, dst, target_fps=20, image_size=(64, 64))
    assert summary["episodes"] == 2
    assert summary["total_frames"] == 14

    with np.load(dst / "episodes" / "ep_0000.npz") as z0:
        assert z0["states"].shape == (6, 7)
        assert np.allclose(z0["states"], ep0_s, atol=1e-6)
        # Every frame in ep0 must be bright red (zero blue bleed)
        for f in z0["images"]:
            assert f[..., 0].mean() > 200.0 and f[..., 2].mean() < 45.0

    with np.load(dst / "episodes" / "ep_0001.npz") as z1:
        assert z1["states"].shape == (8, 7)
        assert np.allclose(z1["states"], ep1_s, atol=1e-6)
        # Every frame in ep1 must be bright blue (zero red bleed from ep0!)
        for f in z1["images"]:
            assert f[..., 2].mean() > 200.0 and f[..., 0].mean() < 45.0


def test_multi_camera_requires_explicit_camera_key(tmp_path: Path):
    src = tmp_path / "lr_multi"
    s = np.zeros((3, 7), dtype=np.float32)
    im = np.stack([_make_solid_frame(64, 64, (50, 150, 50))] * 3, axis=0)
    _write_lerobot_dataset(src, [(s, s, im)], fps=20, camera_key="observation.images.wrist")

    info_p = src / "meta" / "info.json"
    info = json.loads(info_p.read_text(encoding="utf-8"))
    info["features"]["observation.images.overhead"] = {
        "dtype": "video",
        "shape": [64, 64, 3],
        "names": ["height", "width", "channels"],
    }
    info_p.write_text(json.dumps(info, indent=2), encoding="utf-8")

    with pytest.raises(S2RBridgeError, match="multiple video features"):
        lerobot_to_npz(src, tmp_path / "out_ambig", image_size=(64, 64))

    res = lerobot_to_npz(src, tmp_path / "out_wrist", camera_key="observation.images.wrist", image_size=(64, 64))
    assert res["camera_key"] == "observation.images.wrist"


# --------------------------------------------------------------------------- 7. Atomic staging & failure safety


def test_atomic_staging_non_empty_dst_and_mid_failure_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    src_npz = tmp_path / "src_npz"
    _write_sim_npz_dataset(src_npz, num_episodes=2, frames_per_ep=4, hw=(64, 64))

    # Non-empty dst rejected without touching existing contents
    non_empty = tmp_path / "non_empty"
    non_empty.mkdir()
    sentinel = non_empty / "keep.txt"
    sentinel.write_text("important", encoding="utf-8")
    with pytest.raises(S2RBridgeError, match="not empty"):
        npz_to_lerobot(src_npz, non_empty)
    assert sentinel.read_text(encoding="utf-8") == "important"
    assert list(non_empty.iterdir()) == [sentinel]

    # Mid-conversion failure during npz_to_lerobot leaves zero dst or temp dirs behind
    dst_fail_fwd = tmp_path / "fail_fwd"
    call_count = {"n": 0}
    orig_save = LeRobotRecorder.save

    def _boom_on_second(self: LeRobotRecorder) -> int:
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise RuntimeError("simulated disk error on episode 2")
        return orig_save(self)

    monkeypatch.setattr(LeRobotRecorder, "save", _boom_on_second)
    with pytest.raises(RuntimeError, match="simulated disk error"):
        npz_to_lerobot(src_npz, dst_fail_fwd, vcodec="h264")
    monkeypatch.setattr(LeRobotRecorder, "save", orig_save)
    assert not dst_fail_fwd.exists()
    assert not list(tmp_path.glob("*.s2r-tmp-*"))

    # Mid-conversion failure during lerobot_to_npz (corrupted video on episode 1) leaves zero dst or temp dirs
    lr_dir = tmp_path / "lr_corrupt"
    npz_to_lerobot(src_npz, lr_dir, vcodec="h264")
    (lr_dir / "videos" / "observation.images.wrist" / "chunk-000" / "file-001.mp4").write_bytes(b"not-a-valid-mp4")

    dst_fail_rev = tmp_path / "fail_rev"
    with pytest.raises(S2RBridgeError, match="failed decoding video"):
        lerobot_to_npz(lr_dir, dst_fail_rev, image_size=(64, 64))
    assert not dst_fail_rev.exists()
    assert not list(tmp_path.glob("*.s2r-tmp-*"))


# --------------------------------------------------------------------------- 8. CLI end-to-end


def test_cli_auto_direction_and_error_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    src_npz = tmp_path / "cli_sim"
    mid_lr = tmp_path / "cli_lr"
    dst_npz = tmp_path / "cli_back"
    _write_sim_npz_dataset(src_npz, num_episodes=2, frames_per_ep=5, hw=(64, 64))

    assert detect_direction(src_npz) == "npz-to-lerobot"

    # Auto-detect npz -> lerobot
    rc1 = s2r_main(["convert", str(src_npz), str(mid_lr), "--vcodec", "h264"])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["direction"] == "npz-to-lerobot"
    assert out1["episodes"] == 2

    assert detect_direction(mid_lr) == "lerobot-to-npz"

    # Auto-detect lerobot -> npz
    rc2 = s2r_main(["convert", str(mid_lr), str(dst_npz), "--image-size", "64x64"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["direction"] == "lerobot-to-npz"
    assert out2["episodes"] == 2
    assert out2["image_size_hw"] == [64, 64]

    # Error exit code 2 on non-empty dst
    rc_err = s2r_main(["convert", str(src_npz), str(mid_lr)])
    assert rc_err == 2
    err_txt = capsys.readouterr().err
    assert "rebot-s2r:" in err_txt and "not empty" in err_txt

    # Error exit code 2 on bad --image-size
    rc_bad_sz = s2r_main(["convert", str(mid_lr), str(tmp_path / "bad_sz"), "--image-size", "not-a-size"])
    assert rc_bad_sz == 2
    assert "WxH" in capsys.readouterr().err

    # Error exit code 2 on unrecognized source directory
    empty_src = tmp_path / "empty_src"
    empty_src.mkdir()
    rc_empty = s2r_main(["convert", str(empty_src), str(tmp_path / "unused")])
    assert rc_empty == 2
    assert "auto-detect" in capsys.readouterr().err


def test_default_vcodec_empty_dst_and_fail_closed_checks(tmp_path: Path):
    # Default vcodec='auto' + existing empty dst_dir + so-arm101 6-DOF round-trip
    src_so = tmp_path / "so_src"
    orig = _write_sim_npz_dataset(
        src_so, num_episodes=1, frames_per_ep=6, dof=6, fps=20, hw=(64, 64), robot="so-arm101"
    )
    mid_so = tmp_path / "so_mid"
    mid_so.mkdir()  # existing empty directory should be atomically replaced
    fwd = npz_to_lerobot(src_so, mid_so, profile="so-arm101")
    assert fwd["profile"] == "so-arm101" and fwd["episodes"] == 1
    mid_info = json.loads((mid_so / "meta" / "info.json").read_text(encoding="utf-8"))
    assert mid_info["arm_dof"] == 5 and mid_info["gripper_joint"] == 5 and mid_info["robot_type"] == "so_arm101"

    dst_so = tmp_path / "so_dst"
    dst_so.mkdir()
    rev = lerobot_to_npz(mid_so, dst_so, profile="so-arm101", target_fps=20, image_size=(64, 64))
    assert rev["episodes"] == 1
    with np.load(dst_so / "episodes" / "ep_0000.npz") as z:
        assert np.allclose(z["states"], orig[0][0], atol=1e-6)
        assert np.allclose(z["actions"], orig[0][1], atol=1e-6)

    # Reject codebase_version != v3.*
    bad_v2 = tmp_path / "lr_v2"
    npz_to_lerobot(src_so, bad_v2, profile="so-arm101", vcodec="h264")
    v2_info_p = bad_v2 / "meta" / "info.json"
    v2_info = json.loads(v2_info_p.read_text(encoding="utf-8"))
    v2_info["codebase_version"] = "v2.1"
    v2_info_p.write_text(json.dumps(v2_info, indent=2), encoding="utf-8")
    with pytest.raises(S2RBridgeError, match="codebase_version"):
        lerobot_to_npz(bad_v2, tmp_path / "out_v2", profile="so-arm101", image_size=(64, 64))

    # Reject observation.state names != action names in meta/info.json
    bad_names_dir = tmp_path / "lr_name_mismatch"
    npz_to_lerobot(src_so, bad_names_dir, profile="so-arm101", vcodec="h264")
    nm_info_p = bad_names_dir / "meta" / "info.json"
    nm_info = json.loads(nm_info_p.read_text(encoding="utf-8"))
    nm_info["features"]["action"]["names"] = list(reversed(nm_info["features"]["observation.state"]["names"]))
    nm_info_p.write_text(json.dumps(nm_info, indent=2), encoding="utf-8")
    with pytest.raises(S2RBridgeError, match="do not match action names"):
        lerobot_to_npz(
            bad_names_dir, tmp_path / "out_nm", profile="so-arm101", reorder_joints=True, image_size=(64, 64)
        )

    # Reject non-monotonic timestamps and frame-count mismatch without leaving partial dst
    import pyarrow as pa
    import pyarrow.parquet as pq

    bad_ts_dir = tmp_path / "lr_bad_ts"
    npz_to_lerobot(src_so, bad_ts_dir, profile="so-arm101", vcodec="h264")
    dp = bad_ts_dir / "data" / "chunk-000" / "file-000.parquet"
    tbl = pq.read_table(dp)
    ts_vals = [float(t) for t in tbl.column("timestamp").to_pylist()]
    ts_vals[2], ts_vals[3] = ts_vals[3], ts_vals[2]  # non-monotonic
    tbl_nonmono = tbl.set_column(
        tbl.schema.get_field_index("timestamp"), "timestamp", pa.array(ts_vals, type=pa.float32())
    )
    pq.write_table(tbl_nonmono, dp)
    out_bad_ts = tmp_path / "out_bad_ts"
    out_bad_ts.mkdir()
    with pytest.raises(S2RBridgeError, match="strictly increasing"):
        lerobot_to_npz(bad_ts_dir, out_bad_ts, profile="so-arm101", image_size=(64, 64))
    assert list(out_bad_ts.iterdir()) == []
    assert not list(tmp_path.glob("*.s2r-tmp-*"))

    # Frame-count mismatch (truncated parquet vs video frames) rejected cleanly
    bad_cnt_dir = tmp_path / "lr_bad_cnt"
    npz_to_lerobot(src_so, bad_cnt_dir, profile="so-arm101", vcodec="h264")
    dp_cnt = bad_cnt_dir / "data" / "chunk-000" / "file-000.parquet"
    tbl_cnt = pq.read_table(dp_cnt).slice(0, 3)
    pq.write_table(tbl_cnt, dp_cnt)
    out_bad_cnt = tmp_path / "out_bad_cnt"
    out_bad_cnt.mkdir()
    with pytest.raises(S2RBridgeError, match="video frame count"):
        lerobot_to_npz(bad_cnt_dir, out_bad_cnt, profile="so-arm101", image_size=(64, 64))
    assert list(out_bad_cnt.iterdir()) == []
    assert not list(tmp_path.glob("*.s2r-tmp-*"))


# --------------------------------------------------------------------------- 9. Review hardening regressions


def test_m2_strict_integer_indices_and_contiguous_frame_index(tmp_path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    src_npz = tmp_path / "src"
    _write_sim_npz_dataset(src_npz, num_episodes=1, frames_per_ep=4, dof=7, hw=(64, 64))

    # Float frame_index in data parquet rejected
    lr_float_fi = tmp_path / "lr_float_fi"
    npz_to_lerobot(src_npz, lr_float_fi, vcodec="h264")
    dp = lr_float_fi / "data" / "chunk-000" / "file-000.parquet"
    tbl = pq.read_table(dp)
    tbl = tbl.set_column(
        tbl.schema.get_field_index("frame_index"),
        "frame_index",
        pa.array([0.0, 1.0, 2.0, 3.0], type=pa.float32()),
    )
    pq.write_table(tbl, dp)
    with pytest.raises(S2RBridgeError, match="integer type"):
        lerobot_to_npz(lr_float_fi, tmp_path / "out_float_fi", image_size=(64, 64))

    # Gap in frame_index [0, 1, 3, 4] rejected
    lr_gap_fi = tmp_path / "lr_gap_fi"
    npz_to_lerobot(src_npz, lr_gap_fi, vcodec="h264")
    dp_gap = lr_gap_fi / "data" / "chunk-000" / "file-000.parquet"
    tbl_gap = pq.read_table(dp_gap)
    tbl_gap = tbl_gap.set_column(
        tbl_gap.schema.get_field_index("frame_index"),
        "frame_index",
        pa.array([0, 1, 3, 4], type=pa.int64()),
    )
    pq.write_table(tbl_gap, dp_gap)
    with pytest.raises(S2RBridgeError, match="contiguous"):
        lerobot_to_npz(lr_gap_fi, tmp_path / "out_gap_fi", image_size=(64, 64))

    # Float chunk_index in meta/episodes rejected
    lr_float_ep = tmp_path / "lr_float_ep"
    npz_to_lerobot(src_npz, lr_float_ep, vcodec="h264")
    ep_meta = lr_float_ep / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    etbl = pq.read_table(ep_meta)
    etbl = etbl.set_column(
        etbl.schema.get_field_index("data/chunk_index"),
        "data/chunk_index",
        pa.array([0.0], type=pa.float64()),
    )
    pq.write_table(etbl, ep_meta)
    with pytest.raises(S2RBridgeError, match="integer type"):
        lerobot_to_npz(lr_float_ep, tmp_path / "out_float_ep", image_size=(64, 64))


def test_m3_strict_npz_floating_dtype_and_precision(tmp_path: Path):
    imgs = np.stack([_make_solid_frame(64, 64, (40, 80, 120))] * 3, axis=0)
    ok_f32 = np.zeros((3, 7), dtype=np.float32)

    for tag, bad_states, err_match in (
        ("complex", np.zeros((3, 7), dtype=np.complex64), "floating-point dtype"),
        ("string", np.full((3, 7), "0.1", dtype="<U4"), "floating-point dtype"),
        ("int", np.zeros((3, 7), dtype=np.int32), "floating-point dtype"),
        ("overflow", np.full((3, 7), 1e39, dtype=np.float64), "overflow float32"),
        ("lossy_f64", np.full((3, 7), 1e8 + 0.5, dtype=np.float64), "loses .* precision"),
    ):
        src = tmp_path / f"src_{tag}"
        (src / "episodes").mkdir(parents=True)
        np.savez_compressed(src / "episodes" / "ep_0000.npz", states=bad_states, actions=ok_f32, images=imgs)
        with pytest.raises(S2RBridgeError, match=err_match):
            npz_to_lerobot(src, tmp_path / f"dst_{tag}", vcodec="h264")

    # Exact float64 values within 1e-6 of float32 succeed
    src_ok = tmp_path / "src_f64_ok"
    (src_ok / "episodes").mkdir(parents=True)
    ok_f64 = np.full((3, 7), 0.25, dtype=np.float64)
    np.savez_compressed(src_ok / "episodes" / "ep_0000.npz", states=ok_f64, actions=ok_f64, images=imgs)
    res = npz_to_lerobot(src_ok, tmp_path / "dst_f64_ok", vcodec="h264")
    assert res["episodes"] == 1


def test_m4_m5_reverse_float32_overflow_and_float64_incremental_stats(tmp_path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    imgs = np.stack([_make_solid_frame(64, 64, (90, 90, 90))] * 2, axis=0)

    # 1) float64 values > float32 max (1e39) in parquet must fail closed on reverse write
    lr_ovf = tmp_path / "lr_ovf"
    _write_lerobot_dataset(lr_ovf, [(np.zeros((2, 7), np.float32), np.zeros((2, 7), np.float32), imgs)], vcodec="h264")
    dp = lr_ovf / "data" / "chunk-000" / "file-000.parquet"
    tbl = pq.read_table(dp)
    huge = np.full((2, 7), 1e39, dtype=np.float64)
    tbl = tbl.set_column(
        tbl.schema.get_field_index("observation.state"),
        "observation.state",
        pa.FixedSizeListArray.from_arrays(pa.array(huge.reshape(-1), type=pa.float64()), 7),
    )
    pq.write_table(tbl, dp)
    with pytest.raises(S2RBridgeError, match="overflow float32"):
        lerobot_to_npz(lr_ovf, tmp_path / "dst_ovf", image_size=(64, 64))

    # 2) Large finite float32 values [1e20, -1e20] across 2 episodes must produce finite float64 stats
    ep0_s = np.full((2, 7), 1e20, dtype=np.float32)
    ep1_s = np.full((2, 7), -1e20, dtype=np.float32)
    lr_big = tmp_path / "lr_big_stats"
    _write_lerobot_dataset(lr_big, [(ep0_s, ep0_s, imgs), (ep1_s, ep1_s, imgs)], vcodec="h264")
    dst_big = tmp_path / "dst_big_stats"
    lerobot_to_npz(lr_big, dst_big, image_size=(64, 64))
    stats = json.loads((dst_big / "meta" / "stats.json").read_text(encoding="utf-8"))
    for key in ("observation.state", "action"):
        assert all(math.isfinite(v) for v in stats[key]["mean"])
        assert all(math.isfinite(v) for v in stats[key]["std"])
        assert np.allclose(stats[key]["mean"], 0.0, atol=1e12)
        assert np.allclose(stats[key]["std"], 1e20, rtol=1e-5)


def test_m5_explicit_joint_names_gripper_at_index_zero(tmp_path: Path):
    # 7-DOF (same count as b601dm) but explicit joint_names puts "gripper" at index 0
    names = ["gripper", "j1", "j2", "j3", "j4", "j5", "j6"]
    closed_rad, open_rad = 0.0, -5.0
    rad_s = np.array([[-2.5, 0.5, -0.5, 1.0, -1.0, 0.25, -0.25]], dtype=np.float32)
    deg_s = np.asarray(
        [units.from_armd(rad_s[0], "deg", gripper_joint=0, closed_rad=closed_rad, open_rad=open_rad)],
        dtype=np.float32,
    )
    # Gripper at index 0 is 50% (50.0); arm joint at index 6 is in degrees (-14.32 deg), NOT gripper %
    assert abs(float(deg_s[0, 0]) - 50.0) < 1e-4
    imgs = np.stack([_make_solid_frame(64, 64, (100, 100, 100))], axis=0)
    lr = tmp_path / "lr_grip0"
    _write_lerobot_dataset(
        lr,
        [(deg_s, deg_s, imgs)],
        joint_names=names,
        unit_mode="deg",
        closed_rad=closed_rad,
        open_rad=open_rad,
        vcodec="h264",
    )
    dst = tmp_path / "dst_grip0"
    lerobot_to_npz(lr, dst, joint_names=names, image_size=(64, 64))
    with np.load(dst / "episodes" / "ep_0000.npz") as z:
        assert np.allclose(z["states"], rad_s, atol=1e-5)


def test_m6_m4_decoupled_nearest_frame_lookup_and_lazy_cache(monkeypatch: pytest.MonkeyPatch):
    from rebot_companion.s2r import bridge as bridge_mod

    data_rel_ts = np.array([0.0, 0.05, 0.10], dtype=np.float64)
    states = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float64)
    # Jittered video timestamps: frame 1 is at 0.005s, frame 2 is at 0.06s (closer to grid[1]=0.05s AND grid[2]=0.10s)
    video_rel_ts = np.array([0.0, 0.005, 0.06], dtype=np.float64)
    raw_frames = [
        _make_solid_frame(16, 16, (10, 10, 10)),
        _make_solid_frame(16, 16, (120, 120, 120)),
        _make_solid_frame(16, 16, (230, 230, 230)),
    ]
    resize_calls: list[int] = []
    orig_resize = bridge_mod.center_crop_resize_rgb

    def _counting_resize(img: np.ndarray, th: int, tw: int, *, resize_method: str = "bilinear") -> np.ndarray:
        resize_calls.append(int(img[0, 0, 0]))
        return orig_resize(img, th, tw, resize_method=resize_method)

    monkeypatch.setattr(bridge_mod, "center_crop_resize_rgb", _counting_resize)
    out_s, out_a, out_img = bridge_mod._resample_episode(
        ep_idx=0,
        data_rel_ts=data_rel_ts,
        states_rad=states,
        actions_rad=states,
        video_rel_ts=video_rel_ts,
        raw_frames=raw_frames,
        src_fps=20.0,
        target_fps=20,
        target_h=8,
        target_w=8,
        resize_method="bilinear",
    )
    # States passed through without interpolation drift; images picked [0, 2, 2] by nearest timestamp
    assert np.allclose(out_s, states.astype(np.float32), atol=0.0)
    assert np.allclose(out_a, states.astype(np.float32), atol=0.0)
    assert [int(round(float(out_img[k].mean()))) for k in range(3)] == [10, 230, 230]
    # Frame 2 (gray=230) selected twice but resized only once (m4 lazy cache)
    assert resize_calls == [10, 230]

    # Jittered [0, 0.02, 0.10] vs [0, 0.05, 0.10] at 20 fps succeeds cleanly
    _, _, out_jit = bridge_mod._resample_episode(
        ep_idx=0,
        data_rel_ts=data_rel_ts,
        states_rad=states,
        actions_rad=states,
        video_rel_ts=np.array([0.0, 0.02, 0.10], dtype=np.float64),
        raw_frames=raw_frames,
        src_fps=20.0,
        target_fps=20,
        target_h=8,
        target_w=8,
        resize_method="bilinear",
    )
    assert [int(round(float(out_jit[k].mean()))) for k in range(3)] == [10, 120, 230]


def test_m7_m8_m9_m6_m7_reserved_cam_overlap_profile_version_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import os

    import pyarrow as pa
    import pyarrow.parquet as pq

    # M7: reserved LeRobot feature keys rejected as camera_key
    src7 = tmp_path / "src7"
    _write_sim_npz_dataset(src7, num_episodes=1, frames_per_ep=3, dof=7, hw=(64, 64))
    for bad_key in ("action", "timestamp", "observation.state", "frame_index"):
        with pytest.raises(S2RBridgeError, match="reserved"):
            npz_to_lerobot(src7, tmp_path / f"dst_{bad_key}", camera_key=bad_key, vcodec="h264")

    # M8: packed video overlap caught even when max_episodes=1 selects only ep 0
    ep0_s = np.zeros((6, 7), dtype=np.float32)
    ep0_img = np.stack([_make_solid_frame(64, 64, (200, 30, 30))] * 6, axis=0)
    ep1_img = np.stack([_make_solid_frame(64, 64, (30, 30, 200))] * 6, axis=0)
    packed = tmp_path / "packed_ov"
    _write_packed_lerobot_dataset(packed, [(ep0_s, ep0_s, ep0_img), (ep0_s, ep0_s, ep1_img)], fps=20)
    ep_meta = packed / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    etbl = pq.read_table(ep_meta)
    from_col = "videos/observation.images.wrist/from_timestamp"
    etbl = etbl.set_column(
        etbl.schema.get_field_index(from_col),
        from_col,
        pa.array([0.0, 0.2], type=pa.float64()),  # overlaps ep 0 [0.0, 0.3]
    )
    pq.write_table(etbl, ep_meta)
    with pytest.raises(S2RBridgeError, match="overlapping video intervals"):
        lerobot_to_npz(packed, tmp_path / "out_ov", max_episodes=1, image_size=(64, 64))

    # M9: 6-DOF dataset under --profile b601dm rejected without --joint-names; tagged custom with explicit --joint-names
    src6 = tmp_path / "src6"
    _write_sim_npz_dataset(src6, num_episodes=1, frames_per_ep=3, dof=6, hw=(64, 64), robot="so-arm101")
    with pytest.raises(S2RBridgeError, match="does not match profile 'b601dm' DOF 7"):
        npz_to_lerobot(src6, tmp_path / "dst6_fail", profile="b601dm", vcodec="h264")
    dst6_custom = tmp_path / "dst6_custom"
    custom6 = ["a1", "a2", "a3", "a4", "a5", "a6"]
    fwd6 = npz_to_lerobot(src6, dst6_custom, profile="b601dm", joint_names=custom6, vcodec="h264")
    assert fwd6["profile"] == "custom"
    lr6_info = json.loads((dst6_custom / "meta" / "info.json").read_text(encoding="utf-8"))
    lr6_bridge = json.loads((dst6_custom / "meta" / "s2r_bridge.json").read_text(encoding="utf-8"))
    assert lr6_info["profile_id"] is None
    assert lr6_info["robot_type"] == "custom"
    assert lr6_info["arm_dof"] is None and lr6_info["gripper_joint"] is None
    assert lr6_bridge["profile"] == "custom" and lr6_bridge["robot_type"] == "custom"

    # m6: reject bare v3, v3., v30, and v3junk
    for bad_ver in ("v3", "v3.", "v30", "v3junk"):
        bad_v_dir = tmp_path / f"lr_{bad_ver.replace('.', '_')}"
        npz_to_lerobot(src7, bad_v_dir, vcodec="h264")
        ip = bad_v_dir / "meta" / "info.json"
        d = json.loads(ip.read_text(encoding="utf-8"))
        d["codebase_version"] = bad_ver
        ip.write_text(json.dumps(d, indent=2), encoding="utf-8")
        with pytest.raises(S2RBridgeError, match="codebase_version"):
            lerobot_to_npz(bad_v_dir, tmp_path / f"out_{bad_ver.replace('.', '_')}", image_size=(64, 64))

    # m7: preserve pre-existing empty dst_dir without rmdir() if os.replace fails
    pre_empty = tmp_path / "pre_empty"
    pre_empty.mkdir()
    pre_ino = pre_empty.stat().st_ino

    def _forbid_rmdir(self: Path) -> None:
        raise AssertionError(f"unexpected rmdir() on {self}")

    def _boom_replace(src_p: Any, dst_p: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(Path, "rmdir", _forbid_rmdir)
    monkeypatch.setattr(os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        npz_to_lerobot(src7, pre_empty, vcodec="h264")
    assert pre_empty.is_dir() and list(pre_empty.iterdir()) == []
    assert pre_empty.stat().st_ino == pre_ino
    assert not list(tmp_path.glob("*.s2r-tmp-*"))


def test_m8_m9_m10_cli_strict_flags_and_oserror(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    from rebot_companion.s2r import cli as cli_mod

    src_npz = tmp_path / "cli_npz"
    mid_lr = tmp_path / "cli_lr"
    _write_sim_npz_dataset(src_npz, num_episodes=1, frames_per_ep=3, dof=7, hw=(64, 64))
    npz_to_lerobot(src_npz, mid_lr, vcodec="h264")

    # m8: empty --camera-key fails closed on npz-to-lerobot
    assert s2r_main(["convert", str(src_npz), str(tmp_path / "o1"), "--camera-key", ""]) == 2
    assert "camera_key" in capsys.readouterr().err

    # m9: --reorder-joints rejected on npz-to-lerobot
    assert s2r_main(["convert", str(src_npz), str(tmp_path / "o2"), "--reorder-joints"]) == 2
    assert "--reorder-joints" in capsys.readouterr().err

    # m9: --repo-id, --task, --vcodec rejected on lerobot-to-npz
    for flag, val in (("--repo-id", "local/x"), ("--task", "pick"), ("--vcodec", "h264")):
        assert s2r_main(["convert", str(mid_lr), str(tmp_path / f"o_{flag}"), flag, val]) == 2
        assert "npz-to-lerobot" in capsys.readouterr().err

    # m10: OSError caught and exits with code 2
    def _raise_oserror(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise PermissionError("disk read-only")

    monkeypatch.setattr(cli_mod, "npz_to_lerobot", _raise_oserror)
    assert s2r_main(["convert", str(src_npz), str(tmp_path / "o_err")]) == 2
    err = capsys.readouterr().err
    assert "rebot-s2r:" in err and "disk read-only" in err


# --------------------------------------------------------------------------- 10. R2 surgical regressions


def test_r2_m5_calib_and_custom_profile_limits_aligned_to_explicit_joint_names(tmp_path: Path):
    # 1) SO-ARM101 calib_json with distinct per-joint ranges + explicit swapped joint_names
    calib = {
        "shoulder_pan": {"range_min": 1024, "range_max": 3072, "homing_offset": 0},  # [-pi/2, +pi/2]
        "shoulder_lift": {"range_min": 1536, "range_max": 2560, "homing_offset": 0},  # [-pi/4, +pi/4]
        "elbow_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 0},  # [-pi/2, +pi/2]
        "wrist_flex": {"range_min": 1536, "range_max": 2560, "homing_offset": 0},  # [-pi/4, +pi/4]
        "wrist_roll": {"range_min": 1024, "range_max": 3072, "homing_offset": 0},  # [-pi/2, +pi/2]
        "gripper": {"range_min": 2048, "range_max": 3072, "homing_offset": 0},  # [0, +pi/2]
    }
    calib_path = tmp_path / "so101_asym_calib.json"
    calib_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")

    # Swapped pan <-> lift and moved gripper to index 0
    explicit_so = ["gripper", "shoulder_lift", "shoulder_pan", "elbow_flex", "wrist_flex", "wrist_roll"]
    norm_s = np.array([[50.0, 100.0, 100.0, -100.0, 100.0, 0.0]], dtype=np.float32)
    imgs = np.stack([_make_solid_frame(64, 64, (70, 80, 90))], axis=0)
    lr_so = tmp_path / "lr_so_swapped_explicit"
    _write_lerobot_dataset(
        lr_so,
        [(norm_s, norm_s, imgs)],
        fps=20,
        joint_names=explicit_so,
        robot_type="so_arm101",
        profile_id="so-arm101",
        unit_mode="so101_norm",
        vcodec="h264",
    )
    dst_so = tmp_path / "dst_so_swapped_explicit"
    res_so = lerobot_to_npz(
        lr_so, dst_so, profile="so-arm101", joint_names=explicit_so, calib_json=calib_path, image_size=(64, 64)
    )
    assert res_so["profile"] == "custom"
    with np.load(dst_so / "episodes" / "ep_0000.npz") as z:
        got = z["states"][0]
    expected = np.array(
        [math.pi / 4, math.pi / 4, math.pi / 2, -math.pi / 2, math.pi / 4, 0.0],
        dtype=np.float32,
    )
    assert np.allclose(got, expected, atol=1e-5)

    # Unmappable explicit joint_names with calib_json fails closed
    bad_so_names = ["mystery_0", "shoulder_lift", "shoulder_pan", "elbow_flex", "wrist_flex", "wrist_roll"]
    lr_so_bad = tmp_path / "lr_so_unmapped"
    _write_lerobot_dataset(
        lr_so_bad,
        [(norm_s, norm_s, imgs)],
        fps=20,
        joint_names=bad_so_names,
        robot_type="so_arm101",
        profile_id="so-arm101",
        unit_mode="so101_norm",
        vcodec="h264",
    )
    with pytest.raises(S2RBridgeError, match="cannot align calibration JSON"):
        lerobot_to_npz(
            lr_so_bad,
            tmp_path / "dst_so_unmapped",
            profile="so-arm101",
            joint_names=bad_so_names,
            calib_json=calib_path,
            image_size=(64, 64),
        )

    # 2) Custom profile with non-"gripper" jaw name ("claw") + asymmetric limits + reordered explicit names
    prof_json = tmp_path / "custom_claw.json"
    prof_json.write_text(
        json.dumps(
            {
                "name": "claw-4dof",
                "robot_type": "claw_arm",
                "joint_names": ["j_a", "j_b", "j_c", "claw"],
                "sim_joint_names": ["ja", "jb", "jc", "claw"],
                "arm_dof": 3,
                "gripper_joint": 3,
                "limits": [[-1.0, 1.0], [-2.0, 2.0], [-0.5, 0.5], [0.0, 1.2]],
                "closed_rad": 0.0,
                "open_rad": 1.2,
            }
        ),
        encoding="utf-8",
    )
    explicit_claw = ["claw", "jb", "ja", "jc"]
    # claw=50% -> 0.6 rad; jb=+100 -> +2.0 rad; ja=+100 -> +1.0 rad; jc=-100 -> -0.5 rad
    claw_norm = np.array([[50.0, 100.0, 100.0, -100.0]], dtype=np.float32)
    lr_claw = tmp_path / "lr_claw"
    _write_lerobot_dataset(
        lr_claw,
        [(claw_norm, claw_norm, imgs)],
        fps=20,
        joint_names=explicit_claw,
        robot_type="claw_arm",
        profile_id="claw-4dof",
        unit_mode="so101_norm",
        vcodec="h264",
    )
    dst_claw = tmp_path / "dst_claw"
    lerobot_to_npz(lr_claw, dst_claw, profile=prof_json, joint_names=explicit_claw, image_size=(64, 64))
    with np.load(dst_claw / "episodes" / "ep_0000.npz") as z:
        assert np.allclose(z["states"][0], np.array([0.6, 2.0, 1.0, -0.5], dtype=np.float32), atol=1e-5)

    # Unmappable explicit joint_names with profile.limits fails closed
    bad_claw_names = ["claw", "jb", "unknown_j", "jc"]
    lr_claw_bad = tmp_path / "lr_claw_bad"
    _write_lerobot_dataset(
        lr_claw_bad,
        [(claw_norm, claw_norm, imgs)],
        fps=20,
        joint_names=bad_claw_names,
        robot_type="claw_arm",
        profile_id="claw-4dof",
        unit_mode="so101_norm",
        vcodec="h264",
    )
    with pytest.raises(S2RBridgeError, match="cannot align profile"):
        lerobot_to_npz(
            lr_claw_bad,
            tmp_path / "dst_claw_bad",
            profile=prof_json,
            joint_names=bad_claw_names,
            image_size=(64, 64),
        )


def test_r2_m6_passthrough_from_actual_timestamps_declared_30fps():
    from rebot_companion.s2r import bridge as bridge_mod

    # Declared src_fps=30, actual timestamps match 20 fps grid within 1e-4s -> exact 3-frame passthrough
    data_rel_ts = np.array([0.0, 0.05, 0.09995], dtype=np.float64)
    states = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float64)
    video_rel_ts = np.array([0.0, 0.05, 0.09995], dtype=np.float64)
    raw_frames = [
        _make_solid_frame(16, 16, (20, 20, 20)),
        _make_solid_frame(16, 16, (120, 120, 120)),
        _make_solid_frame(16, 16, (220, 220, 220)),
    ]
    out_s, out_a, out_img = bridge_mod._resample_episode(
        ep_idx=0,
        data_rel_ts=data_rel_ts,
        states_rad=states,
        actions_rad=states,
        video_rel_ts=video_rel_ts,
        raw_frames=raw_frames,
        src_fps=30.0,
        target_fps=20,
        target_h=8,
        target_w=8,
        resize_method="bilinear",
    )
    assert out_s.shape == (3, 2)
    assert out_a.shape == (3, 2)
    assert out_img.shape == (3, 8, 8, 3)
    assert np.allclose(out_s, states.astype(np.float32), atol=0.0)
    assert [int(round(float(out_img[k].mean()))) for k in range(3)] == [20, 120, 220]

    # Non-monotonic and non-finite video timestamps still rejected
    with pytest.raises(S2RBridgeError, match="strictly increasing"):
        bridge_mod._resample_episode(
            ep_idx=0,
            data_rel_ts=data_rel_ts,
            states_rad=states,
            actions_rad=states,
            video_rel_ts=np.array([0.0, 0.06, 0.05], dtype=np.float64),
            raw_frames=raw_frames,
            src_fps=30.0,
            target_fps=20,
            target_h=8,
            target_w=8,
            resize_method="bilinear",
        )
    with pytest.raises(S2RBridgeError, match="non-finite"):
        bridge_mod._resample_episode(
            ep_idx=0,
            data_rel_ts=data_rel_ts,
            states_rad=states,
            actions_rad=states,
            video_rel_ts=np.array([0.0, np.nan, 0.1], dtype=np.float64),
            raw_frames=raw_frames,
            src_fps=30.0,
            target_fps=20,
            target_h=8,
            target_w=8,
            resize_method="bilinear",
        )


def test_r2_m9_npz_to_lerobot_profile_and_gripper_attribution(tmp_path: Path):
    # 1) Gripper-first 7-DOF explicit joint_names -> profile="custom", gripper_joint=0
    grip_first = ["gripper", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
    src_gf = tmp_path / "src_gf"
    _write_sim_npz_dataset(src_gf, num_episodes=1, frames_per_ep=3, dof=7, hw=(64, 64), joint_names=grip_first)
    dst_gf = tmp_path / "dst_gf"
    fwd_gf = npz_to_lerobot(src_gf, dst_gf, profile="b601dm", joint_names=grip_first, vcodec="h264")
    assert fwd_gf["profile"] == "custom"
    info_gf = json.loads((dst_gf / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info_gf["profile_id"] is None
    assert info_gf["robot_type"] == "custom"
    assert info_gf["arm_dof"] is None
    assert info_gf["gripper_joint"] == 0

    # 2) Custom jaw (duck_jaw_left) -> profile="custom", gripper_joint=None (even without explicit joint_names!)
    duck_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "duck_jaw_left"]
    src_duck = tmp_path / "src_duck_attr"
    _write_sim_npz_dataset(src_duck, num_episodes=1, frames_per_ep=3, dof=7, hw=(64, 64), joint_names=duck_names)
    dst_duck = tmp_path / "dst_duck_attr"
    fwd_duck = npz_to_lerobot(src_duck, dst_duck, profile="b601dm", vcodec="h264")
    assert fwd_duck["profile"] == "custom"
    info_duck = json.loads((dst_duck / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info_duck["profile_id"] is None
    assert info_duck["robot_type"] == "custom"
    assert info_duck["arm_dof"] is None
    assert info_duck["gripper_joint"] is None


def test_r2_odd_image_template_errors_and_stats_unit_mode_hint(tmp_path: Path):
    # 1) Odd image dimensions (9x11) rejected BEFORE staging
    src_odd = tmp_path / "src_odd"
    _write_sim_npz_dataset(src_odd, num_episodes=1, frames_per_ep=2, dof=7, hw=(9, 11))
    dst_odd = tmp_path / "dst_odd"
    with pytest.raises(S2RBridgeError, match="even height and width"):
        npz_to_lerobot(src_odd, dst_odd, vcodec="h264")
    assert not dst_odd.exists()
    assert not list(tmp_path.glob("*.s2r-tmp-*"))

    # Prepare valid LeRobot dataset for template + stats + unit_mode checks
    src_ok = tmp_path / "src_ok"
    _write_sim_npz_dataset(src_ok, num_episodes=1, frames_per_ep=3, dof=7, hw=(64, 64))
    lr_ok = tmp_path / "lr_ok"
    npz_to_lerobot(src_ok, lr_ok, vcodec="h264")

    # 2) Unknown placeholder in data_path / video_path template -> S2RBridgeError (not KeyError)
    for field_name, tmpl in (
        ("data_path", "data/chunk-{unknown:03d}/file-{file_index:03d}.parquet"),
        ("video_path", "videos/{unknown}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"),
    ):
        lr_tmpl = tmp_path / f"lr_bad_{field_name}"
        npz_to_lerobot(src_ok, lr_tmpl, vcodec="h264")
        ip = lr_tmpl / "meta" / "info.json"
        d = json.loads(ip.read_text(encoding="utf-8"))
        d[field_name] = tmpl
        ip.write_text(json.dumps(d, indent=2), encoding="utf-8")
        with pytest.raises(S2RBridgeError, match=f"invalid {field_name} template"):
            lerobot_to_npz(lr_tmpl, tmp_path / f"out_bad_{field_name}", image_size=(64, 64))

    # 3) Missing unit_mode error mentions --unit-mode (not --action-units / --state-units)
    lr_no_u = tmp_path / "lr_no_u"
    npz_to_lerobot(src_ok, lr_no_u, vcodec="h264")
    ip_u = lr_no_u / "meta" / "info.json"
    d_u = json.loads(ip_u.read_text(encoding="utf-8"))
    d_u.pop("unit_mode", None)
    d_u.pop("rebot_unit_mode", None)
    ip_u.write_text(json.dumps(d_u, indent=2), encoding="utf-8")
    with pytest.raises(S2RBridgeError) as exc_info:
        lerobot_to_npz(lr_no_u, tmp_path / "out_no_u", unit_mode="auto", image_size=(64, 64))
    msg = str(exc_info.value)
    assert "--unit-mode" in msg
    assert "--action-units" not in msg and "--state-units" not in msg

    # 4) Malformed meta/stats.json does NOT break explicit unit_mode
    (lr_no_u / "meta" / "stats.json").write_text("{malformed json!!!", encoding="utf-8")
    dst_stats_bad = tmp_path / "out_stats_bad"
    res_ok = lerobot_to_npz(lr_no_u, dst_stats_bad, unit_mode="rad", image_size=(64, 64))
    assert res_ok["episodes"] == 1 and res_ok["source_unit_mode"] == "rad"
