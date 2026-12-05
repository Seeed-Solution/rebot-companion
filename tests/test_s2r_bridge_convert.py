"""Tests for Sim .npz <-> LeRobot v3.0 conversion, staging, validation, and ``rebot-s2r`` CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_companion.lerobot_recorder import LeRobotRecorder
from rebot_companion.s2r import (
    PROFILES,
    S2RBridgeError,
    detect_direction,
    lerobot_to_npz,
    npz_to_lerobot,
)
from rebot_companion.s2r.cli import main as s2r_main
from tests._s2r_bridge_helpers import (
    _make_solid_frame,
    _write_lerobot_dataset,
    _write_packed_lerobot_dataset,
    _write_sim_npz_dataset,
)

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


# --------------------------------------------------------------------------- 2. Packed multi-episode video & parquet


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


# --------------------------------------------------------------------------- 3. Atomic staging & failure safety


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


# --------------------------------------------------------------------------- 4. CLI end-to-end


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


# --------------------------------------------------------------------------- 5. Review hardening regressions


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
