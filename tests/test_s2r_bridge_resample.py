"""Tests for temporal resampling, nearest-frame lookup, aspect crop, and preprocess configs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rebot_companion.s2r import (
    S2RBridgeError,
    center_crop_resize_rgb,
    lerobot_to_npz,
)
from tests._s2r_bridge_helpers import _make_solid_frame, _write_lerobot_dataset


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


def test_m6_m4_decoupled_nearest_frame_lookup_and_lazy_cache(monkeypatch: pytest.MonkeyPatch):
    from rebot_companion.s2r import images as images_mod
    from rebot_companion.s2r import resample as resample_mod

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
    orig_resize = images_mod.center_crop_resize_rgb

    def _counting_resize(img: np.ndarray, th: int, tw: int, *, resize_method: str = "bilinear") -> np.ndarray:
        resize_calls.append(int(img[0, 0, 0]))
        return orig_resize(img, th, tw, resize_method=resize_method)

    monkeypatch.setattr(images_mod, "center_crop_resize_rgb", _counting_resize)
    out_s, out_a, out_img = resample_mod._resample_episode(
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
    _, _, out_jit = resample_mod._resample_episode(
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


def test_r2_m6_passthrough_from_actual_timestamps_declared_30fps():
    from rebot_companion.s2r import resample as resample_mod

    # Declared src_fps=30, actual timestamps match 20 fps grid within 1e-4s -> exact 3-frame passthrough
    data_rel_ts = np.array([0.0, 0.05, 0.09995], dtype=np.float64)
    states = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float64)
    video_rel_ts = np.array([0.0, 0.05, 0.09995], dtype=np.float64)
    raw_frames = [
        _make_solid_frame(16, 16, (20, 20, 20)),
        _make_solid_frame(16, 16, (120, 120, 120)),
        _make_solid_frame(16, 16, (220, 220, 220)),
    ]
    out_s, out_a, out_img = resample_mod._resample_episode(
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
        resample_mod._resample_episode(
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
        resample_mod._resample_episode(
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
