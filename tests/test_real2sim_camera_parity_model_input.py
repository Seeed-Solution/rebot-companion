"""Tests for model-input image path parity (s2r bridge vs policy_runner.to_image)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rebot_companion.policy_runner import to_image as runner_to_image
from rebot_companion.real2sim import (
    CameraParityError,
    compare_model_input_paths,
    run_camera_parity,
)
from rebot_companion.s2r.images import center_crop_resize_rgb
from tests.test_real2sim_camera_parity import _build_synthetic_scene_and_bundle


def test_model_input_parity_identical_on_exact_target_size():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    res = compare_model_input_paths(frame, 224, 224, resize_method="bilinear")

    assert res.stats["identical"] is True
    assert res.stats["runner_input_mode"] == "rgb24_array_proxy"
    assert res.stats["bridge_resize_method"] == "bilinear"
    assert res.stats["runner_resize_method"] == "av_reformat_default"
    assert res.stats["aspect_mismatch"] is False
    assert res.stats["max_abs_diff"] == 0
    assert res.stats["mean_abs_diff"] == 0.0
    assert res.stats["rms_diff"] == 0.0
    assert res.stats["p95_abs_diff"] == 0.0
    assert res.stats["fraction_nonzero"] == 0.0
    assert res.stats["bridge_crop"] == {"x0": 0, "y0": 0, "width": 224, "height": 224, "aspect_cropped": False}
    assert res.stats["runner_crop"] == {"x0": 0, "y0": 0, "width": 224, "height": 224, "aspect_cropped": False}
    assert res.compare_strip_rgb.shape == (224, 224 * 3, 3)


def test_model_input_parity_detects_aspect_crop_divergence_on_non_square():
    # Vertical stripe pattern on 640x480: left/right border strips (0..80, 560..640) are bright red,
    # center 480x480 is uniform dark gray. Bridge crops out the red bars; runner.to_image keeps and squashes them!
    frame = np.full((480, 640, 3), 40, dtype=np.uint8)
    frame[:, :80, :] = (240, 10, 10)
    frame[:, 560:, :] = (240, 10, 10)

    res = compare_model_input_paths(frame, 224, 224, resize_method="bilinear")

    expected_bridge = center_crop_resize_rgb(frame, 224, 224, resize_method="bilinear")
    expected_runner = runner_to_image(frame, (224, 224))
    assert np.array_equal(res.bridge_rgb, expected_bridge)
    assert np.array_equal(res.runner_rgb, expected_runner)

    # Bridge output is pure (40, 40, 40); runner output has red edges -> large divergence in R channel
    assert res.stats["identical"] is False
    assert res.stats["aspect_mismatch"] is True
    assert res.stats["bridge_crop"] == {"x0": 80, "y0": 0, "width": 480, "height": 480, "aspect_cropped": True}
    assert res.stats["runner_crop"] == {"x0": 0, "y0": 0, "width": 640, "height": 480, "aspect_cropped": False}
    assert res.stats["max_abs_diff"] >= 180
    assert res.stats["p95_abs_diff"] >= 150.0
    assert res.stats["per_channel_mean_abs_diff"][0] > res.stats["per_channel_mean_abs_diff"][1]


def test_model_input_parity_in_camera_parity_report(tmp_path: Path):
    pack_dir, bundle_path, lm_path, _markers = _build_synthetic_scene_and_bundle(tmp_path, width=640, height=480)
    out_dir = tmp_path / "out_parity"
    report = run_camera_parity(pack_dir, bundle_path, out_dir, landmarks=lm_path, allowed_roots=[tmp_path])

    mip = report["model_input_parity"]
    assert mip["bridge_fn"] == "rebot_companion.s2r.images.center_crop_resize_rgb"
    assert mip["runner_fn"] == "rebot_companion.policy_runner.to_image"
    assert mip["target_width"] == 224
    assert mip["target_height"] == 224
    assert mip["frame_count"] == 1
    assert mip["any_aspect_mismatch"] is True
    assert mip["all_identical"] is False
    assert mip["max_abs_diff"] > 0
    assert len(mip["per_frame"]) == 1
    assert mip["per_frame"][0]["frame_id"] == "f0"

    strip_path = Path(report["frames"][0]["images"]["model_path_compare_path"])
    assert strip_path.is_file()
    strip = np.asarray(Image.open(strip_path).convert("RGB"))
    assert strip.shape == (224, 224 * 3, 3)


def test_model_input_parity_rejects_invalid_inputs():
    with pytest.raises(CameraParityError, match="uint8"):
        compare_model_input_paths(np.zeros((16, 16, 3), dtype=np.float32), 16, 16)
    with pytest.raises(CameraParityError, match="target_h"):
        compare_model_input_paths(np.zeros((16, 16, 3), dtype=np.uint8), 0, 16)
    with pytest.raises(CameraParityError, match="resize_method"):
        compare_model_input_paths(np.zeros((16, 16, 3), dtype=np.uint8), 16, 16, resize_method="bicubic")
    with pytest.raises(CameraParityError, match="pixel limit"):
        compare_model_input_paths(np.zeros((16, 16, 3), dtype=np.uint8), 50000, 50000)


def test_model_input_parity_nearest_and_native_av_video_frame():
    import av

    frame = np.full((480, 640, 3), 40, dtype=np.uint8)
    frame[:, :80, :] = (240, 10, 10)
    frame[:, 560:, :] = (240, 10, 10)

    res_nearest = compare_model_input_paths(frame, 224, 224, resize_method="nearest")
    assert res_nearest.stats["bridge_resize_method"] == "nearest"
    assert res_nearest.stats["runner_resize_method"] == "av_reformat_default"
    assert res_nearest.stats["runner_input_mode"] == "rgb24_array_proxy"
    assert res_nearest.stats["max_abs_diff"] >= 180

    # Native YUV420P av.VideoFrame exercises direct PyAV reformat without RGB array proxy
    yuv_frame = av.VideoFrame.from_ndarray(frame, format="rgb24").reformat(format="yuv420p")
    res_native = compare_model_input_paths(yuv_frame, 224, 224, resize_method="bilinear")
    assert res_native.stats["runner_input_mode"] == "native_av_video_frame"
    assert res_native.stats["aspect_mismatch"] is True
    assert res_native.stats["max_abs_diff"] >= 150

    # Histogram stats must match direct numpy exact stats
    abs_diff = np.abs(res_native.bridge_rgb.astype(np.int16) - res_native.runner_rgb.astype(np.int16)).astype(
        np.float64
    )
    assert res_native.stats["mean_abs_diff"] == pytest.approx(float(np.mean(abs_diff)), abs=1e-5)
    assert res_native.stats["p95_abs_diff"] == pytest.approx(float(np.percentile(abs_diff, 95)), abs=1e-5)
    assert res_native.stats["max_abs_diff"] == int(np.max(abs_diff))
