"""Tests for offline camera-parity comparison (`rebot-real2sim camera-parity`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from rebot_companion.real2sim import (
    CAMERA_PARITY_SCHEMA,
    CameraIntrinsics,
    CameraParityError,
    CaptureBundle,
    CaptureFrame,
    SceneObjectSpec,
    SceneSpec,
    compile_mujoco_scene_pack,
    run_camera_parity,
)
from rebot_companion.real2sim.cli import main as real2sim_main


def _make_lookat_c2w(eye: list[float], target: list[float]) -> list[list[float]]:
    """Build an OpenCV-convention (+X right, +Y down, +Z forward) 4x4 T_cam_to_world."""
    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    z_axis = tgt_v - eye_v
    z_axis = z_axis / np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(z_axis, world_up)
    if np.linalg.norm(x_axis) < 1e-6:
        world_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_axis = np.cross(z_axis, world_up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = x_axis
    mat[:3, 1] = y_axis
    mat[:3, 2] = z_axis
    mat[:3, 3] = eye_v
    return mat.tolist()


def _build_synthetic_scene_and_bundle(
    tmp_path: Path,
    *,
    width: int = 640,
    height: int = 480,
    fx: float = 520.0,
    fy: float = 525.0,
    cx: float = 315.0,
    cy: float = 244.0,
    dist: list[float] | None = None,
    perturbations: list[tuple[float, float]] | None = None,
    table_z: float = 0.02,
) -> tuple[Path, Path, Path, list[dict]]:
    markers = [
        ("m_red", [0.22, -0.05, table_z], [0.95, 0.1, 0.1, 1.0], (242, 26, 26)),
        ("m_green", [0.28, -0.04, table_z], [0.1, 0.92, 0.1, 1.0], (26, 235, 26)),
        ("m_blue", [0.22, 0.06, table_z], [0.1, 0.2, 0.95, 1.0], (26, 51, 242)),
        ("m_yellow", [0.29, 0.05, table_z], [0.95, 0.9, 0.1, 1.0], (242, 230, 26)),
    ]
    objects = [
        SceneObjectSpec(
            id=name,
            kind="box",
            size_m=[0.014, 0.014, 0.004],
            pose=[xyz[0], xyz[1], xyz[2], 0.0, 0.0, 0.0],
            pose_anchor="bottom",
            fixed=True,
            rgba=rgba,
        )
        for name, xyz, rgba, _rgb in markers
    ]
    spec = SceneSpec(id="parity_test_scene", table_z=table_z, objects=objects)
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack")

    t_c2w = _make_lookat_c2w([0.08, -0.04, table_z + 0.45], [0.25, 0.0, table_z + 0.002])
    t_w2c = np.linalg.inv(np.asarray(t_c2w, dtype=np.float64))
    intr = CameraIntrinsics(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy, dist=dist or [])
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_arr = np.asarray(dist, dtype=np.float64) if dist else np.zeros(5, dtype=np.float64)

    real_img = np.full((height, width, 3), 205, dtype=np.uint8)
    landmarks: list[dict] = []
    perts = perturbations if perturbations is not None else [(0.0, 0.0)] * len(markers)
    for (name, xyz, _rgba, rgb_u8), (du, dv) in zip(markers, perts):
        world_pt = [xyz[0], xyz[1], xyz[2] + 0.002]
        p_c = (t_w2c @ np.array([world_pt[0], world_pt[1], world_pt[2], 1.0], dtype=np.float64))[:3]
        proj, _ = cv2.projectPoints(
            p_c.reshape(1, 1, 3),
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            k_mat,
            dist_arr,
        )
        u_exact = float(proj[0, 0, 0])
        v_exact = float(proj[0, 0, 1])
        u_obs = u_exact + float(du)
        v_obs = v_exact + float(dv)
        cv2.circle(real_img, (int(round(u_obs)), int(round(v_obs))), 6, rgb_u8, -1)
        landmarks.append(
            {
                "name": name,
                "frame_id": "f0",
                "world_xyz": world_pt,
                "real_uv": [u_obs, v_obs],
                "_rgb_u8": rgb_u8,
            }
        )

    bundle_dir = tmp_path / "bundle"
    (bundle_dir / "frames").mkdir(parents=True)
    Image.fromarray(real_img).save(bundle_dir / "frames" / "f0.png")
    bundle = CaptureBundle(
        table_z=table_z,
        camera_intrinsics=intr,
        frames=[
            CaptureFrame(
                id="f0",
                image_path="frames/f0.png",
                t_cam_to_world=t_c2w,
                pose_valid=True,
            )
        ],
    )
    bundle_path = bundle.save_json(bundle_dir / "capture_bundle.json")

    public_landmarks = [
        {k: v for k, v in lm.items() if not k.startswith("_")}
        for lm in landmarks
    ]
    lm_path = tmp_path / "landmarks.json"
    lm_path.write_text(json.dumps({"landmarks": public_landmarks}, indent=2), encoding="utf-8")
    return pack_dir, bundle_path, lm_path, landmarks


def test_camera_parity_known_geometry_rms_p95_and_outputs(tmp_path: Path):
    perts = [(0.0, 0.0), (3.0, 0.0), (0.0, 4.0), (3.0, 4.0)]
    expected_errs = [0.0, 3.0, 4.0, 5.0]
    expected_rms = math.sqrt(sum(e * e for e in expected_errs) / len(expected_errs))
    expected_p95 = float(np.percentile(expected_errs, 95))

    pack_dir, bundle_path, lm_path, markers = _build_synthetic_scene_and_bundle(
        tmp_path,
        perturbations=perts,
    )
    out_dir = tmp_path / "out"
    report = run_camera_parity(
        pack_dir,
        bundle_path,
        out_dir,
        landmarks=lm_path,
        allowed_roots=[tmp_path],
    )

    assert report["schema"] == CAMERA_PARITY_SCHEMA == 1
    assert report["ok"] is True
    assert report["frame_count"] == 1
    assert report["landmarks"]["count"] == 4
    assert report["landmarks"]["rms_px"] == pytest.approx(expected_rms, abs=1e-4)
    assert report["landmarks"]["p95_px"] == pytest.approx(expected_p95, abs=1e-4)
    assert report["landmarks"]["max_px"] == pytest.approx(5.0, abs=1e-4)

    # Crop/resize metadata matches center-crop 640x480 -> 480x480 -> 224x224
    crop_meta = report["crop_resize"]["frames"][0]
    assert crop_meta["source_width"] == 640
    assert crop_meta["source_height"] == 480
    assert crop_meta["target_width"] == 224
    assert crop_meta["target_height"] == 224
    assert crop_meta["aspect_mismatch"] is True
    assert crop_meta["source_bridge_crop"] == {
        "x0": 80,
        "y0": 0,
        "width": 480,
        "height": 480,
        "aspect_cropped": True,
    }

    # Verify saved report JSON and comparison PNG shapes
    saved_report = json.loads((out_dir / "camera_parity_report.json").read_text(encoding="utf-8"))
    assert saved_report == report

    imgs = report["frames"][0]["images"]
    raw_sim = np.asarray(Image.open(imgs["raw_sim_path"]).convert("RGB"))
    raw_compare = np.asarray(Image.open(imgs["raw_compare_path"]).convert("RGB"))
    model_sim = np.asarray(Image.open(imgs["model_sim_path"]).convert("RGB"))
    model_compare = np.asarray(Image.open(imgs["model_compare_path"]).convert("RGB"))
    assert raw_sim.shape == (480, 640, 3)
    assert raw_compare.shape == (480, 640 * 3, 3)
    assert model_sim.shape == (224, 224, 3)
    assert model_compare.shape == (224, 224 * 3, 3)
    assert report["crop_resize"]["bridge_resize_method"] == "bilinear"
    assert report["crop_resize"]["runner_resize_method"] == "av_reformat_default"
    assert Path(report["run_dir"]).parent == out_dir.resolve()
    assert Path(imgs["raw_sim_path"]).parent == Path(report["run_dir"])

    # Rendered MuJoCo colored markers align with projected sim_virtual_uv within 2 px
    for lm_entry, marker_info in zip(report["landmarks"]["per_landmark"], markers):
        target_rgb = np.array(marker_info["_rgb_u8"], dtype=np.int16)
        dist_img = np.linalg.norm(raw_sim.astype(np.int16) - target_rgb, axis=2)
        ys, xs = np.where(dist_img < 80)
        assert len(xs) > 0, f"Marker {lm_entry['name']} not visible in raw sim render"
        rendered_uv = np.array([float(xs.mean()), float(ys.mean())])
        projected_uv = np.array(lm_entry["sim_virtual_uv"], dtype=np.float64)
        assert float(np.linalg.norm(rendered_uv - projected_uv)) < 2.0


def test_camera_parity_with_distortion_and_embedded_landmarks(tmp_path: Path):
    pack_dir, bundle_path, lm_path, _markers = _build_synthetic_scene_and_bundle(
        tmp_path,
        dist=[-0.12, 0.04, 0.001, -0.001, 0.0],
        perturbations=[(0.5, 0.0), (0.0, 0.5), (-0.5, 0.0), (0.0, -0.5)],
    )
    # Embed landmarks inside capture_bundle.json directly
    raw_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    raw_bundle["landmarks"] = json.loads(lm_path.read_text(encoding="utf-8"))["landmarks"]
    bundle_path.write_text(json.dumps(raw_bundle, indent=2), encoding="utf-8")

    out_dir = tmp_path / "out_dist"
    report = run_camera_parity(pack_dir, bundle_path, out_dir, allowed_roots=[tmp_path])
    assert report["schema"] == 1
    assert report["landmarks"]["rms_px"] == pytest.approx(0.5, abs=1e-4)
    assert report["landmarks"]["virtual_rms_px"] < 1.0


def test_camera_parity_cli_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    pack_dir, bundle_path, lm_path, _markers = _build_synthetic_scene_and_bundle(tmp_path)
    out_dir = tmp_path / "cli_out"
    rc = real2sim_main(
        [
            "camera-parity",
            str(pack_dir),
            "--compare-bundle",
            str(bundle_path),
            "--output",
            str(out_dir),
            "--landmarks",
            str(lm_path),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == 1
    assert payload["landmarks"]["rms_px"] < 1e-4
    assert (out_dir / "camera_parity_report.json").is_file()


def test_camera_parity_refuses_invalid_pose(tmp_path: Path):
    pack_dir, bundle_path, lm_path, _markers = _build_synthetic_scene_and_bundle(tmp_path)
    raw = json.loads(bundle_path.read_text(encoding="utf-8"))

    # Case 1: pose_valid=False
    bad1 = json.loads(json.dumps(raw))
    bad1["frames"][0]["pose_valid"] = False
    p1 = tmp_path / "bundle_pose_invalid.json"
    p1.write_text(json.dumps(bad1), encoding="utf-8")
    out1 = tmp_path / "out1"
    with pytest.raises(CameraParityError, match="invalid pose"):
        run_camera_parity(pack_dir, p1, out1, landmarks=lm_path, bundle_dir=bundle_path.parent)
    assert not (out1 / "camera_parity_report.json").exists()

    # Case 2: missing t_cam_to_world
    bad2 = json.loads(json.dumps(raw))
    bad2["frames"][0]["t_cam_to_world"] = None
    p2 = tmp_path / "bundle_pose_missing.json"
    p2.write_text(json.dumps(bad2), encoding="utf-8")
    with pytest.raises(CameraParityError, match="invalid pose"):
        run_camera_parity(pack_dir, p2, tmp_path / "out2", landmarks=lm_path, bundle_dir=bundle_path.parent)

    # Case 3: non-orthonormal SE(3) matrix
    bad3 = json.loads(json.dumps(raw))
    bad3["frames"][0]["t_cam_to_world"][0][0] = 5.0
    p3 = tmp_path / "bundle_pose_nonse3.json"
    p3.write_text(json.dumps(bad3), encoding="utf-8")
    with pytest.raises(CameraParityError, match="invalid pose"):
        run_camera_parity(pack_dir, p3, tmp_path / "out3", landmarks=lm_path, bundle_dir=bundle_path.parent)

    # Case 4: landmark behind camera
    behind_lm = [{"name": "behind", "frame_id": "f0", "world_xyz": [0.08, -0.04, 2.0], "real_uv": [320.0, 240.0]}]
    with pytest.raises(CameraParityError, match="behind camera"):
        run_camera_parity(pack_dir, bundle_path, tmp_path / "out4", landmarks=behind_lm)


def test_camera_parity_refuses_mismatched_intrinsics(tmp_path: Path):
    pack_dir, bundle_path, lm_path, _markers = _build_synthetic_scene_and_bundle(tmp_path)
    raw = json.loads(bundle_path.read_text(encoding="utf-8"))

    # Case 1: image size != intrinsics size
    bad1 = json.loads(json.dumps(raw))
    bad1["camera_intrinsics"]["width"] = 1280
    bad1["camera_intrinsics"]["height"] = 720
    p1 = tmp_path / "bundle_intr_dim.json"
    p1.write_text(json.dumps(bad1), encoding="utf-8")
    with pytest.raises(CameraParityError, match="mismatched intrinsics"):
        run_camera_parity(pack_dir, p1, tmp_path / "out_i1", landmarks=lm_path, bundle_dir=bundle_path.parent)

    # Case 2: frame intrinsics disagree with bundle intrinsics
    bad2 = json.loads(json.dumps(raw))
    bad2["frames"][0]["intrinsics"] = dict(bad2["camera_intrinsics"], fx=600.0)
    p2 = tmp_path / "bundle_intr_conflict.json"
    p2.write_text(json.dumps(bad2), encoding="utf-8")
    with pytest.raises(CameraParityError, match="mismatched intrinsics"):
        run_camera_parity(pack_dir, p2, tmp_path / "out_i2", landmarks=lm_path, bundle_dir=bundle_path.parent)

    # Case 3: missing intrinsics completely
    bad3 = json.loads(json.dumps(raw))
    bad3.pop("camera_intrinsics", None)
    bad3["frames"][0]["intrinsics"] = None
    p3 = tmp_path / "bundle_intr_missing.json"
    p3.write_text(json.dumps(bad3), encoding="utf-8")
    with pytest.raises(CameraParityError, match="mismatched intrinsics"):
        run_camera_parity(pack_dir, p3, tmp_path / "out_i3", landmarks=lm_path, bundle_dir=bundle_path.parent)

    # Case 4: expected_intrinsics disagrees with bundle
    wrong_exp = CameraIntrinsics(width=640, height=480, fx=500.0, fy=525.0, cx=315.0, cy=244.0)
    with pytest.raises(CameraParityError, match="mismatched intrinsics"):
        run_camera_parity(
            pack_dir,
            bundle_path,
            tmp_path / "out_i4",
            landmarks=lm_path,
            expected_intrinsics=wrong_exp,
        )


def test_camera_parity_refuses_missing_landmarks(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    pack_dir, bundle_path, _lm_path, _markers = _build_synthetic_scene_and_bundle(tmp_path)

    # Omitted landmarks
    with pytest.raises(CameraParityError, match="missing landmarks"):
        run_camera_parity(pack_dir, bundle_path, tmp_path / "out_lm1")

    # Empty landmarks list
    with pytest.raises(CameraParityError, match="missing landmarks"):
        run_camera_parity(pack_dir, bundle_path, tmp_path / "out_lm2", landmarks=[])

    # CLI returns non-zero exit code 2 with clear message
    rc = real2sim_main(
        ["camera-parity", str(pack_dir), "--compare-bundle", str(bundle_path), "--output", str(tmp_path / "out_lm3")]
    )
    assert rc == 2
    assert "missing landmarks" in capsys.readouterr().err


def test_camera_parity_downscaled_highres_alignment(tmp_path: Path):
    pack_dir, bundle_path, lm_path, markers = _build_synthetic_scene_and_bundle(
        tmp_path,
        width=1280,
        height=720,
        fx=900.0,
        fy=910.0,
        cx=632.0,
        cy=366.0,
    )
    out_dir = tmp_path / "out_hd"
    report = run_camera_parity(
        pack_dir,
        bundle_path,
        out_dir,
        landmarks=lm_path,
        max_render_width=640,
        allowed_roots=[tmp_path],
    )
    assert report["frames"][0]["render_width"] == 640
    assert report["frames"][0]["render_height"] == 360
    raw_real = np.asarray(Image.open(report["frames"][0]["images"]["raw_real_path"]).convert("RGB"))
    raw_sim = np.asarray(Image.open(report["frames"][0]["images"]["raw_sim_path"]).convert("RGB"))
    for lm_entry, marker_info in zip(report["landmarks"]["per_landmark"], markers):
        target_rgb = np.array(marker_info["_rgb_u8"], dtype=np.int16)
        ys_r, xs_r = np.where(np.linalg.norm(raw_real.astype(np.int16) - target_rgb, axis=2) < 70)
        ys_s, xs_s = np.where(np.linalg.norm(raw_sim.astype(np.int16) - target_rgb, axis=2) < 80)
        assert len(xs_r) > 0 and len(xs_s) > 0
        uv_r = np.array([float(xs_r.mean()), float(ys_r.mean())])
        uv_s = np.array([float(xs_s.mean()), float(ys_s.mean())])
        uv_th = np.array(lm_entry["sim_virtual_uv"], dtype=np.float64)
        assert float(np.linalg.norm(uv_r - uv_th)) < 2.0
        assert float(np.linalg.norm(uv_s - uv_th)) < 2.0


def test_camera_parity_staging_safety_and_resource_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    pack_dir, bundle_path, lm_path, _markers = _build_synthetic_scene_and_bundle(tmp_path)
    out_dir = tmp_path / "out_safe"
    out_dir.mkdir()

    first_report = run_camera_parity(pack_dir, bundle_path, out_dir, landmarks=lm_path, allowed_roots=[tmp_path])
    first_run_dir = Path(first_report["run_dir"])
    assert first_run_dir.is_dir()

    # Mid-write failure after staging has created files must clean up failed run_dir & preserve prior report
    orig_save = Image.Image.save
    save_calls = {"n": 0}

    def _flaky_save(self, fp, *args, **kwargs):
        save_calls["n"] += 1
        if save_calls["n"] == 3:
            raise OSError("simulated disk full during PNG write")
        return orig_save(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", _flaky_save)
    with pytest.raises(OSError, match="simulated disk full"):
        run_camera_parity(pack_dir, bundle_path, out_dir, landmarks=lm_path, allowed_roots=[tmp_path])
    monkeypatch.undo()
    assert json.loads((out_dir / "camera_parity_report.json").read_text(encoding="utf-8")) == first_report
    assert first_run_dir.is_dir()
    assert [p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith("run_")] == [first_run_dir]

    # Report path symlink and hardlink to an input file are both refused
    victim = tmp_path / "victim.txt"
    victim.write_text("do-not-touch", encoding="utf-8")
    out_sym = tmp_path / "out_sym"
    out_sym.mkdir()
    (out_sym / "camera_parity_report.json").symlink_to(victim)
    with pytest.raises(CameraParityError, match="symlink"):
        run_camera_parity(pack_dir, bundle_path, out_sym, landmarks=lm_path, allowed_roots=[tmp_path])
    assert victim.read_text(encoding="utf-8") == "do-not-touch"

    out_hard = tmp_path / "out_hard"
    out_hard.mkdir()
    (out_hard / "camera_parity_report.json").hardlink_to(lm_path)
    with pytest.raises(CameraParityError, match="collides with an input"):
        run_camera_parity(pack_dir, bundle_path, out_hard, landmarks=lm_path, allowed_roots=[tmp_path])

    # Non-file report path (directory named camera_parity_report.json) refused cleanly
    out_dir_bad = tmp_path / "out_dir_bad"
    (out_dir_bad / "camera_parity_report.json").mkdir(parents=True)
    with pytest.raises(CameraParityError, match="not a regular file"):
        run_camera_parity(pack_dir, bundle_path, out_dir_bad, landmarks=lm_path, allowed_roots=[tmp_path])

    # Unbounded model-input allocation refused before allocation
    with pytest.raises(CameraParityError, match="pixel limit"):
        run_camera_parity(
            pack_dir,
            bundle_path,
            tmp_path / "out_huge",
            landmarks=lm_path,
            image_size=(50000, 50000),
            allowed_roots=[tmp_path],
        )

    # Overflow / NaN landmark projection refused instead of emitting invalid JSON
    from rebot_companion.real2sim.camera_parity_landmarks import evaluate_frame_landmarks

    id_frame = CaptureFrame(id="f0", image_path="frames/f0.png", t_cam_to_world=np.eye(4).tolist(), pose_valid=True)
    id_intr = CameraIntrinsics(width=640, height=480, fx=520.0, fy=520.0, cx=320.0, cy=240.0)
    k_v = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    with pytest.raises(CameraParityError, match="non-finite|overflow"):
        evaluate_frame_landmarks(
            frame=id_frame,
            intr=id_intr,
            landmarks=[{"name": "huge", "frame_id": "f0", "world_xyz": [1e154, 0.0, 1.0], "real_uv": [320.0, 240.0]}],
            k_virt=k_v,
            w_r=640,
            h_r=480,
            target_h=224,
            target_w=224,
        )

    # preprocess_path outside allowed_roots is rejected
    outside = tmp_path / "outside"
    inside = tmp_path / "inside"
    outside.mkdir()
    inside.mkdir()
    lm_inside = inside / "landmarks.json"
    lm_inside.write_text(lm_path.read_text(encoding="utf-8"), encoding="utf-8")
    prep_out = outside / "preprocess.json"
    prep_out.write_text(json.dumps({"height": 224, "width": 224}), encoding="utf-8")
    with pytest.raises(ValueError, match="outside allowed_roots"):
        run_camera_parity(
            pack_dir,
            bundle_path,
            inside / "out",
            landmarks=lm_inside,
            preprocess_path=prep_out,
            allowed_roots=[pack_dir, bundle_path.parent, inside],
        )

    # Case-insensitive frame IDs ('f0' and 'F0') get distinct indexed PNG filenames
    raw_b = json.loads(bundle_path.read_text(encoding="utf-8"))
    f_upper = dict(raw_b["frames"][0], id="F0")
    raw_b["frames"].append(f_upper)
    dual_bundle = tmp_path / "dual_bundle.json"
    dual_bundle.write_text(json.dumps(raw_b), encoding="utf-8")
    lm_base = json.loads(lm_path.read_text(encoding="utf-8"))["landmarks"]
    dual_lms = lm_base + [dict(lm, frame_id="F0") for lm in lm_base]
    dual_rep = run_camera_parity(
        pack_dir,
        dual_bundle,
        tmp_path / "out_dual",
        landmarks=dual_lms,
        bundle_dir=bundle_path.parent,
        allowed_roots=[tmp_path],
    )
    p0 = Path(dual_rep["frames"][0]["images"]["raw_real_path"]).name.lower()
    p1 = Path(dual_rep["frames"][1]["images"]["raw_real_path"]).name.lower()
    assert p0 != p1

    # Conflicting landmark name/id and frames-key frame_id are refused
    with pytest.raises(CameraParityError, match="conflicting"):
        run_camera_parity(
            pack_dir,
            bundle_path,
            tmp_path / "out_conf1",
            landmarks=[{"name": "a", "id": "b", "frame_id": "f0", "world_xyz": [0.2, 0.0, 0.0], "real_uv": [10, 10]}],
            allowed_roots=[tmp_path],
        )
    with pytest.raises(CameraParityError, match="conflicting frame_id"):
        run_camera_parity(
            pack_dir,
            bundle_path,
            tmp_path / "out_conf2",
            landmarks={
                "frames": {
                    "f0": [{"name": "a", "frame_id": "f1", "world_xyz": [0.2, 0.0, 0.0], "real_uv": [10, 10]}]
                }
            },
            allowed_roots=[tmp_path],
        )
