"""Unit, integration, physics verification, and isolation tests for ``rebot_companion.real2sim``."""

from __future__ import annotations

import ast
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import trimesh

from rebot_companion.real2sim.adapters.rebot_scene import validate_rebot_scene_pack
from rebot_companion.real2sim.compile_mujoco import compile_mujoco_scene_pack
from rebot_companion.real2sim.scan2sim import scan_to_sim_asset
from rebot_companion.real2sim.spec import (
    AssetMeta,
    CameraIntrinsics,
    CaptureBundle,
    CaptureFrame,
    CompositePartSpec,
    RobotMountSpec,
    SceneObjectSpec,
    SceneRobotSpec,
    SceneSpec,
    _resolve_within,
    _validate_rel_path_str,
    capture_bundle_to_scene_spec,
    validate_id,
    validate_se3_matrix,
)
from rebot_companion.real2sim.verify import verify_scene_pack


def _make_l_shaped_mm_mesh() -> trimesh.Trimesh:
    """Create a watertight non-convex L-shaped mesh in millimetres (~100 x 80 x 40 mm)."""
    a = trimesh.creation.box(extents=[100.0, 40.0, 40.0])
    a.apply_translation([0.0, -20.0, 20.0])
    b = trimesh.creation.box(extents=[40.0, 40.0, 40.0])
    b.apply_translation([-30.0, 20.0, 20.0])
    return trimesh.util.concatenate([a, b])


# ---- spec.py tests -----------------------------------------------------------------


def test_validate_id_accepts_valid_and_rejects_invalid():
    assert validate_id("toy_bunny-01") == "toy_bunny-01"
    assert validate_id("  a  ") == "a"
    for bad in ("", "   ", "-leading", "_leading", "has space", "bad/slash", "a" * 65, 123, None):
        with pytest.raises(ValueError):
            validate_id(bad)


def test_path_traversal_rejected(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    assert _resolve_within(root, "sub/file.obj") == (root / "sub/file.obj").resolve()

    for bad in ("../escape.obj", "sub/../../escape.obj", "/etc/passwd", "", "bad\x00name"):
        with pytest.raises(ValueError):
            _resolve_within(root, bad)
        with pytest.raises(ValueError):
            _validate_rel_path_str(bad)

    with pytest.raises(ValueError):
        AssetMeta(id="bad_vis", visual_mesh="../escape.obj")
    with pytest.raises(ValueError):
        AssetMeta(id="bad_col", collision_meshes=["collision/hull_00.obj", "../../etc/passwd"])


def test_scene_object_bin_wall_thickness_validation():
    ok_bin = SceneObjectSpec(id="bin_ok", kind="bin", size_m=[0.20, 0.14, 0.08], wall_thickness_m=0.01)
    assert ok_bin.wall_thickness_m == pytest.approx(0.01)

    for bad_wall in (0.0, -0.005, 0.07, 0.09, 0.10):
        with pytest.raises(ValueError):
            SceneObjectSpec(id="bin_bad", kind="bin", size_m=[0.20, 0.14, 0.08], wall_thickness_m=bad_wall)

    # Height shorter than or equal to wall_thickness_m must also fail
    with pytest.raises(ValueError):
        SceneObjectSpec(id="bin_shallow", kind="bin", size_m=[0.20, 0.20, 0.02], wall_thickness_m=0.02)


def test_capture_bundle_to_scene_spec_from_multiview_payload(tmp_path: Path):
    # Prepare an asset library with one matching asset
    mesh_path = tmp_path / "banana_mm.stl"
    trimesh.creation.box(extents=[160.0, 40.0, 35.0]).export(mesh_path)
    scan_to_sim_asset(
        mesh_path,
        tmp_path / "assets",
        asset_id="yellow_banana",
        unit="mm",
        semantic_label="banana",
        collision_method="convex_hull",
    )

    # MultiViewResult.to_dict() shaped payload
    payload = {
        "method": "motion_stereo",
        "table_z": 0.02,
        "table_check": {"n_points": 210, "median_abs_mm": 1.4, "p90_abs_mm": 3.9},
        "views": [{"frame_id": 21}, {"frame_id": 22}, {"frame_id": 23}],
        "why": None,
        "objects": [
            {
                "label": "banana",
                "score": 0.92,
                "centroid_m": [0.25, 0.03, 0.04],
                "top_z_m": 0.08,
                "height_m": 0.04,
                "width_m": 0.04,
                "length_m": 0.16,
                "yaw_deg": 30.0,
                "n_points": 143,
                "reproj_rms_px": 0.8,
                "views_used": 3,
            },
            {
                # top_z_m - height_m = 0.01 < table_z (0.02), so z must clamp to table_z
                "label": "cup",
                "score": 0.88,
                "centroid_m": [0.30, -0.10, 0.04],
                "top_z_m": 0.05,
                "height_m": 0.04,
                "width_m": 0.07,
                "length_m": 0.07,
                "yaw_deg": -45.0,
                "n_points": 80,
                "reproj_rms_px": 1.5,
                "views_used": 3,
            },
            {
                # Filtered out: too few points
                "label": "noise_pts",
                "score": 0.5,
                "centroid_m": [0.20, 0.10, 0.03],
                "top_z_m": 0.05,
                "height_m": 0.02,
                "width_m": 0.02,
                "length_m": 0.02,
                "yaw_deg": 0.0,
                "n_points": 10,
                "reproj_rms_px": 0.5,
                "views_used": 2,
            },
            {
                # Filtered out: high reprojection error
                "label": "noise_rms",
                "score": 0.6,
                "centroid_m": [0.20, -0.10, 0.03],
                "top_z_m": 0.05,
                "height_m": 0.02,
                "width_m": 0.02,
                "length_m": 0.02,
                "yaw_deg": 0.0,
                "n_points": 60,
                "reproj_rms_px": 8.2,
                "views_used": 2,
            },
        ],
    }

    bundle = CaptureBundle.from_dict(payload)
    spec = capture_bundle_to_scene_spec(
        bundle,
        scene_id="tabletop_capture",
        asset_library_dir=tmp_path / "assets",
        min_points=20,
        max_reproj_rms_px=5.0,
    )

    assert spec.id == "tabletop_capture"
    assert spec.table_z == pytest.approx(0.02)
    assert [o.id for o in spec.objects] == ["banana", "cup"]

    banana, cup = spec.objects
    assert banana.kind == "asset"
    assert banana.asset_id == "yellow_banana"
    assert banana.pose[0] == pytest.approx(0.25)
    assert banana.pose[1] == pytest.approx(0.03)
    assert banana.pose[2] == pytest.approx(0.08 - 0.04)  # max(0.02, 0.04) = 0.04
    assert banana.pose[5] == pytest.approx(math.radians(30.0))

    assert cup.kind == "box"
    assert cup.asset_id is None
    assert cup.pose[2] == pytest.approx(0.02)  # clamped to table_z
    assert cup.pose[5] == pytest.approx(math.radians(-45.0))
    assert cup.size_m == pytest.approx([0.07, 0.07, 0.04])


def test_camera_intrinsics_validation_and_fovy():
    for dist_len in (0, 4, 5, 8):
        intr = CameraIntrinsics(
            width=1280,
            height=720,
            fx=900.0,
            fy=600.0,
            cx=0.0,
            cy=360.0,
            dist=[0.01 * i for i in range(dist_len)],
        )
        assert intr.cx == 0.0
        assert len(intr.dist) == dist_len
        expected_fovy = math.degrees(2.0 * math.atan(720.0 / (2.0 * 600.0)))
        assert intr.fovy_deg == pytest.approx(expected_fovy)
        assert CameraIntrinsics.from_dict(intr.to_dict()) == intr

    for bad_len in (1, 2, 3, 6, 7, 9):
        with pytest.raises(ValueError, match="dist length"):
            CameraIntrinsics(width=640, height=480, fx=500.0, fy=500.0, cx=320.0, cy=240.0, dist=[0.0] * bad_len)

    with pytest.raises(ValueError, match="fx"):
        CameraIntrinsics(width=640, height=480, fx=0.0, fy=500.0, cx=320.0, cy=240.0)
    with pytest.raises(ValueError, match="cx"):
        CameraIntrinsics(width=640, height=480, fx=500.0, fy=500.0, cx=-0.1, cy=240.0)
    with pytest.raises(ValueError, match="dist"):
        CameraIntrinsics.from_dict(
            {"width": 640, "height": 480, "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "dist": None}
        )
    no_dist = CameraIntrinsics.from_dict(
        {"width": 640, "height": 480, "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0}
    )
    assert no_dist.dist == []


def test_validate_se3_matrix_accepts_noise_and_rejects_invalid():
    import numpy as np

    theta = 0.4
    rot = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    mat = np.eye(4)
    mat[:3, :3] = rot
    mat[:3, 3] = [0.1, -0.2, 0.3]

    # Small numerical noise (< 1e-3) is projected cleanly onto SO(3)
    noisy = mat.copy()
    noisy[0, 0] += 1e-4
    proj = validate_se3_matrix(noisy, "noisy")
    assert np.allclose(proj[:3, :3].T @ proj[:3, :3], np.eye(3), atol=1e-12)
    assert np.linalg.det(proj[:3, :3]) == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(proj[:3, 3], [0.1, -0.2, 0.3])

    # Reflection (det = -1) rejected
    refl = mat.copy()
    refl[:, 0] *= -1.0
    with pytest.raises(ValueError, match="determinant"):
        validate_se3_matrix(refl, "reflection")

    # Scaling rejected
    scaled = mat.copy()
    scaled[:3, :3] *= 1.05
    with pytest.raises(ValueError):
        validate_se3_matrix(scaled, "scaling")

    # Shear rejected
    sheared = np.eye(4)
    sheared[0, 1] = 0.01
    with pytest.raises(ValueError, match="orthogonality"):
        validate_se3_matrix(sheared, "shear")

    # Exact boundary ||R^T R - I||_F >= 1e-3 rejected (strict < 1e-3)
    boundary = np.eye(4)
    boundary[0, 0] = math.nextafter(math.sqrt(1.0 + 1e-3), math.inf)
    with pytest.raises(ValueError, match="orthogonality"):
        validate_se3_matrix(boundary, "boundary")

    # Bad bottom row, non-4x4, non-finite rejected
    bad_row = mat.copy()
    bad_row[3, 3] = 2.0
    with pytest.raises(ValueError, match="bottom row"):
        validate_se3_matrix(bad_row, "bad_row")
    with pytest.raises(ValueError, match="shape"):
        validate_se3_matrix(np.eye(3), "shape3")
    non_finite = mat.copy()
    non_finite[0, 3] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_se3_matrix(non_finite, "nan")


def test_robot_mount_and_scene_robot_spec_single_authority():
    import numpy as np

    # Legacy non-zero base_pose adopts into mount.origin_pose
    legacy_robot = SceneRobotSpec(base_pose=[0.2, -0.1, 0.05, 0.0, 0.0, 0.5])
    assert legacy_robot.mount is not None
    assert legacy_robot.mount.kind == "fixed"
    assert legacy_robot.mount.origin_pose == pytest.approx([0.2, -0.1, 0.05, 0.0, 0.0, 0.5])

    # Rotated linear_rail at two positions
    rail = RobotMountSpec(
        kind="linear_rail",
        origin_pose=[1.0, 2.0, 0.5, 0.0, 0.0, math.pi / 2.0],
        axis=[2.0, 0.0, 0.0],  # unnormalized -> normalized to [1, 0, 0]
        range_m=[-0.2, 0.8],
        initial_pos_m=0.0,
    )
    assert rail.axis == pytest.approx([1.0, 0.0, 0.0])
    t0 = rail.base_to_world_matrix(0.0)
    t4 = rail.base_to_world_matrix(0.4)
    assert np.allclose(t0[:3, 3], [1.0, 2.0, 0.5], atol=1e-9)
    assert np.allclose(t4[:3, 3], [1.0, 2.4, 0.5], atol=1e-9)
    with pytest.raises(ValueError, match="range_m"):
        rail.base_to_world_matrix(1.0)

    # Fixed mount rejects rail_pos_m
    with pytest.raises(ValueError, match="fixed"):
        RobotMountSpec(kind="fixed").base_to_world_matrix(0.1)

    # Tilted base rejected
    with pytest.raises(ValueError, match="world-vertical"):
        RobotMountSpec(origin_pose=[0.0, 0.0, 0.0, 0.01, 0.0, 0.0])
    with pytest.raises(ValueError, match="world-vertical"):
        SceneRobotSpec(base_pose=[0.0, 0.0, 0.0, 0.0, -0.01, 0.0])

    # Conflicting non-default base_pose and mount.origin_pose rejected
    with pytest.raises(ValueError, match="Conflicting"):
        SceneRobotSpec(
            base_pose=[0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            mount=RobotMountSpec(origin_pose=[0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
        )

    # Mount alone populates base_pose
    mounted = SceneRobotSpec(mount=rail)
    assert mounted.base_pose == pytest.approx(rail.origin_pose)

    # Overflow/underflow-safe axis normalization + zero-axis rejection
    huge_axis_rail = RobotMountSpec(kind="linear_rail", axis=[1e200, 0.0, 0.0], range_m=[-0.5, 0.5])
    assert huge_axis_rail.axis == pytest.approx([1.0, 0.0, 0.0])
    tiny_axis_rail = RobotMountSpec(kind="linear_rail", axis=[1e-10, 0.0, 0.0], range_m=[-0.5, 0.5])
    assert tiny_axis_rail.axis == pytest.approx([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-zero"):
        RobotMountSpec(kind="linear_rail", axis=[0.0, 0.0, 0.0], range_m=[-0.5, 0.5])

    # Unify base_pose and mount.origin_pose to validated mount.origin_pose when within 1e-6
    near_mount = RobotMountSpec(origin_pose=[0.2, 0.0, 0.0, 9.95e-5, 0.0, 0.0])
    unified_robot = SceneRobotSpec(
        base_pose=[0.2, 0.0, 0.0, 1.002e-4, 0.0, 0.0],
        mount=near_mount,
    )
    assert unified_robot.base_pose == pytest.approx(near_mount.origin_pose)
    assert abs(unified_robot.base_pose[3]) < 1e-4


def test_capture_bundle_backwards_compat_v1_v2_and_duplicate_frames():
    import numpy as np

    # 1. Raw MultiViewResult.to_dict()
    mv_raw = {
        "method": "motion_stereo",
        "objects": [],
        "table_check": {"n_points": 50},
        "views": [],
        "why": None,
    }
    b_mv = CaptureBundle.from_dict(mv_raw)
    assert b_mv.robot_model == "b601dm"
    assert b_mv.frames == []

    # 2. v1 bundle
    v1_raw = {
        "method": "motion_stereo",
        "objects": [],
        "table_check": {},
        "views": [],
        "why": None,
        "table_z": 0.0,
        "robot_model": "b601dm",
        "scan_pose": "scan",
    }
    b_v1 = CaptureBundle.from_dict(v1_raw)
    assert b_v1.to_dict() == v1_raw

    # 3. v2 bundle with frames, intrinsics, mount, rail_pos_m, table_checks
    intr = CameraIntrinsics(
        width=1280,
        height=720,
        fx=900.0,
        fy=900.0,
        cx=640.0,
        cy=360.0,
        dist=[0.1, -0.2, 0.0, 0.0, 0.05],
    )
    mount = RobotMountSpec(
        kind="linear_rail",
        origin_pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        axis=[0.0, 1.0, 0.0],
        range_m=[0.0, 1.0],
    )
    frame0 = CaptureFrame(
        id="frame_000",
        image_path="frames/frame_000.jpg",
        t_cam_to_world=np.eye(4).tolist(),
        t_base_to_world=mount.base_to_world_matrix(0.4).tolist(),
        rail_pos_m=0.4,
        intrinsics=intr,
        pose_name="view_a",
        joints=[0.0] * 7,
        timestamp_source="device_ts_ms",
    )
    b_v2 = CaptureBundle(
        robot_mount=mount,
        rail_pos_m=0.4,
        camera_intrinsics=intr,
        frames=[frame0],
        table_checks=[{"n_points": 100}],
    )
    roundtrip = CaptureBundle.from_dict(b_v2.to_dict())
    assert roundtrip.to_dict() == b_v2.to_dict()

    spec = capture_bundle_to_scene_spec(roundtrip, scene_id="rail_scene")
    assert spec.robots[0].mount is not None
    assert spec.robots[0].mount.kind == "linear_rail"
    assert spec.robots[0].mount.initial_pos_m == pytest.approx(0.4)

    # 4. Duplicate frame id rejected
    with pytest.raises(ValueError, match="Duplicate frame id"):
        CaptureBundle(frames=[frame0, CaptureFrame(id="frame_000", image_path="frames/dup.jpg")])

    # 5. Strict bool validation for CaptureFrame.pose_valid
    assert CaptureFrame(id="f_false", pose_valid=False).pose_valid is False
    assert CaptureFrame.from_dict({"id": "f_false_dict", "pose_valid": False}).pose_valid is False
    for bad_bool in ("false", 1, 0, None):
        with pytest.raises(ValueError, match="pose_valid"):
            CaptureFrame(id="f_bad", pose_valid=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="pose_valid"):
            CaptureFrame.from_dict({"id": "f_bad_dict", "pose_valid": bad_bool})

    # 6. CaptureBundle rejects rail_pos_m without a linear_rail robot_mount
    with pytest.raises(ValueError, match="linear_rail"):
        CaptureBundle(rail_pos_m=0.2)
    with pytest.raises(ValueError, match="linear_rail"):
        CaptureBundle.from_dict({"rail_pos_m": 0.2})
    with pytest.raises(ValueError, match="linear_rail"):
        CaptureBundle(robot_mount=RobotMountSpec(kind="fixed"), rail_pos_m=0.2)


def test_r3_subtraction3_immutability_raw_types_single_authority_and_frame_cross_validation():
    import numpy as np

    # M-10 & m-02: reject bytes, bytearray, memoryview, str, and complex numbers before list()/np.asarray()
    for bad_seq in (b"1234", bytearray(b"1234"), memoryview(b"1234"), "1234"):
        with pytest.raises(ValueError):
            CameraIntrinsics(width=640, height=480, fx=500.0, fy=500.0, cx=320.0, cy=240.0, dist=bad_seq)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            CameraIntrinsics.from_dict(
                {"width": 640, "height": 480, "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "dist": bad_seq}
            )
    for bad_axis in (b"012", bytearray(b"012"), "012"):
        with pytest.raises(ValueError):
            RobotMountSpec(kind="linear_rail", axis=bad_axis, range_m=[0.0, 1.0])  # type: ignore[arg-type]
    for bad_joints in (b"123", bytearray(b"123"), memoryview(b"123"), "123"):
        with pytest.raises(ValueError):
            CaptureFrame(id="f_bad_j", joints=bad_joints)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            CaptureFrame.from_dict({"id": "f_bad_j", "joints": bad_joints})

    complex_mat = np.eye(4, dtype=np.complex128)
    complex_mat[0, 3] = 0.1 + 1j
    with pytest.raises(ValueError, match="complex"):
        validate_se3_matrix(complex_mat, "complex_mat")
    complex_list = [[1 + 0j, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    with pytest.raises(ValueError, match="complex"):
        validate_se3_matrix(complex_list, "complex_list")

    # Immutable internal tuples: mutating returned lists never mutates internal state; setters validate
    intr = CameraIntrinsics(width=640, height=480, fx=500.0, fy=500.0, cx=320.0, cy=240.0, dist=[0.1, 0.2, 0.0, 0.0])
    intr.dist.append(99.0)
    assert intr.dist == [0.1, 0.2, 0.0, 0.0]
    with pytest.raises(ValueError, match="dist length"):
        intr.dist = [1.0, 2.0]

    rail = RobotMountSpec(kind="linear_rail", origin_pose=[0.1, 0.2, 0.0, 0.0, 0.0, 0.0], range_m=[0.0, 1.0])
    rail.origin_pose[3] = 0.5
    rail.axis[0] = 99.0
    rail.range_m[1] = -5.0
    assert rail.origin_pose == [0.1, 0.2, 0.0, 0.0, 0.0, 0.0]
    assert rail.axis == pytest.approx([0.0, 1.0, 0.0])
    assert rail.range_m == [0.0, 1.0]
    with pytest.raises(ValueError, match="world-vertical"):
        rail.origin_pose = [0.0, 0.0, 0.0, 0.2, 0.0, 0.0]

    frame = CaptureFrame(
        id="f0",
        joints=[0.1, 0.2],
        t_cam_to_world=np.eye(4).tolist(),
        t_base_to_world=np.eye(4).tolist(),
    )
    frame.joints.append(9.9)
    frame.t_cam_to_world[0][3] = 99.0
    frame.t_base_to_world[0][3] = 99.0
    assert frame.joints == [0.1, 0.2]
    assert frame.t_cam_to_world[0][3] == 0.0
    assert frame.t_base_to_world[0][3] == 0.0
    with pytest.raises(ValueError):
        frame.joints = b"123"

    # M-09: SceneRobotSpec.base_pose stays synced with mount.origin_pose
    robot = SceneRobotSpec(mount=rail)
    robot.base_pose[0] = 99.0
    robot.mount.origin_pose[1] = 88.0
    assert robot.base_pose == [0.1, 0.2, 0.0, 0.0, 0.0, 0.0]
    assert robot.mount.origin_pose == [0.1, 0.2, 0.0, 0.0, 0.0, 0.0]
    robot.base_pose = [0.5, 0.6, 0.0, 0.0, 0.0, 0.2]
    assert robot.mount.origin_pose == pytest.approx([0.5, 0.6, 0.0, 0.0, 0.0, 0.2])
    with pytest.raises(ValueError, match="world-vertical"):
        robot.base_pose = [0.0, 0.0, 0.0, 0.5, 0.0, 0.0]

    # M-08: CaptureBundle cross-validates frame rail_pos_m and t_base_to_world against robot_mount / rail_pos_m
    with pytest.raises(ValueError, match="rail_pos_m"):
        CaptureBundle(
            robot_mount=rail,
            rail_pos_m=0.4,
            frames=[CaptureFrame(id="f_oor", rail_pos_m=2.0)],
        )
    with pytest.raises(ValueError, match="conflicts with bundle rail_pos_m"):
        CaptureBundle(
            robot_mount=rail,
            rail_pos_m=0.4,
            frames=[CaptureFrame(id="f_diff", rail_pos_m=0.5)],
        )
    with pytest.raises(ValueError, match="without a linear_rail robot_mount"):
        CaptureBundle(
            robot_mount=RobotMountSpec(kind="fixed"),
            frames=[CaptureFrame(id="f_fixed_rail", rail_pos_m=0.2)],
        )
    wrong_b2w = rail.base_to_world_matrix(0.9).tolist()
    with pytest.raises(ValueError, match="t_base_to_world conflicts"):
        CaptureBundle(
            robot_mount=rail,
            rail_pos_m=0.4,
            frames=[CaptureFrame(id="f_b2w", t_base_to_world=wrong_b2w)],
        )


# ---- scan2sim.py tests -------------------------------------------------------------


def test_scan2sim_mm_auto_scale_pca_inertia_coacd_and_cleanup(tmp_path: Path):
    # 100mm x 60mm x 40mm box rotated by 35 deg around Z so PCA alignment is exercised
    box_mm = trimesh.creation.box(extents=[100.0, 60.0, 40.0])
    rot = trimesh.transformations.rotation_matrix(math.radians(35.0), [0, 0, 1])
    box_mm.apply_transform(rot)
    box_mm.apply_translation([50.0, -30.0, 100.0])
    box_path = tmp_path / "block_mm.ply"
    box_mm.export(box_path)

    assets_root = tmp_path / "assets"
    meta_box = scan_to_sim_asset(
        box_path,
        assets_root,
        asset_id="test_block",
        unit="auto",
        mass_kg=0.2,
        collision_method="convex_hull",
    )

    assert meta_box.unit_in == "mm"
    assert meta_box.scale_applied == pytest.approx(0.001)
    assert meta_box.size_m == pytest.approx([0.10, 0.06, 0.04], abs=1e-4)
    assert meta_box.mass_kg == pytest.approx(0.2)
    assert meta_box.convex_method == "convex_hull"
    assert len(meta_box.collision_meshes) == 1

    # Positive-definite diagonal inertia satisfying triangle inequality
    ix, iy, iz = meta_box.inertia_diag
    assert min(ix, iy, iz) > 0.0
    assert ix + iy >= iz and ix + iz >= iy and iy + iz >= ix

    # Exported visual mesh has min_z == 0 and centered XY
    vis_mesh = trimesh.load(assets_root / "test_block" / meta_box.visual_mesh, force="mesh")
    assert vis_mesh.bounds[0, 2] == pytest.approx(0.0, abs=1e-6)
    assert 0.5 * (vis_mesh.bounds[0, 0] + vis_mesh.bounds[1, 0]) == pytest.approx(0.0, abs=1e-5)
    assert 0.5 * (vis_mesh.bounds[0, 1] + vis_mesh.bounds[1, 1]) == pytest.approx(0.0, abs=1e-5)

    # Non-convex L-shaped mesh with CoACD produces >= 1 (typically > 1) hulls
    l_path = tmp_path / "l_shape.stl"
    _make_l_shaped_mm_mesh().export(l_path)
    meta_coacd = scan_to_sim_asset(
        l_path,
        assets_root,
        asset_id="reused_id",
        unit="mm",
        mass_kg=0.15,
        collision_method="coacd",
    )
    assert meta_coacd.convex_method == "coacd"
    assert len(meta_coacd.collision_meshes) >= 1

    # Add a synthetic stale hull file and re-run with convex_hull (1 hull) -> stale hulls removed
    col_dir = assets_root / "reused_id" / "collision"
    stale_file = col_dir / "hull_99.obj"
    stale_file.write_text("# stale\n", encoding="utf-8")

    meta_rerun = scan_to_sim_asset(
        box_path,
        assets_root,
        asset_id="reused_id",
        unit="auto",
        mass_kg=0.2,
        collision_method="convex_hull",
    )
    assert len(meta_rerun.collision_meshes) == 1
    remaining_hulls = sorted(p.name for p in col_dir.glob("hull_*.obj"))
    assert remaining_hulls == ["hull_00.obj"]
    assert not stale_file.exists()


def test_scan2sim_negative_inputs(tmp_path: Path):
    valid_mesh = tmp_path / "cube.stl"
    trimesh.creation.box(extents=[0.05, 0.05, 0.05]).export(valid_mesh)

    with pytest.raises(FileNotFoundError):
        scan_to_sim_asset(tmp_path / "does_not_exist.ply", tmp_path / "out")

    with pytest.raises(ValueError, match="Unsupported unit"):
        scan_to_sim_asset(valid_mesh, tmp_path / "out", unit="inches")

    for bad_mass in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="mass_kg"):
            scan_to_sim_asset(valid_mesh, tmp_path / "out", mass_kg=bad_mass)

    with pytest.raises(ValueError, match="up_axis"):
        scan_to_sim_asset(valid_mesh, tmp_path / "out", up_axis="w")


def test_asset_meta_backwards_compat_and_mean_rgba_validation():
    legacy = {
        "id": "legacy_part",
        "size_m": [0.1, 0.05, 0.04],
        "mass_kg": 0.2,
    }
    meta = AssetMeta.from_dict(legacy)
    assert meta.up_axis == "z"
    assert meta.material_file is None
    assert meta.texture_file is None
    assert meta.mean_rgba is None

    for bad_rgba in ([1.0, 0.0, 0.0], [1.2, 0.0, 0.0, 1.0], [-0.1, 0.0, 0.0, 1.0], [0.5, 0.5, float("nan"), 1.0]):
        with pytest.raises(ValueError, match="mean_rgba"):
            AssetMeta(id="bad_rgba", mean_rgba=bad_rgba)


def test_scan2sim_up_axis_y_rotates_tall_mesh_to_z(tmp_path: Path):
    tall_y_mesh = trimesh.creation.box(extents=[40.0, 120.0, 30.0])
    mesh_path = tmp_path / "tall_y.ply"
    tall_y_mesh.export(mesh_path)

    assets_root = tmp_path / "assets"
    meta = scan_to_sim_asset(
        mesh_path,
        assets_root,
        asset_id="tall_y",
        unit="mm",
        up_axis="y",
        collision_method="convex_hull",
    )

    assert meta.up_axis == "y"
    assert meta.size_m[2] == pytest.approx(0.12, abs=1e-4)
    assert sorted(meta.size_m[:2]) == pytest.approx([0.03, 0.04], abs=1e-4)

    vis_mesh = trimesh.load(assets_root / "tall_y" / meta.visual_mesh, force="mesh")
    assert vis_mesh.bounds[0, 2] == pytest.approx(0.0, abs=1e-6)
    assert vis_mesh.bounds[1, 2] == pytest.approx(0.12, abs=1e-4)


def test_scan2sim_vertex_colors_recorded_and_applied_in_mujoco(tmp_path: Path):
    import numpy as np

    box = trimesh.creation.box(extents=[50.0, 40.0, 30.0])
    box.visual = trimesh.visual.ColorVisuals(
        mesh=box,
        vertex_colors=np.tile([255, 64, 32, 255], (len(box.vertices), 1)),
    )
    ply_path = tmp_path / "colored_box.ply"
    box.export(ply_path)

    assets_root = tmp_path / "assets"
    meta = scan_to_sim_asset(
        ply_path,
        assets_root,
        asset_id="colored_box",
        unit="mm",
        collision_method="convex_hull",
    )

    assert meta.mean_rgba is not None
    assert meta.mean_rgba == pytest.approx([1.0, 64.0 / 255.0, 32.0 / 255.0, 1.0], abs=1e-3)
    assert meta.material_file is None
    assert meta.texture_file is None
    assert not (assets_root / "colored_box" / "material.mtl").exists()

    loaded_meta = AssetMeta.load_json(assets_root / "colored_box" / "asset.json")
    assert loaded_meta.mean_rgba == pytest.approx(meta.mean_rgba)

    spec = SceneSpec(
        id="color_scene",
        objects=[
            SceneObjectSpec(
                id="default_tinted",
                kind="asset",
                asset_id="colored_box",
                size_m=meta.size_m,
                pose=[0.20, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            SceneObjectSpec(
                id="explicit_override",
                kind="asset",
                asset_id="colored_box",
                size_m=meta.size_m,
                pose=[0.35, 0.0, 0.0, 0.0, 0.0, 0.0],
                rgba=[0.1, 0.2, 0.9, 1.0],
            ),
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack", asset_library_dir=assets_root)
    world_root = ET.fromstring((pack_dir / "world.xml").read_text(encoding="utf-8"))

    vis_default = world_root.find("./worldbody/body[@name='default_tinted']/geom[@name='default_tinted_visual']")
    assert vis_default is not None
    parsed_default_rgba = [float(x) for x in vis_default.attrib["rgba"].split()]
    assert parsed_default_rgba == pytest.approx(meta.mean_rgba, abs=1e-4)

    vis_override = world_root.find("./worldbody/body[@name='explicit_override']/geom[@name='explicit_override_visual']")
    assert vis_override is not None
    parsed_override_rgba = [float(x) for x in vis_override.attrib["rgba"].split()]
    assert parsed_override_rgba == pytest.approx([0.1, 0.2, 0.9, 1.0], abs=1e-4)


def test_scan2sim_textured_mesh_preserves_and_stages_sidecars(tmp_path: Path):
    import numpy as np
    from PIL import Image

    box = trimesh.creation.box(extents=[0.08, 0.06, 0.05])
    uv = np.zeros((len(box.vertices), 2), dtype=np.float64)
    uv[:, 0] = 0.5
    uv[:, 1] = 0.5
    img = Image.new("RGB", (16, 16), (40, 180, 90))
    box.visual = trimesh.visual.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.SimpleMaterial(image=img),
    )
    obj_in = tmp_path / "textured_in.obj"
    box.export(str(obj_in), include_normals=True, include_texture=True)

    assets_root = tmp_path / "assets"
    meta = scan_to_sim_asset(
        obj_in,
        assets_root,
        asset_id="textured_box",
        unit="m",
        collision_method="convex_hull",
    )

    assert meta.material_file is not None
    assert meta.texture_file is not None
    assert meta.mean_rgba is not None
    assert meta.mean_rgba == pytest.approx([40.0 / 255.0, 180.0 / 255.0, 90.0 / 255.0, 1.0], abs=1e-2)
    assert (assets_root / "textured_box" / meta.material_file).is_file()
    assert (assets_root / "textured_box" / meta.texture_file).is_file()

    spec = SceneSpec(
        id="textured_scene",
        objects=[
            SceneObjectSpec(
                id="tex_obj",
                kind="asset",
                asset_id="textured_box",
                size_m=meta.size_m,
                pose=[0.25, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack_tex", asset_library_dir=assets_root)
    assert (pack_dir / "meshes" / meta.material_file).is_file()
    assert (pack_dir / "meshes" / meta.texture_file).is_file()

    # --no-texture equivalent disables sidecar and color extraction
    meta_notex = scan_to_sim_asset(
        obj_in,
        assets_root,
        asset_id="textured_box_notex",
        unit="m",
        collision_method="convex_hull",
        preserve_texture=False,
    )
    assert meta_notex.material_file is None
    assert meta_notex.texture_file is None
    assert meta_notex.mean_rgba is None
    assert not (assets_root / "textured_box_notex" / "material.mtl").exists()


@pytest.mark.parametrize(
    ("up_axis", "extents", "expected_z"),
    [
        ("z", [30.0, 40.0, 120.0], 0.12),
        ("-z", [30.0, 40.0, 120.0], 0.12),
        ("y", [30.0, 120.0, 40.0], 0.12),
        ("-y", [30.0, 120.0, 40.0], 0.12),
        ("x", [120.0, 30.0, 40.0], 0.12),
        ("-x", [120.0, 30.0, 40.0], 0.12),
    ],
)
def test_scan2sim_cli_all_up_axes_and_no_texture(tmp_path: Path, up_axis: str, extents: list[float], expected_z: float):
    import numpy as np

    from rebot_companion.real2sim.cli import main as real2sim_cli_main

    mesh = trimesh.creation.box(extents=extents)
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=np.tile([120, 200, 80, 255], (len(mesh.vertices), 1)),
    )
    ply_path = tmp_path / "box.ply"
    mesh.export(ply_path)

    assets_root = tmp_path / "assets"
    asset_id = f"axis_{up_axis.replace('-', 'neg_')}"
    rc = real2sim_cli_main(
        [
            "scan2sim",
            str(ply_path),
            "--output-root",
            str(assets_root),
            "--id",
            asset_id,
            "--unit",
            "mm",
            "--collision",
            "convex_hull",
            "--up-axis",
            up_axis,
            "--no-texture",
        ]
    )
    assert rc == 0
    meta = AssetMeta.load_json(assets_root / asset_id / "asset.json")
    assert meta.up_axis == up_axis
    assert meta.size_m[2] == pytest.approx(expected_z, abs=1e-4)
    assert meta.mean_rgba is None


# ---- compile_mujoco.py + adapters/rebot_scene.py tests -----------------------------


def test_compile_all_kinds_and_validate_rebot_scene_pack(tmp_path: Path):
    mesh_path = tmp_path / "widget.stl"
    trimesh.creation.box(extents=[50.0, 40.0, 30.0]).export(mesh_path)
    assets_root = tmp_path / "assets"
    scan_to_sim_asset(
        mesh_path,
        assets_root,
        asset_id="widget",
        unit="mm",
        mass_kg=0.1,
        collision_method="convex_hull",
    )

    spec = SceneSpec(
        id="mixed_tabletop",
        name="Mixed Tabletop",
        objects=[
            SceneObjectSpec(id="red_box", kind="box", size_m=[0.05, 0.05, 0.05], pose=[0.20, 0.12, 0.0, 0.0, 0.0, 0.2]),
            SceneObjectSpec(
                id="blue_cyl",
                kind="cylinder",
                size_m=[0.05, 0.05, 0.08],
                pose=[0.20, -0.12, 0.0, 0.0, 0.0, 0.0],
            ),
            SceneObjectSpec(
                id="tray",
                kind="bin",
                size_m=[0.18, 0.14, 0.06],
                wall_thickness_m=0.008,
                pose=[0.35, 0.0, 0.0, 0.0, 0.0, 0.0],
                fixed=True,
            ),
            SceneObjectSpec(
                id="scanned_widget",
                kind="asset",
                asset_id="widget",
                size_m=[0.05, 0.04, 0.03],
                pose=[0.22, 0.0, 0.0, 0.0, 0.0, 0.5],
            ),
        ],
    )

    pack_dir = tmp_path / "pack"
    compile_mujoco_scene_pack(spec, pack_dir, asset_library_dir=assets_root)

    assert (pack_dir / "world.xml").is_file()
    assert (pack_dir / "scene.json").is_file()
    assert (pack_dir / "scene_spec.json").is_file()
    assert (pack_dir / "meshes" / "widget_visual.obj").is_file()
    assert (pack_dir / "meshes" / "widget_hull_00.obj").is_file()

    manifest = validate_rebot_scene_pack(pack_dir)
    assert manifest.id == "mixed_tabletop"
    assert len(manifest.objects) == 4
    assert {o["name"] for o in manifest.objects} == {"red_box", "blue_cyl", "tray", "scanned_widget"}

    world_root = ET.fromstring((pack_dir / "world.xml").read_text(encoding="utf-8"))
    body_names = {b.attrib["name"] for b in world_root.findall("./worldbody/body")}
    assert body_names == {"red_box", "blue_cyl", "tray", "scanned_widget"}

    scene_json = json.loads((pack_dir / "scene.json").read_text(encoding="utf-8"))
    assert scene_json["world_xml"] == "world.xml"

    # Negative: missing asset_library_dir when scene contains kind="asset"
    asset_only = SceneSpec(
        id="needs_lib",
        objects=[SceneObjectSpec(id="w", kind="asset", asset_id="widget")],
    )
    with pytest.raises(ValueError, match="asset_library_dir"):
        compile_mujoco_scene_pack(asset_only, tmp_path / "fail_no_lib", asset_library_dir=None)

    # Negative: missing asset inside existing asset_library_dir
    empty_lib = tmp_path / "empty_assets"
    empty_lib.mkdir()
    with pytest.raises(FileNotFoundError):
        compile_mujoco_scene_pack(asset_only, tmp_path / "fail_missing_asset", asset_library_dir=empty_lib)


def test_compose_mjcf_fallback_preserves_scene_assets_and_default_hull_budget(tmp_path: Path):
    from rebot_companion.scenes.bundle_export import compose_mjcf_fallback

    # Build a multi-cavity comb mesh in mm so CoACD generates multiple hulls up to the default budget
    bars = [trimesh.creation.box(extents=[120.0, 20.0, 15.0])]
    bars[0].apply_translation([0.0, -25.0, 7.5])
    for idx in range(5):
        tooth = trimesh.creation.box(extents=[14.0, 40.0, 15.0])
        tooth.apply_translation([-48.0 + idx * 24.0, 5.0, 7.5])
        bars.append(tooth)
    comb_path = tmp_path / "comb.stl"
    trimesh.util.concatenate(bars).export(comb_path)

    assets_root = tmp_path / "assets"
    meta = scan_to_sim_asset(
        comb_path,
        assets_root,
        asset_id="comb",
        unit="mm",
        mass_kg=0.1,
    )
    assert len(meta.collision_meshes) <= 8
    total_meshes = 1 + len(meta.collision_meshes)
    assert total_meshes <= 9

    spec = SceneSpec(
        id="comb_scene",
        objects=[
            SceneObjectSpec(
                id="comb_obj",
                kind="asset",
                asset_id="comb",
                size_m=meta.size_m,
                pose=[0.25, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack", asset_library_dir=assets_root)
    scene_world_xml = (pack_dir / "world.xml").read_text(encoding="utf-8")

    base_xml = (
        '<mujoco model="test_robot">'
        "<asset><material name=\"table_mat\" rgba=\"0.3 0.3 0.3 1\"/></asset>"
        "<worldbody>"
        '<body name="cube" pos="0.3 0 0.02"><geom name="cube" type="box" size="0.02 0.02 0.02"/></body>'
        "</worldbody>"
        "</mujoco>"
    )
    composed = compose_mjcf_fallback(base_xml, scene_world_xml=scene_world_xml)
    comp_root = ET.fromstring(composed)

    assert comp_root.find("./worldbody/body[@name='cube']") is None
    assert comp_root.find("./worldbody/body[@name='comb_obj']") is not None
    mesh_names = {m.attrib["name"] for m in comp_root.findall("./asset/mesh")}
    assert "comb_visual" in mesh_names
    for idx in range(len(meta.collision_meshes)):
        assert f"comb_hull_{idx:02d}" in mesh_names
    assert len(mesh_names) == total_meshes
    assert comp_root.find("./asset/material[@name='table_mat']") is not None

    # Also works when base_xml has no <asset> tag
    base_no_asset = '<mujoco model="bare"><worldbody><body name="cube"/></worldbody></mujoco>'
    comp_no_asset = ET.fromstring(compose_mjcf_fallback(base_no_asset, scene_world_xml=scene_world_xml))
    assert len(comp_no_asset.findall("./asset/mesh")) == total_meshes


# ---- verify.py tests ---------------------------------------------------------------


def test_verify_positive_settles_cleanly(tmp_path: Path):
    mesh_path = tmp_path / "block.stl"
    trimesh.creation.box(extents=[60.0, 40.0, 30.0]).export(mesh_path)
    assets_root = tmp_path / "assets"
    scan_to_sim_asset(
        mesh_path,
        assets_root,
        asset_id="block",
        unit="mm",
        mass_kg=0.12,
        collision_method="convex_hull",
    )

    spec = SceneSpec(
        id="settle_ok",
        objects=[
            SceneObjectSpec(id="small_box", kind="box", size_m=[0.04, 0.04, 0.04], pose=[0.20, 0.10, 0.0, 0, 0, 0]),
            SceneObjectSpec(
                id="small_bin",
                kind="bin",
                size_m=[0.16, 0.14, 0.05],
                wall_thickness_m=0.008,
                pose=[0.32, -0.10, 0.0, 0, 0, 0],
            ),
            SceneObjectSpec(
                id="scanned_block",
                kind="asset",
                asset_id="block",
                size_m=[0.06, 0.04, 0.03],
                pose=[0.20, -0.10, 0.0, 0, 0, 0.3],
            ),
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack_ok", asset_library_dir=assets_root)
    report = verify_scene_pack(pack_dir, duration_s=1.0, table_z=0.0)

    assert report.ok is True, f"Unexpected verify issues: {report.issues}"
    assert report.issues == []
    assert report.sim_time_s >= 1.0
    assert len(report.bodies) == 3
    for body in report.bodies:
        assert body.ok is True
        assert body.has_nan is False
        assert all(math.isfinite(v) for v in body.final_pos)
        assert body.displacement_m < 0.05
        assert body.min_z_m >= -0.05


def test_verify_negative_body_below_table(tmp_path: Path):
    spec = SceneSpec(
        id="fall_through",
        objects=[
            SceneObjectSpec(
                id="sunken_box",
                kind="box",
                size_m=[0.05, 0.05, 0.05],
                pose=[0.25, 0.0, -0.20, 0.0, 0.0, 0.0],
                pose_anchor="bottom",
            ),
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack_sunken")
    report = verify_scene_pack(pack_dir, duration_s=0.5, table_z=0.0)

    assert report.ok is False
    assert len(report.bodies) == 1
    assert report.bodies[0].ok is False
    assert report.bodies[0].min_z_m < -0.05
    assert any("below table_z" in issue for issue in report.issues)


# ---- Isolation test ----------------------------------------------------------------


def test_real2sim_core_has_no_rebot_or_scenes_imports():
    real2sim_dir = Path(__file__).resolve().parent.parent / "rebot_companion" / "real2sim"
    py_files = sorted(p for p in real2sim_dir.glob("*.py") if p.is_file())
    assert py_files, "Expected python modules in rebot_companion/real2sim"

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (
                        alias.name == "rebot"
                        or alias.name.startswith("rebot.")
                        or "rebot_companion.scenes" in alias.name
                    ):
                        violations.append(f"{path.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if (
                    mod == "rebot"
                    or mod.startswith("rebot.")
                    or mod == "rebot_companion.scenes"
                    or mod.startswith("rebot_companion.scenes.")
                    or (node.level >= 2 and mod.startswith("scenes"))
                ):
                    violations.append(f"{path.name}:{node.lineno} from {'.' * node.level}{mod} import ...")

    assert not violations, f"Forbidden core imports in real2sim: {violations}"


def test_r4_spec_fixes_bool_se3_tcp_deepcopy_and_default_mount_b2w():
    import numpy as np

    # m2: boolean identity matrix with True translation must be rejected
    bool_mat_list = [
        [True, False, False, True],
        [False, True, False, False],
        [False, False, True, False],
        [False, False, False, True],
    ]
    with pytest.raises(ValueError, match="numeric|bool"):
        validate_se3_matrix(bool_mat_list, "bool_mat_list")

    bool_mat_arr = np.eye(4, dtype=bool)
    bool_mat_arr[0, 3] = True
    with pytest.raises(ValueError, match="numeric|bool"):
        validate_se3_matrix(bool_mat_arr, "bool_mat_arr")

    # m3: mutating returned nested tcp structures from to_dict() or caller dict does not alter frame.tcp
    caller_tcp = {"xyz_m": [0.2, 0.0, 0.3], "rpy_rad": [0.0, 0.0, 0.0]}
    frame = CaptureFrame(id="f_tcp", tcp=caller_tcp)
    caller_tcp["xyz_m"][0] = -999.0
    assert frame.tcp == {"xyz_m": [0.2, 0.0, 0.3], "rpy_rad": [0.0, 0.0, 0.0]}

    dumped = frame.to_dict()
    dumped["tcp"]["xyz_m"][0] = 999.0
    assert frame.tcp == {"xyz_m": [0.2, 0.0, 0.3], "rpy_rad": [0.0, 0.0, 0.0]}

    # M4: when robot_mount is None, explicit frame t_base_to_world must match I_4 (while None continues to pass)
    ok_bundle = CaptureBundle(
        robot_mount=None,
        frames=[
            CaptureFrame(id="f_none", t_base_to_world=None),
            CaptureFrame(id="f_eye", t_base_to_world=np.eye(4, dtype=np.float64).tolist()),
        ],
    )
    assert len(ok_bundle.frames) == 2

    bad_b2w = np.eye(4, dtype=np.float64)
    bad_b2w[0, 3] = 2.0
    with pytest.raises(ValueError, match="t_base_to_world conflicts"):
        CaptureBundle(
            robot_mount=None,
            frames=[CaptureFrame(id="f_shifted", t_base_to_world=bad_b2w.tolist())],
        )


# ---- Phase B1 tests: XML security, OpenCV->MuJoCo cam, BEV, matched verify, robot collision ----


def _make_lookat_c2w(cam_pos: list[float], target_pos: list[float]) -> list[list[float]]:
    """Build an OpenCV T_cam_to_world (+Z forward, +Y down, +X right) looking at target_pos."""
    import numpy as np

    eye = np.asarray(cam_pos, dtype=np.float64)
    tgt = np.asarray(target_pos, dtype=np.float64)
    z_cv = tgt - eye
    z_cv /= np.linalg.norm(z_cv)
    up_world = np.array([0.0, 0.0, 1.0]) if abs(z_cv[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x_cv = np.cross(z_cv, up_world)
    x_cv /= np.linalg.norm(x_cv)
    y_cv = np.cross(z_cv, x_cv)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = x_cv
    mat[:3, 1] = y_cv
    mat[:3, 2] = z_cv
    mat[:3, 3] = eye
    return mat.tolist()


def test_b1_xml_security_whitelist_and_symlink_containment(tmp_path: Path):
    from rebot_companion.real2sim.compile_mujoco import build_standalone_verify_xml, validate_xml_safe

    # Forbidden DTD / NUL / size
    with pytest.raises(ValueError, match="NUL"):
        validate_xml_safe("<mujoco/>\x00")
    with pytest.raises(ValueError, match="max_bytes"):
        validate_xml_safe("<mujoco>" + " " * 200 + "</mujoco>", max_bytes=64)
    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        validate_xml_safe('<!DOCTYPE foo [<!ENTITY xxe "bar">]><mujoco/>')

    # Forbidden elements anywhere in tree
    for bad_tag in ("include", "extension", "plugin", "hfield", "skin", "model"):
        xml = f'<mujoco><worldbody><{bad_tag} name="bad"/></worldbody></mujoco>'
        with pytest.raises(ValueError, match=f"forbidden.*{bad_tag}"):
            validate_xml_safe(xml)

    # Disallowed <asset> child
    with pytest.raises(ValueError, match="forbidden <asset> child"):
        validate_xml_safe('<mujoco><asset><custom name="x"/></asset><worldbody/></mujoco>')

    # Allowed <asset> children pass
    ok_dir = tmp_path / "ok_pack"
    ok_dir.mkdir()
    root = validate_xml_safe(
        '<mujoco model="safe"><asset><mesh name="m" file="m.obj"/><texture name="t" type="2d" builtin="flat"/>'
        '<material name="mat" rgba="1 0 0 1"/></asset><worldbody/></mujoco>',
        base_dir=ok_dir,
        allowed_roots=[tmp_path],
    )
    assert root.tag == "mujoco"

    # Escaping symlink mesh & escaping compiler meshdir rejected before MuJoCo load
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_mesh = outside / "secret.obj"
    trimesh.creation.box([0.05, 0.05, 0.05]).export(secret_mesh)

    pack_sym = tmp_path / "pack_symlink"
    pack_sym.mkdir()
    (pack_sym / "meshes").mkdir()
    (pack_sym / "meshes" / "evil.obj").symlink_to(secret_mesh)
    (pack_sym / "world.xml").write_text(
        '<mujoco><asset><mesh name="evil" file="meshes/evil.obj"/></asset><worldbody/></mujoco>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes base directory"):
        build_standalone_verify_xml(pack_sym, allowed_roots=[tmp_path])

    # Compiler meshdir escape
    with pytest.raises(ValueError, match="escapes base directory"):
        validate_xml_safe(
            '<mujoco><compiler meshdir="../outside"/><asset><mesh name="s" file="secret.obj"/></asset></mujoco>',
            base_dir=pack_sym,
            allowed_roots=[tmp_path],
        )

    # Disallowed allowed_roots
    (pack_sym / "world.xml").write_text("<mujoco><worldbody/></mujoco>", encoding="utf-8")
    with pytest.raises(ValueError, match="outside allowed_roots"):
        build_standalone_verify_xml(pack_sym, allowed_roots=[outside])


def test_b1_opencv_cam_to_mujoco_pos_xyaxes():
    import numpy as np

    from rebot_companion.real2sim.compile_mujoco import opencv_cam_to_mujoco_pos_xyaxes

    # Pure downward OpenCV camera at [0.25, 0.0, 0.60]: +X_cv=+X_w, +Y_cv=-Y_w, +Z_cv=-Z_w
    t_down = np.array(
        [
            [1.0, 0.0, 0.0, 0.25],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.60],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pos, xyaxes = opencv_cam_to_mujoco_pos_xyaxes(t_down)
    assert pos == pytest.approx([0.25, 0.0, 0.60])
    assert xyaxes == pytest.approx([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    # Reflection matrix (det=-1) must be rejected
    t_reflect = t_down.copy()
    t_reflect[0, 0] = -1.0
    with pytest.raises(ValueError):
        opencv_cam_to_mujoco_pos_xyaxes(t_reflect)


def test_b1_matched_camera_pinhole_under_2px_and_initial_pose(tmp_path: Path):
    import cv2
    import numpy as np
    from PIL import Image

    table_z = 0.04
    w, h = 640, 360
    fx, fy, cx, cy = 620.0, 580.0, 345.0, 165.0
    intr = CameraIntrinsics(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, dist=[])

    # 5 known colored flat marker tiles resting on table_z (center + 4 corners)
    markers = [
        ("m_center", [0.25, 0.00, table_z], [1.0, 0.0, 0.0, 1.0], (255, 0, 0)),
        ("m_tl", [0.34, 0.11, table_z], [0.0, 1.0, 0.0, 1.0], (0, 255, 0)),
        ("m_tr", [0.34, -0.11, table_z], [0.0, 0.0, 1.0, 1.0], (0, 0, 255)),
        ("m_bl", [0.16, 0.11, table_z], [1.0, 1.0, 0.0, 1.0], (255, 255, 0)),
        ("m_br", [0.16, -0.11, table_z], [1.0, 0.0, 1.0, 1.0], (255, 0, 255)),
    ]
    spec = SceneSpec(
        id="pinhole_verify",
        table_z=table_z,
        objects=[
            SceneObjectSpec(
                id=name,
                kind="box",
                size_m=[0.012, 0.012, 0.002],
                pose=[xyz[0], xyz[1], xyz[2], 0.0, 0.0, 0.0],
                pose_anchor="bottom",
                rgba=rgba,
                fixed=True,
            )
            for name, xyz, rgba, _ in markers
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack")

    # Oblique-ish overhead camera pose
    t_c2w = _make_lookat_c2w([0.05, -0.05, table_z + 0.55], [0.25, 0.0, table_z + 0.001])
    t_w2c = np.linalg.inv(np.asarray(t_c2w, dtype=np.float64))
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Synthesize matching real image using exact OpenCV asymmetric intrinsics (fx != fy, off-center cx, cy)
    real_img = np.full((h, w, 3), 210, dtype=np.uint8)
    for _name, xyz, _rgba, rgb_u8 in markers:
        p_w = np.array([xyz[0], xyz[1], xyz[2] + 0.002, 1.0], dtype=np.float64)
        p_c = (t_w2c @ p_w)[:3]
        uv = k_mat @ (p_c / p_c[2])
        cv2.circle(real_img, (int(round(uv[0])), int(round(uv[1]))), 6, rgb_u8, -1)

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

    render_dir = tmp_path / "renders"
    report = verify_scene_pack(
        pack_dir,
        duration_s=0.3,
        table_z=table_z,
        render_dir=render_dir,
        compare_bundle=bundle_path,
        overlay_alpha=0.45,
        max_render_width=640,
        allowed_roots=[tmp_path],
    )
    assert report.ok is True, f"issues={report.issues}, note={report.render_note}"
    assert report.render_note == ""
    assert len(report.matched_renders) == 1

    mr = report.matched_renders[0]
    sim_arr = np.asarray(Image.open(mr["sim_path"]).convert("RGB"))
    overlay_arr = np.asarray(Image.open(mr["overlay_path"]).convert("RGB"))
    compare_arr = np.asarray(Image.open(mr["compare_path"]).convert("RGB"))
    assert sim_arr.shape == (360, 640, 3)
    assert overlay_arr.shape == (360, 640, 3)
    assert compare_arr.shape == (360, 640 * 3, 3)

    vi = mr["virtual_intrinsics"]
    k_virt = np.array([[vi["fx"], 0.0, vi["cx"]], [0.0, vi["fy"], vi["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    real_virt_arr = compare_arr[:, :640]

    for name, xyz, _rgba, rgb_u8 in markers:
        p_w = np.array([xyz[0], xyz[1], xyz[2] + 0.002, 1.0], dtype=np.float64)
        p_c = (t_w2c @ p_w)[:3]
        uv_th = (k_virt @ (p_c / p_c[2]))[:2]

        # Color match mask in sim and resampled real
        target = np.array(rgb_u8, dtype=np.int16)
        sim_dist = np.linalg.norm(sim_arr.astype(np.int16) - target, axis=2)
        real_dist = np.linalg.norm(real_virt_arr.astype(np.int16) - target, axis=2)
        # Exclude gray background (210, 210, 210)
        ys_s, xs_s = np.where(sim_dist < 80)
        ys_r, xs_r = np.where(real_dist < 60)
        assert len(xs_s) > 0, f"Marker {name} not visible in sim render"
        assert len(xs_r) > 0, f"Marker {name} not visible in resampled real"

        uv_sim = np.array([float(xs_s.mean()), float(ys_s.mean())])
        uv_real = np.array([float(xs_r.mean()), float(ys_r.mean())])
        err_sim_th = float(np.linalg.norm(uv_sim - uv_th))
        err_sim_real = float(np.linalg.norm(uv_sim - uv_real))
        assert err_sim_th < 2.0, f"{name}: sim vs theory error {err_sim_th:.2f} px >= 2.0 px"
        assert err_sim_real < 2.0, f"{name}: sim vs real error {err_sim_real:.2f} px >= 2.0 px"

    # Negative checks: compare_bundle requires render_dir, table_z mismatch, bad overlay_alpha, zero valid frames
    with pytest.raises(ValueError, match="render_dir"):
        verify_scene_pack(pack_dir, table_z=table_z, compare_bundle=bundle_path)
    with pytest.raises(ValueError, match="table_z"):
        verify_scene_pack(pack_dir, table_z=0.0, render_dir=render_dir, compare_bundle=bundle_path)
    with pytest.raises(ValueError, match="overlay_alpha"):
        verify_scene_pack(pack_dir, table_z=table_z, overlay_alpha=1.5)

    invalid_bundle = CaptureBundle(
        table_z=table_z,
        camera_intrinsics=intr,
        frames=[CaptureFrame(id="f_bad", image_path="frames/f0.png", t_cam_to_world=t_c2w, pose_valid=False)],
    )
    bad_report = verify_scene_pack(
        pack_dir, duration_s=0.1, table_z=table_z, render_dir=render_dir, compare_bundle=invalid_bundle
    )
    assert bad_report.ok is False
    assert any("zero valid" in iss.lower() for iss in bad_report.issues)


def test_b1_matched_render_uses_initial_pose_before_gravity_settle(tmp_path: Path):
    import numpy as np
    from PIL import Image

    # Drop a red box from z=0.12 onto table_z=0.0; sim_f0 must show it at z=0.12, not settled z=0.0
    spec = SceneSpec(
        id="drop_check",
        table_z=0.0,
        objects=[
            SceneObjectSpec(
                id="drop_box",
                kind="box",
                size_m=[0.02, 0.02, 0.02],
                pose=[0.25, 0.0, 0.12, 0.0, 0.0, 0.0],
                pose_anchor="bottom",
                rgba=[1.0, 0.0, 0.0, 1.0],
                fixed=False,
            )
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack_drop")
    w, h = 320, 240
    intr = CameraIntrinsics(width=w, height=h, fx=300.0, fy=300.0, cx=160.0, cy=120.0, dist=[])
    # Side-viewing camera at y=-0.45 looking horizontally at [0.25, 0, 0.07]
    t_c2w = _make_lookat_c2w([0.25, -0.45, 0.07], [0.25, 0.0, 0.07])
    t_w2c = np.linalg.inv(np.asarray(t_c2w, dtype=np.float64))

    bundle_dir = tmp_path / "bundle_drop"
    (bundle_dir / "frames").mkdir(parents=True)
    Image.new("RGB", (w, h), (128, 128, 128)).save(bundle_dir / "frames" / "f0.png")
    bundle = CaptureBundle(
        table_z=0.0,
        camera_intrinsics=intr,
        frames=[CaptureFrame(id="f0", image_path="frames/f0.png", t_cam_to_world=t_c2w, pose_valid=True)],
    )
    bpath = bundle.save_json(bundle_dir / "capture_bundle.json")

    rdir = tmp_path / "renders_drop"
    report = verify_scene_pack(pack_dir, duration_s=0.6, table_z=0.0, render_dir=rdir, compare_bundle=bpath)
    assert report.ok is True
    # Box settled onto the table (final_z ~ 0.01), while initial center was at z=0.13
    assert report.bodies[0].final_pos[2] < 0.03

    sim_arr = np.asarray(Image.open(report.matched_renders[0]["sim_path"]).convert("RGB"))
    red_diff = sim_arr[:, :, 0].astype(np.int16) - np.maximum(sim_arr[:, :, 1], sim_arr[:, :, 2]).astype(np.int16)
    ys, _ = np.where(red_diff > 40)
    assert len(ys) > 10
    mean_v = float(ys.mean())
    p_init_c = (t_w2c @ np.array([0.25, 0.0, 0.13, 1.0]))[:3]
    v_init_expected = 300.0 * (p_init_c[1] / p_init_c[2]) + h / 2.0
    assert abs(mean_v - v_init_expected) < 3.0


def test_b1_metric_bev_under_3mm_with_distortion_and_masking(tmp_path: Path):
    import subprocess
    import sys

    import cv2
    import numpy as np
    from PIL import Image

    from rebot_companion.real2sim.bev import build_metric_bev
    from rebot_companion.real2sim.spec import CaptureEntry

    # 1. Lazy import check: importing bev does not load cv2 or PIL
    repo_root = str(Path(__file__).resolve().parent.parent)
    res = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {repo_root!r}); import rebot_companion.real2sim.bev; "
            f"print('cv2' in sys.modules, 'PIL' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "False False"

    # 2. Distorted camera + non-zero table_z=0.05 -> BEV < 3.0 mm accuracy
    table_z = 0.05
    w, h = 800, 600
    fx, fy, cx, cy = 720.0, 680.0, 415.0, 285.0
    dist = [-0.15, 0.05, 0.0, 0.0, 0.0]
    intr = CameraIntrinsics(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, dist=dist)
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_arr = np.asarray(dist, dtype=np.float64)

    t_c2w = _make_lookat_c2w([0.15, -0.10, table_z + 0.55], [0.25, 0.0, table_z])
    t_w2c = np.linalg.inv(np.asarray(t_c2w, dtype=np.float64))
    rvec, _ = cv2.Rodrigues(t_w2c[:3, :3])
    tvec = t_w2c[:3, 3]

    # Known colored dots on table_z=0.05
    dots = [
        ([0.17, 0.06, table_z], (255, 0, 0)),
        ([0.33, 0.08, table_z], (0, 255, 0)),
        ([0.22, -0.09, table_z], (0, 0, 255)),
        ([0.36, -0.07, table_z], (255, 0, 255)),
    ]

    # Render an accurate distorted synthetic camera image via cv2.projectPoints
    # Evaluate distortion per pixel in the camera image by projecting dense table grid or inverse undistort:
    # Draw on an ideal undistorted image then distort using inverse map!
    ideal_img = np.full((h, w, 3), 60, dtype=np.uint8)
    for xyz, rgb_u8 in dots:
        p_c = (t_w2c @ np.array([*xyz, 1.0], dtype=np.float64))[:3]
        uv = (k_mat @ (p_c / p_c[2]))[:2]
        cv2.circle(ideal_img, (int(round(uv[0])), int(round(uv[1]))), 7, rgb_u8, -1)

    # Warp ideal_img into distorted camera frame by mapping each distorted pixel -> undistorted pixel
    grid_u, grid_v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts_dist = np.stack([grid_u, grid_v], axis=-1).reshape(-1, 1, 2)
    pts_undist = cv2.undistortPoints(pts_dist, k_mat, dist_arr, P=k_mat).reshape(h, w, 2)
    distorted_img = cv2.remap(
        ideal_img,
        pts_undist[:, :, 0].astype(np.float32),
        pts_undist[:, :, 1].astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(60, 60, 60),
    )

    bundle_dir = tmp_path / "bev_bundle"
    (bundle_dir / "frames").mkdir(parents=True)
    Image.fromarray(distorted_img).save(bundle_dir / "frames" / "f0.png")

    mount = RobotMountSpec(kind="linear_rail", origin_pose=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], range_m=[-0.2, 0.2])
    bundle = CaptureBundle(
        table_z=table_z,
        robot_mount=mount,
        rail_pos_m=0.05,
        camera_intrinsics=intr,
        objects=[CaptureEntry(label="cup", centroid_m=[0.26, 0.02, table_z + 0.03])],
        frames=[CaptureFrame(id="f0", image_path="frames/f0.png", t_cam_to_world=t_c2w, pose_valid=True)],
    )

    bev_path = tmp_path / "bev.png"
    res_meta = build_metric_bev(
        bundle,
        bundle_dir,
        bev_path,
        bounds_xy_m=[0.0, 0.5, -0.25, 0.25],
        px_per_m=1000,
        grid_step_m=0.05,
        draw_som=True,
        draw_robot_base=True,
        allowed_roots=[tmp_path],
    )
    assert res_meta["undistorted"] is True
    assert res_meta["frames_used"] == ["f0"]
    assert res_meta["width_px"] == 500
    assert res_meta["height_px"] == 500
    assert len(res_meta["som_objects"]) == 1
    assert res_meta["som_objects"][0]["mark"] == "[#1]"

    bev_arr = np.asarray(Image.open(bev_path).convert("RGB"))
    x_min, _x_max, _y_min, y_max = res_meta["bounds_xy_m"]
    for xyz, rgb_u8 in dots:
        # Match saturated dot color (preserving color even under subtle grid alpha)
        target = np.array(rgb_u8, dtype=np.int16)
        dist_col = np.linalg.norm(bev_arr.astype(np.int16) - target, axis=2)
        ys, xs = np.where(dist_col < 85)
        assert len(xs) > 0, f"Dot at {xyz} not found in BEV"
        u_mean = float(xs.mean())
        v_mean = float(ys.mean())
        x_rec = x_min + u_mean / 1000.0
        y_rec = y_max - v_mean / 1000.0
        err_m = math.hypot(x_rec - xyz[0], y_rec - xyz[1])
        assert err_m < 0.003, f"BEV error {err_m * 1000:.2f} mm >= 3.0 mm for {xyz}"

    # Verify unused variable warning doesn't arise
    assert rvec.shape == (3, 1) and tvec.shape == (3,)

    # Upward-looking / horizon-crossing camera -> ValueError("No valid BEV frames overlap bounds_xy_m")
    t_up = _make_lookat_c2w([0.25, 0.0, table_z + 0.3], [1.25, 0.0, table_z + 0.8])
    up_bundle = CaptureBundle(
        table_z=table_z,
        camera_intrinsics=intr,
        frames=[CaptureFrame(id="f_up", image_path="frames/f0.png", t_cam_to_world=t_up, pose_valid=True)],
    )
    with pytest.raises(ValueError, match="No valid BEV frames overlap bounds_xy_m"):
        build_metric_bev(up_bundle, bundle_dir, tmp_path / "bev_up.png", bounds_xy_m=[0.0, 0.5, -0.25, 0.25])

    # Zero valid frames -> ValueError
    empty_bundle = CaptureBundle(table_z=table_z, camera_intrinsics=intr, frames=[])
    with pytest.raises(ValueError, match="No valid BEV frames overlap bounds_xy_m"):
        build_metric_bev(empty_bundle, bundle_dir, tmp_path / "bev_empty.png", bounds_xy_m=[0.0, 0.5, -0.25, 0.25])

    # Non-proportional dimension mismatch -> ValueError
    bad_intr = CameraIntrinsics(width=320, height=180, fx=300.0, fy=300.0, cx=160.0, cy=90.0)
    mismatch_bundle = CaptureBundle(
        table_z=table_z,
        camera_intrinsics=bad_intr,
        frames=[CaptureFrame(id="f0", image_path="frames/f0.png", t_cam_to_world=t_c2w, pose_valid=True)],
    )
    with pytest.raises(ValueError, match="aspect ratio"):
        build_metric_bev(mismatch_bundle, bundle_dir, tmp_path / "bev_mm.png", bounds_xy_m=[0.0, 0.5, -0.25, 0.25])

    # Symlink output_path rejected
    sym_out = tmp_path / "bev_sym.png"
    sym_out.symlink_to(tmp_path / "target.png")
    with pytest.raises(ValueError, match="symlink"):
        build_metric_bev(bundle, bundle_dir, sym_out, bounds_xy_m=[0.0, 0.5, -0.25, 0.25])


def test_b1_robot_collision_check_clean_and_penetrating(tmp_path: Path):
    spec = SceneSpec(
        id="robot_col_scene",
        table_z=0.0,
        objects=[
            SceneObjectSpec(
                id="target_box",
                kind="box",
                size_m=[0.08, 0.08, 0.08],
                pose=[0.25, 0.0, 0.0, 0.0, 0.0, 0.0],
                pose_anchor="bottom",
                fixed=True,
            )
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack")

    robot_dir = tmp_path / "robot"
    (robot_dir / "meshes").mkdir(parents=True)
    trimesh.creation.box([0.04, 0.04, 0.04]).export(robot_dir / "meshes" / "link.stl")

    # Clean robot XML (link at x=0.0, well away from x=0.25; includes default cube which must be stripped)
    clean_robot_xml = robot_dir / "clean_robot.xml"
    clean_robot_xml.write_text(
        '<mujoco model="mini_arm">'
        '<asset><mesh name="link_mesh" file="meshes/link.stl"/></asset>'
        "<worldbody>"
        '<body name="cube" pos="0.25 0 0.04"><geom name="cube" type="box" size="0.03 0.03 0.03"/></body>'
        '<body name="base_link" pos="0.0 0.0 0.04">'
        '<geom name="base_geom" type="mesh" mesh="link_mesh"/>'
        '<body name="arm_link" pos="0.0 0.0 0.06">'
        '<joint name="j1" type="hinge" axis="0 0 1"/>'
        '<geom name="arm_geom" type="box" size="0.02 0.02 0.02"/>'
        "</body>"
        "</body>"
        "</worldbody>"
        "</mujoco>",
        encoding="utf-8",
    )
    clean_report = verify_scene_pack(pack_dir, duration_s=0.1, table_z=0.0, robot_xml=clean_robot_xml)
    assert clean_report.ok is True, f"issues={clean_report.issues}"
    assert clean_report.robot_collisions == []

    # Overlapping robot XML (arm_geom overlaps target_box at x=0.25, z=0.04)
    hit_robot_xml = robot_dir / "hit_robot.xml"
    hit_robot_xml.write_text(
        '<mujoco model="mini_arm_hit">'
        '<asset><mesh name="link_mesh" file="meshes/link.stl"/></asset>'
        "<worldbody>"
        '<body name="cube" pos="0.25 0 0.04"><geom name="cube" type="box" size="0.03 0.03 0.03"/></body>'
        '<body name="base_link" pos="0.0 0.0 0.04">'
        '<geom name="base_geom" type="mesh" mesh="link_mesh"/>'
        '<body name="arm_link" pos="0.24 0.0 0.0">'
        '<joint name="j1" type="hinge" axis="0 0 1"/>'
        '<geom name="arm_geom" type="box" size="0.03 0.03 0.03"/>'
        "</body>"
        "</body>"
        "</worldbody>"
        "</mujoco>",
        encoding="utf-8",
    )
    hit_report = verify_scene_pack(pack_dir, duration_s=0.1, table_z=0.0, robot_xml=hit_robot_xml)
    assert hit_report.ok is False
    assert len(hit_report.robot_collisions) >= 1
    assert hit_report.robot_collisions[0]["robot_geom"] == "arm_geom"
    assert hit_report.robot_collisions[0]["scene_geom"] == "target_box"
    assert hit_report.robot_collisions[0]["penetration_m"] > 1e-3


# ---- Phase B1 R1 Review Fixes Verification Tests ------------------------------------


def test_b1_r1_xml_bounded_read_expat_guard_and_file_attr_containment(tmp_path: Path):
    from rebot_companion.real2sim.compile_mujoco import (
        DEFAULT_MAX_XML_BYTES,
        _parse_xml_with_expat_guard,
        _read_xml_bounded,
        build_standalone_verify_xml,
        validate_xml_safe,
    )

    # M1: verify Expat layer directly (bypassing validate_xml_safe text precheck)
    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        _parse_xml_with_expat_guard('<!DOCTYPE foo [<!ENTITY xxe "bar">]><mujoco/>')
    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        _parse_xml_with_expat_guard('<!DOCTYPE foo SYSTEM "http://127.0.0.1/evil.dtd"><mujoco/>')

    # M2: bounded read rejects oversized world.xml and robot_xml before UTF-8 decode
    pack = tmp_path / "pack_bounded"
    pack.mkdir()
    oversized_bytes = (
        b"<mujoco><worldbody><!-- " + (b"\xff" * (DEFAULT_MAX_XML_BYTES + 10)) + b" --></worldbody></mujoco>"
    )
    (pack / "world.xml").write_bytes(oversized_bytes)
    with pytest.raises(ValueError, match="max_bytes"):
        _read_xml_bounded(pack / "world.xml")
    with pytest.raises(ValueError, match="max_bytes"):
        build_standalone_verify_xml(pack)

    (pack / "world.xml").write_text("<mujoco><worldbody/></mujoco>", encoding="utf-8")
    big_robot = tmp_path / "big_robot.xml"
    big_robot.write_bytes(oversized_bytes)
    with pytest.raises(ValueError, match="max_bytes"):
        build_standalone_verify_xml(pack, robot_xml=big_robot)

    # B1: file / file* attributes outside <asset> mesh/texture rejected
    for bad_xml in (
        '<mujoco><worldbody><geom name="g" type="box" size="0.1 0.1 0.1" file="evil.obj"/></worldbody></mujoco>',
        '<mujoco><worldbody><body name="b" file="evil.txt"/></worldbody></mujoco>',
        '<mujoco><asset><material name="m" file="evil.png"/></asset><worldbody/></mujoco>',
        '<mujoco><worldbody><mesh name="m" file="evil.obj"/></worldbody></mujoco>',
        '<mujoco><worldbody><texture name="t" fileright="evil.png"/></worldbody></mujoco>',
    ):
        with pytest.raises(ValueError, match="forbidden attribute"):
            validate_xml_safe(bad_xml)

    # B1: even when <compiler> is absent in world.xml, asset paths are rewritten to canonical abs paths
    # and <compiler> in standalone verify XML omits meshdir/texturedir
    (pack / "meshes").mkdir()
    mesh_file = pack / "meshes" / "obj.stl"
    trimesh.creation.box([0.04, 0.04, 0.04]).export(mesh_file)
    (pack / "world.xml").write_text(
        '<mujoco><asset><mesh name="m" file="meshes/obj.stl"/></asset>'
        '<worldbody><body name="b" pos="0.2 0 0.02"><geom name="g" type="mesh" mesh="m"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    standalone = build_standalone_verify_xml(pack)
    st_root = ET.fromstring(standalone)
    comp = st_root.find("compiler")
    assert comp is not None
    assert comp.get("meshdir") is None
    assert comp.get("texturedir") is None
    assert comp.get("assetdir") is None
    assert comp.get("angle") == "degree"
    mesh_elem = st_root.find("./asset/mesh[@name='m']")
    assert mesh_elem is not None
    assert mesh_elem.get("file") == str(mesh_file.resolve())


def test_b1_r1_default_isolation_radian_euler_ownership_and_fixed_collision(tmp_path: Path):
    import mujoco
    import numpy as np

    from rebot_companion.real2sim.compile_mujoco import build_standalone_verify_xml

    spec = SceneSpec(
        id="col_and_default_test",
        table_z=0.0,
        objects=[
            SceneObjectSpec(
                id="scene_box",
                kind="box",
                size_m=[0.08, 0.08, 0.08],
                pose=[0.25, 0.0, 0.0, 0.0, 0.0, math.pi / 4.0],
                pose_anchor="bottom",
                rgba=[0.9, 0.2, 0.1, 1.0],
                fixed=True,
            )
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack")

    # Add an anonymous geom to world.xml to test scene geom ownership without name collisions
    world_root = ET.fromstring((pack_dir / "world.xml").read_text(encoding="utf-8"))
    anon_scene_body = ET.SubElement(
        world_root.find("worldbody"), "body", {"name": "anon_scene_body", "pos": "0.6 0 0.02"}
    )
    ET.SubElement(anon_scene_body, "geom", {"type": "box", "size": "0.02 0.02 0.02"})
    (pack_dir / "world.xml").write_text(ET.tostring(world_root, encoding="unicode"), encoding="utf-8")

    # Radian robot with global <default><geom contype="0" conaffinity="0" rgba="0 0 0 1"/></default>,
    # geom euler in radians, anonymous visual geom, AND a FIXED robot geom overlapping FIXED scene_box (ncon == 0!)
    robot_dir = tmp_path / "robot"
    robot_dir.mkdir()
    rad_robot_xml = robot_dir / "rad_robot.xml"
    rad_robot_xml.write_text(
        '<mujoco model="rad_arm">'
        '<compiler angle="radian"/>'
        '<default><geom contype="0" conaffinity="0" rgba="0 0 0 1"/></default>'
        "<worldbody>"
        '<body name="cube" pos="0.25 0 0.04"><geom name="cube" type="box" size="0.03 0.03 0.03"/></body>'
        '<body name="fixed_robot_base" pos="0.24 0.0 0.04">'
        f'<geom name="robot_hit" type="box" size="0.03 0.03 0.03" '
        f'euler="0 0 {math.pi / 2.0}" contype="1" conaffinity="1"/>'
        '<geom type="sphere" size="0.01"/>'
        "</body>"
        "</worldbody>"
        "</mujoco>",
        encoding="utf-8",
    )

    xml_str = build_standalone_verify_xml(
        pack_dir, table_z=0.0, robot_xml=rad_robot_xml, allowed_roots=[tmp_path]
    )
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    geom_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "" for gid in range(model.ngeom)]
    assert "scene_box" in geom_names
    assert "__robot_robot_hit" in geom_names
    assert any(n.startswith("__robot_anon_geom_") for n in geom_names)

    # scene_box and verify_table must NOT inherit robot global default contype=0 / rgba=[0,0,0,1]
    s_id = model.geom("scene_box").id
    t_id = model.geom("verify_table").id
    assert int(model.geom_contype[s_id]) == 1
    assert int(model.geom_conaffinity[s_id]) == 1
    assert np.allclose(model.geom_rgba[s_id], [0.9, 0.2, 0.1, 1.0], atol=1e-4)
    assert int(model.geom_contype[t_id]) == 1
    assert int(model.geom_conaffinity[t_id]) == 1

    # Anonymous robot visual geom inherited contype=0 from robot root default
    anon_robot_gname = next(n for n in geom_names if n.startswith("__robot_anon_geom_"))
    assert int(model.geom_contype[model.geom(anon_robot_gname).id]) == 0

    # geom.euler (pi/2 rad) and body.euler (pi/4 rad) both preserved natively by MjSpec.attach
    r_hit_xmat = data.geom_xmat[model.geom("__robot_robot_hit").id].reshape(3, 3)
    assert np.allclose(r_hit_xmat[:, 0], [0.0, 1.0, 0.0], atol=1e-5)
    s_box_xmat = data.geom_xmat[s_id].reshape(3, 3)
    c45 = math.cos(math.pi / 4.0)
    assert np.allclose(s_box_xmat[:, 0], [c45, c45, 0.0], atol=1e-5)

    # Both robot_hit and scene_box are FIXED (ncon == 0), yet verify_scene_pack detects collision!
    assert int(data.ncon) == 0
    report = verify_scene_pack(pack_dir, duration_s=0.1, table_z=0.0, robot_xml=rad_robot_xml)
    assert report.ok is False
    assert len(report.robot_collisions) >= 1
    assert any(
        c["robot_geom"] == "robot_hit" and c["scene_geom"] == "scene_box" and c["penetration_m"] > 1e-3
        for c in report.robot_collisions
    )


def test_b1_r1_overwrite_guards_and_atomic_render_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from PIL import Image

    from rebot_companion.real2sim.bev import build_metric_bev

    # B2 in bev.py: output_path colliding with bundle JSON or frame image must fail before writing
    bundle_dir = tmp_path / "bev_b2"
    (bundle_dir / "frames").mkdir(parents=True)
    frame_img = bundle_dir / "frames" / "f0.png"
    Image.new("RGB", (160, 120), (100, 100, 100)).save(frame_img)
    intr = CameraIntrinsics(width=160, height=120, fx=150.0, fy=150.0, cx=80.0, cy=60.0)
    t_c2w = _make_lookat_c2w([0.25, 0.0, 0.5], [0.25, 0.0, 0.0])
    bundle = CaptureBundle(
        table_z=0.0,
        camera_intrinsics=intr,
        frames=[CaptureFrame(id="f0", image_path="frames/f0.png", t_cam_to_world=t_c2w, pose_valid=True)],
    )
    bpath = bundle.save_json(bundle_dir / "capture_bundle.json")

    with pytest.raises(ValueError, match="input file"):
        build_metric_bev(bpath, bundle_dir, bpath, bounds_xy_m=[0.0, 0.5, -0.25, 0.25])
    with pytest.raises(ValueError, match="input file"):
        build_metric_bev(bpath, bundle_dir, frame_img, bounds_xy_m=[0.0, 0.5, -0.25, 0.25])
    snap_img = bundle_dir / "snapshot.png"
    Image.new("RGB", (64, 64), (50, 50, 50)).save(snap_img)
    bundle_with_snap = CaptureBundle(
        table_z=0.0,
        snapshot_path="snapshot.png",
        camera_intrinsics=intr,
        frames=[CaptureFrame(id="f0", image_path="frames/f0.png", t_cam_to_world=t_c2w, pose_valid=True)],
    )
    with pytest.raises(ValueError, match="input file"):
        build_metric_bev(bundle_with_snap, bundle_dir, snap_img, bounds_xy_m=[0.0, 0.5, -0.25, 0.25])

    # B2 + m-01 in verify_scene_pack:
    # - Input render_dir/top.png is NOT an output target (renders go to run_<hex>/top.png), so it is preserved!
    # - Actual output target verify_manifest.json colliding with input file or unrelated file is rejected.
    spec_ok = SceneSpec(
        id="atomic_ok",
        table_z=0.0,
        objects=[SceneObjectSpec(id="box1", kind="box", size_m=[0.04, 0.04, 0.04], pose=[0.25, 0, 0, 0, 0, 0])],
    )
    pack_ok = compile_mujoco_scene_pack(spec_ok, tmp_path / "pack_ok")
    top_in = bundle_dir / "top.png"
    Image.new("RGB", (160, 120), (100, 100, 100)).save(top_in)
    top_in_bytes = top_in.read_bytes()
    collide_bundle = CaptureBundle(
        table_z=0.0,
        camera_intrinsics=intr,
        frames=[CaptureFrame(id="f0", image_path="top.png", t_cam_to_world=t_c2w, pose_valid=True)],
    )
    collide_bpath = collide_bundle.save_json(bundle_dir / "collide_bundle.json")
    rep_preserve_top = verify_scene_pack(
        pack_ok, duration_s=0.1, render_dir=bundle_dir, compare_bundle=collide_bpath
    )
    assert rep_preserve_top.ok is True
    assert top_in.read_bytes() == top_in_bytes

    # Unrelated user verify_manifest.json (non-matching schema or invalid JSON) must not be clobbered
    unrelated_manifest = bundle_dir / "verify_manifest.json"
    unrelated_manifest.write_text('{"custom": "user_data"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unrelated existing"):
        verify_scene_pack(pack_ok, duration_s=0.1, render_dir=bundle_dir)
    assert unrelated_manifest.read_text(encoding="utf-8") == '{"custom": "user_data"}\n'

    unrelated_manifest.write_text("not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unrelated existing"):
        verify_scene_pack(pack_ok, duration_s=0.1, render_dir=bundle_dir)
    assert unrelated_manifest.read_text(encoding="utf-8") == "not-json\n"

    # Input file collision against verify_manifest.json (robot_xml, snapshot_path, XML-referenced mesh)
    unrelated_manifest.write_text("<mujoco><worldbody/></mujoco>", encoding="utf-8")
    with pytest.raises(ValueError, match="collides with an input file"):
        verify_scene_pack(pack_ok, duration_s=0.1, render_dir=bundle_dir, robot_xml=unrelated_manifest)

    snap_manifest_bundle = CaptureBundle(
        table_z=0.0,
        snapshot_path="verify_manifest.json",
        camera_intrinsics=intr,
        frames=[CaptureFrame(id="f0", image_path="top.png", t_cam_to_world=t_c2w, pose_valid=True)],
    )
    with pytest.raises(ValueError, match="collides with an input file"):
        verify_scene_pack(
            pack_ok,
            duration_s=0.1,
            render_dir=bundle_dir,
            compare_bundle=snap_manifest_bundle.save_json(bundle_dir / "snap_bundle.json"),
        )

    mesh_collide_dir = tmp_path / "mesh_collide"
    mesh_collide_dir.mkdir()
    trimesh.creation.box([0.04, 0.04, 0.04]).export(mesh_collide_dir / "verify_manifest.json", file_type="stl")
    (mesh_collide_dir / "world.xml").write_text(
        '<mujoco><asset><mesh name="m" file="verify_manifest.json"/></asset><worldbody/></mujoco>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="collides with an input file"):
        verify_scene_pack(mesh_collide_dir, duration_s=0.1, render_dir=mesh_collide_dir)

    # M7 + M8: Passing run commits verify_manifest.json + run_<hex>/*.png;
    # subsequent failing run leaves old manifest + PNGs + unrelated files 100% untouched!
    rdir = tmp_path / "renders_atomic"
    rdir.mkdir()
    unrelated = rdir / "notes.txt"
    unrelated.write_text("keep me\n", encoding="utf-8")

    rep1 = verify_scene_pack(pack_ok, duration_s=0.2, table_z=0.0, render_dir=rdir)
    assert rep1.ok is True
    manifest_file = rdir / "verify_manifest.json"
    assert manifest_file.is_file()
    manifest_before = manifest_file.read_text(encoding="utf-8")
    m1_data = json.loads(manifest_before)
    assert m1_data["schema"] == "rebot-real2sim-verify/v1"
    assert len(rep1.renders) == 2
    for p in rep1.renders:
        assert Path(p).is_file()
        assert Path(p).parent.name == m1_data["run_id"]

    # Now fail verification on a sunken box into the SAME render_dir
    spec_bad = SceneSpec(
        id="atomic_bad",
        table_z=0.0,
        objects=[
            SceneObjectSpec(id="sunk", kind="box", size_m=[0.04, 0.04, 0.04], pose=[0.25, 0, -0.2, 0, 0, 0])
        ],
    )
    pack_bad = compile_mujoco_scene_pack(spec_bad, tmp_path / "pack_bad")
    rep2 = verify_scene_pack(pack_bad, duration_s=0.2, table_z=0.0, render_dir=rdir)
    assert rep2.ok is False
    assert rep2.renders == []
    assert rep2.matched_renders == []
    assert manifest_file.read_text(encoding="utf-8") == manifest_before
    assert unrelated.read_text(encoding="utf-8") == "keep me\n"
    run_dirs_after_bad = [p.name for p in rdir.iterdir() if p.is_dir()]
    assert run_dirs_after_bad == [m1_data["run_id"]]

    # M6: if compare_bundle rendering fails (e.g. cv2 fails), report.ok must be False and manifest untouched
    import builtins

    real_import = builtins.__import__

    def _block_cv2(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("blocked cv2")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_cv2)
    rep3 = verify_scene_pack(pack_ok, duration_s=0.1, table_z=0.0, render_dir=rdir, compare_bundle=bpath)
    monkeypatch.undo()
    assert rep3.ok is False
    assert any("Matched render failed" in iss for iss in rep3.issues)
    assert rep3.renders == []
    assert rep3.matched_renders == []
    assert manifest_file.read_text(encoding="utf-8") == manifest_before


def test_b1_r1_bev_valid_mask_proportional_scaling_and_grid_density(tmp_path: Path):
    import cv2
    import numpy as np
    from PIL import Image

    from rebot_companion.real2sim.bev import build_metric_bev

    table_z = 0.05
    w, h = 800, 600
    fx, fy, cx, cy = 720.0, 680.0, 415.0, 285.0
    # Positive k1=+0.6 pincushion undistortion pulls map_x/map_y outside [0, W-1] x [0, H-1]
    dist = [0.6, 0.0, 0.0, 0.0, 0.0]
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_arr = np.asarray(dist, dtype=np.float64)

    # Confirm undistortion map_x, map_y actually cross outside [0, W-1] x [0, H-1]
    check_mx, check_my = cv2.initUndistortRectifyMap(
        k_mat, dist_arr, np.eye(3, dtype=np.float64), k_mat, (w, h), cv2.CV_32FC1
    )
    assert np.any((check_mx < 0) | (check_mx > w - 1)), "Expected map_x to cross outside [0, W-1]"
    assert np.any((check_my < 0) | (check_my > h - 1)), "Expected map_y to cross outside [0, H-1]"

    t_c2w = _make_lookat_c2w([0.15, -0.10, table_z + 0.55], [0.25, 0.0, table_z])
    t_w2c = np.linalg.inv(np.asarray(t_c2w, dtype=np.float64))

    dots = [
        ([0.18, 0.05, table_z], (255, 0, 0)),
        ([0.30, -0.05, table_z], (0, 255, 0)),
    ]
    ideal_img = np.full((h, w, 3), 180, dtype=np.uint8)
    for xyz, rgb_u8 in dots:
        p_c = (t_w2c @ np.array([*xyz, 1.0], dtype=np.float64))[:3]
        uv = (k_mat @ (p_c / p_c[2]))[:2]
        cv2.circle(ideal_img, (int(round(uv[0])), int(round(uv[1]))), 7, rgb_u8, -1)

    grid_u, grid_v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts_dist = np.stack([grid_u, grid_v], axis=-1).reshape(-1, 1, 2)
    pts_undist = cv2.undistortPoints(pts_dist, k_mat, dist_arr, P=k_mat).reshape(h, w, 2)
    distorted_img = cv2.remap(
        ideal_img,
        pts_undist[:, :, 0].astype(np.float32),
        pts_undist[:, :, 1].astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(180, 180, 180),
    )

    bundle_dir = tmp_path / "bev_m9_m10"
    (bundle_dir / "frames").mkdir(parents=True)
    Image.fromarray(distorted_img).save(bundle_dir / "frames" / "f0.png")

    # M10: Intrinsics at 2x resolution (1600x1200) matching 4:3 aspect ratio -> proportional scaling < 3 mm
    intr_2x = CameraIntrinsics(width=1600, height=1200, fx=fx * 2.0, fy=fy * 2.0, cx=cx * 2.0, cy=cy * 2.0, dist=dist)
    bundle = CaptureBundle(
        table_z=table_z,
        camera_intrinsics=intr_2x,
        frames=[CaptureFrame(id="f0", image_path="frames/f0.png", t_cam_to_world=t_c2w, pose_valid=True)],
    )

    bev_path = tmp_path / "bev_scaled.png"
    res_meta = build_metric_bev(
        bundle,
        bundle_dir,
        bev_path,
        bounds_xy_m=[-0.25, 0.65, -0.45, 0.45],
        px_per_m=1000,
        grid_step_m=0.05,
        draw_som=False,
        draw_robot_base=False,
    )
    bev_arr = np.asarray(Image.open(bev_path).convert("RGB"))
    x_min, _x_max, _y_min, y_max = res_meta["bounds_xy_m"]
    for xyz, rgb_u8 in dots:
        dist_col = np.linalg.norm(bev_arr.astype(np.int16) - np.array(rgb_u8, dtype=np.int16), axis=2)
        ys, xs = np.where(dist_col < 85)
        assert len(xs) > 0
        x_rec = x_min + float(xs.mean()) / 1000.0
        y_rec = y_max - float(ys.mean()) / 1000.0
        assert math.hypot(x_rec - xyz[0], y_rec - xyz[1]) < 0.003

    # M-04: Verify the BEV crosses the undistorted source FOV border (both uncovered background and
    # covered table exist) and ZERO darkened border-bleed pixels (40 <= R == G == B <= 165) appear.
    uncovered_bg = np.all(bev_arr == np.array([28, 32, 38], dtype=np.uint8), axis=2)
    covered_table = np.all(bev_arr >= 170, axis=2)
    assert np.any(uncovered_bg), "Expected uncovered out-of-FOV pixels in BEV"
    assert np.any(covered_table), "Expected covered table pixels in BEV"
    r_ch = bev_arr[:, :, 0].astype(np.int16)
    g_ch = bev_arr[:, :, 1].astype(np.int16)
    b_ch = bev_arr[:, :, 2].astype(np.int16)
    neutral_gray = (np.abs(r_ch - g_ch) <= 2) & (np.abs(g_ch - b_ch) <= 2)
    darkened_bleed = neutral_gray & (r_ch >= 40) & (r_ch <= 165)
    assert not np.any(darkened_bleed), f"Darkened border bleed detected: count={int(np.sum(darkened_bleed))}"

    # M-04 overlap check: add a clean undistorted overlapping frame f1 (bright 200 gray) covering f0's OOB border;
    # f0's out-of-FOV pixels get weight 0 and must NOT darken f1 in the overlap.
    Image.new("RGB", (w, h), (200, 200, 200)).save(bundle_dir / "frames" / "f1.png")
    t_c2w_wide = _make_lookat_c2w([0.25, 0.0, table_z + 0.90], [0.25, 0.0, table_z])
    intr_wide = CameraIntrinsics(width=w, height=h, fx=500.0, fy=500.0, cx=w / 2.0, cy=h / 2.0, dist=[])
    f0_frame = CaptureFrame(id="f0", image_path="frames/f0.png", t_cam_to_world=t_c2w, pose_valid=True)
    f1_frame = CaptureFrame(
        id="f1",
        image_path="frames/f1.png",
        t_cam_to_world=t_c2w_wide,
        intrinsics=intr_wide,
        pose_valid=True,
    )
    bev_kwargs = dict(
        bounds_xy_m=[-0.25, 0.65, -0.45, 0.45],
        px_per_m=500,
        grid_step_m=0.10,
        draw_som=False,
        draw_robot_base=False,
    )

    f0_only_path = tmp_path / "bev_f0_only.png"
    build_metric_bev(
        CaptureBundle(table_z=table_z, camera_intrinsics=intr_2x, frames=[f0_frame]),
        bundle_dir,
        f0_only_path,
        **bev_kwargs,
    )
    f1_only_path = tmp_path / "bev_f1_only.png"
    build_metric_bev(
        CaptureBundle(table_z=table_z, camera_intrinsics=intr_2x, frames=[f1_frame]),
        bundle_dir,
        f1_only_path,
        **bev_kwargs,
    )
    bev_overlap_path = tmp_path / "bev_overlap.png"
    build_metric_bev(
        CaptureBundle(table_z=table_z, camera_intrinsics=intr_2x, frames=[f0_frame, f1_frame]),
        bundle_dir,
        bev_overlap_path,
        **bev_kwargs,
    )

    f0_arr = np.asarray(Image.open(f0_only_path).convert("RGB"))
    f1_arr = np.asarray(Image.open(f1_only_path).convert("RGB"))
    ov_arr = np.asarray(Image.open(bev_overlap_path).convert("RGB"))
    f0_invalid_mask = np.all(f0_arr == np.array([28, 32, 38], dtype=np.uint8), axis=2)
    f1_bright_mask = np.all(np.abs(f1_arr.astype(np.int16) - 200) <= 5, axis=2)
    fill_mask = f0_invalid_mask & f1_bright_mask
    assert np.any(fill_mask), "Expected non-empty mask where f0 is invalid background and f1 alone is ~200"
    ov_fill = ov_arr[fill_mask].astype(np.int16)
    assert np.all(np.abs(ov_fill - 200) <= 5), (
        f"f1 failed to cleanly fill f0's out-of-FOV region: min={ov_fill.min()}, max={ov_fill.max()}"
    )
    ov_r = ov_arr[:, :, 0].astype(np.int16)
    ov_g = ov_arr[:, :, 1].astype(np.int16)
    ov_b = ov_arr[:, :, 2].astype(np.int16)
    ov_neutral = (np.abs(ov_r - ov_g) <= 2) & (np.abs(ov_g - ov_b) <= 2)
    assert not np.any(ov_neutral & (ov_r >= 40) & (ov_r <= 165)), "Border bleed darkened overlapping frame f1"

    # Low oblique camera (4 cm above table_z pitched down 20 deg) must be included in auto-bounds
    cam_pos_low = [0.10, 0.0, table_z + 0.04]
    pitch_rad = math.radians(20.0)
    target_low = [0.10 + 0.04 / math.tan(pitch_rad), 0.0, table_z]
    t_low = _make_lookat_c2w(cam_pos_low, target_low)
    Image.new("RGB", (320, 240), (190, 190, 190)).save(bundle_dir / "frames" / "low.png")
    low_bundle = CaptureBundle(
        table_z=table_z,
        camera_intrinsics=CameraIntrinsics(width=320, height=240, fx=260.0, fy=260.0, cx=160.0, cy=120.0),
        frames=[CaptureFrame(id="f_low", image_path="frames/low.png", t_cam_to_world=t_low, pose_valid=True)],
    )
    low_res = build_metric_bev(
        low_bundle,
        bundle_dir,
        tmp_path / "bev_low.png",
        bounds_xy_m=None,
        px_per_m=400,
        grid_step_m=0.10,
        draw_som=False,
        draw_robot_base=False,
    )
    assert low_res["frames_used"] == ["f_low"]
    # Auto-bounds should center around the projected footprint near x ~ 0.21m (not fallback [-0.5, 0.5])
    assert low_res["bounds_xy_m"][0] > -0.2

    # m-02: Non-proportional aspect ratio with tiny float difference (2x2000 vs 3x2000) rejected
    thin_img = bundle_dir / "frames" / "thin.png"
    Image.new("RGB", (2, 2000), (120, 120, 120)).save(thin_img)
    thin_intr = CameraIntrinsics(width=3, height=2000, fx=50.0, fy=50.0, cx=1.5, cy=1000.0)
    thin_bundle = CaptureBundle(
        table_z=table_z,
        camera_intrinsics=thin_intr,
        frames=[CaptureFrame(id="f_thin", image_path="frames/thin.png", t_cam_to_world=t_c2w, pose_valid=True)],
    )
    with pytest.raises(ValueError, match="aspect ratio"):
        build_metric_bev(thin_bundle, bundle_dir, tmp_path / "bev_thin.png", bounds_xy_m=[0.0, 0.5, -0.25, 0.25])

    # m1: grid density > 1 line per 4 px rejected
    with pytest.raises(ValueError, match="Grid density"):
        build_metric_bev(bundle, bundle_dir, tmp_path / "bev_dense.png", px_per_m=100, grid_step_m=0.02)


def test_b1_r1_matched_render_with_nonzero_dist_and_downsampled_width(tmp_path: Path):
    import cv2
    import numpy as np
    from PIL import Image

    table_z = 0.03
    w, h = 640, 360
    fx, fy, cx, cy = 620.0, 580.0, 345.0, 165.0
    dist = [-0.12, 0.04, 0.001, -0.001, 0.0]
    intr = CameraIntrinsics(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, dist=dist)

    markers = [
        ("m_center", [0.25, 0.00, table_z], [1.0, 0.0, 0.0, 1.0], (255, 0, 0)),
        ("m_tl", [0.34, 0.11, table_z], [0.0, 1.0, 0.0, 1.0], (0, 255, 0)),
        ("m_tr", [0.34, -0.11, table_z], [0.0, 0.0, 1.0, 1.0], (0, 0, 255)),
        ("m_bl", [0.16, 0.11, table_z], [1.0, 1.0, 0.0, 1.0], (255, 255, 0)),
        ("m_br", [0.16, -0.11, table_z], [1.0, 0.0, 1.0, 1.0], (255, 0, 255)),
    ]
    spec = SceneSpec(
        id="dist_downsample_verify",
        table_z=table_z,
        objects=[
            SceneObjectSpec(
                id=name,
                kind="box",
                size_m=[0.014, 0.014, 0.002],
                pose=[xyz[0], xyz[1], xyz[2], 0.0, 0.0, 0.0],
                pose_anchor="bottom",
                rgba=rgba,
                fixed=True,
            )
            for name, xyz, rgba, _ in markers
        ],
    )
    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack_ds")

    t_c2w = _make_lookat_c2w([0.05, -0.05, table_z + 0.55], [0.25, 0.0, table_z + 0.001])
    t_w2c = np.linalg.inv(np.asarray(t_c2w, dtype=np.float64))
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_arr = np.asarray(dist, dtype=np.float64)

    ideal_img = np.full((h, w, 3), 210, dtype=np.uint8)
    for _name, xyz, _rgba, rgb_u8 in markers:
        p_w = np.array([xyz[0], xyz[1], xyz[2] + 0.002, 1.0], dtype=np.float64)
        p_c = (t_w2c @ p_w)[:3]
        uv = (k_mat @ (p_c / p_c[2]))[:2]
        cv2.circle(ideal_img, (int(round(uv[0])), int(round(uv[1]))), 7, rgb_u8, -1)

    grid_u, grid_v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    pts_dist = np.stack([grid_u, grid_v], axis=-1).reshape(-1, 1, 2)
    pts_undist = cv2.undistortPoints(pts_dist, k_mat, dist_arr, P=k_mat).reshape(h, w, 2)
    distorted_img = cv2.remap(
        ideal_img,
        pts_undist[:, :, 0].astype(np.float32),
        pts_undist[:, :, 1].astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(210, 210, 210),
    )

    bundle_dir = tmp_path / "bundle_ds"
    (bundle_dir / "frames").mkdir(parents=True)
    Image.fromarray(distorted_img).save(bundle_dir / "frames" / "f0.png")
    bundle = CaptureBundle(
        table_z=table_z,
        camera_intrinsics=intr,
        frames=[CaptureFrame(id="f0", image_path="frames/f0.png", t_cam_to_world=t_c2w, pose_valid=True)],
    )
    bpath = bundle.save_json(bundle_dir / "capture_bundle.json")

    rdir = tmp_path / "renders_ds"
    report = verify_scene_pack(
        pack_dir,
        duration_s=0.2,
        table_z=table_z,
        render_dir=rdir,
        compare_bundle=bpath,
        max_render_width=320,
        allowed_roots=[tmp_path],
    )
    assert report.ok is True, f"issues={report.issues}, note={report.render_note}"
    mr = report.matched_renders[0]
    assert mr["width"] == 320 and mr["height"] == 180

    sim_arr = np.asarray(Image.open(mr["sim_path"]).convert("RGB"))
    compare_arr = np.asarray(Image.open(mr["compare_path"]).convert("RGB"))
    real_virt_arr = compare_arr[:, :320]
    vi = mr["virtual_intrinsics"]
    k_virt = np.array([[vi["fx"], 0.0, vi["cx"]], [0.0, vi["fy"], vi["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)

    for _name, xyz, _rgba, rgb_u8 in markers:
        p_w = np.array([xyz[0], xyz[1], xyz[2] + 0.002, 1.0], dtype=np.float64)
        p_c = (t_w2c @ p_w)[:3]
        uv_th = (k_virt @ (p_c / p_c[2]))[:2]
        target = np.array(rgb_u8, dtype=np.int16)
        ys_s, xs_s = np.where(np.linalg.norm(sim_arr.astype(np.int16) - target, axis=2) < 85)
        ys_r, xs_r = np.where(np.linalg.norm(real_virt_arr.astype(np.int16) - target, axis=2) < 65)
        assert len(xs_s) > 0 and len(xs_r) > 0
        uv_sim = np.array([float(xs_s.mean()), float(ys_s.mean())])
        uv_real = np.array([float(xs_r.mean()), float(ys_r.mean())])
        assert float(np.linalg.norm(uv_sim - uv_th)) < 2.0
        assert float(np.linalg.norm(uv_sim - uv_real)) < 2.0


# ---- Phase B1 R2 Review Fixes Verification Tests ------------------------------------


def test_b1_r2_expat_guards_defaults_compiler_and_renderer_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import mujoco
    import numpy as np

    from rebot_companion.real2sim import verify as verify_mod
    from rebot_companion.real2sim.compile_mujoco import (
        _parse_xml_with_expat_guard,
        build_standalone_verify_xml,
        validate_xml_safe,
    )

    # Pre-ET.fromstring Expat strict whitelist guard:
    # Rejects non-whitelisted tags (<flexcomp>, <frame>, <replicate>, <sensor>, <tendon>, etc.),
    # non-<mujoco> root (<configuration/>), 0 or >1 <worldbody>, non-whitelisted <asset> children,
    # disallowed file* attrs, and out-of-root paths BEFORE ET.fromstring is ever called!
    def _fail_if_et_called(*_args, **_kwargs):
        raise AssertionError("ET.fromstring must NOT be called on invalid XML inputs")

    monkeypatch.setattr(ET, "fromstring", _fail_if_et_called)
    for bad_tag in (
        "include",
        "extension",
        "plugin",
        "hfield",
        "skin",
        "model",
        "replicate",
        "flexcomp",
        "frame",
        "keyframe",
        "tendon",
    ):
        with pytest.raises(ValueError, match=f"forbidden.*{bad_tag}"):
            validate_xml_safe(f'<mujoco><worldbody><{bad_tag} name="x"/></worldbody></mujoco>')

    with pytest.raises(ValueError, match="root must be <mujoco>"):
        validate_xml_safe("<configuration/>")
    with pytest.raises(ValueError, match="must contain a <worldbody>"):
        validate_xml_safe("<mujoco/>")
    with pytest.raises(ValueError, match="multiple <worldbody>"):
        _parse_xml_with_expat_guard("<mujoco><worldbody/><worldbody/></mujoco>")
    with pytest.raises(ValueError, match="multiple <worldbody>"):
        validate_xml_safe("<mujoco><worldbody/><worldbody/></mujoco>")

    with pytest.raises(ValueError, match="forbidden <asset> child"):
        validate_xml_safe('<mujoco><asset><custom name="x"/></asset><worldbody/></mujoco>')

    for bad_attr_xml in (
        '<mujoco><worldbody><geom name="g" type="box" size="0.1 0.1 0.1" file="evil.obj"/></worldbody></mujoco>',
        '<mujoco><asset><material name="m" file="evil.png"/></asset><worldbody/></mujoco>',
        '<mujoco><worldbody><asset><mesh name="m" file="evil.obj"/></asset></worldbody></mujoco>',
        '<mujoco><worldbody><texture name="t" fileright="evil.png"/></worldbody></mujoco>',
    ):
        with pytest.raises(ValueError, match="forbidden attribute"):
            validate_xml_safe(bad_attr_xml)

    guard_pack = tmp_path / "guard_pack"
    guard_pack.mkdir()
    outside_dir = tmp_path / "outside_guard"
    outside_dir.mkdir()
    with pytest.raises(ValueError, match="escapes base directory"):
        validate_xml_safe(
            '<mujoco><asset><mesh name="m" file="../outside_guard/m.obj"/></asset><worldbody/></mujoco>',
            base_dir=guard_pack,
            allowed_roots=[tmp_path],
        )
    with pytest.raises(ValueError, match="escapes base directory"):
        validate_xml_safe(
            '<mujoco><compiler meshdir="../outside_guard"/>'
            '<asset><mesh name="m" file="m.obj"/></asset><worldbody/></mujoco>',
            base_dir=guard_pack,
            allowed_roots=[tmp_path],
        )
    monkeypatch.undo()

    # MjSpec.attach():
    # (a) Scene global <default><geom contype="0" conaffinity="0"/></default> must NOT disable robot collisions.
    # (b) Both scene and robot defining <default class="visual"> must merge cleanly without collision.
    scene_pack = tmp_path / "scene_defaults"
    scene_pack.mkdir()
    (scene_pack / "world.xml").write_text(
        '<mujoco model="scene_def">'
        "<default>"
        '<geom contype="0" conaffinity="0"/>'
        '<default class="visual"><geom rgba="0.1 0.8 0.2 1"/></default>'
        "</default>"
        "<worldbody>"
        '<body name="obstacle" pos="0.25 0 0.04">'
        '<geom name="obstacle_col" type="box" size="0.04 0.04 0.04" contype="1" conaffinity="1"/>'
        '<geom name="obstacle_vis" type="box" size="0.02 0.02 0.02" class="visual"/>'
        "</body>"
        "</worldbody>"
        "</mujoco>",
        encoding="utf-8",
    )
    robot_vis_hit = tmp_path / "robot_vis_hit.xml"
    robot_vis_hit.write_text(
        '<mujoco model="robot_def">'
        "<default>"
        '<default class="visual"><geom rgba="0.9 0.1 0.1 1"/></default>'
        "</default>"
        "<worldbody>"
        '<body name="arm_base" pos="0.24 0.0 0.04">'
        '<geom name="arm_col" type="box" size="0.03 0.03 0.03"/>'
        '<geom name="arm_vis" type="box" size="0.01 0.01 0.01" class="visual" contype="0" conaffinity="0"/>'
        "</body>"
        "</worldbody>"
        "</mujoco>",
        encoding="utf-8",
    )
    merged_xml = build_standalone_verify_xml(
        scene_pack, table_z=0.0, robot_xml=robot_vis_hit, allowed_roots=[tmp_path]
    )
    merged_model = mujoco.MjModel.from_xml_string(merged_xml)
    assert int(merged_model.geom_contype[merged_model.geom("__robot_arm_col").id]) == 1
    assert int(merged_model.geom_conaffinity[merged_model.geom("__robot_arm_col").id]) == 1
    assert np.allclose(merged_model.geom_rgba[merged_model.geom("obstacle_vis").id], [0.1, 0.8, 0.2, 1.0], atol=1e-4)
    assert np.allclose(
        merged_model.geom_rgba[merged_model.geom("__robot_arm_vis").id], [0.9, 0.1, 0.1, 1.0], atol=1e-4
    )

    rep_col = verify_scene_pack(scene_pack, duration_s=0.1, table_z=0.0, robot_xml=robot_vis_hit)
    assert rep_col.ok is False
    assert any(c["robot_geom"] == "arm_col" and c["scene_geom"] == "obstacle_col" for c in rep_col.robot_collisions)

    # MjSpec.attach() natively handles radian robot (ref=1.0, springref=0.5, range=[-1, 1],
    # axisangle, eulerseq="zyx") merged with degree scene, preserving exact joint defaults & orientations!
    rad_complex_robot = tmp_path / "rad_complex_robot.xml"
    rad_complex_robot.write_text(
        '<mujoco model="rad_complex">'
        '<compiler angle="radian" eulerseq="zyx"/>'
        "<worldbody>"
        f'<body name="r" pos="0 0 0.1" axisangle="0 0 1 {math.pi / 2.0}">'
        '<joint name="rj" type="hinge" axis="0 0 1" ref="1.0" springref="0.5" range="-1 1"/>'
        '<geom name="rg" type="box" size="0.02 0.02 0.02"/>'
        "</body>"
        "</worldbody>"
        "</mujoco>",
        encoding="utf-8",
    )
    rad_merged_xml = build_standalone_verify_xml(scene_pack, robot_xml=rad_complex_robot)
    rad_model = mujoco.MjModel.from_xml_string(rad_merged_xml)
    j_id = rad_model.joint("__robot_rj").id
    q_adr = int(rad_model.jnt_qposadr[j_id])
    assert rad_model.qpos0[q_adr] == pytest.approx(1.0, abs=1e-6)
    assert rad_model.qpos_spring[q_adr] == pytest.approx(0.5, abs=1e-6)
    assert np.allclose(rad_model.jnt_range[j_id], [-1.0, 1.0], atol=1e-6)
    assert np.allclose(
        rad_model.body("__robot_r").quat,
        [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)],
        atol=1e-5,
    )
    rep_rad_clean = verify_scene_pack(scene_pack, duration_s=0.1, table_z=0.0, robot_xml=rad_complex_robot)
    assert rep_rad_clean.ok is True

    # Empty / non-collision robot_xml raises ValueError
    empty_robot = tmp_path / "empty_robot.xml"
    empty_robot.write_text("<mujoco><worldbody/></mujoco>", encoding="utf-8")
    with pytest.raises(ValueError, match="no collision geoms"):
        verify_scene_pack(scene_pack, duration_s=0.1, table_z=0.0, robot_xml=empty_robot)

    visual_only_robot = tmp_path / "visual_only_robot.xml"
    visual_only_robot.write_text(
        '<mujoco><worldbody><body name="v">'
        '<geom name="vg" type="box" size="0.02 0.02 0.02" contype="0" conaffinity="0"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no collision geoms"):
        verify_scene_pack(scene_pack, duration_s=0.1, table_z=0.0, robot_xml=visual_only_robot)

    # M-05: Renderers are completely closed BEFORE _publish_verify_manifest, and close errors clean up staging dir
    spec_m5 = SceneSpec(
        id="m5_lifecycle",
        table_z=0.0,
        objects=[SceneObjectSpec(id="b", kind="box", size_m=[0.04, 0.04, 0.04], pose=[0.25, 0, 0, 0, 0, 0])],
    )
    pack_m5 = compile_mujoco_scene_pack(spec_m5, tmp_path / "pack_m5")
    rdir_m5 = tmp_path / "renders_m5"

    events: list[str] = []
    real_renderer_cls = mujoco.Renderer
    real_publish = verify_mod._publish_verify_manifest

    class _SpyRenderer:
        def __init__(self, *args, **kwargs):
            self._inner = real_renderer_cls(*args, **kwargs)
            events.append("init")

        def update_scene(self, *args, **kwargs):
            return self._inner.update_scene(*args, **kwargs)

        def render(self, *args, **kwargs):
            return self._inner.render(*args, **kwargs)

        def close(self):
            events.append("close")
            return self._inner.close()

    def _spy_publish(**kwargs):
        events.append("publish")
        return real_publish(**kwargs)

    monkeypatch.setattr(mujoco, "Renderer", _SpyRenderer)
    monkeypatch.setattr(verify_mod, "_publish_verify_manifest", _spy_publish)
    rep_m5 = verify_scene_pack(pack_m5, duration_s=0.1, table_z=0.0, render_dir=rdir_m5)
    monkeypatch.undo()
    assert rep_m5.ok is True
    assert "close" in events and "publish" in events
    assert events.index("close") < events.index("publish")
    assert events.count("init") == events.count("close")
    manifest_before_fail = (rdir_m5 / "verify_manifest.json").read_text(encoding="utf-8")
    existing_dirs = [p for p in rdir_m5.iterdir() if p.is_dir()]
    assert len(existing_dirs) == 1

    # If renderer.close() raises, _publish_verify_manifest is NOT called and staging_run_dir is cleaned up
    class _FailCloseRenderer:
        def __init__(self, *args, **kwargs):
            self._inner = real_renderer_cls(*args, **kwargs)

        def update_scene(self, *args, **kwargs):
            return self._inner.update_scene(*args, **kwargs)

        def render(self, *args, **kwargs):
            return self._inner.render(*args, **kwargs)

        def close(self):
            self._inner.close()
            raise RuntimeError("simulated close failure")

    publish_called = False

    def _fail_if_publish(**kwargs):
        nonlocal publish_called
        publish_called = True
        return real_publish(**kwargs)

    monkeypatch.setattr(mujoco, "Renderer", _FailCloseRenderer)
    monkeypatch.setattr(verify_mod, "_publish_verify_manifest", _fail_if_publish)
    rep_fail_close = verify_scene_pack(pack_m5, duration_s=0.1, table_z=0.0, render_dir=rdir_m5)
    monkeypatch.undo()
    assert publish_called is False
    assert "simulated close failure" in rep_fail_close.render_note
    assert rep_fail_close.renders == []
    assert (rdir_m5 / "verify_manifest.json").read_text(encoding="utf-8") == manifest_before_fail
    assert [p for p in rdir_m5.iterdir() if p.is_dir()] == existing_dirs


# ---- Phase B1 R4 Review Fixes Verification Tests ------------------------------------


def test_b1_r4_xml_strippath_strict_tags_settotalmass_ortho_override_and_plane_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import cv2
    import mujoco
    import numpy as np
    from PIL import Image

    from rebot_companion.real2sim.compile_mujoco import (
        build_attached_verify_spec,
        build_standalone_verify_xml,
        opencv_cam_to_mujoco_pos_xyaxes,
        validate_xml_safe,
    )

    # B-01 & M-01: Reject strippath != "false", uppercase/prefixed tags, and nested <worldbody> BEFORE ET.fromstring
    def _fail_if_et_called(*_args, **_kwargs):
        raise AssertionError("ET.fromstring must NOT be called on invalid XML inputs")

    monkeypatch.setattr(ET, "fromstring", _fail_if_et_called)
    for bad_strippath in ('"true"', '"TRUE"', '"1"', '""'):
        with pytest.raises(ValueError, match="strippath"):
            validate_xml_safe(f"<mujoco><compiler strippath={bad_strippath}/><worldbody/></mujoco>")

    with pytest.raises(ValueError, match="root must be <mujoco>"):
        validate_xml_safe("<MUJOCO><worldbody/></MUJOCO>")
    with pytest.raises(ValueError, match="root must be <mujoco>"):
        validate_xml_safe('<ns:mujoco xmlns:ns="urn:test"><ns:worldbody/></ns:mujoco>')
    with pytest.raises(ValueError, match="forbidden XML element <BODY>"):
        validate_xml_safe('<mujoco><worldbody><BODY name="x"/></worldbody></mujoco>')
    with pytest.raises(ValueError, match="forbidden XML element <ns:body>"):
        validate_xml_safe('<mujoco><worldbody><ns:body name="x"/></worldbody></mujoco>')
    with pytest.raises(ValueError, match="nested <worldbody>"):
        validate_xml_safe('<mujoco><worldbody><body name="b"><worldbody/></body></worldbody></mujoco>')
    monkeypatch.undo()

    # strippath="false" (case-insensitive) is accepted
    ok_root = validate_xml_safe('<mujoco><compiler strippath="FALSE"/><worldbody/></mujoco>')
    assert ok_root.tag == "mujoco"

    # M-03: robot_xml with <compiler settotalmass="7"/> is rejected
    pack_dir = tmp_path / "pack_r4"
    pack_dir.mkdir()
    (pack_dir / "world.xml").write_text("<mujoco><worldbody/></mujoco>", encoding="utf-8")
    (pack_dir / "scene.json").write_text(json.dumps({"id": "pack_r4"}), encoding="utf-8")
    mass_robot = tmp_path / "mass_robot.xml"
    mass_robot.write_text(
        '<mujoco><compiler settotalmass="7"/>'
        '<worldbody><body name="b"><geom name="g" type="box" size="0.02 0.02 0.02"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="settotalmass"):
        build_attached_verify_spec(pack_dir, robot_xml=mass_robot)
    with pytest.raises(ValueError, match="settotalmass"):
        verify_scene_pack(pack_dir, duration_s=0.05, robot_xml=mass_robot)

    # M-02: <default><camera projection="orthographic"/></default> in world.xml must NOT make injected cameras
    # orthographic; injected top, oblique, and matched_f0 must be perspective (cam_projection == 0) and < 2 px holds.
    table_z = 0.02
    w, h = 320, 240
    fx, fy, cx, cy = 310.0, 290.0, 172.0, 112.0
    intr = CameraIntrinsics(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, dist=[])
    markers = [
        ("m_center", [0.25, 0.00, table_z], [1.0, 0.0, 0.0, 1.0], (255, 0, 0)),
        ("m_corner", [0.32, 0.09, table_z], [0.0, 1.0, 0.0, 1.0], (0, 255, 0)),
    ]
    spec_ortho = SceneSpec(
        id="ortho_override",
        table_z=table_z,
        objects=[
            SceneObjectSpec(
                id=name,
                kind="box",
                size_m=[0.014, 0.014, 0.002],
                pose=[xyz[0], xyz[1], xyz[2], 0.0, 0.0, 0.0],
                pose_anchor="bottom",
                rgba=rgba,
                fixed=True,
            )
            for name, xyz, rgba, _ in markers
        ],
    )
    ortho_pack = compile_mujoco_scene_pack(spec_ortho, tmp_path / "ortho_pack")
    world_root = ET.fromstring((ortho_pack / "world.xml").read_text(encoding="utf-8"))
    default_elem = ET.Element("default")
    ET.SubElement(default_elem, "camera", {"projection": "orthographic"})
    world_root.insert(0, default_elem)
    (ortho_pack / "world.xml").write_text(ET.tostring(world_root, encoding="unicode"), encoding="utf-8")

    t_c2w = _make_lookat_c2w([0.05, -0.05, table_z + 0.50], [0.25, 0.0, table_z + 0.001])
    t_w2c = np.linalg.inv(np.asarray(t_c2w, dtype=np.float64))
    pos_mj, xyaxes_mj = opencv_cam_to_mujoco_pos_xyaxes(t_c2w)
    fovy_v = math.degrees(2.0 * math.atan(float(h) / (2.0 * fy)))
    standalone_ortho_xml = build_standalone_verify_xml(
        ortho_pack,
        table_z=table_z,
        extra_cameras=[{"name": "matched_f0", "pos": pos_mj, "xyaxes": xyaxes_mj, "fovy": fovy_v}],
    )
    ortho_model = mujoco.MjModel.from_xml_string(standalone_ortho_xml)
    for cam_name in ("top", "oblique", "matched_f0"):
        cid = ortho_model.camera(cam_name).id
        assert int(ortho_model.cam_projection[cid]) == int(mujoco.mjtProjection.mjPROJ_PERSPECTIVE)

    real_img = np.full((h, w, 3), 210, dtype=np.uint8)
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    for _name, xyz, _rgba, rgb_u8 in markers:
        p_c = (t_w2c @ np.array([xyz[0], xyz[1], xyz[2] + 0.002, 1.0], dtype=np.float64))[:3]
        uv = k_mat @ (p_c / p_c[2])
        cv2.circle(real_img, (int(round(uv[0])), int(round(uv[1]))), 6, rgb_u8, -1)

    bundle_dir = tmp_path / "ortho_bundle"
    (bundle_dir / "frames").mkdir(parents=True)
    Image.fromarray(real_img).save(bundle_dir / "frames" / "f0.png")
    bpath = CaptureBundle(
        table_z=table_z,
        camera_intrinsics=intr,
        frames=[CaptureFrame(id="f0", image_path="frames/f0.png", t_cam_to_world=t_c2w, pose_valid=True)],
    ).save_json(bundle_dir / "bundle.json")

    rep_ortho = verify_scene_pack(
        ortho_pack,
        duration_s=0.1,
        table_z=table_z,
        render_dir=tmp_path / "ortho_renders",
        compare_bundle=bpath,
    )
    assert rep_ortho.ok is True, f"issues={rep_ortho.issues}"
    mr = rep_ortho.matched_renders[0]
    sim_arr = np.asarray(Image.open(mr["sim_path"]).convert("RGB"))
    compare_arr = np.asarray(Image.open(mr["compare_path"]).convert("RGB"))
    real_virt_arr = compare_arr[:, :w]
    for name, _xyz, _rgba, rgb_u8 in markers:
        target = np.array(rgb_u8, dtype=np.int16)
        ys_s, xs_s = np.where(np.linalg.norm(sim_arr.astype(np.int16) - target, axis=2) < 85)
        ys_r, xs_r = np.where(np.linalg.norm(real_virt_arr.astype(np.int16) - target, axis=2) < 65)
        assert len(xs_s) > 0 and len(xs_r) > 0, f"Marker {name} missing"
        err = float(np.linalg.norm(np.array([xs_s.mean(), ys_s.mean()]) - np.array([xs_r.mean(), ys_r.mean()])))
        assert err < 2.0, f"{name}: ortho override error {err:.2f} px >= 2.0 px"

    # M-05: Exclude mjGEOM_PLANE geoms from robot_collision_geoms
    # (a) Plane-only robot_xml must raise ValueError("robot_xml contains no collision geoms")
    plane_only_robot = tmp_path / "plane_only_robot.xml"
    plane_only_robot.write_text(
        '<mujoco><worldbody><geom name="floor" type="plane" size="2 2 0.1" pos="0 0 0"/></worldbody></mujoco>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no collision geoms"):
        verify_scene_pack(ortho_pack, duration_s=0.05, table_z=table_z, robot_xml=plane_only_robot)

    # (b) robot_xml with a floor plane (resting under scene objects at table_z)
    # AND a non-colliding arm link passes cleanly
    plane_plus_arm_robot = tmp_path / "plane_plus_arm_robot.xml"
    plane_plus_arm_robot.write_text(
        '<mujoco><worldbody>'
        '<geom name="robot_floor" type="plane" size="2 2 0.1" pos="0 0 0.02"/>'
        '<body name="arm_link" pos="-0.20 0.0 0.10"><geom name="arm_geom" type="box" size="0.02 0.02 0.02"/></body>'
        "</worldbody></mujoco>",
        encoding="utf-8",
    )
    rep_plane_arm = verify_scene_pack(
        ortho_pack, duration_s=0.05, table_z=table_z, robot_xml=plane_plus_arm_robot
    )
    assert rep_plane_arm.ok is True, f"Unexpected issues: {rep_plane_arm.issues}"
    assert rep_plane_arm.robot_collisions == []


def test_b1_r5_xml_namespace_cam_default_vertical_plane_far_bev_exif_and_missing_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import cv2
    import mujoco
    import numpy as np
    from PIL import Image

    from rebot_companion.real2sim.bev import build_metric_bev
    from rebot_companion.real2sim.compile_mujoco import validate_xml_safe

    # 1. Reject default/prefixed XML namespaces BEFORE ET.fromstring
    def _fail_if_et_called(*_args, **_kwargs):
        raise AssertionError("ET.fromstring must NOT be called on namespaced XML inputs")

    monkeypatch.setattr(ET, "fromstring", _fail_if_et_called)
    with pytest.raises(ValueError, match="namespace"):
        validate_xml_safe('<mujoco xmlns="urn:fixture"><worldbody/></mujoco>')
    with pytest.raises(ValueError, match="namespace"):
        validate_xml_safe('<mujoco><worldbody xmlns:x="urn:fixture"/></mujoco>')
    monkeypatch.undo()

    # 2. Isolate injected matched cameras from <default><camera sensorsize=... focal=... resolution=.../></default>
    table_z = 0.02
    w, h = 320, 240
    fx, fy, cx, cy = 280.0, 260.0, 168.0, 114.0
    intr = CameraIntrinsics(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy, dist=[])
    expected_fovy = math.degrees(2.0 * math.atan(float(h) / (2.0 * fy)))
    markers = [
        ("m_center", [0.25, 0.00, table_z], [1.0, 0.0, 0.0, 1.0], (255, 0, 0)),
        ("m_corner", [0.36, 0.11, table_z], [0.0, 1.0, 0.0, 1.0], (0, 255, 0)),
    ]
    spec_cam = SceneSpec(
        id="cam_default_iso",
        table_z=table_z,
        objects=[
            SceneObjectSpec(
                id=name,
                kind="box",
                size_m=[0.014, 0.014, 0.002],
                pose=[xyz[0], xyz[1], xyz[2], 0.0, 0.0, 0.0],
                pose_anchor="bottom",
                rgba=rgba,
                fixed=True,
            )
            for name, xyz, rgba, _ in markers
        ],
    )
    cam_pack = compile_mujoco_scene_pack(spec_cam, tmp_path / "cam_pack")
    world_root = ET.fromstring((cam_pack / "world.xml").read_text(encoding="utf-8"))
    default_elem = ET.Element("default")
    ET.SubElement(
        default_elem,
        "camera",
        {"sensorsize": "0.01 0.01", "focal": "0.02 0.02", "resolution": "640 360"},
    )
    world_root.insert(0, default_elem)
    (cam_pack / "world.xml").write_text(ET.tostring(world_root, encoding="unicode"), encoding="utf-8")

    t_c2w = _make_lookat_c2w([0.05, -0.05, table_z + 0.50], [0.25, 0.0, table_z + 0.001])
    t_w2c = np.linalg.inv(np.asarray(t_c2w, dtype=np.float64))
    real_img = np.full((h, w, 3), 210, dtype=np.uint8)
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    for _name, xyz, _rgba, rgb_u8 in markers:
        p_c = (t_w2c @ np.array([xyz[0], xyz[1], xyz[2] + 0.002, 1.0], dtype=np.float64))[:3]
        uv = k_mat @ (p_c / p_c[2])
        cv2.circle(real_img, (int(round(uv[0])), int(round(uv[1]))), 6, rgb_u8, -1)

    bundle_dir = tmp_path / "cam_bundle"
    (bundle_dir / "frames").mkdir(parents=True)
    Image.fromarray(real_img).save(bundle_dir / "frames" / "f0.png")
    bpath = CaptureBundle(
        table_z=table_z,
        camera_intrinsics=intr,
        frames=[CaptureFrame(id="f0", image_path="frames/f0.png", t_cam_to_world=t_c2w, pose_valid=True)],
    ).save_json(bundle_dir / "bundle.json")

    seen_models: list[object] = []
    orig_renderer = mujoco.Renderer

    class _SpyRenderer(orig_renderer):
        def __init__(self, model, *args, **kwargs):
            seen_models.append(model)
            super().__init__(model, *args, **kwargs)

    monkeypatch.setattr(mujoco, "Renderer", _SpyRenderer)
    rep_cam = verify_scene_pack(
        cam_pack,
        duration_s=0.05,
        table_z=table_z,
        render_dir=tmp_path / "cam_renders",
        compare_bundle=bpath,
    )
    monkeypatch.undo()
    assert rep_cam.ok is True, f"issues={rep_cam.issues}"
    assert seen_models, "Renderer should have been instantiated"
    m_seen = seen_models[-1]
    cid_matched = mujoco.mj_name2id(m_seen, mujoco.mjtObj.mjOBJ_CAMERA, "matched_f0")
    assert cid_matched >= 0
    assert int(m_seen.cam_projection[cid_matched]) == 0
    assert float(m_seen.cam_fovy[cid_matched]) == pytest.approx(expected_fovy, abs=1e-6)
    assert np.allclose(m_seen.cam_sensorsize[cid_matched], [0.0, 0.0])
    assert np.allclose(m_seen.cam_intrinsic[cid_matched], [0.0, 0.0, 0.0, 0.0])
    for cname in ("top", "oblique"):
        cid_c = mujoco.mj_name2id(m_seen, mujoco.mjtObj.mjOBJ_CAMERA, cname)
        assert float(m_seen.cam_fovy[cid_c]) == pytest.approx(45.0, abs=1e-6)
        assert np.allclose(m_seen.cam_sensorsize[cid_c], [0.0, 0.0])

    mr = rep_cam.matched_renders[0]
    sim_arr = np.asarray(Image.open(mr["sim_path"]).convert("RGB"))
    real_virt_arr = np.asarray(Image.open(mr["compare_path"]).convert("RGB"))[:, :w]
    for name, _xyz, _rgba, rgb_u8 in markers:
        target = np.array(rgb_u8, dtype=np.int16)
        ys_s, xs_s = np.where(np.linalg.norm(sim_arr.astype(np.int16) - target, axis=2) < 85)
        ys_r, xs_r = np.where(np.linalg.norm(real_virt_arr.astype(np.int16) - target, axis=2) < 65)
        assert len(xs_s) > 0 and len(xs_r) > 0, f"Marker {name} missing"
        err = float(np.linalg.norm(np.array([xs_s.mean(), ys_s.mean()]) - np.array([xs_r.mean(), ys_r.mean()])))
        assert err < 2.0, f"{name}: corner projection error {err:.2f} px >= 2.0 px"

    # 3. Vertical robot plane penetrating a scene sphere by 5 mm is NOT skipped and reports collision
    sphere_pack = tmp_path / "sphere_pack"
    sphere_pack.mkdir()
    (sphere_pack / "world.xml").write_text(
        '<mujoco><worldbody>'
        '<body name="obj_sphere" pos="0.115 0.0 0.10">'
        '<geom name="scene_sphere" type="sphere" size="0.02"/>'
        "</body>"
        "</worldbody></mujoco>",
        encoding="utf-8",
    )
    (sphere_pack / "scene.json").write_text(json.dumps({"id": "sphere_pack"}), encoding="utf-8")
    vplane_robot = tmp_path / "vplane_robot.xml"
    vplane_robot.write_text(
        '<mujoco><worldbody>'
        '<geom name="vert_wall" type="plane" size="1 1 0.1" pos="0.10 0.0 0.10" euler="0 90 0"/>'
        "</worldbody></mujoco>",
        encoding="utf-8",
    )
    rep_vplane = verify_scene_pack(sphere_pack, duration_s=0.05, table_z=0.0, robot_xml=vplane_robot)
    assert rep_vplane.ok is False
    assert len(rep_vplane.robot_collisions) >= 1
    assert rep_vplane.robot_collisions[0]["robot_geom"] == "vert_wall"
    assert rep_vplane.robot_collisions[0]["penetration_m"] == pytest.approx(0.005, abs=5e-4)

    # 4. Remove 5.0 m far-clip in bev.py: camera 5.1 m above table produces valid BEV coverage
    high_dir = tmp_path / "high_bev"
    (high_dir / "frames").mkdir(parents=True)
    high_img = np.full((120, 160, 3), (30, 180, 90), dtype=np.uint8)
    Image.fromarray(high_img).save(high_dir / "frames" / "high.png")
    high_intr = CameraIntrinsics(width=160, height=120, fx=200.0, fy=200.0, cx=80.0, cy=60.0, dist=[])
    high_c2w = _make_lookat_c2w([0.0, 0.0, 5.1], [0.0, 0.0, 0.0])
    high_bundle = CaptureBundle(
        table_z=0.0,
        camera_intrinsics=high_intr,
        frames=[CaptureFrame(id="high0", image_path="frames/high.png", t_cam_to_world=high_c2w, pose_valid=True)],
    )
    high_out = high_dir / "bev_high.png"
    high_res = build_metric_bev(
        high_bundle,
        high_dir,
        high_out,
        bounds_xy_m=[-0.4, 0.4, -0.4, 0.4],
        px_per_m=100,
    )
    assert high_res["frames_used"] == ["high0"]
    assert high_out.is_file()

    # 5. Consistent raw pixel orientation across BEV & verify when JPEG carries EXIF 180° orientation tag
    exif_dir = tmp_path / "exif_bundle"
    (exif_dir / "frames").mkdir(parents=True)
    ew, eh = 160, 120
    efx, efy, ecx, ecy = 180.0, 180.0, 80.0, 60.0
    eintr = CameraIntrinsics(width=ew, height=eh, fx=efx, fy=efy, cx=ecx, cy=ecy, dist=[])
    ec2w = _make_lookat_c2w([0.0, 0.0, 0.5], [0.0, 0.0, 0.0])
    ew2c = np.linalg.inv(np.asarray(ec2w, dtype=np.float64))
    # Place a bright red dot at world (0.08, 0.05, 0.0) in raw sensor pixel coordinates
    p_cam = (ew2c @ np.array([0.08, 0.05, 0.0, 1.0], dtype=np.float64))[:3]
    u_raw = int(round(efx * p_cam[0] / p_cam[2] + ecx))
    v_raw = int(round(efy * p_cam[1] / p_cam[2] + ecy))
    raw_arr = np.full((eh, ew, 3), 20, dtype=np.uint8)
    cv2.circle(raw_arr, (u_raw, v_raw), 6, (255, 0, 0), -1)
    exif_im = Image.fromarray(raw_arr)
    exif_data = exif_im.getexif()
    exif_data[0x0112] = 3  # EXIF 180° orientation tag
    exif_jpg = exif_dir / "frames" / "exif180.jpg"
    exif_im.save(exif_jpg, format="JPEG", exif=exif_data)

    ebundle = CaptureBundle(
        table_z=0.0,
        camera_intrinsics=eintr,
        frames=[CaptureFrame(id="e0", image_path="frames/exif180.jpg", t_cam_to_world=ec2w, pose_valid=True)],
    )
    bev_exif_out = exif_dir / "bev_exif.png"
    bev_exif = build_metric_bev(
        ebundle,
        exif_dir,
        bev_exif_out,
        bounds_xy_m=[-0.2, 0.2, -0.2, 0.2],
        px_per_m=200,
        draw_som=False,
        draw_robot_base=False,
    )
    bev_arr = np.asarray(Image.open(bev_exif["output_path"]).convert("RGB"))
    # World (0.08, 0.05) -> BEV pixel u = (0.08 - (-0.2))*200 = 56, v = (0.2 - 0.05)*200 = 30
    u_bev = int(round((0.08 - (-0.2)) * 200))
    v_bev = int(round((0.2 - 0.05) * 200))
    # Verify red peak in BEV matches world (0.08, 0.05) and NOT the 180°-flipped (-0.08, -0.05)
    patch_pos = bev_arr[v_bev - 1 : v_bev + 2, u_bev - 1 : u_bev + 2]
    u_flip = int(round((-0.08 - (-0.2)) * 200))
    v_flip = int(round((0.2 - (-0.05)) * 200))
    patch_flip = bev_arr[v_flip - 1 : v_flip + 2, u_flip - 1 : u_flip + 2]
    assert patch_pos[:, :, 0].mean() > 200 and patch_pos[:, :, 1].mean() < 60
    assert patch_flip[:, :, 0].mean() < 60

    # And verify_scene_pack's resampled real_virt places the red dot at the same raw location (not flipped)
    exif_pack = compile_mujoco_scene_pack(SceneSpec(id="exif_pack", table_z=0.0, objects=[]), tmp_path / "exif_pack")
    rep_exif = verify_scene_pack(
        exif_pack,
        duration_s=0.05,
        table_z=0.0,
        render_dir=tmp_path / "exif_renders",
        compare_bundle=ebundle.save_json(exif_dir / "bundle.json"),
    )
    assert rep_exif.ok is True, f"issues={rep_exif.issues}"
    real_virt_exif = np.asarray(Image.open(rep_exif.matched_renders[0]["compare_path"]).convert("RGB"))[:, :ew]
    ys_ex, xs_ex = np.where((real_virt_exif[:, :, 0] > 180) & (real_virt_exif[:, :, 1] < 60))
    assert len(xs_ex) > 0
    assert abs(float(xs_ex.mean()) - float(u_raw)) < 2.0
    assert abs(float(ys_ex.mean()) - float(v_raw)) < 2.0

    # 6. Missing or corrupt compare_bundle frames return VerifyReport(ok=False)
    # cleanly while keeping traversal ValueError
    miss_dir = tmp_path / "miss_bundle"
    (miss_dir / "frames").mkdir(parents=True)
    miss_bpath = CaptureBundle(
        table_z=0.0,
        camera_intrinsics=eintr,
        frames=[CaptureFrame(id="m0", image_path="frames/does_not_exist.png", t_cam_to_world=ec2w, pose_valid=True)],
    ).save_json(miss_dir / "bundle.json")
    rep_miss = verify_scene_pack(
        exif_pack,
        duration_s=0.05,
        table_z=0.0,
        render_dir=tmp_path / "miss_renders",
        compare_bundle=miss_bpath,
    )
    assert rep_miss.ok is False
    assert any("not found" in iss.lower() for iss in rep_miss.issues)

    corrupt_dir = tmp_path / "corrupt_bundle"
    (corrupt_dir / "frames").mkdir(parents=True)
    (corrupt_dir / "frames" / "bad.png").write_bytes(b"not-a-valid-png-payload")
    corrupt_bpath = CaptureBundle(
        table_z=0.0,
        camera_intrinsics=eintr,
        frames=[CaptureFrame(id="c0", image_path="frames/bad.png", t_cam_to_world=ec2w, pose_valid=True)],
    ).save_json(corrupt_dir / "bundle.json")
    rep_corrupt = verify_scene_pack(
        exif_pack,
        duration_s=0.05,
        table_z=0.0,
        render_dir=tmp_path / "corrupt_renders",
        compare_bundle=corrupt_bpath,
    )
    assert rep_corrupt.ok is False
    assert any("decode" in iss.lower() for iss in rep_corrupt.issues)

    # Escaping symlink still raises ValueError
    outside_img = tmp_path / "outside.png"
    Image.fromarray(raw_arr).save(outside_img)
    trav_dir = tmp_path / "trav_bundle"
    (trav_dir / "frames").mkdir(parents=True)
    (trav_dir / "frames" / "escape.png").symlink_to(outside_img)
    trav_bpath = CaptureBundle(
        table_z=0.0,
        camera_intrinsics=eintr,
        frames=[CaptureFrame(id="t0", image_path="frames/escape.png", t_cam_to_world=ec2w, pose_valid=True)],
    ).save_json(trav_dir / "bundle.json")
    with pytest.raises(ValueError, match="escapes"):
        verify_scene_pack(
            exif_pack,
            duration_s=0.05,
            table_z=0.0,
            render_dir=tmp_path / "trav_renders",
            compare_bundle=trav_bpath,
        )


# ---- Phase C tests: Composite rigid bodies & authoritative WASM validation ---------


def _analytical_rx_ry_rz(r: float, p: float, y: float):
    import numpy as np

    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(r), -math.sin(r)], [0.0, math.sin(r), math.cos(r)]])
    ry = np.array([[math.cos(p), 0.0, math.sin(p)], [0.0, 1.0, 0.0], [-math.sin(p), 0.0, math.cos(p)]])
    rz = np.array([[math.cos(y), -math.sin(y), 0.0], [math.sin(y), math.cos(y), 0.0], [0.0, 0.0, 1.0]])
    return rx @ ry @ rz


def test_c1_composite_parallel_axis_inertia_rotation_and_settle(tmp_path: Path):
    import mujoco
    import numpy as np

    total_mass = 1.6
    p0_pos = [0.03, -0.02, 0.025]
    p0_euler = [0.4, -0.3, 0.7]
    p0_size = [0.08, 0.05, 0.03]  # box

    p1_pos = [-0.04, 0.05, 0.06]
    p1_euler = [-0.2, 0.5, -0.4]
    p1_size = [0.05, 0.05, 0.09]  # cylinder: r = 0.025, h = 0.09

    comp_obj = SceneObjectSpec(
        id="l_bracket",
        kind="composite",
        pose=[0.25, 0.05, 0.0, 0.0, 0.0, 0.0],
        pose_anchor="bottom",
        mass_kg=total_mass,
        parts=[
            CompositePartSpec(
                name="base_plate",
                shape="box",
                pos=p0_pos,
                euler_rad=p0_euler,
                size_m=p0_size,
                mass_ratio=0.25,
                rgba=[0.8, 0.2, 0.2, 1.0],
            ),
            CompositePartSpec(
                name="upright_post",
                shape="cylinder",
                pos=p1_pos,
                euler_rad=p1_euler,
                size_m=p1_size,
                mass_ratio=0.75,
                rgba=[0.2, 0.4, 0.8, 1.0],
            ),
        ],
    )
    spec = SceneSpec(id="composite_inertia_test", objects=[comp_obj])
    roundtrip = SceneSpec.from_dict(spec.to_dict())
    assert roundtrip.to_dict() == spec.to_dict()

    pack_dir = compile_mujoco_scene_pack(spec, tmp_path / "pack_comp")
    manifest = validate_rebot_scene_pack(pack_dir, wasm_compat=True)
    assert manifest.objects[0]["geom"] == "l_bracket_base_plate"

    model = mujoco.MjModel.from_xml_string((pack_dir / "world.xml").read_text(encoding="utf-8"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Analytical COM & parallel-axis inertia tensor
    m0 = total_mass * 0.25
    m1 = total_mass * 0.75
    c0 = np.array(p0_pos, dtype=np.float64)
    c1 = np.array(p1_pos, dtype=np.float64)
    c_total = (m0 * c0 + m1 * c1) / total_mass

    r0 = _analytical_rx_ry_rz(*p0_euler)
    r1 = _analytical_rx_ry_rz(*p1_euler)

    lx0, ly0, lz0 = p0_size
    i0_local = np.diag(
        [
            m0 * (ly0**2 + lz0**2) / 12.0,
            m0 * (lx0**2 + lz0**2) / 12.0,
            m0 * (lx0**2 + ly0**2) / 12.0,
        ]
    )
    rad1 = 0.25 * (p1_size[0] + p1_size[1])
    h1 = p1_size[2]
    i1_xy = m1 * (3.0 * rad1**2 + h1**2) / 12.0
    i1_z = 0.5 * m1 * rad1**2
    i1_local = np.diag([i1_xy, i1_xy, i1_z])

    d0 = c0 - c_total
    d1 = c1 - c_total
    i_total = (
        r0 @ i0_local @ r0.T
        + m0 * (float(d0 @ d0) * np.eye(3) - np.outer(d0, d0))
        + r1 @ i1_local @ r1.T
        + m1 * (float(d1 @ d1) * np.eye(3) - np.outer(d1, d1))
    )

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_bracket")
    assert body_id > 0
    assert float(model.body_mass[body_id]) == pytest.approx(total_mass, abs=1e-6)
    assert np.allclose(model.body_ipos[body_id], c_total, atol=1e-6)

    q_flat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(q_flat, model.body_iquat[body_id])
    r_inert = q_flat.reshape(3, 3)
    i_reconstructed = r_inert @ np.diag(model.body_inertia[body_id]) @ r_inert.T
    assert i_reconstructed[0, 0] == pytest.approx(i_total[0, 0], abs=1e-6)
    assert i_reconstructed[1, 1] == pytest.approx(i_total[1, 1], abs=1e-6)
    assert i_reconstructed[2, 2] == pytest.approx(i_total[2, 2], abs=1e-6)
    assert i_reconstructed[0, 1] == pytest.approx(i_total[0, 1], abs=1e-6)
    assert i_reconstructed[0, 2] == pytest.approx(i_total[0, 2], abs=1e-6)
    assert i_reconstructed[1, 2] == pytest.approx(i_total[1, 2], abs=1e-6)

    g0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "l_bracket_base_plate")
    g1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "l_bracket_upright_post")
    assert np.allclose(data.geom_xmat[g0].reshape(3, 3), r0, atol=1e-5)
    assert np.allclose(data.geom_xmat[g1].reshape(3, 3), r1, atol=1e-5)

    # Gravity settle with a stable table-resting composite T-block
    stable_comp = SceneObjectSpec(
        id="t_block",
        kind="composite",
        pose=[0.22, -0.05, 0.0, 0.0, 0.0, 0.3],
        pose_anchor="bottom",
        mass_kg=0.25,
        parts=[
            CompositePartSpec(name="foot", shape="box", pos=[0.0, 0.0, 0.01], size_m=[0.10, 0.08, 0.02]),
            CompositePartSpec(name="stem", shape="cylinder", pos=[0.0, 0.0, 0.045], size_m=[0.03, 0.03, 0.05]),
        ],
    )
    settle_pack = compile_mujoco_scene_pack(
        SceneSpec(id="comp_settle", objects=[stable_comp]),
        tmp_path / "pack_settle",
    )
    rep = verify_scene_pack(settle_pack, duration_s=1.0, table_z=0.0)
    assert rep.ok is True, f"issues={rep.issues}"
    assert len(rep.bodies) == 1
    assert rep.bodies[0].displacement_m < 0.02


def test_c1_composite_validation_and_pose_anchor_center(tmp_path: Path):
    import mujoco

    # Mixed mass_ratio (one set, one None) raises ValueError
    with pytest.raises(ValueError, match="mass_ratio"):
        SceneObjectSpec(
            id="mixed_ratio",
            kind="composite",
            parts=[
                CompositePartSpec(
                    name="a",
                    shape="box",
                    pos=[0.0, 0.0, 0.02],
                    size_m=[0.04, 0.04, 0.04],
                    mass_ratio=0.5,
                ),
                CompositePartSpec(name="b", shape="box", pos=[0.0, 0.0, 0.06], size_m=[0.04, 0.04, 0.04]),
            ],
        )

    # Empty parts, >32 parts, duplicate part names, parts on non-composite rejected
    with pytest.raises(ValueError, match="1..32"):
        SceneObjectSpec(id="empty_comp", kind="composite", parts=[])
    with pytest.raises(ValueError, match="1..32"):
        SceneObjectSpec(
            id="too_many",
            kind="composite",
            parts=[
                CompositePartSpec(name=f"p{i}", shape="box", pos=[0.0, 0.0, 0.02], size_m=[0.02, 0.02, 0.02])
                for i in range(33)
            ],
        )
    with pytest.raises(ValueError, match="duplicate part name"):
        SceneObjectSpec(
            id="dup_parts",
            kind="composite",
            parts=[
                CompositePartSpec(name="p", shape="box", pos=[0.0, 0.0, 0.02], size_m=[0.02, 0.02, 0.02]),
                CompositePartSpec(name="p", shape="cylinder", pos=[0.0, 0.0, 0.05], size_m=[0.02, 0.02, 0.02]),
            ],
        )
    with pytest.raises(ValueError, match="cannot specify parts"):
        SceneObjectSpec(
            id="box_with_parts",
            kind="box",
            parts=[CompositePartSpec(name="p", shape="box", pos=[0.0, 0.0, 0.02], size_m=[0.02, 0.02, 0.02])],
        )

    # Non-positive-definite inertia (eigenvalue < 1e-7) rejected at compile time
    tiny_comp = SceneObjectSpec(
        id="tiny_comp",
        kind="composite",
        mass_kg=1e-4,
        parts=[CompositePartSpec(name="p", shape="box", pos=[0.0, 0.0, 0.001], size_m=[0.002, 0.002, 0.002])],
    )
    with pytest.raises(ValueError, match="positive-definite"):
        compile_mujoco_scene_pack(SceneSpec(id="tiny_scene", objects=[tiny_comp]), tmp_path / "tiny_pack")

    # pose_anchor="center" shifts by -mid_z so world part centers match pose_anchor="bottom"
    # Part goes from z=0.02..0.06 and z=0.06..0.14 => mid_z = 0.5*(0.02 + 0.14) = 0.08
    parts = [
        CompositePartSpec(name="low", shape="box", pos=[0.0, 0.0, 0.04], size_m=[0.04, 0.04, 0.04]),
        CompositePartSpec(name="high", shape="box", pos=[0.0, 0.0, 0.10], size_m=[0.04, 0.04, 0.08]),
    ]
    pack_bot = compile_mujoco_scene_pack(
        SceneSpec(
            id="anc_bot",
            objects=[
                SceneObjectSpec(
                    id="c",
                    kind="composite",
                    pose=[0.2, 0.0, 0.0, 0, 0, 0],
                    pose_anchor="bottom",
                    parts=parts,
                )
            ],
        ),
        tmp_path / "pack_bot",
    )
    pack_ctr = compile_mujoco_scene_pack(
        SceneSpec(
            id="anc_ctr",
            objects=[
                SceneObjectSpec(
                    id="c",
                    kind="composite",
                    pose=[0.2, 0.0, 0.08, 0, 0, 0],
                    pose_anchor="center",
                    parts=parts,
                )
            ],
        ),
        tmp_path / "pack_ctr",
    )
    m_bot = mujoco.MjModel.from_xml_string((pack_bot / "world.xml").read_text(encoding="utf-8"))
    d_bot = mujoco.MjData(m_bot)
    mujoco.mj_forward(m_bot, d_bot)
    m_ctr = mujoco.MjModel.from_xml_string((pack_ctr / "world.xml").read_text(encoding="utf-8"))
    d_ctr = mujoco.MjData(m_ctr)
    mujoco.mj_forward(m_ctr, d_ctr)
    assert d_bot.geom_xpos[0][2] == pytest.approx(d_ctr.geom_xpos[0][2], abs=1e-6)
    assert d_bot.geom_xpos[1][2] == pytest.approx(d_ctr.geom_xpos[1][2], abs=1e-6)


def test_c2_wasm_compat_scan_authoritative_validation_and_atomic_staging(tmp_path: Path):
    import numpy as np
    from PIL import Image

    from rebot_companion.real2sim.cli import main as real2sim_cli_main

    # 1. Textured mesh with wasm_compat=True strips mtllib/textures and caps hulls <= 8
    bars = [trimesh.creation.box(extents=[120.0, 20.0, 15.0])]
    bars[0].apply_translation([0.0, -25.0, 7.5])
    for idx in range(5):
        tooth = trimesh.creation.box(extents=[14.0, 40.0, 15.0])
        tooth.apply_translation([-48.0 + idx * 24.0, 5.0, 7.5])
        bars.append(tooth)
    comb = trimesh.util.concatenate(bars)
    uv = np.full((len(comb.vertices), 2), 0.5, dtype=np.float64)
    img = Image.new("RGB", (8, 8), (200, 100, 50))
    comb.visual = trimesh.visual.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.SimpleMaterial(image=img),
    )
    textured_comb_obj = tmp_path / "textured_comb.obj"
    comb.export(str(textured_comb_obj), include_normals=True, include_texture=True)

    assets_root = tmp_path / "assets"
    meta_wasm = scan_to_sim_asset(
        textured_comb_obj,
        assets_root,
        asset_id="comb_wasm",
        unit="mm",
        coacd_max_hulls=16,
        preserve_texture=True,
        wasm_compat=True,
    )
    assert meta_wasm.material_file is None
    assert meta_wasm.texture_file is None
    assert len(meta_wasm.collision_meshes) <= 8
    vis_text = (assets_root / "comb_wasm" / "visual.obj").read_text(encoding="utf-8")
    assert "mtllib" not in vis_text.lower()
    assert not (assets_root / "comb_wasm" / "material.mtl").exists()

    # Non-wasm textured asset is rejected by compile_mujoco_scene_pack(..., wasm_compat=True)
    meta_tex = scan_to_sim_asset(
        textured_comb_obj,
        assets_root,
        asset_id="comb_tex",
        unit="mm",
        collision_method="convex_hull",
        preserve_texture=True,
        wasm_compat=False,
    )
    assert meta_tex.material_file is not None
    with pytest.raises(ValueError, match="mtllib"):
        compile_mujoco_scene_pack(
            SceneSpec(
                id="bad_tex_scene",
                objects=[SceneObjectSpec(id="o", kind="asset", asset_id="comb_tex", pose=[0.2, 0.0, 0.0, 0, 0, 0])],
            ),
            tmp_path / "bad_tex_pack",
            asset_library_dir=assets_root,
            wasm_compat=True,
        )

    # 2. Helper to create clean 6-mesh (1 visual + 5 hulls) and 8-mesh (1 visual + 7 hulls) assets
    def _make_n_hull_asset(asset_id: str, n_hulls: int) -> None:
        adir = assets_root / asset_id
        (adir / "collision").mkdir(parents=True, exist_ok=True)
        box_m = trimesh.creation.box(extents=[0.04, 0.04, 0.04])
        box_m.apply_translation([0.0, 0.0, 0.02])
        obj_txt = box_m.export(file_type="obj", include_normals=True, include_texture=False)
        (adir / "visual.obj").write_text(obj_txt, encoding="utf-8")
        cols = []
        for hidx in range(n_hulls):
            rel = f"collision/hull_{hidx:02d}.obj"
            (adir / rel).write_text(obj_txt, encoding="utf-8")
            cols.append(rel)
        AssetMeta(
            id=asset_id,
            size_m=[0.04, 0.04, 0.04],
            mass_kg=0.1,
            visual_mesh="visual.obj",
            collision_meshes=cols,
        ).save_json(adir / "asset.json")

    for k in range(3):
        _make_n_hull_asset(f"six_mesh_{k}", 5)  # 1 + 5 = 6 meshes each (individually valid!)
    for k in range(2):
        _make_n_hull_asset(f"eight_mesh_{k}", 7)  # 1 + 7 = 8 meshes each

    # Exact-limit pack: 2 * 8 = 16 meshes passes validate_rebot_scene_pack(..., wasm_compat=True)
    ok_spec = SceneSpec(
        id="exact_16",
        objects=[
            SceneObjectSpec(id="a0", kind="asset", asset_id="eight_mesh_0", pose=[0.2, -0.1, 0.0, 0, 0, 0]),
            SceneObjectSpec(id="a1", kind="asset", asset_id="eight_mesh_1", pose=[0.2, 0.1, 0.0, 0, 0, 0]),
        ],
    )
    ok_pack = compile_mujoco_scene_pack(
        ok_spec,
        tmp_path / "target_pack",
        asset_library_dir=assets_root,
        wasm_compat=True,
        pre_publish_validator=lambda p: validate_rebot_scene_pack(p, wasm_compat=True),
    )
    ok_manifest = validate_rebot_scene_pack(ok_pack, wasm_compat=True)
    assert ok_manifest.id == "exact_16"

    # Snapshot every file in target_pack to assert byte-for-byte preservation on failure
    def _snapshot_bytes(root_dir: Path) -> dict[str, bytes]:
        return {
            p.relative_to(root_dir).as_posix(): p.read_bytes()
            for p in sorted(root_dir.rglob("*"))
            if p.is_file()
        }

    before_snapshot = _snapshot_bytes(ok_pack)

    # Multi-asset pack exceeding 16 meshes (3 * 6 = 18 meshes) fails validation & leaves existing pack untouched
    over_spec = SceneSpec(
        id="over_18",
        objects=[
            SceneObjectSpec(id="s0", kind="asset", asset_id="six_mesh_0", pose=[0.2, -0.15, 0.0, 0, 0, 0]),
            SceneObjectSpec(id="s1", kind="asset", asset_id="six_mesh_1", pose=[0.2, 0.0, 0.0, 0, 0, 0]),
            SceneObjectSpec(id="s2", kind="asset", asset_id="six_mesh_2", pose=[0.2, 0.15, 0.0, 0, 0, 0]),
        ],
    )
    over_unvalidated = compile_mujoco_scene_pack(
        over_spec,
        tmp_path / "over_unvalidated",
        asset_library_dir=assets_root,
        wasm_compat=False,
    )
    with pytest.raises(ValueError, match="16 mesh"):
        validate_rebot_scene_pack(over_unvalidated, wasm_compat=True)

    # Attempting to overwrite ok_pack via CLI `build --wasm-compat` must fail and leave ok_pack untouched
    over_spec_path = over_spec.save_json(tmp_path / "over_spec.json")
    rc_fail = real2sim_cli_main(
        [
            "build",
            "--spec",
            str(over_spec_path),
            "--assets",
            str(assets_root),
            "--output",
            str(ok_pack),
            "--wasm-compat",
        ]
    )
    assert rc_fail == 2
    assert _snapshot_bytes(ok_pack) == before_snapshot

    # CLI `scan2sim --wasm-compat` and `build --wasm-compat` succeed on valid inputs
    cli_assets = tmp_path / "cli_assets"
    rc_scan = real2sim_cli_main(
        [
            "scan2sim",
            str(textured_comb_obj),
            "--output-root",
            str(cli_assets),
            "--id",
            "cli_comb",
            "--unit",
            "mm",
            "--max-hulls",
            "16",
            "--wasm-compat",
        ]
    )
    assert rc_scan == 0
    cli_meta = AssetMeta.load_json(cli_assets / "cli_comb" / "asset.json")
    assert cli_meta.material_file is None
    assert len(cli_meta.collision_meshes) <= 8

    ok_spec_path = ok_spec.save_json(tmp_path / "ok_spec.json")
    cli_pack = tmp_path / "cli_pack"
    rc_build = real2sim_cli_main(
        [
            "build",
            "--spec",
            str(ok_spec_path),
            "--assets",
            str(assets_root),
            "--output",
            str(cli_pack),
            "--wasm-compat",
        ]
    )
    assert rc_build == 0
    assert validate_rebot_scene_pack(cli_pack, wasm_compat=True).id == "exact_16"


# ---- Phase C R1 Review Fixes Verification Tests ------------------------------------


def test_c_r1_output_dir_safety_symlink_unmanaged_and_zero_enoent_rebuild(tmp_path: Path):
    import os

    spec1 = SceneSpec(
        id="rebuild_v1",
        objects=[SceneObjectSpec(id="box1", kind="box", size_m=[0.04, 0.04, 0.04], pose=[0.2, 0, 0, 0, 0, 0])],
    )

    # (a) Existing output_dir with unrelated notes.txt is rejected and notes.txt is untouched
    unmanaged_dir = tmp_path / "unmanaged_out"
    unmanaged_dir.mkdir()
    notes = unmanaged_dir / "notes.txt"
    notes.write_text("do not delete me", encoding="utf-8")
    with pytest.raises(ValueError, match="unmanaged entry"):
        compile_mujoco_scene_pack(spec1, unmanaged_dir)
    assert notes.read_text(encoding="utf-8") == "do not delete me"
    assert not (unmanaged_dir / "scene.json").exists()

    # Unknown subdirectory (.git) is also rejected without touching it
    git_dir = tmp_path / "git_out"
    (git_dir / ".git").mkdir(parents=True)
    head_file = git_dir / ".git" / "HEAD"
    head_file.write_text("ref: refs/heads/main\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unmanaged entry"):
        compile_mujoco_scene_pack(spec1, git_dir)
    assert head_file.read_text(encoding="utf-8") == "ref: refs/heads/main\n"

    # (b) Symlink output_dir is rejected with target untouched
    real_target = tmp_path / "real_target"
    real_target.mkdir()
    sentinel = real_target / "keep.txt"
    sentinel.write_text("target_intact", encoding="utf-8")
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(real_target)
    with pytest.raises(ValueError, match="symlink"):
        compile_mujoco_scene_pack(spec1, sym_out)
    assert sentinel.read_text(encoding="utf-8") == "target_intact"
    assert not (real_target / "scene.json").exists()

    # (c) Successful rebuild updates pack while preserving directory mode and pruning obsolete meshes
    assets_root = tmp_path / "assets"
    for aid in ("asset_a", "asset_b"):
        adir = assets_root / aid
        (adir / "collision").mkdir(parents=True)
        obj_txt = trimesh.creation.box([0.04, 0.04, 0.04]).export(
            file_type="obj", include_normals=True, include_texture=False
        )
        (adir / "visual.obj").write_text(obj_txt, encoding="utf-8")
        (adir / "collision" / "hull_00.obj").write_text(obj_txt, encoding="utf-8")
        AssetMeta(
            id=aid,
            size_m=[0.04, 0.04, 0.04],
            mass_kg=0.1,
            visual_mesh="visual.obj",
            collision_meshes=["collision/hull_00.obj"],
        ).save_json(adir / "asset.json")

    pack_dir = tmp_path / "rebuild_pack"
    compile_mujoco_scene_pack(
        SceneSpec(
            id="pack_a",
            objects=[SceneObjectSpec(id="obj_a", kind="asset", asset_id="asset_a", pose=[0.2, 0, 0, 0, 0, 0])],
        ),
        pack_dir,
        asset_library_dir=assets_root,
    )
    os.chmod(pack_dir, 0o750)
    assert (pack_dir / "meshes" / "asset_a_visual.obj").is_file()

    compile_mujoco_scene_pack(
        SceneSpec(
            id="pack_b",
            objects=[SceneObjectSpec(id="obj_b", kind="asset", asset_id="asset_b", pose=[0.2, 0, 0, 0, 0, 0])],
        ),
        pack_dir,
        asset_library_dir=assets_root,
    )
    assert (pack_dir.stat().st_mode & 0o777) == 0o750
    assert (pack_dir / "meshes" / "asset_b_visual.obj").is_file()
    assert not (pack_dir / "meshes" / "asset_a_visual.obj").exists()
    assert json.loads((pack_dir / "scene.json").read_text(encoding="utf-8"))["id"] == "pack_b"


def test_c_r1_builtin_wasm_checks_bounded_reader_and_inline_mesh_ban(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import os

    import rebot_companion.real2sim.compile_mujoco as compile_mod
    from rebot_companion.real2sim.compile_mujoco import _read_pack_files_bounded

    assets_root = tmp_path / "assets"

    def _make_asset(aid: str, n_hulls: int) -> None:
        adir = assets_root / aid
        (adir / "collision").mkdir(parents=True, exist_ok=True)
        txt = trimesh.creation.box([0.04, 0.04, 0.04]).export(
            file_type="obj", include_normals=True, include_texture=False
        )
        (adir / "visual.obj").write_text(txt, encoding="utf-8")
        cols = []
        for idx in range(n_hulls):
            rel = f"collision/hull_{idx:02d}.obj"
            (adir / rel).write_text(txt, encoding="utf-8")
            cols.append(rel)
        AssetMeta(
            id=aid, size_m=[0.04, 0.04, 0.04], mass_kg=0.1, visual_mesh="visual.obj", collision_meshes=cols
        ).save_json(adir / "asset.json")

    for i in range(3):
        _make_asset(f"six_{i}", 5)
    for i in range(2):
        _make_asset(f"eight_{i}", 7)

    # Without pre_publish_validator: exact 16-mesh pack passes
    ok_spec = SceneSpec(
        id="builtin_16",
        objects=[
            SceneObjectSpec(id="a0", kind="asset", asset_id="eight_0", pose=[0.2, -0.1, 0, 0, 0, 0]),
            SceneObjectSpec(id="a1", kind="asset", asset_id="eight_1", pose=[0.2, 0.1, 0, 0, 0, 0]),
        ],
    )
    ok_pack = compile_mujoco_scene_pack(
        ok_spec, tmp_path / "ok_16", asset_library_dir=assets_root, wasm_compat=True
    )
    assert (ok_pack / "scene.json").is_file()

    # Without pre_publish_validator: 18-mesh pack is rejected
    over_18_spec = SceneSpec(
        id="builtin_18",
        objects=[
            SceneObjectSpec(id="s0", kind="asset", asset_id="six_0", pose=[0.2, -0.15, 0, 0, 0, 0]),
            SceneObjectSpec(id="s1", kind="asset", asset_id="six_1", pose=[0.2, 0.0, 0, 0, 0, 0]),
            SceneObjectSpec(id="s2", kind="asset", asset_id="six_2", pose=[0.2, 0.15, 0, 0, 0, 0]),
        ],
    )
    with pytest.raises(ValueError, match="16 mesh"):
        compile_mujoco_scene_pack(
            over_18_spec, tmp_path / "fail_18", asset_library_dir=assets_root, wasm_compat=True
        )
    assert not (tmp_path / "fail_18").exists()

    # Without pre_publish_validator: oversized world.xml (> 512 KiB) is rejected
    many_boxes = [
        SceneObjectSpec(
            id=f"box_{idx:04d}",
            kind="box",
            size_m=[0.02, 0.02, 0.02],
            pose=[0.2 + 0.001 * (idx % 10), 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        for idx in range(2500)
    ]
    with pytest.raises(ValueError, match="exceeds limit"):
        compile_mujoco_scene_pack(
            SceneSpec(id="oversized_xml", objects=many_boxes),
            tmp_path / "fail_xml",
            wasm_compat=True,
        )
    assert not (tmp_path / "fail_xml").exists()

    # Inline <mesh vertex=...> rejected in BOTH compile_mujoco_scene_pack(..., wasm_compat=True) and adapter
    inline_xml = (
        '<mujoco model="inline_bad"><asset><mesh name="m" vertex="0 0 0 1 0 0 0 1 0"/></asset>'
        '<worldbody><body name="b" pos="0.2 0 0.02"><geom name="b" type="mesh" mesh="m"/></body></worldbody></mujoco>\n'
    )
    monkeypatch.setattr(compile_mod, "_indent_xml", lambda _root: inline_xml)
    with pytest.raises(ValueError, match="inline <mesh vertex=...>"):
        compile_mujoco_scene_pack(
            SceneSpec(id="inline_bad", objects=[]),
            tmp_path / "fail_inline",
            wasm_compat=True,
        )
    monkeypatch.undo()
    assert not (tmp_path / "fail_inline").exists()

    inline_pack = tmp_path / "inline_pack_dir"
    inline_pack.mkdir()
    (inline_pack / "world.xml").write_text(inline_xml, encoding="utf-8")
    (inline_pack / "scene.json").write_text(
        json.dumps({"id": "inline_bad", "name": "inline_bad", "world_xml": "world.xml", "objects": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="inline <mesh vertex=...>"):
        validate_rebot_scene_pack(inline_pack, wasm_compat=True)

    # _read_pack_files_bounded rejects symlinks, FIFOs, single-file cap, and cumulative cap
    sym_pack = tmp_path / "sym_pack"
    sym_pack.mkdir()
    (sym_pack / "a.txt").write_text("hi", encoding="utf-8")
    (sym_pack / "link.txt").symlink_to(sym_pack / "a.txt")
    with pytest.raises(ValueError, match="Symlink"):
        _read_pack_files_bounded(sym_pack)

    fifo_pack = tmp_path / "fifo_pack"
    fifo_pack.mkdir()
    os.mkfifo(fifo_pack / "pipe.txt")
    with pytest.raises(ValueError, match="Non-regular"):
        _read_pack_files_bounded(fifo_pack)

    cap_pack = tmp_path / "cap_pack"
    cap_pack.mkdir()
    (cap_pack / "a.bin").write_bytes(b"x" * 60)
    (cap_pack / "b.bin").write_bytes(b"y" * 60)
    with pytest.raises(ValueError, match="total size exceeds"):
        _read_pack_files_bounded(cap_pack, max_total_bytes=100)


def test_c_r1_fullinertia_precision_and_mass_ratio_overflow(tmp_path: Path):
    import mujoco
    import numpy as np

    # M5: 100 kg thin box rotated 45 deg keeps SPD >= 1e-7 after .17g round-trip
    thin_obj = SceneObjectSpec(
        id="thin_plate",
        kind="composite",
        pose=[0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
        mass_kg=100.0,
        parts=[
            CompositePartSpec(
                name="blade",
                shape="box",
                pos=[0.0, 0.0, 0.005],
                euler_rad=[0.0, 0.0, math.pi / 4.0],
                size_m=[0.5, 0.0002, 0.0002],
            )
        ],
    )
    thin_pack = compile_mujoco_scene_pack(SceneSpec(id="thin_100kg", objects=[thin_obj]), tmp_path / "thin_pack")
    xml_text = (thin_pack / "world.xml").read_text(encoding="utf-8")
    m_thin = mujoco.MjModel.from_xml_string(xml_text)
    bid = mujoco.mj_name2id(m_thin, mujoco.mjtObj.mjOBJ_BODY, "thin_plate")
    assert float(m_thin.body_inertia[bid].min()) >= 1e-7

    # m5: [1e308, 1e308] mass ratios normalize cleanly to [0.5, 0.5] without overflow
    huge_obj = SceneObjectSpec(
        id="huge_ratio",
        kind="composite",
        pose=[0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
        mass_kg=2.0,
        parts=[
            CompositePartSpec(
                name="left",
                shape="box",
                pos=[-0.05, 0.0, 0.02],
                size_m=[0.04, 0.04, 0.04],
                mass_ratio=1e308,
            ),
            CompositePartSpec(
                name="right",
                shape="box",
                pos=[0.05, 0.0, 0.02],
                size_m=[0.04, 0.04, 0.04],
                mass_ratio=1e308,
            ),
        ],
    )
    huge_pack = compile_mujoco_scene_pack(SceneSpec(id="huge_ratio_scene", objects=[huge_obj]), tmp_path / "huge_pack")
    m_huge = mujoco.MjModel.from_xml_string((huge_pack / "world.xml").read_text(encoding="utf-8"))
    bid_huge = mujoco.mj_name2id(m_huge, mujoco.mjtObj.mjOBJ_BODY, "huge_ratio")
    assert float(m_huge.body_mass[bid_huge]) == pytest.approx(2.0, abs=1e-9)
    assert np.allclose(m_huge.body_ipos[bid_huge], [0.0, 0.0, 0.02], atol=1e-9)


def test_c_r1_cylinder_equal_xy_coacd_cap_rescan_cleanup_and_geom_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import sys
    import types

    import numpy as np
    from PIL import Image

    # M6: unequal XY diameters on composite cylinder rejected
    with pytest.raises(ValueError, match="equal XY diameters"):
        CompositePartSpec(name="oval", shape="cylinder", pos=[0.0, 0.0, 0.05], size_m=[0.04, 0.06, 0.09])

    # M7: coacd returning >8 hulls in wasm_compat=True never truncates
    src_obj = tmp_path / "cube.obj"
    trimesh.creation.box([0.05, 0.05, 0.05]).export(src_obj)

    fake_hull_v = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.02]], dtype=np.float64)
    fake_hull_f = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], dtype=np.int32)
    fake_coacd = types.ModuleType("coacd")
    fake_coacd.Mesh = lambda vs, fs: (vs, fs)
    fake_coacd.run_coacd = lambda *_args, **_kwargs: [(fake_hull_v, fake_hull_f) for _ in range(10)]
    monkeypatch.setitem(sys.modules, "coacd", fake_coacd)

    assets_root = tmp_path / "coacd_assets"
    with pytest.raises(ValueError, match="exceeding limit 8"):
        scan_to_sim_asset(
            src_obj,
            assets_root,
            asset_id="too_many_hulls",
            unit="m",
            collision_method="coacd",
            wasm_compat=True,
        )

    meta_auto = scan_to_sim_asset(
        src_obj,
        assets_root,
        asset_id="auto_fallback",
        unit="m",
        collision_method="auto",
        wasm_compat=True,
    )
    assert meta_auto.convex_method == "convex_hull"
    assert len(meta_auto.collision_meshes) == 1
    monkeypatch.undo()

    # m2: rescanning same asset_id from textured -> wasm_compat=True cleans up old mtl/texture files
    tex_mesh = trimesh.creation.box([0.05, 0.05, 0.05])
    uv = np.full((len(tex_mesh.vertices), 2), 0.5, dtype=np.float64)
    img = Image.new("RGB", (8, 8), (120, 200, 80))
    tex_mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.SimpleMaterial(image=img),
    )
    tex_obj_path = tmp_path / "textured_cube.obj"
    tex_mesh.export(str(tex_obj_path), include_normals=True, include_texture=True)

    rescan_root = tmp_path / "rescan_assets"
    meta_tex = scan_to_sim_asset(
        tex_obj_path,
        rescan_root,
        asset_id="reused_id",
        unit="m",
        collision_method="convex_hull",
        preserve_texture=True,
        wasm_compat=False,
    )
    assert meta_tex.material_file is not None
    assert meta_tex.texture_file is not None
    old_mtl = rescan_root / "reused_id" / meta_tex.material_file
    old_tex = rescan_root / "reused_id" / meta_tex.texture_file
    assert old_mtl.is_file()
    assert old_tex.is_file()

    meta_clean = scan_to_sim_asset(
        tex_obj_path,
        rescan_root,
        asset_id="reused_id",
        unit="m",
        collision_method="convex_hull",
        wasm_compat=True,
    )
    assert meta_clean.material_file is None
    assert meta_clean.texture_file is None
    assert not old_mtl.exists()
    assert not old_tex.exists()

    # m4: cross-object geom name collision (composite `a` part `b` vs box `a_b`) raises ValueError
    dup_spec = SceneSpec(
        id="cross_dup",
        objects=[
            SceneObjectSpec(
                id="a",
                kind="composite",
                parts=[CompositePartSpec(name="b", shape="box", pos=[0.0, 0.0, 0.02], size_m=[0.04, 0.04, 0.04])],
            ),
            SceneObjectSpec(id="a_b", kind="box", size_m=[0.04, 0.04, 0.04], pose=[0.3, 0.0, 0.0, 0, 0, 0]),
        ],
    )
    with pytest.raises(ValueError, match="Duplicate compiled geom name 'a_b'"):
        compile_mujoco_scene_pack(dup_spec, tmp_path / "dup_pack")


# ---- Phase C R2 Review Fixes Verification Tests ------------------------------------


def test_c_r2_unmanaged_meshes_notes_and_nested_texture_publish(tmp_path: Path):
    import os

    assets_root = tmp_path / "assets"
    tex_asset_dir = assets_root / "nested_tex_asset"
    (tex_asset_dir / "collision").mkdir(parents=True)
    (tex_asset_dir / "textures").mkdir(parents=True)

    box_obj = trimesh.creation.box([0.04, 0.04, 0.04]).export(
        file_type="obj", include_normals=True, include_texture=False
    )
    (tex_asset_dir / "visual.obj").write_text("mtllib material.mtl\n" + box_obj, encoding="utf-8")
    (tex_asset_dir / "collision" / "hull_00.obj").write_text(box_obj, encoding="utf-8")
    (tex_asset_dir / "material.mtl").write_text("newmtl m0\nmap_Kd textures/color.png\n", encoding="utf-8")
    tex_bytes = b"\x89PNG\r\n\x1a\nfake_png_payload"
    (tex_asset_dir / "textures" / "color.png").write_bytes(tex_bytes)
    AssetMeta(
        id="nested_tex_asset",
        size_m=[0.04, 0.04, 0.04],
        mass_kg=0.1,
        visual_mesh="visual.obj",
        collision_meshes=["collision/hull_00.obj"],
        material_file="material.mtl",
        texture_file="textures/color.png",
    ).save_json(tex_asset_dir / "asset.json")

    plain_dir = assets_root / "plain_asset"
    (plain_dir / "collision").mkdir(parents=True)
    (plain_dir / "visual.obj").write_text(box_obj, encoding="utf-8")
    (plain_dir / "collision" / "hull_00.obj").write_text(box_obj, encoding="utf-8")
    AssetMeta(
        id="plain_asset",
        size_m=[0.04, 0.04, 0.04],
        mass_kg=0.1,
        visual_mesh="visual.obj",
        collision_meshes=["collision/hull_00.obj"],
    ).save_json(plain_dir / "asset.json")

    spec_nested = SceneSpec(
        id="nested_v1",
        objects=[
            SceneObjectSpec(id="obj_tex", kind="asset", asset_id="nested_tex_asset", pose=[0.2, 0.0, 0.0, 0, 0, 0])
        ],
    )
    spec_plain = SceneSpec(
        id="plain_v2",
        objects=[
            SceneObjectSpec(id="obj_plain", kind="asset", asset_id="plain_asset", pose=[0.2, 0.0, 0.0, 0, 0, 0])
        ],
    )

    # M1: first build sets standard directory permissions (0o755 & ~umask) and publishes nested texture
    cur_umask = os.umask(0o022)
    os.umask(cur_umask)
    pack_dir = compile_mujoco_scene_pack(spec_nested, tmp_path / "nested_pack", asset_library_dir=assets_root)
    assert (pack_dir.stat().st_mode & 0o777) == (0o755 & ~cur_umask)
    assert (pack_dir / "meshes" / "textures" / "color.png").read_bytes() == tex_bytes

    # B1: stray file under meshes/ (meshes/notes.txt) is rejected and notes.txt bytes remain untouched
    notes_file = pack_dir / "meshes" / "notes.txt"
    notes_file.write_bytes(b"keep-these-notes")
    with pytest.raises(ValueError, match="unmanaged entry 'meshes/notes.txt'"):
        compile_mujoco_scene_pack(spec_plain, pack_dir, asset_library_dir=assets_root)
    assert notes_file.read_bytes() == b"keep-these-notes"
    assert json.loads((pack_dir / "scene.json").read_text(encoding="utf-8"))["id"] == "nested_v1"

    # Remove stray notes.txt: rebuild from plain -> nested preserves textures/color.png,
    # and rebuild from nested -> plain prunes obsolete nested textures/color.png cleanly.
    notes_file.unlink()
    compile_mujoco_scene_pack(spec_plain, pack_dir, asset_library_dir=assets_root)
    assert not (pack_dir / "meshes" / "textures" / "color.png").exists()
    assert not (pack_dir / "meshes" / "textures").exists()

    compile_mujoco_scene_pack(spec_nested, pack_dir, asset_library_dir=assets_root)
    assert (pack_dir / "meshes" / "textures" / "color.png").read_bytes() == tex_bytes


def test_c_r2_wasm_strict_obj_prestage_limits_and_max_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import os

    import rebot_companion.real2sim.compile_mujoco as compile_mod
    from rebot_companion.real2sim.compile_mujoco import _read_pack_files_bounded

    assets_root = tmp_path / "assets"

    # M2: `v invalid` rejected by BOTH compile_mujoco_scene_pack(..., wasm_compat=True) and validate_rebot_scene_pack
    bad_obj_dir = assets_root / "bad_v_asset"
    (bad_obj_dir / "collision").mkdir(parents=True)
    bad_obj_txt = "v invalid\nv 0 0 0\nv 0 1 0\nf 1 2 3\n"
    (bad_obj_dir / "visual.obj").write_text(bad_obj_txt, encoding="utf-8")
    (bad_obj_dir / "collision" / "hull_00.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    AssetMeta(
        id="bad_v_asset",
        size_m=[0.04, 0.04, 0.04],
        mass_kg=0.1,
        visual_mesh="visual.obj",
        collision_meshes=["collision/hull_00.obj"],
    ).save_json(bad_obj_dir / "asset.json")

    bad_v_spec = SceneSpec(
        id="bad_v_scene",
        objects=[SceneObjectSpec(id="o", kind="asset", asset_id="bad_v_asset", pose=[0.2, 0.0, 0.0, 0, 0, 0])],
    )
    with pytest.raises(ValueError, match="malformed OBJ vertex line"):
        compile_mujoco_scene_pack(
            bad_v_spec, tmp_path / "bad_v_wasm", asset_library_dir=assets_root, wasm_compat=True
        )
    assert not (tmp_path / "bad_v_wasm").exists()

    raw_bad_pack = compile_mujoco_scene_pack(
        bad_v_spec, tmp_path / "bad_v_raw", asset_library_dir=assets_root, wasm_compat=False
    )
    with pytest.raises(ValueError, match="malformed OBJ vertex line"):
        validate_rebot_scene_pack(raw_bad_pack, wasm_compat=True)

    # M3: _stage_asset rejects oversized mesh (> 4 MiB) and cumulative (> 10 MiB) BEFORE copying into stage_dir
    big_dir = assets_root / "big_mesh_asset"
    (big_dir / "collision").mkdir(parents=True)
    valid_tri = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    (big_dir / "visual.obj").write_text(
        valid_tri + ("# pad\n" * ((4 * 1024 * 1024) // 6 + 100)),
        encoding="utf-8",
    )
    (big_dir / "collision" / "hull_00.obj").write_text(valid_tri, encoding="utf-8")
    AssetMeta(
        id="big_mesh_asset",
        size_m=[0.04, 0.04, 0.04],
        mass_kg=0.1,
        visual_mesh="visual.obj",
        collision_meshes=["collision/hull_00.obj"],
    ).save_json(big_dir / "asset.json")

    copy_calls: list[Path] = []
    orig_copy2 = compile_mod.shutil.copy2

    def _spy_copy2(src, dst, *args, **kwargs):
        copy_calls.append(Path(src))
        return orig_copy2(src, dst, *args, **kwargs)

    monkeypatch.setattr(compile_mod.shutil, "copy2", _spy_copy2)
    with pytest.raises(ValueError, match="4 MiB"):
        compile_mujoco_scene_pack(
            SceneSpec(
                id="big_single",
                objects=[SceneObjectSpec(id="o", kind="asset", asset_id="big_mesh_asset", pose=[0.2, 0, 0, 0, 0, 0])],
            ),
            tmp_path / "big_single_out",
            asset_library_dir=assets_root,
            wasm_compat=True,
        )
    assert copy_calls == []

    # Cumulative > 10 MiB across 3 assets of 3.5 MiB each (3 * 3.5 = 10.5 MiB)
    chunk_payload = valid_tri + ("# x\n" * ((3 * 1024 * 1024 + 512 * 1024) // 4))
    cum_objs = []
    for i in range(3):
        aid = f"med_{i}"
        adir = assets_root / aid
        (adir / "collision").mkdir(parents=True)
        (adir / "visual.obj").write_text(chunk_payload, encoding="utf-8")
        (adir / "collision" / "hull_00.obj").write_text(valid_tri, encoding="utf-8")
        AssetMeta(
            id=aid,
            size_m=[0.04, 0.04, 0.04],
            mass_kg=0.1,
            visual_mesh="visual.obj",
            collision_meshes=["collision/hull_00.obj"],
        ).save_json(adir / "asset.json")
        cum_objs.append(
            SceneObjectSpec(id=f"m{i}", kind="asset", asset_id=aid, pose=[0.2 + 0.05 * i, 0, 0, 0, 0, 0])
        )
    with pytest.raises(ValueError, match="10 MiB"):
        compile_mujoco_scene_pack(
            SceneSpec(id="big_cum", objects=cum_objs),
            tmp_path / "big_cum_out",
            asset_library_dir=assets_root,
            wasm_compat=True,
        )
    assert copy_calls == []

    # FIFO source mesh rejected via stat.S_ISREG before reading/copying
    fifo_dir = assets_root / "fifo_asset"
    (fifo_dir / "collision").mkdir(parents=True)
    os.mkfifo(fifo_dir / "visual.obj")
    (fifo_dir / "collision" / "hull_00.obj").write_text(valid_tri, encoding="utf-8")
    AssetMeta(
        id="fifo_asset",
        size_m=[0.04, 0.04, 0.04],
        mass_kg=0.1,
        visual_mesh="visual.obj",
        collision_meshes=["collision/hull_00.obj"],
    ).save_json(fifo_dir / "asset.json")
    with pytest.raises(ValueError, match="not a regular file"):
        compile_mujoco_scene_pack(
            SceneSpec(
                id="fifo_scene",
                objects=[SceneObjectSpec(id="f", kind="asset", asset_id="fifo_asset", pose=[0.2, 0, 0, 0, 0, 0])],
            ),
            tmp_path / "fifo_out",
            asset_library_dir=assets_root,
            wasm_compat=True,
        )

    # _read_pack_files_bounded enforces max_files=64 during traversal
    many_dir = tmp_path / "many_files_pack"
    many_dir.mkdir()
    for idx in range(65):
        (many_dir / f"f_{idx:03d}.txt").write_text("ok", encoding="utf-8")
    with pytest.raises(ValueError, match="64 file limit"):
        _read_pack_files_bounded(many_dir)


def test_c_r2_scan2sim_never_deletes_source_ply_and_volume_underflow_guard(tmp_path: Path):
    # R2 Minor: prior asset.json pointing texture_file to source.ply must NOT delete source.ply
    assets_root = tmp_path / "assets"
    aid = "protected_src"
    adir = assets_root / aid
    adir.mkdir(parents=True)
    source_ply = adir / "source.ply"
    trimesh.creation.box([0.05, 0.05, 0.05]).export(source_ply)
    source_bytes = source_ply.read_bytes()

    AssetMeta(
        id=aid,
        size_m=[0.05, 0.05, 0.05],
        mass_kg=0.1,
        visual_mesh="visual.obj",
        collision_meshes=["collision/hull_00.obj"],
        material_file=None,
        texture_file="source.ply",
    ).save_json(adir / "asset.json")

    meta = scan_to_sim_asset(
        source_ply,
        assets_root,
        asset_id=aid,
        unit="m",
        collision_method="convex_hull",
        wasm_compat=True,
    )
    assert meta.texture_file is None
    assert source_ply.is_file()
    assert source_ply.read_bytes() == source_bytes

    # R2 Minor: composite volume underflow (1e-110^3 -> 0.0) raises ValueError cleanly before ZeroDivisionError
    underflow_obj = SceneObjectSpec(
        id="underflow_comp",
        kind="composite",
        mass_kg=1.0,
        parts=[
            CompositePartSpec(
                name="tiny",
                shape="box",
                pos=[0.0, 0.0, 0.001],
                size_m=[1e-110, 1e-110, 1e-110],
            )
        ],
    )
    with pytest.raises(ValueError, match="zero total volume"):
        compile_mujoco_scene_pack(
            SceneSpec(id="underflow_scene", objects=[underflow_obj]),
            tmp_path / "underflow_pack",
        )





