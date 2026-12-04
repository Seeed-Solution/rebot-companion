"""Tests for robot profiles, joint ordering, unit conversion, and calibration bounds."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rebot_companion import units
from rebot_companion.s2r import (
    PROFILES,
    S2RBridgeError,
    check_joint_order,
    lerobot_to_npz,
    npz_to_lerobot,
    resolve_profile,
)
from tests._s2r_bridge_helpers import (
    _make_solid_frame,
    _write_lerobot_dataset,
    _write_sim_npz_dataset,
)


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
