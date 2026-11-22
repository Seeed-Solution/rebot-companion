"""FK/IK must match the rebot-armd Web cockpit (values from tools/gen_web_fixtures.mjs)."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rebot_companion import kinematics as K

# (q_model, [x, y, z, pitch]) from IK.fk in rebot-armd src/api/index.html
FK_JS = [
    ([0, 0, 0, 0], [0.2603, 0, 0.19169999999999998, 0.009552632615765397]),
    ([0.3, -1, -1.5, 0.5], [0.3115091882368852, 0.09636108400813623, 0.5235464339967445, 0.009552632615765397]),
    ([-0.8, -0.4, -2.2, 1.1], [-0.08994299549590407, 0.09260877609919006, 0.6336726277889997, -0.6904473673842347]),
    ([1.7, -2, -0.6, -0.9], [-0.05833767822299141, 0.44900189902215576, 0.02270302204594668, 0.5095526326157653]),
    ([2.9, -0.1, -2.9, 1.5], [0.404831550480472, -0.09975267768842268, 0.4484385708785956, -1.2904473673842345]),
    ([-2.5, -1.4, -1.9, 0], [-0.3148519605046409, -0.23520143482627281, 0.6873285297724072, -0.4904473673842346]),
]

# (target [x, y, z, pitch], prev, ok, q, branch, dist) from IK.solve
IK_JS = [
    (
        [0.15382466384487645, 0.031181803070104513, 0.7076364686838408, -0.39044736738423474],
        [0.25, -0.9, -2.1, 0.7],
        True,
        [0.19999999999999998, -0.9999999999999991, -2.1999999999999993, 0.8],
        1,
        0.18027756377319856,
    ),
    (
        [0.051025096002727977, -0.03490814632463476, 0.5386113894427281, -0.09044736738423469],
        [-0.5, -0.6, -1.7, 1],
        True,
        [-0.5999999999999999, -0.49999999999999956, -1.7999999999999994, 1.1999999999999997],
        1,
        0.26457513110645875,
    ),
    (
        [0.18396850519394803, 0.4731948890547675, 0.2319473110563578, 0.3095526326157655],
        [1, -1.5, -1.1, -0.2],
        True,
        [1.2, -1.5999999999999999, -0.9999999999999998, -0.3],
        1,
        0.2645751311064591,
    ),
]


@pytest.mark.parametrize("q,expected", FK_JS)
def test_fk_matches_js(q, expected):
    p = K.fk(q)
    np.testing.assert_allclose([p.x, p.y, p.z, p.pitch], expected, atol=1e-12)


@pytest.mark.parametrize("q,expected", FK_JS)
def test_tcp_pose_consistent_with_fk(q, expected):
    # full URDF FK vs the planar Web FK at J5 = J6 = 0: < 0.2 mm (rounded Web constants, joint1 x offset)
    T = K.tcp_pose(q)
    np.testing.assert_allclose(T.translation, expected[:3], atol=2e-4)
    R = T.rotation
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    # tool axis (x of the TCP frame) points along the yaw direction, tipped down by pitch + DW
    p4 = expected[3] + K.DW
    np.testing.assert_allclose(
        R[:, 0], [math.cos(q[0]) * math.cos(p4), math.sin(q[0]) * math.cos(p4), -math.sin(p4)], atol=2e-4
    )
    np.testing.assert_allclose(R[:, 1], [-math.sin(q[0]), math.cos(q[0]), 0.0], atol=2e-4)


@pytest.mark.parametrize("target,prev,ok,q,branch,dist", IK_JS)
def test_ik_matches_js(target, prev, ok, q, branch, dist):
    sol = K.solve_ik(K.TcpPoint(*target), prev)
    assert sol.ok is ok
    np.testing.assert_allclose(sol.q, q, atol=1e-9)
    assert sol.branch == branch
    assert sol.dist == pytest.approx(dist, abs=1e-9)


def test_ik_roundtrip_and_errors():
    q = [0.4, -1.1, -1.9, 0.6]
    sol = K.solve_ik(K.fk(q), prev=[0.35, -1.0, -1.8, 0.5])
    np.testing.assert_allclose(sol.q, q, atol=1e-9)
    far = K.solve_ik(K.TcpPoint(2.0, 0.0, 0.2, 0.0), prev=q)
    assert not far.ok and far.err == "reach"


def test_to_model_sign_offset():
    pos = [0.1, -0.5, -1.0, 0.3, 0.0, 0.0, 0.02]
    assert K.to_model(pos) == pytest.approx(pos[:4])
    sign, off = (1, -1, -1, 1), (0.0, 0.1, 0.0, -0.2)
    q = K.to_model(pos, sign, off)
    assert K.to_motor(q, sign, off) == pytest.approx(pos[:4])
    # motor J6 0 is URDF joint6 -pi/2 on the B601-DM
    np.testing.assert_allclose(
        K.tcp_pose_from_joints(pos, sign, off).matrix, K.tcp_pose(q + [0.0, -math.pi / 2]).matrix
    )
    with pytest.raises(ValueError):
        K.to_model([0.0, 0.0])
    # J5 maps 1:1, J6 = motor - pi/2 (B601DM_JOINT_MAP), the gripper (index 6) is ignored
    pos = [0.1, -0.5, -1.0, 0.3, 0.4, -0.7, 0.02]
    np.testing.assert_allclose(
        K.tcp_pose_from_joints(pos, sign, off).matrix,
        K.tcp_pose(K.to_model(pos, sign, off) + [0.4, -0.7 - math.pi / 2]).matrix,
    )
    np.testing.assert_allclose(
        K.tcp_pose_from_joints(pos).matrix, K.tcp_pose_from_joints(pos[:6] + [-5.7]).matrix, atol=1e-15
    )


# ------------------------------------------------------------- full URDF FK ---
URDF = Path(__file__).parent / "fixtures" / "reBot-DevArm_gripper.urdf"
PARK = [0.0, 0.0, 0.0, 0.0, 0.0, math.pi / 2]


def _urdf_fk(q):
    """Independent FK: parse the vendored URDF and chain homogeneous transforms base_link -> end_link."""
    root = ET.parse(URDF).getroot()
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, link = [], "end_link"
    while link in joints:
        chain.append(joints[link])
        link = joints[link].find("parent").get("link")
    assert link == "base_link"
    T, i = np.eye(4), 0
    for j in reversed(chain):
        o = j.find("origin")
        F = np.eye(4)
        F[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in o.get("rpy").split()]).as_matrix()
        F[:3, 3] = [float(v) for v in o.get("xyz").split()]
        T = T @ F
        if j.get("type") == "revolute":
            axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            J = np.eye(4)
            J[:3, :3] = Rotation.from_rotvec(axis * q[i]).as_matrix()
            T = T @ J
            i += 1
    assert i == 6
    return T


def test_full_fk_matches_urdf_chain():
    rng = np.random.default_rng(7)
    for _ in range(300):
        q = rng.uniform(-math.pi, math.pi, 6)
        ref = _urdf_fk(q)
        T = K.tcp_pose(q)
        assert np.linalg.norm(T.translation - ref[:3, 3]) < 1e-4  # 0.1 mm
        ang = np.degrees(Rotation.from_matrix(T.rotation.T @ ref[:3, :3]).magnitude())
        assert ang < 0.01


def test_full_fk_equals_planar_fk_with_j5_zero():
    rng = np.random.default_rng(11)
    for _ in range(500):
        q = list(rng.uniform([-math.pi, -2.5, -3.0, -math.pi], [math.pi, 2.5, 3.0, math.pi]))
        p = K.fk(q)
        for j6 in (0.0, math.pi / 2, rng.uniform(-math.pi, math.pi)):
            T = K.tcp_pose(q + [0.0, j6])
            assert np.linalg.norm(T.translation - [p.x, p.y, p.z]) < 2e-4
            # J6 rolls about the tool axis: tool axis (x) unchanged up to the URDF 1.5708 / 3.1415 rounding
            np.testing.assert_allclose(T.rotation[:, 0], K.tcp_pose(q).rotation[:, 0], atol=2e-4)


def test_park_pose_wrist_motion():
    park = K.tcp_pose(PARK).translation
    roll = K.tcp_pose(PARK[:5] + [PARK[5] + 0.2]).translation
    swing = K.tcp_pose(PARK[:4] + [0.2, PARK[5]]).translation
    assert np.linalg.norm(roll - park) < 1e-9  # J6 = tool roll: TCP stays put
    d = swing - park  # J5 = wrist swing about the vertical axis: TCP moves sideways
    assert d[1] == pytest.approx(-0.036, abs=1e-3)
    assert abs(d[2]) < 1e-5 and abs(d[0]) < 5e-3
    R = K.tcp_pose(PARK[:5] + [PARK[5] + 0.2]).rotation.T @ K.tcp_pose(PARK).rotation
    assert Rotation.from_matrix(R).magnitude() == pytest.approx(0.2, abs=1e-9)


# ------------------------------------------------------------- joint map ---
def test_home_pose_jaws_horizontal_and_camera_side_up():
    # profile home (motor J6 = pi/2): the real arm's jaws open left-right, camera holder on top
    T = K.tcp_pose_from_joints([0.0, 0.0, 0.0, 0.0, 0.0, 1.5707963, 0.0])
    R = T.rotation
    assert abs(R[2, 1]) < 1e-3 and R[1, 1] > 0.9999, R[:, 1]  # jaw axis (end_link y) along world +y
    assert R[2, 2] > 0.9999, R[:, 2]  # end_link +z (camera side) up
    # URDF joint6 there is 0
    assert K.B601DM_JOINT_MAP.to_model([0.0, 0.0, 0.0, 0.0, 0.0, math.pi / 2])[5] == pytest.approx(0.0)


def test_joint_map_from_schema_and_strict_validation():
    m = K.JointMap.from_schema(
        {"model_joint_map": [{"sign": 1.0, "offset_rad": 0.0}] * 5 + [{"sign": -1.0, "offset_rad": 0.25}]}
    )
    assert m is not None
    assert m.sign[5] == -1.0 and m.offset_rad[5] == 0.25
    q = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert m.to_motor(m.to_model(q)) == pytest.approx(q)
    assert m.to_model(q)[5] == pytest.approx(-0.6 + 0.25)
    for bad in (
        {},
        {"model_joint_map": None},
        {"model_joint_map": []},
        {"model_joint_map": [{"sign": 2.0, "offset_rad": 0.0}] * 6},
        {"model_joint_map": [{"sign": True, "offset_rad": 0.0}] * 6},
        {"model_joint_map": [{"sign": 1.0, "offset_rad": float("nan")}] * 6},
        {"model_joint_map": [{"sign": 1.0}] * 6},
        {"model_joint_map": [{"sign": 1.0, "offset_rad": 0.0}] * 5},
    ):
        assert K.JointMap.from_schema(bad) is None
    # armd's published B601-DM map round-trips through the client schema type
    from rebot.client import ObservationSchema

    s = ObservationSchema.from_dict(
        {"dof": 7, "model_joint_map": [{"sign": 1.0, "offset_rad": o} for o in K.B601DM_MODEL_OFFSETS_RAD]}
    )
    assert K.JointMap.from_schema(s) == K.B601DM_JOINT_MAP
    T = K.tcp_pose_from_joints([0.0, 0.0, 0.0, 0.0, 0.0, 1.5707963], joint_map=m)
    np.testing.assert_allclose(T.matrix, K.tcp_pose([0.0, 0.0, 0.0, 0.0, 0.0, -1.5707963 + 0.25]).matrix)
