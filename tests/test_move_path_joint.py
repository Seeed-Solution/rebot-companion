"""``path="joint"`` / ``speed_scale`` on Arm.move_to / move_relative, ArmSession.move_pose and the MCP
move_to tool (armd capability ``move_path_joint``), against the in-process fake armd."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fake_armd import open_arm

from rebot import ArmCommandRejected, UnsupportedError
from rebot.client import ObservationSchema


def test_move_to_sends_path_joint_when_advertised(armd):
    armd.move_path_joint_cap = True
    armd.yaw_outward_cap = True
    with open_arm(armd) as arm:
        arm.home()
        arm.move_to((0.20, -0.12, 0.30), rpy=(0.0, 0.26, 0.0), yaw="outward", path="joint", speed_scale=0.3)
        path, body = armd.action_bodies[-1]
        assert path.endswith("/action/move_to")
        assert body["path"] == "joint" and body["speed_scale"] == 0.3 and body["yaw"] == "outward"
        assert "speed" not in body
        arm.move_relative(dz=-0.05, path="joint")
        path, body = armd.action_bodies[-1]
        assert path.endswith("/action/move_relative") and body["path"] == "joint" and "speed_scale" not in body
        arm.session.move_pose((0.2, 0.0, 0.3), path="joint", speed_scale=1.0)
        assert armd.action_bodies[-1][1]["speed_scale"] == 1.0
        # path "linear" is sent as given; without path nothing is added
        arm.move_to((0.18, 0.0, 0.30), path="linear", speed=0.04)
        body = armd.action_bodies[-1][1]
        assert body["path"] == "linear" and body["speed"] == {"linear": 0.04}
        arm.move_to((0.18, 0.0, 0.30))
        assert "path" not in armd.action_bodies[-1][1] and "speed_scale" not in armd.action_bodies[-1][1]
        arm.move_relative(dz=0.01)
        assert "path" not in armd.action_bodies[-1][1]


def test_path_joint_is_refused_without_the_capability(armd):
    with open_arm(armd) as arm:
        arm.home()
        n = len(armd.action_bodies)
        with pytest.raises(UnsupportedError) as info:
            arm.move_to((0.18, 0.10, 0.30), path="joint")
        assert info.value.code == "UNSUPPORTED" and "move_path_joint" in info.value.message
        with pytest.raises(UnsupportedError):
            arm.move_relative(dy=0.05, path="joint")
        with pytest.raises(UnsupportedError):
            arm.session.move_pose((0.18, 0.10, 0.30), path="joint")
        # path "linear" needs no capability (older armd ignores the field)
        arm.move_to((0.18, 0.10, 0.30), path="linear")
        assert len(armd.action_bodies) == n + 1


@pytest.mark.parametrize("bad", ["Joint", "curve", True, 1, ""])
def test_path_value_is_validated_before_anything_is_sent(armd, bad):
    armd.move_path_joint_cap = True
    with open_arm(armd) as arm:
        n = len(armd.action_bodies)
        with pytest.raises(ValueError, match='path must be "linear", "joint" or None'):
            arm.move_to((0.18, 0.10, 0.30), path=bad)
        with pytest.raises(ValueError, match='path must be "linear", "joint" or None'):
            arm.session.move_pose((0.18, 0.10, 0.30), path=bad)
        with pytest.raises(ValueError, match='path must be "linear", "joint" or None'):
            arm.move_relative(dy=0.05, path=bad)
        assert len(armd.action_bodies) == n


def test_speed_arguments_follow_the_path(armd):
    armd.move_path_joint_cap = True
    with open_arm(armd) as arm:
        n = len(armd.action_bodies)
        with pytest.raises(ValueError, match="takes speed_scale"):
            arm.move_to((0.18, 0.10, 0.30), path="joint", speed=0.05)
        with pytest.raises(ValueError, match="takes speed_scale"):
            arm.move_relative(dy=0.05, path="joint", speed=0.05)
        with pytest.raises(ValueError, match="takes speed_scale"):
            arm.session.move_pose((0.18, 0.10, 0.30), path="joint", angular_speed=0.5)
        for scale in (0.05, 1.5, float("nan")):
            with pytest.raises(ValueError, match="speed_scale"):
                arm.move_to((0.18, 0.10, 0.30), path="joint", speed_scale=scale)
        with pytest.raises(ValueError, match='speed_scale applies to path="joint" only'):
            arm.move_to((0.18, 0.10, 0.30), speed_scale=0.5)
        with pytest.raises(ValueError, match='speed_scale applies to path="joint" only'):
            arm.move_relative(dy=0.05, path="linear", speed_scale=0.5)
        assert len(armd.action_bodies) == n


def test_ik_branch_flip_with_the_armd_path_hint_names_the_sdk_argument(armd):
    msg = (
        "IK branch flip at s=0.062: joint 3 jumps 0.114 rad between samples (limit 0.10); "
        'a joint-space move reaches it: try path: "joint"'
    )
    armd.action_reject = (422, "IK_BRANCH_FLIP", {"message": msg})
    with open_arm(armd) as arm:
        with pytest.raises(ArmCommandRejected) as info:
            arm.move_to((0.217, -0.038, 0.30), rpy=(0.0, 0.61, 0.0))
        armd.action_reject = None
    text = str(info.value)
    assert info.value.code == "IK_BRANCH_FLIP"
    assert 'path="joint" reaches it' in text and msg in text, text
    assert "flip its elbow" not in text


def _mcp_ctrl(caps: dict):
    from rebot_companion.mcp_server import Controller

    client = MagicMock()
    client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    client.get_schema.return_value = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "gripper_joint": 6,
            "orientation_dof": 3,
            "capabilities": caps,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(7)
            ],
        }
    )
    ctrl = Controller(client, grabber=MagicMock(), detector=MagicMock())
    session = MagicMock()
    session.has_lease = True
    session.lease_lost = None
    session.closed_reason = None
    obs = MagicMock()
    obs.tcp = {"rpy_rad": [0.0, 0.7, 0.3]}
    obs.positions = [0.0] * 7
    session.latest_observation.return_value = obs
    ctrl.session = session
    return ctrl, session


def test_mcp_move_to_path_joint():
    pytest.importorskip("mcp")  # not installed in the Python 3.8 stdlib-core CI job
    from rebot_companion.mcp_server import ToolFail

    caps = {"version": 9, "cartesian": True, "yaw_outward": True, "move_path_joint": True}
    ctrl, session = _mcp_ctrl(caps)
    ctrl._action_dict = lambda res: {}
    ctrl.move_to(0.20, -0.12, 0.30, 0.0, 15.0, None, None, None, None, True, "joint", 0.3)
    _, kwargs = session.move_pose.call_args
    assert kwargs["path"] == "joint" and kwargs["speed_scale"] == 0.3 and kwargs["yaw"] == "outward"
    ctrl.move_to(0.20, -0.12, 0.30, 0.0, 15.0, 0.0, None, None, None)
    _, kwargs = session.move_pose.call_args
    assert "path" not in kwargs and "speed_scale" not in kwargs
    for args, needle in (
        ((0.05, None, None, "joint", None), "speed_scale"),
        ((None, None, None, None, 0.5), 'path="joint" only'),
    ):
        speed, timeout, outward, path, scale = args
        with pytest.raises(ToolFail) as info:
            ctrl.move_to(0.2, 0.0, 0.3, None, None, None, None, speed, timeout, outward, path, scale)
        assert info.value.code == "INVALID_ARGUMENT" and needle in str(info.value)

    ctrl, session = _mcp_ctrl({"version": 9, "cartesian": True})
    with pytest.raises(ToolFail) as info:
        ctrl.move_to(0.2, 0.0, 0.3, 0.0, 15.0, 0.0, None, None, None, None, "joint")
    assert info.value.code == "UNSUPPORTED" and "move_path_joint" in str(info.value)
    session.move_pose.assert_not_called()


def test_both_armd_hints_name_yaw_outward_first(armd):
    msg = (
        "IK branch flip at s=0.425: joint 1 jumps 0.105 rad between samples (limit 0.10); "
        'yaw differs from the outward direction by 29°; try yaw: "outward"; '
        'a joint-space move reaches it: try path: "joint"'
    )
    armd.action_reject = (422, "IK_BRANCH_FLIP", {"message": msg})
    with open_arm(armd) as arm:
        with pytest.raises(ArmCommandRejected) as info:
            arm.move_to((0.18, -0.10, 0.30), rpy=(0.0, 0.7, 0.0))
        armd.action_reject = None
    text = str(info.value)
    assert text.index('try yaw="outward"') < text.index('or path="joint"'), text
