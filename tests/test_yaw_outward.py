"""``yaw="outward"`` on Arm.move_to / move_relative, ArmSession.move_pose and the MCP move_to tool
(armd capability ``yaw_outward``), against the in-process fake armd."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fake_armd import open_arm

from rebot import ArmCommandRejected, UnsupportedError
from rebot.client import ObservationSchema


def test_move_to_sends_yaw_outward_when_advertised(armd):
    armd.yaw_outward_cap = True
    with open_arm(armd) as arm:
        arm.home()
        arm.move_to((0.18, 0.10, 0.30), rpy=(0.0, 0.7, 0.0), yaw="outward")
        path, body = armd.action_bodies[-1]
        assert path.endswith("/action/move_to")
        assert body["yaw"] == "outward"
        assert body["position"] == [0.18, 0.10, 0.30] and body["orientation"] == {"rpy": [0.0, 0.7, 0.0]}
        arm.move_relative(dy=-0.1, yaw="outward")
        path, body = armd.action_bodies[-1]
        assert path.endswith("/action/move_relative") and body["yaw"] == "outward"
        assert body["d"] == [0.0, -0.1, 0.0]
        # without yaw nothing is added
        arm.move_to((0.18, 0.0, 0.30))
        assert "yaw" not in armd.action_bodies[-1][1]
        arm.move_relative(dz=0.01)
        assert "yaw" not in armd.action_bodies[-1][1]


def test_yaw_outward_is_refused_without_the_capability(armd):
    with open_arm(armd) as arm:
        arm.home()
        n = len(armd.action_bodies)
        with pytest.raises(UnsupportedError) as info:
            arm.move_to((0.18, 0.10, 0.30), yaw="outward")
        assert info.value.code == "UNSUPPORTED" and "yaw_outward" in info.value.message
        with pytest.raises(UnsupportedError):
            arm.move_relative(dy=0.05, yaw="outward")
        assert len(armd.action_bodies) == n, "nothing was sent"


@pytest.mark.parametrize("bad", ["inward", "OUTWARD", True, 1.0, ""])
def test_yaw_value_is_validated_before_anything_is_sent(armd, bad):
    armd.yaw_outward_cap = True
    with open_arm(armd) as arm:
        n = len(armd.action_bodies)
        with pytest.raises(ValueError, match='yaw must be "outward" or None'):
            arm.move_to((0.18, 0.10, 0.30), yaw=bad)
        with pytest.raises(ValueError, match='yaw must be "outward" or None'):
            arm.session.move_pose((0.18, 0.10, 0.30), yaw=bad)
        with pytest.raises(ValueError, match='yaw must be "outward" or None'):
            arm.move_relative(dy=0.05, yaw=bad)
        assert len(armd.action_bodies) == n


def test_dyaw_with_yaw_outward_is_refused(armd):
    armd.yaw_outward_cap = True
    with open_arm(armd) as arm:
        with pytest.raises(ValueError, match="dyaw"):
            arm.move_relative(dy=0.05, dyaw=0.2, yaw="outward")
        with pytest.raises(ValueError, match="dyaw"):
            arm.session.move_relative("base", (0.0, 0.05, 0.0), dyaw=0.2, yaw="outward")


def test_session_move_pose_gates_on_capability(armd):
    armd.yaw_outward_cap = True
    with open_arm(armd) as arm:
        arm.home()
        arm.session.move_pose((0.18, -0.10, 0.30), rpy=(0.0, 0.7, 0.0), yaw="outward")
        assert armd.action_bodies[-1][1]["yaw"] == "outward"


def test_ik_branch_flip_with_the_armd_yaw_hint_names_the_sdk_argument(armd):
    msg = (
        "IK branch flip at s=0.425: joint 1 jumps 0.105 rad between samples (limit 0.10); "
        'yaw differs from the outward direction by 29°; try yaw: "outward"'
    )
    armd.action_reject = (422, "IK_BRANCH_FLIP", {"message": msg})
    with open_arm(armd) as arm:
        with pytest.raises(ArmCommandRejected) as info:
            arm.move_to((0.18, -0.10, 0.30), rpy=(0.0, 0.7, 0.0))
        armd.action_reject = None
    text = str(info.value)
    assert info.value.code == "IK_BRANCH_FLIP"
    assert 'try yaw="outward"' in text and msg in text, text
    # without the armd hint the elbow hint stays
    armd.action_reject = (422, "IK_BRANCH_FLIP", {"message": "IK branch flip at s=0.4"})
    with open_arm(armd) as arm:
        with pytest.raises(ArmCommandRejected) as info:
            arm.move_to((0.18, -0.10, 0.30))
        armd.action_reject = None
    assert "flip its elbow" in str(info.value)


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


def test_mcp_move_to_yaw_outward():
    pytest.importorskip("mcp")  # not installed in the Python 3.8 stdlib-core CI job
    from rebot_companion.mcp_server import ToolFail

    ctrl, session = _mcp_ctrl({"version": 9, "cartesian": True, "yaw_outward": True})
    ctrl._action_dict = lambda res: {}
    ctrl.move_to(0.18, 0.10, 0.30, 0.0, 40.0, None, None, None, None, True)
    _, kwargs = session.move_pose.call_args
    assert kwargs["yaw"] == "outward"
    assert kwargs["rpy"][1] == pytest.approx(0.6981, abs=1e-4)
    ctrl.move_to(0.18, 0.10, 0.30, 0.0, 40.0, 0.0, None, None, None)
    _, kwargs = session.move_pose.call_args
    assert "yaw" not in kwargs
    with pytest.raises(ToolFail) as info:
        ctrl.move_to(0.18, 0.10, 0.30, 0.0, 40.0, 10.0, None, None, None, True)
    assert info.value.code == "INVALID_ARGUMENT"

    ctrl, session = _mcp_ctrl({"version": 9, "cartesian": True})
    with pytest.raises(ToolFail) as info:
        ctrl.move_to(0.18, 0.10, 0.30, 0.0, 40.0, None, None, None, None, True)
    assert info.value.code == "UNSUPPORTED" and "yaw_outward" in str(info.value)
    session.move_pose.assert_not_called()
