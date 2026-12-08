"""Unit tests for Stage 4: units conversion, recorder/policy unit integration,
PC-side leader teleop bridge, and auto_yaw polish.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from rebot.client import (
    _GRIPPER_UNSET,
    ArmdClient,
    ArmSession,
    ArmStatus,
    JointLimit,
    ObservationSchema,
)
from rebot_companion import units
from rebot_companion.leader_teleop import (
    DEFAULT_WRIST_ROLL_LIMITS,
    INST_SYNC_READ,
    INST_SYNC_WRITE,
    FeetechSerialBus,
    GripperCalib,
    JointCalib,
    LeaderCalibration,
    LeaderError,
    LeaderTeleopBridge,
    LeaderTransport,
    PosixSerialTransport,
    compute_checksum,
    decode_packet,
    encode_packet,
)
from rebot_companion.lerobot_recorder import LeRobotRecorder
from rebot_companion.policy_runner import PolicyRunner, RunnerError, parse_policy, pretrained_info

try:
    from rebot_companion.mcp_server import Controller
except ImportError:  # the agent extra (anyio, mcp) is not installed
    Controller = None
needs_mcp = pytest.mark.skipif(Controller is None, reason="needs the agent extra")

# --------------------------------------------------------------------------- units.py tests


def _joint_names(n: int) -> list[str]:
    """Joint names for a scaffolded policy (policy.json requires them)."""
    return [f"joint_{i + 1}" for i in range(n)]


def test_units_rad_passthrough():
    vals = [0.1, -0.5, 1.2, -2.0, 0.0, 0.7]
    assert units.from_armd(vals, "rad") == vals
    assert units.to_armd(vals, "rad") == vals


def test_units_so101_norm_6dof_roundtrip():
    # 6-DOF: 5 arm joints + 1 gripper joint (index 5)
    limits = [
        JointLimit("j1", -3.14, 3.14, 2.0, 5.0),
        JointLimit("j2", -1.57, 1.57, 2.0, 5.0),
        JointLimit("j3", -2.0, 2.0, 2.0, 5.0),
        JointLimit("j4", -1.8, 1.8, 2.0, 5.0),
        JointLimit("j5", -2.74, 2.74, 2.0, 5.0),
        JointLimit("gripper", 0.0, -1.5, 2.0, 5.0),
    ]
    gripper_j = 5
    closed_rad = 0.0
    open_rad = -1.5

    # Test center/zeros
    arm_zeros = [0.0, 0.0, 0.0, 0.0, 0.0, closed_rad]
    norm_zeros = units.from_armd(
        arm_zeros, "so101_norm", limits=limits, gripper_joint=gripper_j, closed_rad=closed_rad, open_rad=open_rad
    )
    # Symmetric limits -> 0.0 rad maps to 0.0
    for v in norm_zeros[:5]:
        assert abs(v) < 1e-4
    # Closed gripper maps to 0.0
    assert abs(norm_zeros[5] - 0.0) < 1e-4

    # Roundtrip back to rad
    recovered_zeros = units.to_armd(
        norm_zeros, "so101_norm", limits=limits, gripper_joint=gripper_j, closed_rad=closed_rad, open_rad=open_rad
    )
    for orig, rec in zip(arm_zeros, recovered_zeros):
        assert abs(orig - rec) < 1e-4

    # Test full open gripper
    arm_open = [1.0, -0.5, 0.8, -1.2, 2.0, open_rad]
    norm_open = units.from_armd(
        arm_open, "so101_norm", limits=limits, gripper_joint=gripper_j, closed_rad=closed_rad, open_rad=open_rad
    )
    assert abs(norm_open[5] - 100.0) < 1e-4

    recovered_open = units.to_armd(
        norm_open, "so101_norm", limits=limits, gripper_joint=gripper_j, closed_rad=closed_rad, open_rad=open_rad
    )
    for orig, rec in zip(arm_open, recovered_open):
        assert abs(orig - rec) < 1e-4


def test_units_b601_dm_inverted_gripper_roundtrip():
    # 7-DOF B601-DM: gripper at index 6, closed=0.0, open=-5.7 (open_rad < closed_rad)
    limits = [JointLimit(f"j{i}", -3.14, 3.14, 2.0, 5.0) for i in range(7)]
    gripper_j = 6
    closed_rad = 0.0
    open_rad = -5.7

    rad_vals = [0.5, -0.5, 1.0, -1.0, 0.2, -0.2, -5.7]
    norm_vals = units.from_armd(
        rad_vals, "so101_norm", limits=limits, gripper_joint=gripper_j, closed_rad=closed_rad, open_rad=open_rad
    )
    assert abs(norm_vals[6] - 100.0) < 1e-4

    rec_vals = units.to_armd(
        norm_vals, "so101_norm", limits=limits, gripper_joint=gripper_j, closed_rad=closed_rad, open_rad=open_rad
    )
    for orig, rec in zip(rad_vals, rec_vals):
        assert abs(orig - rec) < 1e-4


def test_units_b601_inverted_gripper_fallback_from_limits():
    # Inverted B601 limits [-5.7, 0.0] with closed_rad=None, open_rad=None
    limits = [JointLimit(f"j{i}", -3.14, 3.14, 2.0, 5.0) for i in range(6)]
    limits.append(JointLimit("gripper", -5.7, 0.0, 2.0, 5.0))
    gripper_j = 6

    # When closed_rad=None and open_rad=None, should resolve closed=0.0 and open=-5.7
    rad_closed = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.0]
    norm_closed = units.from_armd(
        rad_closed, "so101_norm", limits=limits, gripper_joint=gripper_j, closed_rad=None, open_rad=None
    )
    assert abs(norm_closed[6] - 0.0) < 1e-4

    rad_open = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, -5.7]
    norm_open = units.from_armd(
        rad_open, "so101_norm", limits=limits, gripper_joint=gripper_j, closed_rad=None, open_rad=None
    )
    assert abs(norm_open[6] - 100.0) < 1e-4

    rec_open = units.to_armd(
        norm_open, "so101_norm", limits=limits, gripper_joint=gripper_j, closed_rad=None, open_rad=None
    )
    for orig, rec in zip(rad_open, rec_open):
        assert abs(orig - rec) < 1e-4

    # Also test when limits is None, gripper_joint=6 fallback
    norm_open_no_limits = units.from_armd(
        rad_open, "so101_norm", limits=None, gripper_joint=gripper_j, closed_rad=None, open_rad=None
    )
    assert abs(norm_open_no_limits[6] - 100.0) < 1e-4


def test_units_deg_roundtrip():
    limits = [JointLimit(f"j{i}", -math.pi, math.pi, 2.0, 5.0) for i in range(6)]
    gripper_j = 5
    closed_rad = 0.0
    open_rad = 1.5

    rad_vals = [0.0, math.pi / 2, -math.pi / 4, math.pi, -math.pi, 0.75]
    deg_vals = units.from_armd(
        rad_vals, "deg", limits=limits, gripper_joint=gripper_j, closed_rad=closed_rad, open_rad=open_rad
    )
    assert abs(deg_vals[0] - 0.0) < 1e-4
    assert abs(deg_vals[1] - 90.0) < 1e-4
    assert abs(deg_vals[2] - (-45.0)) < 1e-4
    assert abs(deg_vals[3] - 180.0) < 1e-4
    assert abs(deg_vals[4] - (-180.0)) < 1e-4
    assert abs(deg_vals[5] - 50.0) < 1e-4  # 0.75 is mid-point of [0.0, 1.5]

    rec_rad = units.to_armd(
        deg_vals, "deg", limits=limits, gripper_joint=gripper_j, closed_rad=closed_rad, open_rad=open_rad
    )
    for orig, rec in zip(rad_vals, rec_rad):
        assert abs(orig - rec) < 1e-4


def test_resolve_unit_mode():
    assert units.resolve_unit_mode("rad") == "rad"
    assert units.resolve_unit_mode("so101_norm") == "so101_norm"
    assert units.resolve_unit_mode("deg") == "deg"
    with pytest.raises(ValueError, match="unsupported unit mode"):
        units.resolve_unit_mode("invalid")

    # Auto resolution with explicit metadata
    assert units.resolve_unit_mode("auto", {"unit_mode": "so101_norm"}) == "so101_norm"
    assert units.resolve_unit_mode("auto", {"unit_mode": "deg"}) == "deg"
    assert units.resolve_unit_mode("auto", {"rebot_unit_mode": "so101_norm"}) == "so101_norm"
    assert units.resolve_unit_mode("auto", {}) == "rad"
    assert units.resolve_unit_mode("auto", None) == "rad"

    # Non-radian stats without explicit unit_mode must raise ValueError
    stats_norm = {
        "stats": {
            "observation.state": {
                "max": [95.0, 80.0, 70.0, 50.0, 40.0, 100.0],
                "min": [-95.0, -80.0, -70.0, -50.0, -40.0, 0.0],
            }
        }
    }
    with pytest.raises(ValueError, match="cannot infer unit mode 'auto' from non-radian stats without 'unit_mode'"):
        units.resolve_unit_mode("auto", stats_norm)

    stats_deg = {
        "stats": {
            "observation.state": {
                "max": [180.0, 90.0, 120.0, 150.0, 180.0, 100.0],
                "min": [-180.0, -90.0, -120.0, -150.0, -180.0, 0.0],
            }
        }
    }
    with pytest.raises(ValueError, match="cannot infer unit mode 'auto' from non-radian stats without 'unit_mode'"):
        units.resolve_unit_mode("auto", stats_deg)

    # When explicit unit_mode is provided alongside stats, it is respected
    assert units.resolve_unit_mode("auto", {"unit_mode": "so101_norm", **stats_norm}) == "so101_norm"
    assert units.resolve_unit_mode("auto", {"unit_mode": "deg", **stats_deg}) == "deg"

    # Radian range stats default to rad
    stats_rad = {
        "stats": {
            "observation.state": {
                "max": [3.14, 1.57, 2.0, 1.8, 2.74, 0.0],
                "min": [-3.14, -1.57, -2.0, -1.8, -2.74, -1.5],
            }
        }
    }
    assert units.resolve_unit_mode("auto", stats_rad) == "rad"

    # Action stats with non-radian values also trigger the guard
    stats_action_non_rad = {
        "stats": {
            "action": {
                "max": [50.0, 10.0, 20.0, 5.0, 0.0, 100.0],
                "min": [-50.0, -10.0, -20.0, -5.0, 0.0, 0.0],
            }
        }
    }
    with pytest.raises(ValueError, match="cannot infer unit mode 'auto' from non-radian stats without 'unit_mode'"):
        units.resolve_unit_mode("auto", stats_action_non_rad)


# --------------------------------------------------------------------------- lerobot_recorder.py tests


def test_recorder_unit_mode_so101_norm(tmp_path: Path):
    root = tmp_path / "rec_norm"
    rec = LeRobotRecorder(
        root=root,
        repo_id="test/so101_dataset",
        fps=10,
        camera_url=None,
        armd_host=None,
        task="test task",
        unit_mode="so101_norm",
    )
    # Set mock schema / DOF for 6-DOF SO-ARM101
    rec.arm_dof = 5
    rec.gripper_joint = 5
    rec.profile_id = "so-arm101"
    rec.closed_rad = 0.0
    rec.open_rad = -1.5
    rec.limits = [JointLimit(f"j{i}", -3.14, 3.14, 2.0, 5.0) for i in range(5)] + [
        JointLimit("gripper", 0.0, -1.5, 2.0, 5.0)
    ]

    rec.start_episode(sample=False)
    # Add frame with zero arm angles and closed gripper (0.0 rad)
    rec.add_frame([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Add frame with open gripper (-1.5 rad)
    rec.add_frame([0.0, 0.0, 0.0, 0.0, 0.0, -1.5], [0.0, 0.0, 0.0, 0.0, 0.0, -1.5])
    rec.stop_episode()
    rec.save()

    info_path = root / "meta" / "info.json"
    assert info_path.is_file()
    meta = json.loads(info_path.read_text())
    assert meta["unit_mode"] == "so101_norm"
    assert meta["profile_id"] == "so-arm101"
    assert meta["arm_dof"] == 5
    assert meta["gripper_joint"] == 5

    # Check that data contains normalized values (0..100 for gripper)
    import pyarrow.parquet as pq

    data_file = root / "data" / "chunk-000" / "file-000.parquet"
    table = pq.read_table(data_file)
    states = table.column("observation.state").to_pylist()
    assert len(states) == 2
    # First frame: gripper was 0.0 rad -> 0.0 norm
    assert abs(states[0][5] - 0.0) < 1e-3
    # Second frame: gripper was -1.5 rad -> 100.0 norm
    assert abs(states[1][5] - 100.0) < 1e-3


# --------------------------------------------------------------------------- policy_runner.py tests


def test_policy_runner_so101_6dof_so101_norm(tmp_path: Path):
    from rebot_companion.policy_runner import Policy

    class Mock6DofPolicy(Policy):
        action_dim = 6
        info = {"unit_mode": "so101_norm"}

        def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
            # Observes normalized values and returns normalized action
            st = obs["observation.state"]
            # Action: echo state with small offset
            return np.array(st, dtype=np.float64)

    mock_client = MagicMock()
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    schema_dict = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "orientation_dof": 2,
        "profile_id": "so-arm101",
        "gripper_policy": {"closed_rad": 0.0, "open_rad": -1.5},
        "limits": [
            {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(5)
        ]
        + [
            {
                "name": "gripper",
                "min_position": -1.5,
                "max_position": 0.0,
                "max_velocity": 2.0,
                "max_acceleration": 5.0,
            }
        ],
    }
    mock_res = MagicMock()
    mock_res.json.return_value = schema_dict
    mock_client.request.return_value = mock_res

    pol = Mock6DofPolicy()
    runner = PolicyRunner(mock_client, pol, camera=None, action_units="auto", state_units="auto", fps=10)
    runner._read_arm()

    assert runner.dof == 6
    assert runner.gripper_joint == 5
    assert runner.action_units == "so101_norm"
    assert runner.state_units == "so101_norm"
    assert runner.closed_rad == 0.0
    assert runner.open_rad == -1.5

    # Check observation conversion
    mock_status = MagicMock()
    mock_status.positions = [0.0, 0.0, 0.0, 0.0, 0.0, -1.5]
    obs = runner._observation(mock_status)
    # Gripper at -1.5 rad converts to 100.0 norm
    assert abs(obs["observation.state"][5] - 100.0) < 1e-4


def test_policy_runner_dof_mismatch():
    mock_client = MagicMock()
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    # Arm schema has 6 DOF
    schema_dict = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "limits": [
            {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
    }
    mock_res = MagicMock()
    mock_res.json.return_value = schema_dict
    mock_client.request.return_value = mock_res

    from rebot_companion.policy_runner import Policy

    class Mock7DofPolicy(Policy):
        action_dim = 7

    pol = Mock7DofPolicy()
    runner = PolicyRunner(mock_client, pol, camera=None, fps=10)
    with pytest.raises(RunnerError, match="policy action dimension \\(7\\) does not match arm DOF \\(6\\)"):
        runner._read_arm()


# --------------------------------------------------------------------------- leader_teleop.py tests


class MockLeaderTransport(LeaderTransport):
    """In-memory mock transport for testing Feetech serial communication."""

    def __init__(self) -> None:
        self.written = bytearray()
        self.to_read = bytearray()

    def write(self, data: bytes) -> None:
        self.written.extend(data)

    def read(self, n: int, timeout: float = 0.05) -> bytes:
        chunk = self.to_read[:n]
        self.to_read = self.to_read[n:]
        return bytes(chunk)

    def flush(self) -> None:
        pass


def test_feetech_packet_encode_decode():
    # Encode ping packet for servo 1: ID=1, Length=2, Instruction=0x01
    pkt = encode_packet(1, 0x01, [])
    # 0xFF, 0xFF, 0x01, 0x02, 0x01, checksum: ~(1 + 2 + 1) = ~4 = 0xFB
    assert pkt == bytes([0xFF, 0xFF, 0x01, 0x02, 0x01, 0xFB])

    # Decode response packet: 0xFF, 0xFF, ID=1, Length=4, Error=0x00, Param=0x12, 0x34, Checksum
    params = [0x12, 0x34]
    resp_body = [1, 4, 0x00] + params
    chk = compute_checksum(resp_body)
    resp = bytes([0xFF, 0xFF] + resp_body + [chk])

    sid, err, dec_params, rem = decode_packet(resp)
    assert sid == 1
    assert err == 0
    assert dec_params == bytes(params)
    assert rem == b""

    # Test checksum failure
    corrupt_resp = bytes([0xFF, 0xFF] + resp_body + [(chk + 1) & 0xFF])
    sid, err, dec_params, rem = decode_packet(corrupt_resp)
    assert sid is None


def test_leader_calibration():
    # 5 arm joints + 1 gripper
    calib = LeaderCalibration(
        joints=[JointCalib(center=2048, sign=1) for _ in range(5)],
        gripper=GripperCalib(closed_tick=2048, open_tick=3072),
        servo_ids=[1, 2, 3, 4, 5, 6],
    )
    # At center ticks: arm angles should be 0.0 rad, gripper closed (0.0)
    ticks = {1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 2048}
    rads = calib.ticks_to_rad(ticks)
    for r in rads:
        assert abs(r) < 1e-4

    # Test wrist_roll clamping (servo 5, index 4): 4096 is +pi rad, should clamp to 2.74
    # Default follower_open_rad is 1.5, so gripper at 3072 ticks is fully open (+1.5 rad)
    ticks_wrist = {1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 4095, 6: 3072}
    rads_wrist = calib.ticks_to_rad(ticks_wrist)
    assert abs(rads_wrist[4] - DEFAULT_WRIST_ROLL_LIMITS[1]) < 1e-4
    assert abs(rads_wrist[5] - 1.5) < 1e-4

    # Explicitly test follower_open_rad=-1.5 backward compatibility
    rads_wrist_legacy = calib.ticks_to_rad(ticks_wrist, follower_closed_rad=0.0, follower_open_rad=-1.5)
    assert abs(rads_wrist_legacy[4] - DEFAULT_WRIST_ROLL_LIMITS[1]) < 1e-4
    assert abs(rads_wrist_legacy[5] - (-1.5)) < 1e-4


def test_leader_teleop_bridge_lifecycle_and_ramp():
    from rebot_companion.leader_teleop import FeetechSerialBus

    transport = MockLeaderTransport()
    bus = FeetechSerialBus(transport)
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    # Follower starts at zero angles
    mock_obs.positions = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
            "gripper_policy": {"closed_rad": 0.0, "open_rad": -1.5},
        }
    )

    # Prepare response for bus.read_positions_sync
    # Pack positions for 6 servos: 2048 for all -> 0.0 rad
    sync_resp = bytearray()
    for sid in range(1, 7):
        body = [sid, 4, 0x00, 0x00, 0x08]  # 0x0800 = 2048
        chk = compute_checksum(body)
        sync_resp.extend([0xFF, 0xFF] + body + [chk])
    transport.to_read = sync_resp * 100

    bridge = LeaderTeleopBridge(
        bus,
        mock_session,
        schema,
        fps=50,
        ramp_seconds=0.2,  # 10 steps
        max_gap_rad=0.5,
        park_on_exit=True,
    )

    bridge.align_and_ramp()
    assert bridge.frames_sent == 10
    assert mock_session.servo.call_count == 10

    # Test shutdown
    bridge.close()
    mock_session.unload.assert_called_once_with(wait=True, timeout=15.0)


def test_read_positions_sync_partial_packet_no_hang():
    from rebot_companion.leader_teleop import FeetechSerialBus

    transport = MockLeaderTransport()
    bus = FeetechSerialBus(transport)
    # Feed truncated 5-byte partial frame
    transport.to_read = bytearray(b"\xff\xff\x01\x04\x00")
    # Must terminate immediately without hanging and fallback cleanly
    positions = bus.read_positions_sync([1, 2, 3, 4, 5, 6])
    assert positions == {}


def test_leader_bridge_rejects_missing_servos():
    bus = MagicMock()
    # Missing servo 6
    bus.read_positions_sync.return_value = {1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048}
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    bridge = LeaderTeleopBridge(bus, mock_session, schema)
    with pytest.raises(LeaderError, match=r"missing leader readings for servo IDs \[6\]"):
        bridge.read_leader_target()


def test_leader_bridge_arms_idle_follower_before_ramp():
    bus = MagicMock()
    bus.read_positions_sync.return_value = {1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 2048}

    idle_obs = MagicMock()
    idle_obs.positions = [0.0] * 6
    idle_obs.safety_state = "Idle"
    idle_obs.is_stopped = False
    idle_obs.is_torqued = False
    idle_obs.is_operational = False
    idle_obs.collision = None

    armed_obs = MagicMock()
    armed_obs.positions = [0.0] * 6
    armed_obs.safety_state = "Armed"
    armed_obs.is_stopped = False
    armed_obs.is_torqued = True
    armed_obs.is_operational = True
    armed_obs.collision = None

    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_session.wait_for_observation.side_effect = [idle_obs, armed_obs]
    mock_session.latest_observation.return_value = armed_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    bridge = LeaderTeleopBridge(
        bus,
        mock_session,
        schema,
        fps=10,
        ramp_seconds=0.2,  # 2 steps
        max_gap_rad=0.5,
    )
    bridge.align_and_ramp()
    mock_session.torque.assert_called_once_with(True)
    assert mock_session.servo.call_count == 2


def test_posix_serial_custom_baud_darwin(monkeypatch):
    import struct

    mock_fd = 42
    monkeypatch.setattr("os.open", lambda *a, **k: mock_fd)
    monkeypatch.setattr("os.close", lambda fd: None)
    monkeypatch.setattr("termios.tcgetattr", lambda fd: [0, 0, 0, 0, 0, 0, [0] * 32])
    monkeypatch.setattr("termios.tcsetattr", lambda fd, when, mode: None)
    monkeypatch.delattr("termios.B1000000", raising=False)
    monkeypatch.setattr("sys.platform", "darwin")

    ioctl_calls = []

    def fake_ioctl(fd, request, arg):
        ioctl_calls.append((fd, request, bytes(arg) if isinstance(arg, (bytes, bytearray)) else arg))
        return 0

    monkeypatch.setattr("fcntl.ioctl", fake_ioctl)

    # 1000000 baud is not a standard B1000000 in termios
    transport = PosixSerialTransport("/dev/fake_port", baud=1000000)
    assert transport.fd == mock_fd

    # Verify IOSSIOSPEED (0x80085402) called with packed 8-byte baud
    expected_buf = struct.pack("L", 1000000)
    assert len(ioctl_calls) == 1
    assert ioctl_calls[0][0] == mock_fd
    assert ioctl_calls[0][1] == 0x80085402
    assert ioctl_calls[0][2] == expected_buf

    # Test error handling on darwin ioctl failure
    def failing_ioctl(fd, request, arg):
        raise OSError("ioctl failure")

    monkeypatch.setattr("fcntl.ioctl", failing_ioctl)
    with pytest.raises(LeaderError, match=r"failed to set custom baud 1000000 on macOS for /dev/fake_port"):
        PosixSerialTransport("/dev/fake_port", baud=1000000)

    # Test unsupported platform
    monkeypatch.setattr("sys.platform", "win32")
    with pytest.raises(LeaderError, match=r"custom baud 1000000 is unsupported on win32 without pyserial"):
        PosixSerialTransport("/dev/fake_port", baud=1000000)

    # Test linux failure raising LeaderError
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("fcntl.ioctl", failing_ioctl)
    with pytest.raises(LeaderError, match=r"failed to set custom baud 1000000 on Linux for /dev/fake_port"):
        PosixSerialTransport("/dev/fake_port", baud=1000000)


def test_leader_bridge_rejects_7dof_before_torque_or_servo():
    bus = MagicMock()
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.is_stopped = False
    mock_obs.collision = None
    mock_obs.positions = [0.0] * 7  # 7-DOF positions
    mock_obs.is_torqued = False
    mock_obs.is_operational = False
    mock_session.wait_for_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "gripper_joint": 6,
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

    with pytest.raises(LeaderError, match="expected 6 DOF for SO-ARM101"):
        bridge = LeaderTeleopBridge(bus, mock_session, schema)
        bridge.align_and_ramp()

    # Crucial safety check: torque and servo MUST NOT have been called
    mock_session.torque.assert_not_called()
    mock_session.servo.assert_not_called()
    bus.read_positions_sync.assert_not_called()


def test_leader_teleop_main_rejects_7dof_before_session(monkeypatch, capsys):
    from rebot_companion import leader_teleop

    mock_transport = MagicMock()
    monkeypatch.setattr(leader_teleop, "open_serial_transport", lambda *a, **k: mock_transport)

    mock_schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "gripper_joint": 6,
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
    mock_client = MagicMock()
    mock_client.get_schema.return_value = mock_schema
    monkeypatch.setattr(leader_teleop, "ArmdClient", lambda *a, **k: mock_client)

    session_created = False

    def fake_arm_session(*a, **k):
        nonlocal session_created
        session_created = True
        return MagicMock()

    monkeypatch.setattr(leader_teleop, "ArmSession", fake_arm_session)

    rc = leader_teleop.main(["--leader-port", "/dev/null", "--arm-host", "127.0.0.1"])
    assert rc == 1
    assert not session_created
    mock_transport.close.assert_called_once()
    err = capsys.readouterr().err
    assert "unsupported arm schema (dof=7, arm_dof=6)" in err


def test_recorder_fetch_schema_normalizes_plain_host(tmp_path, monkeypatch):
    from rebot._http import host_url

    # Verify host_url argument order
    assert host_url("http", "192.168.16.1", 8765) == "http://192.168.16.1:8765"

    recorded_client_hosts = []
    recorded_requests = []

    class FakeArmdClient:
        def __init__(self, host_or_url: str):
            recorded_client_hosts.append(host_or_url)

        def get_schema(self):
            return ObservationSchema.from_dict(
                {
                    "dof": 6,
                    "arm_dof": 5,
                    "gripper_joint": 5,
                    "limits": [
                        {
                            "name": f"j{i}",
                            "min_position": -3.14,
                            "max_position": 3.14,
                            "max_velocity": 2.0,
                            "max_acceleration": 5.0,
                        }
                        for i in range(6)
                    ],
                }
            )

    def fake_request(method, url, **kwargs):
        recorded_requests.append((method, url))
        resp = MagicMock()
        resp.ok = True
        resp.json.return_value = {"points": []}
        return resp

    monkeypatch.setattr("rebot.client.ArmdClient", FakeArmdClient)
    monkeypatch.setattr("rebot._http.request", fake_request)

    recorder = LeRobotRecorder(tmp_path / "rec", "test/repo", armd_host="192.168.16.1", fps=10)
    recorder._fetch_schema()

    assert recorded_client_hosts == ["http://192.168.16.1:8765"]


def test_lerobot_recorder_fetch_schema_7dof_fallback(monkeypatch, tmp_path):
    # Joint 6 has B601 limits [-5.7, 0.0]
    limits_b601 = [
        {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
        for i in range(6)
    ] + [{"name": "gripper", "min_position": -5.7, "max_position": 0.0, "max_velocity": 2.0, "max_acceleration": 5.0}]

    mock_schema = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "gripper_joint": 6,
            "joint_names": [f"j{i}" for i in range(7)],
            "gripper_policy": None,
            "limits": limits_b601,
        }
    )

    current_schema = mock_schema

    class FakeArmdClient:
        def __init__(self, host_url):
            pass

        def get_schema(self):
            return current_schema

    monkeypatch.setattr("rebot.client.ArmdClient", FakeArmdClient)

    rec = LeRobotRecorder(tmp_path / "rec", "test/repo", armd_host="192.168.16.1", fps=10)
    rec._fetch_schema()
    assert rec.closed_rad == 0.0
    assert rec.open_rad == -5.7

    # Partial gripper_policy with closed_rad only on B601 resolves open_rad from limits
    mock_schema_partial = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 6,
            "gripper_joint": 6,
            "gripper_policy": {"closed_rad": 0.12},
            "limits": limits_b601,
        }
    )
    current_schema = mock_schema_partial
    rec2 = LeRobotRecorder(tmp_path / "rec2", "test/repo2", armd_host="192.168.16.1", fps=10)
    rec2._fetch_schema()
    assert rec2.closed_rad == 0.12
    assert rec2.open_rad == -5.7

    # Partial gripper_policy on so_arm101 never leaves open_rad at -5.7
    so_limits = [
        {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
        for i in range(5)
    ] + [
        {"name": "gripper", "min_position": 0.0, "max_position": 1.745329, "max_velocity": 2.0, "max_acceleration": 5.0}
    ]
    mock_schema_so = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "gripper_policy": {"closed_rad": 0.0},
            "limits": so_limits,
        }
    )
    current_schema = mock_schema_so
    rec3 = LeRobotRecorder(tmp_path / "rec3", "test/repo3", armd_host="192.168.16.1", fps=10)
    rec3._fetch_schema()
    assert rec3.closed_rad == 0.0
    assert rec3.open_rad == 1.745329


def test_pretrained_info_resolves_so101_norm_for_lerobot_policy(tmp_path):
    dataset_dir = tmp_path / "ds"
    (dataset_dir / "meta").mkdir(parents=True)
    (dataset_dir / "meta" / "info.json").write_text(json.dumps({"unit_mode": "so101_norm", "fps": 30}))
    (dataset_dir / "meta" / "stats.json").write_text(json.dumps({"observation.state": {"min": [0.0], "max": [1.0]}}))

    policy_dir = tmp_path / "policy"
    policy_dir.mkdir(parents=True)
    (policy_dir / "train_config.json").write_text(json.dumps({"dataset": {"root": str(dataset_dir)}}))

    info = pretrained_info(policy_dir)
    assert info is not None
    assert info["unit_mode"] == "so101_norm"
    assert "stats" in info

    from rebot_companion.policy_runner import Policy

    class DummyPolicy(Policy):
        action_dim = 6
        fps = 30

        def __init__(self, info_dict):
            self.info = info_dict

    policy = DummyPolicy(info)
    mock_client = MagicMock()
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_res = MagicMock()
    mock_res.json.return_value = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "limits": [
            {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
    }
    mock_client.request.return_value = mock_res

    runner = PolicyRunner(
        mock_client, policy, camera=None, action_units="auto", state_units="auto", operator_present=True
    )
    runner._read_arm()
    assert runner.action_units == "so101_norm"
    assert runner.state_units == "so101_norm"


# --------------------------------------------------------------------------- mcp_server.py tests


@needs_mcp
def test_mcp_server_auto_yaw_on_orient_dof_2():
    mock_client = MagicMock()
    # Arm schema with orient_dof == 2 (5-DOF arm)
    mock_schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "orientation_dof": 2,
            "capabilities": {"version": 7, "auto_yaw": True},
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    mock_client.get_schema.return_value = mock_schema
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}

    ctrl = Controller(mock_client, grabber=MagicMock(), detector=MagicMock())
    mock_session = MagicMock()
    mock_session.has_lease = True
    mock_session.lease_lost = None
    mock_session.closed_reason = None
    ctrl.session = mock_session
    ctrl.observation = MagicMock(return_value=None)
    mock_obs = MagicMock()
    mock_obs.tcp = None
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = None
    mock_session.latest_observation.return_value = mock_obs
    mock_session.move_pose.return_value = MagicMock(
        code="OK",
        message="",
        position=[0.2, 0.0, 0.2],
        rpy=[0.0, 0.0, 0.0],
        success=True,
        duration_s=1.0,
        positions=[0.0] * 6,
        collision=False,
        error=None,
    )

    # Calling move_to with roll/pitch and yaw_deg=None -> should pass auto_yaw=True and yaw=0.0
    ctrl.move_to(0.2, 0.0, 0.2, roll_deg=10.0, pitch_deg=20.0, yaw_deg=None, quat=None, speed_mps=None, timeout_s=None)
    _, kwargs = mock_session.move_pose.call_args
    assert kwargs.get("auto_yaw") is True
    assert kwargs.get("rpy")[2] == 0.0

    # Calling move_to with explicit yaw_deg on orient_dof=2 -> auto_yaw=None
    ctrl.move_to(0.2, 0.0, 0.2, roll_deg=10.0, pitch_deg=20.0, yaw_deg=30.0, quat=None, speed_mps=None, timeout_s=None)
    _, kwargs = mock_session.move_pose.call_args
    assert kwargs.get("auto_yaw") is None
    assert abs(kwargs.get("rpy")[2] - math.radians(30.0)) < 1e-4


@needs_mcp
def test_mcp_server_schema_fallback_7dof():
    mock_client = MagicMock()
    # Schema endpoint raises Exception -> trigger fallback
    mock_client.get_schema.side_effect = Exception("schema not supported")

    ctrl = Controller(mock_client, grabber=MagicMock(), detector=MagicMock())
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 7  # 7-DOF legacy mock
    ctrl.observation = MagicMock(return_value=mock_obs)

    schema = ctrl.schema()
    assert schema.dof == 7
    assert schema.gripper_joint == 6
    assert ctrl.gripper_joint() == 6
    assert mock_client.get_schema.call_count == 1
    # Cooldown prevents hammering get_schema on immediate retry
    ctrl.schema()
    assert mock_client.get_schema.call_count == 1
    # Must NOT permanently cache synthetic schema
    assert ctrl._schema is None

    # When cooldown expires and get_schema recovers, next call returns real schema
    real_schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [],
        }
    )
    mock_client.get_schema.side_effect = None
    mock_client.get_schema.return_value = real_schema
    ctrl._last_schema_attempt = 0.0  # simulate cooldown expiry
    schema2 = ctrl.schema()
    assert schema2.dof == 6
    assert ctrl._schema is real_schema


def test_arm_session_does_not_permanently_cache_failed_schema():
    mock_client = MagicMock(spec=ArmdClient)
    mock_client.get_schema.side_effect = Exception("schema fetch failed")
    session = ArmSession(mock_client, safe_exit="off")
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 7
    session.latest_observation = MagicMock(return_value=mock_obs)

    # When get_schema fails, gripper_joint falls back to 6 for 7-DOF obs
    gj = session.gripper_joint
    assert gj == 6
    assert session._schema is None
    assert session._gripper_joint is _GRIPPER_UNSET
    assert mock_client.get_schema.call_count == 1

    # Immediate call within cooldown does not hit get_schema again
    assert session.gripper_joint == 6
    assert mock_client.get_schema.call_count == 1

    # When cooldown expires and get_schema later succeeds, it sets real schema and real gripper_joint
    real_schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [],
        }
    )
    mock_client.get_schema.side_effect = None
    mock_client.get_schema.return_value = real_schema
    session._last_schema_attempt = 0.0  # simulate cooldown expiry

    gj2 = session.gripper_joint
    assert gj2 == 5
    assert session._schema is real_schema
    assert session._gripper_joint == 5


def test_leader_feetech_sync_opcodes():
    assert INST_SYNC_READ == 0x82
    assert INST_SYNC_WRITE == 0x83
    mock_transport = MagicMock()
    bus = FeetechSerialBus(mock_transport)
    mock_transport.read.return_value = b""
    bus.read_positions_sync([1, 2])
    pkt = mock_transport.write.call_args_list[0][0][0]
    assert pkt[4] == 0x82


def test_decode_packet_invalid_length_guard():
    # length byte = 0 (< 2)
    bad_buf = b"\xff\xff\x01\x00\x00\x00"
    sid, err, params, rem = decode_packet(bad_buf)
    assert sid is None and err is None and params is None
    assert rem == bad_buf[2:]

    # length byte = 1 (< 2) followed by valid packet
    valid_pkt = encode_packet(1, 0x01, [0x00])
    combined = b"\xff\xff\x01\x01" + valid_pkt
    sid, err, params, rem = decode_packet(combined)
    assert sid is None
    sid2, err2, params2, _ = decode_packet(rem)
    assert sid2 == 1


def test_leader_calibration_validation_and_parsing():
    # Valid calibration with drive_mode (0 -> +1, 1 -> -1)
    cal_dict = {
        "joints": [
            {"center": 2048, "drive_mode": 0},
            {"center": 1000, "drive_mode": 1},
            {"center": 2048, "sign": 1},
            {"center": 2048, "sign": -1},
            {"center": 2048},
        ],
        "gripper": {"closed_tick": 2000, "open_tick": 3000},
        "servo_ids": [1, 2, 3, 4, 5, 6],
    }
    cal = LeaderCalibration.load(cal_dict)
    assert cal.joints[0].sign == 1
    assert cal.joints[1].sign == -1
    assert cal.joints[2].sign == 1
    assert cal.joints[3].sign == -1
    assert cal.joints[4].sign == 1

    # drive_mode with boolean
    cal_bool = LeaderCalibration.load(
        {
            "joints": [
                {"center": 2048, "drive_mode": False},
                {"center": 2048, "drive_mode": True},
                {"center": 2048},
                {"center": 2048},
                {"center": 2048},
            ]
        }
    )
    assert cal_bool.joints[0].sign == 1
    assert cal_bool.joints[1].sign == -1

    # Invalid drive_mode
    with pytest.raises(LeaderError, match="invalid 'drive_mode'"):
        LeaderCalibration.load({"joints": [{"center": 2048, "drive_mode": 2}] + [{"center": 2048}] * 4})

    # Invalid sign
    with pytest.raises(LeaderError, match="'sign' must be 1 or -1"):
        LeaderCalibration.load({"joints": [{"center": 2048, "sign": 0}] + [{"center": 2048}] * 4})

    # invalid non-numeric homing_offset must be rejected
    with pytest.raises(LeaderError, match="invalid 'homing_offset'"):
        LeaderCalibration.load({"joints": [{"homing_offset": "bad"}] + [{"center": 2048}] * 4})
    # valid homing_offset without center defaults center to 2048
    calib_ho = LeaderCalibration.load({"joints": [{"homing_offset": 500}] + [{"center": 2048}] * 4})
    assert calib_ho.joints[0].center == 2048

    # joints list length != 5 must be rejected
    with pytest.raises(LeaderError, match="'joints' list must contain exactly 5"):
        LeaderCalibration.load({"joints": [{"center": 2048}] * 4})

    # servo_ids length != 6 or duplicate
    with pytest.raises(LeaderError, match="servo_ids must contain exactly 6"):
        LeaderCalibration(servo_ids=[1, 2, 3, 4, 5])
    with pytest.raises(LeaderError, match="servo_ids must be 6 unique integers"):
        LeaderCalibration(servo_ids=[1, 1, 3, 4, 5, 6])

    # center tick out of range [0, 4096)
    with pytest.raises(LeaderError, match="center must be in"):
        LeaderCalibration(joints=[JointCalib(center=-1)] + [JointCalib()] * 4)
    with pytest.raises(LeaderError, match="center must be in"):
        LeaderCalibration(joints=[JointCalib(center=4096)] + [JointCalib()] * 4)


def test_leader_bridge_preflight_failure_no_unload():
    bus = MagicMock()
    bus.read_positions_sync.return_value = {1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 2048}
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [1.0] * 6  # Gap > 0.5 rad
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    bridge = LeaderTeleopBridge(
        bus, mock_session, schema, fps=50, ramp_seconds=0.2, max_gap_rad=0.5, operator_present=False
    )
    assert bridge._activated is False
    with pytest.raises(LeaderError, match="alignment gap .* exceeds --max-gap-rad"):
        bridge.align_and_ramp()

    assert bridge._activated is False
    bridge.close()
    mock_session.unload.assert_not_called()


def test_leader_bridge_hard_gap_ceiling():
    bus = MagicMock()
    bus.read_positions_sync.return_value = {1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 2048}
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [3.5] * 6  # Gap > pi
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -4.0,
                    "max_position": 4.0,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    bridge = LeaderTeleopBridge(
        bus,
        mock_session,
        schema,
        fps=50,
        ramp_seconds=0.2,
        max_gap_rad=0.5,
        operator_present=True,
        allow_large_gap=True,
    )
    with pytest.raises(LeaderError, match="exceeds hard limit"):
        bridge.align_and_ramp()
    assert bridge._activated is False
    bridge.close()
    mock_session.unload.assert_not_called()


def test_leader_bridge_follower_fault_and_stale_telemetry():
    bus = MagicMock()
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=10, ramp_seconds=0.2)

    # Collision active raises
    coll_obs = MagicMock()
    coll_obs.is_stopped = False
    coll_obs.collision = {"active": True, "joint": 1}
    with pytest.raises(LeaderError, match="collision hold active"):
        bridge._check_follower_healthy(coll_obs)

    # Motion limit blocked/torque raises
    ml_obs = MagicMock()
    ml_obs.is_stopped = False
    ml_obs.collision = None
    ml_obs.motion_limit = {"reason": "blocked", "joint": 2}
    with pytest.raises(LeaderError, match="follower motion limit active: blocked"):
        bridge._check_follower_healthy(ml_obs)

    # Stale telemetry raises when unchanged longer than threshold
    healthy_obs = MagicMock()
    healthy_obs.is_stopped = False
    healthy_obs.collision = None
    healthy_obs.motion_limit = None
    healthy_obs.is_torqued = True
    healthy_obs.is_operational = True
    healthy_obs.timestamp = 10.0
    mock_session._frames = 100

    bridge._check_follower_healthy(healthy_obs)
    # Fast forward receipt time beyond max(0.5, 5.0 / 10) = 0.5s
    bridge._last_obs_time = time.monotonic() - 0.6
    with pytest.raises(LeaderError, match="follower telemetry is stale"):
        bridge._check_follower_healthy(healthy_obs)


def test_pretrained_info_checkpoint_local_meta(tmp_path: Path):
    ckpt_dir = tmp_path / "checkpoint_001000"
    meta_dir = ckpt_dir / "meta"
    meta_dir.mkdir(parents=True)
    info_json = meta_dir / "info.json"
    info_json.write_text(json.dumps({"unit_mode": "so101_norm", "fps": 50}))
    stats_json = meta_dir / "stats.json"
    stats_json.write_text(json.dumps({"observation.state": {"min": [-100.0] * 6, "max": [100.0] * 6}}))

    info = pretrained_info(ckpt_dir)
    assert info is not None
    assert info["unit_mode"] == "so101_norm"
    assert "stats" in info
    assert info["stats"]["observation.state"]["max"] == [100.0] * 6


def test_recorder_and_policy_runner_partial_policy_match(tmp_path: Path, monkeypatch):
    so_limits = [
        {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
        for i in range(5)
    ] + [
        {"name": "gripper", "min_position": 0.0, "max_position": 1.745329, "max_velocity": 2.0, "max_acceleration": 5.0}
    ]
    raw_schema = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "profile_id": "so-arm101",
        "gripper_policy": {"closed_rad": 0.0},
        "limits": so_limits,
    }
    schema = ObservationSchema.from_dict(raw_schema)

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def get_schema(self):
            return schema

        def get_safety_describe(self):
            return {"device": {"follower": "mock"}}

        def request(self, method, path, **kwargs):
            resp = MagicMock()
            resp.ok = True
            resp.json.return_value = raw_schema
            return resp

    monkeypatch.setattr("rebot.client.ArmdClient", FakeClient)

    rec = LeRobotRecorder(tmp_path / "rec", "test/repo", armd_host="127.0.0.1", fps=10)
    rec._fetch_schema()

    runner = PolicyRunner(FakeClient(), parse_policy("sine:1:0.1:2.0"))
    runner._read_arm()

    assert rec.closed_rad == runner.closed_rad == 0.0
    assert rec.open_rad == runner.open_rad == 1.745329


def test_arm_status_loads_parsing():
    raw_with_loads = {
        "timestamp": 123.456,
        "positions": [0.0] * 6,
        "loads": [0.0, 0.12, -0.05, 0.02, 0.0, 0.01],
    }
    status = ArmStatus.from_dict(raw_with_loads)
    assert status.loads == [0.0, 0.12, -0.05, 0.02, 0.0, 0.01]

    raw_without_loads = {
        "timestamp": 123.456,
        "positions": [0.0] * 6,
    }
    status_none = ArmStatus.from_dict(raw_without_loads)
    assert status_none.loads is None


# --------------------------------------------------------------------------- Round 2 review regression tests


def test_replay_policy_loads_stats_json_when_missing_in_info(tmp_path: Path):
    ds = tmp_path / "ds_no_info_stats"
    (ds / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (ds / "data" / "chunk-000").mkdir(parents=True)

    info = {
        "fps": 10,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
    }
    (ds / "meta" / "info.json").write_text(json.dumps(info))

    stats = {
        "observation.state": {
            "min": [-100.0, -100.0, -100.0, -100.0, -100.0, 0.0],
            "max": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        },
        "action": {
            "min": [-100.0, -100.0, -100.0, -100.0, -100.0, 0.0],
            "max": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        },
    }
    (ds / "meta" / "stats.json").write_text(json.dumps(stats))

    import pyarrow as pa
    import pyarrow.parquet as pq

    ep_tbl = pa.table(
        {
            "episode_index": [0],
            "data/chunk_index": [0],
            "data/file_index": [0],
        }
    )
    pq.write_table(ep_tbl, ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    data_tbl = pa.table(
        {
            "episode_index": [0, 0],
            "action": [[0.0] * 6, [10.0] * 6],
        }
    )
    pq.write_table(data_tbl, ds / "data" / "chunk-000" / "file-000.parquet")

    from rebot_companion.policy_runner import ReplayPolicy

    pol = ReplayPolicy(ds, 0)
    assert "stats" in pol.info
    assert pol.info["stats"]["observation.state"]["min"][0] == -100.0

    with pytest.raises(ValueError, match="cannot infer unit mode 'auto' from non-radian stats"):
        units.resolve_unit_mode("auto", pol.info)


def test_pretrained_info_finds_stats_without_info_json(tmp_path: Path):
    ds = tmp_path / "ds_stats_only"
    (ds / "meta").mkdir(parents=True)
    stats = {"observation.state": {"min": [-3.14], "max": [3.14]}}
    (ds / "meta" / "stats.json").write_text(json.dumps(stats))

    info = pretrained_info(ds)
    assert info is not None
    assert "stats" in info
    assert info["stats"]["observation.state"]["min"] == [-3.14]


def test_resolve_unit_mode_require_metadata():
    # Backward compatibility: require_metadata=False defaults to "rad"
    assert units.resolve_unit_mode("auto", {}) == "rad"
    assert units.resolve_unit_mode("auto", None) == "rad"
    assert units.resolve_unit_mode("auto", {}, require_metadata=False) == "rad"

    # require_metadata=True fails closed if metadata/stats missing or without unit_mode
    with pytest.raises(ValueError, match="cannot infer unit mode 'auto' without explicit 'unit_mode' in metadata"):
        units.resolve_unit_mode("auto", {}, require_metadata=True)
    with pytest.raises(ValueError, match="cannot infer unit mode 'auto' without explicit 'unit_mode' in metadata"):
        units.resolve_unit_mode("auto", None, require_metadata=True)

    # require_metadata=True succeeds when explicit unit_mode is present
    assert units.resolve_unit_mode("auto", {"unit_mode": "so101_norm"}, require_metadata=True) == "so101_norm"
    assert units.resolve_unit_mode("auto", {"rebot_unit_mode": "deg"}, require_metadata=True) == "deg"

    # require_metadata=True fails closed even with action/state stats within [0, 5] without unit_mode
    usable_meta = {
        "stats": {
            "observation.state": {"min": [-2.0], "max": [2.0]},
            "action": {"min": [0.0], "max": [5.0]},
        }
    }
    with pytest.raises(ValueError, match="cannot infer unit mode 'auto' without explicit 'unit_mode' in metadata"):
        units.resolve_unit_mode("auto", usable_meta, require_metadata=True)

    # but with require_metadata=False, it infers "rad" for [0, 5] stats
    assert units.resolve_unit_mode("auto", usable_meta, require_metadata=False) == "rad"


def test_policy_runner_fails_closed_on_so_arm_when_metadata_missing():
    from rebot_companion.policy_runner import ReplayPolicy

    class MockReplay(ReplayPolicy):
        def __init__(self):
            self.name = "replay:mock:0"
            self.fps = 10
            self.action_dim = 6
            self.actions = np.zeros((2, 6))
            self.info = {}  # No unit_mode, no stats

    raw_schema = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "profile_id": "so-arm101",
        "limits": [
            {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
    }
    schema = ObservationSchema.from_dict(raw_schema)

    class FakeClient:
        def get_schema(self):
            return schema

        def request(self, method, path, **kwargs):
            resp = MagicMock()
            resp.ok = True
            resp.json.return_value = raw_schema
            return resp

        def get_safety_describe(self):
            return {"device": {"follower": "mock"}}

    runner = PolicyRunner(FakeClient(), MockReplay())
    with pytest.raises(
        (ValueError, RunnerError), match="cannot infer unit mode 'auto' without explicit 'unit_mode' in metadata"
    ):
        runner._read_arm()


def test_recorder_fetch_schema_retry_and_strict_validation(tmp_path: Path, monkeypatch):
    class FailingClient:
        def __init__(self, host_or_url: str):
            pass

        def get_schema(self):
            raise ConnectionRefusedError("armd down")

    monkeypatch.setattr("rebot.client.ArmdClient", FailingClient)

    rec_rad = LeRobotRecorder(
        tmp_path / "rec_rad", "test/repo", armd_host="192.168.1.1", fps=10, unit_mode="rad", camera_url=None
    )
    rec_rad._fetch_schema()
    assert rec_rad._schema_fetched is False

    rec_norm = LeRobotRecorder(
        tmp_path / "rec_norm", "test/repo", armd_host="192.168.1.1", fps=10, unit_mode="so101_norm", camera_url=None
    )
    with pytest.raises(RuntimeError, match="failed to fetch schema from armd"):
        rec_norm._fetch_schema()
    assert rec_norm._schema_fetched is False

    class NoLimitsClient:
        def __init__(self, host_or_url: str):
            pass

        def get_schema(self):
            return ObservationSchema.from_dict({"dof": 6, "arm_dof": 5, "gripper_joint": 5, "limits": []})

    monkeypatch.setattr("rebot.client.ArmdClient", NoLimitsClient)
    rec_norm2 = LeRobotRecorder(
        tmp_path / "rec_norm2", "test/repo", armd_host="192.168.1.1", fps=10, unit_mode="so101_norm", camera_url=None
    )
    with pytest.raises(RuntimeError, match="joint limits required for non-radian unit_mode"):
        rec_norm2._fetch_schema()
    assert rec_norm2._schema_fetched is False

    class NoGripperClient:
        def __init__(self, host_or_url: str):
            pass

        def get_schema(self):
            return ObservationSchema.from_dict(
                {
                    "dof": 5,
                    "arm_dof": 5,
                    "gripper_joint": None,
                    "limits": [
                        {
                            "name": f"j{i}",
                            "min_position": -3.14,
                            "max_position": 3.14,
                            "max_velocity": 2.0,
                            "max_acceleration": 5.0,
                        }
                        for i in range(5)
                    ],
                }
            )

    monkeypatch.setattr("rebot.client.ArmdClient", NoGripperClient)
    rec_norm3 = LeRobotRecorder(
        tmp_path / "rec_norm3", "test/repo", armd_host="192.168.1.1", fps=10, unit_mode="so101_norm", camera_url=None
    )
    with pytest.raises(RuntimeError, match="gripper_joint required for unit_mode 'so101_norm'"):
        rec_norm3._fetch_schema()


def test_recorder_add_frame_strict_limit_validation(tmp_path: Path):
    rec = LeRobotRecorder(
        tmp_path / "rec_strict", "test/repo", fps=10, unit_mode="deg", armd_host=None, camera_url=None
    )
    rec.start_episode(sample=False)
    with pytest.raises(RuntimeError, match="requires joint limits matching state dim"):
        rec.add_frame([0.0] * 6, [0.0] * 6)


def test_leader_teleop_exit_codes_and_fault_code_reporting():
    bus = MagicMock()
    session = MagicMock()
    session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    bridge = LeaderTeleopBridge(bus, session, schema, fps=10, ramp_seconds=0.2)

    # 1. Fault code reported correctly from dict obs.fault
    obs_fault = MagicMock()
    obs_fault.is_stopped = True
    obs_fault.safety_state = "Fault"
    obs_fault.fault = {"code": "THERMAL_TRIP", "message": "Motor overheated"}
    with pytest.raises(LeaderError, match=r"follower is in Fault \(THERMAL_TRIP\)"):
        bridge._check_follower_healthy(obs_fault)

    # 2. bridge.run() records error on align_and_ramp failure
    session.wait_for_observation.side_effect = Exception("connection lost")
    bridge.run()
    assert bridge._error is not None
    assert "connection lost" in str(bridge._error)

    # 3. Clean completion without error
    bridge._error = None
    bridge._stop = True
    bridge.align_and_ramp = MagicMock()
    bridge.run()
    assert bridge._error is None

    # 4. KeyboardInterrupt propagates without setting bridge._error
    bridge._error = None
    bridge.align_and_ramp = MagicMock(side_effect=KeyboardInterrupt("Ctrl-C"))
    with pytest.raises(KeyboardInterrupt):
        bridge.run()
    assert bridge._error is None


@needs_mcp
def test_schema_cooldown_initial_sentinel_allows_early_monotonic(monkeypatch):
    """When time.monotonic() is small (e.g. 1.0 in a fresh container), first schema call must succeed."""
    monkeypatch.setattr(time, "monotonic", lambda: 1.0)

    # 1. ArmSession
    client = MagicMock()
    schema = ObservationSchema.from_dict({"dof": 7, "arm_dof": 6, "gripper_joint": 6})
    client.get_schema.return_value = schema

    session = ArmSession(client)
    assert session._last_schema_attempt is None
    # First call must make the client call even though monotonic() == 1.0 < 5.0
    res = session.schema()
    assert res == schema
    assert client.get_schema.call_count == 1
    assert session._last_schema_attempt is None

    # 2. Controller in mcp_server
    from rebot_companion.mcp_server import Controller

    mcp_client = MagicMock()
    mcp_client.get_schema.return_value = schema
    controller = Controller(mcp_client, MagicMock(), MagicMock())
    assert controller._last_schema_attempt is None
    res_mcp = controller.schema()
    assert res_mcp == schema
    assert mcp_client.get_schema.call_count == 1
    assert controller._last_schema_attempt is None


def test_operator_present_enforces_max_gap_unless_allow_large_gap():
    bus = MagicMock()
    bus.read_positions_sync.return_value = {1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 2048}
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [0.8] * 6  # gap 0.8 rad: > max_gap_rad (0.5), < HARD_MAX_GAP_RAD (pi)
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    # 1. operator_present=True alone MUST NOT bypass max_gap_rad
    bridge1 = LeaderTeleopBridge(
        bus,
        mock_session,
        schema,
        fps=50,
        ramp_seconds=0.2,
        max_gap_rad=0.5,
        operator_present=True,
        allow_large_gap=False,
    )
    with pytest.raises(LeaderError, match="alignment gap .* exceeds --max-gap-rad"):
        bridge1.align_and_ramp()
    assert bridge1._activated is False

    # 2. allow_large_gap=True permits gap exceeding max_gap_rad up to pi
    mock_session.servo.side_effect = lambda cmd: setattr(mock_obs, "positions", list(cmd))
    bridge2 = LeaderTeleopBridge(
        bus,
        mock_session,
        schema,
        fps=50,
        ramp_seconds=0.2,
        max_gap_rad=0.5,
        operator_present=False,
        allow_large_gap=True,
    )
    bridge2.align_and_ramp()
    assert bridge2._activated is True

    # 3. allow_large_gap=True STILL enforces HARD_MAX_GAP_RAD (pi)
    mock_obs.positions = [3.5] * 6
    bridge3 = LeaderTeleopBridge(
        bus,
        mock_session,
        schema,
        fps=50,
        ramp_seconds=0.2,
        max_gap_rad=0.5,
        operator_present=True,
        allow_large_gap=True,
    )
    with pytest.raises(LeaderError, match="exceeds hard limit"):
        bridge3.align_and_ramp()
    assert bridge3._activated is False


def test_leader_bridge_post_torque_gap_growth_fails_before_ramp():
    bus = MagicMock()
    # Leader starts at 0.1 rad
    bus.read_positions_sync.return_value = {1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 2048}

    idle_obs = MagicMock()
    idle_obs.positions = [0.0] * 6  # initial gap: 0.1 rad <= 0.5 rad (passes)
    idle_obs.safety_state = "Idle"
    idle_obs.is_stopped = False
    idle_obs.is_torqued = False
    idle_obs.is_operational = False
    idle_obs.collision = None

    armed_obs = MagicMock()
    armed_obs.positions = [0.8] * 6  # post-torque sag: gap grows to 0.8 rad > 0.5 rad!
    armed_obs.safety_state = "Armed"
    armed_obs.is_stopped = False
    armed_obs.is_torqued = True
    armed_obs.is_operational = True
    armed_obs.collision = None

    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_session.wait_for_observation.side_effect = [idle_obs, armed_obs]
    mock_session.latest_observation.return_value = armed_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    bridge = LeaderTeleopBridge(
        bus, mock_session, schema, fps=10, ramp_seconds=0.2, max_gap_rad=0.5, allow_large_gap=False
    )
    with pytest.raises(LeaderError, match="post-torque alignment gap .* exceeds --max-gap-rad"):
        bridge.align_and_ramp()

    # Torque was requested, but servo was NOT called due to post-torque gap failure
    mock_session.torque.assert_called_once_with(True)
    mock_session.servo.assert_not_called()
    assert bridge._activated is True
    bridge.close()
    mock_session.unload.assert_called_once_with(wait=True, timeout=15.0)


def test_auto_detect_leader_port_and_ping_ids(monkeypatch):
    from rebot_companion import leader_teleop
    from rebot_companion.leader_teleop import auto_detect_leader_port

    # 1. FeetechSerialBus ping & ping_ids
    transport = MockLeaderTransport()
    bus = FeetechSerialBus(transport)

    # Response packet for servo: FF FF ID 02 00 Checksum
    def make_ping_resp(sid):
        body = [sid, 2, 0x00]
        return bytes([0xFF, 0xFF] + body + [compute_checksum(body)])

    transport.to_read = bytearray(make_ping_resp(1))
    assert bus.ping(1) is True
    transport.to_read = bytearray(make_ping_resp(2))
    assert bus.ping(1) is False  # ID mismatch

    # Feed pings for IDs 1..6
    transport.to_read = bytearray(b"".join(make_ping_resp(i) for i in range(1, 7)))
    assert bus.ping_ids([1, 2, 3, 4, 5, 6]) == [1, 2, 3, 4, 5, 6]

    # Feed pings missing ID 4
    transport.to_read = bytearray(b"".join(make_ping_resp(i) for i in [1, 2, 3, 5, 6]))
    assert bus.ping_ids([1, 2, 3, 4, 5, 6]) == [1, 2, 3]

    # 2. auto_detect_leader_port selecting correct port
    monkeypatch.setattr(
        leader_teleop.glob, "glob", lambda pat: ["/dev/ttyACM0", "/dev/ttyUSB0"] if "ACM" in pat else []
    )

    class FakeProbeTransport(MockLeaderTransport):
        def __init__(self, port, **kwargs):
            super().__init__()
            self.port = port
            if port == "/dev/ttyUSB0":
                self.to_read = bytearray(b"".join(make_ping_resp(i) for i in range(1, 7)) * 5)
            else:
                self.to_read = bytearray()

        def close(self):
            pass

    monkeypatch.setattr(leader_teleop, "open_serial_transport", lambda port, **k: FakeProbeTransport(port))
    selected = auto_detect_leader_port(servo_ids=[1, 2, 3, 4, 5, 6])
    assert selected == "/dev/ttyUSB0"

    # 3. main() rejecting non-responding bus before bridge.run() / disable_torque
    mock_client = MagicMock()
    mock_client.get_schema.return_value = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    monkeypatch.setattr(leader_teleop, "ArmdClient", lambda *a, **k: mock_client)

    class NonRespondingTransport(MockLeaderTransport):
        def close(self):
            pass

    transport = NonRespondingTransport()
    monkeypatch.setattr(leader_teleop, "open_serial_transport", lambda *a, **k: transport)
    mock_session_cls = MagicMock()
    monkeypatch.setattr(leader_teleop, "ArmSession", mock_session_cls)
    rc = leader_teleop.main(["--leader-port", "/dev/ttyUSB0", "--arm-host", "127.0.0.1"])
    assert rc == 1
    mock_session_cls.assert_not_called()
    assert not any(0xFE in pkt for pkt in [transport.written])


def test_leader_teleop_main_restores_signal_handlers(monkeypatch):
    import signal

    from rebot_companion import leader_teleop

    mock_client = MagicMock()
    mock_client.get_schema.return_value = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    monkeypatch.setattr(leader_teleop, "ArmdClient", lambda *a, **k: mock_client)

    class NonRespondingTransport(MockLeaderTransport):
        def close(self):
            pass

    transport = NonRespondingTransport()
    monkeypatch.setattr(leader_teleop, "open_serial_transport", lambda *a, **k: transport)
    mock_session_cls = MagicMock()
    monkeypatch.setattr(leader_teleop, "ArmSession", mock_session_cls)

    def sentinel_int(signum, frame):
        pass

    def sentinel_term(signum, frame):
        pass

    orig_int = signal.getsignal(signal.SIGINT)
    orig_term = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGINT, sentinel_int)
        signal.signal(signal.SIGTERM, sentinel_term)

        rc = leader_teleop.main(["--leader-port", "/dev/ttyUSB0", "--arm-host", "127.0.0.1"])
        assert rc == 1

        assert signal.getsignal(signal.SIGINT) is sentinel_int
        assert signal.getsignal(signal.SIGTERM) is sentinel_term
    finally:
        signal.signal(signal.SIGINT, orig_int)
        signal.signal(signal.SIGTERM, orig_term)


@needs_mcp
def test_mcp_server_gripper_fraction_schema_bounds():
    from rebot_companion.mcp_server import gripper_fraction

    # Direct function testing
    assert gripper_fraction(0.0) == pytest.approx(0.0)
    assert gripper_fraction(-5.7) == pytest.approx(1.0)
    assert gripper_fraction(-2.85) == pytest.approx(0.5)
    assert gripper_fraction(0.0, 0.0, 1.5) == pytest.approx(0.0)
    assert gripper_fraction(1.5, 0.0, 1.5) == pytest.approx(1.0)
    assert gripper_fraction(0.0, 0.0, 0.0) == 0.0  # near-zero span safe fallback

    # Controller.get_state fallback
    schema_so101 = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(5)
            ]
            + [
                {
                    "name": "gripper",
                    "min_position": 0.0,
                    "max_position": 1.5,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
            ],
        }
    )
    client = MagicMock()
    client.get_schema.return_value = schema_so101
    obs = MagicMock()
    obs.gripper = None
    obs.positions = [0.0, 0.0, 0.0, 0.0, 0.0, 1.5]
    obs.safety_state = "Armed"
    obs.fault_reason = None
    obs.is_torqued = True
    obs.commanded_positions = obs.positions
    obs.velocities = [0.0] * 6
    obs.torques = [0.0] * 6
    obs.temperatures = [30.0] * 6
    obs.fault = None
    obs.tcp = None
    client.get_observation.return_value = obs

    ctrl = Controller(client, MagicMock(), MagicMock())
    state = ctrl.get_state()
    assert state["gripper"]["fraction"] == 1.0


def test_lerobot_recorder_gripperless_6dof_so101_norm(tmp_path):
    schema_6dof = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 6,
            "gripper_joint": None,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    rec = LeRobotRecorder(
        tmp_path / "rec", "test/repo", unit_mode="so101_norm", fps=10, armd_host=None, camera_url=None
    )
    rec.schema = schema_6dof
    rec.arm_dof = 6
    rec.gripper_joint = None
    rec.limits = schema_6dof.limits
    rec._schema_fetched = True

    rec.start_episode(task="test")
    rec.add_frame([0.0] * 6, [0.0] * 6)
    assert len(rec._ep.state) == 1

    # Arm with arm_dof=5 and gripper_joint=None must raise
    rec5 = LeRobotRecorder(
        tmp_path / "rec5", "test/repo", unit_mode="so101_norm", fps=10, armd_host=None, camera_url=None
    )
    rec5.schema = ObservationSchema.from_dict(
        {
            "dof": 5,
            "arm_dof": 5,
            "gripper_joint": None,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(5)
            ],
        }
    )
    rec5.arm_dof = 5
    rec5.gripper_joint = None
    rec5.limits = schema_6dof.limits[:5]
    rec5._schema_fetched = True
    rec5.start_episode(task="test5")
    with pytest.raises(RuntimeError, match="gripper_joint"):
        rec5.add_frame([0.0] * 5, [0.0] * 5)


def test_units_resolve_schema_gripper_bounds_b601_safety_margin():
    limits_b601 = [{"min_position": -3.14, "max_position": 3.14} for _ in range(6)] + [
        {"min_position": -5.75, "max_position": 0.10}
    ]

    # 1. B601 schema without open_rad in gripper_policy must preserve -5.7
    closed, opened = units.resolve_schema_gripper_bounds(None, limits_b601, 6)
    assert (closed, opened) == (0.0, -5.7)

    # 2. Explicit gripper_policy overrides
    closed, opened = units.resolve_schema_gripper_bounds({"open_rad": -5.6}, limits_b601, 6)
    assert (closed, opened) == (0.0, -5.6)

    # 3. SO-ARM schema (gripper_joint=5) returns dynamic limits
    limits_so = [{"min_position": -3.14, "max_position": 3.14} for _ in range(5)] + [
        {"min_position": -0.1, "max_position": 1.5}
    ]
    closed, opened = units.resolve_schema_gripper_bounds(None, limits_so, 5)
    assert (closed, opened) == (0.0, 1.5)


def test_sine_policy_schema_resolution():
    schema_so = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "joint_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    # "gripper" resolves to index 5
    p_grip = parse_policy("sine:gripper:0.1:2.0")
    p_grip.bind_schema(schema_so)
    assert p_grip.joint == 5

    # "wrist_roll" resolves to index 4
    p_wrist = parse_policy("sine:wrist_roll:0.1:2.0")
    p_wrist.bind_schema(schema_so)
    assert p_wrist.joint == 4

    # Unknown joint name raises RunnerError
    p_bad = parse_policy("sine:unknown_joint:0.1:2.0")
    with pytest.raises(RunnerError, match="unknown joint name"):
        p_bad.bind_schema(schema_so)

    # Gripper on gripperless arm raises RunnerError
    schema_no_grip = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 6,
            "gripper_joint": None,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    p_grip2 = parse_policy("sine:gripper:0.1:2.0")
    with pytest.raises(RunnerError, match="no gripper joint"):
        p_grip2.bind_schema(schema_no_grip)

    # PolicyRunner pre-seeds session._schema
    client = MagicMock()
    client.get_schema.return_value = schema_so
    client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    client.request.return_value.json.return_value = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "joint_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
        "limits": [
            {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
    }
    client.request.return_value.raise_for_status = lambda: None

    runner = PolicyRunner(client, parse_policy("sine:1:0.05:1"), max_seconds=0.01)
    mock_sess = MagicMock()
    mock_sess._schema = None
    mock_sess.set_schema.side_effect = lambda s: setattr(mock_sess, "_schema", s)
    runner._loop = lambda: None
    runner._prepare = lambda: None
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("rebot_companion.policy_runner.ArmSession.open", lambda self: mock_sess)
        runner.run()
    assert mock_sess._schema == runner.schema


def test_leader_bridge_align_and_ramp_stop_preflight():
    bus = MagicMock()
    bus.read_positions_sync.return_value = {1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 2048}
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    idle_obs = MagicMock()
    idle_obs.positions = [0.0] * 6
    idle_obs.safety_state = "Idle"
    idle_obs.is_stopped = False
    idle_obs.is_torqued = False
    idle_obs.is_operational = False
    idle_obs.collision = None
    mock_session.wait_for_observation.return_value = idle_obs
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    # Case 1: bridge already stopped at start
    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=10, ramp_seconds=0.2, max_gap_rad=0.5)
    bridge.stop()
    bridge.align_and_ramp()
    assert bridge._activated is False
    mock_session.torque.assert_not_called()
    mock_session.servo.assert_not_called()

    # Case 2: stop signal received inside the wait-for-torque loop
    bridge2 = LeaderTeleopBridge(bus, mock_session, schema, fps=10, ramp_seconds=0.2, max_gap_rad=0.5)

    call_count = 0

    def stop_during_wait(*a, **k):
        nonlocal call_count
        call_count += 1
        if call_count > 1:
            bridge2.stop()
        return idle_obs

    mock_session.wait_for_observation.side_effect = stop_during_wait
    bridge2.align_and_ramp()
    assert bridge2._activated is True
    bridge2.close()
    mock_session.unload.assert_called_once_with(wait=True, timeout=15.0)
    mock_session.servo.assert_not_called()


def test_leader_bridge_quintic_ramp_step_limit_extended(monkeypatch):
    bus = MagicMock()
    bus.read_positions_sync.return_value = {1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 2048}
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_session._frames = 0
    armed_obs = MagicMock()
    armed_obs.positions = [math.pi - 0.01] + [0.0] * 5
    armed_obs.safety_state = "Armed"
    armed_obs.is_stopped = False
    armed_obs.is_torqued = True
    armed_obs.is_operational = True
    armed_obs.collision = None
    mock_session.wait_for_observation.return_value = armed_obs
    mock_session.latest_observation.return_value = armed_obs

    cur_t = [100.0]

    def fake_monotonic():
        return cur_t[0]

    def fake_sleep(dur):
        cur_t[0] += dur
        mock_session._frames += 1

    monkeypatch.setattr(time, "monotonic", fake_monotonic)
    monkeypatch.setattr(time, "sleep", fake_sleep)
    initial_pos = list(armed_obs.positions)
    mock_session.servo.side_effect = lambda cmd: setattr(armed_obs, "positions", list(cmd))

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    bridge = LeaderTeleopBridge(
        bus, mock_session, schema, fps=10, ramp_seconds=0.2, max_gap_rad=0.5, allow_large_gap=True
    )
    bridge.align_and_ramp()
    assert bridge.frames_sent >= 18
    calls = [c.args[0] for c in mock_session.servo.call_args_list]
    prev = initial_pos
    for frame in calls:
        step_deltas = [abs(f - p) for f, p in zip(frame, prev)]
        assert max(step_deltas) <= 0.35 + 1e-4
        prev = frame


def test_arm_session_servo_zero_http_and_schema_cooldown_failure():
    from rebot.client import ArmConnectionError

    mock_client = MagicMock()
    mock_client.get_schema.side_effect = ArmConnectionError("schema timeout")
    session = ArmSession(mock_client)
    assert session._last_schema_attempt is None
    with pytest.raises(ArmConnectionError):
        session.schema()
    assert session._last_schema_attempt is not None

    # servo() must not trigger get_schema()
    mock_client.get_schema.reset_mock()
    obs = MagicMock()
    obs.positions = [0.0] * 6
    session._obs = obs
    session._ws = MagicMock()
    session._has_lease = True
    session._generation = 1
    session._epoch = 1

    session.servo([0.0] * 6)
    mock_client.get_schema.assert_not_called()


def test_sine_policy_joint6_rejected_and_unit_enforcement():
    from rebot_companion.policy_runner import PolicyRunner, RunnerError, SinePolicy

    schema_so101 = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "capabilities": {"version": 7, "auto_yaw": True},
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    # 1. SinePolicy targeting joint_6 on SO-ARM101 (gripper_joint=5, dof=6) without joint_names
    p = SinePolicy("joint_6", amp=0.1, period=1.0)
    with pytest.raises(RunnerError, match="unknown joint name 'joint_6' in sine policy"):
        p.bind_schema(schema_so101)

    # 2. When joint_names is populated, target not in joint_names must be rejected
    schema_named = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "joint_names": ["waist", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "gripper"],
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    with pytest.raises(RunnerError, match="unknown joint name 'joint_6' in sine policy"):
        p.bind_schema(schema_named)

    # 3. PolicyRunner unit mode enforcement
    client = MagicMock()
    client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    client.request.return_value.json.return_value = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "limits": [
            {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
    }
    client.request.return_value.raise_for_status = lambda: None

    valid_sine = SinePolicy(1, amp=0.1, period=1.0)
    runner = PolicyRunner(client, valid_sine, action_units="auto", state_units="auto")
    runner._read_arm()
    assert runner.action_units == "rad"
    assert runner.state_units == "rad"

    runner_bad = PolicyRunner(client, valid_sine, action_units="deg", state_units="auto")
    with pytest.raises(RunnerError, match="sine policy works in radians only"):
        runner_bad._read_arm()


@needs_mcp
def test_mcp_format_tcp_and_move_to_quat_and_partial_orientation():
    from rebot_companion.mcp_server import Controller, ToolFail

    client = MagicMock()
    client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    ctrl = Controller(client, MagicMock(), MagicMock(), auto_lease=False)

    # 1. format_tcp derives rpy_deg from quat_wxyz when rpy_rad is absent
    tcp_quat = {"xyz_m": [0.2, 0.0, 0.1], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]}
    res = ctrl.format_tcp(tcp_quat, [0.0] * 6)
    assert res is not None
    assert res["rpy_deg"] == [0.0, 0.0, 0.0]

    # 2. move_to with 2-DOF arm where obs.tcp has quat_wxyz but no rpy_rad
    schema_so101 = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "capabilities": {"version": 7, "auto_yaw": True},
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    client.get_schema.return_value = schema_so101
    mock_session = MagicMock()
    mock_session.has_lease = True
    mock_session.closed_reason = None
    mock_session.lease_lost = None
    ctrl.session = mock_session
    obs = MagicMock()
    obs.tcp = {"xyz_m": [0.2, 0.0, 0.1], "quat_wxyz": [1.0, 0.0, 0.0, 0.0], "rpy_rad": None}
    obs.positions = [0.0] * 6
    obs.commanded_positions = [0.0] * 6
    mock_session.latest_observation.return_value = obs

    ctrl.move_to(
        0.25, 0.0, 0.15, roll_deg=None, pitch_deg=30.0, yaw_deg=None, quat=None, speed_mps=None, timeout_s=None
    )
    called_rpy = mock_session.move_pose.call_args[1]["rpy"]
    assert math.isclose(called_rpy[0], 0.0, abs_tol=1e-4)
    assert math.isclose(called_rpy[1], math.radians(30.0), abs_tol=1e-4)

    # 3. When both rpy_rad and quat_wxyz are unavailable, partial orientation raises ToolFail
    obs_no_orient = MagicMock()
    obs_no_orient.tcp = {"xyz_m": [0.2, 0.0, 0.1], "quat_wxyz": None, "rpy_rad": None}
    obs_no_orient.positions = [0.0] * 6
    obs_no_orient.commanded_positions = [0.0] * 6
    mock_session.latest_observation.return_value = obs_no_orient

    with pytest.raises(ToolFail, match="current TCP orientation unavailable to fill omitted orientation angles"):
        ctrl.move_to(
            0.25, 0.0, 0.15, roll_deg=None, pitch_deg=30.0, yaw_deg=None, quat=None, speed_mps=None, timeout_s=None
        )


def test_lerobot_recorder_rejects_unit_mode_auto(tmp_path):
    with pytest.raises(ValueError, match="unit_mode must be one of"):
        LeRobotRecorder(tmp_path / "rec_auto", "test/repo", unit_mode="auto", armd_host=None, camera_url=None)


def test_check_b601_compatibility_allows_dm_rs_and_rejects_so101():
    from rebot_companion.calibration import check_b601_compatibility

    # Allowed: b601, rebot-dm, rebot_dm, rebot-rs, rebot_rs, None
    check_b601_compatibility({"profile_id": "b601", "arm_dof": 6})
    check_b601_compatibility({"profile_id": "rebot-dm", "arm_dof": 6})
    check_b601_compatibility({"profile_id": "rebot_dm", "arm_dof": 6})
    check_b601_compatibility({"profile_id": "rebot-rs", "arm_dof": 6})
    check_b601_compatibility({"profile_id": "rebot_rs", "arm_dof": 6})
    check_b601_compatibility({"profile_id": None, "arm_dof": 6})

    # Rejected: so-arm101
    with pytest.raises(ValueError, match="Local B601 kinematics cannot be used"):
        check_b601_compatibility({"profile_id": "so-arm101", "arm_dof": 6})
    with pytest.raises(ValueError, match="Local B601 kinematics cannot be used"):
        check_b601_compatibility({"profile_id": "rebot-dm-so101", "arm_dof": 6})
    with pytest.raises(ValueError, match="arm_dof=6"):
        check_b601_compatibility({"profile_id": "rebot-dm", "arm_dof": 5})


def test_client_session_set_schema_and_gripper_dedup():
    import rebot.client
    from rebot.client import ArmSession, ObservationSchema

    mock_client = MagicMock()
    sch = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    session = ArmSession(mock_client)
    assert session._schema is None
    assert session._gripper_joint is rebot.client._GRIPPER_UNSET

    # Public set_schema updates schema, gripper_joint, and clears last_schema_attempt
    session._last_schema_attempt = 100.0
    session.set_schema(sch)
    assert session._schema is sch
    assert session._gripper_joint == 5
    assert session._last_schema_attempt is None
    assert session.gripper_joint == 5

    # Dedup behavior: when schema is unset and schema() fails with cooldown, delegates to _cached_gripper_joint
    session2 = ArmSession(mock_client)
    session2._last_schema_attempt = time.monotonic()  # in cooldown
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 7
    session2.latest_observation = MagicMock(return_value=mock_obs)
    assert session2.gripper_joint == 6
    mock_client.get_schema.assert_not_called()


def test_leader_teleop_calibration_validation_and_aliases(tmp_path: Path):
    from rebot_companion.leader_teleop import LeaderCalibration, LeaderError

    # 1. Unrecognized top-level keys raise LeaderError
    with pytest.raises(LeaderError, match="calibration data contains no recognized keys"):
        LeaderCalibration.load({"unknown_key": {"range_min": 1000, "range_max": 3000}})
    with pytest.raises(LeaderError, match="calibration data contains no recognized keys"):
        LeaderCalibration.load({})

    # 2. SO-101 joint aliases
    calib_dict = {
        "shoulder_pan": {"center": 2048, "sign": 1},
        "shoulder_lift": {"center": 2048, "sign": -1},
        "elbow_flex": {"center": 2048, "drive_mode": 1},
        "wrist_flex": {"center": 2048, "sign": 1},
        "wrist_roll": {"center": 2048, "drive_mode": 0},
        "gripper": {"closed_tick": 2000, "open_tick": 3000},
    }
    calib = LeaderCalibration.load(calib_dict)
    assert len(calib.joints) == 5
    assert calib.joints[0].sign == 1
    assert calib.joints[1].sign == -1
    assert calib.joints[2].sign == -1  # drive_mode 1 -> sign -1
    assert calib.joints[4].sign == 1

    # 3. homing_offset without center defaults center to 2048
    calib_ho = LeaderCalibration.load({"shoulder_pan": {"homing_offset": 50}})
    assert calib_ho.joints[0].center == 2048


def test_leader_teleop_gripper_gap_exclusion_and_ramp_extension():
    bus = MagicMock()
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    bridge = LeaderTeleopBridge(
        bus, mock_session, schema, fps=50, ramp_seconds=0.2, max_gap_rad=0.5, allow_large_gap=False
    )

    # Arm joints differ by 0.1 rad <= 0.5 rad; gripper (joint 5) differs by 1.2 rad > 0.5 rad!
    follower_positions = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    leader_target = [0.1, -0.1, 0.05, -0.05, 0.1, 1.2]

    # Does NOT raise because arm_gap (0.1 rad) <= max_gap_rad (0.5 rad)
    overall_gap = bridge._check_alignment_gap(leader_target, follower_positions, stage="initial")
    # Returns overall_gap (1.2 rad) so ramp extension smoothly covers large gripper opening difference
    assert math.isclose(overall_gap, 1.2, abs_tol=1e-4)

    # But if arm joint exceeds max_gap_rad, it raises
    bad_leader_target = [0.6, 0.0, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(LeaderError, match="alignment gap 0.600 rad exceeds --max-gap-rad"):
        bridge._check_alignment_gap(bad_leader_target, follower_positions, stage="initial")


def test_leader_teleop_bounded_sync_fallback_and_stop_checks():
    transport = MagicMock()
    bus = FeetechSerialBus(transport)

    # Mock sync read returning positions for servos 1, 2, 4, 5, 6 (missing servo 3)
    def fake_sync_read(sids, timeout=0.05):
        return {1: 2000, 2: 2000, 4: 2000, 5: 2000, 6: 2000}

    bus.read_positions_sync = MagicMock(side_effect=fake_sync_read)

    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=50)

    # When missing servo 3, read_leader_target raises LeaderError with missing IDs
    with pytest.raises(LeaderError, match=r"missing leader readings for servo IDs \[3\]"):
        bridge.read_leader_target()

    # Recheck stop before servo in align_and_ramp
    idle_obs = MagicMock()
    idle_obs.positions = [0.0] * 6
    idle_obs.safety_state = "Armed"
    idle_obs.is_stopped = False
    idle_obs.is_torqued = True
    idle_obs.is_operational = True
    idle_obs.collision = None
    mock_session.wait_for_observation.return_value = idle_obs
    mock_session.latest_observation.return_value = idle_obs
    bus.read_positions_sync.return_value = {i: 2048 for i in range(1, 7)}

    # Stop before ramp starts
    bridge.stop()
    bridge.align_and_ramp()
    mock_session.servo.assert_not_called()


def test_units_load_lerobot_norm_bounds_and_roundtrip(tmp_path: Path):
    calib_json = tmp_path / "lerobot_calib.json"
    calib_data = {
        "shoulder_pan": {"range_min": 1024, "range_max": 3072, "center": 2048, "drive_mode": 0},
        "shoulder_lift": {"range_min": 1024, "range_max": 3072, "center": 2048, "drive_mode": 1},  # inverted
        "elbow_flex": {"range_min": 1024, "range_max": 3072, "center": 2048, "drive_mode": 0},
        "wrist_flex": {"range_min": 1024, "range_max": 3072, "center": 2048, "drive_mode": 0},
        "wrist_roll": {"range_min": 1024, "range_max": 3072, "center": 2048, "drive_mode": 0},
        "gripper": {"range_min": 1500, "range_max": 2500, "center": 2048, "drive_mode": 0},
    }
    calib_json.write_text(json.dumps(calib_data), encoding="utf-8")

    limits, closed_rad, open_rad = units.load_lerobot_norm_bounds(calib_json)
    assert len(limits) == 6
    assert limits[0][0] < limits[0][1]  # drive_mode 0: range_min < range_max
    assert (
        limits[1][0] > limits[1][1]
    )  # tick_neg100 = 3072, tick_pos100 = 1024 -> rad_neg100 > rad_pos100 (not double-inverted)

    # Directional inverted motor test (where lo > hi)
    custom_limits = [(1.5, -1.5), (-1.5, 1.5), (0.0, 2.0), (0.0, 2.0), (0.0, 2.0), (0.0, 1.0)]
    # Round-trip test: to_armd(from_armd(x)) == x
    arm_rads = [0.8, -0.5, 1.0, 0.5, 1.2, 0.4]
    norms = units.from_armd(arm_rads, "so101_norm", limits=custom_limits, gripper_joint=5, closed_rad=0.0, open_rad=1.0)
    recovered = units.to_armd(norms, "so101_norm", limits=custom_limits, gripper_joint=5, closed_rad=0.0, open_rad=1.0)
    for r, orig in zip(recovered, arm_rads):
        assert math.isclose(r, orig, abs_tol=1e-5)

    # Missing joint raises ValueError
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps({"shoulder_pan": {"range_min": 0, "range_max": 100}}))
    with pytest.raises(ValueError, match="missing required joint key"):
        units.load_lerobot_norm_bounds(bad_json)


def test_policy_runner_lerobot_calib_and_warning(tmp_path: Path, caplog):
    from rebot_companion.policy_runner import PolicyRunner, ReplayPolicy

    calib_json = tmp_path / "calib.json"
    calib_data = {f"joint_{i + 1}": {"range_min": 1024, "range_max": 3072, "center": 2048} for i in range(5)}
    calib_data["gripper"] = {"range_min": 1500, "range_max": 2500, "center": 2048}
    calib_json.write_text(json.dumps(calib_data), encoding="utf-8")

    raw_schema = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "profile_id": "so-arm101",
        "limits": [
            {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
    }
    schema = ObservationSchema.from_dict(raw_schema)

    class FakeClient:
        def get_schema(self):
            return schema

        def request(self, method, path, **kwargs):
            resp = MagicMock()
            resp.ok = True
            resp.json.return_value = raw_schema
            return resp

        def get_safety_describe(self):
            return {"device": {"follower": "mock"}}

    class MockPolicy(ReplayPolicy):
        def __init__(self):
            self.name = "replay:mock:0"
            self.fps = 10
            self.action_dim = 6
            self.actions = np.zeros((2, 6))
            self.info = {"unit_mode": "so101_norm"}

    runner = PolicyRunner(
        FakeClient(),
        MockPolicy(),
        action_units="so101_norm",
        state_units="so101_norm",
        lerobot_calib=calib_json,
    )
    runner._read_arm()
    assert runner._lerobot_limits is not None
    assert len(runner._lerobot_limits) == 6

    # Warning when so101_norm is active without lerobot_calib and without rebot_unit_mode
    import logging

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        runner_no_calib = PolicyRunner(
            FakeClient(),
            MockPolicy(),
            action_units="so101_norm",
            state_units="so101_norm",
        )
        runner_no_calib._read_arm()
        assert any("so101_norm is active without --lerobot-calib" in record.message for record in caplog.records)


@needs_mcp
def test_mcp_fallback_schema_and_orientation_dof_guard():
    from rebot_companion.mcp_server import Controller, ToolFail

    mock_client = MagicMock()
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_client.get_schema.side_effect = Exception("network down")

    ctrl = Controller(mock_client, MagicMock(), MagicMock(), auto_lease=False)
    obs = MagicMock()
    obs.positions = [0.0] * 6
    ctrl.observation = MagicMock(return_value=obs)

    # 1. Fallback schema has dof=6, arm_dof=None (NEVER 6), orientation_dof=None
    fallback_sch = ctrl.schema()
    assert fallback_sch.dof == 6
    assert fallback_sch.arm_dof is None
    assert fallback_sch.orientation_dof is None
    assert ctrl._schema_is_fallback is True

    # 2. format_tcp refuses to call B601 FK on fallback schema for 6-positions
    tcp = ctrl.format_tcp(None, [0.0] * 6)
    assert tcp is None

    # 3. move_to with explicit orientation raises ToolFail("CONNECTION") when orient_dof is None
    mock_session = MagicMock()
    mock_session.has_lease = True
    mock_session.lease_lost = None
    mock_session.closed_reason = None
    ctrl.session = mock_session
    mock_session.latest_observation.return_value = obs
    with pytest.raises(ToolFail, match="observation schema unavailable; cannot determine arm orientation DOF"):
        ctrl.move_to(
            0.2, 0.0, 0.1, roll_deg=0.0, pitch_deg=45.0, yaw_deg=0.0, quat=None, speed_mps=None, timeout_s=None
        )


def test_load_lerobot_norm_bounds_real_calib_motor_coords(tmp_path: Path):
    calib_json = tmp_path / "lerobot_calib_real.json"
    # Real LeRobot calib json with drive_mode=1 on shoulder_lift, no center (defaults to 2048)
    calib_data = {
        "shoulder_pan": {"range_min": 1024, "range_max": 3072, "drive_mode": 0},
        "shoulder_lift": {"range_min": 1024, "range_max": 3072, "drive_mode": 1},
        "elbow_flex": {"range_min": 1024, "range_max": 3072, "drive_mode": 0},
        "wrist_flex": {"range_min": 1024, "range_max": 3072, "drive_mode": 0},
        "wrist_roll": {"range_min": 1024, "range_max": 3072, "drive_mode": 0},
        "gripper": {"range_min": 1500, "range_max": 2500, "drive_mode": 1},
    }
    calib_json.write_text(json.dumps(calib_data), encoding="utf-8")

    # Schema with nonzero model_joint_map - MUST be ignored by load_lerobot_norm_bounds
    schema_with_map = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
            "model_joint_map": [{"sign": -1.0, "offset_rad": 1.5707963} for _ in range(6)],
        }
    )

    limits, closed_rad, open_rad = units.load_lerobot_norm_bounds(calib_json, schema=schema_with_map)
    assert len(limits) == 6

    # 1. Output is purely in armd motor coordinates (model_joint_map NOT applied)
    # shoulder_pan: tick_neg100 = 1024, tick_pos100 = 3072
    expected_pan_neg = (1024 - 2048) * (2 * math.pi / 4096)  # -pi/2
    expected_pan_pos = (3072 - 2048) * (2 * math.pi / 4096)  # +pi/2
    assert math.isclose(limits[0][0], expected_pan_neg, rel_tol=1e-5)
    assert math.isclose(limits[0][1], expected_pan_pos, rel_tol=1e-5)

    # 2. LeRobot drive_mode=1 is NOT double-inverted
    # shoulder_lift drive_mode=1 -> tick_neg100 = range_max = 3072, tick_pos100 = range_min = 1024
    expected_lift_neg = (3072 - 2048) * (2 * math.pi / 4096)  # +pi/2
    expected_lift_pos = (1024 - 2048) * (2 * math.pi / 4096)  # -pi/2
    assert math.isclose(limits[1][0], expected_lift_neg, rel_tol=1e-5)
    assert math.isclose(limits[1][1], expected_lift_pos, rel_tol=1e-5)
    assert limits[1][0] > limits[1][1]  # positive to negative, NOT double inverted!

    # 3. Gripper drive_mode=1: closed=range_max (2500), open=range_min (1500)
    expected_g_closed = (2500 - 2048) * (2 * math.pi / 4096)
    expected_g_open = (1500 - 2048) * (2 * math.pi / 4096)
    assert math.isclose(closed_rad, expected_g_closed, rel_tol=1e-5)
    assert math.isclose(open_rad, expected_g_open, rel_tol=1e-5)
    assert closed_rad > open_rad

    # 4. Schema with feetech_joints applies armd motor conventions
    schema_feetech = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
            "feetech_joints": [
                {
                    "zero_step": 2048,
                    "homing_applied_in_hw": False,
                    "homing_offset_steps": 100,
                    "drive_mode_invert": True,
                },
                *(
                    [
                        {
                            "zero_step": 2048,
                            "homing_applied_in_hw": True,
                            "homing_offset_steps": 0,
                            "drive_mode_invert": False,
                        }
                    ]
                    * 5
                ),
            ],
        }
    )
    limits_ft, _, _ = units.load_lerobot_norm_bounds(calib_json, schema=schema_feetech)
    # effective_zero = 2048 + 100 = 2148, armd_sign = -1.0
    expected_ft_neg = -1.0 * (1024 - 2148) * (2 * math.pi / 4096)
    expected_ft_pos = -1.0 * (3072 - 2148) * (2 * math.pi / 4096)
    assert math.isclose(limits_ft[0][0], expected_ft_neg, rel_tol=1e-5)
    assert math.isclose(limits_ft[0][1], expected_ft_pos, rel_tol=1e-5)

    # 5. Invalid tick bounds validation
    bad_calib = dict(calib_data)
    bad_calib["shoulder_pan"] = {"range_min": 3000, "range_max": 2000}  # min >= max
    calib_json.write_text(json.dumps(bad_calib), encoding="utf-8")
    with pytest.raises(ValueError, match="tick bounds must satisfy"):
        units.load_lerobot_norm_bounds(calib_json)

    bad_calib2 = dict(calib_data)
    bad_calib2["shoulder_pan"] = {"range_min": -10, "range_max": 2000}  # < 0
    calib_json.write_text(json.dumps(bad_calib2), encoding="utf-8")
    with pytest.raises(ValueError, match="tick bounds must satisfy"):
        units.load_lerobot_norm_bounds(calib_json)

    bad_grip = dict(calib_data)
    bad_grip["gripper"] = {"range_min": 2000, "range_max": 2000}  # closed == open
    calib_json.write_text(json.dumps(bad_grip), encoding="utf-8")
    with pytest.raises(ValueError, match="gripper: tick bounds must satisfy"):
        units.load_lerobot_norm_bounds(calib_json)


def test_leader_teleop_calibration_hardening(tmp_path: Path):
    # 1. Gripper range_min / range_max support with drive_mode=1
    calib_d = {
        "joint_1": {"center": 2048, "sign": 1},
        "joint_2": {"center": 2048, "sign": 1},
        "joint_3": {"center": 2048, "sign": 1},
        "joint_4": {"center": 2048, "sign": 1},
        "joint_5": {"center": 2048, "sign": 1},
        "gripper": {"range_min": 1200, "range_max": 2800, "drive_mode": 1},
    }
    c_file = tmp_path / "leader_calib.json"
    c_file.write_text(json.dumps(calib_d), encoding="utf-8")
    cal = LeaderCalibration.from_file(c_file)
    assert cal.gripper.closed_tick == 2800  # drive_mode 1 -> closed = max
    assert cal.gripper.open_tick == 1200

    # 2. Out-of-bounds center or gripper tick raises LeaderError
    with pytest.raises(LeaderError, match="center tick must be in"):
        LeaderCalibration.load({"joint_1": {"center": 5000}})
    with pytest.raises(LeaderError, match="gripper closed_tick .* must be in 0..4095"):
        LeaderCalibration.load({"joint_1": {"center": 2048}, "gripper": {"closed_tick": 5000, "open_tick": 2048}})
    with pytest.raises(LeaderError, match="gripper closed_tick .* must be in 0..4095 and closed_tick != open_tick"):
        LeaderCalibration.load({"joint_1": {"center": 2048}, "gripper": {"closed_tick": 2048, "open_tick": 2048}})

    # 3. invalid non-numeric homing_offset without center raises LeaderError
    with pytest.raises(LeaderError, match="invalid 'homing_offset'"):
        LeaderCalibration.load({"joint_1": {"homing_offset": "bad_tick"}})

    # 4. fps bounds in LeaderTeleopBridge: SERVO_MIN_RATE_HZ <= fps <= 100
    bus = MagicMock()
    session = MagicMock()
    session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    sch = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
        }
    )
    with pytest.raises(LeaderError, match="fps must be between 10 and 100"):
        LeaderTeleopBridge(bus, session, sch, fps=5)
    with pytest.raises(LeaderError, match="fps must be between 10 and 100"):
        LeaderTeleopBridge(bus, session, sch, fps=120)

    # 5. len(self.limits) != 6 in align_and_ramp raises LeaderError
    bridge_bad_lim = LeaderTeleopBridge(bus, session, sch, fps=50)
    bridge_bad_lim.limits = [(-3.0, 3.0)] * 5  # only 5 limits
    with pytest.raises(LeaderError, match="expected 6 joint limits for SO-ARM101"):
        bridge_bad_lim.align_and_ramp()


def test_leader_bridge_velocity_bounded_ramp_and_settle():
    from unittest.mock import patch

    bus = MagicMock()
    # Leader is at 0.6 rad on all joints
    bus.read_positions_sync.return_value = {1: 2439, 2: 2439, 3: 2439, 4: 2439, 5: 2439, 6: 2439}
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    # Follower is at 0.0 rad: gap = 0.6 rad
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = [0.0] * 6
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    # Joint limits with max_velocity = 0.5 rad/s -> max_ramp_vel = min(0.6, 0.8 * 0.5) = 0.4 rad/s
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 0.5,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    sent_frames = []

    def mock_servo(cmd):
        sent_frames.append(list(cmd))
        # follower lags: only advances by up to 0.05 rad per step toward cmd
        new_pos = []
        for cur, target in zip(mock_obs.positions, cmd):
            delta = target - cur
            step = math.copysign(min(abs(delta), 0.05), delta)
            new_pos.append(cur + step)
        mock_obs.positions = new_pos
        mock_obs.commanded_positions = list(cmd)

    mock_session.servo.side_effect = mock_servo

    bridge = LeaderTeleopBridge(
        bus, mock_session, schema, fps=50, ramp_seconds=0.2, max_gap_rad=1.0, allow_large_gap=True
    )
    cur_t = 1000.0

    def fake_sleep(d):
        nonlocal cur_t
        cur_t += d

    def fake_monotonic():
        return cur_t

    with patch("time.sleep", side_effect=fake_sleep), patch("time.monotonic", side_effect=fake_monotonic):
        bridge.align_and_ramp()

    assert bridge._activated is True
    assert len(sent_frames) > 0
    # Verify every frame step delta was bounded <= 0.30 rad (< 0.35 rad armd cap)
    for i in range(1, len(sent_frames)):
        for j in range(5):
            delta = abs(sent_frames[i][j] - sent_frames[i - 1][j])
            assert delta <= 0.3001, f"Frame {i} joint {j} jumped {delta:.4f} > 0.30 rad"

    # Verify converged to leader target (gap <= 0.08 rad)
    final_gap = max(abs(ldr - flw) for ldr, flw in zip(bridge.read_leader_target()[:5], mock_obs.positions[:5]))
    assert final_gap <= 0.0801


def test_normalized_recording_replay_regression_with_changed_arm_limits(tmp_path: Path):
    from unittest.mock import patch

    rec_root = tmp_path / "rec_norm_bounds"
    # Create recorder with initial limits [-3.0, 3.0]
    initial_limits = [
        JointLimit(name=f"j{i}", min_position=-3.0, max_position=3.0, max_velocity=2.0, max_acceleration=5.0)
        for i in range(6)
    ]
    recorder = LeRobotRecorder(rec_root, "test/repo", unit_mode="so101_norm", fps=10, armd_host=None, camera_url=None)
    recorder.limits = initial_limits
    recorder.closed_rad = 0.0
    recorder.open_rad = 1.5
    recorder.profile_id = "so-arm101"
    recorder.arm_dof = 5
    recorder.gripper_joint = 5

    # Simulate saving episode and meta info
    meta = rec_root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    summary = MagicMock()
    summary.to_dict.return_value = {"episodes": 1}
    recorder._episodes = [{"episode_index": 0, "dataset_to_index": 10}]
    recorder._tasks = {}
    recorder._stats = [{"action": {"min": np.zeros(6), "max": np.ones(6), "mean": np.zeros(6), "std": np.ones(6)}}]
    with (
        patch("pyarrow.parquet.write_table"),
        patch("rebot_companion.lerobot_recorder.aggregate_stats", return_value={}),
    ):
        recorder._write_meta(summary)

    # Check normalization_bounds persisted in info.json
    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    assert "normalization_bounds" in info
    assert info["normalization_bounds"]["limits"] == [[-3.0, 3.0]] * 6
    assert info["normalization_bounds"]["closed_rad"] == 0.0
    assert info["normalization_bounds"]["open_rad"] == 1.5

    # Now run PolicyRunner against an arm with CHANGED/narrowed live limits [-2.0, 2.0]
    narrowed_limits = [
        {"name": f"j{i}", "min_position": -2.0, "max_position": 2.0, "max_velocity": 2.0, "max_acceleration": 5.0}
        for i in range(6)
    ]
    mock_client = MagicMock()
    mock_client.request.return_value.json.return_value = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "joint_names": [f"j{i}" for i in range(6)],
        "limits": narrowed_limits,
        "profile_id": "so-arm101",
    }
    mock_client.request.return_value.raise_for_status = lambda: None
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}

    policy = MagicMock()
    policy.info = info
    policy.action_dim = 6
    policy.inputs = ("observation.state",)
    policy.image_key = None

    runner = PolicyRunner(
        mock_client,
        policy,
        camera=None,
        action_units="so101_norm",
        state_units="so101_norm",
        fps=10,
    )
    runner._read_arm()
    # PolicyRunner loaded recorded normalization_bounds
    assert runner._recorded_limits == [(-3.0, 3.0)] * 6
    assert runner._recorded_closed_rad == 0.0
    assert runner._recorded_open_rad == 1.5
    # Live limits are the narrowed limits
    assert runner.limits == [(-2.0, 2.0)] * 6

    # Normalization from_armd uses recorded limits
    obs = ArmStatus(
        timestamp=1.0,
        positions=[0.0] * 6,
        velocities=[0.0] * 6,
        torques=[0.0] * 6,
        temperatures=[25.0] * 6,
        is_torqued=True,
        safety_state="Armed",
        epoch_id=1,
    )
    inp = runner._observation(obs)
    assert len(inp["observation.state"]) == 6

    # Mismatched limits length in normalization_bounds raises RunnerError
    bad_info = dict(info)
    bad_info["normalization_bounds"] = {"limits": [[-3.0, 3.0]] * 5}  # 5 instead of 6
    bad_policy = MagicMock()
    bad_policy.info = bad_info
    bad_policy.action_dim = 6
    bad_policy.inputs = ("observation.state",)
    bad_policy.image_key = None

    bad_runner = PolicyRunner(
        mock_client, bad_policy, camera=None, action_units="so101_norm", state_units="so101_norm", fps=10
    )
    with pytest.raises(RunnerError, match="normalization_bounds limits length .* does not match arm DOF"):
        bad_runner._read_arm()


def test_leader_teleop_steady_state_lead_clamping_and_empty_commanded(caplog):
    """When leader moves fast, every servo frame is clamped to ref ± arm_lead (< 0.30)
    and empty commanded_positions is handled.
    """
    import logging
    from unittest.mock import patch

    bus = MagicMock()
    # Leader is far at 1.5 rad on all joints
    bus.read_positions_sync.return_value = {1: 3025, 2: 3025, 3: 3025, 4: 3025, 5: 3025, 6: 2048}
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 6
    # commanded_positions is empty list [] (falsy!)
    mock_obs.commanded_positions = []
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "servo_max_lead_rad": 0.15,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    sent_frames = []

    def mock_servo(target):
        sent_frames.append(list(target))
        # advance positions slightly
        mock_obs.positions = [min(p + 0.05, 1.5) for p in mock_obs.positions]

    mock_session.servo.side_effect = mock_servo

    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=50)
    assert bridge.arm_lead == 0.15

    # Bypass align_and_ramp to test steady-state run() loop directly
    bridge.align_and_ramp = MagicMock()

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cur_t = 1000.0
        period = 1.0 / 50.0

        def fake_monotonic():
            return cur_t

        # Run 5 steps then stop
        def fake_sleep(dur):
            nonlocal cur_t
            cur_t += period
            if len(sent_frames) >= 5:
                bridge.stop()

        with patch("time.monotonic", side_effect=fake_monotonic):
            with patch("time.sleep", side_effect=fake_sleep):
                bridge.run()

    assert len(sent_frames) >= 5
    # For every frame, arm joints 0..4 stay clamped within obs ± 0.15 rad
    for f in sent_frames:
        for j in range(5):
            assert f[j] <= 0.15 + 0.05 * len(sent_frames) + 1e-4
            # Every frame was clamped well below leader's 1.5 rad target
            assert f[j] < 0.50
    # Clamping saturation warning logged
    assert any("lead clamping active" in record.message for record in caplog.records)


def test_leader_teleop_direction_derivation_conflict_and_hardware_defaulted():
    """Test direction derivation from feetech_joints, conflict rejection, and hardware defaulted check."""
    bus = MagicMock()
    schema_base = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "limits": [
            {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
    }

    # 1. Real hardware rejecting defaulted calib
    mock_session_hw = MagicMock()
    mock_client = MagicMock()
    mock_client.get_safety_describe.return_value = {"device": {"follower": "so-arm101"}}
    mock_session_hw.client = mock_client
    sch_hw = ObservationSchema.from_dict(schema_base)
    calib_defaulted = LeaderCalibration(has_defaulted_joints=True)

    with pytest.raises(
        LeaderError, match="cannot use defaulted/uncalibrated joint settings on non-mock/sim follower 'so-arm101'"
    ):
        LeaderTeleopBridge(bus, mock_session_hw, sch_hw, calib=calib_defaulted)

    # 2. feetech_joints drive_mode_invert auto-derivation on unexplicit sign and center from zero_step when not explicit
    calib_unexplicit = LeaderCalibration.load(
        {
            "joint_1": {},  # neither sign nor center explicitly given
            "joint_2": {"center": 2048},
            "joint_3": {"center": 2048},
            "joint_4": {"center": 2048},
            "joint_5": {"center": 2048},
        }
    )
    sch_dict = dict(schema_base)
    sch_dict["feetech_joints"] = [
        {"drive_mode_invert": True, "zero_step": 1850},
        {"drive_mode_invert": False, "zero_step": 2048},
        {"drive_mode_invert": False, "zero_step": 2048},
        {"drive_mode_invert": False, "zero_step": 2048},
        {"drive_mode_invert": False, "zero_step": 2048},
    ]
    sch_inv = ObservationSchema.from_dict(sch_dict)
    mock_session_mock = MagicMock()
    mock_session_mock.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}

    bridge = LeaderTeleopBridge(bus, mock_session_mock, sch_inv, calib=calib_unexplicit)
    # Bridge auto-derived sign=-1 and center=1850 for joint 1
    assert bridge.calib.joints[0].sign == -1
    assert bridge.calib.joints[0].center == 1850
    # Original caller calib must remain unmutated!
    assert calib_unexplicit.joints[0].sign == 1
    assert calib_unexplicit.joints[0].center == 2048

    # 3. Explicit sign conflict rejection
    calib_explicit = LeaderCalibration.load(
        {
            "joint_1": {"center": 2048, "sign": 1},  # explicit sign=1
            "joint_2": {"center": 2048},
            "joint_3": {"center": 2048},
            "joint_4": {"center": 2048},
            "joint_5": {"center": 2048},
        }
    )
    with pytest.raises(LeaderError, match=r"joint_1 direction mismatch: leader calibration specifies explicit sign=1"):
        LeaderTeleopBridge(bus, mock_session_mock, sch_inv, calib=calib_explicit)


def test_leader_teleop_moving_leader_ramp_slew_limit():
    """Moving leader during quintic ramp remains velocity-bounded per step."""
    from unittest.mock import patch

    bus = MagicMock()
    # Leader jumps rapidly during ramp
    leader_pos = [0.0] * 6

    def read_sync(sids):
        # Leader steps outward during ramp
        for i in range(5):
            leader_pos[i] = min(leader_pos[i] + 0.02, 0.15)
        # convert to ticks: 2048 + pos * 4096 / (2*pi)
        return {sid: int(2048 + leader_pos[i] * 4096 / (2 * math.pi)) for i, sid in enumerate(sids)}

    bus.read_positions_sync.side_effect = read_sync

    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = [0.0] * 6
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 0.5,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    sent_frames = []

    def on_servo(cmd):
        sent_frames.append(list(cmd))
        mock_obs.positions = list(cmd)

    mock_session.servo.side_effect = on_servo

    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=50, ramp_seconds=0.2)
    cur_time = 1000.0
    period = 1.0 / 50.0

    def mock_monotonic():
        return cur_time

    def mock_sleep(secs):
        nonlocal cur_time
        cur_time += secs if secs is not None and secs > 0 else period

    with patch("time.monotonic", side_effect=mock_monotonic):
        with patch("time.sleep", side_effect=mock_sleep):
            bridge.align_and_ramp()

    assert len(sent_frames) > 0
    # Every step delta must be bounded by v_cap * 3.0 * period + eps
    dt_max = 3.0 / 50.0
    for i in range(1, len(sent_frames)):
        for j in range(5):
            delta = abs(sent_frames[i][j] - sent_frames[i - 1][j])
            assert delta <= 0.6 * dt_max + 1e-3, f"Step {i} joint {j} jumped {delta:.4f}"


def test_leader_teleop_settle_phase_stop_before_servo():
    """Calling bridge.stop() inside settle-phase read_positions_sync issues zero subsequent servo frames."""
    from unittest.mock import patch

    bus = MagicMock()
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = [0.0] * 6
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    # Leader at 0.5 rad (arm_gap = 0.5 rad > 0.08 rad -> triggers settle phase)
    bus.read_positions_sync.return_value = {sid: int(2048 + 0.5 * 4096 / (2 * math.pi)) for sid in range(1, 7)}

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=50, ramp_seconds=0.2)
    servo_calls = []
    mock_session.servo.side_effect = lambda cmd: servo_calls.append(list(cmd))

    # Count ramp servo frames
    with patch("time.sleep", return_value=None):
        zero_ticks = {sid: 2048 for sid in range(1, 7)}
        settle_ticks = {sid: int(2048 + 0.5 * 4096 / (2 * math.pi)) for sid in range(1, 7)}
        ramp_frames = []
        settle_entered = False

        def read_and_track(sids):
            nonlocal settle_entered
            if len(ramp_frames) < 10:
                return zero_ticks
            if not settle_entered:
                settle_entered = True
                return settle_ticks
            bridge.stop()
            return settle_ticks

        bus.read_positions_sync.side_effect = read_and_track
        mock_session.servo.side_effect = lambda cmd: ramp_frames.append(list(cmd))

        bridge.align_and_ramp()

    # The settle loop should have broken immediately after bridge.stop() before sending any settle servo frame
    assert settle_entered is True
    assert bridge._stop is True
    # Exactly the 10 ramp frames were sent; zero settle frames were sent!
    assert len(ramp_frames) == 10


def test_sts3215_bit15_sign_magnitude_decode_and_range_validation():
    """STS3215 Present_Position bit-15 sign-magnitude decode (0x8032 -> -50) and >4095 rejection."""
    # 1. Packet decoding in FeetechSerialBus
    transport = MockLeaderTransport()
    bus = FeetechSerialBus(transport)
    # Construct response for sid=1 with 0x8032 (bytes 0x32, 0x80):
    # packet: 0xFF 0xFF 0x01 0x04 0x00 0x32 0x80 checksum
    body = [1, 4, 0x00, 0x32, 0x80]
    chk = compute_checksum(body)
    transport.to_read = bytearray([0xFF, 0xFF] + body + [chk])
    positions = bus.read_positions_sequential([1], max_retries=0)
    assert positions[1] == -50

    # Sync read packet decode
    transport.to_read = bytearray([0xFF, 0xFF] + body + [chk])
    sync_pos = bus.read_positions_sync([1])
    assert sync_pos[1] == -50

    # 2. ticks_to_rad with -50 ticks produces smooth negative radians
    calib = LeaderCalibration()
    rads = calib.ticks_to_rad({1: -50, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 2048})
    expected_rad = 1 * (-50 - 2048) * (2.0 * math.pi / 4096.0)
    assert rads[0] == pytest.approx(expected_rad)

    # 3. Corrupted magnitude > 4095 raises LeaderError
    with pytest.raises(LeaderError, match=r"joint 1 \(servo 1\) position tick out of range \[-4095, 4095\]: got 5000"):
        calib.ticks_to_rad({1: 5000, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 2048})
    with pytest.raises(LeaderError, match=r"joint 1 \(servo 1\) position tick out of range \[-4095, 4095\]: got -5000"):
        calib.ticks_to_rad({1: -5000, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 2048})
    with pytest.raises(LeaderError, match=r"gripper \(servo 6\) position tick out of range \[-4095, 4095\]: got 4500"):
        calib.ticks_to_rad({1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 4500})


def test_real_lerobot_calib_without_center_and_missing_feetech_warning(tmp_path: Path, caplog):
    """Real LeRobot calibration JSON with homing_offset without center loads center=2048
    and logs info; missing feetech_joints warns.
    """
    import logging

    real_lerobot_data = {
        "shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 55, "range_min": 1000, "range_max": 3000},
        "shoulder_lift": {"id": 2, "drive_mode": 1, "homing_offset": -20, "range_min": 1100, "range_max": 2900},
        "elbow_flex": {"id": 3, "drive_mode": 0, "homing_offset": 0, "range_min": 1200, "range_max": 2800},
        "wrist_flex": {"id": 4, "drive_mode": 1, "homing_offset": 10, "range_min": 1300, "range_max": 2700},
        "wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": 0, "range_min": 1400, "range_max": 2600},
        "gripper": {"id": 6, "drive_mode": 0, "homing_offset": 0, "range_min": 1500, "range_max": 2500},
    }
    calib_file = tmp_path / "lerobot_calib.json"
    calib_file.write_text(json.dumps(real_lerobot_data), encoding="utf-8")

    # 1. LeaderCalibration.load loads without center, sets center=2048
    calib = LeaderCalibration.load(calib_file)
    assert len(calib.joints) == 5
    for j in calib.joints:
        assert j.center == 2048
    assert calib.joints[0].sign == 1
    assert calib.joints[1].sign == -1  # drive_mode=1 -> sign=-1

    # 2. load_lerobot_norm_bounds with schema=None logs warning
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        lims, closed, op = units.load_lerobot_norm_bounds(calib_file, schema=None)
    assert len(lims) == 6
    assert closed is not None and op is not None
    assert any(
        "load_lerobot_norm_bounds called without follower feetech_joints schema" in r.message for r in caplog.records
    )


def test_deg_mode_loads_normalization_bounds_with_changed_gripper_bounds(tmp_path: Path):
    """When action_units or state_units is deg, persisted normalization_bounds are loaded,
    keeping live schema as safety limit.
    """
    from rebot_companion.policy_runner import PolicyRunner

    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    info_data = {
        "unit_mode": "deg",
        "normalization_bounds": {
            "limits": [[-3.14, 3.14]] * 6,
            "closed_rad": 0.10,
            "open_rad": 1.20,  # trained with open_rad = 1.20
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info_data), encoding="utf-8")

    # Live arm schema has different open_rad (e.g. 1.60)
    mock_client = MagicMock()
    mock_client.request.return_value.json.return_value = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "joint_names": [f"j{i}" for i in range(6)],
        "gripper_policy": {"closed_rad": 0.0, "open_rad": 1.60},
        "limits": [
            {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
        "profile_id": "so-arm101",
    }
    mock_client.request.return_value.raise_for_status = lambda: None
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}

    policy = MagicMock()
    policy.info = info_data
    policy.action_dim = 6
    policy.inputs = ("observation.state",)
    policy.image_key = None

    runner = PolicyRunner(
        mock_client,
        policy,
        camera=None,
        action_units="deg",
        state_units="deg",
        fps=10,
    )
    runner._read_arm()

    # Verify normalization_bounds were loaded for deg mode
    assert runner._recorded_closed_rad == 0.10
    assert runner._recorded_open_rad == 1.20
    # Live schema open_rad is 1.60
    assert runner.open_rad == 1.60

    # Observation gripper normalization uses recorded open_rad (1.20)
    # When physical gripper is at 1.20 rad (open_rad in recorded bounds), normalized openness in deg mode is 100.0%
    obs = ArmStatus(
        timestamp=1.0,
        positions=[0.0, 0.0, 0.0, 0.0, 0.0, 1.20],
        velocities=[0.0] * 6,
        torques=[0.0] * 6,
        temperatures=[25.0] * 6,
        is_torqued=True,
        safety_state="Armed",
        epoch_id=1,
    )
    obs_dict = runner._observation(obs)
    # gripper in deg mode maps [closed_rad, open_rad] -> [0, 100]
    assert obs_dict["observation.state"][5] == pytest.approx(100.0, abs=1e-3)


def test_lerobot_homing_offset_preserves_center_over_feetech_zero_step():
    """Real LeRobot JSON with homing_offset keeps cal.center == 2048 even when follower zero_step == 1850."""
    bus = MagicMock()
    calib_lerobot = LeaderCalibration.load(
        {
            "shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 55, "range_min": 1000, "range_max": 3000},
            "shoulder_lift": {"id": 2, "drive_mode": 1, "homing_offset": -20, "range_min": 1100, "range_max": 2900},
            "elbow_flex": {"id": 3, "drive_mode": 0, "homing_offset": 0, "range_min": 1200, "range_max": 2800},
            "wrist_flex": {"id": 4, "drive_mode": 1, "homing_offset": 10, "range_min": 1300, "range_max": 2700},
            "wrist_roll": {"id": 5, "drive_mode": 0, "homing_offset": 0, "range_min": 1400, "range_max": 2600},
            "gripper": {"id": 6, "drive_mode": 0, "homing_offset": 0, "range_min": 1500, "range_max": 2500},
        }
    )
    assert calib_lerobot.has_defaulted_joints is False
    for j in calib_lerobot.joints:
        assert j.center == 2048
        assert j.explicit_center is True
        assert getattr(j, "defaulted", False) is False

    sch_dict = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "limits": [
            {"name": f"j{i}", "min_position": -3.14, "max_position": 3.14, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
        "feetech_joints": [
            {"drive_mode_invert": False, "zero_step": 1850},
            {"drive_mode_invert": True, "zero_step": 1900},
            {"drive_mode_invert": False, "zero_step": 2000},
            {"drive_mode_invert": True, "zero_step": 2100},
            {"drive_mode_invert": False, "zero_step": 2200},
        ],
    }
    schema = ObservationSchema.from_dict(sch_dict)
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}

    bridge = LeaderTeleopBridge(bus, mock_session, schema, calib=calib_lerobot)
    # Even though follower feetech_joints has zero_step == 1850,
    # joints were calibrated with homing_offset, so center MUST stay 2048!
    for i in range(5):
        assert bridge.calib.joints[i].center == 2048
        assert bridge.calib.joints[i].explicit_center is True
        assert getattr(bridge.calib.joints[i], "defaulted", False) is False


def test_leader_teleop_run_rapid_swing_frame_step_clamp():
    """Rapid swing (+0.30 -> -0.30 rad) with static obs.positions does not jump > v_run * dt
    between consecutive frames.
    """
    from unittest.mock import patch

    bus = MagicMock()
    targets = [
        [0.30, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.30, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    step = 0

    def read_sync(sids):
        nonlocal step
        target = targets[min(step, len(targets) - 1)]
        return {sid: int(2048 + target[i] * 4096 / (2 * math.pi)) for i, sid in enumerate(sids)}

    bus.read_positions_sync.side_effect = read_sync

    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = [0.0] * 6
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    sent_frames = []

    def on_servo(cmd):
        nonlocal step
        sent_frames.append(list(cmd))
        step += 1
        if len(sent_frames) >= 2:
            bridge.stop()

    mock_session.servo.side_effect = on_servo

    cur_time = 1000.0
    period = 1.0 / 50.0

    def mock_monotonic():
        return cur_time

    def mock_sleep(secs):
        nonlocal cur_time
        cur_time += secs if secs is not None and secs > 0 else period

    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=50)
    with patch.object(bridge, "align_and_ramp"):
        with patch("time.monotonic", side_effect=mock_monotonic):
            with patch("time.sleep", side_effect=mock_sleep):
                bridge.run()

    assert len(sent_frames) >= 2
    delta_j0 = abs(sent_frames[1][0] - sent_frames[0][0])
    expected_step = 0.8 * 2.0 * period  # 0.032 rad
    assert delta_j0 <= expected_step + 1e-5, f"Frame jumped {delta_j0} rad (> {expected_step} rad)"
    assert sent_frames[0][0] == pytest.approx(expected_step, abs=1e-3)
    assert sent_frames[1][0] == pytest.approx(0.00, abs=1e-3)


def test_policy_runner_normalization_bounds_validation():
    from rebot_companion.policy_runner import PolicyRunner, RunnerError

    mock_client = MagicMock()
    mock_client.request.return_value.json.return_value = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "limits": [
            {"name": f"j{i}", "min_position": -2.0, "max_position": 2.0, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
        "profile_id": "so-arm101",
    }
    mock_client.request.return_value.raise_for_status = lambda: None
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}

    policy = MagicMock()
    policy.action_dim = 6
    policy.inputs = ("observation.state",)
    policy.image_key = None

    # 1. lo == hi in limits
    policy.info = {"unit_mode": "so101_norm", "normalization_bounds": {"limits": [[1.0, 1.0]] + [[-2.0, 2.0]] * 5}}
    runner = PolicyRunner(mock_client, policy, action_units="so101_norm", state_units="so101_norm", fps=10)
    with pytest.raises(RunnerError, match="range must satisfy abs"):
        runner._read_arm()

    # 2. NaN in limits
    policy.info = {
        "unit_mode": "so101_norm",
        "normalization_bounds": {"limits": [[float("nan"), 1.0]] + [[-2.0, 2.0]] * 5},
    }
    runner = PolicyRunner(mock_client, policy, action_units="so101_norm", state_units="so101_norm", fps=10)
    with pytest.raises(RunnerError, match="must be finite floats"):
        runner._read_arm()

    # 3. Invalid closed_rad
    policy.info = {"unit_mode": "so101_norm", "normalization_bounds": {"closed_rad": "not-a-float"}}
    runner = PolicyRunner(mock_client, policy, action_units="so101_norm", state_units="so101_norm", fps=10)
    with pytest.raises(RunnerError, match="closed_rad must be float"):
        runner._read_arm()

    # 4. open_rad == closed_rad
    policy.info = {"unit_mode": "so101_norm", "normalization_bounds": {"closed_rad": 1.0, "open_rad": 1.0}}
    runner = PolicyRunner(mock_client, policy, action_units="so101_norm", state_units="so101_norm", fps=10)
    with pytest.raises(RunnerError, match="abs.open_rad - closed_rad. > 1e-6"):
        runner._read_arm()


def test_policy_runner_recorded_closed_rad_without_limits():
    from rebot_companion.policy_runner import PolicyRunner

    mock_client = MagicMock()
    mock_client.request.return_value.json.return_value = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "limits": [
            {"name": f"j{i}", "min_position": -2.0, "max_position": 2.0, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
        "profile_id": "so-arm101",
    }
    mock_client.request.return_value.raise_for_status = lambda: None
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}

    policy = MagicMock()
    policy.action_dim = 6
    policy.inputs = ("observation.state",)
    policy.image_key = None
    policy.info = {
        "unit_mode": "so101_norm",
        "normalization_bounds": {"closed_rad": 0.1, "open_rad": 1.4},  # No limits key!
    }

    runner = PolicyRunner(mock_client, policy, action_units="so101_norm", state_units="so101_norm", fps=10)
    runner._read_arm()
    assert runner._recorded_limits is None
    assert runner._recorded_closed_rad == 0.1
    assert runner._recorded_open_rad == 1.4

    obs = ArmStatus(
        timestamp=1.0,
        positions=[0.0] * 6,
        velocities=[0.0] * 6,
        torques=[0.0] * 6,
        temperatures=[25.0] * 6,
        is_torqued=True,
        safety_state="Armed",
        epoch_id=1,
    )
    res = runner._observation(obs)
    assert len(res["observation.state"]) == 6


def test_policy_runner_post_conversion_nan_guard():
    from rebot_companion.policy_runner import PolicyRunner

    mock_client = MagicMock()
    mock_client.request.return_value.json.return_value = {
        "dof": 6,
        "arm_dof": 5,
        "gripper_joint": 5,
        "limits": [
            {"name": f"j{i}", "min_position": -2.0, "max_position": 2.0, "max_velocity": 2.0, "max_acceleration": 5.0}
            for i in range(6)
        ],
        "profile_id": "so-arm101",
    }
    mock_client.request.return_value.raise_for_status = lambda: None
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}

    policy = MagicMock()
    policy.action_dim = 6
    policy.inputs = ("observation.state",)
    policy.image_key = None
    policy.info = {"unit_mode": "rad"}
    policy._inference_thread = None
    policy.async_infer = False

    runner = PolicyRunner(
        mock_client,
        policy,
        action_units="so101_norm",
        state_units="so101_norm",
        override_unit_mode=True,
        fps=10,
        max_seconds=1.0,
    )
    runner.dof = 6
    runner.action_units = "so101_norm"
    runner.limits = [(-2.0, 2.0)] * 6
    runner.gripper_joint = 5
    runner.closed_rad = 0.0
    runner.open_rad = 1.0

    # Policy returns action that results in NaN after conversion (or units.to_armd returns NaN)
    from unittest.mock import patch

    mock_session = MagicMock()
    mock_session.is_open = True
    mock_session.has_lease = True
    mock_session.lease_lost = None
    mock_session.close = MagicMock()
    mock_session.set_schema = MagicMock()
    mock_obs = ArmStatus(
        timestamp=1.0,
        positions=[0.0] * 6,
        velocities=[0.0] * 6,
        torques=[0.0] * 6,
        temperatures=[25.0] * 6,
        is_torqued=True,
        safety_state="Armed",
        epoch_id=1,
    )
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation_timed.side_effect = lambda: (time.monotonic(), mock_obs)
    mock_session.latest_observation.return_value = mock_obs

    runner._start_sender = MagicMock()
    runner._stop_sender = MagicMock(return_value=True)
    runner._finish = MagicMock()
    runner._infer = MagicMock(return_value=(True, [0.0] * 6))

    with (
        patch("rebot_companion.policy_runner.ArmSession.open", return_value=mock_session),
        patch("rebot_companion.units.to_armd", return_value=[0.0, 0.0, 0.0, float("nan"), 0.0, 0.0]),
    ):
        runner.run()

    assert runner.result.reason == "bad_action"


def test_clamp_lead_and_step_overlapping_and_disjoint():
    from rebot_companion.leader_teleop import LeaderTeleopError, _clamp_lead_and_step

    # 1. Normal overlapping intervals
    # prev=0.0, ref=0.0, step=0.2, lead=0.3 -> [-0.2, 0.2]
    assert _clamp_lead_and_step(0.5, 0.0, 0.0, 0.2, 0.3) == pytest.approx(0.2)
    assert _clamp_lead_and_step(-0.5, 0.0, 0.0, 0.2, 0.3) == pytest.approx(-0.2)
    assert _clamp_lead_and_step(0.15, 0.0, 0.0, 0.2, 0.3) == pytest.approx(0.15)

    # With joint limits
    assert _clamp_lead_and_step(0.15, 0.0, 0.0, 0.2, 0.3, j_min=-0.1, j_max=0.1) == pytest.approx(0.1)

    # 2. Touching/near-touching within 1e-9 tolerance returns midpoint
    # prev=0.0, step=0.1 -> [ -0.1, 0.1 ]; ref=0.20000000005, lead=0.1 -> [ 0.10000000005, 0.30000000005 ]
    # lo = 0.10000000005, hi = 0.1 (lo > hi by 5e-11 <= 1e-9)
    res = _clamp_lead_and_step(0.1, 0.0, 0.20000000005, 0.1, 0.1)
    assert res == pytest.approx(0.1, abs=1e-8)

    # 3. Disjoint intervals (> 1e-9) raise LeaderTeleopError with joint index and diagnostics
    with pytest.raises(LeaderTeleopError) as exc_info:
        _clamp_lead_and_step(0.0, prev_val=0.0, ref_val=1.0, max_step=0.1, max_lead=0.1, joint_index=2)
    err_msg = str(exc_info.value)
    assert "joint 3" in err_msg
    assert "prev_val=0.0000" in err_msg
    assert "ref_val=1.0000" in err_msg
    assert "max_step=0.1000" in err_msg
    assert "max_lead=0.1000" in err_msg
    assert "disjoint lead, step, or joint-limit intervals" in err_msg


def test_leader_teleop_low_max_velocity_ramp_limit():
    """When follower limits specify max_velocity = 0.05 rad/s, max_ramp_vel is not floored
    at 0.1 rad/s and step deltas are bounded.
    """
    from unittest.mock import patch

    bus = MagicMock()
    bus.read_positions_sync.return_value = {1: 2439, 2: 2439, 3: 2439, 4: 2439, 5: 2439, 6: 2439}
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = [0.0] * 6
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 0.05,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    sent_frames = []

    def mock_servo(cmd):
        sent_frames.append(list(cmd))
        mock_obs.positions = list(cmd)
        mock_obs.commanded_positions = list(cmd)

    mock_session.servo.side_effect = mock_servo

    fps = 50
    bridge = LeaderTeleopBridge(
        bus, mock_session, schema, fps=fps, ramp_seconds=0.2, max_gap_rad=1.0, allow_large_gap=True
    )
    cur_t = 1000.0
    period = 1.0 / fps

    def fake_sleep(d):
        nonlocal cur_t
        cur_t += d

    def fake_monotonic():
        return cur_t

    with patch("time.sleep", side_effect=fake_sleep), patch("time.monotonic", side_effect=fake_monotonic):
        bridge.align_and_ramp()

    # min_v_max is 0.05, max_ramp_vel = min(0.6, 0.8 * 0.05) = 0.04 rad/s (NOT floored at 0.1 rad/s!)
    assert len(sent_frames) > 0
    dt_max = 3.0 * period
    for i in range(1, len(sent_frames)):
        for j in range(5):
            delta = abs(sent_frames[i][j] - sent_frames[i - 1][j])
            assert delta <= 0.05 * dt_max + 1e-9, f"Delta {delta} exceeded 0.05 * dt ({0.05 * dt_max})"


def test_leader_teleop_gripper_glitch_step_clamp():
    """In steady streaming, a corrupt leader packet snapping gripper 100% of travel is clamped per frame."""
    from unittest.mock import patch

    bus = MagicMock()
    # Gripper jumps from 0 to 4095 (100% stroke)
    bus.read_positions_sync.return_value = {1: 2048, 2: 2048, 3: 2048, 4: 2048, 5: 2048, 6: 4095}
    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = [0.0] * 6
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "gripper_policy": {"closed_rad": 0.0, "open_rad": 1.5},
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(5)
            ]
            + [
                {
                    "name": "gripper",
                    "min_position": 0.0,
                    "max_position": 1.745329,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
            ],
        }
    )

    sent_frames = []
    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=50)

    def on_servo(cmd):
        sent_frames.append(list(cmd))
        bridge.stop()

    mock_session.servo.side_effect = on_servo

    with patch.object(bridge, "align_and_ramp"):
        with patch("time.sleep", return_value=None):
            bridge.run()

    assert len(sent_frames) == 1
    # Gripper target from packet is 1.5 rad (4095 ticks maps to open_rad).
    # prev[5] is 0.0 rad.
    # max_gripper_step = max(0.30, 0.25 * 1.5) = 0.375 rad.
    # Frame 0 gripper must be clamped to 0.375 rad, NOT 1.5 rad.
    assert sent_frames[0][5] == pytest.approx(0.375, abs=1e-3)


def test_leader_teleop_run_100hz_step_scaling():
    """At 100 Hz (dt=0.01s), rapid swing frame step is scaled by dt (max_step = 0.8 * 2.0 * 0.01 = 0.016 rad)."""
    from unittest.mock import patch

    bus = MagicMock()
    targets = [
        [0.30, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.30, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    step = 0

    def read_sync(sids):
        nonlocal step
        target = targets[min(step, len(targets) - 1)]
        return {sid: int(2048 + target[i] * 4096 / (2 * math.pi)) for i, sid in enumerate(sids)}

    bus.read_positions_sync.side_effect = read_sync

    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = [0.0] * 6
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    sent_frames = []

    def on_servo(cmd):
        nonlocal step
        sent_frames.append(list(cmd))
        step += 1
        if len(sent_frames) >= 2:
            bridge.stop()

    mock_session.servo.side_effect = on_servo

    cur_time = 1000.0
    period = 1.0 / 100.0

    def mock_monotonic():
        return cur_time

    def mock_sleep(secs):
        nonlocal cur_time
        cur_time += secs if secs is not None and secs > 0 else period

    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=100)
    with patch.object(bridge, "align_and_ramp"):
        with patch("time.monotonic", side_effect=mock_monotonic):
            with patch("time.sleep", side_effect=mock_sleep):
                bridge.run()

    assert len(sent_frames) >= 2
    delta_j0 = abs(sent_frames[1][0] - sent_frames[0][0])
    expected_step = 0.8 * 2.0 * period  # 0.016 rad
    assert delta_j0 <= expected_step + 1e-5, f"Frame jumped {delta_j0} rad (> {expected_step} rad)"
    assert sent_frames[0][0] == pytest.approx(expected_step, abs=1e-3)
    assert sent_frames[1][0] == pytest.approx(0.00, abs=1e-3)


def test_leader_teleop_run_low_max_velocity_step_clamp():
    """Follower schema with low max_velocity=0.05 rad/s restricts run() step to <= 0.8 * 0.05 * dt."""
    from unittest.mock import patch

    bus = MagicMock()
    targets = [
        [0.30, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.30, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    step = 0

    def read_sync(sids):
        nonlocal step
        target = targets[min(step, len(targets) - 1)]
        return {sid: int(2048 + target[i] * 4096 / (2 * math.pi)) for i, sid in enumerate(sids)}

    bus.read_positions_sync.side_effect = read_sync

    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = [0.0] * 6
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 0.05,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    sent_frames = []

    def on_servo(cmd):
        nonlocal step
        sent_frames.append(list(cmd))
        step += 1
        if len(sent_frames) >= 2:
            bridge.stop()

    mock_session.servo.side_effect = on_servo

    cur_time = 1000.0
    period = 1.0 / 50.0

    def mock_monotonic():
        return cur_time

    def mock_sleep(secs):
        nonlocal cur_time
        cur_time += secs if secs is not None and secs > 0 else period

    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=50)
    with patch.object(bridge, "align_and_ramp"):
        with patch("time.monotonic", side_effect=mock_monotonic):
            with patch("time.sleep", side_effect=mock_sleep):
                bridge.run()

    assert len(sent_frames) >= 2
    delta_j0 = abs(sent_frames[1][0] - sent_frames[0][0])
    expected_step = 0.8 * 0.05 * period  # 0.0008 rad
    assert delta_j0 <= expected_step + 1e-5, f"Frame jumped {delta_j0} rad (> {expected_step} rad)"
    assert sent_frames[0][0] == pytest.approx(expected_step, abs=1e-4)


def test_leader_teleop_run_measured_obs_positions_lead_clamping():
    """In run(), ref uses measured obs.positions so arm_lead bounds lookahead relative to follower position."""
    from unittest.mock import patch

    bus = MagicMock()
    # Leader wants large move to 0.60 rad
    bus.read_positions_sync.return_value = {sid: int(2048 + 0.60 * 4096 / (2 * math.pi)) for sid in range(1, 7)}

    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    # Measured position is 0.0, but commanded is 0.20
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = [0.20] * 6
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 25.0,
                    "max_acceleration": 50.0,
                }
                for i in range(6)
            ],
        }
    )

    sent_frames = []

    def on_servo(cmd):
        sent_frames.append(list(cmd))
        bridge.stop()

    mock_session.servo.side_effect = on_servo

    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=50)
    bridge.arm_lead = 0.35
    bridge._last_servo_cmd = [0.20] * 6
    with patch.object(bridge, "align_and_ramp"):
        with patch("time.sleep", return_value=None):
            bridge.run()

    assert len(sent_frames) == 1
    # Clamped to ref[0] + arm_lead = 0.0 + 0.35 = 0.35 rad (NOT commanded 0.20 + 0.35 = 0.55 rad)
    assert sent_frames[0][0] == pytest.approx(0.35, abs=1e-3)


def test_leader_teleop_settle_non_convergence_raises_leader_error():
    """align_and_ramp() raises LeaderError when settle phase fails to converge within timeout."""
    from unittest.mock import patch

    bus = MagicMock()
    # Leader is stuck at 0.5 rad (gap = 0.5 rad > 0.08 rad)
    bus.read_positions_sync.return_value = {sid: int(2048 + 0.5 * 4096 / (2 * math.pi)) for sid in range(1, 7)}

    mock_session = MagicMock()
    mock_session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_obs = MagicMock()
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = [0.0] * 6
    mock_obs.safety_state = "Armed"
    mock_obs.is_stopped = False
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.collision = None
    mock_session.wait_for_observation.return_value = mock_obs
    mock_session.latest_observation.return_value = mock_obs

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )

    bridge = LeaderTeleopBridge(bus, mock_session, schema, fps=50, ramp_seconds=0.2, allow_large_gap=True)
    with patch("time.sleep", return_value=None):
        with pytest.raises(LeaderError, match="settle phase failed to converge within timeout"):
            bridge.align_and_ramp()


def test_load_lerobot_norm_bounds_homing_offset_no_double_subtract(tmp_path: Path):
    """When calibration JSON specifies homing_offset, ticks are post-homing Present_Position;
    do not add homing_offset_steps again.
    """
    calib_json = tmp_path / "calib_homing.json"
    calib_data = {
        "shoulder_pan": {"range_min": 1024, "range_max": 3072, "homing_offset": 200, "zero_step": 2048},
        "shoulder_lift": {"range_min": 1024, "range_max": 3072, "homing_offset": 200, "zero_step": 2048},
        "elbow_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 200, "zero_step": 2048},
        "wrist_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 200, "zero_step": 2048},
        "wrist_roll": {"range_min": 1024, "range_max": 3072, "homing_offset": 200, "zero_step": 2048},
        "gripper": {"range_min": 1500, "range_max": 2500, "homing_offset": 200, "zero_step": 2048},
    }
    calib_json.write_text(json.dumps(calib_data), encoding="utf-8")

    schema_feetech = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
            "feetech_joints": [
                {
                    "zero_step": 2048,
                    "homing_applied_in_hw": False,
                    "homing_offset_steps": 200,
                    "drive_mode_invert": False,
                }
                for _ in range(6)
            ],
        }
    )

    limits, closed_rad, open_rad = units.load_lerobot_norm_bounds(calib_json, schema=schema_feetech)
    # effective_zero must be 2048 (not 2048 + 200 = 2248)
    expected_neg = (1024 - 2048) * (2 * math.pi / 4096)
    expected_pos = (3072 - 2048) * (2 * math.pi / 4096)
    assert math.isclose(limits[0][0], expected_neg, rel_tol=1e-5)
    assert math.isclose(limits[0][1], expected_pos, rel_tol=1e-5)


def test_resolve_schema_gripper_bounds_validation():
    """Test gripper bounds validation: equal endpoints, non-finite values, and zero-span limits."""
    # 1. Equal explicit endpoints in dict raise ValueError
    with pytest.raises(ValueError, match="cannot be equal"):
        units.resolve_schema_gripper_bounds({"closed_rad": 0.0, "open_rad": 0.0}, None, 5)

    with pytest.raises(ValueError, match="cannot be equal"):
        units.resolve_schema_gripper_bounds({"closed_rad": "1.5", "open_rad": "1.5"}, None, 5)

    # 2. Non-numeric or non-finite values in gripper_policy raise ValueError
    with pytest.raises(ValueError, match="must be finite"):
        units.resolve_schema_gripper_bounds({"closed_rad": float("nan"), "open_rad": 1.0}, None, 5)

    with pytest.raises(ValueError, match="must be numeric"):
        units.resolve_schema_gripper_bounds({"closed_rad": "invalid", "open_rad": 1.0}, None, 5)

    # 3. closed_rad=1.5 without limits on gripper_joint=5 does NOT inject -5.7
    c, o = units._resolve_gripper_bounds(None, 5, 1.5, None)
    assert c == 1.5
    assert o == 0.0
    assert o != -5.7

    # 4. Zero-span limits raise ValueError
    with pytest.raises(ValueError, match="zero span"):
        units._resolve_gripper_bounds([{"min_position": 1.0, "max_position": 1.0}] * 6, 5, None, None)


def test_units_from_armd_to_armd_reject_non_finite():
    """from_armd and to_armd reject NaN and inf in all modes."""
    for mode in ("rad", "so101_norm", "deg"):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="must be finite"):
                units.from_armd([bad_val, 0.0, 0.0, 0.0, 0.0, 0.0], mode)

            with pytest.raises(ValueError, match="must be finite"):
                units.to_armd([bad_val, 0.0, 0.0, 0.0, 0.0, 0.0], mode)


def test_auto_yaw_validation_and_capability_check():
    """auto_yaw rejects non-bools in Arm.move_to and ArmSession.move_pose, and verifies capability check."""
    from rebot.arm import Arm
    from rebot.client import ArmSession, UnsupportedError

    # 1. Arm.move_to validation
    mock_session = MagicMock()
    mock_arm = Arm.__new__(Arm)
    mock_arm.session = mock_session
    mock_arm.schema = ObservationSchema.from_dict(
        {"dof": 6, "arm_dof": 5, "gripper_joint": 5, "capabilities": {"auto_yaw": True}}
    )

    with pytest.raises(ValueError, match="auto_yaw must be bool or None, got str: 'false'"):
        mock_arm.move_to([0.2, 0.0, 0.1], auto_yaw="false")

    with pytest.raises(ValueError, match="auto_yaw must be bool or None, got int: 1"):
        mock_arm.move_to([0.2, 0.0, 0.1], auto_yaw=1)

    # 2. ArmSession.move_pose validation
    session = ArmSession.__new__(ArmSession)
    session._schema = None

    with pytest.raises(ValueError, match="auto_yaw must be bool or None, got str: 'false'"):
        session.move_pose([0.2, 0.0, 0.1], auto_yaw="false")

    with pytest.raises(ValueError, match="auto_yaw must be bool or None, got int: 1"):
        session.move_pose([0.2, 0.0, 0.1], auto_yaw=1)

    # 3. ArmSession.move_pose unsupported capability check
    session._schema = ObservationSchema.from_dict(
        {"dof": 6, "arm_dof": 5, "gripper_joint": 5, "capabilities": {"auto_yaw": False}}
    )
    with pytest.raises(UnsupportedError, match="armd does not advertise auto_yaw capability"):
        session.move_pose([0.2, 0.0, 0.1], auto_yaw=True)


def test_lerobot_recorder_toolless_7dof_and_custom_joint_names(tmp_path: Path):
    """Toolless 7-DOF schema is accepted in so101_norm and custom joint_names are preserved."""
    schema_7dof = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 7,
            "gripper_joint": None,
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
    rec = LeRobotRecorder(
        tmp_path / "rec7", "test/repo", unit_mode="so101_norm", fps=10, armd_host=None, camera_url=None
    )
    rec.schema = schema_7dof
    rec.arm_dof = 7
    rec.gripper_joint = None
    rec.limits = schema_7dof.limits
    rec._schema_fetched = True

    rec.start_episode(task="test7")
    rec.add_frame([0.0] * 7, [0.0] * 7)
    assert len(rec._ep.state) == 1

    # Custom joint_names preserved even when schema has joint_names
    custom_names = [f"arm_joint_{i}" for i in range(7)]
    rec_custom = LeRobotRecorder(
        tmp_path / "rec_custom",
        "test/repo",
        unit_mode="rad",
        fps=10,
        joint_names=custom_names,
        armd_host=None,
        camera_url=None,
    )
    schema_with_names = ObservationSchema.from_dict(
        {
            "dof": 7,
            "arm_dof": 7,
            "gripper_joint": None,
            "joint_names": [f"default_j_{i}" for i in range(7)],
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
    rec_custom.schema = schema_with_names
    rec_custom._dof = 7
    feats = rec_custom._features()
    assert feats["observation.state"]["names"] == custom_names


def test_load_lerobot_norm_bounds_homing_offset_custom_zero_step(tmp_path: Path):
    """When calibration JSON has homing_offset without zero_step/center, use follower feetech_joints zero_step."""
    calib_json = tmp_path / "calib_homing_no_zero_step.json"
    calib_data = {
        "shoulder_pan": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "shoulder_lift": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "elbow_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "wrist_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "wrist_roll": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "gripper": {"range_min": 1500, "range_max": 2500, "homing_offset": 200},
    }
    calib_json.write_text(json.dumps(calib_data), encoding="utf-8")

    for homing_applied in (False, True):
        schema_feetech = ObservationSchema.from_dict(
            {
                "dof": 6,
                "arm_dof": 5,
                "gripper_joint": 5,
                "limits": [
                    {
                        "name": f"j{i}",
                        "min_position": -3.0,
                        "max_position": 3.0,
                        "max_velocity": 1.0,
                        "max_acceleration": 1.0,
                    }
                    for i in range(6)
                ],
                "feetech_joints": [
                    {
                        "zero_step": 1850,
                        "homing_applied_in_hw": homing_applied,
                        "homing_offset_steps": 200,
                        "drive_mode_invert": False,
                    }
                    for _ in range(5)
                ]
                + [
                    {
                        "zero_step": 1900,
                        "homing_applied_in_hw": homing_applied,
                        "homing_offset_steps": 200,
                        "drive_mode_invert": False,
                    }
                ],
            }
        )

        limits, closed_rad, open_rad = units.load_lerobot_norm_bounds(calib_json, schema=schema_feetech)

        # Arm joints: effective_zero must be 1850 (not 2048 and not 1850 + 200 = 2050)
        expected_arm_neg = (1024 - 1850) * (2 * math.pi / 4096)
        expected_arm_pos = (3072 - 1850) * (2 * math.pi / 4096)
        assert math.isclose(limits[0][0], expected_arm_neg, rel_tol=1e-5)
        assert math.isclose(limits[0][1], expected_arm_pos, rel_tol=1e-5)

        # Gripper: effective_zero must be 1900 (not 2048 and not 1900 + 200 = 2100)
        expected_g_closed = (1500 - 1900) * (2 * math.pi / 4096)
        expected_g_open = (2500 - 1900) * (2 * math.pi / 4096)
        assert math.isclose(closed_rad, expected_g_closed, rel_tol=1e-5)
        assert math.isclose(open_rad, expected_g_open, rel_tol=1e-5)


def test_non_finite_limits_and_calib_raise_value_error(tmp_path: Path):
    bad_limits = [(-1.0, 1.0)] * 5 + [(0.0, float("inf"))]

    # 1. resolve_schema_gripper_bounds with non-finite limit endpoint raises ValueError
    with pytest.raises(ValueError, match="limit.*must be finite"):
        units.resolve_schema_gripper_bounds(None, bad_limits, 5)

    # 2. from_armd and to_armd raise ValueError
    with pytest.raises(ValueError, match="limit.*must be finite"):
        units.from_armd([0.0] * 6, "so101_norm", limits=bad_limits, gripper_joint=5)

    with pytest.raises(ValueError, match="limit.*must be finite"):
        units.to_armd([0.0] * 6, "so101_norm", limits=bad_limits, gripper_joint=5)

    # 3. "center": "NaN" in load_lerobot_norm_bounds raises ValueError
    nan_center_json = tmp_path / "nan_center.json"
    nan_center_data = {
        "shoulder_pan": {"range_min": 1024, "range_max": 3072, "center": "NaN"},
        "shoulder_lift": {"range_min": 1024, "range_max": 3072},
        "elbow_flex": {"range_min": 1024, "range_max": 3072},
        "wrist_flex": {"range_min": 1024, "range_max": 3072},
        "wrist_roll": {"range_min": 1024, "range_max": 3072},
        "gripper": {"range_min": 1500, "range_max": 2500},
    }
    nan_center_json.write_text(json.dumps(nan_center_data), encoding="utf-8")
    with pytest.raises(ValueError, match="must be finite"):
        units.load_lerobot_norm_bounds(nan_center_json)

    # 4. "homing_offset": "NaN" in load_lerobot_norm_bounds raises ValueError
    nan_homing_json = tmp_path / "nan_homing.json"
    nan_homing_data = {
        "shoulder_pan": {"range_min": 1024, "range_max": 3072, "homing_offset": "NaN"},
        "shoulder_lift": {"range_min": 1024, "range_max": 3072},
        "elbow_flex": {"range_min": 1024, "range_max": 3072},
        "wrist_flex": {"range_min": 1024, "range_max": 3072},
        "wrist_roll": {"range_min": 1024, "range_max": 3072},
        "gripper": {"range_min": 1500, "range_max": 2500},
    }
    nan_homing_json.write_text(json.dumps(nan_homing_data), encoding="utf-8")
    with pytest.raises(ValueError, match="must be finite"):
        units.load_lerobot_norm_bounds(nan_homing_json)


def test_arm_session_move_pose_auto_yaw_false_normalization():
    mock_client = MagicMock()
    session = ArmSession(mock_client)
    session._action = MagicMock()

    # 1. When _schema lacks auto_yaw capability, auto_yaw=False omits "auto_yaw" from body
    session._schema = ObservationSchema.from_dict(
        {"dof": 6, "arm_dof": 5, "gripper_joint": 5, "capabilities": {"auto_yaw": False}}
    )
    session.move_pose([0.2, 0.0, 0.1], auto_yaw=False)
    assert session._action.call_count == 1
    call_body = session._action.call_args[0][1]
    assert "auto_yaw" not in call_body

    # 2. When _schema advertises auto_yaw: True, auto_yaw=False normalizes to None (no "auto_yaw" in body)
    session._schema = ObservationSchema.from_dict(
        {"dof": 6, "arm_dof": 5, "gripper_joint": 5, "capabilities": {"auto_yaw": True}}
    )
    session.move_pose([0.2, 0.0, 0.1], auto_yaw=False)
    assert session._action.call_count == 2
    call_body2 = session._action.call_args[0][1]
    assert "auto_yaw" not in call_body2


def test_clamp_lead_and_step_disjoint_diagnostic_message():
    from rebot_companion.leader_teleop import LeaderTeleopError, _clamp_lead_and_step

    with pytest.raises(LeaderTeleopError) as exc_info:
        _clamp_lead_and_step(0.0, prev_val=0.0, ref_val=1.0, max_step=0.1, max_lead=0.1, joint_index=0)
    msg = str(exc_info.value)
    assert "disjoint lead, step, or joint-limit intervals" in msg


def test_onnx_policy_unit_mode_omitted_so_arm_vs_7dof(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    from rebot_companion.onnx_policy import scaffold_onnx_policy
    from rebot_companion.policy_runner import OnnxPolicy
    from rebot_companion.units import resolve_unit_mode

    pol_dir = scaffold_onnx_policy(
        tmp_path / "onnx_no_unit",
        policy_id="no_unit",
        action_dim=6,
        joint_names=_joint_names(6),
    )
    p_json = pol_dir / "policy.json"
    data = json.loads(p_json.read_text(encoding="utf-8"))
    data.pop("unit_mode", None)  # omit unit_mode
    p_json.write_text(json.dumps(data), encoding="utf-8")

    pol = OnnxPolicy(pol_dir)
    assert pol.unit_mode is None
    assert "unit_mode" not in pol.info

    # On SO-ARM (require_metadata=True), resolve_unit_mode with "auto" must raise ValueError
    with pytest.raises(ValueError, match="cannot infer unit mode 'auto' without explicit 'unit_mode' in metadata"):
        resolve_unit_mode("auto", pol.info, require_metadata=True)

    # On 7-DOF (require_metadata=False), resolve_unit_mode with "auto" defaults to "rad"
    mode_7dof = resolve_unit_mode("auto", pol.info, require_metadata=False)
    assert mode_7dof == "rad"


def test_policy_runner_rejects_lerobot_calib_with_deg(tmp_path: Path):
    from rebot_companion.policy_runner import PolicyRunner, RunnerError

    mock_client = MagicMock()
    mock_policy = MagicMock()
    mock_policy.fps = 10
    mock_policy.action_dim = 7
    mock_policy.image_key = None
    mock_policy.name = "mock_policy"
    mock_policy.info = {"unit_mode": "rad"}

    calib_file = tmp_path / "calib.json"
    calib_file.write_text("{}", encoding="utf-8")

    # Explicit action_units="deg" with lerobot_calib raises RunnerError
    with pytest.raises(RunnerError, match="incompatible with 'deg' unit mode"):
        PolicyRunner(mock_client, mock_policy, lerobot_calib=calib_file, action_units="deg")

    # Explicit state_units="deg" with lerobot_calib raises RunnerError
    with pytest.raises(RunnerError, match="incompatible with 'deg' unit mode"):
        PolicyRunner(mock_client, mock_policy, lerobot_calib=calib_file, state_units="deg")

    # Policy metadata unit_mode="deg" with action_units="auto" and lerobot_calib raises RunnerError
    mock_policy_deg = MagicMock()
    mock_policy_deg.fps = 10
    mock_policy_deg.image_key = None
    mock_policy_deg.name = "deg_policy"
    mock_policy_deg.info = {"unit_mode": "deg"}
    with pytest.raises(RunnerError, match="incompatible with 'deg' unit mode"):
        PolicyRunner(mock_client, mock_policy_deg, lerobot_calib=calib_file, action_units="auto")


def test_policy_runner_warns_on_unit_mode_metadata_mismatch(caplog):
    import logging

    from rebot_companion.policy_runner import PolicyRunner

    mock_client = MagicMock()
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_res = MagicMock()
    mock_res.json.return_value = {
        "dof": 7,
        "arm_dof": 7,
        "gripper_joint": 6,
        "profile_id": "generic",
        "limits": [
            {"name": f"j{i}", "min_position": -3.0, "max_position": 3.0, "max_velocity": 1.0, "max_acceleration": 1.0}
            for i in range(7)
        ],
    }
    mock_client.request.return_value = mock_res
    mock_policy = MagicMock()
    mock_policy.fps = 10
    mock_policy.action_dim = 7
    mock_policy.image_key = None
    mock_policy.name = "mock_policy"
    mock_policy.info = {"unit_mode": "rad"}

    # Default override_unit_mode=False raises RunnerError on conflict
    with pytest.raises(RunnerError, match="conflicts with policy metadata unit_mode 'rad'"):
        runner = PolicyRunner(mock_client, mock_policy, action_units="deg", state_units="so101_norm")
        runner._read_arm()

    # override_unit_mode=True logs warning cleanly and proceeds
    with caplog.at_level(logging.WARNING):
        runner_override = PolicyRunner(
            mock_client, mock_policy, action_units="deg", state_units="so101_norm", override_unit_mode=True
        )
        runner_override._read_arm()
    assert "differs from policy metadata unit_mode" in caplog.text


def test_leader_teleop_ref_validation_short_and_nan():
    from rebot_companion.leader_teleop import LeaderError, _validate_telemetry_ref

    # Length < 6 raises LeaderError
    with pytest.raises(LeaderError, match="must have length 6"):
        _validate_telemetry_ref([0.0] * 5)

    # Length > 6 raises LeaderError
    with pytest.raises(LeaderError, match="must have length 6"):
        _validate_telemetry_ref([0.0] * 7)

    # NaN in ref raises LeaderError
    with pytest.raises(LeaderError, match="must be finite"):
        _validate_telemetry_ref([0.0, 0.0, float("nan"), 0.0, 0.0, 0.0])

    # Inf in ref raises LeaderError
    with pytest.raises(LeaderError, match="must be finite"):
        _validate_telemetry_ref([0.0, 0.0, float("inf"), 0.0, 0.0, 0.0])

    # Valid 6-element list passes
    valid = _validate_telemetry_ref([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert len(valid) == 6


def test_clamp_lead_and_step_non_finite_rejection():
    from rebot_companion.leader_teleop import LeaderTeleopError, _clamp_lead_and_step

    with pytest.raises(LeaderTeleopError, match="must be finite"):
        _clamp_lead_and_step(float("nan"), 0.0, 0.0, 0.1, 0.1)

    with pytest.raises(LeaderTeleopError, match="must be finite"):
        _clamp_lead_and_step(0.0, float("inf"), 0.0, 0.1, 0.1)

    with pytest.raises(LeaderTeleopError, match="must be finite"):
        _clamp_lead_and_step(0.0, 0.0, float("nan"), 0.1, 0.1)


def test_leader_teleop_gripper_clamp_across_phases():
    from rebot_companion.leader_teleop import LeaderError, LeaderTeleopBridge

    bus = MagicMock()
    session = MagicMock()
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "gripper_policy": {"closed_rad": 0.0, "open_rad": 1.5},
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(5)
            ]
            + [
                {
                    "name": "gripper",
                    "min_position": 0.0,
                    "max_position": 1.5,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
            ],
        }
    )
    bridge = LeaderTeleopBridge(bus, session, schema, fps=50, follower="mock")

    # _clamp_gripper_step_and_range clamps large jumps to max_gripper_step = max(0.30, 0.25 * 1.5) = 0.375
    clamped = bridge._clamp_gripper_step_and_range(1.5, prev_val=0.0)
    assert clamped == pytest.approx(0.375, abs=1e-3)

    # Clamping against upper limit (1.5)
    clamped_max = bridge._clamp_gripper_step_and_range(2.0, prev_val=1.4)
    assert clamped_max == pytest.approx(1.5, abs=1e-3)

    # Clamping against lower limit (0.0)
    clamped_min = bridge._clamp_gripper_step_and_range(-1.0, prev_val=0.1)
    assert clamped_min == pytest.approx(0.0, abs=1e-3)

    # Disjoint intervals raise LeaderError
    with pytest.raises(LeaderError, match="too far from permitted range"):
        bridge._clamp_gripper_step_and_range(0.5, prev_val=-0.5)

    with pytest.raises(LeaderError, match="must be numeric"):
        bridge._clamp_gripper_step_and_range(True, prev_val=0.0)

    # Real align_and_ramp test starting with out-of-range gripper + reaching ramp & settle
    mock_obs = MagicMock()
    mock_obs.is_stopped = False
    mock_obs.safety_state = "Armed"
    mock_obs.fault = None
    mock_obs.collision = None
    mock_obs.motion_limit = None
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    follower_positions = [0.0, 0.0, 0.0, 0.0, 0.0, 0.1]
    cur_pos = list(follower_positions)
    mock_obs.positions = cur_pos
    mock_obs.commanded_positions = cur_pos
    session.wait_for_observation.return_value = mock_obs
    session.latest_observation.return_value = mock_obs

    # Leader arm gap of 0.2 rad and gripper target at 1.8 rad (outside [0.0, 1.5])
    leader_target = [0.2, 0.0, 0.0, 0.0, 0.0, 1.8]
    bridge.read_leader_target = MagicMock(return_value=leader_target)

    def mock_servo(cmd):
        # Follower tracks with a slight delay per tick so settle phase runs
        for idx in range(6):
            diff = cmd[idx] - cur_pos[idx]
            step = max(-0.012, min(0.012, diff))
            cur_pos[idx] += step
        mock_obs.positions = list(cur_pos)
        mock_obs.commanded_positions = list(cur_pos)

    session.servo.side_effect = mock_servo

    bridge.align_and_ramp()
    assert bridge.frames_sent > 17  # More than initial ramp steps (settle phase ran)
    # Assert numerical step and range bounds on every transmitted frame
    prev_cmd = None
    max_g_step = max(0.30, 0.25 * 1.5)
    for call in session.servo.call_args_list:
        cmd = call[0][0]
        assert len(cmd) == 6
        for j in range(5):
            assert -3.0 - 1e-4 <= cmd[j] <= 3.0 + 1e-4
        assert 0.0 - 1e-4 <= cmd[5] <= 1.5 + 1e-4
        if prev_cmd is not None:
            for j in range(5):
                assert abs(cmd[j] - prev_cmd[j]) <= 0.6 * (1.0 / 50.0) * 3.0 + 1e-3
            assert abs(cmd[5] - prev_cmd[5]) <= max_g_step + 1e-3
        prev_cmd = cmd


def test_client_finite_float_validation_and_null_handling():
    from rebot.client import (
        ArmSession,
        GripperStatus,
        TcpPose,
        UnsupportedError,
        _put_speed,
        _req_float,
        _req_int,
        _vec,
    )

    # 1. _req_int rejects bool, non-integer floats like 5.7, and non-finite floats
    assert _req_int(5) == 5
    assert _req_int(5.0) == 5
    assert _req_int("5") == 5
    with pytest.raises(ValueError, match="must be an integer"):
        _req_int(5.7)
    with pytest.raises(ValueError, match="must be an integer"):
        _req_int("5.7")
    with pytest.raises(ValueError, match="must be an integer"):
        _req_int(True)
    with pytest.raises(ValueError, match="must be an integer"):
        _req_int(False)
    with pytest.raises(ValueError, match="must be an integer"):
        _req_int(float("nan"))
    with pytest.raises(ValueError, match="must be an integer"):
        _req_int(float("inf"))
    assert _req_float(3.14) == 3.14
    with pytest.raises(ValueError, match="must be a float"):
        _req_float(True)
    with pytest.raises(ValueError, match="must be finite"):
        _req_float(float("nan"))

    # 2. _vec rejects NaN, Inf, and wrong length
    with pytest.raises(ValueError, match="must be finite"):
        _vec([1.0, float("nan"), 3.0], 3, "test_vec")
    with pytest.raises(ValueError, match="needs 3 values"):
        _vec([1.0, 2.0], 3, "test_vec")

    # 3. _put_speed rejects <= 0 or non-finite speed
    body = {}
    with pytest.raises(ValueError, match="must be positive"):
        _put_speed(body, linear=0.0, angular=1.0)
    with pytest.raises(ValueError, match="must be positive"):
        _put_speed(body, linear=-0.5, angular=1.0)
    with pytest.raises(ValueError, match="must be finite"):
        _put_speed(body, linear=float("inf"), angular=1.0)

    # 4. TcpPose.from_dict rejects invalid/None elements in xyz_m
    with pytest.raises(ValueError, match="invalid xyz_m vector"):
        TcpPose.from_dict({"xyz_m": [None, 0.2, 0.3], "rpy_rad": [None, 0.1, 0.2]})
    with pytest.raises(ValueError, match="invalid xyz_m vector"):
        TcpPose.from_dict({"xyz_m": [0.1, 0.2]})
    with pytest.raises(ValueError, match="invalid xyz_m vector"):
        TcpPose.from_dict({"xyz_m": [0.1, True, 0.3]})

    # Valid xyz_m with invalid optional vectors becomes None instead of dropping/shifting
    pose = TcpPose.from_dict({"xyz_m": [0.1, 0.2, 0.3], "rpy_rad": [None, 0.1, 0.2], "quat_wxyz": [1.0, 0.0, 0.0]})
    assert pose.xyz_m == [0.1, 0.2, 0.3]
    assert pose.rpy_rad is None
    assert pose.quat_wxyz is None

    # ArmStatus.from_dict sets tcp=None on malformed tcp without crashing
    st = ArmStatus.from_dict({"tcp": {"xyz_m": [None, 0.2, 0.3]}})
    assert st.tcp is None

    # 5. GripperStatus.from_dict requires valid joint, rad, and fraction
    with pytest.raises(ValueError):
        GripperStatus.from_dict({"joint": None, "rad": 0.0, "fraction": 0.0})
    with pytest.raises(ValueError):
        GripperStatus.from_dict({"joint": True, "rad": 0.0, "fraction": 0.0})
    with pytest.raises(ValueError):
        GripperStatus.from_dict({"joint": 5, "rad": float("nan"), "fraction": 0.0})
    with pytest.raises(ValueError):
        GripperStatus.from_dict({"joint": 5, "rad": 0.0, "fraction": None})

    valid_grip = GripperStatus.from_dict(
        {"joint": 5, "rad": 0.5, "fraction": 0.25, "opening_m": None, "stalled": False}
    )
    assert valid_grip.joint == 5
    assert valid_grip.rad == 0.5
    assert valid_grip.fraction == 0.25

    # ArmStatus.from_dict sets gripper=None on malformed gripper without fabricating closed 0.0
    st_grip = ArmStatus.from_dict({"gripper": {"joint": None, "rad": None, "fraction": None}})
    assert st_grip.gripper is None

    # 6. ArmSession.servo rejects empty, NaN, and Inf
    mock_client = MagicMock()
    s = ArmSession(mock_client)
    with pytest.raises(ValueError, match="cannot be empty"):
        s.servo([])
    with pytest.raises(ValueError, match="must be finite"):
        s.servo([0.0, float("nan"), 0.0, 0.0, 0.0, 0.0])

    # 7. ArmSession.move_pose with _schema=None: auto_yaw=True raises UnsupportedError, auto_yaw=False strips auto_yaw
    s._action = MagicMock()
    s._schema = None
    mock_client.get_schema.side_effect = ConnectionError("offline")
    with pytest.raises(UnsupportedError, match="does not advertise auto_yaw capability"):
        s.move_pose([0.2, 0.0, 0.1], auto_yaw=True)

    s.move_pose([0.2, 0.0, 0.1], auto_yaw=False)
    sent_body = s._action.call_args[0][1]
    assert "auto_yaw" not in sent_body


def test_lerobot_recorder_add_frame_rejects_nan_in_rad_mode(tmp_path: Path):
    from rebot_companion.lerobot_recorder import LeRobotRecorder

    rec = LeRobotRecorder(
        root=tmp_path / "rec_nan",
        repo_id="test/nan_repo",
        fps=10,
        camera_url=None,
        armd_host=None,
        unit_mode="rad",
        with_camera=False,
    )
    rec.start_episode(task="test")

    # NaN in state raises ValueError
    with pytest.raises(ValueError, match="state.*must be finite"):
        rec.add_frame(state=[0.0, float("nan"), 0.0, 0.0, 0.0, 0.0], action=[0.0] * 6)

    # Inf in action raises ValueError
    with pytest.raises(ValueError, match="action.*must be finite"):
        rec.add_frame(state=[0.0] * 6, action=[0.0, 0.0, float("inf"), 0.0, 0.0, 0.0])

    rec.stop_episode()


def test_load_lerobot_norm_bounds_homing_offset_mismatch_raises(tmp_path: Path):
    calib_json = tmp_path / "calib_mismatch.json"
    calib_data = {
        "shoulder_pan": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "shoulder_lift": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "elbow_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "wrist_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "wrist_roll": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "gripper": {"range_min": 1500, "range_max": 2500, "homing_offset": 200},
    }
    calib_json.write_text(json.dumps(calib_data), encoding="utf-8")

    # schema has homing_offset_steps=100 (mismatch against JSON's 200) with homing_applied_in_hw=False
    schema_feetech = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
            "feetech_joints": [
                {
                    "zero_step": 2048,
                    "homing_applied_in_hw": False,
                    "homing_offset_steps": 100,
                    "drive_mode_invert": False,
                }
                for _ in range(6)
            ],
        }
    )

    with pytest.raises(ValueError, match="homing_offset mismatch"):
        units.load_lerobot_norm_bounds(calib_json, schema=schema_feetech)


def test_leader_teleop_fail_closed_single_park_on_align_error():
    bus = MagicMock()
    session = MagicMock()
    session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
        }
    )
    bridge = LeaderTeleopBridge(bus, session, schema, fps=50, follower="mock", park_on_exit=True)

    def failing_align():
        bridge._activated = True
        raise ValueError("simulated align failure")

    bridge.align_and_ramp = failing_align
    bridge.run()

    assert bridge._error is not None
    assert bridge._parked is True
    session.unload.assert_called_once_with(wait=True, timeout=15.0)

    # Calling close() subsequently must not double-park
    bridge.close()
    assert session.unload.call_count == 1


def test_leader_teleop_fail_closed_single_park_on_servo_error():
    bus = MagicMock()
    session = MagicMock()
    session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
        }
    )
    bridge = LeaderTeleopBridge(bus, session, schema, fps=50, follower="mock", park_on_exit=True)

    def mock_align():
        bridge._activated = True

    bridge.align_and_ramp = mock_align
    mock_obs = MagicMock()
    mock_obs.is_stopped = False
    mock_obs.safety_state = "Armed"
    mock_obs.is_torqued = True
    mock_obs.is_operational = True
    mock_obs.positions = [0.0] * 6
    mock_obs.commanded_positions = [0.0] * 6
    mock_obs.fault = None
    mock_obs.collision = None
    mock_obs.motion_limit = None
    session.latest_observation.return_value = mock_obs
    bridge.read_leader_target = MagicMock(return_value=[0.0] * 6)

    # servo raises unexpected ValueError
    session.servo.side_effect = ValueError("simulated unexpected servo crash")

    with pytest.raises(ValueError, match="simulated unexpected servo crash"):
        bridge.run()

    assert bridge._error is not None
    assert bridge._parked is True
    session.unload.assert_called_once_with(wait=True, timeout=15.0)

    # Calling close() must not double park
    bridge.close()
    assert session.unload.call_count == 1


def test_arm_session_servo_numpy_truthiness():
    import threading

    mock_client = MagicMock()
    s = ArmSession(mock_client)
    s._state = threading.Condition()
    s._servo_error = None
    s._last_servo = None
    s._check_lease = MagicMock(return_value=1)
    s._send = MagicMock()
    s._epoch = 1
    s.client_id = "test"
    # numpy array with all zeros; evaluating bool(np.zeros(6)) raises ValueError in numpy
    arr = np.zeros(6)
    s.servo(arr)
    assert s._send.call_count == 1


def test_arm_session_servo_6dof_no_schema_jump_protection():
    import threading

    from rebot.errors import ServoJumpError

    mock_client = MagicMock()
    s = ArmSession(mock_client)
    s._state = threading.Condition()
    s._servo_error = None
    s._schema = None
    s._gripper_joint = _GRIPPER_UNSET
    s._last_servo = (time.monotonic(), [0.0] * 6)
    s._check_lease = MagicMock(return_value=1)
    s._send = MagicMock()
    s._epoch = 1
    s.client_id = "test"
    # Joint 6 (index 5) jumping by 0.5 rad (> 0.35 rad) must raise ServoJumpError
    with pytest.raises(ServoJumpError, match="servo frame joint 6 steps"):
        s.servo([0.0, 0.0, 0.0, 0.0, 0.0, 0.5])


def test_arm_session_request_cleans_pending_on_send_error():
    mock_client = MagicMock()
    s = ArmSession(mock_client)
    s._ws = MagicMock()
    s._closed_reason = None
    s._send = MagicMock(side_effect=ValueError("Out of range float values are not JSON compliant"))
    with pytest.raises(ValueError, match="Out of range float"):
        s._request("test_kind", 123, {"foo": float("nan")}, timeout=1.0)
    assert len(s._pending) == 0


def test_arm_session_move_pose_auto_yaw_none_no_schema_fetch():
    mock_client = MagicMock()
    s = ArmSession(mock_client)
    s._action = MagicMock()
    s._schema = None
    s._last_schema_attempt = None
    s.move_pose([0.2, 0.0, 0.1], auto_yaw=None)
    mock_client.get_schema.assert_not_called()
    assert s._action.call_count == 1
    call_body = s._action.call_args[0][1]
    assert "auto_yaw" not in call_body

    # auto_yaw=False also skips schema fetch and omits auto_yaw from body
    s.move_pose([0.2, 0.0, 0.1], auto_yaw=False)
    mock_client.get_schema.assert_not_called()
    assert s._action.call_count == 2
    call_body2 = s._action.call_args[0][1]
    assert "auto_yaw" not in call_body2


def test_clamp_lead_and_step_rejects_bool_and_accepts_converts():
    from rebot_companion.leader_teleop import LeaderTeleopError, _clamp_lead_and_step

    # Reject bool for all parameters
    with pytest.raises(LeaderTeleopError, match="val must be numeric"):
        _clamp_lead_and_step(True, 0.0, 0.0, 0.1, 0.1)
    with pytest.raises(LeaderTeleopError, match="prev_val must be numeric"):
        _clamp_lead_and_step(0.0, False, 0.0, 0.1, 0.1)
    with pytest.raises(LeaderTeleopError, match="ref_val must be numeric"):
        _clamp_lead_and_step(0.0, 0.0, True, 0.1, 0.1)
    with pytest.raises(LeaderTeleopError, match="max_step must be numeric"):
        _clamp_lead_and_step(0.0, 0.0, 0.0, True, 0.1)
    with pytest.raises(LeaderTeleopError, match="max_lead must be numeric"):
        _clamp_lead_and_step(0.0, 0.0, 0.0, 0.1, False)
    with pytest.raises(LeaderTeleopError, match="j_min must be numeric"):
        _clamp_lead_and_step(0.0, 0.0, 0.0, 0.1, 0.1, j_min=True)
    with pytest.raises(LeaderTeleopError, match="j_max must be numeric"):
        _clamp_lead_and_step(0.0, 0.0, 0.0, 0.1, 0.1, j_max=False)

    # Valid string and int conversions return float
    res = _clamp_lead_and_step("0.05", "0.0", 0, "0.1", "0.1", j_min="-0.5", j_max="0.5")
    assert isinstance(res, float)
    assert res == pytest.approx(0.05)


def test_measured_ref_numpy_arrays_and_commanded():
    import numpy as np

    from rebot_companion.leader_teleop import _measured_ref

    obs = MagicMock()
    # 1. NumPy array in positions does not trigger ambiguous boolean evaluation
    obs.positions = np.zeros(6)
    obs.commanded_positions = np.ones(6)
    assert _measured_ref(obs) == [0.0] * 6

    # 2. When positions is None, prefers commanded_positions
    obs.positions = None
    assert _measured_ref(obs) == [1.0] * 6

    # 3. When both are None or empty
    obs.positions = None
    obs.commanded_positions = []
    assert _measured_ref(obs) == []
    obs.commanded_positions = None
    assert _measured_ref(obs) == []


def test_measured_ref_none_commanded_positions_and_telemetry_validation():
    from types import SimpleNamespace

    from rebot_companion.leader_teleop import LeaderError, _measured_ref, _validate_telemetry_ref

    obs_none = SimpleNamespace(positions=None, commanded_positions=None)
    assert _measured_ref(obs_none) == []
    with pytest.raises(LeaderError, match="follower reference positions must have length 6"):
        _validate_telemetry_ref(_measured_ref(obs_none))

    obs_commanded = SimpleNamespace(positions=[], commanded_positions=[0.1] * 6)
    assert _measured_ref(obs_commanded) == [0.1] * 6
    assert _validate_telemetry_ref(_measured_ref(obs_commanded)) == [0.1] * 6


def test_leader_teleop_disjoint_intervals_fail_closed():
    from rebot_companion.leader_teleop import (
        LeaderCalibration,
        LeaderTeleopBridge,
        LeaderTeleopError,
        _clamp_lead_and_step,
    )

    # 1. Direct _clamp_lead_and_step: immediately fails closed on disjoint intervals
    # prev = 0.0, max_step = 0.05 -> step window [-0.05, 0.05]
    # ref = 0.28, max_lead = 0.15 -> lead window [0.13, 0.43]
    # Intervals are disjoint -> raises LeaderTeleopError immediately!
    with pytest.raises(LeaderTeleopError, match="disjoint lead, step, or joint-limit intervals"):
        _clamp_lead_and_step(
            0.0, prev_val=0.0, ref_val=0.28, max_step=0.05, max_lead=0.15, j_min=-2.0, j_max=2.0, joint_index=0
        )

    # When intervals intersect, output strictly satisfies:
    # |out - prev| <= max_step, |out - ref| <= max_lead, and j_min <= out <= j_max
    for val in (-1.0, 0.0, 0.05, 0.10, 0.20, 1.0):
        out = _clamp_lead_and_step(
            val, prev_val=0.05, ref_val=0.10, max_step=0.05, max_lead=0.15, j_min=-1.0, j_max=1.0, joint_index=0
        )
        assert abs(out - 0.05) <= 0.05 + 1e-9
        assert abs(out - 0.10) <= 0.15 + 1e-9
        assert -1.0 <= out <= 1.0

    # 2. LeaderTeleopBridge.run(): when disjoint interval occurs during streaming:
    # fails closed immediately, calls session.unload once, bridge.close does not double-park.
    mock_bus = MagicMock()
    mock_session = MagicMock()
    mock_session.client = MagicMock()
    mock_schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -2.0,
                    "max_position": 2.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
            "gripper_policy": {"closed_rad": 0.0, "open_rad": 1.5},
            "servo_max_lead_rad": 0.15,
        }
    )
    calib = LeaderCalibration()
    bridge = LeaderTeleopBridge(mock_bus, mock_session, mock_schema, calib=calib, follower="mock", fps=50)

    bridge.align_and_ramp = MagicMock()
    bridge._activated = True
    bridge._last_servo_cmd = [0.0] * 6

    # Observation where follower reference moved far away (disjoint from step)
    obs_disjoint = MagicMock()
    obs_disjoint.is_stopped = False
    obs_disjoint.safety_state = "Armed"
    obs_disjoint.is_torqued = True
    obs_disjoint.is_operational = True
    obs_disjoint.fault = None
    obs_disjoint.collision = None
    obs_disjoint.motion_limit = None
    obs_disjoint.positions = [0.50, 0.0, 0.0, 0.0, 0.0, 0.5]
    obs_disjoint.commanded_positions = [0.50, 0.0, 0.0, 0.0, 0.0, 0.5]
    mock_session.latest_observation.return_value = obs_disjoint
    bridge.read_leader_target = MagicMock(return_value=[0.0] * 6)

    bridge.run()

    # Teleop failed closed
    assert bridge._error is not None
    assert isinstance(bridge._error, LeaderTeleopError)
    assert "disjoint" in str(bridge._error)

    # Session.unload was called once for fail-closed park
    assert mock_session.unload.call_count == 1
    assert bridge._parked is True

    # Closing bridge does not park again
    bridge.close()
    assert mock_session.unload.call_count == 1

    # Verify no frame was emitted with joint limits or step violations
    for call in mock_session.servo.call_args_list:
        frame = call[0][0]
        for j, val in enumerate(frame):
            if j < 5:
                assert abs(val - 0.0) <= 0.15 + 1e-9


def test_validate_telemetry_ref_rejects_bool_and_warns_on_commanded_fallback(caplog):
    import logging

    from rebot_companion.leader_teleop import LeaderError, _measured_ref, _validate_telemetry_ref

    # Reject bool in telemetry ref
    with pytest.raises(LeaderError, match="follower reference position\\[0\\] must be numeric, got True"):
        _validate_telemetry_ref([True, 0.0, 0.0, 0.0, 0.0, 0.0])

    with pytest.raises(LeaderError, match="follower reference position\\[3\\] must be numeric, got False"):
        _validate_telemetry_ref([0.0, 0.0, 0.0, False, 0.0, 0.0])

    # Fallback to commanded_positions logs warning
    obs = MagicMock()
    obs.positions = []
    obs.commanded_positions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    with caplog.at_level(logging.WARNING):
        res = _measured_ref(obs)
        assert res == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        assert "obs.positions missing; falling back to commanded_positions" in caplog.text


def test_align_and_ramp_rejects_nan_before_torque_enabled():
    from rebot_companion.leader_teleop import LeaderCalibration, LeaderError, LeaderTeleopBridge

    mock_bus = MagicMock()
    mock_session = MagicMock()
    mock_session.client = MagicMock()
    mock_schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -2.0,
                    "max_position": 2.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
            "gripper_policy": {"closed_rad": 0.0, "open_rad": 1.5},
            "servo_max_lead_rad": 0.15,
        }
    )
    calib = LeaderCalibration()
    bridge = LeaderTeleopBridge(mock_bus, mock_session, mock_schema, calib=calib, follower="mock")

    # Initial observation has NaN position and is NOT torqued
    bad_obs = MagicMock()
    bad_obs.is_stopped = False
    bad_obs.safety_state = "Armed"
    bad_obs.is_torqued = False
    bad_obs.is_operational = False
    bad_obs.fault = None
    bad_obs.collision = None
    bad_obs.motion_limit = None
    bad_obs.positions = [float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0]
    mock_session.wait_for_observation.return_value = bad_obs

    with pytest.raises(LeaderError, match="follower reference position\\[0\\] must be finite"):
        bridge.align_and_ramp()

    # Crucial: session.torque(True) must NOT have been called!
    mock_session.torque.assert_not_called()


def test_arm_session_move_to_validations():
    mock_client = MagicMock()
    session = ArmSession(mock_client, "http://localhost:8765/ws")

    # None target_positions
    with pytest.raises(ValueError, match="target_positions cannot be None"):
        session.move_to(None)

    # Non-iterable
    with pytest.raises(ValueError, match="target_positions must be an iterable"):
        session.move_to(12345)

    # Empty iterable
    with pytest.raises(ValueError, match="target_positions cannot be empty"):
        session.move_to([])

    # Boolean element rejected
    with pytest.raises(ValueError, match="target_positions\\[0\\] must be numeric, got True"):
        session.move_to([True, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Non-numeric element rejected
    with pytest.raises(ValueError, match="target_positions\\[1\\] must be numeric, got 'abc'"):
        session.move_to([0.0, "abc", 0.0, 0.0, 0.0, 0.0])

    # Non-finite element rejected
    with pytest.raises(ValueError, match="target_positions\\[2\\] must be finite"):
        session.move_to([0.0, 0.0, float("nan"), 0.0, 0.0, 0.0])

    # Schema DOF mismatch when schema is set
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -2.0,
                    "max_position": 2.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
        }
    )
    session.set_schema(schema)
    with pytest.raises(ValueError, match="target_positions length \\(2\\) does not match schema DOF \\(6\\)"):
        session.move_to([0.0, 0.0])

    # Schema-less session does not require 6 DOF
    session_no_schema = ArmSession(mock_client, "http://localhost:8765/ws")
    session_no_schema.command = MagicMock(return_value={"type": "command_ack"})
    # wait=False returns None immediately without waiting
    res = session_no_schema.move_to([0.1, 0.2], wait=False)
    assert res is None
    session_no_schema.command.assert_called_once_with("/api/v1/motion/jog", {"target_positions": [0.1, 0.2]})


def test_units_load_lerobot_norm_bounds_null_fallback(tmp_path):
    calib_json = tmp_path / "calib_nulls.json"
    content = {
        "shoulder_pan": {"range_min": 100, "range_max": 3900, "zero_step": None, "center": 2048},
        "shoulder_lift": {"range_min": 200, "range_max": 3800, "zero_step": None, "center": 2048},
        "elbow_flex": {"range_min": 300, "range_max": 3700, "zero_step": None, "center": 2048},
        "wrist_flex": {"range_min": 400, "range_max": 3600, "zero_step": None, "center": 2048},
        "wrist_roll": {"range_min": 500, "range_max": 3500, "zero_step": None, "center": 2048},
        "gripper": {
            "range_min": 100,
            "range_max": 3900,
            "zero_step": None,
            "center": 2048,
            "closed_tick": None,
            "closed": 1500,
            "open_tick": None,
            "open": 2500,
        },
    }
    calib_json.write_text(json.dumps(content), encoding="utf-8")

    limits, closed_rad, open_rad = units.load_lerobot_norm_bounds(calib_json)
    assert len(limits) == 6
    assert closed_rad is not None
    assert open_rad is not None
    assert math.isfinite(closed_rad)
    assert math.isfinite(open_rad)
    expected_closed = (1500 - 2048) * (2 * math.pi / 4096)
    expected_open = (2500 - 2048) * (2 * math.pi / 4096)
    assert closed_rad == pytest.approx(expected_closed, rel=1e-5)
    assert open_rad == pytest.approx(expected_open, rel=1e-5)
    assert limits[5][0] == closed_rad
    assert limits[5][1] == open_rad
    assert limits[0][0] == pytest.approx((100 - 2048) * (2 * math.pi / 4096), rel=1e-5)
    assert limits[0][1] == pytest.approx((3900 - 2048) * (2 * math.pi / 4096), rel=1e-5)


def test_policy_runner_init_unit_override_with_deg_policy_and_calib(tmp_path):
    from rebot_companion.policy_runner import PolicyRunner, RunnerError, SinePolicy

    mock_client = MagicMock()
    calib_file = tmp_path / "calib.json"
    calib_file.write_text("{}", encoding="utf-8")

    mock_policy_deg = MagicMock()
    mock_policy_deg.fps = 10
    mock_policy_deg.image_key = None
    mock_policy_deg.name = "deg_policy"
    mock_policy_deg.info = {"unit_mode": "deg"}

    # When explicit action_units="so101_norm" and state_units="rad", preview does NOT resolve to "deg",
    # so __init__ succeeds without spuriously raising RunnerError!
    runner = PolicyRunner(
        mock_client,
        mock_policy_deg,
        lerobot_calib=calib_file,
        action_units="so101_norm",
        state_units="rad",
    )
    assert runner.action_units_requested == "so101_norm"
    assert runner.state_units_requested == "rad"

    # Strengthened unit validation (Opus L8):
    # Sine policy previews as ("rad", "rad") consistently with run(), so lerobot_calib succeeds without deg conflict
    sine_pol = SinePolicy("joint1", 0.05, 4.0)
    runner_sine = PolicyRunner(mock_client, sine_pol, lerobot_calib=calib_file)
    assert runner_sine.policy.name.startswith("sine:")

    # Invalid unit_mode wraps ValueError into RunnerError
    with pytest.raises(RunnerError, match="unsupported unit mode"):
        PolicyRunner(mock_client, mock_policy_deg, action_units="invalid_mode")

    # But when action_units="auto" with metadata unit_mode="deg", preview resolves to "deg",
    # so __init__ DOES raise RunnerError!
    with pytest.raises(RunnerError, match="incompatible with 'deg' unit mode"):
        PolicyRunner(
            mock_client,
            mock_policy_deg,
            lerobot_calib=calib_file,
            action_units="auto",
            state_units="auto",
        )


def test_arm_status_older_armd_omitting_gripper_fields():
    # Older armd omitting gripper.rad / gripper.fraction sets obs.gripper = None without raising
    d = {
        "timestamp": 1.0,
        "positions": [0.0] * 6,
        "safety_state": "Armed",
        "gripper": {"joint": 5},
    }
    obs = ArmStatus.from_dict(d)
    assert obs.gripper is None

    d_empty = {
        "timestamp": 1.0,
        "positions": [0.0] * 6,
        "safety_state": "Armed",
        "gripper": {},
    }
    obs_empty = ArmStatus.from_dict(d_empty)
    assert obs_empty.gripper is None


def test_vec_rejects_non_iterable_and_bool():
    from rebot.client import _vec

    with pytest.raises(ValueError, match="pos must be an iterable"):
        _vec(5, 3, "pos")
    with pytest.raises(ValueError, match="pos\\[0\\] must be numeric, got True"):
        _vec([True, 0, 0], 3, "pos")
    with pytest.raises(ValueError, match="pos\\[1\\] must be numeric, got False"):
        _vec([0.0, False, 0.0], 3, "pos")


def test_leader_teleop_run_align_torque_fail_triggers_unload_once():
    from rebot_companion.leader_teleop import LeaderTeleopBridge

    bus = MagicMock()
    session = MagicMock()
    session.client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
        }
    )
    bridge = LeaderTeleopBridge(bus, session, schema, fps=50, follower="mock", park_on_exit=True)

    obs = MagicMock()
    obs.is_stopped = False
    obs.safety_state = "Idle"
    obs.is_torqued = False
    obs.is_operational = False
    obs.positions = [0.0] * 6
    obs.commanded_positions = [0.0] * 6
    obs.fault = None
    obs.collision = None
    obs.motion_limit = None
    session.wait_for_observation.return_value = obs
    session.latest_observation.return_value = obs
    bridge.read_leader_target = MagicMock(return_value=[0.0] * 6)

    # When enable(True) / torque(True) fails mid-ramp
    session.torque.side_effect = RuntimeError("follower torque enable failed mid-ramp")

    bridge.run()

    assert bridge._error is not None
    assert bridge._parked is True
    session.unload.assert_called_once_with(wait=True, timeout=15.0)

    # Calling close() must not double-park
    bridge.close()
    assert session.unload.call_count == 1


def test_units_homing_offset_warning_when_unverified(tmp_path: Path, caplog):
    import logging

    calib_json = tmp_path / "calib_unverified.json"
    calib_data = {
        "shoulder_pan": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "shoulder_lift": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "elbow_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "wrist_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "wrist_roll": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "gripper": {"range_min": 1500, "range_max": 2500, "homing_offset": 200},
    }
    calib_json.write_text(json.dumps(calib_data), encoding="utf-8")
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
        }
    )
    with caplog.at_level(logging.WARNING):
        units.load_lerobot_norm_bounds(calib_json, schema=schema)
    assert "homing_offset in calibration JSON cannot be cross-verified" in caplog.text


def test_arm_session_servo_non_finite_ref_telemetry_jump_protection():
    import threading

    from rebot.errors import ServoJumpError

    mock_client = MagicMock()
    s = ArmSession(mock_client)
    s._state = threading.Condition()
    s._servo_error = None
    s._last_servo = None
    s._schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -2.0,
                    "max_position": 2.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
        }
    )
    s._gripper_joint = 5
    s._check_lease = MagicMock(return_value=1)
    s._send = MagicMock()
    s._epoch = 1
    s.client_id = "test"

    # 1. Target length does not match schema DOF
    with pytest.raises(ValueError, match="does not match schema DOF"):
        s.servo([0.0] * 5)

    # 2. Non-finite telemetry reference does NOT bypass ServoJumpError
    mock_obs = MagicMock()
    mock_obs.positions = [0.0, float("nan"), 0.0, 0.0, 0.0, 0.0]
    s.latest_observation = MagicMock(return_value=mock_obs)

    with pytest.raises(ServoJumpError, match="is not finite"):
        s.servo([0.0] * 6)


def test_arm_move_to_schema_fallback_and_move_pose_schema_fetch_cooldown():
    from rebot.arm import Arm
    from rebot.client import ArmSession, UnsupportedError

    # 1. Arm.move_to capability check fallback via session._schema
    mock_session = MagicMock()
    mock_session.is_open = True
    mock_session._schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "capabilities": {"auto_yaw": True},
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -2.0,
                    "max_position": 2.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
        }
    )
    mock_session.move_pose.return_value = MagicMock(ok=True)
    mock_arm = Arm.__new__(Arm)
    mock_arm.session = mock_session
    mock_arm.schema = None  # schema on Arm is None, should fall back to session._schema
    mock_arm._motion = lambda fn, label, to=None: fn()
    res = mock_arm.move_to([0.2, 0.0, 0.1], auto_yaw=True)
    assert res.ok
    mock_session.move_pose.assert_called_once()
    assert mock_session.move_pose.call_args[1].get("auto_yaw") is True

    # When fallback session._schema lacks auto_yaw, auto_yaw=True raises UnsupportedError
    mock_session._schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "capabilities": {"auto_yaw": False},
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -2.0,
                    "max_position": 2.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
        }
    )
    with pytest.raises(UnsupportedError, match="does not advertise auto_yaw capability"):
        mock_arm.move_to([0.2, 0.0, 0.1], auto_yaw=True)

    # 2. ArmSession.move_pose with _schema=None triggers schema() obeying cooldown
    session = ArmSession.__new__(ArmSession)
    session._action = MagicMock()
    session._schema = None
    session._last_schema_attempt = None

    def fake_schema(timeout=1.0):
        session._schema = ObservationSchema.from_dict(
            {
                "dof": 6,
                "arm_dof": 5,
                "gripper_joint": 5,
                "capabilities": {"auto_yaw": True},
                "limits": [
                    {
                        "name": f"j{i}",
                        "min_position": -2.0,
                        "max_position": 2.0,
                        "max_velocity": 1.0,
                        "max_acceleration": 1.0,
                    }
                    for i in range(6)
                ],
            }
        )
        session._last_schema_attempt = time.monotonic()
        return session._schema

    session.schema = MagicMock(side_effect=fake_schema)

    session.move_pose([0.2, 0.0, 0.1], auto_yaw=True)
    assert session.schema.call_count == 1
    assert session._schema is not None

    # Calling again immediately obeys cooldown
    session._schema = None
    session.move_pose([0.2, 0.0, 0.1], auto_yaw=False)
    assert session.schema.call_count == 1


def test_arm_status_from_dict_malformed_debug_log(caplog, monkeypatch):
    import logging

    monkeypatch.setenv("REBOT_DEBUG", "1")
    with caplog.at_level(logging.DEBUG, logger="rebot"):
        status_bad_tcp = ArmStatus.from_dict({"tcp": {"position": "invalid"}})
        assert status_bad_tcp.tcp is None
        assert "ignoring malformed tcp payload" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="rebot"):
        status_bad_grip = ArmStatus.from_dict({"gripper": {"joint": "not_an_int"}})
        assert status_bad_grip.gripper is None
        assert "ignoring malformed gripper payload" in caplog.text


def test_units_homing_applied_in_hw_warning_and_gripper_center_branches(tmp_path: Path, caplog):
    import json
    import logging

    from rebot_companion import units

    joint_names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
    calib_data = {name: {"range_min": 1024, "range_max": 3072, "homing_offset": 0} for name in joint_names}
    calib_data["gripper"] = {"range_min": 1500, "range_max": 2500, "homing_offset": 0}
    calib_file = tmp_path / "calib_homing.json"
    calib_file.write_text(json.dumps(calib_data), encoding="utf-8")

    mock_schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -2.0,
                    "max_position": 2.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
            "feetech_joints": [
                {"zero_step": 2048, "homing_applied_in_hw": True, "homing_offset_steps": 100} for _ in range(6)
            ],
        }
    )

    with caplog.at_level(logging.WARNING):
        limits, closed, open_ = units.load_lerobot_norm_bounds(calib_file, schema=mock_schema)
    assert "homing_applied_in_hw=True means EEPROM homing_offset cannot be cross-verified" in caplog.text

    # Test gripper center and zero_step branches
    calib_zero_step = {name: {"range_min": 1024, "range_max": 3072, "center": 2048} for name in joint_names}
    calib_zero_step["gripper"] = {"range_min": 1500, "range_max": 2500, "zero_step": 2048}
    calib_file_zs = tmp_path / "calib_zs.json"
    calib_file_zs.write_text(json.dumps(calib_zero_step), encoding="utf-8")
    limits_zs, _, _ = units.load_lerobot_norm_bounds(calib_file_zs, schema=mock_schema)
    assert len(limits_zs) == 6

    calib_center = dict(calib_zero_step)
    calib_center["gripper"] = {"range_min": 1500, "range_max": 2500, "center": 2048}
    calib_file_c = tmp_path / "calib_c.json"
    calib_file_c.write_text(json.dumps(calib_center), encoding="utf-8")
    limits_c, _, _ = units.load_lerobot_norm_bounds(calib_file_c, schema=mock_schema)
    assert len(limits_c) == 6


def test_leader_teleop_rejects_nan_limits_before_torque():
    from rebot_companion.leader_teleop import LeaderError, LeaderTeleopBridge

    bus = MagicMock()
    session = MagicMock()
    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": float("nan"),
                    "max_position": 1.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
        }
    )
    with pytest.raises(LeaderError, match="must be finite"):
        LeaderTeleopBridge(bus, session, schema, follower="mock")
    session.torque.assert_not_called()


def test_units_load_lerobot_norm_bounds_strict_bool_string(tmp_path: Path):
    calib_json = tmp_path / "calib_str_bool.json"
    calib_data = {
        "shoulder_pan": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "shoulder_lift": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "elbow_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "wrist_flex": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "wrist_roll": {"range_min": 1024, "range_max": 3072, "homing_offset": 200},
        "gripper": {"range_min": 1500, "range_max": 2500, "homing_offset": 200},
    }
    calib_json.write_text(json.dumps(calib_data), encoding="utf-8")

    # When homing_applied_in_hw is string "false", strict_bool parses as False.
    # If armd schema has mismatching homing_offset_steps (e.g. 100 vs calib 200),
    # it must raise ValueError (if it had parsed "false" as True, it would have skipped verification!).
    schema_feetech = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.0,
                    "max_position": 3.0,
                    "max_velocity": 1.0,
                    "max_acceleration": 1.0,
                }
                for i in range(6)
            ],
            "feetech_joints": [
                {
                    "zero_step": 2048,
                    "homing_applied_in_hw": "false",
                    "homing_offset_steps": 100,
                    "drive_mode_invert": "false",
                }
                for _ in range(6)
            ],
        }
    )
    with pytest.raises(ValueError, match="homing_offset mismatch"):
        units.load_lerobot_norm_bounds(calib_json, schema=schema_feetech)


def test_leader_teleop_logs_structured_servo_violation(caplog):
    import logging

    from rebot.errors import ServoRejected

    schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    obs = ArmStatus.from_dict(
        {
            "positions": [0.0] * 6,
            "commanded_positions": [0.0] * 6,
            "safety_state": "Armed",
            "is_torqued": True,
            "feedback_valid": True,
            "epoch_id": 1,
        }
    )

    # 1. ServoRejected during align_and_ramp() logs structured violation details
    bus1 = MagicMock()
    session1 = MagicMock()
    session1.latest_observation.return_value = obs
    bridge1 = LeaderTeleopBridge(bus1, session1, schema, follower="mock", fps=50, park_on_exit=False)
    bridge1.align_and_ramp = MagicMock(
        side_effect=ServoRejected(
            {
                "type": "servo_reject",
                "code": "WORKSPACE_VIOLATION",
                "message": "ramp violates floor",
                "constraint_id": "floor_z",
                "geometry_id": "end_origin",
                "violation_phase": "braking",
                "reason": "end_origin z < 0.0",
            }
        )
    )
    with caplog.at_level(logging.ERROR):
        bridge1.run()
    assert isinstance(bridge1._error, ServoRejected)
    assert "constraint_id=floor_z" in caplog.text
    assert "geometry_id=end_origin" in caplog.text
    assert "violation_phase=braking" in caplog.text
    assert "reason=end_origin z < 0.0" in caplog.text

    # 2. ServoRejected during streaming loop logs structured violation details
    caplog.clear()
    bus2 = MagicMock()
    session2 = MagicMock()
    session2.latest_observation.return_value = obs
    session2.servo.side_effect = ServoRejected(
        {
            "type": "servo_reject",
            "code": "WORKSPACE_VIOLATION",
            "message": "stream violates keepout",
            "constraint_id": "keepout:wall",
            "geometry_id": "capsule:elbow",
            "violation_phase": "servo_step",
            "reason": "elbow hit wall",
        }
    )
    bridge2 = LeaderTeleopBridge(bus2, session2, schema, follower="mock", fps=50, park_on_exit=False)
    bridge2.align_and_ramp = MagicMock()
    bridge2.read_leader_target = MagicMock(return_value=[0.0] * 6)
    with caplog.at_level(logging.ERROR):
        bridge2.run()
    assert isinstance(bridge2._error, ServoRejected)
    assert "constraint_id=keepout:wall" in caplog.text
    assert "geometry_id=capsule:elbow" in caplog.text
    assert "violation_phase=servo_step" in caplog.text
    assert "reason=elbow hit wall" in caplog.text


def test_leader_teleop_lease_client_id(monkeypatch):
    import os

    from rebot_companion import leader_teleop

    mock_client = MagicMock()
    mock_client.get_schema.return_value = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    monkeypatch.setattr(leader_teleop, "ArmdClient", lambda *a, **k: mock_client)
    monkeypatch.setattr(leader_teleop, "open_serial_transport", lambda *a, **k: MockLeaderTransport())
    monkeypatch.setattr(leader_teleop.FeetechSerialBus, "ping_ids", lambda self, ids, *a, **k: list(ids))
    seen = {}

    def session_cls(*a, **k):
        seen.update(k)
        s = MagicMock()
        s.open.side_effect = RuntimeError("stop here")
        return s

    monkeypatch.setattr(leader_teleop, "ArmSession", session_cls)
    try:
        leader_teleop.main(["--leader-port", "/dev/ttyUSB0", "--arm-host", "127.0.0.1"])
    except RuntimeError:
        pass
    assert seen["client_id"] == f"rebot-teleop-{os.getpid()}"
