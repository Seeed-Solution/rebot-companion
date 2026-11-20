"""Tests for OnnxPolicy normalization validation and PolicyRunner last_io_updates delivery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot.client import ObservationSchema
from rebot_companion.onnx_policy import (
    ONNX_POLICY_FORMAT,
    OnnxPolicyManifest,
    build_linear_onnx_bytes,
    canonical_robot_id,
    load_onnx_manifest,
    scaffold_onnx_policy,
    scaffold_pcb_visual_servo_policy,
    validate_execution_contract,
    validate_image_spec,
    validate_normalization_stats,
    validate_policy_dir,
)
from rebot_companion.policy_runner import OnnxPolicy, Policy, PolicyRunner, RunnerError


def _joint_names(n: int) -> list[str]:
    """Joint names for a scaffolded policy (policy.json requires them)."""
    return [f"joint_{i + 1}" for i in range(n)]



def test_validate_normalization_stats_paired():
    # Only state_mean provided -> raises ValueError
    with pytest.raises(ValueError, match="Both state_mean and state_std must be provided together"):
        validate_normalization_stats({"state_mean": [0.0] * 7}, state_dim=7, action_dim=7)

    # Only state_std provided -> raises ValueError
    with pytest.raises(ValueError, match="Both state_mean and state_std must be provided together"):
        validate_normalization_stats({"state_std": [1.0] * 7}, state_dim=7, action_dim=7)

    # Only action_mean provided -> raises ValueError
    with pytest.raises(ValueError, match="Both action_mean and action_std must be provided together"):
        validate_normalization_stats({"action_mean": [0.0] * 7}, state_dim=7, action_dim=7)

    # Only action_std provided -> raises ValueError
    with pytest.raises(ValueError, match="Both action_mean and action_std must be provided together"):
        validate_normalization_stats({"action_std": [1.0] * 7}, state_dim=7, action_dim=7)


def test_validate_normalization_stats_lengths():
    # state_mean wrong length
    with pytest.raises(ValueError, match="state_mean length .* does not match state_dim"):
        validate_normalization_stats(
            {"state_mean": [0.0] * 6, "state_std": [1.0] * 7},
            state_dim=7,
            action_dim=7,
        )

    # action_std wrong length
    with pytest.raises(ValueError, match="action_std length .* does not match action_dim"):
        validate_normalization_stats(
            {"action_mean": [0.0] * 7, "action_std": [1.0] * 8},
            state_dim=7,
            action_dim=7,
        )


def test_validate_normalization_stats_finite_and_positive():
    # NaN in state_mean
    with pytest.raises(ValueError, match="All state_mean values must be finite"):
        validate_normalization_stats(
            {"state_mean": [0.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0], "state_std": [1.0] * 7},
            state_dim=7,
            action_dim=7,
        )

    # Inf in action_mean
    with pytest.raises(ValueError, match="All action_mean values must be finite"):
        validate_normalization_stats(
            {"action_mean": [float("inf")] * 7, "action_std": [1.0] * 7},
            state_dim=7,
            action_dim=7,
        )

    # Zero in state_std
    with pytest.raises(ValueError, match="strictly positive"):
        validate_normalization_stats(
            {"state_mean": [0.0] * 7, "state_std": [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]},
            state_dim=7,
            action_dim=7,
        )

    # Negative in action_std
    with pytest.raises(ValueError, match="strictly positive"):
        validate_normalization_stats(
            {"action_mean": [0.0] * 7, "action_std": [1.0, 1.0, 1.0, 1.0, -0.5, 1.0, 1.0]},
            state_dim=7,
            action_dim=7,
        )


def test_onnx_policy_normalization_applied_and_shape_mismatch(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    pol_dir = scaffold_onnx_policy(
        tmp_path / "norm_pol",
        policy_id="norm_pol",
        action_dim=7,
        joint_names=_joint_names(7),
    )

    # Update policy.json to include normalization
    manifest_dict = json.loads((pol_dir / "policy.json").read_text(encoding="utf-8"))
    state_mean = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    state_std = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    action_mean = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    action_std = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    manifest_dict["normalization"] = {
        "state_mean": state_mean,
        "state_std": state_std,
        "action_mean": action_mean,
        "action_std": action_std,
    }
    (pol_dir / "policy.json").write_text(json.dumps(manifest_dict), encoding="utf-8")

    # Set model to identity: output = input @ I + 0
    w = np.eye(7, dtype=np.float32)
    b = np.zeros(7, dtype=np.float32)
    (pol_dir / "model.onnx").write_bytes(build_linear_onnx_bytes("observation.state", "action", w, b))

    pol = OnnxPolicy(pol_dir)

    raw_x = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], dtype=np.float32)
    # Normalized state: (raw_x - state_mean) / state_std = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    # Linear output: [1.0, ...]
    # Unnormalized action: norm_action * action_std + action_mean = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
    out = pol.select({"observation.state": raw_x}, step=0, t=0.0)
    assert out is not None
    expected = np.array([0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
    assert np.allclose(out, expected, atol=1e-5)

    # Observation state shape mismatch raises ValueError instead of silently skipping
    with pytest.raises(ValueError, match="does not match normalization state_mean shape"):
        pol.select({"observation.state": np.array([1.0, 2.0, 3.0], dtype=np.float32)}, step=1, t=0.03)


def test_manifest_validation_rejects_invalid_normalization(tmp_path: Path):
    pol_dir = scaffold_onnx_policy(
        tmp_path / "bad_norm",
        policy_id="bad_norm",
        action_dim=7,
        joint_names=_joint_names(7),
    )
    manifest_dict = json.loads((pol_dir / "policy.json").read_text(encoding="utf-8"))
    manifest_dict["normalization"] = {
        "state_mean": [0.0] * 7,
        "state_std": [0.0] * 7,  # not strictly > 0
    }
    (pol_dir / "policy.json").write_text(json.dumps(manifest_dict), encoding="utf-8")

    with pytest.raises(ValueError, match="strictly positive"):
        validate_policy_dir(pol_dir)

    with pytest.raises(ValueError, match="strictly positive"):
        OnnxPolicy(pol_dir)


class DummyPolicyWithIO(Policy):
    fps = 10
    image_key = None

    def __init__(self, io_sequence: list[dict[str, Any]]):
        self.io_sequence = io_sequence
        self.last_io_updates: dict[str, Any] = {}

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        if step >= len(self.io_sequence):
            return None
        self.last_io_updates = self.io_sequence[step]
        return np.zeros(7, dtype=np.float64)


class MockArmdClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8765", mode: str = "sim", status_code: int = 200):
        self.base_url = base_url
        self.mode = mode
        self.status_code = status_code
        self.recorded_requests: list[tuple[str, str, Any]] = []

    def request(self, method: str, path: str, json: Any = None, **kwargs: Any) -> Any:
        self.recorded_requests.append((method, path, json))
        status_code = self.status_code
        resp_data = {"mode": self.mode} if path == "/api/v1/sandbox/state" else {"status": "ok"}

        class MockResp:
            def __init__(self, sc: int, data: dict):
                self.status_code = sc
                self.data = data

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}")

            def json(self):
                return self.data

        return MockResp(status_code, resp_data)


def test_policy_runner_delivers_and_deduplicates_io_updates():
    mock_client = MockArmdClient()
    delivered_to_sender: list[dict[str, Any]] = []

    def test_sender(updates: dict[str, Any]):
        delivered_to_sender.append(dict(updates))

    policy = DummyPolicyWithIO(
        [
            {"vacuum": True},  # step 0: send
            {"vacuum": True},  # step 1: duplicate, should be skipped
            {"vacuum": False, "gripper_force": 0.5},  # step 2: changes, should send both/changes
            {"vacuum": False, "gripper_force": 0.5},  # step 3: duplicate, should be skipped
        ]
    )

    runner = PolicyRunner(
        client=mock_client,
        policy=policy,
        fps=10,
        servo_hz=20.0,
        io_sender=test_sender,
    )

    # Call _send_io_update through each step
    runner._send_io_update({"vacuum": True})
    assert len(delivered_to_sender) == 1
    assert delivered_to_sender[-1] == {"vacuum": True}

    # Consecutive duplicate update is deduplicated
    runner._send_io_update({"vacuum": True})
    assert len(delivered_to_sender) == 1

    # Changed updates sent
    runner._send_io_update({"vacuum": False, "gripper_force": 0.5})
    assert len(delivered_to_sender) == 2
    assert delivered_to_sender[-1] == {"vacuum": False, "gripper_force": 0.5}

    # Another duplicate update is deduplicated
    runner._send_io_update({"vacuum": False, "gripper_force": 0.5})
    assert len(delivered_to_sender) == 2


def test_policy_runner_io_delivery_via_client_request():
    mock_client = MockArmdClient(mode="sim")
    policy = DummyPolicyWithIO([{"vacuum": True}])
    runner = PolicyRunner(
        client=mock_client,
        policy=policy,
        fps=10,
        servo_hz=20.0,
    )

    runner._send_io_update({"vacuum": True})
    assert any(
        method == "POST" and path == "/api/v1/sandbox/io" and body == {"updates": {"vacuum": True}}
        for method, path, body in mock_client.recorded_requests
    )
    assert runner._sandbox_io_enabled is True


def test_policy_runner_sandbox_io_disabled_on_mode_none():
    mock_client = MockArmdClient(mode="none")
    policy = DummyPolicyWithIO([{"vacuum": True}])
    runner = PolicyRunner(
        client=mock_client,
        policy=policy,
        fps=10,
        servo_hz=20.0,
    )

    runner._send_io_update({"vacuum": True})
    assert runner._sandbox_io_enabled is False
    assert not any(path == "/api/v1/sandbox/io" for _, path, _ in mock_client.recorded_requests)
    assert runner.result.reason != "io_delivery_failed"


def test_policy_runner_sandbox_io_disabled_on_404_or_error():
    mock_client = MockArmdClient(status_code=404)
    policy = DummyPolicyWithIO([{"vacuum": True}])
    runner = PolicyRunner(
        client=mock_client,
        policy=policy,
        fps=10,
        servo_hz=20.0,
    )

    runner._send_io_update({"vacuum": True})
    assert runner._sandbox_io_enabled is False
    assert not any(path == "/api/v1/sandbox/io" for _, path, _ in mock_client.recorded_requests)
    assert runner.result.reason != "io_delivery_failed"


def test_policy_runner_resets_boolean_io_on_stop():
    mock_client = MockArmdClient(mode="sim")
    delivered_to_sender: list[dict[str, Any]] = []

    policy = DummyPolicyWithIO([{"vacuum": True, "gripper_force": 0.8}])
    runner = PolicyRunner(
        client=mock_client,
        policy=policy,
        fps=10,
        servo_hz=20.0,
        io_sender=lambda u: delivered_to_sender.append(dict(u)),
    )

    runner._send_io_update({"vacuum": True, "gripper_force": 0.8})
    assert delivered_to_sender[-1] == {"vacuum": True, "gripper_force": 0.8}

    # Stop cleanup resets boolean IO channels to False
    runner._reset_io_channels()
    assert delivered_to_sender[-1] == {"vacuum": False}
    assert "gripper_force" not in delivered_to_sender[-1]


def test_policy_runner_io_delivery_failure_stops_cleanly():
    mock_client = MockArmdClient()

    def failing_sender(updates: dict[str, Any]):
        raise ConnectionResetError("Connection refused by armd")

    policy = DummyPolicyWithIO([{"vacuum": True}])
    runner = PolicyRunner(
        client=mock_client,
        policy=policy,
        fps=10,
        servo_hz=20.0,
        io_sender=failing_sender,
    )

    with pytest.raises(ConnectionResetError):
        runner._send_io_update({"vacuum": True})

    assert runner.result.reason == "io_delivery_failed"


def test_onnx_policy_nhwc_image_preprocessing(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    pol_dir = scaffold_onnx_policy(
        tmp_path / "nhwc_pol",
        policy_id="nhwc_pol",
        action_dim=7,
        include_image=True,
        image_layout="NHWC",
        joint_names=_joint_names(7),
    )

    manifest_dict = json.loads((pol_dir / "policy.json").read_text(encoding="utf-8"))
    manifest_dict["inputs"]["image"]["scale"] = 1.0 / 255.0
    manifest_dict["inputs"]["image"]["mean"] = [0.5, 0.5, 0.5]
    manifest_dict["inputs"]["image"]["std"] = [0.5, 0.5, 0.5]
    (pol_dir / "policy.json").write_text(json.dumps(manifest_dict), encoding="utf-8")

    pol = OnnxPolicy(pol_dir)
    assert pol._image_layout == "NHWC"
    assert pol.image_size == (224, 224)
    assert pol._image_channels == 3
    assert pol._image_mean is not None and pol._image_mean.shape == (1, 1, 1, 3)
    assert pol._image_std is not None and pol._image_std.shape == (1, 1, 1, 3)

    raw_x = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float32)
    img_hwc = np.full((224, 224, 3), 128, dtype=np.uint8)
    out = pol.select({"observation.state": raw_x, "observation.images.wrist": img_hwc}, step=0, t=0.0)
    assert out is not None
    assert np.allclose(out, raw_x, atol=1e-5)


def test_manifest_validation_rejects_invalid_image_spec():
    # Invalid layout
    with pytest.raises(ValueError, match="layout must be 'NCHW' or 'NHWC'"):
        validate_image_spec({"name": "img", "shape": [1, 3, 224, 224], "layout": "INVALID"})

    # Invalid scale: non-positive or non-finite
    with pytest.raises(ValueError, match="scale must be a finite positive number"):
        validate_image_spec({"name": "img", "shape": [1, 3, 224, 224], "scale": 0.0})
    with pytest.raises(ValueError, match="scale must be a finite positive number"):
        validate_image_spec({"name": "img", "shape": [1, 3, 224, 224], "scale": -1.0})
    with pytest.raises(ValueError, match="scale must be a finite positive number"):
        validate_image_spec({"name": "img", "shape": [1, 3, 224, 224], "scale": float("nan")})

    # Unpaired mean/std
    with pytest.raises(ValueError, match="Both image mean and std must be provided together"):
        validate_image_spec({"name": "img", "shape": [1, 3, 224, 224], "mean": [0.0, 0.0, 0.0]})
    with pytest.raises(ValueError, match="Both image mean and std must be provided together"):
        validate_image_spec({"name": "img", "shape": [1, 3, 224, 224], "std": [1.0, 1.0, 1.0]})

    # std <= 0 rejected
    with pytest.raises(ValueError, match="strictly positive"):
        validate_image_spec({"name": "img", "shape": [1, 3, 224, 224], "mean": [0.0, 0.0, 0.0], "std": [1.0, 0.0, 1.0]})
    with pytest.raises(ValueError, match="strictly positive"):
        validate_image_spec(
            {"name": "img", "shape": [1, 3, 224, 224], "mean": [0.0, 0.0, 0.0], "std": [1.0, -0.5, 1.0]}
        )

    # mean/std length mismatch with channels
    with pytest.raises(ValueError, match="match channel count"):
        validate_image_spec({"name": "img", "shape": [1, 3, 224, 224], "mean": [0.0, 0.0], "std": [1.0, 1.0]})

    # non-finite mean/std
    with pytest.raises(ValueError, match="finite"):
        validate_image_spec(
            {"name": "img", "shape": [1, 3, 224, 224], "mean": [0.0, float("nan"), 0.0], "std": [1.0, 1.0, 1.0]}
        )


def _base_manifest_dict(action_dim: int = 7, robot: str = "b601dm") -> dict[str, Any]:
    return {
        "format": ONNX_POLICY_FORMAT,
        "name": "test_pol",
        "robot": robot,
        "fps": 30,
        "action_dim": action_dim,
        "unit_mode": "rad",
        "action_space": "joint_positions",
        "model_file": "model.onnx",
        "inputs": {
            "state": {
                "name": "observation.state",
                "shape": [1, action_dim],
                "dtype": "float32",
            }
        },
        "outputs": {
            "action": {
                "name": "action",
                "shape": [1, action_dim],
                "dtype": "float32",
            }
        },
        "normalization": {},
    }


def _make_schema(
    *,
    dof: int = 7,
    profile_id: str | None = "rebot-b601dm",
    joint_names: list[str] | None = None,
) -> ObservationSchema:
    names = joint_names if joint_names is not None else [f"joint_{i + 1}" for i in range(dof)]
    return ObservationSchema.from_dict(
        {
            "dof": dof,
            "profile_id": profile_id,
            "joint_names": names,
            "limits": [
                {
                    "name": n,
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for n in names
            ],
        }
    )


def test_manifest_explicitness_and_joint_names_parsing():
    d = _base_manifest_dict()
    d.pop("action_space")
    d.pop("unit_mode")
    m = OnnxPolicyManifest.from_dict(d)
    assert m.action_space == "joint_positions"
    assert m.unit_mode == "rad"
    assert m.has_explicit_action_space is False
    assert m.has_explicit_unit_mode is False
    assert m.joint_names is None
    # Internal parser flags do not leak into to_dict()
    dumped = m.to_dict()
    assert "has_explicit_action_space" not in dumped
    assert "has_explicit_unit_mode" not in dumped
    assert "joint_names" not in dumped

    # Explicit fields + inputs.state.joint_names
    jn = [f"joint_{i + 1}" for i in range(7)]
    d_exp = _base_manifest_dict()
    d_exp["inputs"]["state"]["joint_names"] = jn
    m_exp = OnnxPolicyManifest.from_dict(d_exp)
    assert m_exp.has_explicit_action_space is True
    assert m_exp.has_explicit_unit_mode is True
    assert m_exp.joint_names == tuple(jn)
    assert m_exp.to_dict()["joint_names"] == jn

    # Top-level joint_names also supported
    d_top = _base_manifest_dict()
    d_top["joint_names"] = jn
    m_top = OnnxPolicyManifest.from_dict(d_top)
    assert m_top.joint_names == tuple(jn)

    # Conflicting top-level vs inputs.state joint_names rejected
    d_conflict = _base_manifest_dict()
    d_conflict["joint_names"] = jn
    d_conflict["inputs"]["state"]["joint_names"] = list(reversed(jn))
    with pytest.raises(ValueError, match="Conflicting joint_names"):
        OnnxPolicyManifest.from_dict(d_conflict)

    # Duplicate / empty / wrong-length joint_names rejected
    d_dup = _base_manifest_dict()
    d_dup["joint_names"] = ["joint_1"] * 7
    with pytest.raises(ValueError, match="duplicate"):
        OnnxPolicyManifest.from_dict(d_dup)

    d_short = _base_manifest_dict()
    d_short["joint_names"] = jn[:6]
    with pytest.raises(ValueError, match="does not match state_dim"):
        OnnxPolicyManifest.from_dict(d_short)


def test_cartesian_xy_target_upload_passes_but_consumer_rejects(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    pol_dir = scaffold_pcb_visual_servo_policy(tmp_path / "pcb_vs", policy_id="pcb_vs")
    # Playground upload / validate_policy_dir must keep working
    manifest = validate_policy_dir(pol_dir)
    assert manifest.action_space == "cartesian_xy_target"
    assert manifest.has_explicit_action_space is True

    # Joint-servo consumer OnnxPolicy must reject cartesian_xy_target
    with pytest.raises(RunnerError, match="cartesian_xy_target"):
        OnnxPolicy(pol_dir)

    # Even if a Policy wrapper exposes manifest with cartesian_xy_target, PolicyRunner rejects it
    class FakeCartesianPolicy(Policy):
        fps = 30
        action_dim = 7

        def __init__(self, m: OnnxPolicyManifest) -> None:
            self.manifest = m
            self.info = {"unit_mode": "rad", "fps": 30}

    mock_client = MockArmdClient()
    mock_client.get_safety_describe = lambda: {"device": {"follower": "mock"}}
    schema_dict = {
        "dof": 7,
        "profile_id": "rebot-b601dm",
        "joint_names": [f"joint_{i + 1}" for i in range(7)],
        "limits": [
            {
                "name": f"joint_{i + 1}",
                "min_position": -3.14,
                "max_position": 3.14,
                "max_velocity": 2.0,
                "max_acceleration": 5.0,
            }
            for i in range(7)
        ],
    }

    def req(method: str, path: str, json: Any = None, **kwargs: Any):
        class Resp:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self_inner):
                return schema_dict if path == "/api/v1/observation/schema" else {"mode": "sim"}

        return Resp()

    mock_client.request = req
    runner = PolicyRunner(mock_client, FakeCartesianPolicy(manifest))
    with pytest.raises(RunnerError, match="cartesian_xy_target"):
        runner._read_arm()


def test_robot_aliases_and_strict_execution_contract():
    for alias in ("b601dm", "b601-dm", "b601_dm", "rebot-dm", "rebot_b601dm", "rebot-b601dm"):
        assert canonical_robot_id(alias) == "b601dm"
    for alias in ("so-arm101", "so_arm101", "so101"):
        assert canonical_robot_id(alias) == "so-arm101"

    jn7 = [f"joint_{i + 1}" for i in range(7)]
    jn6 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

    # Strict mode passes with exact joint_names and matching alias
    d = _base_manifest_dict(action_dim=7, robot="b601dm")
    d["inputs"]["state"]["joint_names"] = jn7
    m = OnnxPolicyManifest.from_dict(d)
    for prof in ("b601dm", "rebot-dm", "rebot_b601dm", "rebot-b601dm"):
        validate_execution_contract(m, _make_schema(dof=7, profile_id=prof, joint_names=jn7), follower="rebot-dm")

    d6 = _base_manifest_dict(action_dim=6, robot="so-arm101")
    d6["inputs"]["state"]["joint_names"] = jn6
    m6 = OnnxPolicyManifest.from_dict(d6)
    for prof in ("so-arm101", "so_arm101", "so101"):
        validate_execution_contract(m6, _make_schema(dof=6, profile_id=prof, joint_names=jn6), follower="so-arm101")

    # Strict mode rejects missing explicit action_space
    d_no_as = _base_manifest_dict()
    d_no_as["joint_names"] = jn7
    d_no_as.pop("action_space")
    with pytest.raises(ValueError, match="action_space"):
        validate_execution_contract(
            OnnxPolicyManifest.from_dict(d_no_as),
            _make_schema(dof=7, profile_id="rebot-b601dm", joint_names=jn7),
            follower="rebot-dm",
        )

    # Strict mode rejects missing explicit unit_mode
    d_no_um = _base_manifest_dict()
    d_no_um["joint_names"] = jn7
    d_no_um.pop("unit_mode")
    with pytest.raises(ValueError, match="unit_mode"):
        validate_execution_contract(
            OnnxPolicyManifest.from_dict(d_no_um),
            _make_schema(dof=7, profile_id="rebot-b601dm", joint_names=jn7),
            follower="rebot-dm",
        )

    # Strict mode rejects missing joint_names
    d_no_jn = _base_manifest_dict()
    with pytest.raises(ValueError, match="joint_names"):
        validate_execution_contract(
            OnnxPolicyManifest.from_dict(d_no_jn),
            _make_schema(dof=7, profile_id="rebot-b601dm", joint_names=jn7),
            follower="rebot-dm",
        )

    # Strict mode rejects empty/missing schema.profile_id
    with pytest.raises(ValueError, match="profile_id"):
        validate_execution_contract(m, _make_schema(dof=7, profile_id=None, joint_names=jn7), follower="rebot-dm")

    # Swapped joint_names rejected in BOTH strict and sim/mock modes
    d_swap = _base_manifest_dict()
    d_swap["joint_names"] = [jn7[1], jn7[0], *jn7[2:]]
    m_swap = OnnxPolicyManifest.from_dict(d_swap)
    with pytest.raises(ValueError, match="joint_names"):
        validate_execution_contract(m_swap, _make_schema(dof=7, profile_id=None, joint_names=jn7), follower="mock")
    with pytest.raises(ValueError, match="joint_names"):
        validate_execution_contract(
            m_swap, _make_schema(dof=7, profile_id="rebot-b601dm", joint_names=jn7), follower="rebot-dm"
        )

    # Mismatched robot vs profile_id rejected even in sim/mock when profile_id is non-empty
    with pytest.raises(ValueError, match="does not match arm schema profile_id"):
        validate_execution_contract(m, _make_schema(dof=7, profile_id="rebot-b601rs", joint_names=jn7), follower="sim")

    # Legacy omitted fields are allowed ONLY on mock/sim (when strict is not forced)
    d_legacy = _base_manifest_dict()
    d_legacy.pop("action_space")
    d_legacy.pop("unit_mode")
    m_legacy = OnnxPolicyManifest.from_dict(d_legacy)
    validate_execution_contract(m_legacy, _make_schema(dof=7, profile_id=None, joint_names=jn7), follower="mock")
    validate_execution_contract(m_legacy, _make_schema(dof=7, profile_id=None, joint_names=jn7), follower="sim")
    with pytest.raises(ValueError, match="action_space"):
        validate_execution_contract(
            m_legacy, _make_schema(dof=7, profile_id="rebot-b601dm", joint_names=jn7), follower="sim", strict=True
        )


def test_onnx_policy_select_validates_full_outputs_before_io_mutation(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    pol_dir = scaffold_onnx_policy(tmp_path / "io_pol", policy_id="io_pol", action_dim=7, joint_names=_joint_names(7))

    # Construct OnnxPolicy with mocked session so we can inject exact outputs
    class FakeSession:
        def __init__(self, outs: list[np.ndarray]) -> None:
            self._outs = outs

        def run(self, names, feed):
            return self._outs

    pol = OnnxPolicy(pol_dir)
    pol._io_output_name = "io"
    pol._io_channels = [{"name": "vacuum", "kind": "bool"}, {"name": "pressure", "kind": "float"}]
    pol.last_io_updates = {"vacuum": False, "pressure": 0.0}

    obs = {"observation.state": np.zeros(7, dtype=np.float32)}

    # 1. Valid output updates last_io_updates and returns action
    pol.session = FakeSession([np.ones((1, 7), dtype=np.float32), np.array([[1.0, 0.75]], dtype=np.float32)])
    act = pol.select(obs, step=0, t=0.0)
    assert act is not None and np.allclose(act, np.ones(7))
    assert pol.last_io_updates == {"vacuum": True, "pressure": pytest.approx(0.75)}

    # 2. Non-finite action (NaN) rejects BEFORE mutating last_io_updates
    prev_io = dict(pol.last_io_updates)
    pol.session = FakeSession(
        [
            np.array([[0.0, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            np.array([[0.0, 0.1]], dtype=np.float32),
        ]
    )
    with pytest.raises(ValueError, match="non-finite"):
        pol.select(obs, step=1, t=0.03)
    assert pol.last_io_updates == prev_io

    # 3. Wrong action shape rejects BEFORE mutating last_io_updates (including multi-dim (2, 7))
    pol.session = FakeSession([np.zeros((1, 6), dtype=np.float32), np.array([[0.0, 0.1]], dtype=np.float32)])
    with pytest.raises(ValueError, match="Action output shape"):
        pol.select(obs, step=2, t=0.06)
    assert pol.last_io_updates == prev_io

    pol.session = FakeSession([np.zeros((2, 7), dtype=np.float32), np.array([[0.0, 0.1]], dtype=np.float32)])
    with pytest.raises(ValueError, match="Action output shape"):
        pol.select(obs, step=2, t=0.06)
    assert pol.last_io_updates == prev_io

    # 4. Non-finite IO tensor (NaN/Inf) rejects instead of evaluating (NaN > 0.5 -> False)
    pol.session = FakeSession(
        [np.zeros((1, 7), dtype=np.float32), np.array([[float("nan"), 0.5]], dtype=np.float32)]
    )
    with pytest.raises(ValueError, match="IO output contains non-finite"):
        pol.select(obs, step=3, t=0.09)
    assert pol.last_io_updates == prev_io

    pol.session = FakeSession(
        [np.zeros((1, 7), dtype=np.float32), np.array([[float("inf"), 0.5]], dtype=np.float32)]
    )
    with pytest.raises(ValueError, match="IO output contains non-finite"):
        pol.select(obs, step=4, t=0.12)
    assert pol.last_io_updates == prev_io

    # 5. Short OR extra IO tensor (!= len(io_channels)) rejects instead of silently truncating/dropping
    pol.session = FakeSession([np.zeros((1, 7), dtype=np.float32), np.array([[1.0]], dtype=np.float32)])
    with pytest.raises(ValueError, match="IO output shape"):
        pol.select(obs, step=5, t=0.15)
    assert pol.last_io_updates == prev_io

    pol.session = FakeSession([np.zeros((1, 7), dtype=np.float32), np.array([[1.0, 0.2, 0.9]], dtype=np.float32)])
    with pytest.raises(ValueError, match="IO output shape"):
        pol.select(obs, step=6, t=0.18)
    assert pol.last_io_updates == prev_io


def test_onnx_policy_rejects_2x3_action_for_6dof_and_missing_io_name(tmp_path: Path):
    pytest.importorskip("onnxruntime")

    # Manifest parsing rejects outputs.io object omitting non-empty 'name'
    d_bad_io = _base_manifest_dict(action_dim=6, robot="so-arm101")
    d_bad_io["outputs"]["io"] = {"channels": [{"name": "vacuum", "kind": "bool"}]}
    with pytest.raises(ValueError, match="outputs.io must have a non-empty 'name' string"):
        OnnxPolicyManifest.from_dict(d_bad_io)

    d_empty_io = _base_manifest_dict(action_dim=6, robot="so-arm101")
    d_empty_io["outputs"]["io"] = {"name": "   ", "channels": [{"name": "vacuum", "kind": "bool"}]}
    with pytest.raises(ValueError, match="outputs.io must have a non-empty 'name' string"):
        OnnxPolicyManifest.from_dict(d_empty_io)

    # (2, 3) output on a 6-DOF OnnxPolicy must be rejected BEFORE reshape(-1) could turn it into 6 values
    pol_dir = scaffold_onnx_policy(
        tmp_path / "pol_6dof",
        policy_id="pol_6dof",
        action_dim=6,
        robot="so-arm101",
        joint_names=_joint_names(6),
    )
    pol = OnnxPolicy(pol_dir)

    class FakeSession2x3:
        def run(self, names, feed):
            return [np.ones((2, 3), dtype=np.float32)]

    pol.session = FakeSession2x3()
    with pytest.raises(ValueError, match="Action output shape .* must be \\(6,\\) or \\(1, 6\\)"):
        pol.select({"observation.state": np.zeros(6, dtype=np.float32)}, step=0, t=0.0)


def test_manifest_roundtrip_preserves_omitted_fields_and_strict_cannot_be_disabled(tmp_path: Path):
    jn7 = [f"joint_{i + 1}" for i in range(7)]
    d = _base_manifest_dict(action_dim=7, robot="b601dm")
    d["joint_names"] = jn7
    d.pop("unit_mode")
    d.pop("action_space")

    m1 = OnnxPolicyManifest.from_dict(d)
    assert m1.has_explicit_unit_mode is False
    assert m1.has_explicit_action_space is False
    dumped = m1.to_dict()
    assert "unit_mode" not in dumped
    assert "action_space" not in dumped

    saved_path = m1.save(tmp_path / "policy.json")
    m2 = load_onnx_manifest(saved_path)
    assert m2.has_explicit_unit_mode is False
    assert m2.has_explicit_action_space is False

    # Even with strict=False, real or unknown follower unconditionally enforces strict contract
    schema = _make_schema(dof=7, profile_id="rebot-b601dm", joint_names=jn7)
    with pytest.raises(ValueError, match="action_space"):
        validate_execution_contract(m2, schema, follower="rebot-dm", strict=False)
    with pytest.raises(ValueError, match="action_space"):
        validate_execution_contract(m2, schema, follower=None, strict=False)

    # Adding explicit action_space only still rejects omitted unit_mode after save -> reload
    d["action_space"] = "joint_positions"
    m3 = OnnxPolicyManifest.from_dict(d)
    m3.save(tmp_path / "policy_um.json")
    m4 = load_onnx_manifest(tmp_path / "policy_um.json")
    assert m4.has_explicit_action_space is True
    assert m4.has_explicit_unit_mode is False
    with pytest.raises(ValueError, match="unit_mode"):
        validate_execution_contract(m4, schema, follower="rebot-dm", strict=False)


# ---- scaffold joint_names (armd rc12 refuses a policy.json without them) ---------------------------------


def test_scaffold_requires_joint_names_or_host(tmp_path):
    with pytest.raises(ValueError, match="joint_names is required"):
        scaffold_onnx_policy(tmp_path / "p0", policy_id="p0", action_dim=7)
    assert not (tmp_path / "p0").exists()  # nothing written
    with pytest.raises(ValueError, match="gives 6 joint names, but action_dim is 7"):
        scaffold_onnx_policy(tmp_path / "p1", policy_id="p1", action_dim=7, joint_names=[f"j{i}" for i in range(6)])
    with pytest.raises(ValueError, match="either joint_names or host"):
        scaffold_onnx_policy(tmp_path / "p2", policy_id="p2", joint_names=["a"] * 7, host="127.0.0.1")
    names = [f"j{i}" for i in range(7)]
    pol = scaffold_onnx_policy(tmp_path / "p3", policy_id="p3", joint_names=names)
    data = json.loads((pol / "policy.json").read_text(encoding="utf-8"))
    assert data["joint_names"] == names
    assert OnnxPolicyManifest.from_dict(data).joint_names == tuple(names)


def test_scaffold_reads_joint_names_from_armd(tmp_path, armd):
    names = list(armd.client.get_schema().joint_names)
    assert len(names) == 7
    pol = scaffold_onnx_policy(tmp_path / "p", policy_id="p", action_dim=7, host=armd.url, transport=armd.transport)
    assert json.loads((pol / "policy.json").read_text(encoding="utf-8"))["joint_names"] == names
    with pytest.raises(ValueError, match=r"armd at .* gives 7 joint names, but action_dim is 6"):
        scaffold_onnx_policy(tmp_path / "q", policy_id="q", action_dim=6, host=armd.url, transport=armd.transport)


def test_scene_cli_init_policy_joint_names(tmp_path, armd, monkeypatch, capsys):
    import rebot.client as rc
    from rebot_companion.scenes.cli import main as scene_cli_main

    assert scene_cli_main(["init", str(tmp_path / "none"), "--kind", "policy"]) == 1
    captured = capsys.readouterr()
    assert "--host" in captured.err + captured.out and "--joint-names" in captured.err + captured.out
    assert not (tmp_path / "none").exists()

    real = rc.ArmdClient
    monkeypatch.setattr(rc, "ArmdClient", lambda url, **kw: real(url, transport=armd.transport, **kw))
    assert scene_cli_main(["init", str(tmp_path / "h"), "--kind", "policy", "--host", armd.url]) == 0
    data = json.loads((tmp_path / "h" / "policy.json").read_text(encoding="utf-8"))
    assert data["joint_names"] == list(armd.client.get_schema().joint_names) and data["action_dim"] == 7

    six = "a,b,c,d,e,g"
    assert scene_cli_main(["init", str(tmp_path / "s"), "--kind", "policy", "--joint-names", six]) == 0
    data = json.loads((tmp_path / "s" / "policy.json").read_text(encoding="utf-8"))
    assert data["joint_names"] == six.split(",") and data["action_dim"] == 6 and data["robot"] == "so-arm101"
