"""Unit tests for public-SDK servo_id preflight, runner abort safety, and CLI."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from rebot_companion.servo_id import PreflightError, ServoIdConfig, run_preflight, run_servo_id
from rebot_companion.servo_id.cli import main as cli_main
from tests.test_servo_id_fit import simulate_episode


@dataclass
class _Action:
    id: int
    state: str = "done"
    code: str | None = None
    message: str | None = None


@dataclass
class _Obs:
    positions: list[float]
    velocities: list[float]
    commanded_positions: list[float]
    feedback_valid: bool = True
    feedback_age_ms: list[float] = field(default_factory=lambda: [5.0] * 7)
    is_stopped: bool = False
    is_torqued: bool = True
    safety_state: str = "ready"
    collision: dict[str, Any] = field(default_factory=lambda: {"active": False})
    gravity_compensated: bool = False
    disable_pending: bool = False
    action: _Action | None = None
    previous_action: _Action | None = None


class _Resp:
    def __init__(self, status: int, data: Any) -> None:
        self.status = status
        self.ok = 200 <= status < 300
        self._data = data

    def json(self) -> Any:
        if isinstance(self._data, Exception):
            raise self._data
        return self._data


class _Schema:
    def __init__(
        self,
        *,
        profile_id: str = "rebot_b601dm",
        dof: int = 7,
        gripper_joint: int | None = 6,
        teach_episodes: bool = True,
        collision_guard_cap: bool = True,
        damiao: bool = True,
        feetech: bool = False,
    ) -> None:
        self.profile_id = profile_id
        self.dof = dof
        self.gripper_joint = gripper_joint
        self.joint_names = [f"joint_{i + 1}" for i in range(dof)]
        self.feetech_joints = [0, 1, 2, 3, 4] if feetech else []
        self.servo_max_lead_rad = 0.35
        self.capabilities = {
            "damiao_ranges": damiao,
            "collision_guard": collision_guard_cap,
            "teach": {"version": 1, "episodes": teach_episodes},
        }
        self._teach_ep = teach_episodes

    def has_teach(self, name: str) -> bool:
        return self._teach_ep if name == "episodes" else False


class _RecCtx:
    def __init__(self, arm: _FakeArm, episode_id: str = "ep-1") -> None:
        self._arm = arm
        self.episode_id: str | None = None
        self._next_id = episode_id

    def __enter__(self) -> _RecCtx:
        self._arm.record_started += 1
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc_type is None:
            self.episode_id = self._next_id
            self._arm.record_saved += 1
        else:
            self._arm.record_discarded += 1
        return False


class _FakeSession:
    def __init__(self, arm: _FakeArm) -> None:
        self._arm = arm

    def latest_observation(self) -> _Obs:
        return self._arm.obs

    def wait_for_observation(self, timeout: float = 2.0) -> _Obs:
        if self._arm.obs_hook is not None:
            self._arm.obs_hook(self._arm)
        return self._arm.obs

    def command(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        self._arm.commands.append((path, body))
        self._arm.action_seq += 1
        aid = self._arm.action_seq
        tgt = body.get("target_positions")
        if isinstance(tgt, list) and len(tgt) == len(self._arm.obs.positions):
            self._arm.obs.positions = list(tgt)
            self._arm.obs.commanded_positions = list(tgt)
        if self._arm.jog_hook is not None:
            self._arm.jog_hook(self._arm, body)
        self._arm.obs.action = _Action(id=aid, state="done")
        return {"action_id": aid, "expected_duration_s": 0.2}


class _FakeClient:
    def __init__(self, arm: _FakeArm) -> None:
        self._arm = arm
        self.auth = type("Auth", (), {"has_pin": False})()

    def request(self, method: str, path: str) -> _Resp:
        if path == "/api/v1/observation/schema":
            return _Resp(200, self._arm.raw_schema)
        if path == "/api/v1/kinematics/model":
            if self._arm.kin_status in (404, 405, 501):
                return _Resp(self._arm.kin_status, {"error": "not found"})
            return _Resp(self._arm.kin_status, self._arm.kin_payload)
        raise AssertionError(f"unexpected request {method} {path}")

    def get_episode_data(self, episode_id: str, schema: Any = None) -> bytes:
        return self._arm.episode_bytes


class _FakeArm:
    def __init__(
        self,
        *,
        follower: str = "mock",
        physical_estop: bool = False,
        gripper_pos: float = 0.8,
        guard_enabled: bool = True,
        kin_status: int = 200,
        auth_enforced: bool = False,
        auth_role: str = "viewer",
        teach_episodes: bool = True,
    ) -> None:
        self.schema = _Schema(teach_episodes=teach_episodes)
        self.client = _FakeClient(self)
        self.session = _FakeSession(self)
        self.park_on_exit = False
        self.enabled_calls = 0
        self.stop_calls = 0
        self.unlock_calls = 0
        self.record_started = 0
        self.record_saved = 0
        self.record_discarded = 0
        self.commands: list[tuple[str, dict[str, Any]]] = []
        self.action_seq = 0
        self.obs_hook: Any = None
        self.jog_hook: Any = None
        self._guard_enabled = guard_enabled
        self._auth_enforced = auth_enforced
        self._auth_role = auth_role
        self._datasets = [{"name": "calib"}]
        self.kin_status = kin_status
        rest = [0.0, -0.2, 0.2, 0.0, 0.0, 0.0, gripper_pos]
        self.obs = _Obs(positions=list(rest), velocities=[0.0] * 7, commanded_positions=list(rest))
        self.raw_schema: dict[str, Any] = {
            "control_hz": 50,
            "resting_pose": {"positions": rest, "feedback_max_age_ms": 200, "max_velocity": 0.05},
            "gripper_policy": {"closed_rad": 0.0, "open_rad": 0.8, "holding_gap_rad": 0.1},
            "limits": [{"min_position": -1.5, "max_position": 1.5} for _ in range(7)],
            "ui": {"presets": {"inspect": [0.4, -0.2, 0.2, 0.0, 0.0, 0.0, gripper_pos]}},
        }
        self._safety: dict[str, Any] = {
            "device": {"follower": follower},
            "hardware": {"physical_estop": physical_estop},
            "timing": {"control_hz": 50, "following_error": {"max_error_rad": 0.15}},
            "limits": {"joints": [{"min_position": -1.5, "max_position": 1.5} for _ in range(7)]},
        }
        tau = [0.7, 0.7, 0.7, 0.185, 0.185, 0.185]
        self.kin_payload: Any = {
            "model_rev": "rev-1",
            "snapshot": {
                "arm_dof": 6,
                "servo_max_lead_rad": 0.35,
                "served_period_s": 0.02,
                "jog_lag": {"tau_s": tau, "dead_band_rad": [0.0] * 6, "feedback_age_s": 0.05},
            },
        }
        self.episode_bytes = simulate_episode(
            tau_s=0.70, delay_ticks=0, dt=0.02, amp=0.02, repeats=2,
            same_tick_feedback=True, include_v2a=True,
        )

    def __enter__(self) -> _FakeArm:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def safety(self) -> dict[str, Any]:
        return self._safety

    def datasets(self) -> list[dict[str, Any]]:
        return self._datasets

    def collision_guard(self) -> dict[str, Any]:
        return {"enabled": self._guard_enabled}

    def auth_status(self) -> dict[str, Any]:
        return {"auth_enforced": self._auth_enforced, "role": self._auth_role}

    def unlock(self, pin: str | None = None) -> None:
        self.unlock_calls += 1
        self._auth_role = "operator"

    def enable(self) -> None:
        self.enabled_calls += 1
        self.obs.is_torqued = True

    def stop(self) -> None:
        self.stop_calls += 1

    def record(self, *, dataset: str | None = None, task: str | None = None) -> _RecCtx:
        return _RecCtx(self, episode_id=f"ep-{self.record_started + 1}")


def test_preflight_real_vs_mock_and_estop_warning() -> None:
    mock_arm = _FakeArm(follower="mock", physical_estop=False)
    plan = run_preflight(mock_arm, ServoIdConfig())  # type: ignore[arg-type]
    assert plan.axes == [0, 1, 2, 3, 5]
    assert any("no physical E-stop" in w for w in plan.warnings)

    real_arm = _FakeArm(follower="damiao", physical_estop=True)
    with pytest.raises(PreflightError) as ei:
        run_preflight(real_arm, ServoIdConfig())  # type: ignore[arg-type]
    assert ei.value.code == "OPERATOR_CONFIRMATION_REQUIRED"

    plan_real = run_preflight(real_arm, ServoIdConfig(i_am_at_the_arm=True))  # type: ignore[arg-type]
    assert plan_real.warnings == []


def test_preflight_safety_and_config_gates(tmp_path: Path) -> None:
    # Missing teach.episodes
    with pytest.raises(PreflightError, match="UNSUPPORTED"):
        run_preflight(_FakeArm(teach_episodes=False), ServoIdConfig())  # type: ignore[arg-type]

    # Operator PIN required vs unlocked
    arm_pin = _FakeArm(auth_enforced=True, auth_role="viewer")
    with pytest.raises(PreflightError, match="OPERATOR_REQUIRED"):
        run_preflight(arm_pin, ServoIdConfig())  # type: ignore[arg-type]
    run_preflight(arm_pin, ServoIdConfig(operator_pin="1234"))  # type: ignore[arg-type]
    assert arm_pin.unlock_calls == 1

    # Missing dataset
    with pytest.raises(PreflightError, match="DATASET_NOT_FOUND"):
        run_preflight(_FakeArm(), ServoIdConfig(dataset="nope"))  # type: ignore[arg-type]

    # Collision guard disabled
    with pytest.raises(PreflightError, match="COLLISION_GUARD_REQUIRED"):
        run_preflight(_FakeArm(guard_enabled=False), ServoIdConfig())  # type: ignore[arg-type]

    # Closed gripper
    with pytest.raises(PreflightError, match="GRIPPER_NOT_EMPTY"):
        run_preflight(_FakeArm(gripper_pos=0.05), ServoIdConfig())  # type: ignore[arg-type]

    # Stale feedback & moving arm
    arm_stale = _FakeArm()
    arm_stale.obs.feedback_age_ms = [500.0] * 7
    with pytest.raises(PreflightError, match="FEEDBACK_STALE"):
        run_preflight(arm_stale, ServoIdConfig())  # type: ignore[arg-type]
    arm_mov = _FakeArm()
    arm_mov.obs.velocities[0] = 0.2
    with pytest.raises(PreflightError, match="ARM_MOVING"):
        run_preflight(arm_mov, ServoIdConfig())  # type: ignore[arg-type]

    # Pose mismatch vs inspect preset
    arm_pose = _FakeArm()
    arm_pose.obs.positions[0] = 0.4
    with pytest.raises(PreflightError, match="POSE_MISMATCH"):
        run_preflight(arm_pose, ServoIdConfig(pose="rest"))  # type: ignore[arg-type]
    assert run_preflight(arm_pose, ServoIdConfig(pose="inspect")).axes == [0, 1, 2, 3, 5]  # type: ignore[arg-type]

    # Parameter bounds & limit violation
    with pytest.raises(PreflightError, match="INVALID_AMPLITUDE"):
        run_preflight(_FakeArm(), ServoIdConfig(amplitude_rad=0.2))  # type: ignore[arg-type]
    with pytest.raises(PreflightError, match="INVALID_SPEED_SCALE"):
        run_preflight(_FakeArm(), ServoIdConfig(speed_scale=0.25))  # type: ignore[arg-type]
    with pytest.raises(PreflightError, match="INVALID_REPEATS"):
        run_preflight(_FakeArm(), ServoIdConfig(repeats=0))  # type: ignore[arg-type]
    arm_lim = _FakeArm()
    arm_lim.raw_schema["limits"][0] = {"min_position": -0.01, "max_position": 0.01}
    with pytest.raises(PreflightError, match="LIMIT_VIOLATION"):
        run_preflight(arm_lim, ServoIdConfig(axes=[1], amplitude_rad=0.02))  # type: ignore[arg-type]

    # Profile mismatch
    bad_prof = tmp_path / "prof.json"
    bad_prof.write_text(json.dumps({"profile_id": "other_arm"}), encoding="utf-8")
    with pytest.raises(PreflightError, match="PROFILE_MISMATCH"):
        run_preflight(_FakeArm(), ServoIdConfig(profile_path=str(bad_prof)))  # type: ignore[arg-type]

    # Kinematics 404 fallback vs malformed payload
    plan_fb = run_preflight(_FakeArm(kin_status=404), ServoIdConfig())  # type: ignore[arg-type]
    assert plan_fb.baseline_lag is not None and plan_fb.baseline_lag.source == "damiao_defaults"
    arm_bad_k = _FakeArm()
    arm_bad_k.kin_payload = {"snapshot": {"jog_lag": "bad"}}
    plan_bad_k = run_preflight(arm_bad_k, ServoIdConfig())  # type: ignore[arg-type]
    assert plan_bad_k.baseline_lag is None


def test_runner_clean_and_abort_paths() -> None:
    # Clean single-axis run
    arm_ok = _FakeArm()
    arm_ok.obs.is_torqued = False
    cfg = ServoIdConfig(axes=[1], repeats=2, settle_s=0.2, pre_roll_s=0.0, post_roll_s=0.0)
    rep = run_servo_id(cfg, arm_factory=lambda _c: arm_ok)  # type: ignore[arg-type,return-value]
    assert rep.complete is True
    assert arm_ok.park_on_exit is True
    assert arm_ok.enabled_calls == 1
    assert arm_ok.record_saved == 1 and arm_ok.record_discarded == 0
    assert rep.proposal is not None and rep.proposal.identified_axes == [0]

    # Preflight refusal must NOT set park_on_exit = True
    arm_ref = _FakeArm(gripper_pos=0.0)
    with pytest.raises(PreflightError):
        run_servo_id(cfg, arm_factory=lambda _c: arm_ref)  # type: ignore[arg-type,return-value]
    assert arm_ref.park_on_exit is False

    # Mid-run off-axis drift -> arm.stop(), episode discarded, complete=False, proposal=None
    arm_drift = _FakeArm()
    def _drift(a: _FakeArm, _body: dict[str, Any]) -> None:
        a.obs.positions[1] += 0.2
    arm_drift.jog_hook = _drift
    rep_abort = run_servo_id(cfg, arm_factory=lambda _c: arm_drift)  # type: ignore[arg-type,return-value]
    assert rep_abort.complete is False
    assert rep_abort.abort_code == "ABORT_OFF_AXIS_DRIFT"
    assert rep_abort.proposal is None
    assert arm_drift.stop_calls == 1
    assert arm_drift.record_discarded == 1 and arm_drift.record_saved == 0
    assert arm_drift.park_on_exit is True


def test_cli_writes_out_only_when_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import rebot_companion.servo_id.cli as cli_mod

    # Preflight refusal -> exit 2, no file written
    out_ref = tmp_path / "ref.json"
    monkeypatch.setattr(cli_mod, "run_servo_id", lambda *_a, **_kw: (_ for _ in ()).throw(PreflightError("X", "no")))
    assert cli_main(["--out", str(out_ref)]) == 2
    assert not out_ref.exists()

    # Aborted run -> exit 2, no file written
    from rebot_companion.servo_id.types import ServoIdReport
    out_ab = tmp_path / "ab.json"
    monkeypatch.setattr(cli_mod, "run_servo_id", lambda *_a, **_kw: ServoIdReport(complete=False, abort_code="ABORT"))
    assert cli_main(["--out", str(out_ab)]) == 2
    assert not out_ab.exists()

    # Complete diagnostic-only -> exit 0, JSON written atomically
    out_ok = tmp_path / "ok.json"
    monkeypatch.setattr(
        cli_mod, "run_servo_id", lambda *_a, **_kw: ServoIdReport(complete=True, diagnostic_only=True)
    )
    assert cli_main(["--out", str(out_ok), "--json"]) == 0
    assert json.loads(out_ok.read_text(encoding="utf-8"))["complete"] is True
