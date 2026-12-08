"""Unit tests for public-SDK servo_id preflight, runner (B1/B2/B3/M1/M3/m1), and CLI."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from rebot_companion.servo_id import PreflightError, ServoIdConfig, run_preflight, run_servo_id
from rebot_companion.servo_id import types as T
from rebot_companion.servo_id.cli import format_report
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
    fault: dict[str, Any] | None = None
    fault_reason: str | None = None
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
        self.profile_id, self.dof, self.gripper_joint = profile_id, dof, gripper_joint
        self.joint_names = [f"joint_{i + 1}" for i in range(dof)]
        if gripper_joint is not None:
            self.joint_names[gripper_joint] = "gripper"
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
        self._arm, self.episode_id, self._next_id = arm, None, episode_id

    def __enter__(self) -> _RecCtx:
        self._arm.record_started += 1
        self._arm.events.append("record_start")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if exc_type is None:
            self.episode_id = self._next_id
            self._arm.record_saved += 1
            self._arm.events.append("record_save")
        else:
            self._arm.record_discarded += 1
            self._arm.events.append("record_discard")
        return False


class _FakeSession:
    def __init__(self, arm: _FakeArm) -> None:
        self._arm = arm
        self.has_lease = True

    def latest_observation(self) -> _Obs:
        return self._arm.obs

    def wait_for_observation(self, timeout: float = 2.0) -> _Obs:
        if self._arm.obs_hook is not None:
            self._arm.obs_hook(self._arm)
        return self._arm.obs

    def command(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        self._arm.commands.append((path, body))
        self._arm.events.append("jog")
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
        self.enabled_calls = self.stop_calls = self.park_calls = self.recover_calls = self.unlock_calls = 0
        self.record_started = self.record_saved = self.record_discarded = 0
        self.events: list[str] = []
        self.commands: list[tuple[str, dict[str, Any]]] = []
        self.action_seq = 0
        self.obs_hook: Any = None
        self.jog_hook: Any = None
        self.enable_hook: Any = None
        self.post_state: _Obs | None = None
        self._guard_enabled, self._auth_enforced, self._auth_role = guard_enabled, auth_enforced, auth_role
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
            tau_s=0.70,
            delay_ticks=0,
            dt=0.02,
            amp=0.02,
            repeats=2,
            same_tick_feedback=True,
            include_v2a=True,
        )

    def __enter__(self) -> _FakeArm:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self.park_on_exit:
            self.park()
        return False

    def state(self) -> _Obs:
        return self.post_state if self.post_state is not None else self.obs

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
        self.events.append("enable")
        self.obs.is_torqued = True
        if self.enable_hook is not None:
            self.enable_hook(self)

    def stop(self) -> None:
        self.stop_calls += 1
        self.events.append("stop")

    def park(self) -> None:
        self.park_calls += 1
        self.events.append("park")

    def recover(self) -> None:
        self.recover_calls += 1
        self.events.append("recover")

    def record(self, *, dataset: str | None = None, task: str | None = None) -> _RecCtx:
        return _RecCtx(self, episode_id=f"ep-{self.record_started + 1}")


def test_b2_hard_excluded_axes_refused_from_profile_schema_and_cli(tmp_path: Path) -> None:
    # Profile allowlist containing B601-DM J5 (index 4) -> refused with "J5 cable", no motion.
    prof_j5 = tmp_path / "b601_j5.json"
    prof_j5.write_text(
        json.dumps({"profile_id": "rebot_b601dm", "servo_identification": {"axes": [0, 1, 2, 3, 4, 5]}}),
        encoding="utf-8",
    )
    arm_p = _FakeArm()
    with pytest.raises(PreflightError) as ei:
        run_servo_id(ServoIdConfig(profile_path=str(prof_j5)), arm_factory=lambda _c: arm_p)  # type: ignore[arg-type,return-value]
    assert ei.value.code == "EXCLUDED_AXIS" and "J5 cable" in ei.value.message
    assert arm_p.commands == [] and arm_p.enabled_calls == 0

    # Schema allowlist containing gripper -> refused.
    arm_sg = _FakeArm()
    arm_sg.raw_schema["servo_identification"] = {"axes": [0, 6]}
    with pytest.raises(PreflightError, match="EXCLUDED_AXIS"):
        run_preflight(arm_sg, ServoIdConfig())  # type: ignore[arg-type]

    # CLI requesting J5 (1-based 5 or "joint_5") or gripper (7 / "gripper") -> refused with reason.
    for req, substr in (([5], "J5 cable"), (["joint_5"], "J5 cable"), ([7], "gripper"), (["gripper"], "gripper")):
        with pytest.raises(PreflightError) as exc_info:
            run_preflight(_FakeArm(), ServoIdConfig(axes=req))  # type: ignore[arg-type]
        assert exc_info.value.code == "EXCLUDED_AXIS" and substr in exc_info.value.message


def test_m1_strict_bounds_and_preflight_safety_gates(tmp_path: Path) -> None:
    # Real arm requires --i-am-at-the-arm; mock passes without it and warns about E-stop.
    plan = run_preflight(_FakeArm(follower="mock", physical_estop=False), ServoIdConfig())  # type: ignore[arg-type]
    assert plan.axes == [0, 1, 2, 3, 5] and any("no physical E-stop" in w for w in plan.warnings)
    with pytest.raises(PreflightError, match="OPERATOR_CONFIRMATION_REQUIRED"):
        run_preflight(_FakeArm(follower="damiao", physical_estop=True), ServoIdConfig())  # type: ignore[arg-type]

    # m1: strict upper bounds on amplitude, speed_scale, settle_s (even +1e-10 over max rejected).
    with pytest.raises(PreflightError, match="INVALID_AMPLITUDE"):
        run_preflight(_FakeArm(), ServoIdConfig(amplitude_rad=T.MAX_AMPLITUDE_RAD + 1e-10))  # type: ignore[arg-type]
    with pytest.raises(PreflightError, match="INVALID_SPEED_SCALE"):
        run_preflight(_FakeArm(), ServoIdConfig(speed_scale=T.DM_MAX_SPEED_SCALE + 1e-10))  # type: ignore[arg-type]
    with pytest.raises(PreflightError, match="INVALID_SETTLE_S"):
        run_preflight(_FakeArm(), ServoIdConfig(settle_s=T.MAX_SETTLE_S + 1e-10))  # type: ignore[arg-type]

    # Other safety gates
    with pytest.raises(PreflightError, match="UNSUPPORTED"):
        run_preflight(_FakeArm(teach_episodes=False), ServoIdConfig())  # type: ignore[arg-type]
    arm_pin = _FakeArm(auth_enforced=True, auth_role="viewer")
    with pytest.raises(PreflightError, match="OPERATOR_REQUIRED"):
        run_preflight(arm_pin, ServoIdConfig())  # type: ignore[arg-type]
    run_preflight(arm_pin, ServoIdConfig(operator_pin="1234"))  # type: ignore[arg-type]
    assert arm_pin.unlock_calls == 1
    with pytest.raises(PreflightError, match="COLLISION_GUARD_REQUIRED"):
        run_preflight(_FakeArm(guard_enabled=False), ServoIdConfig())  # type: ignore[arg-type]
    with pytest.raises(PreflightError, match="GRIPPER_NOT_EMPTY"):
        run_preflight(_FakeArm(gripper_pos=0.3), ServoIdConfig())  # type: ignore[arg-type]  # stopped on an object
    run_preflight(_FakeArm(gripper_pos=0.02), ServoIdConfig())  # type: ignore[arg-type]  # closed on nothing
    arm_pose = _FakeArm()
    arm_pose.obs.positions[0] = 0.4
    with pytest.raises(PreflightError, match="POSE_MISMATCH"):
        run_preflight(arm_pose, ServoIdConfig(pose="rest"))  # type: ignore[arg-type]
    assert run_preflight(arm_pose, ServoIdConfig(pose="inspect")).start_pose == "inspect"  # type: ignore[arg-type]


def test_b1_exit_never_parks_or_recovers_and_prints_holding_notice() -> None:
    arm = _FakeArm()
    arm.obs.is_torqued = False
    cfg = ServoIdConfig(axes=[1], repeats=2, settle_s=0.2, pre_roll_s=0.0, post_roll_s=0.0)
    rep = run_servo_id(cfg, arm_factory=lambda _c: arm)  # type: ignore[arg-type,return-value]
    assert rep.complete is True
    assert arm.park_on_exit is False and arm.park_calls == 0 and arm.recover_calls == 0
    assert rep.final_torqued is True and rep.start_pose == "rest"
    # Final jog returned axis 0 to measured baseline (0.0).
    assert arm.commands[-1][1]["target_positions"][0] == pytest.approx(0.0)
    assert "arm left holding at rest; park it from the cockpit" in format_report(rep)


def test_b3_post_enable_measured_baseline_and_command_mismatch_abort() -> None:
    cfg = ServoIdConfig(axes=[1], repeats=2, settle_s=0.2, pre_roll_s=0.0, post_roll_s=0.0)

    # Pending command mismatch (> start tolerance 0.12 rad) after enable -> abort BEFORE first jog.
    arm_mm = _FakeArm()
    arm_mm.obs.is_torqued = False
    arm_mm.enable_hook = lambda a: a.obs.commanded_positions.__setitem__(0, a.obs.positions[0] + 0.25)
    rep_mm = run_servo_id(cfg, arm_factory=lambda _c: arm_mm)  # type: ignore[arg-type,return-value]
    assert rep_mm.complete is False and rep_mm.abort_code == "ABORT_COMMAND_MISMATCH"
    assert arm_mm.commands == [] and arm_mm.stop_calls == 1 and arm_mm.park_calls == 0 and arm_mm.recover_calls == 0

    # Post-enable measured pose drift outside tolerance -> abort BEFORE first jog.
    arm_dr = _FakeArm()
    arm_dr.obs.is_torqued = False
    arm_dr.enable_hook = lambda a: a.obs.positions.__setitem__(0, 0.35)
    rep_dr = run_servo_id(cfg, arm_factory=lambda _c: arm_dr)  # type: ignore[arg-type,return-value]
    assert rep_dr.complete is False and rep_dr.abort_code == "ABORT_POSE_MISMATCH"
    assert arm_dr.commands == []

    # Small offset within tolerance: jogs MUST be centered on measured obs.positions, NOT commanded_positions.
    arm_m = _FakeArm()
    arm_m.obs.positions[0] = 0.02
    arm_m.obs.commanded_positions[0] = 0.05  # differs by 0.03 <= 0.12 tol
    rep_m = run_servo_id(cfg, arm_factory=lambda _c: arm_m)  # type: ignore[arg-type,return-value]
    assert rep_m.complete is True
    assert arm_m.commands[0][1]["target_positions"][0] == pytest.approx(0.02 + 0.02)
    assert arm_m.commands[1][1]["target_positions"][0] == pytest.approx(0.02)


def test_m1_stop_before_recorder_cleanup_and_post_state_guards() -> None:
    cfg = ServoIdConfig(axes=[1], repeats=2, settle_s=0.2, pre_roll_s=0.0, post_roll_s=0.0)

    # Error inside recording: arm.stop() MUST execute BEFORE recorder discard, and never park/recover.
    arm_ab = _FakeArm()
    arm_ab.jog_hook = lambda a, _b: a.obs.positions.__setitem__(1, a.obs.positions[1] + 0.2)
    rep_ab = run_servo_id(cfg, arm_factory=lambda _c: arm_ab)  # type: ignore[arg-type,return-value]
    assert rep_ab.complete is False and rep_ab.abort_code == "ABORT_OFF_AXIS_DRIFT" and rep_ab.proposal is None
    assert arm_ab.events.index("stop") < arm_ab.events.index("record_discard")
    assert arm_ab.park_calls == 0 and arm_ab.recover_calls == 0

    # Fault in post-run arm.state() -> no proposal.
    arm_flt = _FakeArm()
    arm_flt.post_state = _Obs(
        positions=list(arm_flt.obs.positions),
        velocities=[0.0] * 7,
        commanded_positions=list(arm_flt.obs.positions),
        is_stopped=True,
        safety_state="Fault",
        fault={"code": "OVERCURRENT"},
    )
    rep_flt = run_servo_id(cfg, arm_factory=lambda _c: arm_flt)  # type: ignore[arg-type,return-value]
    assert rep_flt.complete is True and rep_flt.proposal is None and rep_flt.lag_validation_error is not None

    # Active collision in post-run arm.state() -> no proposal.
    arm_col = _FakeArm()
    arm_col.post_state = _Obs(
        positions=list(arm_col.obs.positions),
        velocities=[0.0] * 7,
        commanded_positions=list(arm_col.obs.positions),
        collision={"active": True},
    )
    rep_col = run_servo_id(cfg, arm_factory=lambda _c: arm_col)  # type: ignore[arg-type,return-value]
    assert rep_col.proposal is None and rep_col.lag_validation_error is not None

    # Lost lease before proposal -> no proposal.
    arm_ls = _FakeArm()
    orig_get = arm_ls.client.get_episode_data

    def _drop_lease(eid: str, schema: Any = None) -> bytes:
        arm_ls.session.has_lease = False
        return orig_get(eid, schema=schema)

    arm_ls.client.get_episode_data = _drop_lease  # type: ignore[method-assign]
    rep_ls = run_servo_id(cfg, arm_factory=lambda _c: arm_ls)  # type: ignore[arg-type,return-value]
    assert rep_ls.proposal is None and "lease" in (rep_ls.lag_validation_error or "").lower()


def test_m3_unavailable_authoritative_baseline_writes_report_with_null_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rebot_companion.servo_id.cli as cli_mod

    arm_404 = _FakeArm(kin_status=404)
    out_path = tmp_path / "m3_report.json"
    orig_run = run_servo_id
    monkeypatch.setattr(
        cli_mod,
        "run_servo_id",
        lambda c, **kw: orig_run(
            ServoIdConfig(axes=[1], repeats=2, settle_s=0.2, pre_roll_s=0.0, post_roll_s=0.0),
            arm_factory=lambda _c: arm_404,
            **kw,  # type: ignore[arg-type,return-value]
        ),
    )
    rc = cli_main(["--out", str(out_path)])
    assert rc == 1
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["complete"] is True
    assert data["proposal"] is None
    assert data["lag_validation_error"] and "unavailable" in data["lag_validation_error"]
    assert len(data["joints"]) == 1 and data["joints"][0]["status"] == "identified"
