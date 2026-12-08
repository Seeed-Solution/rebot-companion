"""ArmOwnership latch, signal guard, release-gate preflight, and park-path tests with fake SDK call logs."""

from __future__ import annotations

import json
import os
import signal
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from rebot.client import ActionResult, ActionStatus, ArmStatus, ObservationSchema
from rebot.errors import LeaseError, RebotError
from rebot.session_evidence import SessionControlSnapshot, SessionEvidenceStore
from rebot_companion.onnx_policy import scaffold_onnx_policy
from rebot_companion.policy_runner import RunResult, SinePolicy
from rebot_companion.s2r.eval_real import S2REvalError, run_eval_real
from rebot_companion.s2r.eval_session import ArmFaulted, ArmOwnership, ControlLost, OwnershipState

SCAN_POS = [0.05, -0.1, 0.1, 0.0, 0.0, 1.5707963, -5.7]
LIMITS = [(-3.14, 3.14)] * 6 + [(-5.75, 0.10)]


def _write_placements(path: Path, *, repeats: int = 2) -> Path:
    data = {
        "schema": 1,
        "scene": "module_assembly",
        "scan_pose": "scan",
        "target_xy_m": [0.26, 0.07],
        "fixtures": [
            {
                "id": "fix_0",
                "index": 0,
                "label": "nominal",
                "start_pose_base": {"xyz_m": [0.24, -0.08, 0.02], "yaw_rad": 0.0},
                "repeats": repeats,
            }
        ],
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _make_obs(
    *,
    positions: list[float] | None = None,
    safety_state: str = "Armed",
    is_torqued: bool = True,
    fault: dict[str, Any] | None = None,
    collision: dict[str, Any] | None = None,
    lease_holder: str | None = None,
) -> dict[str, Any]:
    pos = list(positions or SCAN_POS)
    return {
        "timestamp": 1.0,
        "positions": pos,
        "commanded_positions": pos,
        "velocities": [0.0] * 7,
        "torques": [0.0] * 7,
        "temperatures": [30.0] * 7,
        "is_torqued": is_torqued,
        "safety_state": safety_state,
        "epoch_id": 1,
        "fault": fault,
        "collision": collision,
        "lease_holder": lease_holder,
    }


@dataclass
class _FakeResponse:
    payload: dict[str, Any]
    status: int = 200

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict[str, Any]:
        return dict(self.payload)


class _FakeSdkClient:
    """Fake SDK client recording every REST, session, lease, and motion call."""

    def __init__(self, *, follower: str = "mock") -> None:
        self.base_url = "http://fake-sdk:8765"
        self.follower = follower
        self.call_log: list[tuple[str, Any]] = []
        self.obs_raw: dict[str, Any] = _make_obs(safety_state="Idle", is_torqued=False)
        self.poses = [{"name": "scan", "positions": list(SCAN_POS), "tcp": None, "saved_at_ms": 1}]
        self.raw_schema = {
            "dof": 7,
            "joint_names": [f"joint_{i + 1}" for i in range(7)],
            "profile_id": "b601dm",
            "capabilities": {"version": 6, "poses": True, "safety_describe": True},
            "limits": [
                {
                    "name": f"joint_{i + 1}",
                    "min_position": lo,
                    "max_position": hi,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i, (lo, hi) in enumerate(LIMITS)
            ],
            "servo_max_lead_rad": 0.2,
        }

    def get_schema(self) -> ObservationSchema:
        return ObservationSchema.from_dict(self.raw_schema)

    def get_safety_describe(self) -> dict[str, Any]:
        return {"device": {"follower": self.follower}, "timing": {"control_hz": 50}}

    def get_poses(self) -> list[dict[str, Any]]:
        return list(self.poses)

    def get_observation(self) -> ArmStatus:
        return ArmStatus.from_dict(self.obs_raw)

    def request(self, method: str, path: str, **_kw: Any) -> _FakeResponse:
        if path == "/api/v1/observation/schema":
            return _FakeResponse(self.raw_schema)
        if path == "/api/v1/observation":
            return _FakeResponse(self.obs_raw)
        if path == "/api/v1/sandbox/state":
            return _FakeResponse({"mode": "none", "active_scene": "default", "active_tool": "default"})
        return _FakeResponse({})

    def clear_fault(self) -> None:
        self.call_log.append(("clear_fault", None))


class _FakeSdkSession:
    """Fake ArmSession wired to ``_FakeSdkClient.call_log`` with injectable phase hooks."""

    def __init__(
        self,
        client: _FakeSdkClient,
        *,
        client_id: str,
        hooks: dict[str, Any],
        **_kw: Any,
    ) -> None:
        self.client = client
        self.client_id = client_id
        self.hooks = hooks
        self.has_lease = False
        self.lease_lost: dict[str, Any] | None = None
        self.closed_reason: str | None = None
        self.obs_hz = _kw.get("obs_hz", 50)
        self.send_timeout = _kw.get("send_timeout", 1.0)
        self._evidence = SessionEvidenceStore()

    def control_snapshot(self, *, baseline_epoch: int | None = None) -> SessionControlSnapshot:
        return self._evidence.snapshot(
            generation=1 if self.has_lease and self.lease_lost is None else None,
            epoch_id=self.client.obs_raw.get("epoch_id", 1),
            lease_lost=self.lease_lost,
            servo_error=None,
            closed_reason=self.closed_reason,
            obs=ArmStatus.from_dict(self.client.obs_raw),
            baseline_epoch=baseline_epoch,
        )

    def open(self) -> _FakeSdkSession:
        self.client.call_log.append(("open_session", self.client_id))
        self.client.call_log.append(("acquire_lease", self.client_id))
        self.has_lease = True
        self._evidence.observe_status(ArmStatus.from_dict(self.client.obs_raw), generation=1)
        fn = self.hooks.get("on_open")
        if fn:
            fn(self)
        return self

    def close(self) -> None:
        self.client.call_log.append(("close_session", self.client_id))
        self._evidence.mark_intentional_close()
        self.has_lease = False

    def wait_for_observation(self, _timeout: float = 2.0) -> ArmStatus:
        fn = self.hooks.get("on_wait_obs")
        if fn:
            fn(self)
        obs = ArmStatus.from_dict(self.client.obs_raw)
        self._evidence.observe_status(obs, generation=1 if self.has_lease else None)
        return obs

    def torque(self, enable: bool) -> None:
        self.client.call_log.append(("torque", enable))
        self.client.obs_raw["is_torqued"] = enable
        self.client.obs_raw["safety_state"] = "Armed" if enable else "Idle"

    def stop(self) -> None:
        self.client.call_log.append(("stop", self.client_id))

    def clear_fault(self) -> None:
        self.client.call_log.append(("clear_fault", self.client_id))

    def move_to_pose(
        self,
        name: str,
        speed_scale: float | None = None,
        include_gripper: bool | None = None,
        **_kw: Any,
    ) -> ActionResult:
        self.client.call_log.append(("move_to_pose", name, speed_scale, include_gripper))
        fn = self.hooks.get("on_move_to_pose")
        if fn:
            fn(self, name, speed_scale)
        self.client.obs_raw["positions"] = list(SCAN_POS)
        self.client.obs_raw["commanded_positions"] = list(SCAN_POS)
        return ActionResult(
            action=ActionStatus(id=1, kind="move_to_pose", state="done"),
            status=ArmStatus.from_dict(self.client.obs_raw),
            ack={},
            duration_s=0.05,
        )

    def unload(self, **_kw: Any) -> ActionResult:
        self.client.call_log.append(("unload", self.client_id))
        fn = self.hooks.get("on_unload")
        if fn:
            fn(self)
        self.client.obs_raw["is_torqued"] = False
        self.client.obs_raw["safety_state"] = "Idle"
        return ActionResult(
            action=ActionStatus(id=2, kind="park", state="done"),
            status=ArmStatus.from_dict(self.client.obs_raw),
            ack={},
            duration_s=0.05,
        )


class _FakeRunner:
    def __init__(self, client: _FakeSdkClient, _policy: Any, *, hooks: dict[str, Any], **kw: Any) -> None:
        self.client = client
        self.hooks = hooks
        self.kw = kw

    def run(self) -> RunResult:
        self.client.call_log.append(("runner_run", self.kw.get("client_id")))
        fn = self.hooks.get("on_runner_run")
        if fn:
            return fn(self)
        return RunResult(
            reason="max_steps",
            detail="5 steps",
            policy="sine:1:0.02:2.0",
            follower="mock",
            fps=20,
            steps=int(self.kw.get("max_steps") or 5),
            parked=False,
            park_detail="holding (--no-park)",
        )


def _make_owner(
    client: _FakeSdkClient,
    hooks: dict[str, Any],
    *,
    speed_scale: float = 0.3,
) -> ArmOwnership:
    return ArmOwnership(
        client,  # type: ignore[arg-type]
        scan_pose="scan",
        scan_positions=SCAN_POS,
        speed_scale=speed_scale,
        scan_pose_tol_rad=0.05,
        session_factory=lambda c, **kw: _FakeSdkSession(c, hooks=hooks, **kw),
        runner_factory=lambda c, p, **kw: _FakeRunner(c, p, hooks=hooks, **kw),
    )


_MOTION_OR_LEASE_OPS = frozenset({"open_session", "acquire_lease", "torque", "move_to_pose", "unload", "runner_run"})


@pytest.mark.parametrize("phase", ["scan", "policy", "late_park_detail", "rubric_wait", "interrupt"])
def test_latch_lease_loss_at_each_phase_zero_further_motion_or_lease(phase: str, tmp_path: Path) -> None:
    client = _FakeSdkClient()
    hooks: dict[str, Any] = {}
    mark = {"idx": None}
    active_sess: dict[str, _FakeSdkSession | None] = {"s": None}

    def _track_open(s: _FakeSdkSession) -> None:
        active_sess["s"] = s

    hooks["on_open"] = _track_open

    if phase == "scan":

        def _lose_scan(s: _FakeSdkSession, *_a: Any) -> None:
            mark["idx"] = len(client.call_log)
            s.lease_lost = {"reason": "preempted"}
            s.has_lease = False
            raise LeaseError("LEASE_LOST during scan")

        hooks["on_move_to_pose"] = _lose_scan
    elif phase == "policy":

        def _lose_policy(r: _FakeRunner) -> RunResult:
            s = r.kw.get("owned_session")
            assert isinstance(s, _FakeSdkSession)
            s.lease_lost = {"reason": "preempted"}
            s.has_lease = False
            s._evidence.record_lease_lost({"reason": "preempted"}, generation=1)
            mark["idx"] = len(client.call_log)
            return RunResult(reason="lease_lost", detail="preempted", steps=2, park_detail="borrowed: lease lost")

        hooks["on_runner_run"] = _lose_policy
    elif phase == "late_park_detail":

        def _late_lease(r: _FakeRunner) -> RunResult:
            s = r.kw.get("owned_session")
            assert isinstance(s, _FakeSdkSession)
            s.lease_lost = {"reason": "preempted"}
            s.has_lease = False
            s._evidence.record_lease_lost({"reason": "preempted"}, generation=1)
            mark["idx"] = len(client.call_log)
            return RunResult(
                reason="max_steps",
                detail="5 steps",
                steps=5,
                parked=False,
                park_detail="borrowed: stopped and settled (owner holds session)",
            )

        hooks["on_runner_run"] = _late_lease

    def _rubric(_t: Any, _h: dict[str, Any]) -> dict[str, Any]:
        if phase == "rubric_wait":
            s = active_sess["s"]
            assert s is not None
            s.lease_lost = {"reason": "preempted"}
            s.has_lease = False
            mark["idx"] = len(client.call_log)
        elif phase == "interrupt":
            s = active_sess["s"]
            assert s is not None
            s.lease_lost = {"reason": "preempted"}
            s.has_lease = False
            mark["idx"] = len(client.call_log)
            raise KeyboardInterrupt
        return {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0}

    owner = _make_owner(client, hooks)
    out = tmp_path / f"lease_{phase}.json"
    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=2),
        policy_spec="sine:1:0.02:2.0",
        out_path=out,
        client=client,  # type: ignore[arg-type]
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=5,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=_rubric,
        ownership=owner,
    )

    assert owner.state == OwnershipState.LOST
    assert report["aborted"] is True
    assert report["abort_reason"] == "lease_lost"
    assert mark["idx"] is not None
    after = client.call_log[mark["idx"] :]
    assert [op for op, *_ in after if op in _MOTION_OR_LEASE_OPS] == []
    assert [op for op, *_ in client.call_log if op == "clear_fault"] == []

    # Calling motion/session methods again after latching must refuse with ZERO SDK calls.
    before_retry = len(client.call_log)
    with pytest.raises(ControlLost):
        owner.prepare_scan_pose()
    with pytest.raises(ControlLost):
        owner.acquire_hold()
    out_finish = owner.finish("retry", park=True)
    assert out_finish.terminal_reason == "lease_lost"
    assert client.call_log[before_retry:] == []


@pytest.mark.parametrize("phase", ["pre_trial", "scan", "policy", "late_park_detail", "rubric_wait", "park"])
def test_latch_fault_at_each_phase_zero_motion_and_zero_clear(phase: str, tmp_path: Path) -> None:
    client = _FakeSdkClient()
    hooks: dict[str, Any] = {}
    mark = {"idx": None}

    def _trip_fault() -> None:
        client.obs_raw["safety_state"] = "Fault"
        client.obs_raw["fault"] = {"code": "FOLLOWING_ERROR", "message": "trip", "recoverable": False}
        mark["idx"] = len(client.call_log)

    if phase == "pre_trial":
        _trip_fault()
    elif phase == "scan":
        hooks["on_move_to_pose"] = lambda _s, *_a: _trip_fault()
    elif phase == "policy":

        def _fault_run(r: _FakeRunner) -> RunResult:
            _trip_fault()
            s = r.kw.get("owned_session")
            if isinstance(s, _FakeSdkSession):
                s._evidence.observe_status(ArmStatus.from_dict(client.obs_raw), generation=1)
            return RunResult(reason="fault", detail="FOLLOWING_ERROR", steps=1)

        hooks["on_runner_run"] = _fault_run
    elif phase == "late_park_detail":

        def _late_fault(r: _FakeRunner) -> RunResult:
            _trip_fault()
            s = r.kw.get("owned_session")
            if isinstance(s, _FakeSdkSession):
                s._evidence.observe_status(ArmStatus.from_dict(client.obs_raw), generation=1)
            return RunResult(
                reason="max_steps",
                detail="5 steps",
                steps=5,
                park_detail="borrowed: stopped and settled (owner holds session)",
            )

        hooks["on_runner_run"] = _late_fault
    elif phase == "park":

        def _fault_park(_s: _FakeSdkSession) -> None:
            _trip_fault()
            raise RebotError("FAULT_ACTIVE")

        hooks["on_unload"] = _fault_park

    def _rubric(_t: Any, _h: dict[str, Any]) -> dict[str, Any]:
        if phase == "rubric_wait":
            _trip_fault()
        return {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0}

    owner = _make_owner(client, hooks)
    out = tmp_path / f"fault_{phase}.json"
    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=2),
        policy_spec="sine:1:0.02:2.0",
        out_path=out,
        client=client,  # type: ignore[arg-type]
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=5,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=_rubric,
        ownership=owner,
    )

    assert owner.state == OwnershipState.FAULTED
    assert report["aborted"] is True
    assert report["abort_reason"] == "fault"
    assert mark["idx"] is not None
    after = client.call_log[mark["idx"] :]
    assert [op for op, *_ in after if op in _MOTION_OR_LEASE_OPS] == []
    assert [op for op, *_ in client.call_log if op == "clear_fault"] == []

    before_retry = len(client.call_log)
    with pytest.raises(ArmFaulted):
        owner.prepare_scan_pose()
    assert client.call_log[before_retry:] == []


def test_double_signal_during_park_writes_report_and_restores_handlers(tmp_path: Path) -> None:
    client = _FakeSdkClient()
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    unload_finished = {"ok": False}

    def _double_signal_in_park(_s: _FakeSdkSession) -> None:
        os.kill(os.getpid(), signal.SIGINT)
        os.kill(os.getpid(), signal.SIGTERM)
        unload_finished["ok"] = True

    owner = _make_owner(client, {"on_unload": _double_signal_in_park})
    out = tmp_path / "double_sig.json"
    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=2),
        policy_spec="sine:1:0.02:2.0",
        out_path=out,
        client=client,  # type: ignore[arg-type]
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=5,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
        ownership=owner,
    )

    assert unload_finished["ok"] is True
    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "interrupted"
    assert len(report["trials"]) == 1
    assert report["trials"][0]["park"]["parked"] is True
    assert json.loads(out.read_text(encoding="utf-8")) == report
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm


def test_signal_handlers_restored_after_camera_startup_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeSdkClient()
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    class _ExplodingCamera:
        def __init__(self, _url: str) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("camera open failed")

        def close(self) -> None:
            pass

    out = tmp_path / "cam_fail.json"
    monkeypatch.setattr("rebot_companion.s2r.eval_real.CameraStream", _ExplodingCamera)
    with pytest.raises(RuntimeError, match="camera open failed"):
        run_eval_real(
            placements_path=_write_placements(tmp_path / "p.json", repeats=1),
            policy_spec="sine:1:0.02:2.0",
            out_path=out,
            client=client,  # type: ignore[arg-type]
            policy=SinePolicy(0, 0.02, 2.0),
            camera_host="127.0.0.1",
            fps=20,
            horizon_steps=5,
            ramp_seconds=0.0,
            auto_confirm=True,
            ownership=_make_owner(client, {}),
        )

    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm
    assert client.call_log == []
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert disk["completed"] is False and disk["aborted"] is True


def _make_real_onnx_bundle(tmp_path: Path) -> Path:
    pol_dir = scaffold_onnx_policy(
        tmp_path / "pol_onnx",
        policy_id="pol_onnx",
        action_dim=7,
        robot="b601dm",
        joint_names=[f"joint_{i + 1}" for i in range(7)],
    )
    p_json = pol_dir / "policy.json"
    data = json.loads(p_json.read_text(encoding="utf-8"))
    data["fps"] = 20
    data["unit_mode"] = "rad"
    data["action_space"] = "joint_positions"
    data["inputs"]["state"]["joint_names"] = [f"joint_{i + 1}" for i in range(7)]
    p_json.write_text(json.dumps(data), encoding="utf-8")
    return pol_dir


def test_invalid_release_gate_refused_before_any_torque_or_motion(tmp_path: Path) -> None:
    client = _FakeSdkClient(follower="b601dm")
    pol_dir = _make_real_onnx_bundle(tmp_path)
    bad_gate = tmp_path / "bad_gate.json"
    bad_gate.write_text("{corrupt-json", encoding="utf-8")
    out = tmp_path / "out.json"
    owner = _make_owner(client, {})

    with pytest.raises(S2REvalError):
        run_eval_real(
            placements_path=_write_placements(tmp_path / "p.json", repeats=1),
            policy_spec=str(pol_dir),
            out_path=out,
            client=client,  # type: ignore[arg-type]
            release_gate=bad_gate,
            operator_present=True,
            fps=20,
            horizon_steps=5,
            confirm_reset_fn=lambda _t, _c: True,
            ownership=owner,
        )
    disk_bad = json.loads(out.read_text(encoding="utf-8"))
    assert disk_bad["completed"] is False and disk_bad["aborted"] is True
    assert client.call_log == []

    # Valid JSON but wrong policy_sha256 -> still rejected before any torque or motion.
    wrong_gate = tmp_path / "wrong_gate.json"
    wrong_gate.write_text(json.dumps({"schema_version": "rebot-release-gate/v1", "policy_sha256": "b" * 64}))
    with pytest.raises(S2REvalError):
        run_eval_real(
            placements_path=_write_placements(tmp_path / "p.json", repeats=1),
            policy_spec=str(pol_dir),
            out_path=out,
            client=client,  # type: ignore[arg-type]
            release_gate=wrong_gate,
            operator_present=True,
            fps=20,
            horizon_steps=5,
            confirm_reset_fn=lambda _t, _c: True,
            ownership=owner,
        )
    disk_wrong = json.loads(out.read_text(encoding="utf-8"))
    assert disk_wrong["completed"] is False and disk_wrong["aborted"] is True
    assert client.call_log == []


def test_park_path_moves_to_scan_pose_at_capped_speed_before_unload(tmp_path: Path) -> None:
    client = _FakeSdkClient()
    owner = _make_owner(client, {}, speed_scale=0.35)
    out = tmp_path / "park_path.json"

    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=1),
        policy_spec="sine:1:0.02:2.0",
        out_path=out,
        client=client,  # type: ignore[arg-type]
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=5,
        speed_scale=0.35,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
        ownership=owner,
    )
    assert report["completed"] is True
    assert owner.state == OwnershipState.RELEASED
    # Single session for the whole trial: no reacquisition after runner_run, move_to_pose -> unload -> close.
    assert [op for op, *_ in client.call_log if op == "acquire_lease"] == ["acquire_lease"]
    run_idx = next(i for i, entry in enumerate(client.call_log) if entry[0] == "runner_run")
    post_run = client.call_log[run_idx + 1 :]
    ops = [entry[0] for entry in post_run]
    assert ops == ["move_to_pose", "unload", "close_session"]
    assert post_run[0] == ("move_to_pose", "scan", 0.35, True)


@pytest.mark.parametrize(
    ("park_failure", "expected_reason", "expected_sf"),
    [
        ("ok", "rubric_timeout", False),
        ("lease_lost", "lease_lost", False),
        ("fault", "fault", True),
        ("park_failed", "park_failed", False),
    ],
)
def test_rubric_timeout_returns_park_outcome_and_first_terminal_cause(
    park_failure: str, expected_reason: str, expected_sf: bool, tmp_path: Path
) -> None:
    client = _FakeSdkClient()
    hooks: dict[str, Any] = {}
    if park_failure == "lease_lost":

        def _lose_on_unload(s: _FakeSdkSession) -> None:
            s.lease_lost = {"reason": "preempted"}
            s.has_lease = False
            raise LeaseError("LEASE_LOST")

        hooks["on_unload"] = _lose_on_unload
    elif park_failure == "fault":

        def _fault_on_unload(_s: _FakeSdkSession) -> None:
            client.obs_raw["safety_state"] = "Fault"
            client.obs_raw["fault"] = {"code": "OVERCURRENT", "message": "trip", "recoverable": False}
            raise RebotError("FAULT_ACTIVE")

        hooks["on_unload"] = _fault_on_unload
    elif park_failure == "park_failed":
        hooks["on_unload"] = lambda _s: (_ for _ in ()).throw(RebotError("UNLOAD_FAILED"))

    owner = _make_owner(client, hooks)
    release = threading.Event()
    try:
        report = run_eval_real(
            placements_path=_write_placements(tmp_path / "p.json", repeats=1),
            policy_spec="sine:1:0.02:2.0",
            out_path=tmp_path / f"timeout_{park_failure}.json",
            client=client,  # type: ignore[arg-type]
            policy=SinePolicy(0, 0.02, 2.0),
            fps=20,
            horizon_steps=5,
            ramp_seconds=0.0,
            rubric_timeout_s=0.1,
            auto_confirm=True,
            rubric_fn=lambda _t, _h: (release.wait(2.0), None)[1],
            ownership=owner,
        )
    finally:
        release.set()

    assert report["aborted"] is True
    assert report["abort_reason"] == expected_reason
    assert report["trials"][0]["safety_fault"] is expected_sf
    assert report["trials"][0]["park"]["parked"] is (park_failure == "ok")
    assert [op for op, *_ in client.call_log if op == "clear_fault"] == []


def test_other_lease_holder_in_observation_latches_lost(tmp_path: Path) -> None:
    client = _FakeSdkClient()
    client.obs_raw["lease_holder"] = "cockpit-operator"
    owner = _make_owner(client, {})
    out = tmp_path / "other_holder.json"

    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=1),
        policy_spec="sine:1:0.02:2.0",
        out_path=out,
        client=client,  # type: ignore[arg-type]
        policy=SinePolicy(0, 0.02, 2.0),
        fps=20,
        horizon_steps=5,
        ramp_seconds=0.0,
        auto_confirm=True,
        ownership=owner,
    )
    assert owner.state == OwnershipState.LOST
    assert report["aborted"] is True
    assert report["abort_reason"] == "lease_lost"
    assert client.call_log == []
