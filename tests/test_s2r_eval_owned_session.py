"""Real PolicyRunner + SDK tests against fake armd for S2R-4 owned-session adoption."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fake_armd import GRIP_OPEN, HOME

from rebot.client import ActionStatus, ArmSession, ArmStatus
from rebot.errors import ActionFailed, ArmCommandRejected
from rebot_companion.onnx_policy import build_linear_onnx_bytes, scaffold_onnx_policy
from rebot_companion.policy_runner import Policy, PolicyRunner
from rebot_companion.release_gate import (
    EMPTY_CALIBRATION_DIGEST,
    RELEASE_GATE_SCHEMA_VERSION,
    SHADOW_EVIDENCE_SCHEMA_VERSION,
    compute_policy_digest,
)
from rebot_companion.s2r.eval_real import S2REvalError, run_eval_real
from rebot_companion.s2r.eval_session import ArmOwnership, OwnershipState

SCAN_POSITIONS = [0.05, -0.1, 0.1, 0.0, 0.0, HOME[5], GRIP_OPEN]


class _HoldPolicy(Policy):
    name = "hold_s2r4"
    fps = 20

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray:
        return np.asarray(obs["observation.state"], dtype=np.float64)


def _setup_arm(armd: Any) -> Any:
    armd.devplat = True
    armd.action_duration = 0.05
    armd.poses["scan"] = {
        "name": "scan",
        "positions": list(SCAN_POSITIONS),
        "tcp": None,
        "saved_at_ms": 1,
    }
    return armd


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


def _eval_acquires(armd: Any, prefix: str = "rebot-s2r-eval-") -> list[tuple[str, bool]]:
    return [entry for entry in armd.acquires if entry[0].startswith(prefix)]


def test_real_runner_late_lease_loss_after_last_check_single_acquire_zero_motion(
    armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Late lease loss after runner's last check, competing holder releases -> 1 acquire, terminal abort, 0 motion."""
    _setup_arm(armd)
    orig_finish = PolicyRunner._finish
    preempted = threading.Event()
    motion_mark: dict[str, int] = {}

    def finish_then_late_preempt(self: PolicyRunner) -> None:
        orig_finish(self)
        s = self.session
        assert s is not None
        other = ArmSession(armd.client, client_id="competing-cockpit", force=True, safe_exit="off").open()
        try:
            deadline = time.monotonic() + 3.0
            while s.lease_lost is None and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            other.close()
        # Competing holder has released control: armd.lease is now None.
        assert armd.lease is None
        motion_mark["commands"] = len(armd.commands)
        preempted.set()

    monkeypatch.setattr(PolicyRunner, "_finish", finish_then_late_preempt)

    owner = ArmOwnership(
        armd.client,
        scan_pose="scan",
        scan_positions=SCAN_POSITIONS,
        speed_scale=0.3,
        scan_pose_tol_rad=0.05,
        client_id_prefix="rebot-s2r-eval-late-lease",
    )
    out = tmp_path / "late_lease.json"
    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=2),
        policy_spec="sine:0:0.02:2.0",
        out_path=out,
        client=armd.client,
        policy=_HoldPolicy(),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
        ownership=owner,
    )

    assert preempted.is_set()
    assert len(_eval_acquires(armd, "rebot-s2r-eval-late-lease")) == 1
    assert owner.state == OwnershipState.LOST
    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "lease_lost"
    assert len(report["trials"]) == 1
    assert armd.commands[motion_mark["commands"] :] == []
    assert armd.commands.count("/api/v1/action/move_to_pose") == 1
    assert armd.commands.count("/api/v1/motion/unload") == 0


def test_real_runner_late_fault_after_last_check_single_acquire_zero_motion(
    armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Late fault delivered after runner's last check -> 1 acquire, terminal abort, 0 motion, 0 clear_fault."""
    _setup_arm(armd)
    orig_finish = PolicyRunner._finish
    faulted = threading.Event()
    motion_mark: dict[str, int] = {}

    def finish_then_late_fault(self: PolicyRunner) -> None:
        orig_finish(self)
        s = self.session
        assert s is not None
        armd.trigger_fault("FollowingError")
        deadline = time.monotonic() + 3.0
        while not s.control_snapshot().has_fault and time.monotonic() < deadline:
            time.sleep(0.01)
        motion_mark["commands"] = len(armd.commands)
        faulted.set()

    monkeypatch.setattr(PolicyRunner, "_finish", finish_then_late_fault)

    owner = ArmOwnership(
        armd.client,
        scan_pose="scan",
        scan_positions=SCAN_POSITIONS,
        speed_scale=0.3,
        scan_pose_tol_rad=0.05,
        client_id_prefix="rebot-s2r-eval-late-fault",
    )
    out = tmp_path / "late_fault.json"
    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=2),
        policy_spec="sine:0:0.02:2.0",
        out_path=out,
        client=armd.client,
        policy=_HoldPolicy(),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
        ownership=owner,
    )

    assert faulted.is_set()
    assert len(_eval_acquires(armd, "rebot-s2r-eval-late-fault")) == 1
    assert owner.state == OwnershipState.FAULTED
    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "fault"
    assert report["trials"][0]["safety_fault"] is True
    assert armd.commands[motion_mark["commands"] :] == []
    assert armd.commands.count("/api/v1/action/move_to_pose") == 1
    assert armd.commands.count("/api/v1/motion/unload") == 0
    assert "/api/v1/safety/clear_fault" not in armd.commands


def test_real_runner_final_frame_servo_rejection_single_acquire_zero_motion(
    armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Final-frame servo_reject captured via stop-ACK barrier -> 1 acquire, terminal abort, 0 subsequent motion."""
    _setup_arm(armd)
    orig_servo = ArmSession.servo
    active_runner: dict[str, PolicyRunner | None] = {"r": None}
    orig_runner_init = PolicyRunner.__init__
    servo_calls = 0

    def track_runner_init(self: PolicyRunner, *args: Any, **kwargs: Any) -> None:
        orig_runner_init(self, *args, **kwargs)
        if isinstance(self.policy, _HoldPolicy):
            active_runner["r"] = self

    def reject_final_frame(self: ArmSession, positions: Any) -> None:
        nonlocal servo_calls
        servo_calls += 1
        armd.motion_gate = lambda targets, servo=False: (409, "WORKSPACE_VIOLATION") if servo else None
        orig_servo(self, positions)
        r = active_runner["r"]
        if r is not None:
            r._stop.set()
            r._wake.set()
            with r._reason_lock:
                if not r.result.reason:
                    r.result.reason = "max_steps"
                    r.result.detail = "1 steps"

    monkeypatch.setattr(PolicyRunner, "__init__", track_runner_init)
    monkeypatch.setattr(ArmSession, "servo", reject_final_frame)

    owner = ArmOwnership(
        armd.client,
        scan_pose="scan",
        scan_positions=SCAN_POSITIONS,
        speed_scale=0.3,
        scan_pose_tol_rad=0.05,
        client_id_prefix="rebot-s2r-eval-servo-rej",
    )
    out = tmp_path / "servo_reject.json"
    try:
        report = run_eval_real(
            placements_path=_write_placements(tmp_path / "p.json", repeats=2),
            policy_spec="sine:0:0.02:2.0",
            out_path=out,
            client=armd.client,
            policy=_HoldPolicy(),
            fps=20,
            horizon_steps=5,
            ramp_seconds=0.0,
            auto_confirm=True,
            rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
            ownership=owner,
        )
    finally:
        armd.motion_gate = lambda targets, servo=False: None

    assert servo_calls == 1
    assert len(_eval_acquires(armd, "rebot-s2r-eval-servo-rej")) == 1
    assert owner.state == OwnershipState.FAULTED
    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "servo_rejected"
    assert armd.commands.count("/api/v1/action/move_to_pose") == 1
    assert armd.commands.count("/api/v1/motion/unload") == 0


def test_scan_collision_action_failed_latches_fault_zero_cleanup_motion(
    armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ActionFailed(COLLISION, obs=...) during scan latches FAULTED before REST probe -> zero cleanup motion."""
    _setup_arm(armd)
    rest_obs_probes = 0
    probes_at_collision: dict[str, int] = {}
    orig_request = armd.client.request

    def spy_request(method: str, path: str, *args: Any, **kwargs: Any) -> Any:
        nonlocal rest_obs_probes
        if path == "/api/v1/observation":
            rest_obs_probes += 1
        return orig_request(method, path, *args, **kwargs)

    # Simulate scan move_to_pose raising ActionFailed(COLLISION, obs=...) while live armd already cleared contact.
    def fail_scan_with_collision(self: ArmSession, *args: Any, **kwargs: Any) -> Any:
        armd.commands.append("/api/v1/action/move_to_pose")
        probes_at_collision["count"] = rest_obs_probes
        trigger_obs = ArmStatus.from_dict(
            {
                **armd.observation(),
                "collision": {"active": True, "joint": 2, "residual_nm": 7.5},
            }
        )
        act = ActionStatus(id=1, kind="move_to_pose", state="failed", code="COLLISION", message="joint J2 blocked")
        raise ActionFailed("COLLISION", "joint J2 blocked", act, trigger_obs)

    monkeypatch.setattr(armd.client, "request", spy_request)
    monkeypatch.setattr(ArmSession, "move_to_pose", fail_scan_with_collision)

    owner = ArmOwnership(
        armd.client,
        scan_pose="scan",
        scan_positions=SCAN_POSITIONS,
        speed_scale=0.3,
        scan_pose_tol_rad=0.05,
        client_id_prefix="rebot-s2r-eval-coll-scan",
    )
    out = tmp_path / "scan_collision.json"
    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=2),
        policy_spec="sine:0:0.02:2.0",
        out_path=out,
        client=armd.client,
        policy=_HoldPolicy(),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        ownership=owner,
    )

    assert len(_eval_acquires(armd, "rebot-s2r-eval-coll-scan")) == 1
    assert owner.state == OwnershipState.FAULTED
    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "collision_hold"
    assert report["trials"][0]["safety_fault"] is True
    assert report["trials"][0]["park"]["parked"] is False
    # Classified directly from ActionFailed(COLLISION, obs=...) with zero post-failure REST obs probes.
    assert rest_obs_probes == probes_at_collision["count"]
    # Only the single failed scan move_to_pose; zero return-to-scan move_to_pose and zero unload.
    assert armd.commands.count("/api/v1/action/move_to_pose") == 1
    assert armd.commands.count("/api/v1/motion/unload") == 0


def test_interrupt_stop_sdk_error_classified_before_cleanup_motion(
    armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Structured ArmCommandRejected(COLLISION_HOLD) during interrupt stop is classified, blocking cleanup motion."""
    _setup_arm(armd)

    orig_move = ArmSession.move_to_pose
    scan_calls = 0

    def interrupt_during_scan(self: ArmSession, *args: Any, **kwargs: Any) -> Any:
        nonlocal scan_calls
        scan_calls += 1
        if scan_calls == 1:
            armd.commands.append("/api/v1/action/move_to_pose")
            raise KeyboardInterrupt
        return orig_move(self, *args, **kwargs)

    def stop_rejected_collision(self: ArmSession) -> Any:
        armd.commands.append("/api/v1/motion/stop")
        raise ArmCommandRejected({"code": "COLLISION_HOLD", "message": "collision hold active"})

    monkeypatch.setattr(ArmSession, "move_to_pose", interrupt_during_scan)
    monkeypatch.setattr(ArmSession, "stop", stop_rejected_collision)

    owner = ArmOwnership(
        armd.client,
        scan_pose="scan",
        scan_positions=SCAN_POSITIONS,
        speed_scale=0.3,
        scan_pose_tol_rad=0.05,
        client_id_prefix="rebot-s2r-eval-int-stop",
    )
    out = tmp_path / "int_stop_err.json"
    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=1),
        policy_spec="sine:0:0.02:2.0",
        out_path=out,
        client=armd.client,
        policy=_HoldPolicy(),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        ownership=owner,
    )

    assert owner.state == OwnershipState.FAULTED
    assert report["aborted"] is True
    assert report["abort_reason"] == "collision_hold"
    assert report["trials"][0]["safety_fault"] is True
    assert armd.commands.count("/api/v1/action/move_to_pose") == 1
    assert armd.commands.count("/api/v1/motion/unload") == 0


def _make_valid_onnx_and_gate(tmp_path: Path) -> tuple[Path, Path, Path]:
    pol_dir = scaffold_onnx_policy(
        tmp_path / "pol_gate",
        policy_id="pol_gate",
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
    (pol_dir / "model.onnx").write_bytes(
        build_linear_onnx_bytes(
            "observation.state", "action", np.eye(7, dtype=np.float32), np.zeros(7, dtype=np.float32)
        )
    )

    pol_sha = compute_policy_digest(pol_dir)
    shadow_path = tmp_path / "shadow.json"
    shadow_payload = {
        "schema_version": SHADOW_EVIDENCE_SCHEMA_VERSION,
        "run_id": "shadow-001",
        "policy": "onnx:pol_gate",
        "policy_sha256": pol_sha,
        "profile_id": "rebot-b601dm",
        "canonical_profile_id": "b601dm",
        "follower": "mock",
        "dry_run": True,
        "fps": 20,
        "steps": 10,
        "duration_s": 0.5,
        "ok": True,
        "reason": "max_steps",
        "limit_clipped_frames": 0,
        "violations": [],
        "shadow_run_passed": True,
    }
    shadow_bytes = json.dumps(shadow_payload, indent=2).encode("utf-8")
    shadow_path.write_bytes(shadow_bytes)
    shadow_sha = hashlib.sha256(shadow_bytes).hexdigest()

    gate_path = tmp_path / "gate.json"
    gate_payload = {
        "schema_version": RELEASE_GATE_SCHEMA_VERSION,
        "authorization_tier": "supervised_first_run",
        "policy_sha256": pol_sha,
        "scene_id": "module_assembly",
        "tool_id": "default",
        "profile_id": "b601dm",
        "calibration_digest": EMPTY_CALIBRATION_DIGEST,
        "runner_config": {
            "fps": 20,
            "max_speed_scale": 0.3,
            "unit_mode": "rad",
            "action_space": "joint_positions",
        },
        "sim_eval": {
            "seeds_total": 10,
            "seeds_passed": 9,
            "min_success_rate": 0.9,
            "collisions": 0,
            "keepout_violations": 0,
        },
        "prerequisites": {
            "calibration_verified": True,
            "power_cut_witnessed": True,
            "shadow_run_passed": True,
            "shadow_evidence_sha256": shadow_sha,
        },
    }
    gate_path.write_text(json.dumps(gate_payload, indent=2), encoding="utf-8")
    return pol_dir, gate_path, shadow_path


def test_per_trial_release_gate_revalidated_before_each_scan(armd: Any, tmp_path: Path) -> None:
    """Revoking release gate during trial-1 reset prompt blocks trial-1 scan motion completely."""
    _setup_arm(armd)
    pol_dir, gate_path, shadow_path = _make_valid_onnx_and_gate(tmp_path)
    out = tmp_path / "gate_reval.json"
    trial1_pre_acquires: list[int] = []
    trial1_pre_moves: list[int] = []

    def confirm_reset(trial: Any, _cfg: Any) -> bool:
        if trial.trial_index == 1:
            trial1_pre_acquires.append(len(armd.acquires))
            trial1_pre_moves.append(armd.commands.count("/api/v1/action/move_to_pose"))
            # Revoke the release gate on disk before trial 1 scan motion begins.
            bad = json.loads(gate_path.read_text(encoding="utf-8"))
            bad["policy_sha256"] = "0" * 64
            gate_path.write_text(json.dumps(bad), encoding="utf-8")
        return True

    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=2),
        policy_spec=str(pol_dir),
        out_path=out,
        client=armd.client,
        fps=20,
        horizon_steps=4,
        speed_scale=0.3,
        ramp_seconds=0.0,
        release_gate=gate_path,
        shadow_evidence=shadow_path,
        scene_id="module_assembly",
        tool_id="default",
        operator_present=True,
        auto_confirm=False,
        confirm_reset_fn=confirm_reset,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
    )

    assert report["completed"] is False
    assert report["aborted"] is True
    assert len(report["trials"]) == 2
    assert report["trials"][0]["status"] == "evaluated"
    assert report["trials"][1]["status"] == "aborted"
    # Zero new lease acquisitions or scan moves for trial 1 after gate became invalid.
    assert len(armd.acquires) == trial1_pre_acquires[0]
    assert armd.commands.count("/api/v1/action/move_to_pose") == trial1_pre_moves[0]


def test_parked_idle_arm_reported_as_parked_success(armd: Any) -> None:
    """Torque-off Idle after a successful park is reported as parked=True, not park_failed."""
    _setup_arm(armd)
    owner = ArmOwnership(
        armd.client,
        scan_pose="scan",
        scan_positions=SCAN_POSITIONS,
        speed_scale=0.3,
        scan_pose_tol_rad=0.05,
        client_id_prefix="rebot-s2r-eval-idle-ok",
    )
    owner.prepare_scan_pose()
    assert owner._session is not None
    # Park the arm so armd settles into torque-off Idle while this session still holds the lease.
    owner._session.unload(wait=True, timeout=10.0)
    assert armd.state == "Idle" and armd.is_torqued is False

    outcome = owner.finish("trial_done", park=True)
    assert outcome.requested is True
    assert outcome.parked is True
    assert outcome.terminal_reason is None
    assert owner.state == OwnershipState.RELEASED


def test_camera_startup_interrupt_writes_abort_report_and_replaces_stale(
    armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIGINT during camera startup writes an abort report atomically, replacing any stale file."""
    _setup_arm(armd)
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    out = tmp_path / "stale_report.json"
    out.write_text(json.dumps({"stale": True, "completed": True}) + "\n", encoding="utf-8")

    class _InterruptedCamera:
        def __init__(self, _url: str) -> None:
            pass

        def start(self) -> None:
            os.kill(os.getpid(), signal.SIGINT)

        def close(self) -> None:
            pass

    monkeypatch.setattr("rebot_companion.s2r.eval_real.CameraStream", _InterruptedCamera)
    try:
        report = run_eval_real(
            placements_path=_write_placements(tmp_path / "p.json", repeats=1),
            policy_spec="sine:0:0.02:2.0",
            out_path=out,
            client=armd.client,
            policy=_HoldPolicy(),
            camera_host="127.0.0.1",
            fps=20,
            horizon_steps=4,
            ramp_seconds=0.0,
            auto_confirm=True,
        )
    except KeyboardInterrupt as exc:
        pytest.fail(f"camera startup interrupt escaped instead of writing abort report: {exc!r}")

    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "interrupted"
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert "stale" not in disk
    assert disk == report
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm
    assert armd.acquires == []


def test_second_signal_during_delegated_runner_cleanup_is_shielded(
    armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First SIGINT cancels PolicyRunner; second/third signals during delegated stop() are shielded."""
    _setup_arm(armd)
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)

    entered_step1 = threading.Event()
    cleanup_stop_completed = threading.Event()

    class _SlowPolicy(Policy):
        name = "slow_sig_s2r4"
        fps = 20

        def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray:
            if step >= 1:
                entered_step1.set()
                time.sleep(0.05)
            return np.asarray(obs["observation.state"], dtype=np.float64)

    orig_stop = ArmSession.stop
    stop_calls = 0

    def stop_with_second_signal(self: ArmSession) -> Any:
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 1:
            # Deliver second & third signals inside PolicyRunner's delegated end_stream() cleanup.
            os.kill(os.getpid(), signal.SIGINT)
            os.kill(os.getpid(), signal.SIGTERM)
            ack = orig_stop(self)
            cleanup_stop_completed.set()
            return ack
        return orig_stop(self)

    monkeypatch.setattr(ArmSession, "stop", stop_with_second_signal)

    def send_first_sigint() -> None:
        if entered_step1.wait(5.0):
            os.kill(os.getpid(), signal.SIGINT)

    t = threading.Thread(target=send_first_sigint, daemon=True)
    t.start()
    out = tmp_path / "delegated_sig.json"
    try:
        try:
            report = run_eval_real(
                placements_path=_write_placements(tmp_path / "p.json", repeats=1),
                policy_spec="sine:0:0.02:2.0",
                out_path=out,
                client=armd.client,
                policy=_SlowPolicy(),
                fps=20,
                horizon_steps=200,
                max_seconds=10.0,
                ramp_seconds=0.0,
                auto_confirm=True,
            )
        except KeyboardInterrupt as exc:
            pytest.fail(f"second signal during delegated cleanup escaped: {exc!r}")
    finally:
        t.join(timeout=3.0)

    assert cleanup_stop_completed.is_set()
    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "interrupted"
    assert report["trials"][0]["park"]["parked"] is True
    assert json.loads(out.read_text(encoding="utf-8")) == report
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm


def test_lease_loss_during_close_aborts_trial_unscored_and_stops_run(
    armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """r4 blocker: lease_lost recorded while close() waits for release aborts trial unscored and stops run."""
    _setup_arm(armd)
    orig_request = ArmSession._request
    preempted = threading.Event()

    def preempt_during_release(self: ArmSession, kind: str, *args: Any, **kwargs: Any) -> Any:
        if (
            kind == "lease_released"
            and self.client_id.startswith("rebot-s2r-eval-close-loss")
            and not preempted.is_set()
        ):
            other = ArmSession(armd.client, client_id="competing-during-close", force=True, safe_exit="off").open()
            try:
                deadline = time.monotonic() + 3.0
                while self.lease_lost is None and time.monotonic() < deadline:
                    time.sleep(0.01)
            finally:
                other.close()
            assert armd.lease is None
            preempted.set()
        return orig_request(self, kind, *args, **kwargs)

    monkeypatch.setattr(ArmSession, "_request", preempt_during_release)

    owner = ArmOwnership(
        armd.client,
        scan_pose="scan",
        scan_positions=SCAN_POSITIONS,
        speed_scale=0.3,
        scan_pose_tol_rad=0.05,
        client_id_prefix="rebot-s2r-eval-close-loss",
    )
    out = tmp_path / "close_loss.json"
    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=2),
        policy_spec="sine:0:0.02:2.0",
        out_path=out,
        client=armd.client,
        policy=_HoldPolicy(),
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
        ownership=owner,
    )

    assert preempted.is_set()
    assert owner.state == OwnershipState.LOST
    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "lease_lost"
    assert report["denominators"] == {
        "planned": 2,
        "attempted": 1,
        "evaluated": 0,
        "early_stop": 0,
        "invalid": 0,
        "aborted": 1,
    }
    assert len(report["trials"]) == 1
    assert report["trials"][0]["status"] == "aborted"
    assert report["trials"][0]["valid"] is False
    assert "grasped" not in report["trials"][0]
    assert len(_eval_acquires(armd, "rebot-s2r-eval-close-loss")) == 1
    assert json.loads(out.read_text(encoding="utf-8")) == report


def test_initial_preflight_failure_writes_abort_report_and_raises(armd: Any, tmp_path: Path) -> None:
    """r4 item 2a: initial preflight runs inside the run boundary and replaces stale report with abort."""
    _setup_arm(armd)
    pol_dir, gate_path, _shadow_path = _make_valid_onnx_and_gate(tmp_path)
    gate_path.write_text("{corrupt-json", encoding="utf-8")
    out = tmp_path / "preflight_abort.json"
    out.write_text(json.dumps({"stale": True, "completed": True}) + "\n", encoding="utf-8")

    with pytest.raises(S2REvalError):
        run_eval_real(
            placements_path=_write_placements(tmp_path / "p.json", repeats=1),
            policy_spec=str(pol_dir),
            out_path=out,
            client=armd.client,
            fps=20,
            horizon_steps=4,
            release_gate=gate_path,
            operator_present=True,
            auto_confirm=True,
        )

    assert armd.acquires == []
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert "stale" not in disk
    assert disk["completed"] is False
    assert disk["aborted"] is True


def test_initial_observation_interrupt_writes_abort_report(
    armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """r4 item 2b: SIGINT during initial safety observation is covered by SignalGuard and writes abort report."""
    _setup_arm(armd)
    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    out = tmp_path / "init_obs_int.json"
    out.write_text(json.dumps({"stale": True, "completed": True}) + "\n", encoding="utf-8")

    owner = ArmOwnership(
        armd.client,
        scan_pose="scan",
        scan_positions=SCAN_POSITIONS,
        speed_scale=0.3,
        scan_pose_tol_rad=0.05,
        client_id_prefix="rebot-s2r-eval-init-obs",
    )
    monkeypatch.setattr(owner, "read_safety_observation", lambda: os.kill(os.getpid(), signal.SIGINT))

    try:
        report = run_eval_real(
            placements_path=_write_placements(tmp_path / "p.json", repeats=1),
            policy_spec="sine:0:0.02:2.0",
            out_path=out,
            client=armd.client,
            policy=_HoldPolicy(),
            fps=20,
            horizon_steps=4,
            ramp_seconds=0.0,
            auto_confirm=True,
            ownership=owner,
        )
    except KeyboardInterrupt as exc:
        pytest.fail(f"initial observation interrupt escaped instead of writing abort report: {exc!r}")

    assert report["completed"] is False
    assert report["aborted"] is True
    assert report["abort_reason"] == "interrupted"
    disk = json.loads(out.read_text(encoding="utf-8"))
    assert "stale" not in disk
    assert disk == report
    assert signal.getsignal(signal.SIGINT) is orig_sigint
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm
    assert armd.acquires == []


def test_camera_close_error_preserves_final_report_and_records_field(
    armd: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """r4 item 2c: camera close() failure does not overwrite final report; records error in extra field."""
    _setup_arm(armd)
    out = tmp_path / "cam_close_err.json"

    class _ExplodingCloseCamera:
        def __init__(self, _url: str) -> None:
            pass

        def start(self) -> None:
            pass

        def wait_first(self, _timeout: float) -> None:
            pass

        def latest(self) -> tuple[float, np.ndarray]:
            return time.monotonic(), np.full((16, 16, 3), 100, dtype=np.uint8)

        def close(self) -> None:
            raise RuntimeError("v4l2 close boom")

    monkeypatch.setattr("rebot_companion.s2r.eval_real.CameraStream", _ExplodingCloseCamera)
    report = run_eval_real(
        placements_path=_write_placements(tmp_path / "p.json", repeats=1),
        policy_spec="sine:0:0.02:2.0",
        out_path=out,
        client=armd.client,
        policy=_HoldPolicy(),
        camera_host="127.0.0.1",
        fps=20,
        horizon_steps=4,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
    )

    assert report["completed"] is True
    assert report["aborted"] is False
    assert report["abort_reason"] is None
    assert report["denominators"]["evaluated"] == 1
    assert "v4l2 close boom" in str(report.get("camera_close_error", ""))
    assert json.loads(out.read_text(encoding="utf-8")) == report


def test_programmatic_ownership_speed_mismatch_refused_before_motion(armd: Any, tmp_path: Path) -> None:
    """r4 item 3: programmatic ownership.speed_scale must match validated runner speed_scale."""
    _setup_arm(armd)
    placements = _write_placements(tmp_path / "p.json", repeats=1)

    fast_owner = ArmOwnership(
        armd.client,
        scan_pose="scan",
        scan_positions=SCAN_POSITIONS,
        speed_scale=0.8,
        scan_pose_tol_rad=0.05,
        client_id_prefix="rebot-s2r-eval-spd-mismatch",
    )
    with pytest.raises(S2REvalError, match="speed_scale"):
        run_eval_real(
            placements_path=placements,
            policy_spec="sine:0:0.02:2.0",
            out_path=tmp_path / "mismatch.json",
            client=armd.client,
            policy=_HoldPolicy(),
            fps=20,
            horizon_steps=4,
            ramp_seconds=0.0,
            speed_scale=0.3,
            allow_fast=False,
            auto_confirm=True,
            rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
            ownership=fast_owner,
        )
    assert armd.acquires == []
    assert "/api/v1/torque" not in armd.commands
    assert "/api/v1/action/move_to_pose" not in armd.commands

    # Matching speed above 0.5 cap is still rejected without --allow-fast, and allowed with allow_fast=True.
    with pytest.raises(S2REvalError, match="--allow-fast"):
        run_eval_real(
            placements_path=placements,
            policy_spec="sine:0:0.02:2.0",
            out_path=tmp_path / "cap.json",
            client=armd.client,
            policy=_HoldPolicy(),
            speed_scale=0.8,
            allow_fast=False,
            auto_confirm=True,
            ownership=fast_owner,
        )
    assert armd.acquires == []

    report = run_eval_real(
        placements_path=placements,
        policy_spec="sine:0:0.02:2.0",
        out_path=tmp_path / "fast_ok.json",
        client=armd.client,
        policy=_HoldPolicy(),
        fps=20,
        horizon_steps=4,
        speed_scale=0.8,
        allow_fast=True,
        ramp_seconds=0.0,
        auto_confirm=True,
        rubric_fn=lambda _t, _h: {"grasp": True, "mate": True, "latch": True, "final_xy_err_mm": 2.0},
        ownership=fast_owner,
    )
    assert report["completed"] is True
    assert report["limits"]["speed_scale"] == 0.8
    assert report["limits"]["allow_fast"] is True
