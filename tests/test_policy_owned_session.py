"""Tests for PolicyRunner borrowed-session (``owned_session=``) injection."""

from __future__ import annotations

import copy
import inspect
import os
import signal
import threading
import time

import numpy as np
import pytest
from fake_armd import HOME

from rebot.client import ArmdClient, ArmSession, JointLimit
from rebot.errors import ArmConnectionError, LeaseError
from rebot.session_evidence import (
    EVIDENCE_COLLISION,
    EVIDENCE_LEASE_LOST,
    EVIDENCE_SERVO_REJECT,
    EVIDENCE_UNCONFIRMED_STOP,
)
from rebot_companion.policy_runner import Policy, PolicyRunner, RunnerError, SinePolicy


class _HoldPolicy(Policy):
    name = "hold_borrowed"
    fps = 20

    def select(self, obs, step, t):
        return np.array(obs["observation.state"], dtype=float)


def _open_armed_owner_session(
    armd,
    *,
    client_id: str = "owner-eval",
    obs_hz: int | None = 50,
    send_timeout: float = 1.0,
    torque: bool = True,
) -> ArmSession:
    s = ArmSession(
        armd.client,
        client_id=client_id,
        safe_exit="off",
        obs_hz=obs_hz,
        send_timeout=send_timeout,
    ).open()
    if torque:
        s.torque(True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            obs = s.wait_for_observation(1.0)
            if obs.is_torqued and obs.is_operational:
                break
    return s


def test_owned_session_is_keyword_only_and_rejects_shadow_mode(armd):
    armd.devplat = True
    param = inspect.signature(PolicyRunner.__init__).parameters["owned_session"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None

    s = _open_armed_owner_session(armd)
    try:
        with pytest.raises(RunnerError, match="dry_run"):
            PolicyRunner(armd.client, _HoldPolicy(), dry_run=True, owned_session=s)
    finally:
        s.close()


def test_borrowed_mode_zero_open_enable_unload_close_calls(armd, monkeypatch):
    armd.devplat = True
    s = _open_armed_owner_session(armd)
    try:
        orig_gen = s.generation
        assert orig_gen is not None
        assert len(armd.acquires) == 1

        counts = {"open": 0, "torque": 0, "unload": 0, "close": 0}
        orig_open = ArmSession.open
        orig_torque = ArmSession.torque
        orig_unload = ArmSession.unload
        orig_close = ArmSession.close

        def count_open(self, *a, **kw):
            counts["open"] += 1
            return orig_open(self, *a, **kw)

        def count_torque(self, *a, **kw):
            counts["torque"] += 1
            return orig_torque(self, *a, **kw)

        def count_unload(self, *a, **kw):
            counts["unload"] += 1
            return orig_unload(self, *a, **kw)

        def count_close(self, *a, **kw):
            counts["close"] += 1
            return orig_close(self, *a, **kw)

        monkeypatch.setattr(ArmSession, "open", count_open)
        monkeypatch.setattr(ArmSession, "torque", count_torque)
        monkeypatch.setattr(ArmSession, "unload", count_unload)
        monkeypatch.setattr(ArmSession, "close", count_close)

        runner = PolicyRunner(
            armd.client,
            SinePolicy(0, 0.05, 1.0),
            max_seconds=0.35,
            park=True,
            owned_session=s,
        )
        res = runner.run()

        assert res.ok is True, res
        assert res.frames > 0
        assert res.parked is False
        assert counts == {"open": 0, "torque": 0, "unload": 0, "close": 0}
        assert len(armd.acquires) == 1
        assert "/api/v1/motion/stop" in armd.commands
        assert "/api/v1/motion/unload" not in armd.commands
        assert runner.last_stop_outcome is not None
        assert runner.last_stop_outcome.stop_acked is True

        # Owner still holds the same open session and lease after runner returns.
        assert s.has_lease is True
        assert s.generation == orig_gen
        assert s.closed_reason is None
        assert armd.state == "Armed" and armd.is_torqued is True
        snap = s.control_snapshot()
        assert snap.has_lease is True
        assert snap.has_failure_evidence is False

        # Restore methods so owner can unload and close cleanly.
        monkeypatch.undo()
        s.unload(wait=True, timeout=10.0)
        assert armd.state == "Idle" and armd.is_torqued is False
    finally:
        monkeypatch.undo()
        s.close()


def test_borrowed_mode_refuses_param_mismatches_and_invalid_states(armd):
    armd.devplat = True

    # 1. send_timeout > 1.0 s refused
    s_slow = _open_armed_owner_session(armd, send_timeout=10.0, obs_hz=50)
    try:
        with pytest.raises(RunnerError, match="send_timeout"):
            PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.2, owned_session=s_slow).run()
    finally:
        s_slow.close()

    # 2. obs_hz None refused
    s_no_hz = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=None)
    try:
        with pytest.raises(RunnerError, match="obs_hz"):
            PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.2, owned_session=s_no_hz).run()
    finally:
        s_no_hz.close()

    # 3. obs_hz < 50 refused
    s_low_hz = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=20)
    try:
        with pytest.raises(RunnerError, match="obs_hz"):
            PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.2, owned_session=s_low_hz).run()
    finally:
        s_low_hz.close()

    # 4. obs_hz=50 refused when runner requests servo_hz=60 (obs_hz=60)
    s_50 = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        with pytest.raises(RunnerError, match="obs_hz"):
            PolicyRunner(armd.client, _HoldPolicy(), servo_hz=60.0, max_seconds=0.2, owned_session=s_50).run()
    finally:
        s_50.close()

    # 5. different client refused
    other_client = ArmdClient(armd.url, transport=armd.transport)
    s_ok = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        with pytest.raises(RunnerError, match="ArmdClient"):
            PolicyRunner(other_client, _HoldPolicy(), max_seconds=0.2, owned_session=s_ok).run()
    finally:
        s_ok.close()

    # 6. unopened session refused (never opens it)
    s_unopened = ArmSession(armd.client, safe_exit="off", obs_hz=50, send_timeout=1.0)
    with pytest.raises(RunnerError, match="not open"):
        PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.2, owned_session=s_unopened).run()
    assert s_unopened._ws is None


def test_borrowed_mode_refuses_unarmed_session_without_enabling_torque(armd):
    armd.devplat = True
    assert armd.state == "Idle" and armd.is_torqued is False
    s_idle = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50, torque=False)
    try:
        with pytest.raises(RunnerError, match="not armed/torqued"):
            PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.2, owned_session=s_idle).run()
        assert "/api/v1/torque" not in armd.commands
        assert s_idle.has_lease is True
        assert s_idle.closed_reason is None
    finally:
        s_idle.close()


def test_borrowed_mode_final_frame_rejection_reported_and_slot_cleared(armd, monkeypatch):
    armd.devplat = True
    s = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        runner = PolicyRunner(
            armd.client,
            _HoldPolicy(),
            max_seconds=2.0,
            owned_session=s,
        )
        orig_servo = s.servo
        servo_calls = 0

        def reject_on_final_frame(positions):
            nonlocal servo_calls
            servo_calls += 1
            # Reject this single frame on armd, then stop the runner immediately so servo()
            # is never called again before end_stream() runs its stop-ACK barrier.
            armd.motion_gate = lambda targets, servo=False: (409, "WORKSPACE_VIOLATION") if servo else None
            orig_servo(positions)
            runner._stop.set()
            runner._wake.set()
            with runner._reason_lock:
                if not runner.result.reason:
                    runner.result.reason = "max_steps"
                    runner.result.detail = "1 steps"

        monkeypatch.setattr(s, "servo", reject_on_final_frame)
        res = runner.run()

        assert servo_calls == 1, "must test rejection after the very last servo() call"
        assert res.ok is False
        assert res.reason == "servo_rejected", res
        assert "WORKSPACE_VIOLATION" in res.detail
        assert runner.last_stop_outcome is not None
        assert runner.last_stop_outcome.stop_acked is True
        assert runner.last_stop_outcome.servo_error is not None
        assert runner.last_stop_outcome.servo_error["code"] == "WORKSPACE_VIOLATION"

        # _servo_error slot has been drained/cleared so a subsequent stream on the same session
        # does not spuriously raise the previous policy's rejection.
        assert s.consume_servo_error() is None
        armd.motion_gate = lambda targets, servo=False: None
        monkeypatch.undo()
        s.servo(HOME)
        s.stop()

        # Sticky evidence still records the rejection for the owner.
        snap = s.control_snapshot()
        ev = snap.first_of(EVIDENCE_SERVO_REJECT)
        assert ev is not None
        assert ev.code == "WORKSPACE_VIOLATION"
    finally:
        monkeypatch.undo()
        s.close()


def test_borrowed_mode_late_lease_loss_after_runner_last_check_visible_to_owner(armd, monkeypatch):
    armd.devplat = True
    s = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        orig_gen = s.generation
        assert orig_gen is not None
        orig_finish = PolicyRunner._finish
        preempted = threading.Event()

        def finish_then_late_preempt(self):
            orig_finish(self)
            # Deliver lease_lost strictly AFTER the runner's final end_stream check,
            # then release the competing holder so armd's lease is free again.
            other = ArmSession(armd.client, client_id="competing-cockpit", force=True, safe_exit="off").open()
            try:
                deadline = time.monotonic() + 3.0
                while s.lease_lost is None and time.monotonic() < deadline:
                    time.sleep(0.01)
            finally:
                other.close()
            preempted.set()

        monkeypatch.setattr(PolicyRunner, "_finish", finish_then_late_preempt)

        runner = PolicyRunner(
            armd.client,
            _HoldPolicy(),
            max_seconds=0.3,
            owned_session=s,
        )
        res = runner.run()
        assert preempted.is_set()
        assert res.ok is True, res

        # Only owner (1) + competing preemptor (1); runner never acquired a lease.
        assert len(armd.acquires) == 2

        # Late lease loss stays visible in owner's control_snapshot even though RunResult.ok was True.
        snap = s.control_snapshot()
        assert snap.has_lease is False
        assert snap.has_loss is True
        ev = snap.first_of(EVIDENCE_LEASE_LOST)
        assert ev is not None
        assert ev.generation == orig_gen

        # Follow-on actuator commands on the owner's session fail closed without motion.
        monkeypatch.undo()
        with pytest.raises(LeaseError):
            s.unload(wait=True, timeout=5.0)
        assert "/api/v1/motion/unload" not in armd.commands
    finally:
        monkeypatch.undo()
        s.close()


def test_borrowed_mode_stuck_sender_escalates_to_rest_estop(armd, monkeypatch):
    armd.devplat = True
    s = _open_armed_owner_session(armd, send_timeout=0.1, obs_hz=50)
    release_send = threading.Event()
    entered_send = threading.Event()
    try:
        def stuck_servo(_positions):
            entered_send.set()
            release_send.wait(5.0)

        monkeypatch.setattr(s, "servo", stuck_servo)

        runner = PolicyRunner(
            armd.client,
            _HoldPolicy(),
            max_seconds=0.15,
            send_timeout_s=0.1,
            sender_join_s=0.2,
            owned_session=s,
        )
        res = runner.run()
        assert entered_send.is_set()
        assert "e-stop sent" in res.park_detail
        assert armd.state == "EStop"

        # Session was not closed by runner, and unconfirmed_stop evidence was recorded.
        assert s.closed_reason is None
        snap = s.control_snapshot()
        ev = snap.first_of(EVIDENCE_UNCONFIRMED_STOP)
        assert ev is not None
        assert ev.source == "policy_session.sender_stuck"
    finally:
        release_send.set()
        monkeypatch.undo()
        s.close()


def test_borrowed_teardown_runs_end_stream_after_begin_stream_on_alignment_refusal(armd):
    """Major 1a: once begin_stream succeeds, pre-stream alignment refusal still invokes end_stream."""
    armd.devplat = True
    s = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        armd.commands.clear()

        class _BigJumpPolicy(Policy):
            name = "big_jump"
            fps = 20

            def select(self, obs, step, t):
                target = np.array(obs["observation.state"], dtype=float)
                target[0] += 1.5  # exceeds max_start_gap_rad=0.5
                return target

        runner = PolicyRunner(
            armd.client,
            _BigJumpPolicy(),
            max_seconds=0.5,
            max_start_gap_rad=0.5,
            owned_session=s,
        )
        with pytest.raises(RunnerError, match="start alignment gap"):
            runner.run()

        assert runner.last_stop_outcome is not None
        assert runner.last_stop_outcome.stop_acked is True
        assert runner.last_stop_outcome.confirmed is True
        assert "/api/v1/motion/stop" in armd.commands
        assert "/api/v1/motion/unload" not in armd.commands
        assert s.has_lease is True
    finally:
        s.close()


def test_borrowed_end_stream_drains_only_after_ack_and_fails_on_unconfirmed_handoff(armd, monkeypatch):
    """Major 1b: skipped/failed stop leaves _servo_error undrained, records unconfirmed_stop, RunResult.ok=False."""
    armd.devplat = True

    # Case A: telemetry timeout in end_stream skips stop() -> no drain, unconfirmed_stop recorded, ok=False.
    s1 = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        runner = PolicyRunner(armd.client, _HoldPolicy(), max_seconds=2.0, owned_session=s1)
        orig_servo = s1.servo
        orig_wait = s1.wait_for_observation
        fail_end_wait = False

        def servo_then_stop(positions):
            nonlocal fail_end_wait
            armd.motion_gate = lambda targets, servo=False: (409, "MOTION_BUSY") if servo else None
            orig_servo(positions)
            # Wait briefly so servo_reject arrives in _servo_error before teardown skips stop().
            deadline = time.monotonic() + 1.0
            while s1._servo_error is None and time.monotonic() < deadline:
                time.sleep(0.01)
            fail_end_wait = True
            runner._stop.set()
            runner._wake.set()
            with runner._reason_lock:
                if not runner.result.reason:
                    runner.result.reason = "max_steps"
                    runner.result.detail = "1 steps"

        def wait_maybe_timeout(timeout=2.0):
            if fail_end_wait:
                raise ArmConnectionError("No telemetry from armd")
            return orig_wait(timeout)

        monkeypatch.setattr(s1, "servo", servo_then_stop)
        monkeypatch.setattr(s1, "wait_for_observation", wait_maybe_timeout)
        res = runner.run()

        assert res.ok is False, res
        assert res.reason == "unconfirmed_stop", res
        assert s1._servo_error is not None, "_servo_error must not be drained without stop ACK"
        assert s1.control_snapshot().first_of(EVIDENCE_UNCONFIRMED_STOP) is not None
    finally:
        armd.motion_gate = lambda targets, servo=False: None
        monkeypatch.undo()
        s1.close()

    # Case B: stop ACK arrives, but post-ACK feedback never settles (stays Moving) -> unconfirmed_stop, ok=False.
    s2 = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        orig_stop = s2.stop

        def stop_then_keep_moving():
            ack = orig_stop()
            with armd.lock:
                armd.state = "Moving"
            return ack

        monkeypatch.setattr(s2, "stop", stop_then_keep_moving)
        runner2 = PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.2, owned_session=s2)
        res2 = runner2.run()

        assert runner2.last_stop_outcome is not None
        assert runner2.last_stop_outcome.stop_acked is True
        assert runner2.last_stop_outcome.confirmed is False
        assert res2.ok is False, res2
        assert res2.reason == "unconfirmed_stop", res2
        assert s2.control_snapshot().first_of(EVIDENCE_UNCONFIRMED_STOP) is not None
    finally:
        with armd.lock:
            armd.state = "Armed"
        monkeypatch.undo()
        s2.close()


def test_request_cancel_is_signal_safe_and_handles_repeated_signals(armd, monkeypatch):
    """Major 2: request_cancel never calls Event.set(); repeated signals during blocked inference and cleanup."""
    armd.devplat = True
    s = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        # Part 1: request_cancel() must NOT call threading.Event.set().
        r_check = PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.5, owned_session=s)

        def forbid_event_set(self):
            pytest.fail("Event.set() must not be called directly inside request_cancel()")

        monkeypatch.setattr(r_check._stop, "set", lambda: forbid_event_set(r_check._stop))
        monkeypatch.setattr(r_check._wake, "set", lambda: forbid_event_set(r_check._wake))
        r_check.request_cancel()
        monkeypatch.undo()

        # Part 2: Real POSIX signal handler calling request_cancel() repeatedly during blocked inference
        # and again during cleanup (stop).
        entered_blocked_infer = threading.Event()
        release_blocked_infer = threading.Event()
        cleanup_signals_sent = threading.Event()
        signals_received = 0

        class _BlockingPolicy(Policy):
            name = "blocking_infer"
            fps = 20

            def select(self, obs, step, t):
                if step >= 1:
                    entered_blocked_infer.set()
                    release_blocked_infer.wait(10.0)
                return np.array(obs["observation.state"], dtype=float)

        runner = PolicyRunner(
            armd.client,
            _BlockingPolicy(),
            max_seconds=10.0,
            stall_s=10.0,
            owned_session=s,
        )

        orig_stop = s.stop

        def stop_with_cleanup_signals():
            os.kill(os.getpid(), signal.SIGUSR1)
            time.sleep(0.02)
            os.kill(os.getpid(), signal.SIGUSR1)
            cleanup_signals_sent.set()
            return orig_stop()

        monkeypatch.setattr(s, "stop", stop_with_cleanup_signals)

        def on_sigusr1(_signum, _frame):
            nonlocal signals_received
            signals_received += 1
            runner.request_cancel()

        prev_handler = signal.signal(signal.SIGUSR1, on_sigusr1)

        def send_infer_signals():
            assert entered_blocked_infer.wait(5.0)
            for _ in range(3):
                os.kill(os.getpid(), signal.SIGUSR1)
                time.sleep(0.02)

        sig_thread = threading.Thread(target=send_infer_signals, daemon=True)
        sig_thread.start()
        t0 = time.monotonic()
        try:
            res = runner.run()
        finally:
            release_blocked_infer.set()
            sig_thread.join(timeout=2.0)
            signal.signal(signal.SIGUSR1, prev_handler)

        elapsed = time.monotonic() - t0
        assert elapsed < 3.0, f"blocked inference was not woken promptly by request_cancel ({elapsed:.2f}s)"
        assert res.reason == "interrupted", res
        assert cleanup_signals_sent.is_set()
        assert signals_received >= 5
        assert runner.last_stop_outcome is not None
        assert runner.last_stop_outcome.stop_acked is True
        assert runner.last_stop_outcome.confirmed is True
    finally:
        monkeypatch.undo()
        s.close()


def test_borrowed_mode_refuses_same_dof_schema_mismatches(armd):
    """Major 3a: same-DOF schema mismatches (gripper_joint, limits, servo_max_lead_rad) are refused."""
    armd.devplat = True
    s = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        orig_schema = s.schema()
        assert orig_schema.dof == 7

        # Mismatch 1: same DOF (7) but different gripper_joint
        bad_gripper = copy.deepcopy(orig_schema)
        bad_gripper.gripper_joint = 5
        s.set_schema(bad_gripper)
        with pytest.raises(RunnerError, match="gripper_joint"):
            PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.2, owned_session=s).run()

        # Mismatch 2: same DOF (7) and gripper_joint, but different joint limits
        bad_limits = copy.deepcopy(orig_schema)
        bad_limits.limits[0] = JointLimit("joint_1", -1.0, 1.0, 2.0, 5.0)
        s.set_schema(bad_limits)
        with pytest.raises(RunnerError, match="limits"):
            PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.2, owned_session=s).run()

        # Mismatch 3: same DOF (7) and limits, but different servo_max_lead_rad
        bad_lead = copy.deepcopy(orig_schema)
        bad_lead.servo_max_lead_rad = 0.05
        s.set_schema(bad_lead)
        with pytest.raises(RunnerError, match="servo_max_lead_rad"):
            PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.2, owned_session=s).run()
    finally:
        s.close()


def test_borrowed_mode_consults_sticky_evidence_at_start_and_io_reset(armd):
    """Major 3b: transient collision (now healthy telemetry) still blocks start and borrowed IO reset."""
    armd.devplat = True
    armd.collision_cfg["enabled"] = True

    # Part 1: transient collision before run -> healthy telemetry -> begin_stream must refuse.
    s1 = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        armd.trip_collision(joint=2, residual_nm=7.2, resume_after_s=0.1)
        deadline = time.monotonic() + 3.0
        while s1.control_snapshot().first_of(EVIDENCE_COLLISION) is None and time.monotonic() < deadline:
            time.sleep(0.01)
        # Wait for collision hold to auto-resume so live obs is healthy again.
        while time.monotonic() < deadline:
            obs = s1.latest_observation()
            if obs is not None and not (obs.collision and obs.collision.get("active")):
                break
            time.sleep(0.01)
        assert s1.control_snapshot().first_of(EVIDENCE_COLLISION) is not None

        with pytest.raises(RunnerError, match="evidence|collision|fault"):
            PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.2, owned_session=s1).run()
    finally:
        s1.close()

    # Part 2: transient collision recorded during run (then cleared before IO reset) -> skip IO reset.
    s2 = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        io_events: list[dict] = []

        class _IOPolicy(Policy):
            name = "io_sticky"
            fps = 20

            def __init__(self) -> None:
                self.last_io_updates: dict = {}

            def select(self, obs, step, t):
                if step == 0:
                    self.last_io_updates = {"pump": True}
                else:
                    self.last_io_updates = {}
                    # Record a transient collision into the session evidence while telemetry remains healthy.
                    s2._evidence._record_first(
                        EVIDENCE_COLLISION,
                        "ws.observation",
                        generation=s2.generation,
                        epoch_id=s2.epoch_id,
                        code="COLLISION",
                        detail="transient collision",
                    )
                    return None
                return np.array(obs["observation.state"], dtype=float)

        runner = PolicyRunner(
            armd.client,
            _IOPolicy(),
            max_seconds=2.0,
            io_sender=lambda u: io_events.append(dict(u)),
            owned_session=s2,
        )
        runner.run()
        assert io_events == [{"pump": True}], f"expected IO reset skipped due to sticky collision, got {io_events}"
    finally:
        s2.close()


def test_standalone_open_publishes_session_for_cleanup_when_set_schema_raises(armd, monkeypatch):
    """Major 5: if set_schema fails after open(), cleanup still closes the session and releases lease."""
    armd.devplat = True
    close_calls = 0
    orig_close = ArmSession.close

    def count_close(self, *a, **kw):
        nonlocal close_calls
        close_calls += 1
        return orig_close(self, *a, **kw)

    def boom_set_schema(self, schema):
        raise RuntimeError("schema bind boom")

    orig_open = ArmSession.open

    def open_leaving_schema_none(self):
        res = orig_open(self)
        res._schema = None
        return res

    monkeypatch.setattr(ArmSession, "open", open_leaving_schema_none)
    monkeypatch.setattr(ArmSession, "set_schema", boom_set_schema)
    monkeypatch.setattr(ArmSession, "close", count_close)

    runner = PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.5)
    with pytest.raises(RuntimeError, match="schema bind boom"):
        runner.run()

    assert close_calls == 1
    assert armd.lease is None


def test_standalone_teardown_servo_reject_preserves_exit_code(armd, monkeypatch):
    """Major 6: standalone teardown does not rewrite a normal completion reason on late servo_reject."""
    armd.devplat = True
    runner = PolicyRunner(armd.client, _HoldPolicy(), max_seconds=2.0, park=False)
    orig_servo = ArmSession.servo

    def reject_on_final_frame(self, positions):
        armd.motion_gate = lambda targets, servo=False: (409, "WORKSPACE_VIOLATION") if servo else None
        orig_servo(self, positions)
        runner._stop.set()
        runner._wake.set()
        with runner._reason_lock:
            if not runner.result.reason:
                runner.result.reason = "max_steps"
                runner.result.detail = "1 steps"

    monkeypatch.setattr(ArmSession, "servo", reject_on_final_frame)
    try:
        res = runner.run()
    finally:
        armd.motion_gate = lambda targets, servo=False: None
        monkeypatch.undo()

    assert res.reason == "max_steps", res
    assert res.ok is True


def test_borrowed_mode_stuck_sender_fails_result_ok_even_after_max_seconds(armd, monkeypatch):
    """r2 item 1: stuck sender escalating to REST E-stop must produce RunResult.ok == False and sticky evidence."""
    armd.devplat = True
    s = _open_armed_owner_session(armd, send_timeout=0.1, obs_hz=50)
    release_send = threading.Event()
    entered_send = threading.Event()
    try:
        def stuck_servo(_positions):
            entered_send.set()
            release_send.wait(5.0)

        monkeypatch.setattr(s, "servo", stuck_servo)
        runner = PolicyRunner(
            armd.client,
            _HoldPolicy(),
            max_seconds=0.15,
            send_timeout_s=0.1,
            sender_join_s=0.2,
            owned_session=s,
        )
        res = runner.run()
        assert entered_send.is_set()
        assert armd.state == "EStop"
        assert "e-stop sent" in res.park_detail
        assert res.ok is False, f"REST E-stop on stuck sender must not report ok=True: {res}"
        assert res.reason == "unconfirmed_stop", res
        assert s.control_snapshot().first_of(EVIDENCE_UNCONFIRMED_STOP) is not None
    finally:
        release_send.set()
        monkeypatch.undo()
        s.close()


def test_request_cancel_interrupts_embedding_warmup_without_embedding_stale(armd, monkeypatch):
    """r2 item 2a: request_cancel during embedding warmup cancels promptly, not embedding_stale."""
    armd.devplat = True
    import rebot_companion.policy_runner as pr

    class _DummyRing:
        def __len__(self):
            return 0

    class _DummyPub:
        history_len = 4
        ring_buffer = _DummyRing()

    class _EmbPolicy(Policy):
        name = "dummy_emb"
        fps = 20

        def select(self, obs, step, t):
            return np.array(obs["observation.state"], dtype=float)

    runner = PolicyRunner(armd.client, _EmbPolicy(), connect_timeout=5.0, max_seconds=5.0)
    runner.embedding_publisher = _DummyPub()  # type: ignore[assignment]
    monkeypatch.setattr(pr, "_is_video_embedding_policy", lambda _p: True)

    entered_feed = threading.Event()

    def noop_feed():
        entered_feed.set()

    monkeypatch.setattr(runner, "_feed_embedding_camera_frame", noop_feed)

    def cancel_soon():
        assert entered_feed.wait(2.0)
        time.sleep(0.02)
        runner.request_cancel()

    t = threading.Thread(target=cancel_soon, daemon=True)
    t.start()
    t0 = time.monotonic()
    ok = runner._wait_for_embedding_window()
    elapsed = time.monotonic() - t0
    t.join(timeout=2.0)

    assert ok is False
    assert elapsed < 1.0, f"embedding warmup did not exit promptly on request_cancel ({elapsed:.2f}s)"
    assert runner.result.reason != "embedding_stale", runner.result
    assert runner.result.reason == "interrupted" and runner.result.detail == "cancelled"


def test_request_cancel_interrupts_step0_retry_wait(armd, monkeypatch):
    """r2 item 2b: request_cancel during step-0 commit-gate retry wait cancels promptly."""
    armd.devplat = True
    from rebot_companion._policy_chunking import CommitGateDecision

    class _RetryGatePolicy(Policy):
        name = "retry_gate"
        fps = 1  # 1 s period so retry wait would block ~1 s without cancel polling

        def plan_chunk_step(self, obs, period_idx, *, source, freshness):
            return None

        def sync_run_context(self, ctx):
            return None

        def clear_chunk_buffer(self):
            return None

        def commit_gate_now(self, t_origin, period, last_committed, params):
            return CommitGateDecision(submit=False, commit_period=0, target=None), time.monotonic()

    s = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        runner = PolicyRunner(
            armd.client,
            _RetryGatePolicy(),
            max_seconds=5.0,
            stall_s=5.0,
            owned_session=s,
        )
        monkeypatch.setattr(runner, "_uses_commit_gate", lambda: True)
        entered_gate = threading.Event()
        orig_commit = runner.policy.commit_gate_now

        def spy_commit(*a, **kw):
            entered_gate.set()
            return orig_commit(*a, **kw)

        monkeypatch.setattr(runner.policy, "commit_gate_now", spy_commit)

        def cancel_soon():
            assert entered_gate.wait(3.0)
            time.sleep(0.03)
            runner.request_cancel()

        t = threading.Thread(target=cancel_soon, daemon=True)
        t.start()
        t0 = time.monotonic()
        res = runner.run()
        elapsed = time.monotonic() - t0
        t.join(timeout=2.0)

        assert elapsed < 0.7, f"step-0 retry wait ignored request_cancel ({elapsed:.2f}s)"
        assert res.reason == "interrupted" and res.detail == "cancelled"
    finally:
        monkeypatch.undo()
        s.close()


def test_borrowed_handoff_rejects_missing_truncated_invalid_velocity_feedback(armd, monkeypatch):
    """r2 item 3a: missing, truncated, or invalid velocity/feedback_valid must not confirm settled handoff."""
    armd.devplat = True

    for label, patch_fn in (
        ("missing_velocities", lambda d: d.update(velocities=[])),
        ("truncated_velocities", lambda d: d.update(velocities=[0.0, 0.0, 0.0])),
        ("invalid_feedback_flag", lambda d: d.update(feedback_valid=False)),
    ):
        s = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
        orig_obs = armd.observation
        corrupt_flag = [False]

        def maybe_corrupt_obs(orig=orig_obs, fn=patch_fn, flag=corrupt_flag):
            data = orig()
            if flag[0]:
                fn(data)
            return data

        orig_stop = s.stop

        def stop_then_corrupt(orig=orig_stop, flag=corrupt_flag):
            ack = orig()
            flag[0] = True
            return ack

        monkeypatch.setattr(armd, "observation", maybe_corrupt_obs)
        monkeypatch.setattr(s, "stop", stop_then_corrupt)
        try:
            runner = PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.15, owned_session=s)
            res = runner.run()
            assert runner.last_stop_outcome is not None, label
            assert runner.last_stop_outcome.stop_acked is True, label
            assert runner.last_stop_outcome.confirmed is False, f"{label}: must not confirm settled handoff"
            assert res.ok is False and res.reason == "unconfirmed_stop", (label, res)
            assert s.control_snapshot().first_of(EVIDENCE_UNCONFIRMED_STOP) is not None, label
        finally:
            monkeypatch.undo()
            s.close()


def test_borrowed_handoff_rejects_when_final_snapshot_has_collision_or_epoch_change(armd, monkeypatch):
    """r2 item 3b: recorded collision or epoch change in final snapshot blocks confirmed handoff."""
    armd.devplat = True

    # Subcase A: transient collision recorded in sticky evidence while post-stop telemetry is healthy Armed.
    s1 = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        orig_stop1 = s1.stop

        def stop_with_sticky_collision():
            s1._evidence._record_first(
                EVIDENCE_COLLISION,
                "ws.observation",
                generation=s1.generation,
                epoch_id=s1.epoch_id,
                code="COLLISION",
                detail="transient collision before stop",
            )
            return orig_stop1()

        monkeypatch.setattr(s1, "stop", stop_with_sticky_collision)
        runner1 = PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.15, owned_session=s1)
        res1 = runner1.run()
        assert runner1.last_stop_outcome is not None
        assert runner1.last_stop_outcome.stop_acked is True
        assert runner1.last_stop_outcome.confirmed is False
        assert res1.ok is False and res1.reason == "unconfirmed_stop", res1
        assert s1.control_snapshot().first_of(EVIDENCE_UNCONFIRMED_STOP) is not None
    finally:
        monkeypatch.undo()
        s1.close()

    # Subcase B: epoch advances between begin_stream and end_stream while telemetry stays healthy Armed.
    s2 = _open_armed_owner_session(armd, send_timeout=1.0, obs_hz=50)
    try:
        orig_stop2 = s2.stop

        def stop_then_advance_epoch():
            ack = orig_stop2()
            with armd.lock:
                armd.epoch += 1
            return ack

        monkeypatch.setattr(s2, "stop", stop_then_advance_epoch)
        runner2 = PolicyRunner(armd.client, _HoldPolicy(), max_seconds=0.15, owned_session=s2)
        res2 = runner2.run()
        assert runner2.last_stop_outcome is not None
        assert runner2.last_stop_outcome.stop_acked is True
        assert runner2.last_stop_outcome.confirmed is False
        assert res2.ok is False and res2.reason == "unconfirmed_stop", res2
        assert s2.control_snapshot().first_of(EVIDENCE_UNCONFIRMED_STOP) is not None
    finally:
        monkeypatch.undo()
        s2.close()


