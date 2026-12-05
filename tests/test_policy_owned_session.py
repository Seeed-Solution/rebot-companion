"""Tests for PolicyRunner borrowed-session (``owned_session=``) injection."""

from __future__ import annotations

import inspect
import threading
import time

import numpy as np
import pytest
from fake_armd import HOME

from rebot.client import ArmdClient, ArmSession
from rebot.errors import LeaseError
from rebot.session_evidence import (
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
        orig_stop = s.stop
        preempted = threading.Event()

        def stop_then_late_preempt():
            ack = orig_stop()
            # Deliver lease_lost strictly AFTER the runner's stop ACK (its last check),
            # then release the competing holder so armd's lease is free again.
            other = ArmSession(armd.client, client_id="competing-cockpit", force=True, safe_exit="off").open()
            try:
                deadline = time.monotonic() + 3.0
                while s.lease_lost is None and time.monotonic() < deadline:
                    time.sleep(0.01)
            finally:
                other.close()
            preempted.set()
            return ack

        monkeypatch.setattr(s, "stop", stop_then_late_preempt)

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
