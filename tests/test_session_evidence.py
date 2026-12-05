"""Tests for SDK sticky first-event control evidence store (rebot/session_evidence.py)."""

from __future__ import annotations

import ast
import pathlib
import sys
import time

import pytest
from fake_armd import HOME

from rebot.client import ArmSession
from rebot.errors import ArmCommandRejected, ArmdRestarted, LeaseError, ServoRejected
from rebot.session_evidence import (
    EVIDENCE_COLLISION,
    EVIDENCE_DISCONNECT,
    EVIDENCE_ESTOP,
    EVIDENCE_FAULT,
    EVIDENCE_LEASE_LOST,
    EVIDENCE_SERVO_REJECT,
    EVIDENCE_UNCONFIRMED_STOP,
)

REPO = pathlib.Path(__file__).resolve().parent.parent


def _wait_until(pred, timeout: float = 5.0, poll: float = 0.01) -> None:
    end = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < end, "condition not reached within timeout"
        time.sleep(poll)


def test_rebot_package_is_python_38_syntax_compatible():
    rebot_files = sorted((REPO / "rebot").glob("*.py"))
    assert rebot_files, "expected rebot/*.py files"
    for path in rebot_files:
        src = path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(path), feature_version=(3, 8))

    ev_path = REPO / "rebot" / "session_evidence.py"
    ev_src = ev_path.read_text(encoding="utf-8")
    tree = ast.parse(ev_src, filename=str(ev_path), feature_version=(3, 8))

    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if stdlib:
                    assert top in stdlib, f"non-stdlib import in session_evidence.py: {top}"
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if stdlib:
                    assert top in stdlib, f"non-stdlib import in session_evidence.py: {top}"
        elif isinstance(node, ast.Call):
            fn = node.func
            if (isinstance(fn, ast.Name) and fn.id == "dataclass") or (
                isinstance(fn, ast.Attribute) and fn.attr == "dataclass"
            ):
                bad_kw = {kw.arg for kw in node.keywords if kw.arg in ("slots", "kw_only", "match_args")}
                assert not bad_kw, f"Python 3.10+ dataclass kwargs in session_evidence.py: {bad_kw}"
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            pytest.fail("runtime bitwise-or union (X | Y) is forbidden in Python 3.8 session_evidence.py")


def test_transient_fault_and_collision_survive_later_healthy_telemetry(armd):
    armd.devplat = True
    armd.collision_cfg["enabled"] = True

    with ArmSession(armd.client, client_id="ev-transient", safe_exit="off") as s:
        s.torque(True)
        obs0 = s.wait_for_observation()
        base_epoch = obs0.epoch_id
        assert not s.control_snapshot(baseline_epoch=base_epoch).has_failure_evidence

        # Trigger transient collision hold that auto-resumes.
        armd.trip_collision(joint=2, residual_nm=7.5, resume_after_s=0.12)
        _wait_until(lambda: s.control_snapshot().first_of(EVIDENCE_COLLISION) is not None)
        _wait_until(
            lambda: (o := s.latest_observation()) is not None and not (o.collision and o.collision.get("active"))
        )

        # Trigger recoverable fault, then clear and re-arm so latest telemetry is healthy again.
        armd.trigger_fault("WatchdogTimeout")
        _wait_until(lambda: (o := s.latest_observation()) is not None and o.faulted)
        fault_obs = s.latest_observation()
        s.clear_fault(fault_obs)
        s.torque(True)
        _wait_until(lambda: (o := s.latest_observation()) is not None and o.is_operational and o.is_torqued)

        snap = s.control_snapshot(baseline_epoch=base_epoch)
        assert snap.safety_state == "Armed"
        assert snap.is_torqued is True
        assert snap.epoch_changed is True
        assert snap.has_fault is True

        col = snap.first_of(EVIDENCE_COLLISION)
        assert col is not None
        assert col.source == "ws.observation"
        assert col.code == "COLLISION"
        assert col.generation == s.generation
        assert col.monotonic_s > 0
        assert col.payload is not None and col.payload["collision"]["joint"] == 2

        flt = snap.first_of(EVIDENCE_FAULT)
        assert flt is not None
        assert flt.source == "ws.observation"
        assert flt.code == "WATCHDOG_TIMEOUT"
        assert flt.epoch_id == fault_obs.epoch_id
        assert flt.payload is not None and flt.payload["safety_state"] == "Fault"

        # Mutating returned snapshot payload must not mutate stored evidence.
        flt.payload["safety_state"] = "MUTATED"
        snap2 = s.control_snapshot(baseline_epoch=base_epoch)
        assert snap2.first_of(EVIDENCE_FAULT).payload["safety_state"] == "Fault"

        # Second fault of same kind does not overwrite first-event evidence.
        armd.trigger_fault("FollowingError")
        _wait_until(lambda: (o := s.latest_observation()) is not None and o.fault_code == "FOLLOWING_ERROR")
        snap3 = s.control_snapshot(baseline_epoch=base_epoch)
        assert snap3.first_of(EVIDENCE_FAULT).code == "WATCHDOG_TIMEOUT"


def test_estop_captured_with_copied_payload(armd):
    armd.devplat = True
    with ArmSession(armd.client, client_id="ev-estop", safe_exit="off") as s:
        s.torque(True)
        base_epoch = s.epoch_id
        armd.do_estop()
        _wait_until(lambda: (o := s.latest_observation()) is not None and o.e_stopped)
        snap = s.control_snapshot(baseline_epoch=base_epoch)
        ev = snap.first_of(EVIDENCE_ESTOP)
        assert ev is not None
        assert ev.code == "ESTOP"
        assert ev.epoch_id == armd.epoch
        assert snap.epoch_changed is True


def test_servo_rejection_survives_consumption_and_final_frame_drain(armd):
    armd.devplat = True
    with ArmSession(armd.client, client_id="ev-servo", safe_exit="off") as s:
        s.torque(True)
        s.wait_for_observation()
        # Reject servo frames while keeping stop() accepted.
        armd.motion_gate = lambda targets, servo=False: (409, "MOTION_BUSY") if servo else None

        # Final-frame rejection: send one frame, never call servo() again, use stop() as barrier.
        s.servo(HOME)
        s.stop()

        snap_before_drain = s.control_snapshot()
        assert snap_before_drain.pending_servo_error is not None
        assert snap_before_drain.has_servo_reject is True
        ev = snap_before_drain.first_of(EVIDENCE_SERVO_REJECT)
        assert ev is not None
        assert ev.code == "MOTION_BUSY"
        assert ev.source == "ws.servo_reject"
        assert ev.generation == s.generation

        drained = s.consume_servo_error()
        assert drained is not None and drained["code"] == "MOTION_BUSY"
        assert s.consume_servo_error() is None

        # Evidence store still retains the first rejection after drain.
        snap_after_drain = s.control_snapshot()
        assert snap_after_drain.pending_servo_error is None
        assert snap_after_drain.has_servo_reject is True
        assert snap_after_drain.first_of(EVIDENCE_SERVO_REJECT).code == "MOTION_BUSY"

        # Existing SDK behavior unchanged: next rejection raises ServoRejected on subsequent servo().
        armd.motion_gate = lambda targets, servo=False: (409, "KEEP_OUT") if servo else None
        s.servo(HOME)
        s.stop()
        with pytest.raises(ServoRejected) as exc_info:
            s.servo(HOME)
        assert exc_info.value.code == "KEEP_OUT"
        # First-event semantics: earliest code remains MOTION_BUSY.
        assert s.control_snapshot().first_of(EVIDENCE_SERVO_REJECT).code == "MOTION_BUSY"


def test_lease_loss_captured_and_survives_internal_resets(armd):
    armd.devplat = True
    s = ArmSession(armd.client, client_id="ev-owner", safe_exit="off").open()
    try:
        orig_gen = s.generation
        assert orig_gen is not None

        # Preempt from a second client so original session receives lease_lost.
        other = ArmSession(armd.client, client_id="ev-preemptor", force=True, safe_exit="off").open()
        try:
            _wait_until(lambda: s.lease_lost is not None)
        finally:
            other.close()

        # Existing SDK exception unchanged.
        with pytest.raises(LeaseError):
            s.torque(True)

        snap = s.control_snapshot()
        ev = snap.first_of(EVIDENCE_LEASE_LOST)
        assert ev is not None
        assert ev.generation == orig_gen
        assert ev.source == "ws.lease_lost"
        assert ev.payload is not None and ev.payload.get("type") == "lease_lost"
        assert snap.has_lease is False
        assert snap.has_loss is True

        # Record a servo_reject as well, then reopen (hits open() resets at ~2014-2015 and
        # real lease_granted reset at ~2326). Sticky evidence must survive both.
        s._dispatch({"type": "servo_reject", "code": "LATE_REJECT", "message": "late"})
        assert s.control_snapshot().first_of(EVIDENCE_SERVO_REJECT) is not None

        s.close()
        s.open()
        assert s.lease_lost is None
        snap_after_reopen = s.control_snapshot()
        assert snap_after_reopen.first_of(EVIDENCE_LEASE_LOST) is not None
        assert snap_after_reopen.first_of(EVIDENCE_LEASE_LOST).generation == orig_gen
        assert snap_after_reopen.first_of(EVIDENCE_SERVO_REJECT) is not None
        assert snap_after_reopen.first_of(EVIDENCE_SERVO_REJECT).code == "LATE_REJECT"
    finally:
        s.close()


def test_unexpected_disconnect_vs_intentional_release(armd):
    armd.devplat = True

    # Intentional release: no disconnect event, no failure evidence.
    s_clean = ArmSession(armd.client, client_id="ev-clean", safe_exit="off").open()
    s_clean.wait_for_observation()
    s_clean.close()
    snap_clean = s_clean.control_snapshot()
    assert snap_clean.intentional_close is True
    assert snap_clean.first_of(EVIDENCE_DISCONNECT) is None
    assert snap_clean.has_loss is False
    assert snap_clean.has_failure_evidence is False

    # Unexpected disconnect: armd closes the socket out from under the session.
    s_drop = ArmSession(armd.client, client_id="ev-drop", safe_exit="off").open()
    try:
        s_drop.wait_for_observation()
        with armd.lock:
            for ws, _lock in list(armd.conns.values()):
                ws.close()
        _wait_until(lambda: s_drop.closed_reason is not None)

        # Existing SDK property compatibility: ArmSession.has_lease stays True after disconnect,
        # while control_snapshot exposes closed_reason and marks has_lease=False / has_loss=True.
        assert s_drop.has_lease is True
        snap_drop = s_drop.control_snapshot()
        assert snap_drop.closed_reason is not None
        assert snap_drop.has_lease is False
        assert snap_drop.intentional_close is False
        assert snap_drop.has_loss is True
        ev = snap_drop.first_of(EVIDENCE_DISCONNECT)
        assert ev is not None
        assert ev.source == "ws.reader"
        assert ev.code == "CONNECTION"
        assert ev.payload == {"closed_reason": snap_drop.closed_reason}
    finally:
        s_drop.close()

    # Closing after an unexpected disconnect must not erase the disconnect evidence.
    snap_after_close = s_drop.control_snapshot()
    assert snap_after_close.intentional_close is False
    assert snap_after_close.first_of(EVIDENCE_DISCONNECT) is not None
    assert snap_after_close.has_loss is True


def test_epoch_change_without_intermediate_fault_observation(armd):
    armd.devplat = True
    with ArmSession(armd.client, client_id="ev-epoch", safe_exit="off") as s:
        obs0 = s.wait_for_observation()
        base_epoch = obs0.epoch_id
        assert s.control_snapshot(baseline_epoch=base_epoch).epoch_changed is False

        # Simulate a fault+clear between decimated observations: epoch advances while safety_state stays Idle/Armed.
        with armd.lock:
            armd.epoch += 2
        _wait_until(lambda: s.epoch_id == base_epoch + 2)

        snap = s.control_snapshot(baseline_epoch=base_epoch)
        assert snap.epoch_id == base_epoch + 2
        assert snap.epoch_changed is True
        assert snap.has_fault is True
        assert snap.has_failure_evidence is True


def test_unconfirmed_stop_and_restart_recorded(armd):
    armd.devplat = True
    with ArmSession(armd.client, client_id="ev-stop-fail", safe_exit="off") as s:
        s.wait_for_observation()
        # Force stop command rejection via monkeypatching command on this session.
        orig_command = s.command

        def reject_stop(path, *args, **kwargs):
            if path == "/api/v1/motion/stop":
                raise ArmCommandRejected({"type": "command_reject", "code": "STOP_FAILED", "message": "stop failed"})
            return orig_command(path, *args, **kwargs)

        s.command = reject_stop  # type: ignore[method-assign]
        with pytest.raises(ArmCommandRejected):
            s.stop()

        snap = s.control_snapshot()
        ev = snap.first_of(EVIDENCE_UNCONFIRMED_STOP)
        assert ev is not None
        assert ev.source == "ws.stop"
        assert ev.code == "STOP_FAILED"
        assert snap.has_unconfirmed_stop is True
        assert snap.has_failure_evidence is True

    # Restart detection (_check_boot_id) records disconnect(ARMD_RESTARTED) and raises ArmdRestarted.
    s2 = ArmSession(armd.client, client_id="ev-restart", safe_exit="off")
    armd.client._boot_id = "boot-1"
    with pytest.raises(ArmdRestarted):
        s2._check_boot_id("boot-2")
    ev_r = s2.control_snapshot().first_of(EVIDENCE_DISCONNECT)
    assert ev_r is not None
    assert ev_r.code == "ARMD_RESTARTED"
    assert ev_r.payload == {"previous_boot_id": "boot-1", "boot_id": "boot-2"}


def test_unmatched_lease_lost_command_reject_does_not_revoke_current_generation(armd):
    """Unmatched command_reject(LEASE_LOST) must not revoke current generation or record loss."""
    armd.devplat = True
    s = ArmSession(armd.client, client_id="ev-unmatched", safe_exit="off").open()
    try:
        orig_gen = s.generation
        assert orig_gen is not None
        s._dispatch(
            {
                "type": "command_reject",
                "request_id": 999999,
                "code": "LEASE_LOST",
                "message": "stale unmatched reject",
                "epoch_id": s.epoch_id,
            }
        )
        assert s.generation == orig_gen
        assert s.has_lease is True
        assert s.lease_lost is None
        assert s.control_snapshot().first_of(EVIDENCE_LEASE_LOST) is None
    finally:
        s.close()


def test_lease_lost_notification_after_command_reject_still_wakes_all_pending_commands(armd):
    """A command_reject(LEASE_LOST) followed by lease_lost must still wake all pending commands with LeaseError."""
    armd.devplat = True
    from rebot.client import _Pending

    s = ArmSession(armd.client, client_id="ev-wakeup", safe_exit="off").open()
    try:
        orig_gen = s.generation
        assert orig_gen is not None
        p1 = _Pending()
        p2 = _Pending()
        with s._state:
            s._pending[("command", 5001)] = p1
            s._pending[("command", 5002)] = p2

        # First command receives command_reject(LEASE_LOST); second is still pending when lease_lost arrives.
        s._dispatch(
            {
                "type": "command_reject",
                "request_id": 5001,
                "code": "LEASE_LOST",
                "message": "cmd1 rejected",
                "epoch_id": s.epoch_id,
            }
        )
        s._dispatch(
            {
                "type": "lease_lost",
                "generation": orig_gen,
                "reason": "preempted",
            }
        )

        assert p1.event.is_set()
        assert p2.event.is_set(), "second pending command must be woken by lease_lost instead of timing out"
        assert p2.reply is not None and p2.reply.get("code") == "LEASE_LOST"
        ev = s.control_snapshot().first_of(EVIDENCE_LEASE_LOST)
        assert ev is not None
        assert ev.generation == orig_gen
    finally:
        s.close()

    # End-to-end caller path: command() still raises LeaseError and records LEASE_LOST evidence.
    s2 = ArmSession(armd.client, client_id="ev-caller-e2e", safe_exit="off").open()
    try:
        gen2 = s2.generation
        with armd.lock:
            armd.lease = None
        with pytest.raises(LeaseError):
            s2.torque(True)
        ev2 = s2.control_snapshot().first_of(EVIDENCE_LEASE_LOST)
        assert ev2 is not None
        assert ev2.source == "ws.command_reject"
        assert ev2.generation == gen2
    finally:
        s2.close()

