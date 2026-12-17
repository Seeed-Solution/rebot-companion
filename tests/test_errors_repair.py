"""Tests for ArmCommandRejected.repair handling."""

from __future__ import annotations

from rebot.errors import ArmCommandRejected, ServoRejected


def test_repair_appended_once_when_not_in_message():
    err = ArmCommandRejected(
        {
            "code": "SOME_ERROR",
            "message": "Enable refused.",
            "repair": "Power-cycle the arm and restart armd.",
        }
    )
    assert err.code == "SOME_ERROR"
    assert err.repair == "Power-cycle the arm and restart armd."
    assert err.message == "Enable refused. Repair: Power-cycle the arm and restart armd."
    assert str(err) == "SOME_ERROR: Enable refused. Repair: Power-cycle the arm and restart armd."


def test_repair_not_duplicated_when_already_in_message():
    hint = (
        "At the rest pose, run the TIMEOUT write in the cockpit Calibration page "
        "(WS /api/v1/calibration/mit_timeout) or restart the service."
    )
    msg = f"Motor TIMEOUT readback mismatch; enable refused with zero enable frames. {hint}"
    err = ArmCommandRejected(
        {
            "code": "MOTOR_TIMEOUT_UNSET",
            "message": msg,
            "repair": hint,
        }
    )
    assert err.code == "MOTOR_TIMEOUT_UNSET"
    assert err.repair == hint
    assert err.message == msg
    assert "Repair:" not in err.message
    assert err.message.count(hint) == 1


def test_repair_absent_or_blank_leaves_message_unchanged():
    err_none = ArmCommandRejected({"code": "BUSY", "message": "Arm is busy."})
    assert err_none.repair is None
    assert err_none.message == "Arm is busy."
    assert str(err_none) == "BUSY: Arm is busy."

    err_blank = ArmCommandRejected({"code": "BUSY", "message": "Arm is busy.", "repair": "   "})
    assert err_blank.repair is None
    assert err_blank.message == "Arm is busy."

    err_servo = ServoRejected({"code": "SERVO_REJECT", "message": "Out of bounds.", "repair": "Home first."})
    assert err_servo.repair == "Home first."
    assert err_servo.message == "Out of bounds. Repair: Home first."
