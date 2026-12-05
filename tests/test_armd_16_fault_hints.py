"""Tests for armd 1.6 fault/error code hints across SDK, MCP server, and Python 3.8 stdlib checks."""

from __future__ import annotations

import ast
import pathlib
import sys

import pytest

from rebot import ActionFailed, ArmCommandRejected, ArmFaultError, ArmStatus
from rebot.client import ActionStatus

_ARM_16_FAULT_CODES = (
    "TORQUE_OFF_WOULD_DROP",
    "ENABLE_FAILED",
    "J7_FEEDBACK_STALE",
    "CAN_TX_STALLED",
    "EXECUTOR_UNSUPPORTED",
    "CONFIG_BUSY",
    "PLAN_STALE",
)


def test_rebot_hints_python38_and_stdlib_only():
    src = pathlib.Path("rebot/_hints.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="rebot/_hints.py", feature_version=(3, 8))
    allowed_stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed_stdlib
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            assert node.module.split(".")[0] in allowed_stdlib


def test_armd_16_fault_hints_present_and_accurate():
    from rebot.arm import _HINTS

    expected_terms = {
        "TORQUE_OFF_WOULD_DROP": ("rest pose", "K=3", "never retry in a loop"),
        "ENABLE_FAILED": ("part-way", "measured position", "cockpit"),
        "J7_FEEDBACK_STALE": ("J7", "100 ms", "recover"),
        "CAN_TX_STALLED": ("CAN", "not recoverable"),
        "EXECUTOR_UNSUPPORTED": ("RT executor", "set_joint_zero_offsets", "set_motor_zero"),
        "CONFIG_BUSY": ("do not loop", "retry later"),
        "PLAN_STALE": ("prepared motion", "re-issue"),
    }
    for code in _ARM_16_FAULT_CODES:
        assert code in _HINTS and _HINTS[code]
        for term in expected_terms[code]:
            assert term in _HINTS[code]
    assert "legacy" not in _HINTS["EXECUTOR_UNSUPPORTED"]


def test_call_with_hints_formats_armd_16_codes_and_preserves_details():
    from rebot.arm import _HINTS, _call_with_hints, _hint

    for code in _ARM_16_FAULT_CODES:
        with pytest.raises(ArmCommandRejected) as rej_info:
            _call_with_hints(
                lambda c=code: (_ for _ in ()).throw(
                    ArmCommandRejected({"code": c, "message": "raw detail", "epoch_id": 42, "extra": "keep"})
                ),
                "command",
            )
        err = rej_info.value
        assert err.code == code
        assert err.message == f"command {_HINTS[code]} (raw detail)"
        assert err.raw["epoch_id"] == 42
        assert err.raw["extra"] == "keep"

        status = ActionStatus.from_dict({"id": 9, "kind": "move_to", "state": "failed", "code": code})
        obs = ArmStatus.from_dict({"safety_state": "Armed", "epoch_id": 42})
        with pytest.raises(ActionFailed) as af_info:
            _call_with_hints(
                lambda c=code, s=status, o=obs: (_ for _ in ()).throw(ActionFailed(c, "raw action msg", s, o)),
                "action",
            )
        af = af_info.value
        assert af.code == code
        assert af.message == f"action {_HINTS[code]} (raw action msg)"
        assert af.status is status
        assert af.obs is obs

    # Negative/non-matching code path: unknown code produces no fabricated hint
    assert _hint("UNKNOWN_CODE", "msg") is None
    with pytest.raises(ArmCommandRejected) as unknown_rej:
        _call_with_hints(
            lambda: (_ for _ in ()).throw(ArmCommandRejected({"code": "UNKNOWN_CODE", "message": "raw"})),
            "command",
        )
    assert unknown_rej.value.code == "UNKNOWN_CODE"
    assert unknown_rej.value.message == "raw"

    with pytest.raises(ActionFailed) as unknown_af:
        _call_with_hints(lambda: (_ for _ in ()).throw(ActionFailed("UNKNOWN_CODE", "raw")), "action")
    assert unknown_af.value.code == "UNKNOWN_CODE"
    assert unknown_af.value.message == "raw"


def test_mcp_hints_and_map_exception_armd_16_codes():
    from rebot_companion.mcp_server import HINTS, map_exception

    expected_terms = {
        "TORQUE_OFF_WOULD_DROP": ("rest pose", "K=3", "never retry in a loop"),
        "ENABLE_FAILED": ("part-way", "measured position", "cockpit"),
        "J7_FEEDBACK_STALE": ("J7", "100 ms", "recover"),
        "CAN_TX_STALLED": ("CAN", "not recoverable"),
        "EXECUTOR_UNSUPPORTED": ("RT executor", "set_joint_zero_offsets", "set_motor_zero"),
        "CONFIG_BUSY": ("do not loop", "retry later"),
        "PLAN_STALE": ("prepared motion", "re-issue", "get_state"),
    }
    for code, terms in expected_terms.items():
        assert code in HINTS and HINTS[code]
        for term in terms:
            assert term in HINTS[code]

        fail_rej = map_exception(ArmCommandRejected({"code": code, "message": "raw reject"}))
        assert fail_rej is not None
        assert fail_rej.code == code
        assert fail_rej.hint == HINTS[code]

        status = ActionStatus.from_dict({"id": 11, "kind": "gripper", "state": "failed", "code": code})
        fail_af = map_exception(ActionFailed(code, "raw fail", status))
        assert fail_af is not None
        assert fail_af.code == code
        assert fail_af.hint == HINTS[code]

        fault_obs = ArmStatus.from_dict(
            {
                "safety_state": {"Fault": "Hardware"},
                "epoch_id": 5,
                "fault": {"code": code, "message": "raw fault", "recoverable": code == "J7_FEEDBACK_STALE"},
            }
        )
        fail_fault = map_exception(ArmFaultError(fault_obs))
        assert fail_fault is not None
        assert fail_fault.code == code
        assert fail_fault.hint == HINTS[code]

    assert "legacy" not in HINTS["EXECUTOR_UNSUPPORTED"]

    # Negative/non-matching code paths
    unknown_rej = map_exception(ArmCommandRejected({"code": "UNKNOWN_CODE", "message": "raw"}))
    assert unknown_rej is not None
    assert unknown_rej.code == "UNKNOWN_CODE"
    assert unknown_rej.hint is None

    unhinted_fault_obs = ArmStatus.from_dict(
        {
            "safety_state": {"Fault": "FollowingError"},
            "epoch_id": 6,
            "fault": {"code": "FOLLOWING_ERROR", "message": "lag", "recoverable": False},
        }
    )
    unhinted_fault = map_exception(ArmFaultError(unhinted_fault_obs))
    assert unhinted_fault is not None
    assert unhinted_fault.code == "FAULT"
