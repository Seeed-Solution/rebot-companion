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


def test_arm_enable_and_ready_apply_fault_and_rejection_hints(armd, monkeypatch):
    from fake_armd import open_arm

    from rebot.arm import _HINTS

    armd.devplat = True
    fault_payload: dict[str, object] | None = None
    orig_devplat = armd.devplat_fields
    orig_execute = armd.execute

    def patched_devplat():
        out = orig_devplat()
        if armd.state == "Fault" and fault_payload is not None:
            out["fault"] = dict(fault_payload)
        return out

    monkeypatch.setattr(armd, "devplat_fields", patched_devplat)

    def wait_for_fault_obs(arm, expected_code: str) -> None:
        import time

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            obs = arm.session.latest_observation()
            if obs is not None and obs.is_stopped and obs.fault_code == expected_code:
                return
            time.sleep(0.02)
        raise AssertionError(f"timed out waiting for fault {expected_code}")

    with open_arm(armd, enable=False, park_on_exit=False) as arm:
        # 1. arm.enable() when /api/v1/torque rejects with ENABLE_FAILED -> ArmCommandRejected with hint
        def reject_torque(path, body, conn=None):
            if path == "/api/v1/torque":
                return 409, "ENABLE_FAILED", {"message": "enable stalled at J3"}
            return orig_execute(path, body, conn=conn)

        monkeypatch.setattr(armd, "execute", reject_torque)
        with pytest.raises(ArmCommandRejected) as rej:
            arm.enable()
        assert type(rej.value) is ArmCommandRejected
        assert rej.value.code == "ENABLE_FAILED"
        for term in ("part-way", "measured position", "cockpit"):
            assert term in rej.value.message
        assert _HINTS["ENABLE_FAILED"] in rej.value.message
        monkeypatch.setattr(armd, "execute", orig_execute)

        # 2a. arm.enable() when /api/v1/torque accepts then observation latches ENABLE_FAILED mid-enable
        def wait_for_idle_obs(arm) -> None:
            import time

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                obs = arm.session.latest_observation()
                if obs is not None and not obs.is_stopped and not obs.is_operational:
                    return
                time.sleep(0.02)
            raise AssertionError("timed out waiting for Idle obs")

        def latch_enable_failed_on_torque(path, body, conn=None):
            if path == "/api/v1/torque":
                armd.trigger_fault("EnableFailed")
                return None
            return orig_execute(path, body, conn=conn)

        fault_payload = {"code": "ENABLE_FAILED", "message": "enable failed", "recoverable": False}
        wait_for_idle_obs(arm)
        monkeypatch.setattr(armd, "execute", latch_enable_failed_on_torque)
        with pytest.raises(ArmFaultError) as ef_mid_err:
            arm.enable()
        assert type(ef_mid_err.value) is ArmFaultError
        assert ef_mid_err.value.code == "ENABLE_FAILED"
        assert _HINTS["ENABLE_FAILED"] in ef_mid_err.value.message
        monkeypatch.setattr(armd, "execute", orig_execute)

        # 2b. arm.enable() when observation already latched ENABLE_FAILED (non-recoverable fault) -> ArmFaultError
        armd.trigger_fault("EnableFailed")
        wait_for_fault_obs(arm, "ENABLE_FAILED")
        with pytest.raises(ArmFaultError) as ef_err:
            arm.enable()
        assert type(ef_err.value) is ArmFaultError
        assert ef_err.value.code == "ENABLE_FAILED"
        assert _HINTS["ENABLE_FAILED"] in ef_err.value.message

        # 3. arm.home() (_ready() path) when arm has latched J7_FEEDBACK_STALE (recoverable=True)
        fault_payload = {"code": "J7_FEEDBACK_STALE", "message": "J7 stale", "recoverable": True}
        armd.trigger_fault("J7FeedbackStale")
        wait_for_fault_obs(arm, "J7_FEEDBACK_STALE")
        with pytest.raises(ArmFaultError) as j7_err:
            arm.home()
        assert type(j7_err.value) is ArmFaultError
        assert j7_err.value.code == "J7_FEEDBACK_STALE"
        for term in ("J7", "100 ms", "recover"):
            assert term in j7_err.value.message
        assert _HINTS["J7_FEEDBACK_STALE"] in j7_err.value.message

        # 4. arm.home() (_ready() path) when arm has latched CAN_TX_STALLED (recoverable=False)
        fault_payload = {"code": "CAN_TX_STALLED", "message": "CAN TX backlog", "recoverable": False}
        armd.trigger_fault("CanTxStalled")
        wait_for_fault_obs(arm, "CAN_TX_STALLED")
        with pytest.raises(ArmFaultError) as can_home_err:
            arm.home()
        assert type(can_home_err.value) is ArmFaultError
        assert can_home_err.value.code == "CAN_TX_STALLED"
        for term in ("CAN", "not recoverable"):
            assert term in can_home_err.value.message
        assert _HINTS["CAN_TX_STALLED"] in can_home_err.value.message

        # 5. arm.enable() when arm has latched CAN_TX_STALLED -> ArmFaultError without arm.recover()
        with pytest.raises(ArmFaultError) as can_en_err:
            arm.enable()
        assert type(can_en_err.value) is ArmFaultError
        assert can_en_err.value.code == "CAN_TX_STALLED"
        assert _HINTS["CAN_TX_STALLED"] in can_en_err.value.message
        assert "arm.recover()" not in can_en_err.value.message


@pytest.mark.asyncio
async def test_mcp_non_recoverable_fault_never_suggests_clear_fault_even_with_allow_clear_fault(armd, monkeypatch):
    pytest.importorskip("mcp")
    import json
    import threading
    import time
    from unittest.mock import MagicMock

    from mcp import Client

    from rebot_companion.mcp_server import Controller, apply_policy, build_server, map_exception

    def body(res) -> dict:
        return json.loads([c.text for c in res.content if c.type == "text"][-1])

    # 1. Unit checks: map_exception + apply_policy with allow_clear_fault=True & False
    for code in ("BUS_LOSS", "THERMAL_TRIP", "FOLLOWING_ERROR"):
        obs = ArmStatus.from_dict(
            {
                "safety_state": {"Fault": code},
                "epoch_id": 10,
                "fault": {"code": code, "message": f"{code.lower()} happened", "recoverable": False},
            }
        )
        for allow_clear in (True, False):
            fail = map_exception(ArmFaultError(obs))
            assert fail is not None
            apply_policy(fail, allow_clear_fault=allow_clear, allow_preempt=True)
            assert fail.hint is not None
            assert "clear_fault" not in fail.hint
            assert "web cockpit" in fail.hint
            assert "inspect" in fail.hint or "check" in fail.hint

    bus_loss_obs = ArmStatus.from_dict(
        {
            "safety_state": {"Fault": "BusLoss"},
            "epoch_id": 11,
            "fault": {"code": "BUS_LOSS", "message": "bus lost", "recoverable": False},
        }
    )
    af_status = ActionStatus.from_dict({"id": 22, "kind": "home", "state": "failed", "code": "FAULT"})
    af_fail = map_exception(ActionFailed("FAULT", "bus lost", af_status, obs=bus_loss_obs))
    assert af_fail is not None
    apply_policy(af_fail, allow_clear_fault=True, allow_preempt=True)
    assert af_fail.hint is not None
    assert "clear_fault" not in af_fail.hint
    assert "web cockpit" in af_fail.hint

    # Recoverable unlisted fault suggests recover (not clear_fault) regardless of allow_clear_fault
    wd_obs = ArmStatus.from_dict(
        {
            "safety_state": {"Fault": "WatchdogTimeout"},
            "epoch_id": 12,
            "fault": {"code": "WATCHDOG_TIMEOUT", "message": "lease expired", "recoverable": True},
        }
    )
    for allow_clear in (True, False):
        wd_fail = map_exception(ArmFaultError(wd_obs))
        assert wd_fail is not None
        apply_policy(wd_fail, allow_clear_fault=allow_clear, allow_preempt=True)
        assert wd_fail.hint is not None
        assert "recover" in wd_fail.hint
        assert "clear_fault" not in wd_fail.hint

    # 2. End-to-end MCP Client(build_server(ctrl, allow_clear_fault=True)) checks
    armd.devplat = True
    orig_devplat = armd.devplat_fields
    orig_execute = armd.execute
    custom_fault: dict[str, object] | None = None

    def patched_devplat():
        out = orig_devplat()
        if armd.state == "Fault" and custom_fault is not None:
            out["fault"] = dict(custom_fault)
        return out

    monkeypatch.setattr(armd, "devplat_fields", patched_devplat)

    ctrl = Controller(armd.client, grabber=MagicMock(), detector=MagicMock(), auto_lease=False)
    server = build_server(ctrl, allow_clear_fault=True)
    try:
        async with Client(server) as c:
            await c.call_tool("take_control", {})
            await c.call_tool("enable", {})

            # Mid-motion non-recoverable fault during home -> ArmFaultError / ActionFailed FAULT path
            custom_fault = {"code": "BUS_LOSS", "message": "bus lost mid-move", "recoverable": False}
            armd.action_duration = 0.5

            def fault_mid_home(path, cmd_body, conn=None):
                res = orig_execute(path, cmd_body, conn=conn)
                if path == "/api/v1/motion/home" and res is None:

                    def trip():
                        time.sleep(0.05)
                        with armd.lock:
                            armd.trigger_fault("BusLoss")
                            armd.stop_motion()

                    threading.Thread(target=trip, daemon=True).start()
                return res

            monkeypatch.setattr(armd, "execute", fault_mid_home)
            mid_res = await c.call_tool("home", {})
            assert mid_res.is_error
            mid_payload = body(mid_res)
            assert mid_payload["code"] == "FAULT"
            assert "clear_fault" not in mid_payload["hint"]
            assert "web cockpit" in mid_payload["hint"]
            assert "inspect" in mid_payload["hint"] or "check" in mid_payload["hint"]

            # Pre-existing latched BUS_LOSS fault -> enable & home must never suggest clear_fault
            monkeypatch.setattr(armd, "execute", orig_execute)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                obs = ctrl.session.latest_observation()
                if obs is not None and obs.fault_code == "BUS_LOSS":
                    break
                time.sleep(0.02)

            en_res = await c.call_tool("enable", {})
            assert en_res.is_error
            en_payload = body(en_res)
            assert "clear_fault" not in en_payload["hint"]
            assert "web cockpit" in en_payload["hint"]

            home_res = await c.call_tool("home", {})
            assert home_res.is_error
            home_payload = body(home_res)
            assert "clear_fault" not in home_payload["hint"]
            assert "web cockpit" in home_payload["hint"]
    finally:
        ctrl.shutdown()
