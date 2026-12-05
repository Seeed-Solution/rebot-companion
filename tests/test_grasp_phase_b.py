"""Phase B adaptive grasp (``strategy="adaptive"``, capabilities ``grasp_select`` /
``grasp_select_exec``) across ArmdClient, ArmSession, Arm facade and the MCP server,
against the in-process fake armd."""

from __future__ import annotations

import ast
import json
import pathlib
import sys
from typing import Any

import pytest
from fake_armd import open_arm

from rebot import ActionFailed, ArmCommandRejected, Detection, UnsupportedError
from rebot.arm import _HINTS, _call_with_hints
from rebot.client import ActionStatus, ArmStatus

_ADAPTIVE_SELECTED_REPLY: dict[str, Any] = {
    "reachable": True,
    "code": None,
    "message": None,
    "strategy": "adaptive",
    "outcome": "selected",
    "failing_phase": None,
    "pregrasp_mode": "cartesian",
    "expected_duration_s": 4.25,
    "selected_candidate": {"id": "side_0", "approach_side": "outward", "tilt_deg": 18.0},
    "margins": {"torque_ratio": 0.42, "clearance_m": 0.015},
    "budget": {"nominal_total_s": 4.25, "recovery_total_s": 1.1, "is_pos_force_close": True},
    "legacy": {"reachable": True, "code": None, "message": None},
}

_ADAPTIVE_INFEASIBLE_REPLY: dict[str, Any] = {
    "reachable": False,
    "code": "LIFT_TORQUE",
    "message": "joint 2 exceeds derated holding torque",
    "strategy": "adaptive",
    "outcome": "infeasible",
    "failing_phase": "lift",
    "hint": "legacy grasp reachable",
    "legacy": {"reachable": True, "code": None, "message": None},
}

_ADAPTIVE_NO_HINT_REPLY: dict[str, Any] = {
    "reachable": False,
    "code": "INSUFFICIENT_EVIDENCE",
    "message": "missing height_m and contour",
    "strategy": "adaptive",
    "outcome": "insufficient_evidence",
    "failing_phase": "evidence",
    "legacy": {"reachable": False, "code": "IK_UNREACHABLE", "message": "out of reach"},
}

_PHASE_B_ERROR_CODES = (
    "LIFT_TORQUE",
    "INSUFFICIENT_EVIDENCE",
    "BUDGET_EXHAUSTED",
    "TARGET_DISPLACED",
    "NOT_HOLDING",
    "DROPPED",
    "CALIBRATION_CHANGED",
    "PLAN_STALE",
)


def _oriented_det() -> Detection:
    return Detection(
        label="banana",
        score=0.91,
        box_norm=(0.35, 0.40, 0.65, 0.58),
        frame_id=7,
        ts_ms=1730000000000.0,
        obb_corners_norm=[(0.36, 0.42), (0.64, 0.45), (0.62, 0.56), (0.38, 0.54)],
        angle_deg=12.5,
        angle_conf=0.88,
        height_m=0.035,
    )


def _banana_raw(score: float = 0.91) -> dict:
    return {
        "format": "xyxy",
        "x0": 0.35,
        "y0": 0.40,
        "x1": 0.65,
        "y1": 0.58,
        "score": score,
        "label": "banana",
        "obb_corners": [[0.36, 0.42], [0.64, 0.45], [0.62, 0.56], [0.38, 0.54]],
        "angle_deg": 12.5,
        "angle_conf": 0.88,
        "height_m": 0.035,
    }


def test_grasp_wire_python38_and_stdlib_only():
    src = pathlib.Path("rebot/_grasp_wire.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="rebot/_grasp_wire.py", feature_version=(3, 8))
    allowed_stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed_stdlib
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            assert node.module.split(".")[0] in allowed_stdlib


# --------------------------------------------------------------------------- REST & WS client


def test_rest_grasp_dry_run_adaptive_body_and_result(armd):
    armd.grasp_select_cap = True
    armd.dry_run_reply = dict(_ADAPTIVE_SELECTED_REPLY)
    prefs = {
        "vertical_weight": 0.3,
        "approach_side": "outward",
        "preferred_max_tilt_deg": 45.0,
        "hard": {"max_tilt_deg": 70.0},
    }
    ev = {"height_m": [0.032, 0.038], "payload_kg": 0.15}

    detail = armd.client.grasp_dry_run_detail(
        "banana",
        [0.35, 0.40, 0.65, 0.58],
        frame_id=7,
        ts_ms=1730000000000.0,
        strategy="adaptive",
        evidence=ev,
        pose_preferences=prefs,
        budget_ms=500,
    )
    assert detail["reachable"] is True
    assert detail["outcome"] == "selected"
    assert detail["pregrasp_mode"] == "cartesian"
    assert detail["expected_duration_s"] == pytest.approx(4.25)
    assert detail["selected_candidate"]["id"] == "side_0"
    assert detail["budget"]["is_pos_force_close"] is True
    assert armd.rest_grasp_bodies[-1] == {
        "label": "banana",
        "box_norm": [0.35, 0.40, 0.65, 0.58],
        "dry_run": True,
        "frame_id": 7,
        "ts_ms": 1730000000000.0,
        "strategy": "adaptive",
        "evidence": ev,
        "pose_preferences": prefs,
        "budget_ms": 500,
    }
    assert armd.acquires == []  # REST dry-run needs no lease

    # Tuple helper still works on adaptive infeasible replies
    armd.dry_run_reply = dict(_ADAPTIVE_INFEASIBLE_REPLY)
    assert armd.client.grasp_dry_run(
        "banana", [0.35, 0.40, 0.65, 0.58], strategy="adaptive"
    ) == (False, "LIFT_TORQUE", "joint 2 exceeds derated holding torque")

    # Unsupported task on REST dry-run normalizes detail fields
    armd.grasp_tasks_cap = True
    armd.unsupported_tasks = {"bad_task"}
    unsup = armd.client.grasp_dry_run_detail("banana", [0.35, 0.40, 0.65, 0.58], task="bad_task")
    assert unsup["reachable"] is False
    assert unsup["code"] == "TASK_UNSUPPORTED"
    assert unsup["task_supported"] is False
    assert unsup["task_reason"] == "TASK_UNSUPPORTED"


def test_legacy_grasp_omits_adaptive_fields(armd):
    armd.dry_run_reply = {"reachable": True, "code": None, "message": None}
    assert armd.client.grasp_dry_run("cup", [0.1, 0.2, 0.3, 0.4]) == (True, None, None)
    assert armd.rest_grasp_bodies[-1] == {"label": "cup", "box_norm": [0.1, 0.2, 0.3, 0.4], "dry_run": True}

    with open_arm(armd) as arm:
        det = _oriented_det()
        assert arm.grasp_dry_run(det) == (True, None, None)
        ws_dry = armd.action_bodies[-1][1]
        for key in ("strategy", "evidence", "pose_preferences", "budget_ms"):
            assert key not in ws_dry

        arm.grasp(det)
        ws_live = armd.action_bodies[-1][1]
        for key in ("strategy", "evidence", "pose_preferences", "budget_ms"):
            assert key not in ws_live

        # Explicit strategy="legacy" needs no adaptive capability bits and forwards "legacy"
        arm.grasp(det, strategy="legacy")
        assert armd.action_bodies[-1][1]["strategy"] == "legacy"
        assert "evidence" not in armd.action_bodies[-1][1]


def test_adaptive_capability_gates_raise_unsupported_before_sending(armd):
    det = _oriented_det()
    armd.detections = [_banana_raw()]

    # Neither grasp_select nor grasp_select_exec advertised
    with pytest.raises(UnsupportedError) as rest_err:
        armd.client.grasp_dry_run_detail("banana", [0.35, 0.40, 0.65, 0.58], strategy="adaptive")
    assert rest_err.value.code == "UNSUPPORTED" and "grasp_select" in rest_err.value.message
    with pytest.raises(UnsupportedError):
        armd.client.grasp_dry_run("banana", [0.35, 0.40, 0.65, 0.58], strategy="adaptive")
    assert armd.rest_grasp_bodies == []

    with open_arm(armd) as arm:
        n = len(armd.action_bodies)
        for call in (
            lambda: arm.session.grasp_dry_run_detail("banana", det.box_norm, strategy="adaptive"),
            lambda: arm.session.grasp_dry_run("banana", det.box_norm, strategy="adaptive"),
            lambda: arm.grasp_dry_run_detail(det, strategy="adaptive"),
            lambda: arm.grasp_dry_run(det, strategy="adaptive"),
        ):
            with pytest.raises(UnsupportedError) as info:
                call()
            assert "grasp_select" in info.value.message

        for call in (
            lambda: arm.session.grasp("banana", det.box_norm, strategy="adaptive"),
            lambda: arm.grasp(det, strategy="adaptive"),
        ):
            with pytest.raises(UnsupportedError) as info:
                call()
            assert "grasp_select_exec" in info.value.message

        with pytest.raises(UnsupportedError):
            arm.grasp_any("banana", strategy="adaptive")
        assert len(armd.action_bodies) == n

    # Only grasp_select=True (e.g. 5-DOF / wasm32): dry-run allowed, live execution still gated
    armd.grasp_select_cap = True
    armd.grasp_select_exec_cap = False
    armd.dry_run_reply = dict(_ADAPTIVE_SELECTED_REPLY)
    with open_arm(armd) as arm:
        detail = arm.grasp_dry_run_detail(det, strategy="adaptive")
        assert detail["outcome"] == "selected"
        n = len(armd.action_bodies)
        with pytest.raises(UnsupportedError) as info:
            arm.grasp(det, strategy="adaptive")
        assert "grasp_select_exec" in info.value.message
        with pytest.raises(UnsupportedError) as info:
            arm.grasp_any("banana", strategy="adaptive")
        assert "grasp_select_exec" in info.value.message
        assert len(armd.action_bodies) == n


@pytest.mark.parametrize("bad_strategy", ["auto", "Adaptive", "", 123, True])
def test_invalid_strategy_rejected_before_sending(armd, bad_strategy):
    armd.grasp_select_cap = True
    armd.grasp_select_exec_cap = True
    det = _oriented_det()
    with pytest.raises(ValueError, match="strategy"):
        armd.client.grasp_dry_run("banana", det.box_norm, strategy=bad_strategy)
    assert armd.rest_grasp_bodies == []

    with open_arm(armd) as arm:
        n = len(armd.action_bodies)
        for call in (
            lambda: arm.grasp(det, strategy=bad_strategy),
            lambda: arm.grasp_dry_run(det, strategy=bad_strategy),
            lambda: arm.grasp_dry_run_detail(det, strategy=bad_strategy),
            lambda: arm.grasp_any("banana", strategy=bad_strategy),
        ):
            with pytest.raises(ValueError, match="strategy"):
                call()
        assert len(armd.action_bodies) == n


@pytest.mark.parametrize("bad_budget", [True, False, 1.5, "500"])
def test_invalid_budget_ms_rejected_before_sending(armd, bad_budget):
    armd.grasp_select_cap = True
    armd.grasp_select_exec_cap = True
    det = _oriented_det()
    with pytest.raises(ValueError, match="budget_ms"):
        armd.client.grasp_dry_run("banana", det.box_norm, strategy="adaptive", budget_ms=bad_budget)
    assert armd.rest_grasp_bodies == []

    with open_arm(armd) as arm:
        n = len(armd.action_bodies)
        for call in (
            lambda: arm.grasp(det, strategy="adaptive", budget_ms=bad_budget),
            lambda: arm.grasp_dry_run(det, strategy="adaptive", budget_ms=bad_budget),
            lambda: arm.grasp_dry_run_detail(det, strategy="adaptive", budget_ms=bad_budget),
            lambda: arm.grasp_any("banana", strategy="adaptive", budget_ms=bad_budget),
        ):
            with pytest.raises(ValueError, match="budget_ms"):
                call()
        assert len(armd.action_bodies) == n


# --------------------------------------------------------------------------- Arm facade & evidence merge


def test_arm_adaptive_grasp_merges_detection_evidence_and_runs_grasp_any(armd):
    armd.grasp_select_cap = True
    armd.grasp_select_exec_cap = True
    armd.dry_run_reply = dict(_ADAPTIVE_SELECTED_REPLY)
    armd.detections = [_banana_raw()]
    prefs = {"approach_side": "lateral", "vertical_weight": 0.5}

    with open_arm(armd) as arm:
        det = arm.detect("banana")[0]
        # Detection fields merged under explicit caller evidence (caller overrides height_m)
        res = arm.grasp(
            det,
            strategy="adaptive",
            evidence={"height_m": [0.032, 0.038], "payload_kg": 0.15},
            pose_preferences=prefs,
            budget_ms=400,
        )
        assert res.holding is True and res.action.kind == "grasp"
        sent = armd.action_bodies[-1][1]
        assert sent["strategy"] == "adaptive"
        assert sent["pose_preferences"] == prefs
        assert sent["budget_ms"] == 400
        assert sent["evidence"] == {
            "obb_corners_norm": [[0.36, 0.42], [0.64, 0.45], [0.62, 0.56], [0.38, 0.54]],
            "angle_deg": 12.5,
            "angle_conf": 0.88,
            "height_m": [0.032, 0.038],
            "payload_kg": 0.15,
        }

        # When caller gives no evidence, Detection's height_m is forwarded directly
        detail = arm.grasp_dry_run_detail(det, strategy="adaptive")
        assert detail["outcome"] == "selected"
        assert armd.action_bodies[-1][1]["evidence"]["height_m"] == pytest.approx(0.035)

        # detection_evidence forwards finite angle_deg (even without angle_conf, e.g. OBB)
        partial_angle_det = Detection(label="cup", score=0.9, box_norm=(0.4, 0.4, 0.6, 0.6), angle_deg=30.0)
        arm.grasp_dry_run(partial_angle_det, strategy="adaptive")
        assert armd.action_bodies[-1][1]["evidence"] == {"angle_deg": pytest.approx(30.0)}

        # Plain detection without evidence fields omits "evidence"
        plain_det = Detection(label="cup", score=0.9, box_norm=(0.4, 0.4, 0.6, 0.6))
        arm.grasp_dry_run(plain_det, strategy="adaptive")
        assert "evidence" not in armd.action_bodies[-1][1]

        # grasp_any forwards adaptive kwargs to both dry_run and live grasp
        res_any = arm.grasp_any("banana", strategy="adaptive", pose_preferences=prefs, budget_ms=300)
        assert res_any.holding is True
        dry_body = armd.action_bodies[-2][1]
        live_body = armd.action_bodies[-1][1]
        assert dry_body["dry_run"] is True and dry_body["strategy"] == "adaptive" and dry_body["budget_ms"] == 300
        assert "dry_run" not in live_body and live_body["strategy"] == "adaptive" and live_body["budget_ms"] == 300


# --------------------------------------------------------------------------- Error codes & hints (SDK)


def test_phase_b_error_hints_and_server_checked_hint_precedence(armd):
    armd.grasp_select_cap = True
    armd.grasp_select_exec_cap = True

    for code in _PHASE_B_ERROR_CODES:
        assert code in _HINTS and _HINTS[code]
        status = ActionStatus.from_dict({"id": 7, "kind": "grasp", "state": "failed", "code": code})
        obs = ArmStatus.from_dict({"safety_state": "Armed", "epoch_id": 1})
        with pytest.raises(ActionFailed) as af:
            _call_with_hints(
                lambda c=code, s=status, o=obs: (_ for _ in ()).throw(ActionFailed(c, "raw detail", s, o)),
                "grasp of 'banana'",
            )
        assert af.value.code == code
        assert _HINTS[code] in af.value.message and "raw detail" in af.value.message

    # Live WS 422 refusal with server-checked hint overrides static _HINTS and preserves failing_phase/outcome
    armd.action_reject = (
        422,
        "LIFT_TORQUE",
        {
            "message": "joint 2 exceeds derated holding torque",
            "failing_phase": "lift",
            "outcome": "infeasible",
            "hint": "legacy grasp reachable",
        },
    )
    with open_arm(armd) as arm:
        with pytest.raises(ArmCommandRejected) as rej:
            arm.grasp(_oriented_det(), strategy="adaptive")
        armd.action_reject = None
    assert rej.value.code == "LIFT_TORQUE"
    assert "legacy grasp reachable" in rej.value.message
    assert _HINTS["LIFT_TORQUE"] not in rej.value.message
    assert rej.value.raw["failing_phase"] == "lift"
    assert rej.value.raw["outcome"] == "infeasible"

    # Without server hint, falls back to static _HINTS
    armd.action_reject = (
        422,
        "INSUFFICIENT_EVIDENCE",
        {
            "message": "no height_m",
            "failing_phase": "evidence",
            "outcome": "insufficient_evidence",
        },
    )
    with open_arm(armd) as arm:
        with pytest.raises(ArmCommandRejected) as rej2:
            arm.grasp(_oriented_det(), strategy="adaptive")
        armd.action_reject = None
    assert rej2.value.code == "INSUFFICIENT_EVIDENCE"
    assert _HINTS["INSUFFICIENT_EVIDENCE"] in rej2.value.message
    assert rej2.value.raw["failing_phase"] == "evidence"
    assert rej2.value.raw["outcome"] == "insufficient_evidence"


# --------------------------------------------------------------------------- MCP server


def _mcp_body(res) -> dict:
    texts = [c.text for c in res.content if c.type == "text"]
    return json.loads(texts[-1])


@pytest.mark.asyncio
async def test_mcp_grasp_dry_run_adaptive_and_gates(armd):
    pytest.importorskip("mcp")
    from unittest.mock import MagicMock

    from mcp import Client

    from rebot_companion.mcp_server import HINTS, Controller, build_server, map_exception

    armd.devplat = True
    armd.grasp_select_cap = False
    armd.grasp_select_exec_cap = False

    ctrl = Controller(armd.client, grabber=MagicMock(), detector=MagicMock(), auto_lease=False)
    server = build_server(ctrl)
    try:
        async with Client(server) as c:
            tool_names = {t.name for t in (await c.list_tools()).tools}
            assert "grasp" not in tool_names
            assert len(tool_names) == 42

            # 1. Capability gate before enabling grasp_select
            res_dry_no_cap = await c.call_tool(
                "grasp_dry_run",
                {"label": "banana", "box_norm": [0.35, 0.40, 0.65, 0.58], "strategy": "adaptive"},
            )
            assert res_dry_no_cap.is_error and _mcp_body(res_dry_no_cap)["code"] == "UNSUPPORTED"
            assert armd.rest_grasp_bodies == []

            # 2. Legacy grasp_dry_run returns exact 3 keys; adaptive returns full detail + optional hint
            armd.grasp_select_cap = True
            ctrl._schema = None
            armd.dry_run_reply = {"reachable": True, "code": None, "message": None}
            leg_dry = await c.call_tool(
                "grasp_dry_run",
                {"label": "banana", "box_norm": [0.35, 0.40, 0.65, 0.58]},
            )
            assert not leg_dry.is_error
            assert _mcp_body(leg_dry) == {"reachable": True, "code": None, "message": None}

            # Explicit legacy with adaptive fields forwards them and still returns exact 3 keys
            leg_explicit = await c.call_tool(
                "grasp_dry_run",
                {
                    "label": "banana",
                    "box_norm": [0.35, 0.40, 0.65, 0.58],
                    "strategy": "legacy",
                    "budget_ms": 200,
                },
            )
            assert not leg_explicit.is_error
            assert _mcp_body(leg_explicit) == {"reachable": True, "code": None, "message": None}
            assert armd.rest_grasp_bodies[-1]["strategy"] == "legacy"
            assert armd.rest_grasp_bodies[-1]["budget_ms"] == 200

            armd.dry_run_reply = dict(
                _ADAPTIVE_SELECTED_REPLY,
                grasp_selection={"candidates_evaluated": 4, "selected_id": "side_0"},
            )
            ad_dry = await c.call_tool(
                "grasp_dry_run",
                {
                    "label": "banana",
                    "box_norm": [0.35, 0.40, 0.65, 0.58],
                    "strategy": "adaptive",
                    "evidence": {"payload_kg": 0.15},
                    "pose_preferences": {"approach_side": "outward"},
                    "budget_ms": 500,
                },
            )
            assert not ad_dry.is_error
            ad_body = _mcp_body(ad_dry)
            assert ad_body["reachable"] is True
            assert ad_body["strategy"] == "adaptive"
            assert ad_body["outcome"] == "selected"
            assert ad_body["pregrasp_mode"] == "cartesian"
            assert ad_body["expected_duration_s"] == pytest.approx(4.25)
            assert ad_body["selected_candidate"]["id"] == "side_0"
            assert ad_body["margins"]["clearance_m"] == pytest.approx(0.015)
            assert ad_body["budget"]["is_pos_force_close"] is True
            assert ad_body["grasp_selection"] == {"candidates_evaluated": 4, "selected_id": "side_0"}
            assert "hint" not in ad_body  # omitted when server did not verify an alternative
            assert armd.rest_grasp_bodies[-1]["strategy"] == "adaptive"
            assert armd.rest_grasp_bodies[-1]["budget_ms"] == 500

            # Adaptive dry-run infeasible with server-checked hint vs without hint
            armd.dry_run_reply = dict(_ADAPTIVE_INFEASIBLE_REPLY)
            inf_body = _mcp_body(
                await c.call_tool(
                    "grasp_dry_run",
                    {"label": "banana", "box_norm": [0.35, 0.40, 0.65, 0.58], "strategy": "adaptive"},
                )
            )
            assert inf_body["reachable"] is False
            assert inf_body["code"] == "LIFT_TORQUE"
            assert inf_body["failing_phase"] == "lift"
            assert inf_body["hint"] == "legacy grasp reachable"
            assert "selected_candidate" not in inf_body
            assert "grasp_selection" not in inf_body

            armd.dry_run_reply = dict(_ADAPTIVE_NO_HINT_REPLY)
            no_hint_body = _mcp_body(
                await c.call_tool(
                    "grasp_dry_run",
                    {"label": "banana", "box_norm": [0.35, 0.40, 0.65, 0.58], "strategy": "adaptive"},
                )
            )
            assert no_hint_body["outcome"] == "insufficient_evidence"
            assert "hint" not in no_hint_body

            # _action_dict includes holding field
            await c.call_tool("take_control", {})
            await c.call_tool("enable", {})
            g_res = await c.call_tool("gripper", {"command": "open"})
            assert not g_res.is_error
            assert "holding" in _mcp_body(g_res)
    finally:
        ctrl.shutdown()

    # 3. map_exception covers all Phase B HINTS, preserves failing_phase/outcome, and prefers server hint
    for code in (*_PHASE_B_ERROR_CODES, "GRASP_TIMEOUT"):
        assert code in HINTS and HINTS[code]
        tf = map_exception(
            ArmCommandRejected({"code": code, "message": "detail", "failing_phase": "lift", "outcome": "infeasible"})
        )
        assert tf is not None
        assert tf.code == code
        assert tf.hint == HINTS[code]
        assert tf.extra["failing_phase"] == "lift"
        assert tf.extra["outcome"] == "infeasible"

    tf_server_hint = map_exception(
        ArmCommandRejected(
            {
                "code": "LIFT_TORQUE",
                "message": "exceeds torque",
                "failing_phase": "lift",
                "outcome": "infeasible",
                "hint": "try relaxing hard.max_tilt_deg",
            }
        )
    )
    assert tf_server_hint is not None
    assert tf_server_hint.hint == "try relaxing hard.max_tilt_deg"
    assert tf_server_hint.extra["failing_phase"] == "lift"
    assert tf_server_hint.extra["outcome"] == "infeasible"
