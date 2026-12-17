"""Fix 1 contract tests: point-only grasp safety & click-selection payload."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fake_armd import open_arm

from rebot import Detection, UnsupportedError
from rebot._grasp_wire import build_grasp_body

POINT = (0.45, 0.55)
BOX = (0.2, 0.1, 0.7, 0.9)
EXACT_POINT_ONLY_UNSUPPORTED_MSG = (
    "point_norm needs the ibvs_mask grasp backend, which this armd does not advertise as available; "
    "pass box=... or a detection"
)


@pytest.mark.parametrize(
    "backends",
    [
        None,
        [],
        [{"name": "top_down", "available": True}, {"name": "adaptive", "available": True}],
        [{"name": "ibvs_mask", "available": False, "reason": "FastSAM offline"}],
    ],
)
def test_point_only_without_ibvs_mask_fails_closed_everywhere(armd, backends):
    armd.grasp_backends_cap = backends
    schema = SimpleNamespace(capabilities=None if backends is None else {"grasp_backends": backends})

    with pytest.raises(UnsupportedError) as exc_info:
        build_grasp_body(point_norm=POINT, schema=schema)
    assert exc_info.value.message == EXACT_POINT_ONLY_UNSUPPORTED_MSG

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        with pytest.raises(UnsupportedError) as exc_info:
            rest_fn(point_norm=POINT)
        assert exc_info.value.message == EXACT_POINT_ONLY_UNSUPPORTED_MSG
        with pytest.raises(UnsupportedError) as exc_info:
            rest_fn("cup", point_norm=POINT)
        assert exc_info.value.message == EXACT_POINT_ONLY_UNSUPPORTED_MSG
    assert not armd.rest_grasp_bodies

    with open_arm(armd) as arm:
        for ws_fn in (
            arm.grasp,
            arm.grasp_dry_run,
            arm.grasp_dry_run_detail,
            arm.session.grasp,
            arm.session.grasp_dry_run,
        ):
            with pytest.raises(UnsupportedError) as exc_info:
                ws_fn(point_norm=POINT)
            assert exc_info.value.message == EXACT_POINT_ONLY_UNSUPPORTED_MSG
            with pytest.raises(UnsupportedError) as exc_info:
                ws_fn("cup", point_norm=POINT)
            assert exc_info.value.message == EXACT_POINT_ONLY_UNSUPPORTED_MSG
    assert not armd.rest_grasp_bodies
    assert not armd.action_bodies


@pytest.mark.parametrize("strategy", [None, "ibvs", "ibvs_mask"])
def test_point_only_with_available_ibvs_mask_omits_box_and_optional_label(armd, strategy):
    armd.grasp_backends_cap = [{"name": "ibvs_mask", "available": True}]
    schema = SimpleNamespace(capabilities={"grasp_backends": armd.grasp_backends_cap})

    body_anon = build_grasp_body(point_norm=POINT, strategy=strategy, schema=schema)
    assert body_anon == {"point_norm": list(POINT), "strategy": "ibvs_mask"}
    assert "box_norm" not in body_anon and "label" not in body_anon

    body_lbl = build_grasp_body("cup", point_norm=POINT, strategy=strategy, schema=schema)
    assert body_lbl == {"label": "cup", "point_norm": list(POINT), "strategy": "ibvs_mask"}
    assert "box_norm" not in body_lbl

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        rest_fn(point_norm=POINT, strategy=strategy)
        assert armd.rest_grasp_bodies[-1] == {
            "point_norm": list(POINT),
            "strategy": "ibvs_mask",
            "dry_run": True,
        }
        rest_fn("cup", point_norm=POINT, strategy=strategy)
        assert armd.rest_grasp_bodies[-1] == {
            "label": "cup",
            "point_norm": list(POINT),
            "strategy": "ibvs_mask",
            "dry_run": True,
        }

    with open_arm(armd) as arm:
        for ws_fn, is_dry in (
            (arm.grasp, False),
            (arm.grasp_dry_run, True),
            (arm.grasp_dry_run_detail, True),
            (arm.session.grasp, False),
            (arm.session.grasp_dry_run, True),
        ):
            ws_fn(point_norm=POINT, strategy=strategy)
            expected = {"point_norm": list(POINT), "strategy": "ibvs_mask"}
            if is_dry:
                expected["dry_run"] = True
            assert armd.action_bodies[-1][1] == expected

            ws_fn("cup", point_norm=POINT, strategy=strategy)
            expected_lbl = {"label": "cup", "point_norm": list(POINT), "strategy": "ibvs_mask"}
            if is_dry:
                expected_lbl["dry_run"] = True
            assert armd.action_bodies[-1][1] == expected_lbl


@pytest.mark.parametrize("strategy", ["adaptive", "legacy", "top_down", "custom_vla"])
def test_point_only_rejects_incompatible_explicit_strategy(armd, strategy):
    armd.grasp_backends_cap = [
        {"name": "top_down", "available": True},
        {"name": "adaptive", "available": True},
        {"name": "ibvs_mask", "available": True},
        {"name": "custom_vla", "available": True},
    ]
    schema = SimpleNamespace(capabilities={"grasp_backends": armd.grasp_backends_cap})

    with pytest.raises(ValueError):
        build_grasp_body(point_norm=POINT, strategy=strategy, schema=schema)

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        with pytest.raises(ValueError):
            rest_fn(point_norm=POINT, strategy=strategy)
    assert not armd.rest_grasp_bodies

    with open_arm(armd) as arm:
        for ws_fn in (
            arm.grasp,
            arm.grasp_dry_run,
            arm.grasp_dry_run_detail,
            arm.session.grasp,
            arm.session.grasp_dry_run,
        ):
            with pytest.raises(ValueError):
                ws_fn(point_norm=POINT, strategy=strategy)
    assert not armd.rest_grasp_bodies
    assert not armd.action_bodies


def test_point_only_adaptive_raises_value_error_even_when_adaptive_unavailable(armd):
    armd.grasp_backends_cap = [{"name": "top_down", "available": True}]
    armd.grasp_select_cap = False
    armd.grasp_select_exec_cap = False
    schema = SimpleNamespace(capabilities={"grasp_backends": armd.grasp_backends_cap})

    with pytest.raises(ValueError, match="ibvs_mask"):
        build_grasp_body(point_norm=POINT, strategy="adaptive", schema=schema)

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        with pytest.raises(ValueError, match="ibvs_mask"):
            rest_fn(point_norm=POINT, strategy="adaptive")
    assert not armd.rest_grasp_bodies

    with open_arm(armd) as arm:
        for ws_fn in (
            arm.grasp,
            arm.grasp_dry_run,
            arm.grasp_dry_run_detail,
            arm.session.grasp,
            arm.session.grasp_dry_run,
        ):
            with pytest.raises(ValueError, match="ibvs_mask"):
                ws_fn(point_norm=POINT, strategy="adaptive")
    assert not armd.rest_grasp_bodies
    assert not armd.action_bodies


def test_box_or_detection_with_point_unchanged_without_ibvs_mask(armd):
    armd.grasp_backends_cap = [{"name": "top_down", "available": True}]
    det = Detection(label="cup", score=0.9, box_norm=BOX, frame_id=7, ts_ms=1000.0)

    armd.client.grasp_dry_run("cup", BOX, point_norm=POINT)
    assert armd.rest_grasp_bodies[-1] == {
        "label": "cup",
        "box_norm": list(BOX),
        "point_norm": list(POINT),
        "dry_run": True,
    }

    with open_arm(armd) as arm:
        arm.grasp("cup", BOX, point_norm=POINT)
        assert armd.action_bodies[-1][1] == {
            "label": "cup",
            "box_norm": list(BOX),
            "point_norm": list(POINT),
        }
        arm.grasp_dry_run_detail(det, point_norm=POINT)
        assert armd.action_bodies[-1][1] == {
            "label": "cup",
            "box_norm": list(BOX),
            "frame_id": 7,
            "ts_ms": 1000.0,
            "point_norm": list(POINT),
            "dry_run": True,
        }


@pytest.mark.asyncio
async def test_mcp_point_only_contract(armd):
    pytest.importorskip("mcp")
    from mcp import Client

    from rebot_companion.mcp_server import Controller, build_server

    armd.grasp_backends_cap = [{"name": "top_down", "available": True}]
    ctrl = Controller(armd.client, grabber=MagicMock(), detector=MagicMock(), read_only=True)
    try:
        async with Client(build_server(ctrl)) as client:
            reply = await client.call_tool("grasp_dry_run", {"point_norm": list(POINT)})
            assert reply.is_error
            err = json.loads(reply.content[-1].text)
            assert err["code"] == "UNSUPPORTED"
            assert err["message"] == f"UNSUPPORTED: {EXACT_POINT_ONLY_UNSUPPORTED_MSG}"
            assert not armd.rest_grasp_bodies

            reply = await client.call_tool("grasp_dry_run", {"point_norm": list(POINT), "strategy": "adaptive"})
            assert reply.is_error
            assert not armd.rest_grasp_bodies

            armd.grasp_backends_cap = [{"name": "ibvs_mask", "available": True}]
            reply = await client.call_tool("grasp_dry_run", {"point_norm": list(POINT)})
            assert not reply.is_error, reply.content
            assert armd.rest_grasp_bodies[-1] == {
                "point_norm": list(POINT),
                "strategy": "ibvs_mask",
                "dry_run": True,
            }
    finally:
        ctrl.shutdown()
