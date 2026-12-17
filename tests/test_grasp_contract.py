"""Fix 1 & Fix 2 contract tests: point-only grasp safety, click selection, and wire strategy mapping."""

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


def test_unlabelled_box_with_point_defaults_label_to_object_without_ibvs_mask(armd):
    armd.grasp_backends_cap = [{"name": "top_down", "available": True}]
    schema = SimpleNamespace(capabilities={"grasp_backends": armd.grasp_backends_cap})

    assert build_grasp_body(None, BOX, point_norm=POINT, schema=schema) == {
        "label": "object",
        "box_norm": list(BOX),
        "point_norm": list(POINT),
    }

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        rest_fn(box_norm=BOX, point_norm=POINT)
        assert armd.rest_grasp_bodies[-1] == {
            "label": "object",
            "box_norm": list(BOX),
            "point_norm": list(POINT),
            "dry_run": True,
        }

    with open_arm(armd) as arm:
        arm.grasp(box=BOX, point_norm=POINT)
        assert armd.action_bodies[-1][1] == {
            "label": "object",
            "box_norm": list(BOX),
            "point_norm": list(POINT),
        }
        arm.grasp_dry_run(box=BOX, point_norm=POINT)
        assert armd.action_bodies[-1][1] == {
            "label": "object",
            "box_norm": list(BOX),
            "point_norm": list(POINT),
            "dry_run": True,
        }
        arm.session.grasp(None, BOX, point_norm=POINT)
        assert armd.action_bodies[-1][1] == {
            "label": "object",
            "box_norm": list(BOX),
            "point_norm": list(POINT),
        }


@pytest.mark.asyncio
async def test_mcp_unlabelled_box_with_point_defaults_label_to_object(armd):
    pytest.importorskip("mcp")
    from mcp import Client

    from rebot_companion.mcp_server import Controller, build_server

    armd.grasp_backends_cap = [{"name": "top_down", "available": True}]
    ctrl = Controller(armd.client, grabber=MagicMock(), detector=MagicMock(), read_only=True)
    try:
        async with Client(build_server(ctrl)) as client:
            reply = await client.call_tool(
                "grasp_dry_run",
                {"box_norm": list(BOX), "point_norm": list(POINT)},
            )
            assert not reply.is_error, reply.content
            assert armd.rest_grasp_bodies[-1] == {
                "label": "object",
                "box_norm": list(BOX),
                "point_norm": list(POINT),
                "dry_run": True,
            }
    finally:
        ctrl.shutdown()


@pytest.mark.parametrize("strategy", ["ibvs", "ibvs_mask"])
@pytest.mark.parametrize(
    ("backends", "reason_fragment"),
    [
        ([{"name": "top_down", "available": True}], "not advertised"),
        ([{"name": "ibvs_mask", "available": False, "reason": "FastSAM offline"}], "FastSAM offline"),
    ],
)
def test_point_only_explicit_ibvs_unsupported_preserves_contract_and_reason(
    armd, strategy, backends, reason_fragment
):
    armd.grasp_backends_cap = backends
    schema = SimpleNamespace(capabilities={"grasp_backends": backends})

    def _assert_msg(exc: UnsupportedError) -> None:
        assert EXACT_POINT_ONLY_UNSUPPORTED_MSG in exc.message
        assert reason_fragment in exc.message

    with pytest.raises(UnsupportedError) as exc_info:
        build_grasp_body(point_norm=POINT, strategy=strategy, schema=schema)
    _assert_msg(exc_info.value)

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        with pytest.raises(UnsupportedError) as exc_info:
            rest_fn(point_norm=POINT, strategy=strategy)
        _assert_msg(exc_info.value)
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
                ws_fn(point_norm=POINT, strategy=strategy)
            _assert_msg(exc_info.value)
    assert not armd.rest_grasp_bodies
    assert not armd.action_bodies


@pytest.mark.parametrize("strategy", ["top_down", "unknown_plugin"])
def test_point_only_unadvertised_incompatible_strategy_raises_value_error_without_dispatch(armd, strategy):
    from rebot._grasp_wire import _prepare_grasp_body

    armd.grasp_backends_cap = [{"name": "adaptive", "available": True}]
    schema = SimpleNamespace(capabilities={"grasp_backends": armd.grasp_backends_cap})

    with pytest.raises(ValueError, match="point_norm.*ibvs_mask"):
        build_grasp_body(point_norm=POINT, strategy=strategy, schema=schema)

    schema_calls = 0

    def _fail_if_called():
        nonlocal schema_calls
        schema_calls += 1
        return schema

    with pytest.raises(ValueError, match="point_norm.*ibvs_mask"):
        _prepare_grasp_body(_fail_if_called, None, None, dry_run=True, point_norm=POINT, strategy=strategy)
    assert schema_calls == 0

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        with pytest.raises(ValueError, match="point_norm.*ibvs_mask"):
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
            with pytest.raises(ValueError, match="point_norm.*ibvs_mask"):
                ws_fn(point_norm=POINT, strategy=strategy)
    assert not armd.rest_grasp_bodies
    assert not armd.action_bodies


def test_fake_armd_grasp_body_ok_rejects_point_only_without_ibvs_strategy():
    from _fake_armd_grasp import grasp_body_ok

    assert not grasp_body_ok({"point_norm": list(POINT)})
    assert not grasp_body_ok({"point_norm": list(POINT), "strategy": "legacy"})
    assert grasp_body_ok({"point_norm": list(POINT), "strategy": "ibvs_mask"})
    assert grasp_body_ok({"point_norm": list(POINT), "strategy": "ibvs"})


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


# --------------------------------------------------------------------------- Fix 2: canonical wire strategy mapping


@pytest.mark.parametrize(("strategy", "wire_strategy"), [("top_down", "legacy"), ("legacy", "legacy")])
def test_top_down_and_legacy_serialize_to_legacy_across_all_surfaces(armd, strategy, wire_strategy):
    armd.grasp_backends_cap = [{"name": "top_down", "available": True}]
    armd.detections = [{"label": "cup", "score": 0.9, "format": "xyxy", "x0": 0.2, "y0": 0.1, "x1": 0.7, "y1": 0.9}]
    schema = SimpleNamespace(capabilities={"grasp_backends": armd.grasp_backends_cap})

    body = build_grasp_body("cup", BOX, strategy=strategy, schema=schema)
    assert body["strategy"] == wire_strategy

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        rest_fn("cup", BOX, strategy=strategy)
        assert armd.rest_grasp_bodies[-1] == {
            "label": "cup",
            "box_norm": list(BOX),
            "strategy": wire_strategy,
            "dry_run": True,
        }
    assert armd.acquires == []

    with open_arm(armd) as arm:
        for ws_fn, is_dry in (
            (arm.grasp, False),
            (arm.grasp_dry_run, True),
            (arm.grasp_dry_run_detail, True),
            (arm.session.grasp, False),
        ):
            ws_fn("cup", BOX, strategy=strategy)
            expected = {"label": "cup", "box_norm": list(BOX), "strategy": wire_strategy}
            if is_dry:
                expected["dry_run"] = True
            assert armd.action_bodies[-1][1] == expected

        assert arm.grasp_any("cup", strategy=strategy).holding
        dry, live = [b for _, b in armd.action_bodies[-2:]]
        assert dry["dry_run"] and "dry_run" not in live
        assert dry["strategy"] == wire_strategy
        assert live["strategy"] == wire_strategy


def test_top_down_unavailable_raises_unsupported_without_dispatch(armd):
    armd.grasp_backends_cap = [{"name": "top_down", "available": False, "reason": "table unset"}]
    schema = SimpleNamespace(capabilities={"grasp_backends": armd.grasp_backends_cap})

    with pytest.raises(UnsupportedError, match="table unset"):
        build_grasp_body("cup", BOX, strategy="top_down", schema=schema)

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        with pytest.raises(UnsupportedError, match="table unset"):
            rest_fn("cup", BOX, strategy="top_down")
    assert not armd.rest_grasp_bodies

    with open_arm(armd) as arm:
        for ws_fn in (arm.grasp, arm.grasp_dry_run, arm.grasp_dry_run_detail, arm.session.grasp):
            with pytest.raises(UnsupportedError, match="table unset"):
                ws_fn("cup", BOX, strategy="top_down")
        with pytest.raises(UnsupportedError, match="table unset"):
            arm.grasp_any("cup", strategy="top_down")
    assert not armd.rest_grasp_bodies
    assert not armd.action_bodies


def test_top_down_unadvertised_raises_value_error_without_dispatch(armd):
    armd.grasp_backends_cap = [{"name": "adaptive", "available": True}]
    schema = SimpleNamespace(capabilities={"grasp_backends": armd.grasp_backends_cap})

    with pytest.raises(ValueError, match="strategy"):
        build_grasp_body("cup", BOX, strategy="top_down", schema=schema)

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        with pytest.raises(ValueError, match="strategy"):
            rest_fn("cup", BOX, strategy="top_down")
    assert not armd.rest_grasp_bodies

    with open_arm(armd) as arm:
        for ws_fn in (arm.grasp, arm.grasp_dry_run, arm.grasp_dry_run_detail, arm.session.grasp):
            with pytest.raises(ValueError, match="strategy"):
                ws_fn("cup", BOX, strategy="top_down")
        with pytest.raises(ValueError, match="strategy"):
            arm.grasp_any("cup", strategy="top_down")
    assert not armd.rest_grasp_bodies
    assert not armd.action_bodies


def test_adaptive_strategy_serializes_as_adaptive(armd):
    armd.grasp_select_cap = True
    armd.grasp_select_exec_cap = True
    armd.grasp_backends_cap = [{"name": "adaptive", "available": True}]
    armd.detections = [{"label": "cup", "score": 0.9, "format": "xyxy", "x0": 0.2, "y0": 0.1, "x1": 0.7, "y1": 0.9}]
    schema = SimpleNamespace(
        capabilities={"grasp_select": True, "grasp_select_exec": True, "grasp_backends": armd.grasp_backends_cap}
    )

    assert build_grasp_body("cup", BOX, strategy="adaptive", schema=schema)["strategy"] == "adaptive"

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        rest_fn("cup", BOX, strategy="adaptive")
        assert armd.rest_grasp_bodies[-1]["strategy"] == "adaptive"

    with open_arm(armd) as arm:
        for ws_fn in (arm.grasp, arm.grasp_dry_run, arm.grasp_dry_run_detail, arm.session.grasp):
            ws_fn("cup", BOX, strategy="adaptive")
            assert armd.action_bodies[-1][1]["strategy"] == "adaptive"
        assert arm.grasp_any("cup", strategy="adaptive").holding
        dry, live = [b for _, b in armd.action_bodies[-2:]]
        assert dry["strategy"] == "adaptive" and live["strategy"] == "adaptive"


def test_ibvs_alias_with_box_looks_up_ibvs_mask_and_serializes_as_ibvs_mask(armd):
    armd.grasp_backends_cap = [{"name": "ibvs_mask", "available": True}]
    armd.detections = [{"label": "cup", "score": 0.9, "format": "xyxy", "x0": 0.2, "y0": 0.1, "x1": 0.7, "y1": 0.9}]
    schema = SimpleNamespace(capabilities={"grasp_backends": armd.grasp_backends_cap})

    body = build_grasp_body("cup", BOX, strategy="ibvs", schema=schema)
    assert body == {"label": "cup", "box_norm": list(BOX), "strategy": "ibvs_mask"}

    for rest_fn in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        rest_fn("cup", BOX, strategy="ibvs")
        assert armd.rest_grasp_bodies[-1] == {
            "label": "cup",
            "box_norm": list(BOX),
            "strategy": "ibvs_mask",
            "dry_run": True,
        }

    with open_arm(armd) as arm:
        for ws_fn, is_dry in (
            (arm.grasp, False),
            (arm.grasp_dry_run, True),
            (arm.grasp_dry_run_detail, True),
            (arm.session.grasp, False),
        ):
            ws_fn("cup", BOX, strategy="ibvs")
            expected = {"label": "cup", "box_norm": list(BOX), "strategy": "ibvs_mask"}
            if is_dry:
                expected["dry_run"] = True
            assert armd.action_bodies[-1][1] == expected

        assert arm.grasp_any("cup", strategy="ibvs").holding
        dry, live = [b for _, b in armd.action_bodies[-2:]]
        assert dry["strategy"] == "ibvs_mask" and live["strategy"] == "ibvs_mask"

    # Looking up "ibvs_mask" fails closed when absent or unavailable.
    armd.grasp_backends_cap = [{"name": "top_down", "available": True}]
    with pytest.raises(UnsupportedError, match="not advertised"):
        armd.client.grasp_dry_run("cup", BOX, strategy="ibvs")
    armd.grasp_backends_cap = [{"name": "ibvs_mask", "available": False, "reason": "mask model missing"}]
    with pytest.raises(UnsupportedError, match="mask model missing"):
        armd.client.grasp_dry_run("cup", BOX, strategy="ibvs")


@pytest.mark.asyncio
async def test_mcp_grasp_dry_run_wire_strategy_mapping(armd):
    pytest.importorskip("mcp")
    from mcp import Client

    from rebot_companion.mcp_server import Controller, build_server

    armd.grasp_select_cap = True
    armd.grasp_backends_cap = [
        {"name": "top_down", "available": True},
        {"name": "adaptive", "available": True},
        {"name": "ibvs_mask", "available": True},
    ]
    ctrl = Controller(armd.client, grabber=MagicMock(), detector=MagicMock(), read_only=True)
    try:
        async with Client(build_server(ctrl)) as client:
            for strategy, expected_wire in (
                ("top_down", "legacy"),
                ("legacy", "legacy"),
                ("adaptive", "adaptive"),
                ("ibvs", "ibvs_mask"),
            ):
                reply = await client.call_tool(
                    "grasp_dry_run",
                    {"strategy": strategy, "label": "cup", "box_norm": list(BOX)},
                )
                assert not reply.is_error, reply.content
                assert armd.rest_grasp_bodies[-1] == {
                    "label": "cup",
                    "box_norm": list(BOX),
                    "strategy": expected_wire,
                    "dry_run": True,
                }

            before = len(armd.rest_grasp_bodies)
            armd.grasp_backends_cap = [{"name": "top_down", "available": False, "reason": "table unset"}]
            reply = await client.call_tool(
                "grasp_dry_run",
                {"strategy": "top_down", "label": "cup", "box_norm": list(BOX)},
            )
            assert reply.is_error
            err = json.loads(reply.content[-1].text)
            assert err["code"] == "UNSUPPORTED" and "table unset" in err["message"]
            assert len(armd.rest_grasp_bodies) == before

            armd.grasp_backends_cap = [{"name": "adaptive", "available": True}]
            reply = await client.call_tool(
                "grasp_dry_run",
                {"strategy": "top_down", "label": "cup", "box_norm": list(BOX)},
            )
            assert reply.is_error
            assert len(armd.rest_grasp_bodies) == before
    finally:
        ctrl.shutdown()


def test_point_only_ibvs_error_precedes_secondary_capability_checks(armd):
    armd.grasp_backends_cap = [{"name": "ibvs_mask", "available": False, "reason": "FastSAM offline"}]
    armd.grasp_select_cap = False
    armd.grasp_select_exec_cap = False

    with pytest.raises(UnsupportedError) as exc_info:
        armd.client.grasp_dry_run(point_norm=POINT, strategy="ibvs", budget_ms=500)
    assert EXACT_POINT_ONLY_UNSUPPORTED_MSG in exc_info.value.message
    assert "FastSAM offline" in exc_info.value.message

    with pytest.raises(UnsupportedError) as exc_info:
        armd.client.grasp_dry_run(point_norm=POINT, task="pick")
    assert EXACT_POINT_ONLY_UNSUPPORTED_MSG in exc_info.value.message

    with open_arm(armd) as arm:
        with pytest.raises(UnsupportedError) as exc_info:
            arm.grasp(point_norm=POINT, strategy="ibvs", budget_ms=500)
        assert EXACT_POINT_ONLY_UNSUPPORTED_MSG in exc_info.value.message
        assert "FastSAM offline" in exc_info.value.message

        with pytest.raises(UnsupportedError) as exc_info:
            arm.session.grasp_dry_run(point_norm=POINT, strategy="ibvs", budget_ms=500)
        assert EXACT_POINT_ONLY_UNSUPPORTED_MSG in exc_info.value.message
        assert "FastSAM offline" in exc_info.value.message

    assert not armd.rest_grasp_bodies
    assert not armd.action_bodies
