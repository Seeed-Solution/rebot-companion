"""Plugin discovery and point-selected grasps through the SDK and lease-free MCP tool."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fake_armd import open_arm

from rebot import Detection, UnsupportedError
from rebot._grasp_wire import build_grasp_body, validate_grasp_strategy

POINT = (0.45, 0.55)
CLICK_BOX = (0.42, 0.52, 0.48, 0.58)
STRATEGIES = ("ibvs_mask", "ibvs", "custom_vla")


@pytest.mark.parametrize("strategy", ("ibvs_mask", "ibvs"))
def test_plugin_through_sdk(armd, strategy):
    armd.grasp_backends_cap = [{"name": "ibvs_mask", "available": True}, {"name": "custom_vla", "available": True}]
    armd.detections = [{"label": "cup", "score": 0.9, "format": "xyxy", "x0": 0.3, "y0": 0.4, "x1": 0.6, "y1": 0.7}]

    for dry_run in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        dry_run("object", point_norm=POINT, strategy=strategy)
        assert armd.rest_grasp_bodies[-1] == {
            "label": "object",
            "point_norm": list(POINT),
            "strategy": "ibvs_mask",
            "dry_run": True,
        }
        dry_run(point_norm=POINT, strategy=strategy)
        assert armd.rest_grasp_bodies[-1] == {
            "point_norm": list(POINT),
            "strategy": "ibvs_mask",
            "dry_run": True,
        }
    assert armd.acquires == []

    with open_arm(armd) as arm:
        for call in (arm.grasp, arm.grasp_dry_run, arm.grasp_dry_run_detail):
            call("object", point_norm=POINT, strategy=strategy)
            body = armd.action_bodies[-1][1]
            assert body["label"] == "object"
            assert "box_norm" not in body
            assert body["point_norm"] == list(POINT)
            assert body["strategy"] == "ibvs_mask"

            call(point_norm=POINT, strategy=strategy)
            body = armd.action_bodies[-1][1]
            assert "label" not in body
            assert "box_norm" not in body
            assert body["point_norm"] == list(POINT)
            assert body["strategy"] == "ibvs_mask"

        assert arm.grasp_any("cup", strategy=strategy).holding
        dry, live = [body for _, body in armd.action_bodies[-2:]]
        assert dry["dry_run"] and "dry_run" not in live
        for body in (dry, live):
            assert body["label"] == "cup" and body["strategy"] == "ibvs_mask"
            assert body["box_norm"] == pytest.approx([0.3, 0.4, 0.6, 0.7])
            assert "point_norm" not in body


def test_custom_vla_plugin_through_sdk(armd):
    armd.grasp_backends_cap = [{"name": "custom_vla", "available": True}]
    armd.detections = [{"label": "cup", "score": 0.9, "format": "xyxy", "x0": 0.3, "y0": 0.4, "x1": 0.6, "y1": 0.7}]

    for dry_run in (armd.client.grasp_dry_run, armd.client.grasp_dry_run_detail):
        dry_run("object", CLICK_BOX, strategy="custom_vla")
        assert armd.rest_grasp_bodies[-1] == {
            "label": "object",
            "box_norm": list(CLICK_BOX),
            "strategy": "custom_vla",
            "dry_run": True,
        }
    assert armd.acquires == []

    with open_arm(armd) as arm:
        for call in (arm.grasp, arm.grasp_dry_run, arm.grasp_dry_run_detail):
            call("object", CLICK_BOX, strategy="custom_vla")
            body = armd.action_bodies[-1][1]
            assert body["label"] == "object"
            assert body["box_norm"] == list(CLICK_BOX)
            assert body["strategy"] == "custom_vla"

        assert arm.grasp_any("cup", strategy="custom_vla").holding
        dry, live = [body for _, body in armd.action_bodies[-2:]]
        assert dry["dry_run"] and "dry_run" not in live
        for body in (dry, live):
            assert body["label"] == "cup" and body["strategy"] == "custom_vla"
            assert body["box_norm"] == pytest.approx([0.3, 0.4, 0.6, 0.7])
            assert "point_norm" not in body


@pytest.mark.parametrize(("strategy", "backend"), [("ibvs", "ibvs_mask"), ("custom_vla", "custom_vla")])
def test_unavailable_plugin_fails_before_detection_or_dispatch(armd, strategy, backend):
    armd.grasp_backends_cap = [{"name": backend, "available": False, "reason": "model offline"}]
    with open_arm(armd) as arm:
        for call in (armd.client.grasp_dry_run, arm.session.grasp, arm.grasp_dry_run_detail):
            with pytest.raises(UnsupportedError, match="model offline"):
                if strategy == "custom_vla":
                    call("object", CLICK_BOX, strategy=strategy)
                else:
                    call("object", point_norm=POINT, strategy=strategy)
        with pytest.raises(UnsupportedError, match="model offline"):
            arm.grasp_any(strategy=strategy)
        assert not armd.trigger_bodies and not armd.rest_grasp_bodies and not armd.action_bodies


@pytest.mark.parametrize(
    "backends",
    [
        None,
        [],
        [{"name": "ibvs_mask"}],
        [{"name": "ibvs_mask", "available": "yes"}],
        [{"name": "top_down", "available": True}],
    ],
)
def test_plugin_requires_advertised_available_backend(armd, backends):
    armd.grasp_backends_cap = backends
    with pytest.raises(UnsupportedError, match="grasp_backends|unavailable"):
        armd.client.grasp_dry_run(point_norm=POINT, strategy="ibvs")
    assert not armd.rest_grasp_bodies

    armd.grasp_backends_cap = [{"name": "top_down", "available": False, "reason": "table unset"}]
    with open_arm(armd) as arm:
        for fn in (arm.grasp, arm.session.grasp, armd.client.grasp_dry_run):
            with pytest.raises(UnsupportedError, match="table unset"):
                fn("cup", CLICK_BOX, strategy="legacy")
    # Explicit grasp_backends list omitting top_down or adaptive also fails closed.
    armd.grasp_backends_cap = [{"name": "adaptive", "available": True}]
    with open_arm(armd) as arm:
        for fn in (arm.grasp, armd.client.grasp_dry_run):
            with pytest.raises(UnsupportedError, match="not advertised"):
                fn("cup", CLICK_BOX, strategy="legacy")
    armd.grasp_select_cap = True
    armd.grasp_backends_cap = [{"name": "top_down", "available": True}]
    with pytest.raises(UnsupportedError, match="not advertised"):
        armd.client.grasp_dry_run("cup", CLICK_BOX, strategy="adaptive")
    assert not armd.action_bodies and not armd.rest_grasp_bodies


@pytest.mark.parametrize("strategy", ["auto", "Adaptive", "", 123, True, "unknown_plugin"])
def test_unknown_strategy_with_advertised_plugins(strategy):
    schema = SimpleNamespace(capabilities={"grasp_backends": [{"name": "custom_vla", "available": True}]})
    with pytest.raises(ValueError, match="strategy"):
        validate_grasp_strategy(strategy, schema=schema)


@pytest.mark.parametrize(
    "point", [[-0.1, 0.5], [0.5], [float("nan"), 0.5], [0, float("inf")], [0.5, 1.1], [True, 0.5], "01", [0, "1"]]
)
def test_invalid_point_rejected_with_or_without_box(point):
    for box in (None, CLICK_BOX):
        with pytest.raises(ValueError, match="point_norm"):
            build_grasp_body("object", box, point_norm=point)


def test_point_clipping_and_explicit_box_precedence(armd):
    with open_arm(armd) as arm:
        with pytest.raises(UnsupportedError, match="ibvs_mask"):
            arm.session.grasp_dry_run("cup", point_norm=(0, 1))
        assert not armd.action_bodies

    armd.grasp_backends_cap = [{"name": "ibvs_mask", "available": True}]
    with open_arm(armd) as arm:
        arm.session.grasp_dry_run("cup", point_norm=(0, 1))
        assert armd.action_bodies[-1][1] == {
            "label": "cup",
            "point_norm": [0.0, 1.0],
            "strategy": "ibvs_mask",
            "dry_run": True,
        }
        arm.grasp(target="object", box=None, point_norm=(1, 0))
        assert armd.action_bodies[-1][1] == {
            "label": "object",
            "point_norm": [1.0, 0.0],
            "strategy": "ibvs_mask",
        }

        det = Detection(label="cup", score=0.9, box_norm=(0.2, 0.1, 0.7, 0.9), frame_id=7, ts_ms=1000.0)
        arm.grasp_dry_run_detail(det, point_norm=POINT)
        assert armd.action_bodies[-1][1] == {
            "label": "cup",
            "box_norm": list(det.box_norm),
            "frame_id": 7,
            "ts_ms": 1000.0,
            "point_norm": list(POINT),
            "dry_run": True,
        }


def test_invalid_targets_fail_before_dispatch(armd):
    with open_arm(armd) as arm:
        for call in (arm.grasp, arm.session.grasp_dry_run, armd.client.grasp_dry_run_detail):
            with pytest.raises(ValueError, match="point_norm"):
                call("object", CLICK_BOX, point_norm=[False, 1])
            with pytest.raises(ValueError, match="box="):
                call("object")
        with pytest.raises(ValueError, match="label"):
            arm.grasp(box=CLICK_BOX)
        with pytest.raises(ValueError, match="label"):
            armd.client.grasp_dry_run(box_norm=CLICK_BOX)
        assert not armd.action_bodies and not armd.rest_grasp_bodies


@pytest.mark.asyncio
async def test_mcp_point_and_plugin_discovery(armd):
    pytest.importorskip("mcp")
    from mcp import Client

    from rebot_companion.mcp_server import Controller, build_server

    armd.grasp_backends_cap = [{"name": "ibvs_mask", "available": True}, {"name": "custom_vla", "available": True}]
    ctrl = Controller(armd.client, grabber=MagicMock(), detector=MagicMock(), read_only=True)
    try:
        async with Client(build_server(ctrl)) as client:
            for strategy in ("ibvs_mask", "ibvs", None):
                args: dict[str, object] = {"point_norm": list(POINT)}
                if strategy is not None:
                    args["strategy"] = strategy
                reply = await client.call_tool("grasp_dry_run", args)
                assert not reply.is_error, reply.content
                assert armd.rest_grasp_bodies[-1] == {
                    "point_norm": list(POINT),
                    "strategy": "ibvs_mask",
                    "dry_run": True,
                }

            reply = await client.call_tool(
                "grasp_dry_run",
                {"strategy": "custom_vla", "label": "cup", "box_norm": list(CLICK_BOX)},
            )
            assert not reply.is_error, reply.content
            assert armd.rest_grasp_bodies[-1] == {
                "label": "cup",
                "box_norm": list(CLICK_BOX),
                "strategy": "custom_vla",
                "dry_run": True,
            }

            armd.grasp_backends_cap = [{"name": "custom_vla", "available": False, "reason": "model offline"}]
            reply = await client.call_tool(
                "grasp_dry_run",
                {"strategy": "custom_vla", "label": "cup", "box_norm": list(CLICK_BOX)},
            )
            assert reply.is_error
            error = json.loads(reply.content[-1].text)
            assert error["code"] == "UNSUPPORTED" and "model offline" in error["message"]
            for args in ({"strategy": "auto", "point_norm": list(POINT)}, {"point_norm": [True, 0.5]}, {}):
                assert (await client.call_tool("grasp_dry_run", args)).is_error
        assert len(armd.rest_grasp_bodies) == 4
        assert armd.acquires == []
    finally:
        ctrl.shutdown()


def test_plugin_with_camera_generation_and_provenance(armd):
    gen = {"instance_id": "vis-42", "frame_seq": 1234}
    armd.grasp_backends_cap = [
        {"name": "top_down", "available": True},
        {"name": "adaptive", "available": True},
        {"name": "ibvs_mask", "available": True},
    ]
    armd.detections = [{"label": "cup", "score": 0.9, "format": "xyxy", "x0": 0.3, "y0": 0.4, "x1": 0.6, "y1": 0.7}]
    armd.camera_generation = dict(gen)

    with open_arm(armd) as arm:
        (det,) = arm.detect()
        assert (det.instance_id, det.frame_seq) == ("vis-42", 1234)
        for call in (arm.grasp, arm.grasp_dry_run, arm.grasp_dry_run_detail):
            call(det, point_norm=POINT, strategy="ibvs_mask")
            body = armd.action_bodies[-1][1]
            assert body["strategy"] == "ibvs_mask"
            assert body["point_norm"] == list(POINT)
            assert body["generation"] == gen
            assert "instance_id" not in body and "frame_seq" not in body

        arm.grasp(point_norm=POINT, strategy="ibvs_mask", generation=gen)
        assert armd.action_bodies[-1][1]["generation"] == gen
        assert armd.client.grasp_dry_run("object", point_norm=POINT, strategy="ibvs_mask", generation=gen) == (
            True,
            None,
            None,
        )
        assert armd.rest_grasp_bodies[-1]["generation"] == gen
        assert armd.client.grasp_dry_run_detail("object", point_norm=POINT, strategy="ibvs_mask", generation=gen)
        assert armd.rest_grasp_bodies[-1]["generation"] == gen

        assert arm.grasp_any("cup", strategy="ibvs_mask").holding
        dry, live = [body for _, body in armd.action_bodies[-2:]]
        assert dry["generation"] == gen and live["generation"] == gen
        assert dry["strategy"] == "ibvs_mask" and live["strategy"] == "ibvs_mask"

    armd.camera_generation = None
    with open_arm(armd) as arm:
        (det_old,) = arm.detect()
        assert (det_old.instance_id, det_old.frame_seq) == (None, None)
        arm.grasp(det_old, point_norm=POINT, strategy="ibvs_mask")
        assert "generation" not in armd.action_bodies[-1][1]


def test_plugin_generation_conflict_and_invalid_generation_fail_closed(armd):
    gen = {"instance_id": "vis-42", "frame_seq": 1234}
    other = {"instance_id": "vis-99", "frame_seq": 1234}
    armd.grasp_backends_cap = [
        {"name": "top_down", "available": True},
        {"name": "adaptive", "available": True},
        {"name": "ibvs_mask", "available": True},
    ]
    det = Detection(
        label="cup",
        score=0.9,
        box_norm=(0.3, 0.4, 0.6, 0.7),
        frame_id=7,
        ts_ms=1000.0,
        instance_id="vis-42",
        frame_seq=1234,
    )
    with open_arm(armd) as arm:
        for call in (arm.grasp, arm.grasp_dry_run, arm.grasp_dry_run_detail):
            with pytest.raises(ValueError, match="conflicts"):
                call(det, point_norm=POINT, strategy="ibvs_mask", generation=other)
        with pytest.raises(ValueError, match="generation"):
            arm.grasp(point_norm=POINT, strategy="ibvs_mask", generation={"instance_id": "vis-42"})
        # Invalid generation also fails closed on direct REST/WS client and session calls before dispatch.
        for bad_gen in (
            {"instance_id": "vis-42", "frame_seq": None},
            {"instance_id": "vis-42"},
            {"instance_id": "vis-42", "frame_seq": True},
        ):
            for fn in (
                armd.client.grasp_dry_run,
                armd.client.grasp_dry_run_detail,
                arm.session.grasp,
                arm.session.grasp_dry_run,
                arm.session.grasp_dry_run_detail,
            ):
                with pytest.raises(ValueError, match="generation"):
                    fn("object", CLICK_BOX, point_norm=POINT, strategy="ibvs_mask", generation=bad_gen)
        assert not armd.action_bodies and not armd.rest_grasp_bodies
        # Equal explicit generation is accepted.
        arm.grasp_dry_run(det, point_norm=POINT, strategy="ibvs_mask", generation=gen)
        assert len(armd.action_bodies) == 1
        assert armd.action_bodies[-1][1]["generation"] == gen


def test_positional_generation_bindings_preserved(armd):
    gen = {"instance_id": "vis-42", "frame_seq": 1234}
    with open_arm(armd) as arm:
        arm.grasp("cup", CLICK_BOX, None, None, None, None, None, None, None, None, gen)
        assert armd.action_bodies[-1][1]["generation"] == gen
        arm.grasp_dry_run("cup", CLICK_BOX, None, None, None, None, None, None, None, gen)
        assert armd.action_bodies[-1][1]["generation"] == gen
        arm.grasp_dry_run_detail("cup", CLICK_BOX, None, None, None, None, None, None, None, gen)
        assert armd.action_bodies[-1][1]["generation"] == gen
        arm.session.grasp("cup", CLICK_BOX, None, None, None, None, None, None, None, None, None, None, None, gen)
        assert armd.action_bodies[-1][1]["generation"] == gen
    armd.client.grasp_dry_run("cup", CLICK_BOX, None, None, None, None, None, None, None, None, None, None, None, gen)
    assert armd.rest_grasp_bodies[-1]["generation"] == gen

    # Default armd without ibvs-mask feature only advertises top_down and adaptive.
    armd.grasp_backends_cap = [
        {"name": "top_down", "available": True},
        {"name": "adaptive", "available": True},
    ]
    armd.rest_grasp_bodies.clear()
    armd.action_bodies.clear()
    with open_arm(armd) as arm:
        for strat in ("ibvs_mask", "ibvs"):
            with pytest.raises(UnsupportedError, match="not advertised"):
                arm.grasp(point_norm=POINT, strategy=strat, generation=gen)
            with pytest.raises(UnsupportedError, match="not advertised"):
                armd.client.grasp_dry_run("object", point_norm=POINT, strategy=strat, generation=gen)
    assert not armd.action_bodies and not armd.rest_grasp_bodies


@pytest.mark.asyncio
async def test_mcp_plugin_forwards_generation_and_fails_closed(armd):
    pytest.importorskip("mcp")
    from mcp import Client

    from rebot_companion.mcp_server import Controller, build_server

    gen = {"instance_id": "vis-42", "frame_seq": 1234}
    armd.grasp_backends_cap = [
        {"name": "top_down", "available": True},
        {"name": "adaptive", "available": True},
        {"name": "ibvs_mask", "available": True},
    ]
    ctrl = Controller(armd.client, grabber=MagicMock(), detector=MagicMock(), read_only=True)
    try:
        async with Client(build_server(ctrl)) as client:
            reply = await client.call_tool(
                "grasp_dry_run",
                {"strategy": "ibvs_mask", "point_norm": list(POINT), **gen},
            )
            assert not reply.is_error, reply.content
            assert armd.rest_grasp_bodies[-1] == {
                "point_norm": list(POINT),
                "strategy": "ibvs_mask",
                "generation": gen,
                "dry_run": True,
            }

            # Partial provenance (instance_id without frame_seq) must not emit null generation keys.
            reply = await client.call_tool(
                "grasp_dry_run",
                {"strategy": "ibvs_mask", "point_norm": list(POINT), "instance_id": "vis-42"},
            )
            assert not reply.is_error, reply.content
            assert "generation" not in armd.rest_grasp_bodies[-1]

            # Malformed complete provenance (empty instance_id or bool frame_seq) fails closed before REST dispatch.
            before = len(armd.rest_grasp_bodies)
            for bad_args in (
                {"strategy": "ibvs_mask", "point_norm": list(POINT), "instance_id": "", "frame_seq": 7},
                {"strategy": "ibvs_mask", "point_norm": list(POINT), "instance_id": "vis-42", "frame_seq": True},
            ):
                reply = await client.call_tool("grasp_dry_run", bad_args)
                assert reply.is_error
            assert len(armd.rest_grasp_bodies) == before

            # Default armd without ibvs_mask advertised rejects ibvs_mask fail-closed before REST dispatch.
            armd.grasp_backends_cap = [
                {"name": "top_down", "available": True},
                {"name": "adaptive", "available": True},
            ]
            before = len(armd.rest_grasp_bodies)
            reply = await client.call_tool(
                "grasp_dry_run",
                {"strategy": "ibvs_mask", "point_norm": list(POINT), **gen},
            )
            assert reply.is_error
            error = json.loads(reply.content[-1].text)
            assert error["code"] == "UNSUPPORTED"
            assert len(armd.rest_grasp_bodies) == before
    finally:
        ctrl.shutdown()
