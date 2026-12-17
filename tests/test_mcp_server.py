"""MCP server over the in-memory client (mcp 2.x ``mcp.Client(server)``) against fake armd + camera."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import threading
from typing import Any

import pytest
from http_mock import MockTransport, Request, Response

pytest.importorskip("mcp")

import anyio  # noqa: E402
from mcp import Client  # noqa: E402
from test_snapshot import FakeCamera, load_messages  # noqa: E402
from websockets.sync.server import serve  # noqa: E402

from rebot_companion.mcp_server import Controller, ToolFail, build_instructions, build_server  # noqa: E402
from rebot_companion.snapshot import DetectionClient, VideoGrabber  # noqa: E402

TOOLS = {
    "get_state",
    "snapshot",
    "snapshot_annotated",
    "detect",
    "grasp_dry_run",
    "measure_objects",
    "measure_objects_multiview",
    "move_to",
    "move_relative",
    "gripper",
    "home",
    "park",
    "stop",
    "e_stop",
    "enable",
    "take_control",
    "release_control",
    "list_poses",
    "save_pose",
    "move_to_pose",
    "place",
    "get_keepout",
    "recover",
    "collision_guard_status",
    "describe_safety",
    "motor_scan",
    "sandbox_catalog",
    "sandbox_status",
    "upload_sandbox_pack",
    "upload_scene_pack",
    "upload_tool_pack",
    "activate_sandbox",
    "list_sequences",
    "run_sequence",
    "list_episodes",
    "policy_runtime_status",
    "run_onboard_policy",
    "stop_onboard_policy",
    "real2sim_inspect_bundle",
    "real2sim_scan_asset",
    "real2sim_build_scene",
    "real2sim_verify_scene",
}

ELEVATED_TOOLS = TOOLS | {"clear_fault", "set_keepout", "set_collision_guard"}


TRIGGER_BODIES: list = []
TRIGGER_GENERATION: dict = {}  # instance_id / frame_seq added to trigger replies (camera generation)


def detector_transport() -> MockTransport:
    def handler(req: Request) -> Response:
        if req.url.path == "/api/v1/vision/mode":
            return Response(200, json={"api_version": 2, "mode": "off", "per_request_pipelines": True})
        if req.url.path == "/api/v1/detection/trigger":
            TRIGGER_BODIES.append(json.loads(req.content) if req.content else None)
            return Response(
                200,
                json={
                    "success": True,
                    "frame_id": 5,
                    "ts_ms": 1_762_000_000_050,
                    "count": 1,
                    "detections": [[0.5, 0.5, 0.2, 0.2, 0.9, "cup"], [0.1, 0.1, 0.1, 0.1, 0.1, "noise"]],
                    **TRIGGER_GENERATION,
                },
            )
        if req.url.path == "/api/v1/detection/latest":
            return Response(200, json={"enabled": False, "frame_id": 4, "ts_ms": 1_762_000_000_000, "detections": []})
        return Response(404)

    return MockTransport(handler)


@pytest.fixture
def camera_url():
    cam = FakeCamera(load_messages(), repeat=True)
    server = serve(cam.handler, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}/"
    cam.stopped.set()
    server.shutdown()


@pytest.fixture
def make_ctrl(armd, camera_url):
    made = []

    def make(start=True, devplat=True, **kw):
        armd.devplat = devplat
        ctrl = Controller(
            armd.client,
            VideoGrabber(camera_url, backend="auto"),
            DetectionClient(armd.url, transport=detector_transport()),
            client_id="rebot-mcp",
            **kw,
        )
        if start:
            ctrl.start()
        made.append(ctrl)
        return ctrl

    yield make
    for c in made:
        c.shutdown()


def body(res) -> dict:
    texts = [c.text for c in res.content if c.type == "text"]
    return json.loads(texts[-1])


@pytest.mark.asyncio
async def test_tool_sets_across_modes(make_ctrl):
    ctrl = make_ctrl(start=False)
    async with Client(build_server(ctrl, read_only=True)) as c:
        ro_names = {t.name for t in (await c.list_tools()).tools}
    async with Client(build_server(ctrl)) as c:
        default_names = {t.name for t in (await c.list_tools()).tools}
    async with Client(build_server(ctrl, allow_clear_fault=True, allow_safety_config=True)) as c:
        elevated_names = {t.name for t in (await c.list_tools()).tools}

    assert ro_names == READ_ONLY_TOOLS and len(ro_names) == 18
    assert "e_stop" in ro_names  # --read-only still exposes e_stop
    assert default_names == TOOLS and len(default_names) == 42
    assert elevated_names == ELEVATED_TOOLS and len(elevated_names) == 45
    assert elevated_names - default_names == {"clear_fault", "set_keepout", "set_collision_guard"}
    assert default_names - ro_names == {
        "activate_sandbox",
        "enable",
        "gripper",
        "home",
        "measure_objects_multiview",
        "move_relative",
        "move_to",
        "move_to_pose",
        "park",
        "place",
        "real2sim_build_scene",
        "real2sim_scan_asset",
        "real2sim_verify_scene",
        "recover",
        "release_control",
        "run_onboard_policy",
        "run_sequence",
        "save_pose",
        "stop",
        "stop_onboard_policy",
        "take_control",
        "upload_sandbox_pack",
        "upload_scene_pack",
        "upload_tool_pack",
    }


@pytest.mark.asyncio
async def test_list_tools(make_ctrl):
    async with Client(build_server(make_ctrl(start=False))) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    assert set(tools) == TOOLS
    mv = tools["move_to"].input_schema
    assert mv["required"] == ["x", "y", "z"]
    assert mv["properties"]["speed_mps"]["anyOf"][0]["maximum"] == 0.15
    assert mv["properties"]["path"]["anyOf"][0]["enum"] == ["linear", "joint"]
    scale = mv["properties"]["speed_scale"]["anyOf"][0]
    assert (scale["minimum"], scale["maximum"]) == (0.1, 1.0)
    assert 'try path: "joint"' in tools["move_to"].description
    rel = tools["move_relative"].input_schema["properties"]
    assert rel["frame"]["enum"] == ["base", "tool", "camera"] and rel["dx"]["anyOf"][0]["maximum"] == 0.3
    assert rel["dyaw_deg"]["anyOf"][0]["maximum"] == 90.0
    tc = tools["take_control"]
    assert "force" not in tc.input_schema.get("properties", {})  # no preemption unless --allow-preempt
    assert "Cannot take control from the web cockpit" in tc.description
    assert "a person clears it in the web cockpit" in tools["e_stop"].description
    assert tools["gripper"].input_schema["properties"]["command"]["enum"] == ["open", "close", "move"]


@pytest.mark.asyncio
async def test_get_state_shape(make_ctrl):
    async with Client(build_server(make_ctrl())) as c:
        res = await c.call_tool("get_state", {})
    assert not res.is_error
    s = body(res)
    assert s["safety_state"] == "Idle" and s["lease"] == {"held": True, "generation": 1, "status": "held"}
    assert set(s["joints"]) == {"positions", "commanded", "velocities", "torques", "temperatures"}
    assert len(s["joints"]["positions"]) == 7
    assert s["tcp"]["xyz_m"] == pytest.approx([0.260, 0.0, 0.192], abs=2e-3)  # home pose, host FK
    assert len(s["tcp"]["quat"]) == 4 and len(s["tcp"]["rpy_deg"]) == 3
    assert s["gripper"] == {"rad": 0.0, "fraction": 0.0}
    assert {"action", "feedback_valid", "epoch_id", "fault_reason", "is_torqued", "environment"} <= set(s)
    assert s["environment"] == {
        "follower": "mock",
        "is_sim": True,
        "sandbox_mode": "none",
        "profile_id": "b601dm",
    }


@pytest.mark.asyncio
async def test_move_to_path_joint_reaches_armd(make_ctrl, armd):
    armd.move_path_joint_cap = True
    async with Client(build_server(make_ctrl())) as c:
        assert body(await c.call_tool("enable", {}))["is_torqued"] is True
        args = {"x": 0.25, "y": 0.0, "z": 0.25, "pitch_deg": 30, "path": "joint", "speed_scale": 0.4}
        res = await c.call_tool("move_to", args)
        assert not res.is_error, res
        path, sent = armd.action_bodies[-1]
        assert path.endswith("/action/move_to") and sent["path"] == "joint" and sent["speed_scale"] == 0.4
        res = await c.call_tool("move_to", {"x": 0.25, "y": 0.0, "z": 0.25, "path": "joint", "speed_mps": 0.05})
        assert res.is_error and "INVALID_ARGUMENT" in res.content[0].text


@pytest.mark.asyncio
async def test_move_to_done_and_gripper(make_ctrl, armd):
    async with Client(build_server(make_ctrl())) as c:
        assert body(await c.call_tool("enable", {}))["is_torqued"] is True
        res = await c.call_tool("move_to", {"x": 0.25, "y": 0.0, "z": 0.25, "pitch_deg": 30, "speed_mps": 0.05})
        assert not res.is_error, res.content
        r = body(res)
        assert r["state"] == "done" and r["action_id"] == 1 and r["settled"] is True
        assert r["tcp_after"]["xyz_m"] and r["duration_s"] >= 0.2
        path, sent = armd.action_bodies[-1]
        assert path == "/api/v1/action/move_to" and sent["speed"] == {"linear": 0.05}
        rpy = sent["orientation"]["rpy"]
        assert rpy[1] == pytest.approx(0.5235988, abs=1e-6)  # pitch given; roll/yaw kept from the current pose
        g = body(await c.call_tool("gripper", {"command": "close"}))
        assert g["holding"] is True and g["state"] == "done" and g["gap_rad"] > 0.3
        rel = body(await c.call_tool("move_relative", {"frame": "camera", "dz": 0.05, "dpitch_deg": 10}))
        assert rel["state"] == "done"
        assert armd.action_bodies[-1][1]["dpitch"] == pytest.approx(0.1745329, abs=1e-6)


@pytest.mark.asyncio
async def test_lease_busy_never_forces_until_take_control(armd, make_ctrl):
    cockpit = armd.client.session(client_id="cockpit", safe_exit="off").open()
    try:
        ctrl = make_ctrl()
        async with Client(build_server(ctrl)) as c:
            res = await c.call_tool("move_to", {"x": 0.25, "y": 0.0, "z": 0.25})
            assert res.is_error
            err = body(res)
            assert err["code"] == "LEASE_BUSY" and "release it in the cockpit" in err["hint"]
            assert "force" not in err["hint"]
            assert err["safety_state"] == "Idle"
            assert body(await c.call_tool("get_state", {}))["lease"]["held"] is False
            assert body(await c.call_tool("take_control", {}))["code"] == "LEASE_BUSY"
            res = await c.call_tool("take_control", {"force": True})  # not part of the default schema
            assert res.is_error
            assert all(not force for cid, force in armd.acquires if cid == "rebot-mcp")
            assert cockpit.has_lease
    finally:
        cockpit.close()


@pytest.mark.asyncio
async def test_allow_preempt_flag_enables_forced_take_control(armd, make_ctrl):
    cockpit = armd.client.session(client_id="cockpit", safe_exit="off").open()
    try:
        async with Client(build_server(make_ctrl(), allow_preempt=True)) as c:
            tools = {t.name: t for t in (await c.list_tools()).tools}
            tc = tools["take_control"]
            assert tc.input_schema["properties"]["force"]["default"] is False
            assert "only call after the user explicitly confirms" in tc.description
            err = body(await c.call_tool("move_to", {"x": 0.25, "y": 0.0, "z": 0.25}))
            assert err["code"] == "LEASE_BUSY" and "take_control(force=true)" in err["hint"]
            assert body(await c.call_tool("take_control", {}))["code"] == "LEASE_BUSY"
            assert all(not force for cid, force in armd.acquires if cid == "rebot-mcp")
            res = await c.call_tool("take_control", {"force": True})
            assert body(res)["held"] is True
            assert armd.acquires[-1] == ("rebot-mcp", True)
            await asyncio.sleep(0.1)
            assert not cockpit.has_lease
    finally:
        cockpit.close()


@pytest.mark.asyncio
async def test_lease_lost_after_preemption(armd, make_ctrl):
    async with Client(build_server(make_ctrl())) as c:
        await c.call_tool("enable", {})
        with armd.client.session(client_id="cockpit", force=True, safe_exit="off"):
            await asyncio.sleep(0.1)
            err = body(await c.call_tool("home", {}))
            assert err["code"] == "LEASE_LOST" and err["hint"] == "control was taken by another client"
            assert body(await c.call_tool("get_state", {}))["lease"]["status"] == "lost"
        # no silent re-acquire after a loss, even once the cockpit has gone
        assert body(await c.call_tool("home", {}))["code"] == "LEASE_LOST"
        assert body(await c.call_tool("take_control", {}))["held"] is True


@pytest.mark.asyncio
async def test_e_stop_without_lease(armd, make_ctrl):
    cockpit = armd.client.session(client_id="cockpit", safe_exit="off").open()
    try:
        async with Client(build_server(make_ctrl())) as c:
            res = await c.call_tool("e_stop", {})
            assert not res.is_error and body(res)["safety_state"] == "EStop"
            err = body(await c.call_tool("enable", {}))
            assert err["code"] == "ESTOP_ACTIVE" and "clear the fault in the web cockpit" in err["hint"]
            assert "clear_fault" not in {t.name for t in (await c.list_tools()).tools}
    finally:
        cockpit.close()


@pytest.mark.asyncio
async def test_allow_clear_fault_flag_exposes_the_tool(armd, make_ctrl):
    ctrl = make_ctrl()
    async with Client(build_server(ctrl, allow_clear_fault=True)) as c:
        assert "clear_fault" in {t.name for t in (await c.list_tools()).tools}
        assert not (await c.call_tool("e_stop", {})).is_error
        # e_stop goes out on the WebSocket and over REST, and each path advances armd's epoch.
        # clear_fault carries the epoch of the latest observation, so it must not run before an
        # observation after both paths has arrived (otherwise armd answers EPOCH_MISMATCH, by
        # design: a stale decision never clears a newer stop).
        s = ctrl.actuator()
        await asyncio.to_thread(lambda: [s.wait_for_observation() for _ in range(3)])
        res = await c.call_tool("clear_fault", {})
        assert not res.is_error, body(res)
        assert body(res)["safety_state"] == "Idle"


@pytest.mark.asyncio
async def test_action_errors_map_to_codes(armd, make_ctrl):
    async with Client(build_server(make_ctrl())) as c:
        await c.call_tool("enable", {})
        armd.action_reject = (422, "WORKSPACE_VIOLATION")
        err = body(await c.call_tool("move_to", {"x": 0.25, "y": 0.0, "z": -0.1}))
        assert err["code"] == "WORKSPACE_VIOLATION" and err["hint"] == "choose a closer or higher target"
        armd.action_reject = None
        armd.action_failure = ("TRACKING_STALL", "J2 blocked")
        err = body(await c.call_tool("move_relative", {"frame": "base", "dz": 0.05}))
        assert err["code"] == "TRACKING_STALL" and "snapshot" in err["hint"] and err["action_id"] == 1


@pytest.mark.asyncio
async def test_second_motion_call_is_busy_and_stop_bypasses(armd, make_ctrl):
    armd.action_duration = 0.6
    async with Client(build_server(make_ctrl())) as c:
        await c.call_tool("enable", {})
        first = asyncio.create_task(c.call_tool("move_to", {"x": 0.25, "y": 0.0, "z": 0.25}))
        await asyncio.sleep(0.15)
        busy = await c.call_tool("home", {})
        assert body(busy)["code"] == "BUSY"
        stopped = await c.call_tool("stop", {})
        assert not stopped.is_error
        err = body(await first)
        assert err["code"] == "STOPPED"


@pytest.mark.asyncio
async def test_release_control_then_no_lease(armd, make_ctrl):
    async with Client(build_server(make_ctrl())) as c:
        assert body(await c.call_tool("release_control", {})) == {"released": True}
        assert armd.lease is None
        err = body(await c.call_tool("home", {}))
        assert err["code"] == "NO_LEASE"


@pytest.mark.asyncio
async def test_snapshot_returns_image(make_ctrl):
    pytest.importorskip("av")
    async with Client(build_server(make_ctrl(start=False))) as c:
        res = await c.call_tool("snapshot", {"max_width": 160, "quality": 70})
        assert not res.is_error, res.content
        img = [x for x in res.content if x.type == "image"][0]
        assert img.mime_type == "image/jpeg" and base64.b64decode(img.data)[:2] == b"\xff\xd8"
        meta = body(res)
        assert (meta["width"], meta["height"]) == (160, 120) and meta["device_ts_ms"] == 1_762_000_000_100
        res = await c.call_tool("snapshot_annotated", {"min_score": 0.3})
        meta = body(res)
        assert meta["note"].startswith("inference disabled") and meta["det_age_vs_frame_ms"] == 100
        assert [x.type for x in res.content] == ["image", "text"]


@pytest.mark.asyncio
async def test_detect(make_ctrl):
    async with Client(build_server(make_ctrl(start=False))) as c:
        d = body(await c.call_tool("detect", {"wait_ms": 1000, "min_score": 0.3}))
    assert d["frame_id"] == 5 and d["count"] == 1
    assert "instance_id" not in d and "frame_seq" not in d, "no null provenance keys without a camera generation"
    (det,) = d["detections"]
    assert "instance_id" not in det and "frame_seq" not in det
    assert det["label"] == "cup" and det["box_norm"] == [0.4, 0.4, 0.6, 0.6] and det["center_norm"] == [0.5, 0.5]
    assert TRIGGER_BODIES[-1] == {"pipelines": ["yolo", "aruco"]}  # default: both


@pytest.mark.asyncio
async def test_detect_reports_camera_generation(make_ctrl, monkeypatch):
    monkeypatch.setitem(TRIGGER_GENERATION, "instance_id", "vis-42")
    monkeypatch.setitem(TRIGGER_GENERATION, "frame_seq", 1234)
    async with Client(build_server(make_ctrl(start=False))) as c:
        d = body(await c.call_tool("detect", {"wait_ms": 1000, "min_score": 0.3}))
    assert (d["instance_id"], d["frame_seq"]) == ("vis-42", 1234)
    (det,) = d["detections"]
    assert (det["instance_id"], det["frame_seq"]) == ("vis-42", 1234)


@pytest.mark.asyncio
async def test_detect_with_pipelines(make_ctrl):
    async with Client(build_server(make_ctrl(start=False))) as c:
        d = body(await c.call_tool("detect", {"pipelines": "aruco"}))
        assert TRIGGER_BODIES[-1] == {"pipelines": ["aruco"]} and d["frame_id"] == 5
        body(await c.call_tool("detect", {"pipelines": "yolo"}))
        assert TRIGGER_BODIES[-1] == {"pipelines": ["yolo"]}
        res = await c.call_tool("detect", {"pipelines": "video"})
        assert res.is_error


@pytest.mark.asyncio
async def test_poses_place_keepout_tools(armd, make_ctrl):
    armd.devplat = True
    async with Client(build_server(make_ctrl(), allow_safety_config=True)) as c:
        await c.call_tool("enable", {})
        assert body(await c.call_tool("list_poses", {}))["count"] == 0
        assert body(await c.call_tool("save_pose", {"name": "bin_a"}))["saved"] == "bin_a"
        assert body(await c.call_tool("save_pose", {"name": "bad name"}))["code"] == "INVALID_ARGUMENT"
        assert body(await c.call_tool("list_poses", {}))["poses"][0]["name"] == "bin_a"
        r = body(await c.call_tool("move_to_pose", {"name": "bin_a", "speed_scale": 0.3}))
        assert r["kind"] == "move_to_pose" and armd.action_bodies[-1][1]["speed_scale"] == 0.3
        assert body(await c.call_tool("move_to_pose", {"name": "nope"}))["code"] == "POSE_NOT_FOUND"
        r = body(await c.call_tool("place", {"pose": "bin_a"}))
        assert r["kind"] == "place" and armd.action_bodies[-1][1]["pose"] == "bin_a"
        await c.call_tool("place", {"x": 0.2, "y": 0.0, "z": 0.05, "rpy_deg": [0, 90, 0], "release": False})
        sent = armd.action_bodies[-1][1]
        assert sent["position"] == [0.2, 0.0, 0.05] and sent["release"] is False
        assert sent["orientation"]["rpy"][1] == pytest.approx(1.5708, abs=1e-3)
        assert body(await c.call_tool("place", {}))["code"] == "INVALID_ARGUMENT"
        assert body(await c.call_tool("place", {"pose": "a", "x": 1, "y": 0, "z": 0}))["code"] == "INVALID_ARGUMENT"
        box = {"name": "wall", "min_m": [0.3, -0.1, 0.0], "max_m": [0.4, 0.1, 0.3]}
        assert body(await c.call_tool("set_keepout", {"boxes": [box]}))["boxes"] == [box]
        assert body(await c.call_tool("get_keepout", {}))["boxes"] == [box]
        assert (
            await c.call_tool("set_keepout", {"boxes": [{"name": "x", "min_m": [0, 0], "max_m": [1, 1, 1]}]})
        ).is_error


@pytest.mark.asyncio
async def test_new_tools_report_old_armd(armd, make_ctrl):
    async with Client(build_server(make_ctrl(devplat=False, allow_real_arm=True))) as c:  # capabilities version 5
        for tool, args in (
            ("list_poses", {}),
            ("save_pose", {"name": "a"}),
            ("move_to_pose", {"name": "a"}),
            ("place", {"pose": "a"}),
            ("get_keepout", {}),
        ):
            err = body(await c.call_tool(tool, args))
            assert err["code"] == "UNSUPPORTED" and "Update rebot-armd" in err["message"], tool


@pytest.mark.asyncio
async def test_sequence_and_episode_tools(armd, make_ctrl):
    armd.devplat = True
    armd.teach = True
    armd.wait_scale = 0.3
    async with Client(build_server(make_ctrl())) as c:
        await c.call_tool("enable", {})
        assert body(await c.call_tool("list_sequences", {})) == {"count": 0, "sequences": []}
        assert body(await c.call_tool("save_pose", {"name": "scan"}))["saved"] == "scan"
        pose_id = armd.poses["scan"]["id"]
        armd.sequences["01J00000000000000000000500"] = {
            "id": "01J00000000000000000000500",
            "name": "demo",
            "description": "",
            "steps": [
                {"type": "pose", "pose_id": pose_id, "speed_scale": 0.4, "gripper": "keep"},
                {"type": "wait", "s": 1.0},
            ],
            "rev": 1,
        }
        seqs = body(await c.call_tool("list_sequences", {}))
        assert seqs["count"] == 1 and seqs["sequences"][0]["max_speed_scale"] == 0.4
        armd.datasets.add("pick")  # created in the cockpit (armd refuses a recording into a missing dataset)
        r = await c.call_tool("run_sequence", {"sequence": "demo", "repeat": 2, "record_dataset": "pick"})
        assert not r.is_error, r.content
        r = body(r)
        assert r["kind"] == "sequence" and r["state"] == "done" and r["repeats"] == 2
        assert [(st["repeat_index"], st["step_index"]) for st in r["steps_seen"]] == [(0, 0), (0, 1), (1, 0), (1, 1)]
        sent = armd.action_bodies[-1]
        assert sent == (
            "/api/v1/action/run_sequence",
            {"id": "01J00000000000000000000500", "repeat": 2, "record": {"dataset": "pick"}},
        )
        eps = body(await c.call_tool("list_episodes", {"dataset": "pick"}))
        assert eps["count"] == 2 and {e["source"] for e in eps["episodes"]} == {"sequence"}
        assert body(await c.call_tool("run_sequence", {"sequence": "nope"}))["code"] == "SEQUENCE_NOT_FOUND"
        armd.stale_ids.add(pose_id)
        err = body(await c.call_tool("run_sequence", {"sequence": "demo"}))
        assert err["code"] == "DATA_STALE" and "allow_stale" in err["hint"]
        armd.stale_ids.clear()
        armd.sequence_fail = (1, "STOPPED")
        err = body(await c.call_tool("run_sequence", {"sequence": "demo"}))
        assert err["code"] == "STOPPED" and err["failed_step"]["step_index"] == 1
        assert err["sequence_id"] == "01J00000000000000000000500"
        assert (await c.call_tool("run_sequence", {"sequence": "demo", "repeat": 101})).is_error


@pytest.mark.asyncio
async def test_sequence_tools_need_teach(armd, make_ctrl):
    armd.devplat = True
    async with Client(build_server(make_ctrl())) as c:
        for tool, args in (("list_sequences", {}), ("run_sequence", {"sequence": "a"}), ("list_episodes", {})):
            err = body(await c.call_tool(tool, args))
            assert err["code"] == "UNSUPPORTED" and "teach" in err["message"], tool


@pytest.mark.asyncio
async def test_recover_only_for_recoverable_faults(armd, make_ctrl):
    armd.devplat = True
    async with Client(build_server(make_ctrl())) as c:
        await c.call_tool("enable", {})
        assert body(await c.call_tool("recover", {}))["recovered"] is False
        armd.trigger_fault("FollowingError")
        err = body(await c.call_tool("recover", {}))
        assert err["code"] == "NOT_RECOVERABLE" and "web cockpit" in err["hint"]
        assert armd.state == "Fault"
        armd.state, armd.fault = "Armed", None
        armd.trigger_fault("WatchdogTimeout")
        ok = body(await c.call_tool("recover", {}))
        assert ok["recovered"] is True and ok["cleared"] == "WATCHDOG_TIMEOUT"
        assert armd.state == "Armed"


@pytest.mark.asyncio
async def test_recover_does_not_clear_an_estop_that_latched_after_the_check(armd, make_ctrl):
    from test_arm_facade import estop_after_first_observation

    armd.devplat = True
    ctrl = make_ctrl()
    async with Client(build_server(ctrl)) as c:
        await c.call_tool("enable", {})
        armd.trigger_fault("WatchdogTimeout")
        await asyncio.sleep(0.3)
        estop_after_first_observation(armd, ctrl.actuator())
        err = body(await c.call_tool("recover", {}))
        assert err["code"] == "NOT_RECOVERABLE" and "EStop" in err["message"]
        assert armd.state == "EStop"


@pytest.mark.asyncio
async def test_collision_tools_and_state(armd, make_ctrl):
    armd.devplat = True
    async with Client(build_server(make_ctrl(), allow_safety_config=True)) as c:
        await c.call_tool("enable", {})
        assert body(await c.call_tool("get_state", {}))["collision"] is None
        assert body(await c.call_tool("collision_guard_status", {}))["enabled"] is False
        cfg = body(await c.call_tool("set_collision_guard", {"enabled": True, "sensitivity": "low"}))
        assert cfg["enabled"] is True and cfg["sensitivity"] == "low"
        assert body(await c.call_tool("set_collision_guard", {}))["code"] == "INVALID_ARGUMENT"
        armd.trip_collision(joint=3, residual_nm=6.5, resume_after_s=30)
        await asyncio.sleep(0.3)
        col = body(await c.call_tool("get_state", {}))["collision"]
        assert col["active"] is True and col["joint"] == 3
        err = body(await c.call_tool("home", {}))
        assert err["code"] == "COLLISION_HOLD" and "collision.active" in err["hint"]


@pytest.mark.asyncio
async def test_recover_refuses_collision_fault(armd, make_ctrl):
    armd.devplat = True
    async with Client(build_server(make_ctrl(), allow_safety_config=True)) as c:
        await c.call_tool("enable", {})
        await c.call_tool("set_collision_guard", {"enabled": True})
        for _ in range(4):
            armd.trip_collision(resume_after_s=0.05)
        await asyncio.sleep(0.3)
        err = body(await c.call_tool("recover", {}))
        assert err["code"] == "NOT_RECOVERABLE" and "COLLISION" in err["message"]
        assert "check the workspace" in err["hint"] and "cockpit" in err["hint"]
        assert armd.state == "Fault"
        assert "/api/v1/safety/clear_fault" not in armd.commands


@pytest.mark.asyncio
async def test_collision_tools_need_capability(armd, make_ctrl):
    async with Client(build_server(make_ctrl(devplat=False, allow_real_arm=True), allow_safety_config=True)) as c:
        assert body(await c.call_tool("collision_guard_status", {}))["code"] == "UNSUPPORTED"
        assert body(await c.call_tool("set_collision_guard", {"enabled": True}))["code"] == "UNSUPPORTED"


@pytest.mark.asyncio
async def test_describe_safety(armd, make_ctrl):
    async with Client(build_server(make_ctrl(devplat=False))) as c:
        assert body(await c.call_tool("describe_safety", {}))["code"] == "UNSUPPORTED"
    armd.devplat = True
    async with Client(build_server(make_ctrl())) as c:
        d = body(await c.call_tool("describe_safety", {}))
    assert d["hardware"]["physical_estop"] is False
    assert "ABSENT" in d["summary"] and "WATCHDOG_TIMEOUT" in d["summary"] and "e_stop" in d["summary"]
    assert "Workspace geometry:" not in d["summary"]
    assert "Collision guard:" not in d["summary"]


@pytest.mark.asyncio
async def test_safety_config_gated_by_default(armd, make_ctrl):
    armd.devplat = True
    initial_box = {"name": "table", "min_m": [-0.5, -0.5, -0.2], "max_m": [0.5, 0.5, 0.0]}
    armd.keepout = [dict(initial_box)]
    armd.collision_cfg = {"enabled": False, "sensitivity": "medium"}

    ctrl = make_ctrl()
    assert ctrl.allow_safety_config is False
    server = build_server(ctrl)
    async with Client(server) as c:
        tool_names = {t.name for t in (await c.list_tools()).tools}
        assert "set_keepout" not in tool_names
        assert "set_collision_guard" not in tool_names
        assert "get_keepout" in tool_names
        assert "collision_guard_status" in tool_names
        assert body(await c.call_tool("get_keepout", {}))["boxes"] == [initial_box]
        assert body(await c.call_tool("collision_guard_status", {}))["enabled"] is False

    default_instr = build_instructions(False, False)
    assert "set_keepout" not in default_instr
    assert "set_collision_guard" not in default_instr
    assert "read-only" in default_instr and "operator" in default_instr

    with pytest.raises(ToolFail) as keepout_exc:
        ctrl.set_keepout([{"name": "new", "min_m": [0.1, 0.1, 0.1], "max_m": [0.2, 0.2, 0.2]}])
    assert keepout_exc.value.code == "PERMISSION_DENIED"
    assert keepout_exc.value.hint and "operator" in keepout_exc.value.hint

    with pytest.raises(ToolFail) as col_exc:
        ctrl.set_collision_guard(True, "high")
    assert col_exc.value.code == "PERMISSION_DENIED"
    assert col_exc.value.hint and "operator" in col_exc.value.hint

    # Verify FakeArmd state remained completely unmutated
    assert armd.keepout == [initial_box]
    assert armd.collision_cfg == {"enabled": False, "sensitivity": "medium"}


@pytest.mark.asyncio
async def test_allow_safety_config_exposes_and_allows_tools(armd, make_ctrl, monkeypatch):
    armd.devplat = True
    enabled_instr = build_instructions(False, False, allow_safety_config=True)
    assert "set_keepout" in enabled_instr and "set_collision_guard" in enabled_instr

    # Enabled via build_server(..., allow_safety_config=True)
    ctrl_srv = make_ctrl()
    async with Client(build_server(ctrl_srv, allow_safety_config=True)) as c:
        tool_names = {t.name for t in (await c.list_tools()).tools}
        assert {"set_keepout", "set_collision_guard"} <= tool_names
        box = {"name": "wall", "min_m": [0.3, -0.1, 0.0], "max_m": [0.4, 0.1, 0.3]}
        assert body(await c.call_tool("set_keepout", {"boxes": [box]}))["boxes"] == [box]
        cfg = body(await c.call_tool("set_collision_guard", {"enabled": True, "sensitivity": "high"}))
        assert cfg == {"enabled": True, "sensitivity": "high", "thresholds_nm": cfg["thresholds_nm"]}
    ctrl_srv.shutdown()

    # Enabled via Controller(..., allow_safety_config=True)
    ctrl_allowed = make_ctrl(allow_safety_config=True)
    async with Client(build_server(ctrl_allowed)) as c:
        tool_names = {t.name for t in (await c.list_tools()).tools}
        assert {"set_keepout", "set_collision_guard"} <= tool_names
        assert body(await c.call_tool("set_keepout", {"boxes": []}))["boxes"] == []

    # Explicit allow_safety_config=False overrides ctrl.allow_safety_config=True
    srv_override_false = build_server(ctrl_allowed, allow_safety_config=False)
    async with Client(srv_override_false) as c:
        tool_names = {t.name for t in (await c.list_tools()).tools}
        assert "set_keepout" not in tool_names
        assert "set_collision_guard" not in tool_names
    assert srv_override_false.instructions and "read-only" in srv_override_false.instructions

    # Verify CLI --allow-safety-config wiring in main()
    from rebot_companion import mcp_server as mod

    seen: list[tuple[bool, bool | None]] = []

    def fake_build_server(ctrl, allow_clear_fault=False, allow_preempt=False, allow_safety_config=None):
        seen.append((ctrl.allow_safety_config, allow_safety_config))

        class _DummyServer:
            def run(self, _transport):
                return None

        return _DummyServer()

    monkeypatch.setattr(mod.Controller, "start", lambda self: None)
    monkeypatch.setattr(mod.Controller, "shutdown", lambda self, exc=None: None)
    monkeypatch.setattr(mod, "build_server", fake_build_server)
    mod.main([])
    mod.main(["--allow-safety-config"])
    assert seen == [(False, False), (True, True)]


def test_describe_safety_geometry_and_collision_notes():
    from unittest.mock import MagicMock

    def run_describe(payload: dict) -> dict:
        mock_client = MagicMock()
        mock_client.get_safety_describe.return_value = payload
        ctrl = Controller(mock_client, grabber=MagicMock(), detector=MagicMock())
        return ctrl.describe_safety()

    base = {
        "stops": [{"id": "e_stop", "available": True}],
        "faults": [{"code": "WATCHDOG_TIMEOUT", "recoverable": True}],
        "hardware": {"physical_estop": False},
        "limits": {"action_speed_max": {"linear_mps": 0.15, "angular_rps": 1.0}},
    }

    # Missing workspace geometry (limits.workspace is null or limits.geometry_coverage == "none")
    d_null_ws = run_describe(
        {
            **base,
            "limits": {**base["limits"], "workspace": None},
        }
    )
    assert "Workspace geometry: missing." in d_null_ws["summary"]

    d_none_top = run_describe(
        {
            **base,
            "limits": {**base["limits"], "geometry_coverage": "none"},
        }
    )
    assert "Workspace geometry: missing." in d_none_top["summary"]

    # Exact armd payload: geometry_coverage="end_only", camera_mount_covered=False, calibrated=False
    d_end_only = run_describe(
        {
            **base,
            "stops": [
                {"id": "e_stop", "available": True},
                {"id": "collision_protective_stop", "available": True, "enabled": False, "calibrated": False},
            ],
            "limits": {
                **base["limits"],
                "geometry_coverage": "end_only",
                "camera_mount_covered": False,
                "workspace": {"geometry_coverage": "end_only", "camera_mount_covered": False},
            },
        }
    )
    assert "end-effector only (arm links not checked)" in d_end_only["summary"]
    assert "camera mount not covered" in d_end_only["summary"]
    assert "Collision guard: disabled, uncalibrated." in d_end_only["summary"]

    # Workspace dict with geometry_coverage="none" (when top-level limits.geometry_coverage is absent)
    d_ws_none = run_describe(
        {
            **base,
            "limits": {
                **base["limits"],
                "workspace": {"geometry_coverage": "none"},
            },
        }
    )
    assert "incomplete coverage" in d_ws_none["summary"]

    # Dict-keyed stops fallback + calibrated/enabled healthy fields -> no warnings
    d_healthy = run_describe(
        {
            **base,
            "stops": {
                "e_stop": {"available": True},
                "collision_protective_stop": {"available": True, "enabled": True, "calibrated": True},
            },
            "limits": {
                **base["limits"],
                "geometry_coverage": "full",
                "camera_mount_covered": True,
                "workspace": {"geometry_coverage": "full", "camera_mount_covered": True},
            },
        }
    )
    assert "Workspace geometry:" not in d_healthy["summary"]
    assert "Collision guard:" not in d_healthy["summary"]

    # P1b: geometry_coverage == "end_and_links" (both top-level and workspace) is healthy/covered
    d_end_and_links = run_describe(
        {
            **base,
            "stops": {
                "e_stop": {"available": True},
                "collision_protective_stop": {"available": True, "enabled": True, "calibrated": True},
            },
            "limits": {
                **base["limits"],
                "geometry_coverage": "end_and_links",
                "camera_mount_covered": True,
                "workspace": {"geometry_coverage": "end_and_links", "camera_mount_covered": True},
            },
        }
    )
    assert "Workspace geometry:" not in d_end_and_links["summary"]
    assert "incomplete" not in d_end_and_links["summary"]

    d_ws_end_and_links = run_describe(
        {
            **base,
            "limits": {
                **base["limits"],
                "workspace": {"geometry_coverage": "end_and_links"},
            },
        }
    )
    assert "Workspace geometry:" not in d_ws_end_and_links["summary"]


def test_map_exception_exposes_structured_workspace_violation_fields():
    from rebot.client import ActionFailed, ActionStatus, ArmCommandRejected
    from rebot_companion.mcp_server import map_exception

    # ArmCommandRejected with structured violation fields
    rej = ArmCommandRejected(
        {
            "code": "WORKSPACE_VIOLATION",
            "message": "target hits keepout",
            "constraint_id": "keepout:bin_wall",
            "geometry_id": "camera_mount",
            "violation_phase": "plan",
            "reason": "camera mount inside bin_wall",
        }
    )
    fail_rej = map_exception(rej)
    assert fail_rej is not None
    payload_rej = fail_rej.payload("Armed")
    assert payload_rej["code"] == "WORKSPACE_VIOLATION"
    assert payload_rej["hint"] == "choose a closer or higher target"
    assert payload_rej["constraint_id"] == "keepout:bin_wall"
    assert payload_rej["geometry_id"] == "camera_mount"
    assert payload_rej["violation_phase"] == "plan"
    assert payload_rej["reason"] == "camera mount inside bin_wall"

    # ActionFailed with structured violation fields preserves action_id and hint
    status = ActionStatus.from_dict(
        {
            "id": 7,
            "kind": "move_to",
            "state": "failed",
            "code": "WORKSPACE_VIOLATION",
            "message": "sweep hit floor",
            "constraint_id": "floor_z",
            "geometry_id": "end_origin",
            "violation_phase": "sweep",
            "reason": "z < 0.0",
        }
    )
    af = ActionFailed("WORKSPACE_VIOLATION", "sweep hit floor", status)
    fail_af = map_exception(af)
    assert fail_af is not None
    payload_af = fail_af.payload("Armed")
    assert payload_af["code"] == "WORKSPACE_VIOLATION"
    assert payload_af["hint"] == "choose a closer or higher target"
    assert payload_af["action_id"] == 7
    assert payload_af["constraint_id"] == "floor_z"
    assert payload_af["geometry_id"] == "end_origin"
    assert payload_af["violation_phase"] == "sweep"
    assert payload_af["reason"] == "z < 0.0"

    # Legacy ActionFailed without structured fields omits them cleanly
    legacy_status = ActionStatus.from_dict({"id": 3, "kind": "move_to", "state": "failed", "code": "TRACKING_STALL"})
    legacy_payload = map_exception(ActionFailed("TRACKING_STALL", "stalled", legacy_status)).payload("Armed")
    assert legacy_payload["action_id"] == 3
    for k in ("constraint_id", "geometry_id", "violation_phase", "reason"):
        assert k not in legacy_payload


@pytest.mark.asyncio
async def test_move_to_5dof_omitted_orientation_auto_yaw():
    from unittest.mock import MagicMock

    from rebot.client import ObservationSchema
    from rebot_companion.mcp_server import Controller

    mock_client = MagicMock()
    mock_client.get_safety_describe.return_value = {"device": {"follower": "mock"}}
    mock_schema = ObservationSchema.from_dict(
        {
            "dof": 6,
            "arm_dof": 5,
            "gripper_joint": 5,
            "orientation_dof": 2,
            "capabilities": {"auto_yaw": True, "version": 6},
            "limits": [
                {
                    "name": f"j{i}",
                    "min_position": -3.14,
                    "max_position": 3.14,
                    "max_velocity": 2.0,
                    "max_acceleration": 5.0,
                }
                for i in range(6)
            ],
        }
    )
    mock_client.get_schema.return_value = mock_schema

    ctrl = Controller(mock_client, grabber=MagicMock(), detector=MagicMock())
    mock_session = MagicMock()
    mock_session.has_lease = True
    mock_session.lease_lost = None
    mock_session.closed_reason = None
    ctrl.session = mock_session
    mock_obs = MagicMock()
    mock_obs.tcp = {"rpy_rad": [0.15, -0.25, 0.50]}
    mock_obs.positions = [0.0] * 6
    mock_session.latest_observation.return_value = mock_obs
    mock_session.move_pose.return_value = MagicMock(
        code="OK",
        message="",
        position=[0.25, 0.0, 0.20],
        rpy=[0.15, -0.25, 0.0],
        success=True,
        duration_s=1.0,
        positions=[0.0] * 6,
        collision=False,
        error=None,
    )

    # When roll, pitch, and yaw are all omitted on 5-DOF arm with auto_yaw: True:
    # preserves current roll and pitch, sets yaw=0.0 and auto_yaw=True
    ctrl.move_to(
        0.25,
        0.0,
        0.20,
        roll_deg=None,
        pitch_deg=None,
        yaw_deg=None,
        quat=None,
        speed_mps=None,
        timeout_s=None,
    )
    _, kwargs = mock_session.move_pose.call_args
    assert kwargs.get("auto_yaw") is True
    assert kwargs.get("rpy")[0] == pytest.approx(0.15)
    assert kwargs.get("rpy")[1] == pytest.approx(-0.25)
    assert kwargs.get("rpy")[2] == 0.0


@pytest.mark.asyncio
async def test_sandbox_tools_lifecycle_and_negative_validation(armd, make_ctrl, tmp_path):
    from rebot_companion.onnx_policy import ONNX_POLICY_FORMAT, build_linear_onnx_bytes
    from rebot_companion.scenes.spec import scaffold_pack

    inline_scene = {
        "id": "custom_cell",
        "name": "Agent Custom Cell",
        "version": "1.0.0",
        "world_xml": "world.xml",
        "robots": ["b601dm"],
        "default_tool": "suction",
        "objects": [{"name": "pcb", "class_name": "pcb"}],
        "keepout_boxes": [{"name": "wall", "min": [0.2, -0.02, 0.0], "max": [0.3, 0.02, 0.05]}],
    }
    inline_xml = (
        '<mujoco model="custom_cell"><worldbody>'
        '<body name="pcb"><geom name="pcb" type="box" size="0.02 0.02 0.01"/></body>'
        "</worldbody></mujoco>"
    )

    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    outside_root = tmp_path / "outside"
    outside_root.mkdir()
    dir_scene = scaffold_pack(allowed_root / "dir_scene", kind="scene", pack_id="dir_scene")
    dir_tool = scaffold_pack(allowed_root / "dir_tool", kind="tool", pack_id="custom_tool")
    outside_scene = scaffold_pack(outside_root / "outside_scene", kind="scene", pack_id="outside_scene")

    pol_manifest = {
        "format": ONNX_POLICY_FORMAT,
        "id": "pol_real_id",
        "name": "Friendly Display Name",
        "robot": "b601dm",
        "fps": 30,
        "action_dim": 7,
        "unit_mode": "rad",
        "model_file": "model.onnx",
        "inputs": {"state": {"name": "observation.state", "shape": [1, 7]}},
        "outputs": {"action": {"name": "action", "shape": [1, 7]}},
    }
    pol_other = {**pol_manifest, "id": "pol_other", "name": "Other Policy"}
    onnx_bytes = build_linear_onnx_bytes(
        "observation.state",
        "action",
        [[0.0] * 7 for _ in range(7)],
        [0.0] * 7,
    )
    onnx_other = build_linear_onnx_bytes(
        "observation.state",
        "action",
        [[0.25 if i == j else 0.0 for j in range(7)] for i in range(7)],
        [0.1] * 7,
    )
    assert onnx_bytes != onnx_other

    # Default Controller (no configured pack roots) denies pack_dir
    async with Client(build_server(make_ctrl(start=False))) as c_no_root:
        denied = await c_no_root.call_tool("upload_sandbox_pack", {"kind": "scene", "pack_dir": str(dir_scene)})
        assert denied.is_error is True
        assert body(denied)["code"] == "PERMISSION_DENIED"

    async with Client(build_server(make_ctrl(start=False, sandbox_pack_roots=(allowed_root,)))) as c:
        cat0 = body(await c.call_tool("sandbox_catalog", {}))
        assert cat0["mode"] == "none"
        assert "scenes" in cat0["builtin_local"]

        # Upload scene with data-URI and base64-looking sidecar text; stored bytes match verbatim
        up1 = body(
            await c.call_tool(
                "upload_sandbox_pack",
                {
                    "kind": "scene",
                    "files": {
                        "scene.json": json.dumps(inline_scene),
                        "world.xml": inline_xml,
                        "notes.txt": "note data:text/plain;base64,ZmFrZQ== keep verbatim",
                        "token.txt": "YWJjZGVm",
                    },
                },
            )
        )
        assert up1["id"] == "custom_cell"
        assert armd.sandbox_stored_files["scenes"]["custom_cell"]["notes.txt"] == (
            b"note data:text/plain;base64,ZmFrZQ== keep verbatim"
        )
        assert armd.sandbox_stored_files["scenes"]["custom_cell"]["token.txt"] == b"YWJjZGVm"

        # Upload tool via allowed pack_dir
        up_tool = body(await c.call_tool("upload_sandbox_pack", {"kind": "tool", "pack_dir": str(dir_tool)}))
        assert up_tool["id"] == "custom_tool"
        assert "custom_tool" in armd.sandbox_tools

        # Outside pack_dir is denied even though manifest is valid
        denied_out = await c.call_tool("upload_sandbox_pack", {"kind": "scene", "pack_dir": str(outside_scene)})
        assert denied_out.is_error is True
        assert body(denied_out)["code"] == "PERMISSION_DENIED"
        assert "outside_scene" not in armd.sandbox_scenes

        # Policy upload with distinct id vs display name does NOT overwrite other policies
        up_pol_other = body(
            await c.call_tool(
                "upload_sandbox_pack",
                {
                    "kind": "policy",
                    "files": {
                        "policy.json": json.dumps(pol_other),
                        "model.onnx": "base64:" + base64.b64encode(onnx_other).decode("ascii"),
                    },
                },
            )
        )
        assert up_pol_other["id"] == "pol_other"

        up_pol = body(
            await c.call_tool(
                "upload_sandbox_pack",
                {
                    "kind": "policy",
                    "files": {
                        "policy.json": json.dumps(pol_manifest),
                        "model.onnx": "base64:" + base64.b64encode(onnx_bytes).decode("ascii"),
                        "sidecar.txt": "YWJjZGVm",
                    },
                },
            )
        )
        assert up_pol["id"] == "pol_real_id"
        assert "Friendly Display Name" not in armd.sandbox_policies
        assert armd.sandbox_stored_files["policies"]["pol_real_id"]["sidecar.txt"] == b"YWJjZGVm"
        assert armd.sandbox_stored_files["policies"]["pol_other"]["model.onnx"] == onnx_other

        # Activating policy with missing manifest id + explicit pack_id normalizes stored policy.json
        pol_noid = {k: v for k, v in pol_manifest.items() if k != "id"}
        up_noid = body(
            await c.call_tool(
                "upload_sandbox_pack",
                {
                    "kind": "policy",
                    "pack_id": "pol_override_id",
                    "files": {
                        "policy.json": json.dumps(pol_noid),
                        "model.onnx": "base64:" + base64.b64encode(onnx_other).decode("ascii"),
                    },
                },
            )
        )
        assert up_noid["id"] == "pol_override_id"
        await c.call_tool("activate_sandbox", {"mode": "wasm", "scene": "custom_cell", "policy": "pol_override_id"})
        bundle_over = armd.client.get_sandbox_bundle()
        assert bundle_over["policy_model_url"] == "/api/v1/sandbox/policies/pol_override_id/files/model.onnx"
        assert armd.transport("GET", armd.url + bundle_over["policy_model_url"], None, {}, 5.0).body == onnx_other

        await c.call_tool("activate_sandbox", {"mode": "wasm", "scene": "custom_cell", "policy": "pol_real_id"})
        bundle_real = armd.client.get_sandbox_bundle()
        assert bundle_real["policy_model_url"] == "/api/v1/sandbox/policies/pol_real_id/files/model.onnx"
        assert armd.transport("GET", armd.url + bundle_real["policy_model_url"], None, {}, 5.0).body == onnx_bytes

        # pack_dir ignores .hidden and __pycache__ when counting 64-file quota
        cache_dir = scaffold_pack(allowed_root / "cache_ok", kind="scene", pack_id="cache_ok")
        for idx in range(60):
            (cache_dir / f"extra_{idx}.txt").write_text("ok", encoding="utf-8")
        (cache_dir / "__pycache__").mkdir()
        for idx in range(10):
            (cache_dir / "__pycache__" / f"c_{idx}.pyc").write_bytes(b"pyc")
            (cache_dir / f".dot_{idx}").write_text("hidden", encoding="utf-8")
        up_cache = body(await c.call_tool("upload_sandbox_pack", {"kind": "scene", "pack_dir": str(cache_dir)}))
        assert up_cache["id"] == "cache_ok"

        up2 = body(await c.call_tool("upload_sandbox_pack", {"kind": "scene", "pack_dir": str(dir_scene)}))
        assert up2["id"] == "dir_scene"

        cat1 = body(await c.call_tool("sandbox_catalog", {}))
        assert {s["id"] for s in cat1["scenes"]} >= {"custom_cell", "dir_scene"}

        act = body(
            await c.call_tool(
                "activate_sandbox",
                {
                    "mode": "wasm",
                    "scene": "custom_cell",
                    "tool": "custom_tool",
                    "policy": "pol_real_id",
                    "seed": 7,
                    "auto_start_policy": False,
                },
            )
        )
        assert act["mode"] == "wasm"
        assert act["active_scene"] == "custom_cell"
        assert act["active_tool"] == "custom_tool"
        assert act["active_policy"] == "pol_real_id"
        assert act["auto_start_policy"] is False

        # Omitting auto_start_policy preserves False
        act_keep = body(await c.call_tool("activate_sandbox", {"mode": "wasm", "scene": "dir_scene", "seed": 9}))
        assert act_keep["auto_start_policy"] is False
        assert armd.sandbox_auto_start_policy is False

        st = body(await c.call_tool("sandbox_status", {}))
        assert st["mode"] == "wasm"
        assert st["active_scene"] == "dir_scene"
        assert st["seed"] == 9

        # Clearing active_policy succeeds when server honors null clear
        act_clr = body(await c.call_tool("activate_sandbox", {"mode": "wasm", "policy": ""}))
        assert act_clr["active_policy"] is None
        assert armd.sandbox_active_policy is None

        # Wire contract guard: when daemon lacks sandbox_policy_clear, client fails UNSUPPORTED
        # WITHOUT mutating mode/scene/policy on armd
        armd.sandbox_active_policy = "pol_real_id"
        armd.sandbox_honors_policy_null_clear = False
        un_clr = await c.call_tool("activate_sandbox", {"mode": "sim", "scene": "custom_cell", "policy": ""})
        assert un_clr.is_error is True
        assert body(un_clr)["code"] == "UNSUPPORTED"
        assert armd.sandbox_mode == "wasm"
        assert armd.sandbox_active_scene == "dir_scene"
        assert armd.sandbox_active_policy == "pol_real_id"
        armd.sandbox_honors_policy_null_clear = True

        # Unknown scene / tool / policy returns SANDBOX_NOT_FOUND without mutating active state
        for bad_act in (
            {"mode": "sim", "scene": "no_such_scene"},
            {"mode": "sim", "tool": "no_such_tool"},
            {"mode": "sim", "policy": "no_such_policy"},
        ):
            missing_res = await c.call_tool("activate_sandbox", bad_act)
            assert missing_res.is_error is True
            assert body(missing_res)["code"] == "SANDBOX_NOT_FOUND"
            assert armd.sandbox_mode == "wasm"
            assert armd.sandbox_active_scene == "dir_scene"
            assert armd.sandbox_active_tool == "custom_tool"
            assert armd.sandbox_active_policy == "pol_real_id"

        # Invalid seed & dotted id fail locally without hitting armd
        for bad_seed in (-1, 2**64, True, "2", 1.0):
            res = await c.call_tool("activate_sandbox", {"mode": "wasm", "seed": bad_seed})
            assert res.is_error is True
            assert armd.sandbox_seed == 9
        res_bad_id = await c.call_tool("activate_sandbox", {"mode": "wasm", "scene": "bad.id"})
        assert res_bad_id.is_error is True
        assert body(res_bad_id)["code"] == "INVALID_ARGUMENT"

        # Negative upload validation checks: compare full stored contents after EVERY rejected call
        many_dir = scaffold_pack(allowed_root / "many_files", kind="scene", pack_id="many_files")
        for idx in range(64):
            (many_dir / f"extra_{idx}.txt").write_text("x", encoding="utf-8")

        sym_dir = scaffold_pack(allowed_root / "sym_escape", kind="scene", pack_id="sym_escape")
        outside_file = outside_root / "outside.txt"
        outside_file.write_text("secret", encoding="utf-8")
        (sym_dir / "leak.txt").symlink_to(outside_file)

        valid_files = {"scene.json": json.dumps(inline_scene), "world.xml": inline_xml}
        wire_oversize = base64.b64encode(b"\x01" * (13 * 1024 * 1024)).decode("ascii")
        bad_calls = [
            {"kind": "scene"},
            {"kind": "scene", "pack_dir": str(dir_scene), "files": {"scene.json": "{}"}},
            {"kind": "scene", "files": {**valid_files, "../evil.xml": "<mujoco/>"}},
            {"kind": "scene", "files": {**valid_files, "world.xml\n": inline_xml}},
            {"kind": "scene", "files": {**valid_files, "a/b/c/d/e/f/g/h/i.txt": "deep"}},
            {"kind": "scene", "files": {**valid_files, "sub": "f", "sub/child.txt": "d"}},
            {"kind": "scene", "files": {"scene.json": "[]", "world.xml": inline_xml}},
            {"kind": "scene", "files": {"scene.json": json.dumps(inline_scene), "world.xml": "<mujoco><broken"}},
            {"kind": "scene", "files": {"scene.json": json.dumps(inline_scene), "world.xml": "<mujoco><b/></mujoco>"}},
            {
                "kind": "scene",
                "files": {
                    "scene.json": json.dumps(inline_scene),
                    "world.xml": "<mujoco><wrapper><worldbody/></wrapper></mujoco>",
                },
            },
            {
                "kind": "scene",
                "files": {
                    "scene.json": json.dumps(inline_scene),
                    "world.xml": "<!DOCTYPE foo><mujoco><worldbody/></mujoco>",
                },
            },
            {
                "kind": "scene",
                "files": {
                    "scene.json": json.dumps(inline_scene),
                    "world.xml": "<\x00!DOCTYPE foo><mujoco><worldbody/></mujoco>",
                },
            },
            {
                "kind": "tool",
                "files": {
                    "tool.json": json.dumps({"id": "bad_tool_xml", "name": "Bad Tool"}),
                    "tool.xml": "<\x00!DOCTYPE foo><mujoco><worldbody/></mujoco>",
                },
            },
            {
                "kind": "scene",
                "files": {
                    "scene.json": json.dumps({**inline_scene, "world_xml": "./world.xml"}),
                    "world.xml": inline_xml,
                },
            },
            {"kind": "scene", "pack_id": "conflicting_id", "files": valid_files},
            {
                "kind": "policy",
                "pack_id": "conflict_pol",
                "files": {
                    "policy.json": json.dumps(pol_manifest),
                    "model.onnx": "base64:" + base64.b64encode(onnx_bytes).decode("ascii"),
                },
            },
            {"kind": "scene", "files": {**valid_files, "big.bin": "base64:" + "A" * (23 * 1024 * 1024)}},
            {"kind": "scene", "files": {**valid_files, "emoji.txt": "\U0001f600" * (5 * 1024 * 1024)}},
            {"kind": "scene", "files": {**valid_files, "wire_big.bin": f"base64:{wire_oversize}"}},
            {"kind": "scene", "pack_id": "bad.id", "pack_dir": str(dir_scene)},
            {"kind": "scene", "pack_dir": str(many_dir)},
            {"kind": "scene", "pack_dir": str(sym_dir)},
        ]
        if hasattr(os, "mkfifo"):
            fifo_dir = scaffold_pack(allowed_root / "fifo_pack", kind="scene", pack_id="fifo_pack")
            os.mkfifo(fifo_dir / "pipe.fifo")
            bad_calls.append({"kind": "scene", "pack_dir": str(fifo_dir)})
        for args in bad_calls:
            store_key = {"scene": "scenes", "tool": "tools", "policy": "policies"}[args["kind"]]
            meta_store = getattr(armd, f"sandbox_{store_key}")
            snap_meta = {k: dict(v) for k, v in meta_store.items()}
            snap_bytes = {k: dict(v) for k, v in armd.sandbox_stored_files[store_key].items()}
            res = await c.call_tool("upload_sandbox_pack", args)
            assert res.is_error is True
            assert body(res)["code"] == "INVALID_ARGUMENT"
            assert meta_store == snap_meta
            assert armd.sandbox_stored_files[store_key] == snap_bytes

        # Dotted ID rejected consistently at scaffold/manifest level too
        from rebot_companion.scenes.spec import SceneManifest

        with pytest.raises(ValueError):
            scaffold_pack(allowed_root / "dotted_dir", kind="scene", pack_id="bad.id")
        with pytest.raises(ValueError):
            SceneManifest.from_dict({"id": "bad.id", "name": "Dotted"})

        # Post-resolve intermediate symlink swap cannot read outside allowed root
        from rebot_companion.mcp_server import ToolFail, _read_pack_dir_bounded

        mid_link = allowed_root / "mid_link"
        mid_link.symlink_to(outside_scene)
        with pytest.raises(ToolFail) as sym_exc:
            _read_pack_dir_bounded(allowed_root, ("mid_link",))
        assert sym_exc.value.code == "INVALID_ARGUMENT"

        # Unsupported endpoint returns UNSUPPORTED cleanly
        armd.sandbox_supported = False
        un = await c.call_tool("sandbox_catalog", {})
        assert un.is_error is True
        assert body(un)["code"] == "UNSUPPORTED"


@pytest.mark.asyncio
async def test_mcp_sandbox_upload_concurrency_cancel_and_stop_isolation(armd, make_ctrl):
    entered_count = 0
    count_lock = threading.Lock()
    both_entered = threading.Event()
    release_uploads = threading.Event()
    stop_hold = threading.Event()
    calls: list[str] = []
    base_transport = armd.transport

    def blocking_transport(method, url, body_bytes, headers, timeout):
        nonlocal entered_count
        calls.append(f"{method} {url}")
        if method == "POST" and url.endswith("/api/v1/sandbox/scenes"):
            with count_lock:
                entered_count += 1
                if entered_count >= 2:
                    both_entered.set()
            assert release_uploads.wait(timeout=5.0), "upload worker timed out waiting for test release"
        return base_transport(method, url, body_bytes, headers, timeout)

    from rebot.client import ArmdClient

    blocked_client = ArmdClient(armd.url, transport=blocking_transport)
    valid_inline = {
        "kind": "scene",
        "files": {
            "scene.json": json.dumps({"id": "c1", "name": "C1", "world_xml": "world.xml"}),
            "world.xml": '<mujoco><worldbody><body name="b"/></worldbody></mujoco>',
        },
    }

    ctrl = Controller(
        blocked_client,
        make_ctrl(start=False).grabber,
        DetectionClient(armd.url, transport=lambda *a, **k: Response(200, json={"detections": []})),
        client_id="rebot-mcp",
    )
    ctrl.start()
    try:
        async with Client(build_server(ctrl)) as c:
            results: dict[str, Any] = {}

            async def do_upload(key: str):
                results[key] = await c.call_tool("upload_sandbox_pack", valid_inline)

            async with anyio.create_task_group() as tg:
                tg.start_soon(do_upload, "u1")
                tg.start_soon(do_upload, "u2")
                assert await anyio.to_thread.run_sync(lambda: both_entered.wait(timeout=5.0))

                # 3rd concurrent upload fails immediately with BUSY and does NOT perform HTTP observation lookup
                obs_before = sum(1 for item in calls if item.endswith("/api/v1/observation"))
                r3 = await c.call_tool("upload_sandbox_pack", valid_inline)
                assert r3.is_error is True
                assert body(r3)["code"] == "BUSY"
                obs_after = sum(1 for item in calls if item.endswith("/api/v1/observation"))
                assert obs_after == obs_before

                # Emergency stop is NOT starved behind blocked uploads OR 4 blocked ordinary stops
                with armd.lock:
                    armd.ack_delays["/api/v1/motion/stop"] = 0.0
                orig_stop = ctrl.stop
                stop_entered_count = 0
                stop_count_lock = threading.Lock()
                stops_all_blocked = threading.Event()

                def blocked_stop():
                    nonlocal stop_entered_count
                    with stop_count_lock:
                        stop_entered_count += 1
                        if stop_entered_count >= 4:
                            stops_all_blocked.set()
                    assert stop_hold.wait(timeout=5.0), "stop worker timed out"
                    return orig_stop()

                ctrl.stop = blocked_stop  # type: ignore[method-assign]
                async with anyio.create_task_group() as stop_tg:
                    for _ in range(4):
                        stop_tg.start_soon(c.call_tool, "stop", {})
                    assert await anyio.to_thread.run_sync(lambda: stops_all_blocked.wait(timeout=5.0))
                    epoch_before = armd.epoch
                    estop_res = await c.call_tool("e_stop", {})
                    assert estop_res.is_error is not True
                    assert armd.state == "EStop"
                    assert armd.epoch > epoch_before
                    stop_hold.set()
                ctrl.stop = orig_stop  # type: ignore[method-assign]

                release_uploads.set()

            assert results["u1"].is_error is not True
            assert results["u2"].is_error is not True
    finally:
        ctrl.shutdown()

    # Cancelling an in-flight upload keeps capacity reserved until its worker exits
    cancel_call_seq = 0
    cancel_seq_lock = threading.Lock()
    cancel_entered = threading.Event()
    cancel_release = threading.Event()
    cancel_done = threading.Event()
    second_entered = threading.Event()
    second_release = threading.Event()

    def cancel_transport(method, url, body_bytes, headers, timeout):
        nonlocal cancel_call_seq
        if method == "POST" and url.endswith("/api/v1/sandbox/scenes"):
            with cancel_seq_lock:
                cancel_call_seq += 1
                seq = cancel_call_seq
            if seq == 1:
                cancel_entered.set()
                try:
                    assert cancel_release.wait(timeout=5.0), "cancel upload worker timed out"
                finally:
                    cancel_done.set()
            elif seq == 2:
                second_entered.set()
                assert second_release.wait(timeout=5.0), "second upload worker timed out"
        return base_transport(method, url, body_bytes, headers, timeout)

    ctrl2 = Controller(
        ArmdClient(armd.url, transport=cancel_transport),
        make_ctrl(start=False).grabber,
        DetectionClient(armd.url, transport=lambda *a, **k: Response(200, json={"detections": []})),
        client_id="rebot-mcp",
    )
    async with Client(build_server(ctrl2)) as c2:
        t1 = asyncio.create_task(c2.call_tool("upload_sandbox_pack", valid_inline))
        assert await anyio.to_thread.run_sync(lambda: cancel_entered.wait(timeout=5.0))
        t1.cancel()
        with pytest.raises((asyncio.CancelledError, anyio.get_cancelled_exc_class())):
            await t1
        # Slot held by cancelled-but-still-running worker -> only 1 slot left (2nd enters, 3rd BUSY)
        t2 = asyncio.create_task(c2.call_tool("upload_sandbox_pack", valid_inline))
        assert await anyio.to_thread.run_sync(lambda: second_entered.wait(timeout=5.0))
        r_busy = await c2.call_tool("upload_sandbox_pack", valid_inline)
        assert r_busy.is_error is True
        assert body(r_busy)["code"] == "BUSY"
        cancel_release.set()
        second_release.set()
        assert await anyio.to_thread.run_sync(lambda: cancel_done.wait(timeout=5.0))
        assert (await t2).is_error is not True

    # Cancelled delayed activate_sandbox holds worker serialization so a newer activation isn't overwritten
    scene_meta = {"name": "Scene", "world_xml": "world.xml", "robots": ["b601dm"]}
    scene_xml = '<mujoco><worldbody><body name="b"/></worldbody></mujoco>'
    armd.client.upload_sandbox_pack(
        "scene",
        {"scene.json": json.dumps({**scene_meta, "id": "scene_old"}), "world.xml": scene_xml},
    )
    armd.client.upload_sandbox_pack(
        "scene",
        {"scene.json": json.dumps({**scene_meta, "id": "scene_new"}), "world.xml": scene_xml},
    )
    act_entered = threading.Event()
    act_release = threading.Event()
    act_done = threading.Event()
    act_lock = threading.Lock()
    act_calls: list[str | None] = []

    def act_transport(method, url, body_bytes, headers, timeout):
        if method == "POST" and url.endswith("/api/v1/sandbox/activate"):
            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
            sc = payload.get("scene")
            with act_lock:
                act_calls.append(sc)
                seq = len(act_calls)
            if seq == 1:
                act_entered.set()
                try:
                    assert act_release.wait(timeout=5.0), "cancelled activate worker timed out"
                finally:
                    act_done.set()
        return base_transport(method, url, body_bytes, headers, timeout)

    ctrl3 = Controller(
        ArmdClient(armd.url, transport=act_transport),
        make_ctrl(start=False).grabber,
        DetectionClient(armd.url, transport=lambda *a, **k: Response(200, json={"detections": []})),
        client_id="rebot-mcp",
    )
    async with Client(build_server(ctrl3)) as c3:
        a1 = asyncio.create_task(c3.call_tool("activate_sandbox", {"mode": "wasm", "scene": "scene_old"}))
        assert await anyio.to_thread.run_sync(lambda: act_entered.wait(timeout=5.0))
        a1.cancel()
        with pytest.raises((asyncio.CancelledError, anyio.get_cancelled_exc_class())):
            await a1
        a2 = asyncio.create_task(c3.call_tool("activate_sandbox", {"mode": "sim", "scene": "scene_new"}))
        await asyncio.sleep(0.05)
        assert act_calls == ["scene_old"]
        act_release.set()
        assert await anyio.to_thread.run_sync(lambda: act_done.wait(timeout=5.0))
        r2 = await a2
        assert r2.is_error is not True
        assert act_calls == ["scene_old", "scene_new"]
        assert armd.sandbox_mode == "sim"
        assert armd.sandbox_active_scene == "scene_new"


@pytest.mark.asyncio
async def test_mcp_policy_upload_skips_ort_session_and_closed_session_preserves_error(armd, make_ctrl, monkeypatch):
    from types import SimpleNamespace

    from rebot.client import ArmConnectionError

    def _boom_ort(*_a, **_kw):
        raise AssertionError("onnxruntime.InferenceSession must not execute inside MCP process")

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=_boom_ort))
    ctrl = make_ctrl(start=False)
    pol_files = {
        "policy.json": json.dumps(
            {
                "format": "rebot-onnx-policy/v1",
                "id": "pol_no_ort",
                "name": "pol_no_ort",
                "version": "1.0.0",
                "robot": "b601dm",
                "model_file": "model.onnx",
                "control_hz": 20,
                "inputs": {"state": {"name": "observation.state", "shape": [1, 7], "dtype": "float32"}},
                "outputs": {"action": {"name": "action", "shape": [1, 7], "dtype": "float32"}},
            }
        ),
        "model.onnx": "base64:" + base64.b64encode(b"not-a-real-onnx-graph").decode("ascii"),
    }
    async with Client(build_server(ctrl)) as c:
        res_ok = await c.call_tool("upload_sandbox_pack", {"kind": "policy", "files": pol_files})
        assert res_ok.is_error is not True
        assert armd.sandbox_stored_files["policies"]["pol_no_ort"]["model.onnx"] == b"not-a-real-onnx-graph"

        # Closed ArmSession must not mask INVALID_ARGUMENT / PERMISSION_DENIED with ArmConnectionError
        class _ClosedSession:
            def latest_observation(self):
                raise ArmConnectionError("session closed")

        ctrl.session = _ClosedSession()  # type: ignore[assignment]
        err_invalid = await c.call_tool("activate_sandbox", {"mode": "wasm", "scene": "bad.id"})
        assert err_invalid.is_error is True
        payload_inv = body(err_invalid)
        assert payload_inv["code"] == "INVALID_ARGUMENT"
        assert payload_inv.get("safety_state") is None

        err_perm = await c.call_tool("upload_sandbox_pack", {"kind": "scene", "pack_dir": "/tmp/not-allowed"})
        assert err_perm.is_error is True
        payload_perm = body(err_perm)
        assert payload_perm["code"] == "PERMISSION_DENIED"
        assert payload_perm.get("safety_state") is None


def test_mcp_cli_blank_root_and_client_sandbox_error_mapping():
    from rebot._http import HttpResponse
    from rebot.client import ArmdClient
    from rebot.errors import ArmCommandRejected, UnsupportedError
    from rebot_companion.mcp_server import main as mcp_main

    with pytest.raises(SystemExit):
        mcp_main(["--sandbox-pack-root", ""])

    schema_caps = {"version": 9, "sandbox_policy_clear": True}
    responses = iter(
        [
            Response(404, json={"error": "Not Found"}),  # /catalog JSON 404 -> UnsupportedError!
            Response(404),  # /activate plain 404 -> UnsupportedError
            Response(404, json={"error": "Not Found"}),  # /activate generic "Not Found" JSON 404 -> UnsupportedError!
            Response(404, json={"code": "SCENE_NOT_FOUND"}),  # /activate code-only 404 preserves explicit code!
            Response(404, json={"error": "Scene pack 'missing' not found"}),  # /activate JSON 404 -> SANDBOX_NOT_FOUND
            Response(503, json={"code": "SIM_NOT_CONFIGURED", "error": "ARMD_SIM_URL not set"}),
            Response(404, json={"error": "rebot-sim error: no such route", "sim_url": "http://127.0.0.1:9900"}),
            Response(405, json={"error": "rebot-sim error: method disabled", "sim_url": "http://127.0.0.1:9900"}),
            Response(429, json={"error": "err_429"}),
            Response(413, json={"error": "err_413"}),
            Response(422, json={"error": "err_422"}),
            Response(504, json={"error": "err_504"}),
            Response(302),
            HttpResponse(200, b"<html>not json</html>"),
            Response(200, json=[1, 2, 3]),
            Response(200, json={"mode": "wasm", "active_policy": None}),
            Response(200, json={"mode": "wasm", "active_policy": "retained_pol"}),
            Response(200, json={"mode": "wasm"}),  # omits active_policy
            Response(200, json={"mode": "wasm", "active_scene": "default"}),
            Response(200, json={"id": "pol1"}),
        ]
    )
    captured: list[tuple[str, str, bytes | None, float | None]] = []

    def transport(method, url, body_bytes, headers, timeout):
        if url.endswith("/api/v1/observation/schema"):
            return Response(200, json={"dof": 7, "limits": [], "capabilities": schema_caps})
        captured.append((method, url, body_bytes, timeout))
        return next(responses)

    client = ArmdClient("http://127.0.0.1:8765", transport=transport)

    # JSON 404 on /catalog (no pack lookup) -> UnsupportedError
    with pytest.raises(UnsupportedError):
        client.get_sandbox_catalog()

    # Plain 404 & generic "Not Found" JSON 404 on /activate -> UnsupportedError
    for _ in range(2):
        with pytest.raises(UnsupportedError):
            client.activate_sandbox("wasm", scene="missing")

    # Code-only 404 preserves explicit code
    with pytest.raises(ArmCommandRejected) as code_only_exc:
        client.activate_sandbox("wasm", scene="missing")
    assert code_only_exc.value.code == "SCENE_NOT_FOUND"

    # JSON error 404 on /activate -> SANDBOX_NOT_FOUND
    with pytest.raises(ArmCommandRejected) as not_found_exc:
        client.activate_sandbox("wasm", scene="missing")
    assert not_found_exc.value.code == "SANDBOX_NOT_FOUND"

    # SIM_NOT_CONFIGURED and upstream sim_url 404/405 are preserved accurately
    with pytest.raises(ArmCommandRejected) as sim_cfg_exc:
        client.activate_sandbox("sim", scene="default")
    assert sim_cfg_exc.value.code == "SIM_NOT_CONFIGURED"

    for _ in range(2):
        with pytest.raises(ArmCommandRejected) as up_exc:
            client.activate_sandbox("sim", scene="default")
        assert up_exc.value.code == "SIM_UPSTREAM_ERROR"

    for expected_code in ("SANDBOX_BUSY", "SANDBOX_TOO_LARGE", "INVALID_SANDBOX_PACK", "SIM_TIMEOUT"):
        with pytest.raises(ArmCommandRejected) as exc_info:
            client.get_sandbox_state()
        assert exc_info.value.code == expected_code
        assert captured[-1][3] == 15.0  # timeout covers armd's 10s sim wait

    # Non-2xx redirect, malformed JSON, and non-dict 2xx JSON -> INVALID_RESPONSE (never silent {})
    for _ in range(3):
        with pytest.raises(ArmCommandRejected) as inv_exc:
            client.upload_sandbox_pack("scene", {"scene.json": "{}"})
        assert inv_exc.value.code == "INVALID_RESPONSE"

    # policy="" when capability absent -> fails BEFORE POST (no mutation!)
    schema_caps = {"version": 9}
    post_count_before = len(captured)
    with pytest.raises(UnsupportedError):
        client.activate_sandbox("sim", scene="other", policy="")
    assert len(captured) == post_count_before

    # policy="" sends explicit null and succeeds when server clears active_policy
    schema_caps = {"version": 9, "sandbox_policy_clear": True}
    client.activate_sandbox("wasm", policy="")
    sent_payload = json.loads(captured[-1][2].decode("utf-8"))
    assert "policy" in sent_payload and sent_payload["policy"] is None
    assert "auto_start_policy" not in sent_payload

    # When armd retains policy OR omits active_policy -> UnsupportedError
    for _ in range(2):
        with pytest.raises(UnsupportedError):
            client.activate_sandbox("wasm", policy="")

    # Out-of-range seed -> ValueError locally
    with pytest.raises(ValueError):
        client.activate_sandbox("wasm", seed=2**64)

    # Normal activation without auto_start_policy omits auto_start_policy
    client.activate_sandbox("wasm", scene="default")
    sent_default = json.loads(captured[-1][2].decode("utf-8"))
    assert "auto_start_policy" not in sent_default

    # SDK upload_sandbox_pack wraps strings in explicit base64 wire objects
    client.upload_sandbox_pack("policy", {"policy.json": "{}", "sidecar.txt": "YWJjZGVm"})
    sent_up = json.loads(captured[-1][2].decode("utf-8"))
    assert sent_up["files"]["sidecar.txt"]["encoding"] == "base64"
    assert base64.b64decode(sent_up["files"]["sidecar.txt"]["data"]) == b"YWJjZGVm"


# --------------------------------------------------------------------------- safety modes, grasp_dry_run & env


READ_ONLY_TOOLS = {
    "get_state",
    "snapshot",
    "snapshot_annotated",
    "detect",
    "grasp_dry_run",
    "measure_objects",
    "list_poses",
    "get_keepout",
    "describe_safety",
    "collision_guard_status",
    "motor_scan",
    "sandbox_catalog",
    "sandbox_status",
    "list_sequences",
    "list_episodes",
    "policy_runtime_status",
    "real2sim_inspect_bundle",
    "e_stop",
}


def _wrap_armd_with_follower_and_trace(
    armd, follower_ref: dict[str, Any], http_calls: list[tuple[str, str, dict | None]]
):
    from rebot.client import ArmdClient

    base_transport = armd.transport

    def traced_transport(method, url, body_bytes, headers, timeout):
        parsed_body = None
        if body_bytes:
            try:
                parsed_body = json.loads(body_bytes.decode("utf-8"))
            except Exception:
                parsed_body = None
        http_calls.append((method, url, parsed_body))
        if method == "GET" and url.endswith("/api/v1/safety/describe"):
            resp = base_transport(method, url, body_bytes, headers, timeout)
            if resp.status_code == 200:
                data = json.loads(resp.body.decode("utf-8"))
                if follower_ref.get("follower") is None:
                    data["device"].pop("follower", None)
                else:
                    data["device"]["follower"] = follower_ref["follower"]
                if "profile_id" in follower_ref:
                    data["device"]["profile_id"] = follower_ref["profile_id"]
                return Response(200, json=data)
            return resp
        if method == "GET" and url.endswith("/api/v1/observation/schema"):
            resp = base_transport(method, url, body_bytes, headers, timeout)
            if resp.status_code == 200 and "schema_profile_id" in follower_ref:
                data = json.loads(resp.body.decode("utf-8"))
                data["profile_id"] = follower_ref["schema_profile_id"]
                return Response(200, json=data)
            return resp
        return base_transport(method, url, body_bytes, headers, timeout)

    session_opens: list[tuple[str, bool]] = []
    client = ArmdClient(armd.url, transport=traced_transport)
    orig_session = client.session

    def traced_session(*args, **kwargs):
        session_opens.append((kwargs.get("client_id", ""), bool(kwargs.get("force", False))))
        return orig_session(*args, **kwargs)

    client.session = traced_session  # type: ignore[method-assign]
    return client, session_opens


@pytest.mark.asyncio
async def test_read_only_mode_precedence_zero_lease_and_estop(armd, camera_url, monkeypatch):
    from rebot_companion import mcp_server as mod

    armd.devplat = True
    http_calls: list[tuple[str, str, dict | None]] = []
    client, session_opens = _wrap_armd_with_follower_and_trace(armd, {"follower": "mock"}, http_calls)

    ctrl = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        auto_lease=True,
        allow_safety_config=True,
        read_only=True,
        sim_only=True,
        allow_real_arm=True,
    )
    assert ctrl.safety_mode == "read_only"
    assert ctrl.auto_lease is False
    assert ctrl.allow_safety_config is False

    # Startup does 0 lease/WS calls
    ctrl.start()
    assert session_opens == []
    assert armd.acquires == []
    assert armd.ws_paths == []

    # Even if optional elevation flags are passed to build_server, read_only wins
    server = build_server(ctrl, allow_clear_fault=True, allow_preempt=True, allow_safety_config=True)
    assert "read-only" in (server.instructions or "").lower()

    async with Client(server) as c:
        tools = {t.name for t in (await c.list_tools()).tools}
        assert tools == READ_ONLY_TOOLS

        # Read-only perception & query tools work with 0 lease
        st = body(await c.call_tool("get_state", {}))
        assert st["lease"]["held"] is False
        assert st["environment"] == {
            "follower": "mock",
            "is_sim": True,
            "sandbox_mode": "none",
            "profile_id": "b601dm",
        }
        det = body(await c.call_tool("detect", {"wait_ms": 500, "min_score": 0.3}))
        assert det["count"] == 1
        meas = body(await c.call_tool("measure_objects", {"label": "banana"}))
        assert meas["objects"][0]["height_m"] == 0.041 and armd.measure_bodies[-1]["label"] == "banana"
        assert body(await c.call_tool("list_poses", {}))["count"] == 0
        assert body(await c.call_tool("get_keepout", {}))["boxes"] == []
        assert body(await c.call_tool("collision_guard_status", {}))["enabled"] is False
        assert "Physical e-stop" in body(await c.call_tool("describe_safety", {}))["summary"]
        assert body(await c.call_tool("sandbox_catalog", {}))["mode"] == "none"
        assert body(await c.call_tool("sandbox_status", {}))["mode"] == "none"

        # e_stop remains available in read-only mode without lease
        es = await c.call_tool("e_stop", {})
        assert not es.is_error and body(es)["safety_state"] == "EStop"

    # Direct Controller calls in read_only reject before any lease/motion/write call
    for fn in (
        lambda: ctrl.acquire(False),
        lambda: ctrl.release(),
        lambda: ctrl.actuator(),
        lambda: ctrl.move_to(0.25, 0.0, 0.25, None, None, None, None, None, None),
        lambda: ctrl.enable(),
        lambda: ctrl.save_pose("p1"),
        lambda: ctrl.upload_sandbox_pack("scene", files={"scene.json": "{}"}),
        lambda: ctrl.upload_scene_pack("s1", inline_files={"scene.json": "{}"}),
        lambda: ctrl.upload_tool_pack("t1", inline_files={"tool.json": "{}"}),
        lambda: ctrl.activate_sandbox("wasm", scene="default"),
        lambda: ctrl.set_keepout([], _authorized=True),
        lambda: ctrl.set_collision_guard(True, "low", _authorized=True),
    ):
        with pytest.raises(ToolFail) as exc_info:
            fn()
        assert exc_info.value.code == "PERMISSION_DENIED"

    # Exception cleanup path does 0 lease/WS/unload calls
    ctrl.shutdown(RuntimeError("simulated crash"))
    assert session_opens == []
    assert armd.acquires == []
    assert armd.ws_paths == []
    assert armd.commands == []
    assert armd.action_bodies == []
    assert not any("/api/v1/sandbox/scenes" in url and m == "POST" for m, url, _ in http_calls)
    assert not any("/api/v1/sandbox/activate" in url and m == "POST" for m, url, _ in http_calls)

    # Verify CLI --read-only overrides all elevation and sim/real flags
    captured_cli: list[tuple[str, bool, bool, bool, bool | None]] = []

    def fake_build(c, allow_clear_fault=False, allow_preempt=False, allow_safety_config=None):
        captured_cli.append((c.safety_mode, c.auto_lease, allow_clear_fault, allow_preempt, allow_safety_config))

        class _Dummy:
            def run(self, _t):
                return None

        return _Dummy()

    monkeypatch.setattr(mod.Controller, "start", lambda self: None)
    monkeypatch.setattr(mod.Controller, "shutdown", lambda self, exc=None: None)
    monkeypatch.setattr(mod, "build_server", fake_build)
    mod.main(
        [
            "--read-only",
            "--sim-only",
            "--allow-real-arm",
            "--allow-clear-fault",
            "--allow-preempt",
            "--allow-safety-config",
        ]
    )
    assert captured_cli == [("read_only", False, False, False, False)]


@pytest.mark.asyncio
async def test_default_real_arm_and_reconnect_zero_lease_and_motion(armd, camera_url):
    armd.devplat = True
    follower_ref: dict[str, Any] = {"follower": "so-arm101", "schema_profile_id": "so-arm101"}
    http_calls: list[tuple[str, str, dict | None]] = []
    client, session_opens = _wrap_armd_with_follower_and_trace(armd, follower_ref, http_calls)

    # Default mode (allow_real_arm=False) against real arm: 0 lease at start, lazy calls, and shutdown
    ctrl = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        auto_lease=True,
        allow_safety_config=True,
    )
    assert ctrl.safety_mode == "sim_default"
    ctrl.start()
    assert session_opens == []
    assert armd.acquires == []
    assert armd.ws_paths == []

    async with Client(build_server(ctrl, allow_clear_fault=True, allow_preempt=True, allow_safety_config=True)) as c:
        st = body(await c.call_tool("get_state", {}))
        assert st["lease"]["held"] is False
        assert st["environment"] == {
            "follower": "so-arm101",
            "is_sim": False,
            "sandbox_mode": "none",
            "profile_id": "so-arm101",
        }

        # Every motion, lease, config write, and sandbox mutation is refused with PERMISSION_DENIED
        for name, args in (
            ("take_control", {"force": True}),
            ("release_control", {}),
            ("enable", {}),
            ("move_to", {"x": 0.25, "y": 0.0, "z": 0.25}),
            ("move_relative", {"frame": "base", "dz": 0.05}),
            ("gripper", {"command": "open"}),
            ("home", {}),
            ("park", {}),
            ("stop", {}),
            ("save_pose", {"name": "p1"}),
            ("move_to_pose", {"name": "p1"}),
            ("place", {"x": 0.2, "y": 0.0, "z": 0.1}),
            ("recover", {}),
            ("clear_fault", {}),
            ("set_keepout", {"boxes": []}),
            ("set_collision_guard", {"enabled": True}),
            (
                "upload_sandbox_pack",
                {
                    "kind": "scene",
                    "files": {
                        "scene.json": json.dumps({"id": "s1", "name": "S1"}),
                        "world.xml": "<mujoco><worldbody/></mujoco>",
                    },
                },
            ),
            (
                "upload_scene_pack",
                {
                    "pack_id": "s1",
                    "inline_files": {
                        "scene.json": json.dumps({"id": "s1", "name": "S1"}),
                        "world.xml": "<mujoco><worldbody/></mujoco>",
                    },
                },
            ),
            (
                "upload_tool_pack",
                {
                    "pack_id": "t1",
                    "inline_files": {
                        "tool.json": json.dumps({"id": "t1", "name": "T1"}),
                        "tool.xml": "<mujoco><worldbody/></mujoco>",
                    },
                },
            ),
            ("activate_sandbox", {"mode": "wasm", "scene": "default"}),
        ):
            res = await c.call_tool(name, args)
            assert res.is_error is True, name
            assert body(res)["code"] == "PERMISSION_DENIED", name

        # Unknown follower (safety_describe unavailable) is also refused
        armd.devplat = False
        res_unknown = await c.call_tool("home", {})
        assert res_unknown.is_error is True and body(res_unknown)["code"] == "PERMISSION_DENIED"
        st_unknown = body(await c.call_tool("get_state", {}))
        assert st_unknown["environment"]["follower"] is None
        assert st_unknown["environment"]["is_sim"] is False

        # e_stop still works on real/unknown arm without lease
        es = await c.call_tool("e_stop", {})
        assert not es.is_error and body(es)["safety_state"] == "EStop"

    ctrl.shutdown(RuntimeError("cleanup"))
    assert session_opens == []
    assert armd.acquires == []
    assert armd.ws_paths == []
    assert armd.commands == []
    assert armd.action_bodies == []
    assert not any(m == "POST" and ("/api/v1/sandbox/" in url) for m, url, _ in http_calls)

    # Reconnect verification: start on mock (1 acquire), then follower switches to real arm
    armd.devplat = True
    armd.state, armd.fault = "Idle", None
    follower_ref["follower"] = "mock"
    ctrl2 = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        auto_lease=True,
    )
    ctrl2.start()
    assert len(armd.acquires) == 1
    assert ctrl2.session is not None and ctrl2.session.has_lease

    # Case A: open session detects follower switched to real arm before dispatching motion
    follower_ref["follower"] = "so-arm101"
    with pytest.raises(ToolFail) as exc_mid:
        ctrl2.move_to(0.25, 0.0, 0.25, None, None, None, None, None, None)
    assert exc_mid.value.code == "PERMISSION_DENIED"
    assert ctrl2.session is None
    assert armd.action_bodies == []

    # Case B: disconnected session must NOT reconnect when follower is real arm
    with pytest.raises(ToolFail) as exc_reconn:
        ctrl2.acquire(False)
    assert exc_reconn.value.code == "PERMISSION_DENIED"
    assert len(armd.acquires) == 1
    ctrl2.shutdown()


@pytest.mark.asyncio
async def test_sim_only_overrides_allow_real_arm_and_wasm_cannot_bypass(armd, camera_url, monkeypatch):
    from rebot_companion import mcp_server as mod

    armd.devplat = True
    armd.sandbox_mode = "wasm"  # sandbox_mode="wasm" must NEVER bypass follower check
    follower_ref: dict[str, Any] = {"follower": "so-arm101", "schema_profile_id": "so-arm101"}
    http_calls: list[tuple[str, str, dict | None]] = []
    client, session_opens = _wrap_armd_with_follower_and_trace(armd, follower_ref, http_calls)

    ctrl = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        auto_lease=True,
        allow_safety_config=True,
        sim_only=True,
        allow_real_arm=True,
    )
    assert ctrl.safety_mode == "sim_only"
    ctrl.start()
    assert session_opens == []
    assert armd.acquires == []

    async with Client(build_server(ctrl, allow_preempt=True, allow_safety_config=True)) as c:
        st = body(await c.call_tool("get_state", {}))
        assert st["environment"] == {
            "follower": "so-arm101",
            "is_sim": False,
            "sandbox_mode": "wasm",
            "profile_id": "so-arm101",
        }
        for name, args in (
            ("move_to", {"x": 0.25, "y": 0.0, "z": 0.25}),
            ("enable", {}),
            ("take_control", {"force": True}),
            ("save_pose", {"name": "p1"}),
            ("set_keepout", {"boxes": []}),
            (
                "upload_sandbox_pack",
                {
                    "kind": "scene",
                    "files": {
                        "scene.json": json.dumps({"id": "s1", "name": "S1"}),
                        "world.xml": "<mujoco><worldbody/></mujoco>",
                    },
                },
            ),
            (
                "upload_scene_pack",
                {
                    "pack_id": "s1",
                    "inline_files": {
                        "scene.json": json.dumps({"id": "s1", "name": "S1"}),
                        "world.xml": "<mujoco><worldbody/></mujoco>",
                    },
                },
            ),
            (
                "upload_tool_pack",
                {
                    "pack_id": "t1",
                    "inline_files": {
                        "tool.json": json.dumps({"id": "t1", "name": "T1"}),
                        "tool.xml": "<mujoco><worldbody/></mujoco>",
                    },
                },
            ),
            ("activate_sandbox", {"mode": "wasm", "scene": "default"}),
        ):
            res = await c.call_tool(name, args)
            assert res.is_error is True, name
            assert body(res)["code"] == "PERMISSION_DENIED", name
            assert "--sim-only" in body(res)["message"], name

        # e_stop remains available
        assert not (await c.call_tool("e_stop", {})).is_error

    assert armd.acquires == []
    assert armd.action_bodies == []
    assert armd.commands == []
    assert not any(m == "POST" and "/api/v1/sandbox/" in url for m, url, _ in http_calls)

    # When follower IS sim, --sim-only + --allow-real-arm allows control & sandbox upload/activate
    armd.state, armd.fault = "Idle", None
    follower_ref["follower"] = "sim"
    async with Client(build_server(ctrl, allow_safety_config=True)) as c:
        assert body(await c.call_tool("take_control", {}))["held"] is True
        assert body(await c.call_tool("enable", {}))["is_torqued"] is True
        assert body(await c.call_tool("activate_sandbox", {"mode": "wasm", "scene": "default"}))["mode"] == "wasm"
    ctrl.shutdown()

    # Without --sim-only, --allow-real-arm permits real arm control
    follower_ref["follower"] = "so-arm101"
    ctrl_real = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        allow_real_arm=True,
    )
    assert ctrl_real.safety_mode == "allow_real_arm"
    ctrl_real.start()
    assert len(armd.acquires) == 2
    ctrl_real.shutdown()

    # Verify CLI wiring for --sim-only and --allow-real-arm
    seen_modes: list[tuple[str, bool, bool]] = []

    def fake_build(c, **_kw):
        seen_modes.append((c.safety_mode, c.sim_only, c.allow_real_arm))

        class _Dummy:
            def run(self, _t):
                return None

        return _Dummy()

    monkeypatch.setattr(mod.Controller, "start", lambda self: None)
    monkeypatch.setattr(mod.Controller, "shutdown", lambda self, exc=None: None)
    monkeypatch.setattr(mod, "build_server", fake_build)
    mod.main(["--sim-only", "--allow-real-arm"])
    mod.main(["--allow-real-arm"])
    assert seen_modes == [("sim_only", True, True), ("allow_real_arm", False, True)]


@pytest.mark.asyncio
async def test_grasp_dry_run_tool_is_lease_free_rest(armd, camera_url, monkeypatch):
    from rebot.client import ArmdClient

    armd.devplat = True
    grasp_posts: list[dict] = []
    base_transport = armd.transport

    def dry_run_transport(method, url, body_bytes, headers, timeout):
        if method == "POST" and url.endswith("/api/v1/action/grasp"):
            payload = json.loads(body_bytes.decode("utf-8"))
            grasp_posts.append(payload)
            if payload.get("task") == "unsupported_task":
                return Response(422, json={"code": "TASK_UNSUPPORTED", "message": "depth required"})
            return Response(200, json={"reachable": True, "code": None, "message": None})
        if method == "GET" and url.endswith("/api/v1/observation/schema"):
            resp = base_transport(method, url, body_bytes, headers, timeout)
            data = json.loads(resp.body.decode("utf-8"))
            data["capabilities"]["grasp_tasks"] = True
            return Response(200, json=data)
        if method == "GET" and url.endswith("/api/v1/safety/describe"):
            resp = base_transport(method, url, body_bytes, headers, timeout)
            data = json.loads(resp.body.decode("utf-8"))
            data["device"]["follower"] = "so-arm101"
            return Response(200, json=data)
        return base_transport(method, url, body_bytes, headers, timeout)

    # Ensure Arm() is never constructed during grasp_dry_run
    import rebot

    def _boom_arm(*_a, **_kw):
        raise AssertionError("Arm must not be constructed for grasp_dry_run")

    monkeypatch.setattr(rebot, "Arm", _boom_arm)

    client = ArmdClient(armd.url, transport=dry_run_transport)
    ctrl = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        read_only=True,
    )
    ctrl.start()

    async with Client(build_server(ctrl)) as c:
        res = await c.call_tool(
            "grasp_dry_run",
            {"label": "cup", "box_norm": [0.4, 0.4, 0.6, 0.6], "frame_id": 5, "ts_ms": 1234.0},
        )
        assert not res.is_error, res.content
        assert body(res) == {"reachable": True, "code": None, "message": None}
        assert "generation" not in grasp_posts[-1], "no instance_id/frame_seq: older armd, nothing sent"

        res_gen = await c.call_tool(
            "grasp_dry_run",
            {"label": "cup", "box_norm": [0.4, 0.4, 0.6, 0.6], "instance_id": "vis-42", "frame_seq": 1234},
        )
        assert not res_gen.is_error, res_gen.content
        assert grasp_posts[-1]["generation"] == {"instance_id": "vis-42", "frame_seq": 1234}
        await c.call_tool("grasp_dry_run", {"label": "cup", "box_norm": [0.4, 0.4, 0.6, 0.6], "instance_id": "vis-42"})
        assert "generation" not in grasp_posts[-1], "only one of the two fields: omitted"
        del grasp_posts[1:]  # keep the first post for the exact-body check below

        res_task = await c.call_tool(
            "grasp_dry_run",
            {"label": "cup", "box_norm": [0.4, 0.4, 0.6, 0.6], "task": "unsupported_task"},
        )
        assert not res_task.is_error
        assert body(res_task) == {"reachable": False, "code": "TASK_UNSUPPORTED", "message": "depth required"}

        bad = await c.call_tool("grasp_dry_run", {"label": "  ", "box_norm": [0.4, 0.4, 0.6, 0.6]})
        assert bad.is_error and body(bad)["code"] == "INVALID_ARGUMENT"

    assert len(grasp_posts) == 2
    assert grasp_posts[0] == {
        "label": "cup",
        "box_norm": [0.4, 0.4, 0.6, 0.6],
        "dry_run": True,
        "frame_id": 5,
        "ts_ms": 1234.0,
    }
    assert grasp_posts[1]["dry_run"] is True and grasp_posts[1]["task"] == "unsupported_task"
    assert armd.acquires == []
    assert armd.ws_paths == []
    ctrl.shutdown()


@pytest.mark.asyncio
async def test_shutdown_and_cancel_recheck_follower_no_motion_or_clear_fault(armd, camera_url):
    armd.devplat = True
    follower_ref: dict[str, Any] = {"follower": "mock"}
    http_calls: list[tuple[str, str, dict | None]] = []
    client, _ = _wrap_armd_with_follower_and_trace(armd, follower_ref, http_calls)

    # 1. Exception shutdown after follower switches to real arm skips safe_exit (no clear_fault/torque/unload)
    ctrl = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        sim_only=True,
        allow_real_arm=True,
    )
    ctrl.start()
    assert ctrl.session is not None and ctrl.session.has_lease
    # Arm is torqued & faulted with a recoverable fault so safe_exit="error" WOULD send clear_fault/torque/unload
    armd.is_torqued = True
    armd.trigger_fault("WatchdogTimeout")
    armd.commands.clear()

    follower_ref["follower"] = "so-arm101"
    ctrl.shutdown(RuntimeError("agent crash"))
    assert ctrl.session is None
    assert armd.commands == []
    assert armd.action_bodies == []
    assert armd.state == "Fault"  # untouched

    # 2. Motion cancellation after follower switches to real arm skips stop()
    armd.state, armd.fault, armd.is_torqued = "Idle", None, False
    armd.action_duration = 0.8
    follower_ref["follower"] = "mock"
    ctrl2 = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        auto_lease=True,
    )
    ctrl2.start()
    assert ctrl2.session is not None and ctrl2.session.has_lease

    move_entered = threading.Event()
    orig_move_pose = ctrl2.session.move_pose

    def slow_move_pose(*args, **kwargs):
        move_entered.set()
        return orig_move_pose(*args, **kwargs)

    ctrl2.session.move_pose = slow_move_pose  # type: ignore[method-assign]
    armd.commands.clear()
    armd.action_bodies.clear()

    async with Client(build_server(ctrl2)) as c:
        task = asyncio.create_task(c.call_tool("move_to", {"x": 0.25, "y": 0.0, "z": 0.25}))
        assert await anyio.to_thread.run_sync(lambda: move_entered.wait(timeout=5.0))
        follower_ref["follower"] = "so-arm101"
        task.cancel()
        with pytest.raises((asyncio.CancelledError, anyio.get_cancelled_exc_class())):
            await task

    assert "/api/v1/motion/stop" not in armd.commands
    assert ctrl2.session is None


def test_upload_sandbox_pack_rechecks_follower_before_post(armd, camera_url, tmp_path):
    from rebot_companion.scenes.spec import scaffold_pack

    armd.devplat = True
    allowed_root = tmp_path / "packs"
    allowed_root.mkdir()
    scene_dir = scaffold_pack(allowed_root / "s1", kind="scene", pack_id="s1")

    follower_ref: dict[str, Any] = {"follower": "mock"}
    http_calls: list[tuple[str, str, dict | None]] = []
    client, _ = _wrap_armd_with_follower_and_trace(armd, follower_ref, http_calls)

    ctrl = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        auto_lease=False,
        sandbox_pack_roots=(allowed_root,),
    )

    # Switch follower AFTER initial check passes (during pack encoding) and BEFORE POST
    orig_encode = sys.modules["rebot_companion.mcp_server"]._validate_and_encode_pack

    def switching_encode(kind, decoded, pack_id):
        res = orig_encode(kind, decoded, pack_id)
        follower_ref["follower"] = "so-arm101"
        return res

    import rebot_companion.mcp_server as mod

    orig_attr = mod._validate_and_encode_pack
    mod._validate_and_encode_pack = switching_encode  # type: ignore[assignment]
    try:
        with pytest.raises(ToolFail) as exc_info:
            ctrl.upload_sandbox_pack("scene", pack_dir=str(scene_dir))
        assert exc_info.value.code == "PERMISSION_DENIED"
    finally:
        mod._validate_and_encode_pack = orig_attr  # type: ignore[assignment]

    assert not any(m == "POST" and "/api/v1/sandbox/" in url for m, url, _ in http_calls)
    assert "s1" not in armd.sandbox_scenes


@pytest.mark.asyncio
async def test_get_state_environment_refreshes_on_device_switch(armd, camera_url):
    armd.devplat = True
    follower_ref: dict[str, Any] = {
        "follower": "mock",
        "profile_id": "rebot_b601_dm",
        "schema_profile_id": "rebot_b601_dm",
    }
    http_calls: list[tuple[str, str, dict | None]] = []
    client, _ = _wrap_armd_with_follower_and_trace(armd, follower_ref, http_calls)

    ctrl = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        auto_lease=False,
    )

    async with Client(build_server(ctrl)) as c:
        st_a = body(await c.call_tool("get_state", {}))
        assert st_a["environment"] == {
            "follower": "mock",
            "is_sim": True,
            "sandbox_mode": "none",
            "profile_id": "rebot_b601_dm",
        }
        assert ctrl.schema().profile_id == "rebot_b601_dm"

        # Switch to Device B where safety_describe reports new follower + new profile_id
        follower_ref["follower"] = "so-arm101"
        follower_ref["profile_id"] = "so-arm101"
        follower_ref["schema_profile_id"] = "so-arm101"
        st_b = body(await c.call_tool("get_state", {}))
        assert st_b["environment"] == {
            "follower": "so-arm101",
            "is_sim": False,
            "sandbox_mode": "none",
            "profile_id": "so-arm101",
        }
        assert ctrl.schema().profile_id == "so-arm101"

        # Switch to Device C where safety_describe omits profile_id, schema must still be invalidated
        del follower_ref["profile_id"]
        follower_ref["follower"] = "sim"
        follower_ref["schema_profile_id"] = "sim_custom_v2"
        st_c = body(await c.call_tool("get_state", {}))
        assert st_c["environment"] == {
            "follower": "sim",
            "is_sim": True,
            "sandbox_mode": "none",
            "profile_id": "sim_custom_v2",
        }
        assert ctrl.schema().profile_id == "sim_custom_v2"

        # Even if follower stays "sim", safety_describe.device.profile_id takes priority over cached schema
        follower_ref["profile_id"] = "sim_override_v3"
        st_d = body(await c.call_tool("get_state", {}))
        assert st_d["environment"]["profile_id"] == "sim_override_v3"


@pytest.mark.asyncio
async def test_describe_safety_gripper_force_and_floor(armd, make_ctrl, monkeypatch):
    import pathlib

    d = json.loads((pathlib.Path(__file__).parent / "fixtures" / "safety_describe.json").read_text())
    d["limits"]["gripper"] = {"joint": 6, "max_close_torque_nm": 1.2, "contact_torque_nm": 0.4}
    d["limits"]["workspace"].update({"effective_floor_z_m": 0.012, "floor_source": "calibrated_table"})
    d["stops"].append({"id": "gripper_force_limit", "effect": "hold_gripper_at_measured_position"})
    d["hardware"]["operator_auth_enforced"] = True
    armd.devplat = True
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: json.loads(json.dumps(d)))
    async with Client(build_server(make_ctrl())) as c:
        out = body(await c.call_tool("describe_safety", {}))
    assert out["limits"]["gripper"]["max_close_torque_nm"] == 1.2  # passed through
    assert out["limits"]["workspace"]["effective_floor_z_m"] == 0.012
    s = out["summary"]
    assert "gripper_force_limit" in s and "1.2 Nm" in s
    assert "Floor z = 0.012 m (calibrated_table)" in s and "Operator unlock enforced: yes" in s


@pytest.mark.asyncio
async def test_operator_required_without_pin_and_unlock_with_pin(armd, camera_url):
    from rebot.client import ArmdClient

    armd.devplat = True
    armd.operator_pin = "123456"
    for pin, expect_saved in ((None, False), ("123456", True)):
        client = ArmdClient(armd.url, transport=armd.transport, operator_pin=pin)
        ctrl = Controller(
            client,
            VideoGrabber(camera_url, backend="auto"),
            DetectionClient(armd.url, transport=detector_transport(), auth=client.auth),
            client_id="rebot-mcp",
        )
        ctrl.start()
        try:
            async with Client(build_server(ctrl)) as c:
                names = {t.name for t in (await c.list_tools()).tools}
                assert not any("unlock" in n or "operator" in n or n == "lock" for n in names)
                await c.call_tool("enable", {})
                r = body(await c.call_tool("save_pose", {"name": "bin_a"}))
        finally:
            ctrl.shutdown()
        if expect_saved:
            assert r["saved"] == "bin_a"
        else:
            assert r["code"] == "OPERATOR_REQUIRED" and "Do not ask the user for the PIN" in r["hint"]
            assert "123456" not in json.dumps(r)


def test_main_operator_pin_from_flag_and_env(monkeypatch):
    import rebot_companion.mcp_server as m

    seen = []

    class Stop(Exception):
        pass

    def fake_controller(client, grabber, detector, **kw):
        seen.append((client.auth.has_pin, detector.auth is client.auth))
        raise Stop

    monkeypatch.setattr(m, "Controller", fake_controller)
    monkeypatch.setattr(m, "VideoGrabber", lambda *a, **k: None)
    monkeypatch.delenv("REBOT_OPERATOR_PIN", raising=False)
    for argv in (["--operator-pin", "1"], []):
        with pytest.raises(Stop):
            m.main(argv)
    monkeypatch.setenv("REBOT_OPERATOR_PIN", "2")
    with pytest.raises(Stop):
        m.main([])
    assert seen == [(True, True), (False, True), (True, True)]


# --------------------------------------------------------------------------- object measurement


@pytest.mark.asyncio
async def test_measure_objects_tool_is_lease_free(armd, make_ctrl):
    async with Client(build_server(make_ctrl(start=False))) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert "32-54 mm" in tools["measure_objects"].description
        assert "no depth model" in tools["measure_objects_multiview"].description
        settle = tools["measure_objects_multiview"].input_schema["properties"]["settle_min_s"]
        num = next(t for t in settle["anyOf"] if t.get("type") == "number")
        assert (num["minimum"], num["maximum"]) == (0.5, 3.0) and settle.get("default") is None
        r = body(await c.call_tool("measure_objects", {"min_score": 0.5}))
        assert armd.measure_bodies[-1] == {"min_score": 0.5}
        assert r["count"] == 2 and [o["label"] for o in r["objects"]] == ["cup", "banana"]
        assert r["objects"][0]["why"] == "no_lens_centre" and r["objects"][1]["height_m"] == 0.041
        assert r["table_fit"] == {"ok": True, "why": None, "source": "table_fk", "residual_median_abs_mm": 6.5}
        assert r["reasons"] == ["no_lens_centre"] and "verify" in r["note"].lower()
        armd.measure_error = (409, "ARM_MOVING")
        err = body(await c.call_tool("measure_objects", {}))
        assert err["code"] == "ARM_MOVING" and "at rest" in err["hint"]
    assert armd.acquires == [] and armd.ws_paths == []


@pytest.mark.asyncio
async def test_measure_objects_multiview_tool(armd, make_ctrl):
    armd.measure_multiview_cap = True
    async with Client(build_server(make_ctrl())) as c:
        await c.call_tool("enable", {})
        r = body(
            await c.call_tool(
                "measure_objects_multiview",
                {"label": "banana", "box_norm": [0.3, 0.4, 0.55, 0.6], "frame_id": 7, "views": 4},
            )
        )
        path, sent = armd.action_bodies[-1]
        assert path == "/api/v1/action/measure_multiview"
        assert sent == {
            "target": {"box_norm": [0.3, 0.4, 0.55, 0.6], "frame_id": 7},
            "label": "banana",
            "min_score": 0.3,
            "views": 4,
            "baseline_m": 0.08,
            "speed_scale": 0.3,
            "return_to_start": True,
        }
        assert r["kind"] == "measure_multiview" and r["state"] == "done"
        m = r["measurement"]
        assert m["method"] == "motion_stereo" and m["why"] is None
        assert m["objects"][0]["height_m"] == 0.037 and m["objects"][0]["centroid_m"] == [0.25, 0.02, 0.018]
        assert m["table_check"]["median_abs_mm"] == 1.4 and len(m["views"]) == 3
        assert m["objects"][0]["footprint_source"] is None, "an older armd: the footprint fields are None"
        fields = {"footprint_source": "seg_mask", "footprint_views": 3, "length_confidence": "medium"}
        armd.multiview_measurement["objects"][0].update({**fields, "width_confidence": "low"})
        o2 = body(await c.call_tool("measure_objects_multiview", {"label": "banana"}))["measurement"]["objects"][0]
        assert {k: o2[k] for k in fields} == fields and o2["width_confidence"] == "low"
        assert o2["height_m"] == 0.037
        bad = await c.call_tool("measure_objects_multiview", {"speed_scale": 0.8})
        assert bad.is_error
        await c.call_tool("measure_objects_multiview", {"label": "banana", "pose_refine": "aruco"})
        assert armd.action_bodies[-1][1]["pose_refine"] == "aruco"
        await c.call_tool(
            "measure_objects_multiview",
            {"box_norm": [0.3, 0.4, 0.55, 0.6], "frame_id": 7, "instance_id": "vis-42", "frame_seq": 1234},
        )
        sent = armd.action_bodies[-1][1]
        assert sent["generation"] == {"instance_id": "vis-42", "frame_seq": 1234} and "generation" not in sent["target"]
        assert (await c.call_tool("measure_objects_multiview", {"pose_refine": "markers"})).is_error
        assert "settle_min_s" not in armd.action_bodies[-1][1], "omitted unless given"
        await c.call_tool("measure_objects_multiview", {"label": "banana", "settle_min_s": 1.5})
        assert armd.action_bodies[-1][1]["settle_min_s"] == 1.5
        n = len(armd.action_bodies)
        for bad in (0.4, 3.5):
            assert (await c.call_tool("measure_objects_multiview", {"settle_min_s": bad})).is_error
        assert len(armd.action_bodies) == n
        assert body(await c.call_tool("measure_objects_multiview", {"frame_id": 3}))["code"] == "INVALID_ARGUMENT"
        armd.action_failure = ("TOO_FEW_POINTS", "12 points on the object (need 30)")
        err = body(await c.call_tool("measure_objects_multiview", {"label": "banana"}))
        armd.action_failure = None
        assert err["code"] == "TOO_FEW_POINTS" and "baseline_m" in err["hint"] and "12 points" in err["message"]


@pytest.mark.asyncio
async def test_measure_objects_multiview_needs_the_capability_and_a_sim_follower(armd, make_ctrl, camera_url):
    async with Client(build_server(make_ctrl())) as c:
        n = len(armd.action_bodies)
        err = body(await c.call_tool("measure_objects_multiview", {}))
        assert err["code"] == "UNSUPPORTED" and "measure_multiview" in err["message"]
        assert len(armd.action_bodies) == n
    armd.measure_multiview_cap = True
    http_calls: list = []
    client, _ = _wrap_armd_with_follower_and_trace(armd, {"follower": "b601-dm"}, http_calls)
    ctrl = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        auto_lease=False,
    )
    async with Client(build_server(ctrl)) as c:
        err = body(await c.call_tool("measure_objects_multiview", {}))
        assert err["code"] == "PERMISSION_DENIED" and "measure_objects_multiview" in err["message"]
        # the single-view estimate stays available, like detect
        assert body(await c.call_tool("measure_objects", {}))["count"] == 2
    assert all(not p.endswith("measure_multiview") for p, _ in armd.action_bodies)


def test_pcb_suction_sim_client_c1_c2_c4(monkeypatch):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from examples.scenes.pcb_suction import pcb_suction_fsm

    arm_called = []

    class _FailArm:
        def __init__(self, *args, **kwargs):
            arm_called.append((args, kwargs))
            raise AssertionError("Arm() must not be entered when simulation probe/reset fails")

    monkeypatch.setattr(pcb_suction_fsm, "Arm", _FailArm)

    recorded: list[tuple[str, str, Any]] = []
    routes: dict[tuple[str, str], tuple[int, Any]] = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _handle(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            payload = json.loads(raw.decode("utf-8")) if raw else None
            recorded.append((method, self.path, payload))
            status, body_obj = routes.get((method, self.path), (404, {"error": "not found"}))
            encoded = json.dumps(body_obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # C4 + C2: strip /api/v1/sandbox suffix, probe /api/v1/sandbox/state, preserve mode="wasm"
        routes[("GET", "/api/v1/sandbox/state")] = (200, {"mode": "wasm"})
        routes[("POST", "/api/v1/sandbox/activate")] = (200, {"ok": True})
        client = pcb_suction_fsm._SimClient(f"{base}/api/v1/sandbox/", service="auto")
        assert client.base_url == base
        assert client._is_armd is True
        assert client._sandbox_mode == "wasm"
        client.load_scene("pcb_suction", tool="suction")
        assert recorded == [
            ("GET", "/api/v1/sandbox/state", None),
            ("POST", "/api/v1/sandbox/activate", {"mode": "wasm", "scene": "pcb_suction", "tool": "suction"}),
        ]

        # C1 positive fallback: /api/v1/sandbox/state 404 -> probes /sim/state -> selects rebot-sim
        recorded.clear()
        routes.clear()
        routes[("GET", "/sim/state")] = (200, {"t": 0.0, "q": [0.0] * 6, "scene": "pcb_suction"})
        routes[("POST", "/sim/scene")] = (200, {"ok": True})
        sim_client = pcb_suction_fsm._SimClient(base, service="auto")
        assert sim_client._is_armd is False
        sim_client.load_scene("pcb_suction", tool="suction")
        assert [r[:2] for r in recorded] == [
            ("GET", "/api/v1/sandbox/state"),
            ("GET", "/sim/state"),
            ("POST", "/sim/scene"),
        ]

        # C1 negative: /sim/state returns HTTP 200 non-state JSON -> abort with 0 POSTs & 0 Arm() calls
        for bad_sim_payload in (
            {"error": "not rebot-sim"},
            {},
            {"t": True, "q": [], "scene": "pcb_suction"},
        ):
            recorded.clear()
            routes.clear()
            routes[("GET", "/sim/state")] = (200, bad_sim_payload)
            routes[("POST", "/sim/scene")] = (200, {})
            routes[("POST", "/sim/reset")] = (200, {})
            with pytest.raises(RuntimeError, match="Could not detect simulation backend"):
                pcb_suction_fsm._SimClient(base, service="auto")
            assert recorded == [
                ("GET", "/api/v1/sandbox/state", None),
                ("GET", "/sim/state", None),
            ]
            assert not any(m == "POST" for m, _, _ in recorded)

            recorded.clear()
            rc = pcb_suction_fsm.main(["--sim-url", base, "--sim-backend", "auto", "--reset-scene"])
            assert rc != 0
            assert recorded == [
                ("GET", "/api/v1/sandbox/state", None),
                ("GET", "/sim/state", None),
            ]
            assert not any(m == "POST" for m, _, _ in recorded)
            assert arm_called == []

        # C1 negative: both probes fail -> raises, sends 0 writes, main(--reset-scene) exits != 0, no Arm()
        recorded.clear()
        routes.clear()
        with pytest.raises(RuntimeError, match="Could not detect simulation backend"):
            pcb_suction_fsm._SimClient(base, service="auto")
        assert [r[:2] for r in recorded] == [("GET", "/api/v1/sandbox/state"), ("GET", "/sim/state")]
        assert all(m == "GET" for m, _, _ in recorded)

        recorded.clear()
        rc = pcb_suction_fsm.main(["--sim-url", base, "--sim-backend", "auto", "--reset-scene"])
        assert rc != 0
        assert all(m == "GET" for m, _, _ in recorded)
        assert arm_called == []

        # C1 negative: unreachable port 8765 must NOT guess armd
        with monkeypatch.context() as mp:
            import urllib.error

            def _refuse(*args, **kwargs):
                raise urllib.error.URLError("connection refused")

            mp.setattr(pcb_suction_fsm.urllib.request, "urlopen", _refuse)
            with pytest.raises(RuntimeError, match="Could not detect simulation backend"):
                pcb_suction_fsm._SimClient("http://127.0.0.1:8765", service="auto")

        # C2 negative: --sim-backend armd with probe failure or missing mode must abort with 0 writes & no Arm()
        for bad_state in [None, (200, {}), (200, {"mode": "invalid"})]:
            recorded.clear()
            routes.clear()
            if bad_state is not None:
                routes[("GET", "/api/v1/sandbox/state")] = bad_state
            with pytest.raises(RuntimeError, match="Failed to probe armd sandbox state"):
                pcb_suction_fsm._SimClient(f"{base}/api/v1/sandbox", service="armd")
            assert recorded == [("GET", "/api/v1/sandbox/state", None)]

            recorded.clear()
            rc = pcb_suction_fsm.main(["--sim-url", f"{base}/api/v1/sandbox", "--sim-backend", "armd", "--reset-scene"])
            assert rc != 0
            assert recorded == [("GET", "/api/v1/sandbox/state", None)]
            assert arm_called == []

        # Reset failure in explicit sim mode must also fail non-zero without entering Arm()
        recorded.clear()
        routes.clear()
        routes[("POST", "/sim/scene")] = (500, {"error": "boom"})
        rc = pcb_suction_fsm.main(["--sim-url", base, "--sim-backend", "sim", "--reset-scene"])
        assert rc != 0
        assert arm_called == []
    finally:
        srv.shutdown()
        srv.server_close()


def _make_asymmetric_binary_stl(scale: tuple[float, float, float] = (0.04, 0.02, 0.01)) -> bytes:
    """Build a valid asymmetric binary STL tetrahedron/wedge with distinct X/Y/Z extents."""
    import struct

    sx, sy, sz = scale
    # 4 asymmetric vertices (non-symmetric along X, Y, Z) -> 4 triangular faces
    v0 = (0.0, 0.0, 0.0)
    v1 = (sx, 0.0, 0.0)
    v2 = (0.2 * sx, sy, 0.0)
    v3 = (0.1 * sx, 0.3 * sy, sz)
    tris = [
        (v0, v2, v1),
        (v0, v1, v3),
        (v1, v2, v3),
        (v2, v0, v3),
    ]
    header = b"asymmetric_binary_stl".ljust(80, b"\x00")
    out = bytearray(header + struct.pack("<I", len(tris)))
    for p0, p1, p2 in tris:
        # Normal + 3 vertices + uint16 attribute byte count = 50 bytes
        out.extend(struct.pack("<12fH", 0.0, 0.0, 1.0, *p0, *p1, *p2, 0))
    return bytes(out)


@pytest.mark.asyncio
async def test_p1_2_custom_3d_pack_upload_mcp_and_scenes_client(armd, make_ctrl, tmp_path):
    import struct

    from rebot_companion.scenes.client import (
        SCENE_TOOL_MAX_MESH_BYTES,
        SCENE_TOOL_MAX_MESH_COUNT,
        SCENE_TOOL_MAX_TOTAL_BYTES,
        SCENE_TOOL_MAX_XML_BYTES,
        ArmdSandboxClient,
    )
    from rebot_companion.scenes.spec import scaffold_pack

    allowed_root = tmp_path / "allowed_packs"
    allowed_root.mkdir()
    outside_root = tmp_path / "outside_packs"
    outside_root.mkdir()

    stl_bytes = _make_asymmetric_binary_stl()
    stl_b64 = "base64:" + base64.b64encode(stl_bytes).decode("ascii")

    scene_manifest = {
        "id": "asym_block_scene",
        "name": "Asymmetric Block Scene",
        "version": "1.0.0",
        "world_xml": "world.xml",
        "robots": ["b601dm"],
        "default_tool": "default",
    }
    scene_xml = (
        '<mujoco model="asym_block_scene">'
        '<asset><mesh name="asym_part" file="part.stl"/></asset>'
        '<worldbody><body name="asym_part" pos="0.25 0.0 0.02">'
        '<geom type="mesh" mesh="asym_part"/>'
        "</body></worldbody></mujoco>"
    )
    tool_manifest = {
        "id": "asym_jaw_tool",
        "name": "Asymmetric Jaw Tool",
        "kind": "gripper",
        "tool_xml": "tool.xml",
        "robots": ["b601dm"],
        "tcp_offset": [0.0, 0.0, 0.0],
    }
    tool_xml = (
        '<mujoco model="asym_jaw_tool">'
        '<asset><mesh name="jaw_mesh" file="jaw.stl"/></asset>'
        '<worldbody><body name="finger_left"><geom type="mesh" mesh="jaw_mesh"/></body></worldbody>'
        "</mujoco>"
    )

    # Disk pack with asymmetric binary STL
    disk_scene_dir = scaffold_pack(allowed_root / "disk_asym_scene", kind="scene", pack_id="disk_asym_scene")
    (disk_scene_dir / "part.stl").write_bytes(stl_bytes)
    (disk_scene_dir / "world.xml").write_text(scene_xml, encoding="utf-8")

    disk_tool_dir = scaffold_pack(allowed_root / "disk_asym_tool", kind="tool", pack_id="disk_asym_tool")
    (disk_tool_dir / "jaw.stl").write_bytes(stl_bytes)
    (disk_tool_dir / "tool.xml").write_text(tool_xml, encoding="utf-8")

    # 1. --read-only excludes the new mutating upload tools
    ro_ctrl = make_ctrl(start=False, read_only=True, sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ro_ctrl, read_only=True)) as ro_client:
        ro_names = {t.name for t in (await ro_client.list_tools()).tools}
        assert "upload_scene_pack" not in ro_names
        assert "upload_tool_pack" not in ro_names
        assert "activate_sandbox" not in ro_names

    # 2. MCP tools: positive asymmetric binary STL upload (inline & pack_dir) + mutual exclusion + URDF + invalid STL
    ctrl = make_ctrl(start=False, sandbox_pack_roots=(allowed_root,))
    async with Client(build_server(ctrl)) as c:
        # 2a. Positive asymmetric binary STL scene & tool upload via inline_files and pack_dir
        res_scene_inline = await c.call_tool(
            "upload_scene_pack",
            {
                "pack_id": "asym_block_scene",
                "inline_files": {
                    "scene.json": json.dumps(scene_manifest),
                    "world.xml": scene_xml,
                    "part.stl": stl_b64,
                },
            },
        )
        assert not res_scene_inline.is_error, res_scene_inline.content
        assert body(res_scene_inline)["id"] == "asym_block_scene"
        assert armd.sandbox_stored_files["scenes"]["asym_block_scene"]["part.stl"] == stl_bytes

        res_tool_inline = await c.call_tool(
            "upload_tool_pack",
            {
                "pack_id": "asym_jaw_tool",
                "inline_files": {
                    "tool.json": json.dumps(tool_manifest),
                    "tool.xml": tool_xml,
                    "jaw.stl": stl_b64,
                },
            },
        )
        assert not res_tool_inline.is_error, res_tool_inline.content
        assert body(res_tool_inline)["id"] == "asym_jaw_tool"
        assert armd.sandbox_stored_files["tools"]["asym_jaw_tool"]["jaw.stl"] == stl_bytes

        res_scene_dir = await c.call_tool(
            "upload_scene_pack",
            {"pack_id": "disk_asym_scene", "pack_dir": str(disk_scene_dir)},
        )
        assert not res_scene_dir.is_error, res_scene_dir.content
        assert armd.sandbox_stored_files["scenes"]["disk_asym_scene"]["part.stl"] == stl_bytes

        res_tool_dir = await c.call_tool(
            "upload_tool_pack",
            {"pack_id": "disk_asym_tool", "pack_dir": str(disk_tool_dir)},
        )
        assert not res_tool_dir.is_error, res_tool_dir.content
        assert armd.sandbox_stored_files["tools"]["disk_asym_tool"]["jaw.stl"] == stl_bytes

        # 2b. Mutual exclusion: both or neither rejected on MCP boundary
        for tool_name, args in (
            ("upload_scene_pack", {"pack_id": "s_neither"}),
            (
                "upload_scene_pack",
                {
                    "pack_id": "disk_asym_scene",
                    "pack_dir": str(disk_scene_dir),
                    "inline_files": {"scene.json": "{}"},
                },
            ),
            ("upload_tool_pack", {"pack_id": "t_neither"}),
            (
                "upload_tool_pack",
                {
                    "pack_id": "disk_asym_tool",
                    "pack_dir": str(disk_tool_dir),
                    "inline_files": {"tool.json": "{}"},
                },
            ),
        ):
            bad_mx = await c.call_tool(tool_name, args)
            assert bad_mx.is_error is True
            payload_mx = body(bad_mx)
            assert payload_mx["code"] == "INVALID_ARGUMENT"
            assert "PACK_INPUT_MUTUALLY_EXCLUSIVE" in payload_mx["message"]

        # 2c. .urdf rejection via both inline_files and pack_dir
        urdf_dir = scaffold_pack(allowed_root / "urdf_scene", kind="scene", pack_id="urdf_scene")
        (urdf_dir / "robot.urdf").write_text("<robot name='r'/>", encoding="utf-8")

        for tool_name, args in (
            (
                "upload_scene_pack",
                {
                    "pack_id": "urdf_inline",
                    "inline_files": {
                        "scene.json": json.dumps({**scene_manifest, "id": "urdf_inline"}),
                        "world.xml": scene_xml,
                        "robot.urdf": "<robot name='r'/>",
                    },
                },
            ),
            (
                "upload_scene_pack",
                {"pack_id": "urdf_scene", "pack_dir": str(urdf_dir)},
            ),
            (
                "upload_tool_pack",
                {
                    "pack_id": "urdf_tool",
                    "inline_files": {
                        "tool.json": json.dumps({**tool_manifest, "id": "urdf_tool", "tool_xml": "claw.URDF"}),
                        "claw.URDF": "<robot name='claw'/>",
                    },
                },
            ),
        ):
            bad_urdf = await c.call_tool(tool_name, args)
            assert bad_urdf.is_error is True
            payload_urdf = body(bad_urdf)
            assert payload_urdf["code"] == "UNSUPPORTED_FORMAT"
            assert "URDF is not supported" in payload_urdf["message"]

        # 2d. Truncated / invalid binary & ASCII STL rejected (negative)
        truncated_stl = stl_bytes[:100]  # declares 4 triangles (284 bytes), truncated to 100
        too_short_stl = b"not-an-stl"
        zero_tri_stl = b"empty".ljust(80, b"\x00") + struct.pack("<I", 0)
        truncated_ascii_stl = b"solid broken\n  facet normal 0 0 1\n    outer loop\n      vertex 0 0 0\n"
        for bad_stl in (truncated_stl, too_short_stl, zero_tri_stl, truncated_ascii_stl):
            bad_stl_res = await c.call_tool(
                "upload_scene_pack",
                {
                    "pack_id": "bad_stl_scene",
                    "inline_files": {
                        "scene.json": json.dumps({**scene_manifest, "id": "bad_stl_scene"}),
                        "world.xml": scene_xml,
                        "part.stl": "base64:" + base64.b64encode(bad_stl).decode("ascii"),
                    },
                },
            )
            assert bad_stl_res.is_error is True
            assert body(bad_stl_res)["code"] == "INVALID_ARGUMENT"
            assert "bad_stl_scene" not in armd.sandbox_scenes

    # 3. Scenes Client (ArmdSandboxClient): pack_dir + inline_files + mutual exclusion + pre-flight checks
    posted: list[tuple[str, str, dict[str, Any]]] = []
    base_transport = armd.transport

    def tracing_transport(method, url, body_bytes, headers, timeout):
        if method == "POST":
            posted.append((method, url, json.loads(body_bytes.decode("utf-8")) if body_bytes else {}))
        return base_transport(method, url, body_bytes, headers, timeout)

    sandbox_client = ArmdSandboxClient(armd.url, transport=tracing_transport)

    # 3a. Positive: inline_files with raw bytes (encoded to base64 on the wire) + pack_dir
    res_cli_inline = sandbox_client.upload_scene_pack(
        "cli_asym_scene",
        inline_files={
            "scene.json": json.dumps({**scene_manifest, "id": "cli_asym_scene"}),
            "world.xml": scene_xml,
            "part.stl": stl_bytes,
        },
    )
    assert res_cli_inline["id"] == "cli_asym_scene"
    assert armd.sandbox_stored_files["scenes"]["cli_asym_scene"]["part.stl"] == stl_bytes
    assert posted[-1][2]["files"]["part.stl"]["encoding"] == "base64"

    res_cli_tool = sandbox_client.upload_tool_pack(
        "disk_asym_tool",
        pack_dir=disk_tool_dir,
    )
    assert res_cli_tool["id"] == "disk_asym_tool"
    assert armd.sandbox_stored_files["tools"]["disk_asym_tool"]["jaw.stl"] == stl_bytes

    # 3b. Mutual exclusion raises ValueError("PACK_INPUT_MUTUALLY_EXCLUSIVE") with 0 HTTP calls
    posts_before = len(posted)
    for fn in (
        lambda: sandbox_client.upload_scene_pack("s1"),
        lambda: sandbox_client.upload_scene_pack("disk_asym_scene", pack_dir=disk_scene_dir, inline_files={"a": "b"}),
        lambda: sandbox_client.upload_tool_pack("t1"),
        lambda: sandbox_client.upload_tool_pack("disk_asym_tool", pack_dir=disk_tool_dir, inline_files={"a": "b"}),
        lambda: sandbox_client.upload_scene(),
        lambda: sandbox_client.upload_tool(disk_tool_dir, inline_files={"a": "b"}),
    ):
        with pytest.raises(ValueError, match="PACK_INPUT_MUTUALLY_EXCLUSIVE"):
            fn()
    assert len(posted) == posts_before

    # 3c. URDF rejection via both pack_dir and inline_files
    for fn in (
        lambda: sandbox_client.upload_scene_pack("urdf_scene", pack_dir=urdf_dir),
        lambda: sandbox_client.upload_scene_pack(
            "urdf_cli",
            inline_files={
                "scene.json": json.dumps({**scene_manifest, "id": "urdf_cli"}),
                "world.xml": scene_xml,
                "model.urdf": "<robot/>",
            },
        ),
        lambda: sandbox_client.upload_tool_pack(
            "urdf_tool_cli",
            inline_files={
                "tool.json": json.dumps({**tool_manifest, "id": "urdf_tool_cli"}),
                "tool.xml": tool_xml,
                "gripper.urdf": "<robot/>",
            },
        ),
    ):
        with pytest.raises(ValueError, match="UNSUPPORTED_FORMAT"):
            fn()
    assert len(posted) == posts_before

    # 3d. Client pre-flight validation: pack_id regex, truncated STL, safe paths, symlink escape, and budgets
    # Invalid pack_id
    for bad_id in ("bad.id", "-leading", "", "a" * 65):
        with pytest.raises(ValueError):
            sandbox_client.upload_scene_pack(
                bad_id,
                inline_files={"scene.json": json.dumps(scene_manifest), "world.xml": scene_xml},
            )

    # Truncated binary STL
    with pytest.raises(ValueError, match="truncated"):
        sandbox_client.upload_scene_pack(
            "trunc_cli",
            inline_files={
                "scene.json": json.dumps({**scene_manifest, "id": "trunc_cli"}),
                "world.xml": scene_xml,
                "part.stl": stl_bytes[:100],
            },
        )

    # Unsafe paths (.., leading /, hidden segment)
    for bad_path in ("../evil.stl", "/abs.stl", ".hidden/part.stl"):
        with pytest.raises(ValueError):
            sandbox_client.upload_scene_pack(
                "bad_path_cli",
                inline_files={
                    "scene.json": json.dumps({**scene_manifest, "id": "bad_path_cli"}),
                    "world.xml": scene_xml,
                    bad_path: stl_bytes,
                },
            )

    # Symlink escape out of pack_dir
    sym_scene_dir = scaffold_pack(allowed_root / "sym_cli_scene", kind="scene", pack_id="sym_cli_scene")
    secret_file = outside_root / "secret.stl"
    secret_file.write_bytes(stl_bytes)
    (sym_scene_dir / "leak.stl").symlink_to(secret_file)
    with pytest.raises(ValueError, match="resolves outside pack directory"):
        sandbox_client.upload_scene_pack("sym_cli_scene", pack_dir=sym_scene_dir)

    # Budget: > 4 MiB per mesh
    oversize_mesh = b"big".ljust(80, b"\x00") + struct.pack("<I", 85_000) + (b"\x00" * (85_000 * 50))
    assert len(oversize_mesh) > SCENE_TOOL_MAX_MESH_BYTES
    with pytest.raises(ValueError, match="4 MiB"):
        sandbox_client.upload_scene_pack(
            "big_mesh_cli",
            inline_files={
                "scene.json": json.dumps({**scene_manifest, "id": "big_mesh_cli"}),
                "world.xml": scene_xml,
                "part.stl": oversize_mesh,
            },
        )

    # Budget: > 16 meshes
    many_meshes: dict[str, str | bytes] = {
        "scene.json": json.dumps({**scene_manifest, "id": "many_mesh_cli"}),
        "world.xml": scene_xml,
    }
    for idx in range(SCENE_TOOL_MAX_MESH_COUNT + 1):
        many_meshes[f"m_{idx}.stl"] = stl_bytes
    with pytest.raises(ValueError, match="16 mesh"):
        sandbox_client.upload_scene_pack("many_mesh_cli", inline_files=many_meshes)

    # Budget: > 512 KiB XML
    big_xml = "<mujoco><worldbody><!-- " + ("x" * (SCENE_TOOL_MAX_XML_BYTES + 100)) + " --></worldbody></mujoco>"
    with pytest.raises(ValueError, match="512 KiB"):
        sandbox_client.upload_scene_pack(
            "big_xml_cli",
            inline_files={
                "scene.json": json.dumps({**scene_manifest, "id": "big_xml_cli"}),
                "world.xml": big_xml,
            },
        )

    # Budget: > 10 MiB total decoded pack
    assert SCENE_TOOL_MAX_TOTAL_BYTES == 10 * 1024 * 1024
    chunk_3m = b"x" * (3 * 1024 * 1024)
    with pytest.raises(ValueError, match="limit"):
        sandbox_client.upload_scene_pack(
            "big_pack_cli",
            inline_files={
                "scene.json": json.dumps({**scene_manifest, "id": "big_pack_cli"}),
                "world.xml": scene_xml,
                "a.bin": chunk_3m,
                "b.bin": chunk_3m,
                "c.bin": chunk_3m,
                "d.bin": b"y" * (2 * 1024 * 1024),  # 11 MiB > 10 MiB
            },
        )

    assert len(posted) == posts_before  # All client pre-flight failures sent 0 HTTP requests


@pytest.mark.asyncio
async def test_p1_2_codex_r1_fixes_c1_through_c9(armd, make_ctrl, tmp_path, monkeypatch):
    import struct
    from pathlib import Path

    from rebot_companion.scenes.client import (
        SCENE_TOOL_MAX_TOTAL_BYTES,
        SCENE_TOOL_MAX_TOTAL_VERTICES,
        SCENE_TOOL_MAX_XML_BYTES,
        ArmdSandboxClient,
    )
    from rebot_companion.scenes.spec import scaffold_pack

    stl_bytes = _make_asymmetric_binary_stl()
    base_xml = '<mujoco><worldbody><body name="b"/></worldbody></mujoco>'
    base_scene = {
        "id": "r1_scene",
        "name": "R1 Scene",
        "world_xml": "world.xml",
        "robots": ["b601dm"],
    }

    posted: list[tuple[str, str, dict[str, Any]]] = []
    base_transport = armd.transport

    def tracing_transport(method, url, body_bytes, headers, timeout):
        if method == "POST":
            posted.append((method, url, json.loads(body_bytes.decode("utf-8")) if body_bytes else {}))
        return base_transport(method, url, body_bytes, headers, timeout)

    client = ArmdSandboxClient(armd.url, transport=tracing_transport)

    # C1: manifest.assets supports strings and objects with path/target/filename
    res_c1 = client.upload_scene_pack(
        "c1_assets_scene",
        inline_files={
            "scene.json": json.dumps(
                {
                    **base_scene,
                    "id": "c1_assets_scene",
                    "assets": [
                        "part.stl",
                        {"path": "sub/extra.obj"},
                        {"target": "tex.png"},
                        {"id": "cup", "filename": "cup.stl", "url": "https://example.com/cup.stl"},
                    ],
                }
            ),
            "world.xml": base_xml,
            "part.stl": stl_bytes,
            "sub/extra.obj": "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
        },
    )
    assert res_c1["id"] == "c1_assets_scene"

    # C6: ArmdSandboxClient preserves CLI --id override and rewrites manifest["id"]
    override_dir = scaffold_pack(tmp_path / "orig_dir", kind="scene", pack_id="orig_id")
    res_c6 = client.upload_scene(override_dir, pack_id="overridden_id")
    assert res_c6["id"] == "overridden_id"
    stored_manifest = json.loads(armd.sandbox_stored_files["scenes"]["overridden_id"]["scene.json"].decode("utf-8"))
    assert stored_manifest["id"] == "overridden_id"

    # C8: Two XMLs each <= 512 KiB (combined > 512 KiB) succeed; non-.xml world_xml > 512 KiB fails
    pad_300k = "<!-- " + ("a" * (300 * 1024)) + " -->"
    res_c8 = client.upload_scene_pack(
        "c8_two_xmls",
        inline_files={
            "scene.json": json.dumps({**base_scene, "id": "c8_two_xmls"}),
            "world.xml": f"<mujoco>{pad_300k}<worldbody/></mujoco>",
            "extra.xml": f"<mujocoinclude>{pad_300k}</mujocoinclude>",
        },
    )
    assert res_c8["id"] == "c8_two_xmls"

    # C5: Compiler meshdir + reference closure succeeds when files exist
    res_c5 = client.upload_scene_pack(
        "c5_closure_ok",
        inline_files={
            "scene.json": json.dumps({**base_scene, "id": "c5_closure_ok"}),
            "world.xml": (
                '<mujoco><compiler meshdir="meshes"/>'
                '<asset><mesh name="m" file="part.stl"/></asset>'
                '<worldbody><geom type="mesh" mesh="m"/></worldbody></mujoco>'
            ),
            "meshes/part.stl": stl_bytes,
        },
    )
    assert res_c5["id"] == "c5_closure_ok"

    posts_before = len(posted)

    # C2: <robot> / <urdf> root or nested <urdf> rejected with UNSUPPORTED_FORMAT (also non-.xml primary)
    for bad_xml_name, bad_xml_body in (
        ("world.xml", '<robot name="r"><link name="base"/></robot>'),
        ("world.xml", '<urdf name="r"/>'),
        ("world.xml", "<mujoco><worldbody/><urdf/></mujoco>"),
        ("world.mjcf", '<robot name="r"/>'),
    ):
        with pytest.raises(ValueError, match="UNSUPPORTED_FORMAT"):
            client.upload_scene_pack(
                "c2_urdf_xml",
                inline_files={
                    "scene.json": json.dumps({**base_scene, "id": "c2_urdf_xml", "world_xml": bad_xml_name}),
                    bad_xml_name: bad_xml_body,
                },
            )

    # Also verify MCP surfaces UNSUPPORTED_FORMAT for <robot> in world.xml
    ctrl = make_ctrl(start=False)
    async with Client(build_server(ctrl)) as c:
        mcp_urdf = await c.call_tool(
            "upload_scene_pack",
            {
                "pack_id": "c2_mcp_robot",
                "inline_files": {
                    "scene.json": json.dumps({**base_scene, "id": "c2_mcp_robot"}),
                    "world.xml": '<robot name="r"/>',
                },
            },
        )
        assert mcp_urdf.is_error is True
        assert body(mcp_urdf)["code"] == "UNSUPPORTED_FORMAT"

    # C3: Oversized file on disk / inline base64 fails BEFORE reading full file or calling b64decode
    oversize_file_dir = scaffold_pack(tmp_path / "oversize_dir", kind="scene", pack_id="oversize_dir")
    big_stl_path = oversize_file_dir / "huge.stl"
    with big_stl_path.open("wb") as fh:
        fh.seek(5 * 1024 * 1024)
        fh.write(b"\x00")
    orig_read_bytes = Path.read_bytes
    orig_open = Path.open

    def forbid_read_huge(self_path: Path):
        if self_path.name == "huge.stl":
            raise AssertionError("huge.stl must not be read into memory before size check")
        return orig_read_bytes(self_path)

    def forbid_open_huge(self_path: Path, *args, **kwargs):
        if self_path.name == "huge.stl":
            raise AssertionError("huge.stl must not be opened before size check")
        return orig_open(self_path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", forbid_read_huge)
    monkeypatch.setattr(Path, "open", forbid_open_huge)
    with pytest.raises(ValueError, match="4 MiB"):
        client.upload_scene_pack("oversize_dir", pack_dir=oversize_file_dir)
    monkeypatch.undo()

    import base64 as _b64

    def forbid_big_b64(*_a, **_kw):
        raise AssertionError("b64decode must not run on oversized base64 string")

    monkeypatch.setattr(_b64, "b64decode", forbid_big_b64)
    with pytest.raises(ValueError, match="limit"):
        client.upload_scene_pack(
            "c3_b64",
            inline_files={
                "scene.json": json.dumps({**base_scene, "id": "c3_b64"}),
                "world.xml": base_xml,
                "huge.bin": "base64:" + ("A" * (14 * 1024 * 1024)),
            },
        )
    monkeypatch.undo()

    # C4: Inline <mesh vertex="..."> counts toward 16-mesh limit and 150_000 vertex budget
    inline_17 = "".join(f'<mesh name="m{i}" vertex="0 0 0 1 0 0 0 1 0"/>' for i in range(17))
    with pytest.raises(ValueError, match="16 mesh"):
        client.upload_scene_pack(
            "c4_mesh_count",
            inline_files={
                "scene.json": json.dumps({**base_scene, "id": "c4_mesh_count"}),
                "world.xml": f"<mujoco><asset>{inline_17}</asset><worldbody/></mujoco>",
            },
        )

    # 50_001 triangles * 3 = 150_003 vertices > 150_000 (file size ~2.5 MB < 4 MiB per mesh)
    n_tris = (SCENE_TOOL_MAX_TOTAL_VERTICES // 3) + 1
    big_vertex_stl = b"verts".ljust(80, b"\x00") + struct.pack("<I", n_tris) + (b"\x00" * (n_tris * 50))
    with pytest.raises(ValueError, match="vertex limit"):
        client.upload_scene_pack(
            "c4_verts",
            inline_files={
                "scene.json": json.dumps({**base_scene, "id": "c4_verts"}),
                "world.xml": base_xml,
                "dense.stl": big_vertex_stl,
            },
        )

    # C5: Missing referenced mesh/texture/hfield/skin/model and unsafe compiler dir rejected
    for bad_xml in (
        '<mujoco><compiler meshdir="../outside"/><worldbody/></mujoco>',
        '<mujoco><asset><mesh name="m" file="missing.stl"/></asset><worldbody/></mujoco>',
        '<mujoco><asset><texture name="t" type="2d" file="missing.png"/></asset><worldbody/></mujoco>',
        '<mujoco><asset><hfield name="h" file="missing.png"/></asset><worldbody/></mujoco>',
        '<mujoco><asset><skin name="s" file="missing.skn"/></asset><worldbody/></mujoco>',
        '<mujoco><asset><model name="m" file="missing.xml"/></asset><worldbody/></mujoco>',
    ):
        with pytest.raises(ValueError):
            client.upload_scene_pack(
                "c5_bad",
                inline_files={
                    "scene.json": json.dumps({**base_scene, "id": "c5_bad"}),
                    "world.xml": bad_xml,
                },
            )

    # C7: Out-of-order ASCII STL and out-of-bounds OBJ face index rejected
    bad_ascii_stl = (
        "solid s\n"
        "  outer loop\n"
        "  facet normal 0 0 1\n"
        "    vertex 0 0 0\n"
        "    vertex 1 0 0\n"
        "    vertex 0 1 0\n"
        "  endloop\n"
        "  endfacet\n"
        "endsolid s\n"
    )
    with pytest.raises(ValueError, match="ASCII STL"):
        client.upload_scene_pack(
            "c7_stl",
            inline_files={
                "scene.json": json.dumps({**base_scene, "id": "c7_stl"}),
                "world.xml": base_xml,
                "part.stl": bad_ascii_stl,
            },
        )
    with pytest.raises(ValueError, match="out of bounds"):
        client.upload_scene_pack(
            "c7_obj",
            inline_files={
                "scene.json": json.dumps({**base_scene, "id": "c7_obj"}),
                "world.xml": base_xml,
                "part.obj": "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n",
            },
        )

    # C8: Manifest-selected primary XML with non-.xml suffix exceeding 512 KiB rejected
    big_mjcf = "<mujoco><worldbody><!-- " + ("x" * (SCENE_TOOL_MAX_XML_BYTES + 100)) + " --></worldbody></mujoco>"
    with pytest.raises(ValueError, match="512 KiB"):
        client.upload_scene_pack(
            "c8_mjcf",
            inline_files={
                "scene.json": json.dumps({**base_scene, "id": "c8_mjcf", "world_xml": "world.mjcf"}),
                "world.mjcf": big_mjcf,
            },
        )

    # C9: Pack within 10 MiB before pack_id rewrite that exceeds 10 MiB after pack_id rewrite is rejected
    manifest_small = json.dumps({"id": "a", "name": "A", "world_xml": "world.xml"})
    other_size = len(manifest_small.encode("utf-8")) + len(base_xml.encode("utf-8"))
    filler = b"x" * (SCENE_TOOL_MAX_TOTAL_BYTES - other_size - 5)
    with pytest.raises(ValueError, match="10 MiB"):
        client.upload_scene_pack(
            "b" * 64,
            inline_files={
                "scene.json": manifest_small,
                "world.xml": base_xml,
                "pad.bin": filler,
            },
        )

    assert len(posted) == posts_before
