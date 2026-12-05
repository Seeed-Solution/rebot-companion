"""Tests for ``Arm.motor_scan()``, ``ArmdClient.motor_scan()``, and MCP ``motor_scan``."""

from __future__ import annotations

import json
import threading
from typing import Any

import pytest
from fake_armd import FakeArmd
from http_mock import MockTransport, Request, Response
from websockets.sync.server import serve

import rebot
import rebot.arm as rebot_arm_mod
from rebot import Arm, ArmCommandRejected, ArmdClient, OperatorRequired, UnsupportedError

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402
from test_mcp_server import body, detector_transport  # noqa: E402
from test_snapshot import FakeCamera, load_messages  # noqa: E402

from rebot_companion import mcp_server as mcp_server_mod  # noqa: E402
from rebot_companion.mcp_server import Controller, build_server  # noqa: E402
from rebot_companion.snapshot import DetectionClient, VideoGrabber  # noqa: E402

PIN = "123456"

ROBSTRIDE_SCAN_PAYLOAD: dict[str, Any] = {
    "vendor": "robstride",
    "scan_kind": "robstride_type0",
    "profile_id": "rebot_b601_rs",
    "read_only": True,
    "torque_enabled": False,
    "doc_based_unqualified": True,
    "startup_notice": "Motor adapter not tested on hardware; torque state cannot be confirmed",
    "software_zero": {"supported": True, "reason": None},
    "hardware_zero": {"supported": False, "reason": "Requires factory CAN tool"},
    "watchdog_restore": {"supported": False, "reason": "Not exposed on Type 0 scan"},
    "joints": [
        {
            "joint": 1,
            "name": "joint1",
            "motor_id": 1,
            "responded": True,
            "model": "RS04",
            "firmware": None,
            "uid": "0102030405060708",
            "position_rad": 0.0123,
            "feedback_age_ms": 14,
            "temperature_c": 29.5,
            "voltage_v": 24.1,
            "error": None,
        }
    ],
}


class MotorScanHarness:
    """FakeArmd plus configurable HTTP handler for ``GET /api/v1/commissioning/motor_scan``."""

    def __init__(self, fake: FakeArmd) -> None:
        self.fake = fake
        self.url = fake.url
        self.scan_response: tuple[int, dict[str, Any] | None] = (200, json.loads(json.dumps(ROBSTRIDE_SCAN_PAYLOAD)))
        self.timeouts: list[float] = []
        self.scan_auth_headers: list[str | None] = []
        self.follower: str = "robstride"
        self.transport = self._wrap_transport()

    def _wrap_transport(self):
        base = self.fake.transport

        def transport(method: str, url: str, body_bytes: bytes | None, headers: dict, timeout: float):
            req = Request(method, url, body_bytes, headers)
            if method == "GET" and req.url.path == "/api/v1/commissioning/motor_scan":
                self.timeouts.append(timeout)
                auth_header = req.headers.get("authorization")
                self.scan_auth_headers.append(auth_header)
                token = self.fake.bearer(auth_header)
                if not self.fake.is_operator(token):
                    return Response(403, json=self.fake.op_required(req.url.path))
                status, payload = self.scan_response
                return Response(status, json=payload)
            if method == "GET" and req.url.path == "/api/v1/safety/describe":
                resp = base(method, url, body_bytes, headers, timeout)
                if resp.status_code == 200:
                    data = json.loads(resp.body.decode("utf-8"))
                    data["device"]["follower"] = self.follower
                    return Response(200, json=data)
                return resp
            return base(method, url, body_bytes, headers, timeout)

        return transport


@pytest.fixture
def scan_env(monkeypatch):
    monkeypatch.delenv("REBOT_OPERATOR_PIN", raising=False)
    monkeypatch.delenv("REBOT_OPERATOR_TOKEN", raising=False)
    fake = FakeArmd()
    fake.devplat = True
    ws_srv = serve(fake.handler, "127.0.0.1", 0)
    port = ws_srv.socket.getsockname()[1]
    threading.Thread(target=ws_srv.serve_forever, daemon=True).start()
    threading.Thread(target=fake.run_ticker, daemon=True).start()
    fake.url = f"http://127.0.0.1:{port}"
    fake.transport = MockTransport(fake.rest)
    fake.client = ArmdClient(fake.url, transport=fake.transport)
    harness = MotorScanHarness(fake)
    yield harness
    fake.stop()
    ws_srv.shutdown()


@pytest.fixture
def camera_url():
    cam = FakeCamera(load_messages(), repeat=True)
    server = serve(cam.handler, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}/"
    cam.stopped.set()
    server.shutdown()


def test_arm_motor_scan_returns_robstride_payload(scan_env: MotorScanHarness):
    # Direct ArmdClient call requires no WS connection or lease.
    client = ArmdClient(scan_env.url, transport=scan_env.transport)
    direct = client.motor_scan(timeout=2.5)
    assert direct == ROBSTRIDE_SCAN_PAYLOAD
    assert scan_env.timeouts == [2.5]
    assert scan_env.fake.ws_paths == []

    # Arm.motor_scan() forwards timeout and sends zero WS commands.
    with Arm(scan_env.url, transport=scan_env.transport, enable=False, park_on_exit=False) as arm:
        cmds_before = len(scan_env.fake.commands)
        res = arm.motor_scan(timeout=4.0)
        assert len(scan_env.fake.commands) == cmds_before

    assert res["vendor"] == "robstride"
    assert res["scan_kind"] == "robstride_type0"
    assert res["doc_based_unqualified"] is True
    assert res["software_zero"] == {"supported": True, "reason": None}
    assert res["hardware_zero"]["supported"] is False
    assert res["watchdog_restore"]["supported"] is False
    assert len(res["joints"]) == 1
    assert res["joints"][0]["model"] == "RS04"
    assert res["joints"][0]["uid"] == "0102030405060708"
    assert scan_env.timeouts == [2.5, 4.0]


@pytest.mark.parametrize(
    ("status", "payload", "expected_substr"),
    [
        (501, {"code": "UNSUPPORTED", "message": "FashionStar bus does not support motor_scan"}, "FashionStar"),
        (404, None, "update rebot-armd"),
        (405, {"error": "method not allowed"}, "method not allowed"),
        (422, {"code": "UNSUPPORTED", "message": "motor_scan disabled on this profile"}, "disabled"),
    ],
)
def test_arm_motor_scan_unsupported_raises_unsupported_error(
    scan_env: MotorScanHarness,
    status: int,
    payload: dict[str, Any] | None,
    expected_substr: str,
):
    scan_env.scan_response = (status, payload)
    with Arm(scan_env.url, transport=scan_env.transport, enable=False, park_on_exit=False) as arm:
        with pytest.raises(UnsupportedError) as exc_info:
            arm.motor_scan()
    assert exc_info.value.code == "UNSUPPORTED"
    assert expected_substr in exc_info.value.message


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("MOTOR_SCAN_ARMED", "cannot run motor_scan while torque is enabled"),
        ("MOTION_BUSY", "cannot run motor_scan while a motion is running"),
    ],
)
def test_arm_motor_scan_conflict_raises_arm_command_rejected(scan_env: MotorScanHarness, code: str, message: str):
    scan_env.scan_response = (409, {"code": code, "message": message})
    with Arm(scan_env.url, transport=scan_env.transport, enable=False, park_on_exit=False) as arm:
        with pytest.raises(ArmCommandRejected) as exc_info:
            arm.motor_scan()
    assert exc_info.value.code == code
    assert exc_info.value.status == 409
    assert message in exc_info.value.message


def test_arm_motor_scan_operator_auth(scan_env: MotorScanHarness):
    scan_env.fake.operator_pin = PIN

    # Without PIN: raises OperatorRequired without unlocking.
    with Arm(scan_env.url, transport=scan_env.transport, enable=False, park_on_exit=False) as arm:
        with pytest.raises(OperatorRequired) as exc_info:
            arm.motor_scan()
    assert exc_info.value.code == "OPERATOR_REQUIRED"
    assert "/api/v1/commissioning/motor_scan" in exc_info.value.message
    assert scan_env.fake.unlocks == []

    # With PIN: unlocks on demand on 403 OPERATOR_REQUIRED and retries once, then reuses token.
    with Arm(
        scan_env.url,
        transport=scan_env.transport,
        enable=False,
        park_on_exit=False,
        operator_pin=PIN,
    ) as arm:
        first = arm.motor_scan()
        second = arm.motor_scan()

    assert first == ROBSTRIDE_SCAN_PAYLOAD
    assert second == ROBSTRIDE_SCAN_PAYLOAD
    assert scan_env.fake.unlocks == [PIN]
    assert scan_env.scan_auth_headers[0] is None
    assert scan_env.scan_auth_headers[1] is None
    assert scan_env.scan_auth_headers[2] and scan_env.scan_auth_headers[2].startswith("Bearer ")
    assert scan_env.scan_auth_headers[3] == scan_env.scan_auth_headers[2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ctrl_kwargs", "server_kwargs"),
    [
        ({"read_only": True, "auto_lease": True}, {"read_only": True}),
        ({"read_only": False, "auto_lease": False}, {}),
        ({"read_only": False, "sim_only": True, "auto_lease": False}, {}),
    ],
)
async def test_mcp_motor_scan_registered_zero_ws_and_no_rebot_arm(
    scan_env: MotorScanHarness,
    camera_url: str,
    monkeypatch,
    ctrl_kwargs: dict[str, Any],
    server_kwargs: dict[str, Any],
):
    def forbid_arm(*args, **kwargs):
        raise AssertionError("MCP motor_scan must not construct rebot.Arm")

    monkeypatch.setattr(rebot, "Arm", forbid_arm)
    monkeypatch.setattr(rebot_arm_mod, "Arm", forbid_arm)
    assert not hasattr(mcp_server_mod, "Arm")

    client = ArmdClient(scan_env.url, transport=scan_env.transport)
    session_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def forbid_session(*args, **kwargs):
        session_calls.append((args, kwargs))
        raise AssertionError("MCP motor_scan must not open a WS session")

    monkeypatch.setattr(client, "session", forbid_session)

    ctrl = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(scan_env.url, transport=detector_transport()),
        client_id="rebot-mcp",
        **ctrl_kwargs,
    )
    ctrl.start()
    try:
        async with Client(build_server(ctrl, **server_kwargs)) as c:
            tool_names = {t.name for t in (await c.list_tools()).tools}
            assert "motor_scan" in tool_names

            res = await c.call_tool("motor_scan", {})
            assert not res.is_error, res.content
            assert body(res) == ROBSTRIDE_SCAN_PAYLOAD
    finally:
        ctrl.shutdown()

    assert session_calls == []
    assert scan_env.fake.ws_paths == []
    assert scan_env.fake.acquires == []
    assert scan_env.fake.commands == []


@pytest.mark.asyncio
async def test_mcp_motor_scan_error_mapping(scan_env: MotorScanHarness, camera_url: str):
    client = ArmdClient(scan_env.url, transport=scan_env.transport)
    ctrl = Controller(
        client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(scan_env.url, transport=detector_transport()),
        client_id="rebot-mcp",
        read_only=True,
    )
    ctrl.start()
    try:
        async with Client(build_server(ctrl, read_only=True)) as c:
            # UnsupportedError -> UNSUPPORTED
            scan_env.scan_response = (501, {"code": "UNSUPPORTED", "message": "FashionStar unsupported"})
            res_unsup = await c.call_tool("motor_scan", {})
            assert res_unsup.is_error
            err_unsup = body(res_unsup)
            assert err_unsup["code"] == "UNSUPPORTED"
            assert "FashionStar unsupported" in err_unsup["message"]
            assert err_unsup["safety_state"] == "Idle"

            # 409 MOTOR_SCAN_ARMED -> structured error payload
            scan_env.scan_response = (409, {"code": "MOTOR_SCAN_ARMED", "message": "arm is torqued; park first"})
            res_armed = await c.call_tool("motor_scan", {})
            assert res_armed.is_error
            err_armed = body(res_armed)
            assert err_armed["code"] == "MOTOR_SCAN_ARMED"
            assert err_armed["message"] == "arm is torqued; park first"
            assert err_armed["hint"]
            assert err_armed["safety_state"] == "Idle"

            # 403 OPERATOR_REQUIRED without PIN -> OPERATOR_REQUIRED
            scan_env.fake.operator_pin = PIN
            scan_env.scan_response = (200, ROBSTRIDE_SCAN_PAYLOAD)
            res_op = await c.call_tool("motor_scan", {})
            assert res_op.is_error
            err_op = body(res_op)
            assert err_op["code"] == "OPERATOR_REQUIRED"
            assert err_op["hint"]
    finally:
        ctrl.shutdown()

    assert scan_env.fake.ws_paths == []
    assert scan_env.fake.acquires == []
