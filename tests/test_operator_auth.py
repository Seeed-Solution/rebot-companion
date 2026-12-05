"""Operator unlock (armd operator auth): REST header injection, WS ``auth`` hand-over, expiry retry,
OperatorRequired without a PIN. Runs against the in-process fake armd (``operator_pin`` knob)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from fake_armd import open_arm
from http_mock import MockTransport, Response

from rebot import Arm, ArmCommandRejected, OperatorRequired, UnsupportedError
from rebot._auth import OperatorAuth
from rebot._http import request
from rebot.client import ArmdClient
from rebot.detection import DetectionClient

PIN = "123456"


@pytest.fixture
def op_armd(armd, monkeypatch):
    monkeypatch.delenv("REBOT_OPERATOR_PIN", raising=False)
    armd.devplat = True
    armd.operator_pin = PIN
    armd.detections = [[0.5, 0.5, 0.2, 0.2, 0.9, "cup"]]
    return armd


def bearer_calls(armd, path):
    return [h for m, p, h in armd.rest_auth if p == path]


# ---- _http ---------------------------------------------------------------


def test_http_request_passes_extra_headers():
    seen = {}

    def handler(req):
        seen.update(req.headers)
        return Response(200, json={})

    t = MockTransport(handler)
    request("POST", "http://x/api", json={"a": 1}, headers={"Authorization": "Bearer t"}, transport=t)
    assert seen["authorization"] == "Bearer t"
    assert seen["content-type"] == "application/json" and seen["accept"] == "application/json"


# ---- REST / detector -----------------------------------------------------


def test_detect_without_pin_raises_operator_required(op_armd):
    with open_arm(op_armd, enable=False, park_on_exit=False) as arm:
        with pytest.raises(OperatorRequired) as ei:
            arm.detect()
    err = ei.value
    assert err.code == "OPERATOR_REQUIRED"
    assert "/api/v1/detection/trigger" in err.message and "REBOT_OPERATOR_PIN" in err.message
    assert op_armd.unlocks == []


def test_detect_with_pin_unlocks_once_and_sends_bearer(op_armd):
    with open_arm(op_armd, enable=False, park_on_exit=False, operator_pin=PIN) as arm:
        dets = arm.detect()
        assert [d.label for d in dets] == ["cup"]
        arm.detect()
        assert op_armd.unlocks == [PIN]  # one unlock serves both calls
        trig = bearer_calls(op_armd, "/api/v1/detection/trigger")
        assert trig[0] is None and all(h and h.startswith("Bearer ") for h in trig[1:])
        # every REST call after the unlock carries the token (header injection on the client too)
        arm.state()
        arm.client.get_observation()
        assert bearer_calls(op_armd, "/api/v1/observation")[-1].startswith("Bearer ")
        assert arm.auth_status()["role"] == "operator"


def test_pin_from_environment(op_armd, monkeypatch):
    monkeypatch.setenv("REBOT_OPERATOR_PIN", PIN)
    with open_arm(op_armd, enable=False, park_on_exit=False) as arm:
        assert [d.label for d in arm.detect()] == ["cup"]
    assert op_armd.unlocks == [PIN]


def test_explicit_unlock_lock_and_status(op_armd):
    with open_arm(op_armd, enable=False, park_on_exit=False) as arm:
        assert arm.auth_status() == {"auth_enforced": True, "role": "program", "expires_in_s": None}
        out = arm.unlock(PIN)
        assert out["role"] == "operator" and out["expires_in_s"] == 1800 and "token" not in out
        st = arm.auth_status()
        assert st["role"] == "operator" and st["expires_in_s"] > 1700
        arm.detect()  # no further unlock needed
        assert op_armd.unlocks == [PIN]
        arm.lock()
        assert arm.auth_status()["role"] == "program"
        assert op_armd.op_sessions == {}  # revoked on armd
        # a PIN given only to unlock() is forgotten by lock() (merge decision: main's lock semantics); a
        # configured operator_pin keeps unlocking on demand (test_lock_keeps_configured_pin)
        with pytest.raises(OperatorRequired):
            arm.detect()
        assert op_armd.unlocks == [PIN]
        arm.unlock(PIN)
        arm.detect()
        assert op_armd.unlocks == [PIN, PIN]


def test_lock_keeps_configured_pin(op_armd):
    with open_arm(op_armd, enable=False, park_on_exit=False, operator_pin=PIN) as arm:
        arm.detect()
        arm.lock()
        assert arm.auth_status()["role"] == "program"
        arm.detect()  # the configured PIN unlocks again on demand
        assert op_armd.unlocks == [PIN, PIN]


def test_wrong_pin_raises_invalid_pin(op_armd):
    with open_arm(op_armd, enable=False, park_on_exit=False, operator_pin="000000") as arm:
        with pytest.raises(ArmCommandRejected) as ei:
            arm.detect()
    assert ei.value.code == "INVALID_PIN"


def test_server_side_expiry_reunlocks_once(op_armd):
    with open_arm(op_armd, enable=False, park_on_exit=False, operator_pin=PIN) as arm:
        arm.detect()
        op_armd.op_sessions.clear()  # armd forgot / expired the session
        arm.detect()
        assert op_armd.unlocks == [PIN, PIN]


def test_client_side_expiry_unlocks_before_sending(op_armd, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("rebot._auth.time", SimpleNamespace(monotonic=lambda: now[0]))
    with open_arm(op_armd, enable=False, park_on_exit=False, operator_pin=PIN) as arm:
        arm.unlock()
        assert not arm.client.auth.expired
        assert arm.client.auth.token is not None
        arm.detect()
        assert op_armd.unlocks == [PIN]  # valid token reused without re-unlocking

        now[0] += 1800.0  # past expires_in_s minus the margin
        assert arm.client.auth.expired
        assert arm.client.auth.token is None
        n = len(op_armd.op_rejects)
        arm.detect()
        assert op_armd.unlocks == [PIN, PIN]
        assert len(op_armd.op_rejects) == n  # refreshed before the call, no 403 round trip
        assert not arm.client.auth.expired
        assert arm.client.auth.token is not None


def test_operator_auth_custom_clock():
    now = [500.0]
    unlock_count = 0
    seen_auth_headers = []

    def handler(req):
        nonlocal unlock_count
        if req.url.path == "/api/v1/auth/unlock":
            unlock_count += 1
            return Response(200, json={"role": "operator", "token": f"tok-{unlock_count}", "expires_in_s": 60})
        seen_auth_headers.append(req.headers.get("authorization"))
        return Response(200, json={"ok": True})

    t = MockTransport(handler)
    auth = OperatorAuth("http://127.0.0.1:8765", pin=PIN, transport=t, clock=lambda: now[0])
    auth.unlock()
    assert not auth.expired
    assert auth.token == "tok-1"

    now[0] = 554.9  # just before 500 + (60 - 5) = 555.0
    assert not auth.expired
    assert auth.token == "tok-1"
    assert auth.headers() == {"Authorization": "Bearer tok-1"}

    now[0] = 555.0  # at expiry threshold (60 - 5 s margin)
    assert auth.expired
    assert auth.token is None
    assert auth.headers() == {}

    res = auth.call(lambda hdrs: request("GET", "http://127.0.0.1:8765/api/v1/test", transport=t, headers=hdrs), "test")
    assert res.status_code == 200
    assert unlock_count == 2
    assert seen_auth_headers == ["Bearer tok-2"]
    assert not auth.expired
    assert auth.token == "tok-2"


def test_still_refused_after_unlock_raises(op_armd, monkeypatch):
    with open_arm(op_armd, enable=False, park_on_exit=False, operator_pin=PIN) as arm:
        monkeypatch.setattr(op_armd, "is_operator", lambda token: False)
        with pytest.raises(OperatorRequired, match="after a successful unlock"):
            arm.detect()
        assert op_armd.unlocks == [PIN]  # no loop


def test_armd_without_auth_enforcement(armd, monkeypatch):
    monkeypatch.delenv("REBOT_OPERATOR_PIN", raising=False)
    armd.detections = [[0.5, 0.5, 0.2, 0.2, 0.9, "cup"]]
    with open_arm(armd, enable=False, park_on_exit=False, operator_pin=PIN) as arm:
        assert arm.detect()  # never asked to unlock
        assert armd.unlocks == []
        assert arm.unlock()["auth_enforced"] is False
        assert arm.auth_status()["auth_enforced"] is False
        armd.auth_routes = False  # pre-auth armd
        with pytest.raises(UnsupportedError):
            arm.unlock()
        with pytest.raises(UnsupportedError):  # auth_status on a 404 (merge decision: main's behaviour)
            arm.auth_status()


def test_unlock_without_any_pin(op_armd):
    with open_arm(op_armd, enable=False, park_on_exit=False) as arm:
        with pytest.raises(OperatorRequired, match="REBOT_OPERATOR_PIN"):
            arm.unlock()


def test_token_not_in_repr_or_logs(op_armd, caplog):
    caplog.set_level(logging.DEBUG)
    with open_arm(op_armd, enable=False, park_on_exit=False, operator_pin=PIN) as arm:
        arm.detect()
        token = arm.client.auth.token
        assert token and token in op_armd.op_sessions
        text = repr(arm.client.auth) + repr(arm.client) + repr(arm.detector.auth)
        assert token not in text and PIN not in text
    assert token not in caplog.text and PIN not in caplog.text


def test_detection_client_shares_auth():
    calls = []

    def handler(req):
        calls.append((req.url.path, req.headers.get("authorization")))
        if req.url.path == "/api/v1/auth/unlock":
            return Response(200, json={"role": "operator", "token": "tok", "expires_in_s": 60})
        if req.url.path == "/api/v1/vision/mode":
            return Response(200, json={"per_request_pipelines": False})
        if req.headers.get("authorization") != "Bearer tok":
            return Response(403, json={"error": "operator_required", "code": "OPERATOR_REQUIRED", "message": "x"})
        return Response(200, json={"frame_id": 1, "ts_ms": 1, "detections": []})

    t = MockTransport(handler)
    # loopback URL: credentials over plain http:// to another host need allow_insecure_operator_auth
    client = ArmdClient("http://127.0.0.1:8765", transport=t, operator_pin=PIN)
    det = DetectionClient("http://127.0.0.1:8765", transport=t, auth=client.auth)
    client.unlock()
    assert det.detect_once(wait_ms=0)["frame_id"] == 1
    assert ("/api/v1/detection/trigger", "Bearer tok") in calls
    assert isinstance(det.auth, OperatorAuth) and det.auth is client.auth


# ---- WebSocket -------------------------------------------------------------


def test_ws_command_without_pin_raises_operator_required(op_armd):
    with open_arm(op_armd, park_on_exit=False) as arm:
        with pytest.raises(OperatorRequired) as ei:
            arm.save_pose("scan")
    assert ei.value.code == "OPERATOR_REQUIRED" and "/api/v1/poses/save" in ei.value.message
    assert "scan" not in op_armd.poses


def test_ws_command_with_pin_unlocks_hands_token_and_retries(op_armd):
    with open_arm(op_armd, park_on_exit=False, operator_pin=PIN) as arm:
        arm.save_pose("scan")
        assert "scan" in op_armd.poses
        assert op_armd.unlocks == [PIN]
        assert op_armd.auth_msgs and op_armd.auth_msgs[-1]["token"] == "<set>"
        assert op_armd.op_rejects == ["/api/v1/poses/save"]  # one refusal, then the retry passed
        n_auth = len(op_armd.auth_msgs)
        arm.save_pose("bin_a")  # same socket keeps the session: no new auth message
        assert len(op_armd.auth_msgs) == n_auth and "bin_a" in op_armd.poses


def test_ws_upgrade_carries_token_after_explicit_unlock(op_armd):
    client = ArmdClient(op_armd.url, transport=op_armd.transport, operator_pin=PIN)
    client.unlock()
    with client.session(client_id="op-test") as s:
        s.torque(True)
        s.save_pose("scan")
    assert op_armd.auth_msgs == []  # the token came with the upgrade request
    assert op_armd.op_rejects == []


def test_ws_expired_session_reunlocks_and_resends_auth(op_armd):
    with open_arm(op_armd, park_on_exit=False, operator_pin=PIN) as arm:
        arm.unlock()
        arm.save_pose("scan")
        op_armd.op_sessions.clear()
        arm.save_pose("bin_a")
        assert "bin_a" in op_armd.poses
        assert op_armd.unlocks == [PIN, PIN]
        assert op_armd.auth_msgs[-1]["token"] == "<set>"


def test_ws_lock_hands_null_token(op_armd):
    with open_arm(op_armd, park_on_exit=False) as arm:
        arm.unlock(PIN)
        arm.save_pose("scan")
        arm.lock()
        assert op_armd.auth_msgs[-1]["token"] is None
        assert op_armd.conn_tokens and all(t is None for t in op_armd.conn_tokens.values())


def test_arm_signature_has_operator_pin():
    import inspect

    assert "operator_pin" in inspect.signature(Arm).parameters
