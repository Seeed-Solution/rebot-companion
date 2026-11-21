"""Large request bodies to operator-only endpoints with an operator PIN.

armd's auth middleware answers 403 ``OPERATOR_REQUIRED`` before it reads the body and closes the connection.
A client that is still writing a large body gets EPIPE / ECONNRESET and never sees the 403. These tests run
the real socket transport against a TCP server that behaves that way.
"""

from __future__ import annotations

import json
import socket
import threading
from typing import Any

import pytest

from rebot.client import ArmdClient
from rebot_companion.scenes.client import ArmdSandboxClient

PIN = "123456"
TOKEN = "tok-large-body"
BIG = 16 * 1024 * 1024  # larger than loopback socket buffers, so the write blocks until the server closes
DRAIN_LIMIT = 1024 * 1024  # bodies up to this size are read before the 403 (the small-body case)
OPERATOR_PATHS = ("/api/v1/sandbox/policies", "/api/v1/episodes/import")


class ClosingArmd:
    """armd stand-in: operator-only POST/DELETE without a valid token -> 403 and close, body unread."""

    def __init__(self, enforced: bool = True) -> None:
        self.enforced = enforced
        self.calls: list[tuple[str, str, bool]] = []  # (method, path, had valid token)
        self.delete_status: tuple[int, dict] | None = None
        self.lock = threading.Lock()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}"
        self._stop = False
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self._stop = True
        try:
            self.sock.close()
        except OSError:
            pass

    def paths(self) -> list[str]:
        with self.lock:
            return [f"{m} {p}" for m, p, _ in self.calls]

    def _serve(self) -> None:
        while not self._stop:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    @staticmethod
    def _reply(conn: socket.socket, status: int, body: Any) -> None:
        data = json.dumps(body).encode()
        head = (
            f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n"
            "Connection: close\r\n\r\n"
        ).encode()
        try:
            conn.sendall(head + data)
        except OSError:
            pass

    def _handle(self, conn: socket.socket) -> None:
        try:
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf += chunk
            head, rest = buf.split(b"\r\n\r\n", 1)
            lines = head.decode("latin-1").split("\r\n")
            method, target = lines[0].split(" ")[:2]
            path = target.split("?", 1)[0]
            headers = {}
            for line in lines[1:]:
                k, _, v = line.partition(":")
                headers[k.strip().lower()] = v.strip()
            length = int(headers.get("content-length") or 0)
            authed = headers.get("authorization") == f"Bearer {TOKEN}"
            with self.lock:
                self.calls.append((method, path, authed))

            def read_body() -> bytes:
                data = bytearray(rest)
                while len(data) < length:
                    chunk = conn.recv(min(1 << 20, length - len(data)))
                    if not chunk:
                        break
                    data += chunk
                return bytes(data)

            if method == "GET" and path == "/api/v1/auth/status":
                role = "operator" if authed else "program"
                self._reply(conn, 200, {"auth_enforced": self.enforced, "role": role, "expires_in_s": None})
                return
            if method == "POST" and path == "/api/v1/auth/unlock":
                pin = json.loads(read_body() or b"{}").get("pin")
                if not self.enforced:
                    self._reply(conn, 200, {"role": "operator", "expires_in_s": None})
                elif pin == PIN:
                    self._reply(conn, 200, {"token": TOKEN, "expires_in_s": 1800})
                else:
                    self._reply(conn, 403, {"code": "INVALID_PIN", "message": "wrong PIN"})
                return
            operator_only = path in OPERATOR_PATHS or (method == "DELETE" and path.startswith(OPERATOR_PATHS[0]))
            if operator_only and self.enforced and not authed:
                if length <= DRAIN_LIMIT:
                    read_body()
                self._reply(conn, 403, {"code": "OPERATOR_REQUIRED", "message": "operator unlock required"})
                return  # close without reading a large body: the kernel answers further data with RST
            body = read_body()
            if method == "DELETE" and self.delete_status is not None:
                status, reply = self.delete_status
                self._reply(conn, status, reply)
                return
            self._reply(conn, 200, {"id": "ok", "received": len(body)})
        finally:
            try:
                conn.close()
            except OSError:
                pass


@pytest.fixture
def closing_armd(monkeypatch):
    monkeypatch.delenv("REBOT_OPERATOR_PIN", raising=False)
    monkeypatch.delenv("REBOT_OPERATOR_TOKEN", raising=False)
    srv = ClosingArmd()
    yield srv
    srv.close()


def _big_payload(size: int = BIG) -> dict:
    return {"id": "pol_big", "files": {"model.onnx": {"encoding": "base64", "data": "A" * size}}}


def test_sandbox_large_upload_with_pin_unlocks_before_the_body(closing_armd):
    client = ArmdSandboxClient(closing_armd.url, operator_pin=PIN, timeout=30.0)
    res = client._request("POST", "/api/v1/sandbox/policies", _big_payload())
    assert res["id"] == "ok" and res["received"] > BIG
    calls = closing_armd.calls
    assert ("POST", "/api/v1/sandbox/policies", True) in calls
    assert ("POST", "/api/v1/auth/unlock", False) in calls
    assert sum(1 for m, p, _ in calls if p == "/api/v1/sandbox/policies") == 1  # the body went out once


def test_armd_client_large_request_with_pin_unlocks_before_the_body(closing_armd):
    client = ArmdClient(closing_armd.url, operator_pin=PIN, timeout_sec=30.0)
    res = client.request("POST", "/api/v1/sandbox/policies", json=_big_payload())
    assert res.status == 200
    assert closing_armd.paths()[-1] == "POST /api/v1/sandbox/policies"
    assert closing_armd.calls[-1][2] is True


def test_episode_import_large_body_with_pin(closing_armd, monkeypatch):
    client = ArmdClient(closing_armd.url, operator_pin=PIN, timeout_sec=30.0)
    monkeypatch.setattr(client, "require_teach", lambda *a, **k: None)  # the fake serves no schema
    reply = client.import_episode(b"P" * BIG, {"id": "ep1"}, timeout=30.0)
    assert reply["id"] == "ok"
    assert closing_armd.calls[-1] == ("POST", "/api/v1/episodes/import", True)


def test_large_body_without_enforcement_does_not_unlock(closing_armd):
    closing_armd.enforced = False
    client = ArmdSandboxClient(closing_armd.url, operator_pin=PIN, timeout=30.0)
    res = client._request("POST", "/api/v1/sandbox/policies", _big_payload())
    assert res["id"] == "ok"
    assert "POST /api/v1/auth/unlock" not in closing_armd.paths()
    assert closing_armd.paths() == ["GET /api/v1/auth/status", "POST /api/v1/sandbox/policies"]


def test_small_body_stays_lazy(closing_armd):
    client = ArmdSandboxClient(closing_armd.url, operator_pin=PIN, timeout=10.0)
    res = client._request("POST", "/api/v1/sandbox/policies", _big_payload(1000))
    assert res["id"] == "ok"
    assert closing_armd.paths() == [
        "POST /api/v1/sandbox/policies",
        "POST /api/v1/auth/unlock",
        "POST /api/v1/sandbox/policies",
    ]
    assert [a for _, _, a in closing_armd.calls] == [False, False, True]


# ---- retry after a failed send (scripted transport) -------------------------------------------------------


class ScriptedTransport:
    """Transport whose operator-only POST without the token fails like armd closing after its 403."""

    def __init__(self, error: type = None, enforced: Any = True) -> None:
        from rebot import _http

        self._http = _http
        self.error = error or _http.HttpSendError
        self.enforced = enforced
        self.calls: list[tuple[str, str, bool]] = []
        self.accept_unauthed = False

    def __call__(self, method, url, body, headers, timeout):
        path = url.split("://", 1)[1].split("/", 1)[1]
        path = "/" + path.split("?", 1)[0]
        authed = headers.get("Authorization") == f"Bearer {TOKEN}"
        self.calls.append((method, path, authed))
        resp = self._http.HttpResponse
        if path == "/api/v1/auth/status":
            return resp(200, json.dumps({"auth_enforced": self.enforced, "role": "program"}).encode())
        if path == "/api/v1/auth/unlock":
            return resp(200, json.dumps({"token": TOKEN, "expires_in_s": 1800}).encode())
        if not authed and not self.accept_unauthed:
            raise self.error(f"cannot send to {url}: [Errno 32] Broken pipe")
        return resp(200, b'{"id": "ok"}')


def test_send_error_unlocks_and_retries_once():
    t = ScriptedTransport(enforced=False)  # armd reports no enforcement, then closes anyway: retry path
    client = ArmdSandboxClient("http://127.0.0.1:1", operator_pin=PIN, transport=t)
    assert client._request("POST", "/api/v1/sandbox/policies", _big_payload(100_000))["id"] == "ok"
    assert [(m, p) for m, p, _ in t.calls] == [
        ("GET", "/api/v1/auth/status"),
        ("POST", "/api/v1/sandbox/policies"),
        ("POST", "/api/v1/auth/unlock"),
        ("POST", "/api/v1/sandbox/policies"),
    ]
    assert t.calls[-1][2] is True


def test_send_error_on_a_small_body_also_retries():
    t = ScriptedTransport()
    client = ArmdClient("http://127.0.0.1:1", operator_pin=PIN, transport=t)
    assert client.request("POST", "/api/v1/sandbox/policies", json={"id": "x"}).status == 200
    assert [p for _, p, _ in t.calls] == ["/api/v1/sandbox/policies", "/api/v1/auth/unlock", "/api/v1/sandbox/policies"]


def test_send_error_without_pin_is_not_retried():
    from rebot_companion.scenes.client import SimClientError

    t = ScriptedTransport()
    client = ArmdSandboxClient("http://127.0.0.1:1", transport=t)
    with pytest.raises(SimClientError, match="Broken pipe"):
        client._request("POST", "/api/v1/sandbox/policies", _big_payload(100_000))
    assert [p for _, p, _ in t.calls] == ["/api/v1/sandbox/policies"]


def test_other_connection_errors_are_not_retried():
    from rebot import _http

    t = ScriptedTransport(error=_http.HttpError)  # e.g. the connection dropped while reading the response
    client = ArmdClient("http://127.0.0.1:1", operator_pin=PIN, transport=t)
    with pytest.raises(_http.HttpError):
        client.request("POST", "/api/v1/sandbox/policies", json={"id": "x"})
    assert [p for _, p, _ in t.calls] == ["/api/v1/sandbox/policies"]


def test_send_error_after_a_proactive_unlock_is_not_retried():
    from rebot import _http

    class Revoked(ScriptedTransport):
        def __call__(self, method, url, body, headers, timeout):
            if "/sandbox/" in url:
                self.calls.append((method, "/api/v1/sandbox/policies", True))
                raise _http.HttpSendError("cannot send: [Errno 104] Connection reset by peer")
            return super().__call__(method, url, body, headers, timeout)

    t = Revoked()
    client = ArmdClient("http://127.0.0.1:1", operator_pin=PIN, transport=t)
    with pytest.raises(_http.HttpSendError):
        client.request("POST", "/api/v1/sandbox/policies", json=_big_payload(100_000))
    assert [p for _, p, _ in t.calls] == ["/api/v1/auth/status", "/api/v1/auth/unlock", "/api/v1/sandbox/policies"]


def test_not_enforced_is_remembered():
    t = ScriptedTransport(enforced=False)
    t.accept_unauthed = True
    client = ArmdClient("http://127.0.0.1:1", operator_pin=PIN, transport=t)
    for _ in range(2):
        assert client.request("POST", "/api/v1/sandbox/policies", json=_big_payload(100_000)).status == 200
    assert [p for _, p, _ in t.calls] == [
        "/api/v1/auth/status",
        "/api/v1/sandbox/policies",
        "/api/v1/sandbox/policies",
    ]
