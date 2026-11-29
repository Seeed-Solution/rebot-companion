"""Tests for armd boot_id tracking and ARMD_RESTARTED detection."""

from __future__ import annotations

import contextlib
import json
import threading
import time

import pytest
from websockets.sync.server import serve

from rebot import ArmdClient, ArmdRestarted, RebotError
from rebot._http import HttpResponse, Transport


class _NoopTransport(Transport):
    def __call__(self, method, url, body=None, headers=None, timeout=5.0):
        return HttpResponse(status=404, headers={}, body=b"{}")


def _obs_frame(boot_id: str | None) -> str:
    payload = {
        "timestamp": 1.0,
        "positions": [0.0] * 7,
        "velocities": [0.0] * 7,
        "torques": [0.0] * 7,
        "temperatures": [25.0] * 7,
        "is_torqued": False,
        "safety_state": "Idle",
        "epoch_id": 1,
    }
    if boot_id is not None:
        payload["boot_id"] = boot_id
    return json.dumps(payload)


@contextlib.contextmanager
def _boot_ws_server(boot_ids: list[str | None]):
    received_types: list[list[str]] = []
    conn_idx = 0
    lock = threading.Lock()

    def handler(ws):
        nonlocal conn_idx
        with lock:
            idx = min(conn_idx, len(boot_ids) - 1)
            conn_idx += 1
            boot_id = boot_ids[idx]
            conn_msgs: list[str] = []
            received_types.append(conn_msgs)

        ws.send(_obs_frame(boot_id))
        try:
            while True:
                try:
                    raw = ws.recv(timeout=0.05)
                except TimeoutError:
                    ws.send(_obs_frame(boot_id))
                    continue
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind:
                    conn_msgs.append(kind)
                if kind == "acquire_lease":
                    reply = {
                        "type": "lease_granted",
                        "seq": msg["seq"],
                        "generation": 1,
                        "client_id": msg.get("client_id", ""),
                    }
                    if boot_id is not None:
                        reply["boot_id"] = boot_id
                    ws.send(json.dumps(reply))
                elif kind == "release_lease":
                    ws.send(json.dumps({"type": "lease_released", "generation": msg.get("generation", 1)}))
                elif kind == "heartbeat":
                    ws.send(_obs_frame(boot_id))
        except Exception:
            pass

    server = serve(handler, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.socket.getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}", received_types
    finally:
        server.shutdown()
        thread.join(timeout=2)


def test_reopen_different_boot_id_raises_armd_restarted_before_acquire():
    with _boot_ws_server(["000000000000000a", "000000000000000b"]) as (url, received):
        client = ArmdClient(url, transport=_NoopTransport())
        session = client.session()
        session.open()
        assert session.has_lease
        session.close()

        with pytest.raises(ArmdRestarted) as exc_info:
            session.open()
        assert isinstance(exc_info.value, RebotError)
        assert exc_info.value.code == "ARMD_RESTARTED"
        assert "armd restarted since this client last connected" in exc_info.value.message

        # Wait briefly so any stray acquire_lease would have been recorded if sent.
        time.sleep(0.05)
        assert len(received) == 2
        assert "acquire_lease" in received[0]
        assert "acquire_lease" not in received[1]


def test_new_session_on_same_client_also_detects_restart():
    with _boot_ws_server(["000000000000000a", "000000000000000b"]) as (url, received):
        client = ArmdClient(url, transport=_NoopTransport())
        with client.session() as s1:
            assert s1.has_lease

        with pytest.raises(ArmdRestarted):
            with client.session():
                pass
        assert "acquire_lease" not in received[1]


def test_reopen_same_boot_id_succeeds():
    with _boot_ws_server(["000000000000000a", "000000000000000a"]) as (url, received):
        client = ArmdClient(url, transport=_NoopTransport())
        session = client.session()
        session.open()
        assert session.has_lease
        session.close()

        session.open()
        assert session.has_lease
        session.close()
        assert "acquire_lease" in received[0]
        assert "acquire_lease" in received[1]


@pytest.mark.parametrize(
    "boot_ids",
    [
        [None, None],
        ["000000000000000a", None],
        [None, "000000000000000b"],
    ],
)
def test_missing_boot_id_on_either_side_allows_reconnect(boot_ids):
    with _boot_ws_server(boot_ids) as (url, received):
        client = ArmdClient(url, transport=_NoopTransport())
        session = client.session()
        session.open()
        assert session.has_lease
        session.close()

        session.open()
        assert session.has_lease
        session.close()
        assert "acquire_lease" in received[1]
