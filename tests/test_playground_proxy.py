"""Integration tests for Contract A.1: scheme-aware Origin validation in PlaygroundProxyServer."""

from __future__ import annotations

import asyncio
import json
import socket
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import websockets.asyncio.client
import websockets.exceptions
from websockets.asyncio.server import serve as ws_serve

from rebot_companion.scenes.playground_proxy import PlaygroundProxyServer, parse_origin


def _ipv6_loopback_supported() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.bind(("::1", 0))
        return True
    except OSError:
        return False


class _MockUpstream:
    """Local mock upstream server recording every HTTP request and WebSocket connection."""

    def __init__(self) -> None:
        self.http_requests: list[dict[str, Any]] = []
        self.ws_connections: list[dict[str, Any]] = []
        self.ws_messages: list[str] = []
        self._http_server: asyncio.Server | None = None
        self._ws_server: Any = None
        self.http_port: int = 0
        self.ws_port: int = 0

    async def start(self) -> None:
        self._http_server = await asyncio.start_server(self._handle_http, "127.0.0.1", 0)
        self.http_port = int(self._http_server.sockets[0].getsockname()[1])

        self._ws_server = await ws_serve(self._handle_ws, "127.0.0.1", 0)
        self.ws_port = int(self._ws_server.sockets[0].getsockname()[1])

    async def stop(self) -> None:
        if self._http_server is not None:
            self._http_server.close()
            await self._http_server.wait_closed()
            self._http_server = None
        if self._ws_server is not None:
            self._ws_server.close()
            await self._ws_server.wait_closed()
            self._ws_server = None

    async def _handle_http(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await reader.readline()
            if not line:
                return
            method, path, _ = line.decode("latin1").strip().split(" ", 2)
            headers: dict[str, str] = {}
            while True:
                hline = await reader.readline()
                if hline in (b"\r\n", b"\n", b""):
                    break
                k, _, v = hline.decode("latin1").rstrip("\r\n").partition(":")
                headers[k.strip().lower()] = v.strip()
            cl = int(headers.get("content-length") or 0)
            body = await reader.readexactly(cl) if cl > 0 else b""
            self.http_requests.append({"method": method, "path": path, "headers": headers, "body": body})

            payload = json.dumps({"ok": True, "method": method, "path": path}).encode("utf-8")
            writer.write(
                (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(payload)}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("latin1")
                + payload
            )
            await writer.drain()
        finally:
            writer.close()

    async def _handle_ws(self, websocket: websockets.asyncio.server.ServerConnection) -> None:
        req_headers = {k.lower(): v for k, v in websocket.request.headers.items()}
        self.ws_connections.append({"path": websocket.request.path, "headers": req_headers})
        async for msg in websocket:
            self.ws_messages.append(str(msg))
            await websocket.send(f"echo:{msg}")


async def _raw_http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    headers: list[tuple[str, str]],
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        lines = [f"{method} {path} HTTP/1.1\r\n"]
        has_cl = any(k.lower() == "content-length" for k, _ in headers)
        for k, v in headers:
            lines.append(f"{k}: {v}\r\n")
        if body and not has_cl:
            lines.append(f"Content-Length: {len(body)}\r\n")
        lines.append("Connection: close\r\n\r\n")
        writer.write("".join(lines).encode("latin1") + body)
        await writer.drain()

        status_line = (await reader.readline()).decode("latin1").strip()
        status_code = int(status_line.split(" ", 2)[1])
        resp_headers: dict[str, str] = {}
        while True:
            hline = await reader.readline()
            if hline in (b"\r\n", b"\n", b""):
                break
            k, _, v = hline.decode("latin1").rstrip("\r\n").partition(":")
            resp_headers[k.strip().lower()] = v.strip()
        resp_body = await reader.read()
        return status_code, resp_headers, resp_body
    finally:
        writer.close()


def _assert_forbidden_origin(status: int, body: bytes) -> None:
    assert status == 403
    data = json.loads(body.decode("utf-8"))
    assert data["error"] == "FORBIDDEN_ORIGIN"
    assert data["code"] == "FORBIDDEN_ORIGIN"


def test_parse_origin_normalization_and_malformed():
    assert parse_origin("http://127.0.0.1:4173") == ("http", "127.0.0.1", 4173)
    assert parse_origin("HTTP://127.0.0.1:80") == ("http", "127.0.0.1", 80)
    assert parse_origin("http://127.0.0.1") == ("http", "127.0.0.1", 80)
    assert parse_origin("https://Example.COM") == ("https", "example.com", 443)
    assert parse_origin("https://example.com:443") == ("https", "example.com", 443)
    assert parse_origin("http://[::1]:4173") == ("http", "::1", 4173)
    assert parse_origin("https://[0:0:0:0:0:0:0:1]") == ("https", "::1", 443)

    for bad in (
        "null",
        "NULL",
        "",
        "   ",
        "127.0.0.1:4173",
        "http://",
        "ftp://127.0.0.1:4173",
        "ws://127.0.0.1:4173",
        "http://127.0.0.1:4173/",
        "http://127.0.0.1:4173/api",
        "http://127.0.0.1:4173?x=1",
        "http://127.0.0.1:4173?",
        "http://127.0.0.1:4173#frag",
        "http://127.0.0.1:4173#",
        "http://user@127.0.0.1:4173",
        "http://127.0.0.1:",
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        "http://127.0.0.1:abc",
    ):
        assert parse_origin(bad) is None, f"expected {bad!r} to be rejected"


@pytest.mark.asyncio
async def test_matching_origin_http_methods_and_ws_upgrade(tmp_path: Path):
    upstream = _MockUpstream()
    await upstream.start()
    try:
        http_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            trust_forwarded_proto=False,
        )
        ws_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.ws_port}",
            port=0,
            trust_forwarded_proto=False,
        )
        async with http_proxy, ws_proxy:
            for method in ("POST", "PUT", "PATCH", "DELETE"):
                status, _, body = await _raw_http_request(
                    "127.0.0.1",
                    http_proxy.port,
                    method,
                    "/api/v1/sandbox/io",
                    [
                        ("Host", f"127.0.0.1:{http_proxy.port}"),
                        ("Origin", f"http://127.0.0.1:{http_proxy.port}"),
                        ("Content-Type", "application/json"),
                    ],
                    b'{"vacuum": true}',
                )
                assert status == 200
                assert json.loads(body)["method"] == method

            assert len(upstream.http_requests) == 4
            for rec in upstream.http_requests:
                assert rec["headers"]["origin"] == f"http://127.0.0.1:{upstream.http_port}"
                assert rec["headers"]["host"] == f"127.0.0.1:{upstream.http_port}"

            # GET without Origin or with cross-origin remains allowed for read behavior
            get_status, _, _ = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "GET",
                "/api/v1/sandbox/state",
                [("Host", f"127.0.0.1:{http_proxy.port}"), ("Origin", "https://other.example")],
            )
            assert get_status == 200
            assert len(upstream.http_requests) == 5

            uri = f"ws://127.0.0.1:{ws_proxy.port}/api/v1/ws"
            async with websockets.asyncio.client.connect(
                uri,
                origin=f"http://127.0.0.1:{ws_proxy.port}",
            ) as client_ws:
                await client_ws.send("ping")
                assert await client_ws.recv() == "echo:ping"

            assert len(upstream.ws_connections) == 1
            assert upstream.ws_connections[0]["headers"]["origin"] == f"http://127.0.0.1:{upstream.ws_port}"
            assert upstream.ws_messages == ["ping"]
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_same_host_same_port_wrong_scheme_rejected_http_and_ws(tmp_path: Path):
    """Contract A.1 core: https://127.0.0.1:<port> against http://127.0.0.1:<port> -> 403, 0 upstream requests."""
    upstream = _MockUpstream()
    await upstream.start()
    try:
        http_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            trust_forwarded_proto=False,
        )
        ws_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.ws_port}",
            port=0,
            trust_forwarded_proto=False,
        )
        async with http_proxy, ws_proxy:
            for method in ("POST", "PUT", "PATCH", "DELETE"):
                status, _, body = await _raw_http_request(
                    "127.0.0.1",
                    http_proxy.port,
                    method,
                    "/api/v1/action/move_to",
                    [
                        ("Host", f"127.0.0.1:{http_proxy.port}"),
                        ("Origin", f"https://127.0.0.1:{http_proxy.port}"),
                        ("Content-Type", "application/json"),
                    ],
                    b'{"x": 0.2}',
                )
                _assert_forbidden_origin(status, body)

            assert upstream.http_requests == []

            with pytest.raises(websockets.exceptions.InvalidStatus) as exc_info:
                async with websockets.asyncio.client.connect(
                    f"ws://127.0.0.1:{ws_proxy.port}/api/v1/ws",
                    origin=f"https://127.0.0.1:{ws_proxy.port}",
                ):
                    pass
            assert exc_info.value.response.status_code == 403
            _assert_forbidden_origin(403, exc_info.value.response.body)
            assert upstream.ws_connections == []
            assert upstream.ws_messages == []
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_spoofed_x_forwarded_proto_ignored_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("REBOT_PROXY_TRUST_FORWARDED_PROTO", raising=False)
    upstream = _MockUpstream()
    await upstream.start()
    try:
        http_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            trust_forwarded_proto=False,
        )
        ws_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.ws_port}",
            port=0,
            trust_forwarded_proto=False,
        )
        assert http_proxy.trust_forwarded_proto is False
        async with http_proxy, ws_proxy:
            status, _, body = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/action/move_to",
                [
                    ("Host", f"127.0.0.1:{http_proxy.port}"),
                    ("X-Forwarded-Proto", "https"),
                    ("Origin", f"https://127.0.0.1:{http_proxy.port}"),
                    ("Content-Type", "application/json"),
                ],
                b'{"x": 0.2}',
            )
            _assert_forbidden_origin(status, body)
            assert upstream.http_requests == []

            with pytest.raises(websockets.exceptions.InvalidStatus) as exc_info:
                async with websockets.asyncio.client.connect(
                    f"ws://127.0.0.1:{ws_proxy.port}/api/v1/ws",
                    origin=f"https://127.0.0.1:{ws_proxy.port}",
                    additional_headers={"X-Forwarded-Proto": "https"},
                ):
                    pass
            assert exc_info.value.response.status_code == 403
            assert upstream.ws_connections == []

            # Spoofed X-Forwarded-Proto cannot downgrade/break a valid same-origin http request
            ok_status, _, _ = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/action/move_to",
                [
                    ("Host", f"127.0.0.1:{http_proxy.port}"),
                    ("X-Forwarded-Proto", "https"),
                    ("Origin", f"http://127.0.0.1:{http_proxy.port}"),
                    ("Content-Type", "application/json"),
                ],
                b'{"x": 0.2}',
            )
            assert ok_status == 200
            assert len(upstream.http_requests) == 1
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_trusted_forwarded_proto_mode_constructor_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    upstream = _MockUpstream()
    await upstream.start()
    try:
        # 1. Constructor opt-in: trust_forwarded_proto=True
        http_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            trust_forwarded_proto=True,
        )
        ws_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.ws_port}",
            port=0,
            trust_forwarded_proto=True,
        )
        async with http_proxy, ws_proxy:
            # https Origin accepted when X-Forwarded-Proto: https
            status, _, _ = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", f"127.0.0.1:{http_proxy.port}"),
                    ("X-Forwarded-Proto", "https"),
                    ("Origin", f"https://127.0.0.1:{http_proxy.port}"),
                ],
            )
            assert status == 200
            assert len(upstream.http_requests) == 1

            # http Origin rejected when X-Forwarded-Proto: https
            rej_status, _, rej_body = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", f"127.0.0.1:{http_proxy.port}"),
                    ("X-Forwarded-Proto", "https"),
                    ("Origin", f"http://127.0.0.1:{http_proxy.port}"),
                ],
            )
            _assert_forbidden_origin(rej_status, rej_body)
            assert len(upstream.http_requests) == 1

            # Default port normalization behind reverse proxy (https -> 443)
            norm_ok, _, _ = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", "robot.example.com"),
                    ("X-Forwarded-Proto", "https"),
                    ("Origin", "https://ROBOT.example.com:443"),
                ],
            )
            assert norm_ok == 200
            assert len(upstream.http_requests) == 2

            norm_bad, _, norm_bad_body = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", "robot.example.com"),
                    ("X-Forwarded-Proto", "https"),
                    ("Origin", "http://robot.example.com"),
                ],
            )
            _assert_forbidden_origin(norm_bad, norm_bad_body)
            assert len(upstream.http_requests) == 2

            # WS upgrade with X-Forwarded-Proto: https
            async with websockets.asyncio.client.connect(
                f"ws://127.0.0.1:{ws_proxy.port}/api/v1/ws",
                origin=f"https://127.0.0.1:{ws_proxy.port}",
                additional_headers={"X-Forwarded-Proto": "https"},
            ) as client_ws:
                await client_ws.send("tls-ok")
                assert await client_ws.recv() == "echo:tls-ok"

            with pytest.raises(websockets.exceptions.InvalidStatus) as exc_ws_http:
                async with websockets.asyncio.client.connect(
                    f"ws://127.0.0.1:{ws_proxy.port}/api/v1/ws",
                    origin=f"http://127.0.0.1:{ws_proxy.port}",
                    additional_headers={"X-Forwarded-Proto": "https"},
                ):
                    pass
            assert exc_ws_http.value.response.status_code == 403
            assert len(upstream.ws_connections) == 1

            # Non-ASCII Unicode digits (e.g. latin-1 superscripts ¹²³) in X-Forwarded-Port
            # must be rejected cleanly with 403 (never ValueError).
            for bad_xfp_port in ("¹²³", "0", "65536", "abc"):
                bad_port_status, _, bad_port_body = await _raw_http_request(
                    "127.0.0.1",
                    http_proxy.port,
                    "POST",
                    "/api/v1/sandbox/reset",
                    [
                        ("Host", "robot.example.com"),
                        ("X-Forwarded-Proto", "https"),
                        ("X-Forwarded-Port", bad_xfp_port),
                        ("Origin", "https://robot.example.com"),
                    ],
                )
                _assert_forbidden_origin(bad_port_status, bad_port_body)
            assert (
                http_proxy.is_origin_valid(
                    {
                        "host": "robot.example.com",
                        "x-forwarded-proto": "https",
                        "x-forwarded-port": "٣٠٠٠",
                        "origin": "https://robot.example.com",
                    }
                )
                is False
            )
            assert len(upstream.http_requests) == 2

        # 2. Env opt-in: REBOT_PROXY_TRUST_FORWARDED_PROTO=1
        monkeypatch.setenv("REBOT_PROXY_TRUST_FORWARDED_PROTO", "1")
        env_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
        )
        assert env_proxy.trust_forwarded_proto is True
        async with env_proxy:
            env_ok, _, _ = await _raw_http_request(
                "127.0.0.1",
                env_proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", f"127.0.0.1:{env_proxy.port}"),
                    ("X-Forwarded-Proto", "https"),
                    ("Origin", f"https://127.0.0.1:{env_proxy.port}"),
                ],
            )
            assert env_ok == 200
            env_rej, _, env_rej_body = await _raw_http_request(
                "127.0.0.1",
                env_proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", f"127.0.0.1:{env_proxy.port}"),
                    ("X-Forwarded-Proto", "https"),
                    ("Origin", f"http://127.0.0.1:{env_proxy.port}"),
                ],
            )
            _assert_forbidden_origin(env_rej, env_rej_body)
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_cross_port_cross_host_and_malformed_origins_rejected(tmp_path: Path):
    upstream = _MockUpstream()
    await upstream.start()
    try:
        http_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            trust_forwarded_proto=False,
        )
        ws_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.ws_port}",
            port=0,
            trust_forwarded_proto=False,
        )
        async with http_proxy, ws_proxy:
            other_http_port = http_proxy.port + 1
            other_ws_port = ws_proxy.port + 1

            bad_http_origins = [
                f"http://127.0.0.1:{other_http_port}",
                f"http://evil.example:{http_proxy.port}",
                f"http://localhost:{http_proxy.port}",  # Host is 127.0.0.1 != localhost
                "null",
                "",
                f"127.0.0.1:{http_proxy.port}",
                "http://",
                f"http://127.0.0.1:{http_proxy.port}/path",
                f"http://127.0.0.1:{http_proxy.port}/",
                f"http://127.0.0.1:{http_proxy.port}?q=1",
                f"http://127.0.0.1:{http_proxy.port}#frag",
                f"http://user@127.0.0.1:{http_proxy.port}",
                f"ws://127.0.0.1:{http_proxy.port}",
                "http://127.0.0.1:99999",
            ]
            for bad_origin in bad_http_origins:
                status, _, body = await _raw_http_request(
                    "127.0.0.1",
                    http_proxy.port,
                    "POST",
                    "/api/v1/action/move_to",
                    [
                        ("Host", f"127.0.0.1:{http_proxy.port}"),
                        ("Origin", bad_origin),
                    ],
                    b"{}",
                )
                _assert_forbidden_origin(status, body)

            # Duplicate Origin header rejected
            dup_status, _, dup_body = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/action/move_to",
                [
                    ("Host", f"127.0.0.1:{http_proxy.port}"),
                    ("Origin", f"http://127.0.0.1:{http_proxy.port}"),
                    ("Origin", "http://evil.example"),
                ],
                b"{}",
            )
            _assert_forbidden_origin(dup_status, dup_body)

            # Spoofed Host header in direct mode rejected
            spoof_status, _, spoof_body = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/action/move_to",
                [
                    ("Host", f"evil.example:{http_proxy.port}"),
                    ("Origin", f"http://evil.example:{http_proxy.port}"),
                ],
                b"{}",
            )
            _assert_forbidden_origin(spoof_status, spoof_body)

            assert upstream.http_requests == []

            for bad_ws_origin in (
                f"http://127.0.0.1:{other_ws_port}",
                f"http://evil.example:{ws_proxy.port}",
                "null",
                f"http://127.0.0.1:{ws_proxy.port}/extra",
                f"http://127.0.0.1:{ws_proxy.port}?a=1",
            ):
                with pytest.raises(websockets.exceptions.InvalidStatus) as exc_ws:
                    async with websockets.asyncio.client.connect(
                        f"ws://127.0.0.1:{ws_proxy.port}/api/v1/ws",
                        origin=bad_ws_origin,
                    ):
                        pass
                assert exc_ws.value.response.status_code == 403
            assert upstream.ws_connections == []
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_ipv6_and_public_origin_and_allowed_origins(tmp_path: Path):
    upstream = _MockUpstream()
    await upstream.start()
    try:
        # IPv6 listener + origin check (skip if IPv6 loopback bind unsupported)
        if _ipv6_loopback_supported():
            v6_proxy = PlaygroundProxyServer(
                static_dir=tmp_path,
                armd_url=f"http://127.0.0.1:{upstream.http_port}",
                host="::1",
                port=0,
                trust_forwarded_proto=False,
            )
            async with v6_proxy:
                ok_v6, _, _ = await _raw_http_request(
                    "::1",
                    v6_proxy.port,
                    "POST",
                    "/api/v1/sandbox/io",
                    [
                        ("Host", f"[::1]:{v6_proxy.port}"),
                        ("Origin", f"http://[0:0:0:0:0:0:0:1]:{v6_proxy.port}"),
                    ],
                    b"{}",
                )
                assert ok_v6 == 200

                bad_v6, _, bad_v6_body = await _raw_http_request(
                    "::1",
                    v6_proxy.port,
                    "POST",
                    "/api/v1/sandbox/io",
                    [
                        ("Host", f"[::1]:{v6_proxy.port}"),
                        ("Origin", f"https://[::1]:{v6_proxy.port}"),
                    ],
                    b"{}",
                )
                _assert_forbidden_origin(bad_v6, bad_v6_body)

        # public_origin + allowed_origins: url remains local plaintext http://, public_url advertises https://
        pub_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            public_origin="https://robot.local",
            allowed_origins=["https://studio.local:8443"],
            trust_forwarded_proto=False,
        )
        async with pub_proxy:
            assert pub_proxy.url == f"http://127.0.0.1:{pub_proxy.port}"
            assert pub_proxy.public_url == "https://robot.local"
            count_before = len(upstream.http_requests)

            def _urllib_post(origin: str) -> tuple[int, bytes]:
                req = urllib.request.Request(
                    f"{pub_proxy.url}/api/v1/sandbox/io",
                    data=b"{}",
                    headers={"Content-Type": "application/json", "Origin": origin},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=3.0) as resp:
                        return resp.status, resp.read()
                except urllib.error.HTTPError as err:
                    return err.code, err.read()

            s1, _ = await asyncio.to_thread(_urllib_post, "https://robot.local:443")
            assert s1 == 200
            s2, _ = await asyncio.to_thread(_urllib_post, "https://studio.local:8443")
            assert s2 == 200
            s3, b3 = await asyncio.to_thread(_urllib_post, "http://robot.local")
            _assert_forbidden_origin(s3, b3)
            s4, b4 = await asyncio.to_thread(_urllib_post, "https://robot.local:8443")
            _assert_forbidden_origin(s4, b4)

            assert len(upstream.http_requests) == count_before + 2
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_allowed_origins_cannot_bypass_same_host_port_wrong_scheme(tmp_path: Path):
    """Regression: allowed_origins containing https:// of an http:// listener must still return 403."""
    upstream = _MockUpstream()
    await upstream.start()
    try:
        http_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            trust_forwarded_proto=False,
        )
        ws_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.ws_port}",
            port=0,
            trust_forwarded_proto=False,
        )
        async with http_proxy, ws_proxy:
            http_proxy._allowed_origins = frozenset({parse_origin(f"https://127.0.0.1:{http_proxy.port}")})
            ws_proxy._allowed_origins = frozenset({parse_origin(f"https://127.0.0.1:{ws_proxy.port}")})

            status, _, body = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/action/move_to",
                [
                    ("Host", f"127.0.0.1:{http_proxy.port}"),
                    ("Origin", f"https://127.0.0.1:{http_proxy.port}"),
                    ("Content-Type", "application/json"),
                ],
                b'{"x": 0.2}',
            )
            _assert_forbidden_origin(status, body)
            assert upstream.http_requests == []

            with pytest.raises(websockets.exceptions.InvalidStatus) as exc_ws:
                async with websockets.asyncio.client.connect(
                    f"ws://127.0.0.1:{ws_proxy.port}/api/v1/ws",
                    origin=f"https://127.0.0.1:{ws_proxy.port}",
                ):
                    pass
            assert exc_ws.value.response.status_code == 403
            _assert_forbidden_origin(403, exc_ws.value.response.body)
            assert upstream.ws_connections == []
            assert upstream.ws_messages == []

            # Matching http:// origin still succeeds
            ok_status, _, _ = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/action/move_to",
                [
                    ("Host", f"127.0.0.1:{http_proxy.port}"),
                    ("Origin", f"http://127.0.0.1:{http_proxy.port}"),
                    ("Content-Type", "application/json"),
                ],
                b'{"x": 0.2}',
            )
            assert ok_status == 200
            assert len(upstream.http_requests) == 1

            # Also verify public_origin + allowed_origins constructor path directly with port=0
            pub_same_port_proxy = PlaygroundProxyServer(
                static_dir=tmp_path,
                armd_url=f"http://127.0.0.1:{upstream.http_port}",
                port=0,
                public_origin="http://127.0.0.1:4173",
                allowed_origins=["https://127.0.0.1:4173"],
                trust_forwarded_proto=False,
            )
            async with pub_same_port_proxy:
                pub_rej, _, pub_rej_body = await _raw_http_request(
                    "127.0.0.1",
                    pub_same_port_proxy.port,
                    "POST",
                    "/api/v1/action/move_to",
                    [
                        ("Host", f"127.0.0.1:{pub_same_port_proxy.port}"),
                        ("Origin", "https://127.0.0.1:4173"),
                        ("Content-Type", "application/json"),
                    ],
                    b'{"x": 0.2}',
                )
                _assert_forbidden_origin(pub_rej, pub_rej_body)
                assert len(upstream.http_requests) == 1
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_wildcard_listener_rejects_arbitrary_host_and_allows_local_ips(tmp_path: Path):
    (tmp_path / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    upstream = _MockUpstream()
    await upstream.start()
    try:
        http_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            host="0.0.0.0",
            port=0,
            trust_forwarded_proto=False,
        )
        ws_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.ws_port}",
            host="0.0.0.0",
            port=0,
            trust_forwarded_proto=False,
        )
        async with http_proxy, ws_proxy:
            # 1. Arbitrary Host rejected on GET (static & API), POST (with & without Origin), and WS upgrade
            for method, path, extra_headers in (
                ("GET", "/", []),
                ("GET", "/api/v1/sandbox/state", []),
                ("HEAD", "/api/v1/sandbox/state", []),
                ("POST", "/api/v1/action/move_to", []),
                ("POST", "/api/v1/action/move_to", [("Origin", f"http://evil.example:{http_proxy.port}")]),
            ):
                status, _, body = await _raw_http_request(
                    "127.0.0.1",
                    http_proxy.port,
                    method,
                    path,
                    [("Host", f"evil.example:{http_proxy.port}"), *extra_headers],
                    b"{}" if method == "POST" else b"",
                )
                _assert_forbidden_origin(status, body)

            # Raw WS upgrade with spoofed Host rejected before reaching upstream
            status_ws, _, body_ws = await _raw_http_request(
                "127.0.0.1",
                ws_proxy.port,
                "GET",
                "/api/v1/ws",
                [
                    ("Host", f"evil.example:{ws_proxy.port}"),
                    ("Upgrade", "websocket"),
                    ("Connection", "Upgrade"),
                    ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
                    ("Sec-WebSocket-Version", "13"),
                    ("Origin", f"http://evil.example:{ws_proxy.port}"),
                ],
            )
            _assert_forbidden_origin(status_ws, body_ws)
            assert upstream.http_requests == []
            assert upstream.ws_connections == []

            # 2. Accepts 127.0.0.1 and direct local/device IP (127.0.0.2 or interface IP) on HTTP and WS
            local_candidates = ["127.0.0.1", "127.0.0.2"]
            for local_ip in local_candidates:
                get_st, _, _ = await _raw_http_request(
                    local_ip,
                    http_proxy.port,
                    "GET",
                    "/api/v1/sandbox/state",
                    [("Host", f"{local_ip}:{http_proxy.port}")],
                )
                assert get_st == 200
                post_st, _, _ = await _raw_http_request(
                    local_ip,
                    http_proxy.port,
                    "POST",
                    "/api/v1/sandbox/io",
                    [
                        ("Host", f"{local_ip}:{http_proxy.port}"),
                        ("Origin", f"http://{local_ip}:{http_proxy.port}"),
                    ],
                    b"{}",
                )
                assert post_st == 200
                async with websockets.asyncio.client.connect(
                    f"ws://{local_ip}:{ws_proxy.port}/api/v1/ws",
                    origin=f"http://{local_ip}:{ws_proxy.port}",
                ) as client_ws:
                    await client_ws.send(f"hi-{local_ip}")
                    assert await client_ws.recv() == f"echo:hi-{local_ip}"

            assert http_proxy._is_host_allowed_for_listener("192.168.10.55", local_ip="192.168.10.55") is True
            assert http_proxy._is_host_allowed_for_listener("evil.example", local_ip="192.168.10.55") is False
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_trusted_proxy_peers_required_for_forwarded_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    upstream = _MockUpstream()
    await upstream.start()
    try:
        with pytest.raises(ValueError):
            PlaygroundProxyServer(static_dir=tmp_path, trusted_proxy_peers=["not-a-cidr"])

        # 1. Untrusted peer (127.0.0.1 when trusted_proxy_peers=["10.0.0.5"]) cannot spoof X-Forwarded-*
        restricted_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            trust_forwarded_proto=True,
            trusted_proxy_peers=["10.0.0.5"],
        )
        restricted_ws_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.ws_port}",
            port=0,
            trust_forwarded_proto=True,
            trusted_proxy_peers=["10.0.0.5"],
        )
        async with restricted_proxy, restricted_ws_proxy:
            spoof_st, _, spoof_body = await _raw_http_request(
                "127.0.0.1",
                restricted_proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", f"127.0.0.1:{restricted_proxy.port}"),
                    ("X-Forwarded-Proto", "https"),
                    ("X-Forwarded-Host", "evil.example"),
                    ("Origin", f"https://127.0.0.1:{restricted_proxy.port}"),
                ],
                b"{}",
            )
            _assert_forbidden_origin(spoof_st, spoof_body)
            assert upstream.http_requests == []

            # Valid direct HTTP request strips client-supplied X-Forwarded-* / Forwarded headers
            ok_st, _, _ = await _raw_http_request(
                "127.0.0.1",
                restricted_proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", f"127.0.0.1:{restricted_proxy.port}"),
                    ("Origin", f"http://127.0.0.1:{restricted_proxy.port}"),
                    ("X-Forwarded-For", "1.2.3.4"),
                    ("X-Forwarded-Proto", "https"),
                    ("X-Forwarded-Host", "spoof.example"),
                    ("X-Forwarded-Port", "8443"),
                    ("Forwarded", "for=1.2.3.4;proto=https"),
                ],
                b"{}",
            )
            assert ok_st == 200
            assert len(upstream.http_requests) == 1
            fwd_headers = upstream.http_requests[0]["headers"]
            for h_name in ("x-forwarded-for", "x-forwarded-proto", "x-forwarded-host", "x-forwarded-port", "forwarded"):
                assert h_name not in fwd_headers

            # Valid direct WS upgrade also strips client-supplied forwarding headers
            async with websockets.asyncio.client.connect(
                f"ws://127.0.0.1:{restricted_ws_proxy.port}/api/v1/ws",
                origin=f"http://127.0.0.1:{restricted_ws_proxy.port}",
                additional_headers={
                    "X-Forwarded-For": "1.2.3.4",
                    "X-Forwarded-Proto": "https",
                    "X-Forwarded-Host": "spoof.example",
                    "X-Forwarded-Port": "8443",
                    "Forwarded": "for=1.2.3.4",
                },
            ) as client_ws:
                await client_ws.send("strip-check")
                assert await client_ws.recv() == "echo:strip-check"
            assert len(upstream.ws_connections) == 1
            ws_headers = upstream.ws_connections[0]["headers"]
            for h_name in ("x-forwarded-for", "x-forwarded-proto", "x-forwarded-host", "x-forwarded-port", "forwarded"):
                assert h_name not in ws_headers

        # 2. Trusted peer 127.0.0.1 accepted when trusted_proxy_peers=["127.0.0.1"] (and via env var)
        trusted_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            trust_forwarded_proto=True,
            trusted_proxy_peers=["127.0.0.1"],
        )
        async with trusted_proxy:
            tr_st, _, _ = await _raw_http_request(
                "127.0.0.1",
                trusted_proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", "robot.example.com"),
                    ("X-Forwarded-Proto", "https"),
                    ("Origin", "https://robot.example.com"),
                ],
                b"{}",
            )
            assert tr_st == 200
            assert len(upstream.http_requests) == 2

        monkeypatch.setenv("REBOT_PROXY_TRUSTED_PEERS", "127.0.0.1/32, 10.0.0.0/8")
        env_peer_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            trust_forwarded_proto=True,
        )
        assert env_peer_proxy._is_trusted_proxy_peer("127.0.0.1") is True
        assert env_peer_proxy._is_trusted_proxy_peer("10.1.2.3") is True
        assert env_peer_proxy._is_trusted_proxy_peer("192.168.1.10") is False
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_r1_m03_wildcard_trusted_proxy_without_xfh_rejects_external_host(tmp_path: Path):
    upstream = _MockUpstream()
    await upstream.start()
    try:
        proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            host="0.0.0.0",
            port=0,
            trust_forwarded_proto=True,
            trusted_proxy_peers=["127.0.0.1"],
        )
        async with proxy:
            # Without X-Forwarded-Host on wildcard listener, unapproved external Host is rejected
            bad_st, _, bad_body = await _raw_http_request(
                "127.0.0.1",
                proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", "evil.example"),
                    ("X-Forwarded-Proto", "https"),
                    ("Origin", "https://evil.example"),
                ],
                b"{}",
            )
            _assert_forbidden_origin(bad_st, bad_body)
            assert upstream.http_requests == []

            # With explicit X-Forwarded-Host from trusted proxy peer, it is accepted
            ok_xfh, _, _ = await _raw_http_request(
                "127.0.0.1",
                proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", f"127.0.0.1:{proxy.port}"),
                    ("X-Forwarded-Proto", "https"),
                    ("X-Forwarded-Host", "robot.example.com"),
                    ("Origin", "https://robot.example.com"),
                ],
                b"{}",
            )
            assert ok_xfh == 200
            assert len(upstream.http_requests) == 1

            # Without X-Forwarded-Host, local listener Host is still allowed
            ok_local, _, _ = await _raw_http_request(
                "127.0.0.1",
                proxy.port,
                "POST",
                "/api/v1/sandbox/reset",
                [
                    ("Host", f"127.0.0.1:{proxy.port}"),
                    ("X-Forwarded-Proto", "https"),
                    ("Origin", f"https://127.0.0.1:{proxy.port}"),
                ],
                b"{}",
            )
            assert ok_local == 200
            assert len(upstream.http_requests) == 2
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_r1_m04_explicit_empty_trusted_proxy_peers_disables_all_peers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    upstream = _MockUpstream()
    await upstream.start()
    try:
        empty_arg_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            trust_forwarded_proto=True,
            trusted_proxy_peers=[],
        )
        assert empty_arg_proxy._trusted_proxy_networks == ()
        assert empty_arg_proxy._is_trusted_proxy_peer("127.0.0.1") is False

        monkeypatch.setenv("REBOT_PROXY_TRUSTED_PEERS", "")
        empty_env_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            port=0,
            trust_forwarded_proto=True,
        )
        assert empty_env_proxy._trusted_proxy_networks == ()
        assert empty_env_proxy._is_trusted_proxy_peer("127.0.0.1") is False

        async with empty_arg_proxy, empty_env_proxy:
            for p in (empty_arg_proxy, empty_env_proxy):
                rej_st, _, rej_body = await _raw_http_request(
                    "127.0.0.1",
                    p.port,
                    "POST",
                    "/api/v1/sandbox/reset",
                    [
                        ("Host", f"127.0.0.1:{p.port}"),
                        ("X-Forwarded-Proto", "https"),
                        ("Origin", f"https://127.0.0.1:{p.port}"),
                    ],
                    b"{}",
                )
                _assert_forbidden_origin(rej_st, rej_body)
            assert upstream.http_requests == []
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_r1_m05_local_cockpit_access_coexists_with_public_origin(tmp_path: Path):
    upstream = _MockUpstream()
    await upstream.start()
    try:
        proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            host="0.0.0.0",
            port=0,
            public_origin="https://robot.local",
            allowed_origins=["https://studio.local:8443"],
            trust_forwarded_proto=True,
            trusted_proxy_peers=["127.0.0.1"],
        )
        async with proxy:
            # Direct loopback local cockpit access succeeds
            st_loop, _, _ = await _raw_http_request(
                "127.0.0.1",
                proxy.port,
                "POST",
                "/api/v1/sandbox/io",
                [
                    ("Host", f"127.0.0.1:{proxy.port}"),
                    ("Origin", f"http://127.0.0.1:{proxy.port}"),
                ],
                b"{}",
            )
            assert st_loop == 200

            # Direct local interface IP (127.0.0.2) local cockpit access succeeds
            st_lan, _, _ = await _raw_http_request(
                "127.0.0.2",
                proxy.port,
                "POST",
                "/api/v1/sandbox/io",
                [
                    ("Host", f"127.0.0.2:{proxy.port}"),
                    ("Origin", f"http://127.0.0.2:{proxy.port}"),
                ],
                b"{}",
            )
            assert st_lan == 200

            # Configured public_origin and allowed_origins still succeed
            st_pub, _, _ = await _raw_http_request(
                "127.0.0.1",
                proxy.port,
                "POST",
                "/api/v1/sandbox/io",
                [
                    ("Host", f"127.0.0.1:{proxy.port}"),
                    ("Origin", "https://robot.local:443"),
                ],
                b"{}",
            )
            assert st_pub == 200

            # Unrelated origin on same listener port is still rejected
            st_evil, _, body_evil = await _raw_http_request(
                "127.0.0.1",
                proxy.port,
                "POST",
                "/api/v1/sandbox/io",
                [
                    ("Host", f"127.0.0.1:{proxy.port}"),
                    ("Origin", f"http://evil.example:{proxy.port}"),
                ],
                b"{}",
            )
            _assert_forbidden_origin(st_evil, body_evil)
            assert len(upstream.http_requests) == 3
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_r1_m06_allowed_origins_exact_tuple_and_wildcard_scheme_mismatch(tmp_path: Path):
    upstream = _MockUpstream()
    await upstream.start()
    try:
        proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            host="0.0.0.0",
            port=0,
            allowed_origins=["https://alias.local:8443"],
            trust_forwarded_proto=False,
        )
        async with proxy:
            # Inject an https allowlist entry on the listener's own (127.0.0.1, port)
            proxy._allowed_origins = frozenset(
                {
                    parse_origin("https://alias.local:8443"),
                    parse_origin(f"https://127.0.0.1:{proxy.port}"),
                }
            )

            # 1) Host: alias.local:<port> + Origin: http://alias.local:<port> MUST be 403
            st1, _, b1 = await _raw_http_request(
                "127.0.0.1",
                proxy.port,
                "POST",
                "/api/v1/sandbox/io",
                [
                    ("Host", f"alias.local:{proxy.port}"),
                    ("Origin", f"http://alias.local:{proxy.port}"),
                ],
                b"{}",
            )
            _assert_forbidden_origin(st1, b1)

            # 2) Host: 127.0.0.1:<port> + Origin: http://alias.local:<port> MUST be 403
            st2, _, b2 = await _raw_http_request(
                "127.0.0.1",
                proxy.port,
                "POST",
                "/api/v1/sandbox/io",
                [
                    ("Host", f"127.0.0.1:{proxy.port}"),
                    ("Origin", f"http://alias.local:{proxy.port}"),
                ],
                b"{}",
            )
            _assert_forbidden_origin(st2, b2)

            # 3) Wildcard listener scheme mismatch on own (127.0.0.1, port) MUST be 403
            st3, _, b3 = await _raw_http_request(
                "127.0.0.1",
                proxy.port,
                "POST",
                "/api/v1/sandbox/io",
                [
                    ("Host", f"127.0.0.1:{proxy.port}"),
                    ("Origin", f"https://127.0.0.1:{proxy.port}"),
                ],
                b"{}",
            )
            _assert_forbidden_origin(st3, b3)

            # 4) Exact allowlist tuple https://alias.local:8443 succeeds
            st4, _, _ = await _raw_http_request(
                "127.0.0.1",
                proxy.port,
                "POST",
                "/api/v1/sandbox/io",
                [
                    ("Host", f"127.0.0.1:{proxy.port}"),
                    ("Origin", "https://alias.local:8443"),
                ],
                b"{}",
            )
            assert st4 == 200
            assert len(upstream.http_requests) == 1
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_r2_m1_wildcard_public_origin_trusted_proxy_without_xfh_rejects_evil_host(tmp_path: Path):
    upstream = _MockUpstream()
    await upstream.start()
    try:
        proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            host="0.0.0.0",
            port=0,
            public_origin="https://robot.local",
            trust_forwarded_proto=True,
            trusted_proxy_peers=["127.0.0.1"],
        )
        async with proxy:
            for method, path, extra_headers, body in (
                ("GET", "/api/v1/sandbox/state", [], b""),
                ("POST", "/api/v1/sandbox/io", [("Origin", "https://robot.local")], b"{}"),
            ):
                st, _, resp_body = await _raw_http_request(
                    "127.0.0.1",
                    proxy.port,
                    method,
                    path,
                    [
                        ("Host", f"evil.example:{proxy.port}"),
                        ("X-Forwarded-Proto", "https"),
                        *extra_headers,
                    ],
                    body,
                )
                _assert_forbidden_origin(st, resp_body)
            assert upstream.http_requests == []
    finally:
        await upstream.stop()


@pytest.mark.asyncio
async def test_r2_m1_direct_client_exact_allowed_origin_host_succeeds_and_scheme_mismatch_rejected(
    tmp_path: Path,
):
    upstream = _MockUpstream()
    await upstream.start()
    try:
        sock_http = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock_http.bind(("127.0.0.1", 0))
        http_port = sock_http.getsockname()[1]
        sock_http.close()

        sock_ws = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock_ws.bind(("127.0.0.1", 0))
        ws_port = sock_ws.getsockname()[1]
        sock_ws.close()

        http_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.http_port}",
            host="0.0.0.0",
            port=http_port,
            allowed_origins=[f"http://studio.local:{http_port}"],
            trust_forwarded_proto=False,
        )
        ws_proxy = PlaygroundProxyServer(
            static_dir=tmp_path,
            armd_url=f"http://127.0.0.1:{upstream.ws_port}",
            host="0.0.0.0",
            port=ws_port,
            allowed_origins=[f"http://studio.local:{ws_port}"],
            trust_forwarded_proto=False,
        )
        async with http_proxy, ws_proxy:
            # POST with Host: studio.local:<port> + matching allowed Origin succeeds
            ok_st, _, _ = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/sandbox/io",
                [
                    ("Host", f"studio.local:{http_proxy.port}"),
                    ("Origin", f"http://studio.local:{http_proxy.port}"),
                ],
                b"{}",
            )
            assert ok_st == 200
            assert len(upstream.http_requests) == 1

            # Scheme mismatch on same alias host/port MUST be rejected 403
            bad_st, _, bad_body = await _raw_http_request(
                "127.0.0.1",
                http_proxy.port,
                "POST",
                "/api/v1/sandbox/io",
                [
                    ("Host", f"studio.local:{http_proxy.port}"),
                    ("Origin", f"https://studio.local:{http_proxy.port}"),
                ],
                b"{}",
            )
            _assert_forbidden_origin(bad_st, bad_body)
            assert len(upstream.http_requests) == 1

            # WS upgrade with Host: studio.local:<port> + matching allowed Origin succeeds
            async with websockets.asyncio.client.connect(
                f"ws://studio.local:{ws_proxy.port}/api/v1/ws",
                host="127.0.0.1",
                port=ws_proxy.port,
                origin=f"http://studio.local:{ws_proxy.port}",
            ) as client_ws:
                await client_ws.send("alias-ok")
                assert await client_ws.recv() == "echo:alias-ok"
            assert len(upstream.ws_connections) == 1

            # WS upgrade with scheme mismatch Origin MUST be rejected 403
            with pytest.raises(websockets.exceptions.InvalidStatus) as exc_ws:
                async with websockets.asyncio.client.connect(
                    f"ws://studio.local:{ws_proxy.port}/api/v1/ws",
                    host="127.0.0.1",
                    port=ws_proxy.port,
                    origin=f"https://studio.local:{ws_proxy.port}",
                ):
                    pass
            assert exc_ws.value.response.status_code == 403
            assert len(upstream.ws_connections) == 1
    finally:
        await upstream.stop()
