"""Single-port Same-Origin Playground and API Reverse Proxy.

Serves static assets (HTML/JS/CSS/WASM/ONNX) from `--static-dir` with SPA fallback,
MIME type mappings, and optional COOP/COEP isolation headers.
Proxies `/api/v1/*` HTTP calls and WebSocket connections (`/api/v1/ws`) to armd,
rewriting `Host`, `Origin`, and `Referer` so armd's same-origin guard accepts requests.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import os
import urllib.parse
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# Static file extension to MIME type
MIME_TYPES: dict[str, str] = {
    ".wasm": "application/wasm",
    ".js": "application/javascript",
    ".mjs": "application/javascript",
    ".json": "application/json",
    ".onnx": "application/octet-stream",
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
    ".map": "application/json",
}

ALLOWED_WS_PATHS = ("/api/v1/ws", "/api/v1/detection/ws", "/results")

_FORBIDDEN_ORIGIN_BODY = json.dumps(
    {
        "error": "FORBIDDEN_ORIGIN",
        "code": "FORBIDDEN_ORIGIN",
        "message": "Cross-origin proxy requests are not allowed",
    }
).encode("utf-8")


def _default_port(scheme: str) -> int:
    return 443 if scheme == "https" else 80


def _normalize_host(host: str) -> str:
    h = host.strip().lower()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    try:
        return str(ipaddress.ip_address(h))
    except ValueError:
        return h


def parse_origin(raw: str) -> tuple[str, str, int] | None:
    """Parse an Origin header into ``(scheme, normalized_host, effective_port)``.

    Rejects ``null``, empty strings, non-http(s) schemes, missing scheme/host,
    userinfo, paths (including ``/``), queries, fragments, and invalid ports.
    """
    if not raw:
        return None
    s = raw.strip()
    if not s or s.lower() == "null":
        return None
    if any(ch.isspace() for ch in s) or "?" in s or "#" in s:
        return None
    try:
        u = urllib.parse.urlsplit(s)
        port = u.port
    except ValueError:
        return None

    scheme = u.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    if not u.netloc or u.netloc.endswith(":"):
        return None
    if "@" in u.netloc or u.username is not None or u.password is not None:
        return None
    if u.path != "" or u.query != "" or u.fragment != "":
        return None
    if not u.hostname or "," in u.netloc:
        return None
    if port is not None and not (1 <= port <= 65535):
        return None

    host = _normalize_host(u.hostname)
    if not host or any(c in host for c in (",", "\\")):
        return None
    effective_port = port if port is not None else _default_port(scheme)
    return (scheme, host, effective_port)


def _parse_host_header(raw: str) -> tuple[str, int | None] | None:
    """Parse an HTTP Host header into ``(normalized_host, explicit_port_or_None)``."""
    s = raw.strip()
    if not s or any(ch.isspace() for ch in s) or any(c in s for c in ("?", "#", "/", "@", ",")):
        return None
    if s.endswith(":"):
        return None
    try:
        u = urllib.parse.urlsplit(f"//{s}")
        port = u.port
    except ValueError:
        return None
    if not u.hostname or u.path != "" or u.query != "" or u.fragment != "":
        return None
    if u.username is not None or u.password is not None:
        return None
    if port is not None and not (1 <= port <= 65535):
        return None
    host = _normalize_host(u.hostname)
    if not host or "\\" in host:
        return None
    return (host, port)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _send_response(
    writer: asyncio.StreamWriter,
    status: int,
    phrase: str,
    body: bytes,
    headers: list[tuple[str, str]] | None = None,
) -> None:
    lines = [f"HTTP/1.1 {status} {phrase}\r\n".encode("latin1")]
    if headers:
        for k, v in headers:
            lines.append(f"{k}: {v}\r\n".encode("latin1"))
    else:
        lines.append(f"Content-Length: {len(body)}\r\n".encode("latin1"))
        lines.append(b"Connection: close\r\n")
    lines.append(b"\r\n")
    lines.append(body)
    writer.write(b"".join(lines))


def _send_forbidden_origin(writer: asyncio.StreamWriter) -> None:
    _send_response(
        writer,
        403,
        "Forbidden",
        _FORBIDDEN_ORIGIN_BODY,
        [
            ("Content-Type", "application/json"),
            ("Content-Length", str(len(_FORBIDDEN_ORIGIN_BODY))),
            ("Connection", "close"),
        ],
    )


class PlaygroundProxyServer:
    """Async single-port static asset and armd HTTP/WS proxy server."""

    def __init__(
        self,
        static_dir: str | Path,
        armd_url: str = "http://127.0.0.1:8765",
        host: str = "127.0.0.1",
        port: int = 4173,
        enable_coop: bool = False,
        *,
        scheme: str = "http",
        public_origin: str | None = None,
        trust_forwarded_proto: bool | None = None,
        allowed_origins: Iterable[str] | None = None,
    ) -> None:
        self.static_dir = Path(static_dir).resolve()
        self.armd_url = armd_url.rstrip("/")
        self._configured_host = host
        self._configured_port = int(port)
        self.enable_coop = bool(enable_coop)
        scheme_norm = scheme.strip().lower()
        if scheme_norm not in ("http", "https"):
            raise ValueError(f"Unsupported proxy scheme {scheme!r}; expected 'http' or 'https'")
        self._scheme = scheme_norm
        self.trust_forwarded_proto = (
            _env_truthy("REBOT_PROXY_TRUST_FORWARDED_PROTO")
            if trust_forwarded_proto is None
            else bool(trust_forwarded_proto)
        )
        self._public_origin_tuple: tuple[str, str, int] | None = None
        if public_origin is not None:
            parsed_pub = parse_origin(public_origin)
            if parsed_pub is None:
                raise ValueError(f"Invalid public_origin: {public_origin!r}")
            self._public_origin_tuple = parsed_pub
        parsed_allowed: set[tuple[str, str, int]] = set()
        if allowed_origins is not None:
            for item in allowed_origins:
                parsed_item = parse_origin(item)
                if parsed_item is None:
                    raise ValueError(f"Invalid allowed_origin: {item!r}")
                parsed_allowed.add(parsed_item)
        self._allowed_origins = frozenset(parsed_allowed)
        self._server: asyncio.Server | None = None
        self._port: int | None = None

        u = urllib.parse.urlsplit(self.armd_url)
        self._u_host = u.hostname or "127.0.0.1"
        self._u_port = u.port or (80 if u.scheme == "http" else 443)
        self._u_netloc = u.netloc or f"{self._u_host}:{self._u_port}"
        self._target_origin = f"{u.scheme or 'http'}://{self._u_netloc}"

    @property
    def host(self) -> str:
        return self._configured_host

    @property
    def port(self) -> int:
        if self._port is not None:
            return self._port
        if self._server and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self._configured_port

    @property
    def url(self) -> str:
        """Local plaintext listener URL."""
        host_fmt = f"[{self.host}]" if ":" in self.host and not self.host.startswith("[") else self.host
        return f"http://{host_fmt}:{self.port}"

    @property
    def public_url(self) -> str:
        """Public URL advertised to clients (uses public_origin when configured)."""
        if self._public_origin_tuple is not None:
            pub_scheme, pub_host, pub_port = self._public_origin_tuple
            host_fmt = f"[{pub_host}]" if ":" in pub_host and not pub_host.startswith("[") else pub_host
            if pub_port == _default_port(pub_scheme):
                return f"{pub_scheme}://{host_fmt}"
            return f"{pub_scheme}://{host_fmt}:{pub_port}"
        host_fmt = f"[{self.host}]" if ":" in self.host and not self.host.startswith("[") else self.host
        return f"{self._scheme}://{host_fmt}:{self.port}"

    def _is_host_allowed_for_listener(self, req_host: str) -> bool:
        if self._configured_host in ("0.0.0.0", "::", ""):
            return True
        norm_cfg = _normalize_host(self._configured_host)
        if norm_cfg in ("127.0.0.1", "localhost", "::1"):
            return req_host in ("127.0.0.1", "localhost", "::1")
        return req_host == norm_cfg

    def _trusted_origin(
        self,
        headers: dict[str, str],
        duplicate_headers: set[str] | None = None,
    ) -> tuple[str, str, int] | None:
        if duplicate_headers and "host" in duplicate_headers:
            return None
        if self._public_origin_tuple is not None:
            return self._public_origin_tuple

        scheme = self._scheme
        if self.trust_forwarded_proto:
            if duplicate_headers and "x-forwarded-proto" in duplicate_headers:
                return None
            xfp_raw = headers.get("x-forwarded-proto")
            if xfp_raw is not None:
                xfp = xfp_raw.split(",")[0].strip().lower()
                if xfp not in ("http", "https"):
                    return None
                scheme = xfp

        if self.trust_forwarded_proto and "x-forwarded-host" in headers:
            if duplicate_headers and "x-forwarded-host" in duplicate_headers:
                return None
            xfh = headers["x-forwarded-host"].split(",")[0].strip()
            parsed_host = _parse_host_header(xfh)
        elif "host" in headers:
            parsed_host = _parse_host_header(headers["host"])
        else:
            if self._configured_host in ("0.0.0.0", "::", ""):
                return None
            return (scheme, _normalize_host(self._configured_host), self.port)

        if parsed_host is None:
            return None
        req_host, req_port = parsed_host

        if not self.trust_forwarded_proto:
            if not self._is_host_allowed_for_listener(req_host):
                return None
            effective_port = req_port if req_port is not None else _default_port(scheme)
            if effective_port != self.port:
                return None
            return (scheme, req_host, effective_port)

        if req_port is not None:
            effective_port = req_port
        elif "x-forwarded-port" in headers:
            if duplicate_headers and "x-forwarded-port" in duplicate_headers:
                return None
            xfp_port_str = headers["x-forwarded-port"].split(",")[0].strip()
            if not (xfp_port_str.isascii() and xfp_port_str.isdigit()):
                return None
            effective_port = int(xfp_port_str)
            if not (1 <= effective_port <= 65535):
                return None
        else:
            effective_port = _default_port(scheme)

        return (scheme, req_host, effective_port)

    def is_origin_valid(
        self,
        headers: dict[str, str],
        duplicate_headers: set[str] | None = None,
    ) -> bool:
        """Validate client Origin against the proxy's trusted (scheme, host, effective_port).

        Allows absent Origin (CLI / curl requests).
        Rejects malformed Origins and scheme/host/effective_port mismatches.
        """
        if duplicate_headers and "origin" in duplicate_headers:
            return False
        origin = headers.get("origin")
        if origin is None:
            return True
        parsed_origin = parse_origin(origin)
        if parsed_origin is None:
            return False
        trusted = self._trusted_origin(headers, duplicate_headers=duplicate_headers)
        if trusted is None:
            return False
        if parsed_origin == trusted:
            return True

        o_scheme, o_host, o_port = parsed_origin
        t_scheme, t_host, t_port = trusted
        # Never allow allowed_origins to bypass a scheme mismatch for the listener's own (host, effective_port).
        if (o_host, o_port) == (t_host, t_port) and o_scheme != t_scheme:
            return False
        if (
            self._public_origin_tuple is None
            and not self.trust_forwarded_proto
            and self._configured_host not in ("0.0.0.0", "::", "")
            and o_port == self.port
            and self._is_host_allowed_for_listener(o_host)
            and o_scheme != self._scheme
        ):
            return False

        return parsed_origin in self._allowed_origins

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await asyncio.start_server(
            self._handle_client,
            self._configured_host,
            self._configured_port,
        )
        if self._server.sockets:
            self._port = int(self._server.sockets[0].getsockname()[1])

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def __aenter__(self) -> PlaygroundProxyServer:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.stop()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await reader.readline()
            if not line:
                writer.close()
                return

            req_line = line.decode("latin1").strip()
            parts = req_line.split(" ", 2)
            if len(parts) < 2:
                writer.close()
                return

            method = parts[0].upper()
            raw_path = parts[1]
            parsed_url = urllib.parse.urlsplit(raw_path)
            pathname = parsed_url.path

            headers: dict[str, str] = {}
            header_list: list[tuple[str, str]] = []
            duplicate_headers: set[str] = set()
            while True:
                hline = await reader.readline()
                if hline in (b"\r\n", b"\n", b""):
                    break
                h_str = hline.decode("latin1").rstrip("\r\n")
                k, _, v = h_str.partition(":")
                key = k.strip()
                val = v.strip()
                key_low = key.lower()
                if key_low in headers:
                    duplicate_headers.add(key_low)
                headers[key_low] = val
                header_list.append((key, val))

            # 1. WebSocket upgrade check
            upgrade_tokens = [tok.strip().lower() for tok in headers.get("upgrade", "").split(",") if tok.strip()]
            is_ws = "websocket" in upgrade_tokens
            if is_ws:
                if pathname not in ALLOWED_WS_PATHS:
                    _send_response(writer, 404, "Not Found", b"WebSocket endpoint not allowed")
                    writer.close()
                    return

            # Origin validation on all WebSocket upgrades and all non-GET/HEAD HTTP requests
            if is_ws or (method not in ("GET", "HEAD")):
                if not self.is_origin_valid(headers, duplicate_headers=duplicate_headers):
                    _send_forbidden_origin(writer)
                    writer.close()
                    return

            if is_ws:
                await self._proxy_websocket(
                    reader,
                    writer,
                    line,
                    header_list,
                    headers=headers,
                    duplicate_headers=duplicate_headers,
                )
                return

            # 2. HTTP API proxy check (/api/v1/*)
            if pathname.startswith("/api/v1/"):
                await self._proxy_http(
                    reader,
                    writer,
                    line,
                    method,
                    headers,
                    header_list,
                    duplicate_headers=duplicate_headers,
                )
                return

            # 3. Static asset serving
            await self._serve_static(writer, method, pathname)

        except Exception:
            with contextlib.suppress(Exception):
                writer.close()

    async def _proxy_websocket(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        initial_line: bytes,
        header_list: list[tuple[str, str]],
        headers: dict[str, str] | None = None,
        duplicate_headers: set[str] | None = None,
    ) -> None:
        if headers is not None and not self.is_origin_valid(headers, duplicate_headers=duplicate_headers):
            _send_forbidden_origin(writer)
            writer.close()
            return

        try:
            u_reader, u_writer = await asyncio.open_connection(self._u_host, self._u_port)
        except Exception as exc:
            _send_response(writer, 502, "Bad Gateway", f"Cannot connect to armd: {exc}".encode())
            writer.close()
            return

        u_writer.write(initial_line)
        for k, v in header_list:
            k_low = k.lower()
            if k_low == "host":
                u_writer.write(f"Host: {self._u_netloc}\r\n".encode("latin1"))
            elif k_low in ("origin", "referer"):
                continue
            else:
                u_writer.write(f"{k}: {v}\r\n".encode("latin1"))
        u_writer.write(f"Origin: {self._target_origin}\r\n".encode("latin1"))
        u_writer.write(b"\r\n")
        await u_writer.drain()

        async def pipe(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
            try:
                while True:
                    chunk = await src.read(65536)
                    if not chunk:
                        break
                    dst.write(chunk)
                    await dst.drain()
            except Exception:
                pass
            finally:
                with contextlib.suppress(Exception):
                    dst.close()

        t1 = asyncio.create_task(pipe(reader, u_writer))
        t2 = asyncio.create_task(pipe(u_reader, writer))
        await asyncio.wait([t1, t2], return_when=asyncio.FIRST_COMPLETED)

    async def _proxy_http(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        initial_line: bytes,
        method: str,
        headers: dict[str, str],
        header_list: list[tuple[str, str]],
        duplicate_headers: set[str] | None = None,
    ) -> None:
        if method not in ("GET", "HEAD") and not self.is_origin_valid(headers, duplicate_headers=duplicate_headers):
            _send_forbidden_origin(writer)
            writer.close()
            return

        # Read body if present
        cl_str = headers.get("content-length")
        content_length = int(cl_str) if cl_str and cl_str.isascii() and cl_str.isdigit() else 0
        body = await reader.readexactly(content_length) if content_length > 0 else b""

        try:
            u_reader, u_writer = await asyncio.open_connection(self._u_host, self._u_port)
        except Exception as exc:
            _send_response(writer, 502, "Bad Gateway", f"Cannot connect to armd: {exc}".encode())
            writer.close()
            return

        u_writer.write(initial_line)
        has_conn = False
        for k, v in header_list:
            k_low = k.lower()
            if k_low == "host":
                u_writer.write(f"Host: {self._u_netloc}\r\n".encode("latin1"))
            elif k_low in ("origin", "referer"):
                continue
            elif k_low == "connection":
                u_writer.write(b"Connection: close\r\n")
                has_conn = True
            else:
                u_writer.write(f"{k}: {v}\r\n".encode("latin1"))
        if not has_conn:
            u_writer.write(b"Connection: close\r\n")
        u_writer.write(f"Origin: {self._target_origin}\r\n".encode("latin1"))
        u_writer.write(f"Referer: {self._target_origin}/\r\n".encode("latin1"))
        u_writer.write(b"\r\n")
        if body:
            u_writer.write(body)
        await u_writer.drain()

        # Read upstream response and pipe to client
        try:
            while True:
                resp_chunk = await u_reader.read(65536)
                if not resp_chunk:
                    break
                writer.write(resp_chunk)
                await writer.drain()
        finally:
            with contextlib.suppress(Exception):
                u_writer.close()
            with contextlib.suppress(Exception):
                writer.close()

    async def _serve_static(self, writer: asyncio.StreamWriter, method: str, pathname: str) -> None:
        rel = pathname.lstrip("/")
        target_path = (self.static_dir / rel).resolve()

        # Safe path containment
        try:
            target_path.relative_to(self.static_dir)
        except ValueError:
            _send_response(writer, 403, "Forbidden", b"Access denied")
            writer.close()
            return

        file_to_serve: Path | None = None
        if target_path.is_file():
            file_to_serve = target_path
        elif target_path.is_dir() and (target_path / "index.html").is_file():
            file_to_serve = target_path / "index.html"
        else:
            filename = pathname.split("/")[-1]
            has_ext = "." in filename and not filename.startswith(".")
            if not has_ext:
                # SPA fallback only for extensionless routes
                index_candidate = self.static_dir / "index.html"
                if index_candidate.is_file():
                    file_to_serve = index_candidate

        if file_to_serve is None or not file_to_serve.is_file():
            _send_response(writer, 404, "Not Found", b"File not found")
            writer.close()
            return

        data = file_to_serve.read_bytes()
        ext = file_to_serve.suffix.lower()
        mime = MIME_TYPES.get(ext, "application/octet-stream")

        resp_headers = [
            ("Content-Type", mime),
            ("Content-Length", str(len(data))),
            ("Connection", "close"),
            ("Access-Control-Allow-Origin", "*"),
        ]
        if self.enable_coop:
            resp_headers.append(("Cross-Origin-Opener-Policy", "same-origin"))
            resp_headers.append(("Cross-Origin-Embedder-Policy", "require-corp"))
            resp_headers.append(("Cross-Origin-Resource-Policy", "same-origin"))

        body = b"" if method == "HEAD" else data
        _send_response(writer, 200, "OK", body, resp_headers)
        writer.close()
