"""Tests for total monotonic request deadlines in ``rebot._http`` (HTTPS path)."""

from __future__ import annotations

import shutil
import socket
import ssl
import subprocess
import threading
import time
from pathlib import Path

import pytest

from rebot import _http


def _make_self_signed_cert(tmp_path: Path) -> tuple[Path, Path]:
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("openssl binary not available")
    cert_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    return cert_path, key_path


def _start_tls_trickle_server(
    cert_path: Path,
    key_path: Path,
    *,
    chunk_delay_s: float = 0.04,
    num_chunks: int = 12,
    delay_before_headers_s: float = 0.0,
):
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    stop = threading.Event()

    def serve() -> None:
        while not stop.is_set():
            try:
                srv.settimeout(0.2)
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            try:
                with server_ctx.wrap_socket(conn, server_side=True) as tls:
                    tls.settimeout(2.0)
                    tls.recv(4096)
                    if delay_before_headers_s > 0:
                        time.sleep(delay_before_headers_s)
                    chunk_payload = b"abcdefghij"  # 10 bytes
                    total_len = len(chunk_payload) * num_chunks
                    tls.sendall(
                        f"HTTP/1.1 200 OK\r\nContent-Length: {total_len}\r\nConnection: close\r\n\r\n".encode("ascii")
                    )
                    for _ in range(num_chunks):
                        if stop.is_set():
                            break
                        time.sleep(chunk_delay_s)
                        tls.sendall(chunk_payload)
            except OSError:
                pass

    t = threading.Thread(target=serve, daemon=True)
    t.start()

    def close() -> None:
        stop.set()
        try:
            srv.close()
        except OSError:
            pass
        t.join(timeout=2.0)

    return port, close


def test_https_request_enforces_total_monotonic_deadline_on_slow_body(tmp_path, monkeypatch):
    cert_path, key_path = _make_self_signed_cert(tmp_path)
    # Each chunk arrives every 40ms (< 150ms per-read), 12 chunks = ~480ms total > 150ms deadline
    port, close_srv = _start_tls_trickle_server(cert_path, key_path, chunk_delay_s=0.04, num_chunks=12)

    client_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client_ctx.load_verify_locations(cafile=str(cert_path))
    client_ctx.check_hostname = False
    monkeypatch.setattr(ssl, "create_default_context", lambda: client_ctx)

    try:
        t0 = time.monotonic()
        with pytest.raises(_http.HttpTimeout):
            _http.request("GET", f"https://127.0.0.1:{port}/slow", timeout=0.15)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.40, f"HTTPS trickle took {elapsed:.3f}s, exceeded total deadline 0.15s"
    finally:
        close_srv()


def test_https_request_succeeds_within_deadline(tmp_path, monkeypatch):
    cert_path, key_path = _make_self_signed_cert(tmp_path)
    port, close_srv = _start_tls_trickle_server(cert_path, key_path, chunk_delay_s=0.01, num_chunks=3)

    client_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client_ctx.load_verify_locations(cafile=str(cert_path))
    client_ctx.check_hostname = False
    monkeypatch.setattr(ssl, "create_default_context", lambda: client_ctx)

    try:
        res = _http.request("GET", f"https://127.0.0.1:{port}/fast", timeout=1.0)
        assert res.status == 200
        assert res.body == b"abcdefghij" * 3
    finally:
        close_srv()
