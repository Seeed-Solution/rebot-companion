"""Tests for Contract C ``EmbeddingPublisher``: preprocessing, SHA-256 digests, HTTP handshake/push, and ring buffer."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_companion.embedding_publisher import (
    EmbeddingConfigError,
    EmbeddingDigestMismatchError,
    EmbeddingError,
    EmbeddingHttpError,
    EmbeddingPublisher,
    EmbeddingRingBuffer,
    EmbeddingStaleError,
    EmbeddingWindowError,
    assemble_embedding_input,
    load_preprocess_config,
    preprocess_rgb_frame,
)
from rebot_companion.onnx_policy import (
    _encode_int,
    _encode_message,
    _encode_string,
    _make_node,
    _make_tensor,
    _make_value_info,
)


def _build_flatten_linear_encoder_onnx(weight: np.ndarray, bias: np.ndarray, *, chw: tuple[int, int, int]) -> bytes:
    """Build a valid ONNX encoder: Flatten(image[1, C, H, W]) -> MatMul(W) -> Add(B) -> embedding[1, D]."""
    w = np.asarray(weight, dtype=np.float32)
    b = np.asarray(bias, dtype=np.float32)
    c, h, width = chw
    in_dim, out_dim = w.shape
    assert in_dim == c * h * width

    nodes = [
        _make_node("Flatten", ["image"], ["flat"], "n_flat"),
        _make_node("MatMul", ["flat", "W"], ["mm"], "n_mm"),
        _make_node("Add", ["mm", "B"], ["embedding"], "n_add"),
    ]
    inits = [_make_tensor("W", w), _make_tensor("B", b)]
    vi_in = _make_value_info("image", 1, [1, c, h, width])
    vi_out = _make_value_info("embedding", 1, [1, out_dim])
    graph = b"".join(
        [
            *[_encode_message(1, n) for n in nodes],
            _encode_string(2, "encoder_graph"),
            *[_encode_message(5, t) for t in inits],
            _encode_message(11, vi_in),
            _encode_message(12, vi_out),
        ]
    )
    opset = _encode_string(1, "") + _encode_int(2, 13)
    return (
        _encode_int(1, 8)
        + _encode_string(2, "rebot-companion-test")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )


class _StrictMockArmdVisionClient:
    """Fake armd peer enforcing the exact Rust clock-handshake and vision/embedding wire contract (C1/C11)."""

    def __init__(
        self,
        *,
        ttl_ms: float = 400.0,
        expected_encoder_sha256: str | None = None,
        expected_preprocess_sha256: str | None = None,
        expected_embedding_dim: int | None = None,
        max_staleness_ms: float = 500.0,
        max_future_skew_ms: float = 25.0,
        server_clock_offset_ms: float = 9000.0,
        same_host: bool = True,
        handshake_rtt_ms: float = 0.0,
        max_handshake_rtt_ms: float | None = None,
        max_effective_uncertainty_ms: float | None = None,
    ) -> None:
        self.ttl_ms = float(ttl_ms)
        self.expected_encoder_sha256 = expected_encoder_sha256
        self.expected_preprocess_sha256 = expected_preprocess_sha256
        self.expected_embedding_dim = expected_embedding_dim
        self.max_staleness_ms = float(max_staleness_ms)
        self.max_future_skew_ms = float(max_future_skew_ms)
        self.server_clock_offset_ms = float(server_clock_offset_ms)
        self.same_host = bool(same_host)
        self.handshake_rtt_ms = float(handshake_rtt_ms)
        self.max_handshake_rtt_ms = (
            float(max_handshake_rtt_ms)
            if max_handshake_rtt_ms is not None
            else (50.0 if self.same_host else 200.0)
        )
        self.max_effective_uncertainty_ms = (
            float(max_effective_uncertainty_ms)
            if max_effective_uncertainty_ms is not None
            else (50.0 if self.same_host else 150.0)
        )

        self.sim_producer_now_ms = 1000.0
        self.generation = 0
        self.active_epoch: int | None = None
        self.active_enc_sha: str | None = None
        self.active_prep_sha: str | None = None
        self.active_dim: int | None = None
        self.handshake_expires_server_ms = -1.0
        self.clock_offset_ms = 0.0
        self.effective_uncertainty_ms = 0
        self.last_frame_id = 0
        self.last_captured_at_ms = -1

        self._challenge_seq = 0
        self._pending_challenges: dict[str, dict[str, Any]] = {}
        self.fail_next_embedding_status: int | None = None
        self.fail_next_embedding_body: dict[str, Any] | None = None
        self.handshakes: list[dict[str, Any]] = []
        self.handshake_requests: list[dict[str, Any]] = []
        self.embeddings: list[dict[str, Any]] = []

    @staticmethod
    def _is_64_hex(val: Any) -> bool:
        return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)

    @staticmethod
    def _make_resp(status: int, body: dict[str, Any]) -> Any:
        class _Resp:
            status_code = status

            def raise_for_status(self) -> None:
                if status >= 400:
                    raise RuntimeError(f"HTTP {status}: {body.get('error', body)}")

            def json(self) -> dict[str, Any]:
                return body

        return _Resp()

    def request(self, method: str, path: str, json: Any = None, **kwargs: Any) -> Any:
        assert method == "POST"
        if not isinstance(json, dict):
            return self._make_resp(400, {"error": "JSON object required"})

        server_now_ms = self.sim_producer_now_ms + self.server_clock_offset_ms

        if path == "/api/v1/vision/clock-handshake":
            required = (
                "phase",
                "producer_monotonic_ms",
                "producer_uncertainty_ms",
                "producer_epoch",
                "encoder_artifact_sha256",
                "preprocess_config_sha256",
                "embedding_dim",
            )
            missing = [k for k in required if k not in json]
            if missing:
                return self._make_resp(400, {"error": f"missing clock-handshake fields: {missing}"})

            phase = json["phase"]
            prod_mono = json["producer_monotonic_ms"]
            prod_unc = json["producer_uncertainty_ms"]
            epoch = json["producer_epoch"]
            enc_sha = json["encoder_artifact_sha256"]
            prep_sha = json["preprocess_config_sha256"]
            dim = json["embedding_dim"]

            if isinstance(prod_mono, bool) or not isinstance(prod_mono, int) or prod_mono < 0:
                return self._make_resp(400, {"error": "invalid producer_monotonic_ms"})
            if isinstance(prod_unc, bool) or not isinstance(prod_unc, int) or prod_unc < 0:
                return self._make_resp(400, {"error": "invalid producer_uncertainty_ms"})
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
                return self._make_resp(400, {"error": "invalid producer_epoch"})
            if not self._is_64_hex(enc_sha) or not self._is_64_hex(prep_sha):
                return self._make_resp(400, {"error": "invalid sha256 digest"})
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
                return self._make_resp(400, {"error": "invalid embedding_dim"})
            if self.expected_encoder_sha256 and enc_sha != self.expected_encoder_sha256:
                return self._make_resp(409, {"error": "encoder_artifact_sha256 mismatch", "code": "ARTIFACT_MISMATCH"})
            if self.expected_preprocess_sha256 and prep_sha != self.expected_preprocess_sha256:
                return self._make_resp(
                    409, {"error": "preprocess_config_sha256 mismatch", "code": "ARTIFACT_MISMATCH"}
                )
            if self.expected_embedding_dim is not None and dim != self.expected_embedding_dim:
                return self._make_resp(400, {"error": "embedding_dim mismatch"})

            self.handshake_requests.append(dict(json))

            if phase == "init":
                self._challenge_seq += 1
                challenge_id = f"ch-{self._challenge_seq}"
                server_t0_ms = server_now_ms
                self._pending_challenges[challenge_id] = {
                    "server_t0_ms": server_t0_ms,
                    "prod_t0_ms": prod_mono,
                    "prod_unc": prod_unc,
                    "epoch": epoch,
                    "enc_sha": enc_sha,
                    "prep_sha": prep_sha,
                    "dim": dim,
                }
                if self.handshake_rtt_ms > 0.0:
                    self.sim_producer_now_ms += self.handshake_rtt_ms
                return self._make_resp(
                    200,
                    {
                        "phase": "challenge",
                        "challenge_id": challenge_id,
                        "server_monotonic_ms": int(round(server_t0_ms)),
                    },
                )

            if phase == "confirm":
                challenge_id = json.get("challenge_id")
                rtt_ms = json.get("rtt_ms")
                if not isinstance(challenge_id, str) or not challenge_id:
                    return self._make_resp(400, {"error": "missing challenge_id"})
                if isinstance(rtt_ms, bool) or not isinstance(rtt_ms, int) or rtt_ms < 0:
                    return self._make_resp(400, {"error": "invalid rtt_ms"})
                ch = self._pending_challenges.pop(challenge_id, None)
                if ch is None:
                    return self._make_resp(409, {"error": "unknown or expired challenge_id"})
                if (epoch, enc_sha, prep_sha, dim, prod_unc) != (
                    ch["epoch"],
                    ch["enc_sha"],
                    ch["prep_sha"],
                    ch["dim"],
                    ch["prod_unc"],
                ):
                    return self._make_resp(409, {"error": "confirm payload mismatch with init challenge"})

                server_rtt_ms = max(0.0, server_now_ms - float(ch["server_t0_ms"]))
                measured_rtt_ms = max(server_rtt_ms, float(rtt_ms))
                server_uncertainty_ms = max(1, math.ceil(measured_rtt_ms / 2.0))
                effective_uncertainty_ms = int(server_uncertainty_ms + prod_unc)

                if measured_rtt_ms > self.max_handshake_rtt_ms:
                    return self._make_resp(
                        422,
                        {
                            "error": (
                                f"handshake RTT {measured_rtt_ms:.1f} ms exceeds limit "
                                f"{self.max_handshake_rtt_ms:g} ms"
                            ),
                            "code": "HANDSHAKE_RTT_EXCEEDED",
                        },
                    )
                if effective_uncertainty_ms > self.max_effective_uncertainty_ms or (
                    effective_uncertainty_ms >= self.max_staleness_ms
                ):
                    return self._make_resp(
                        422,
                        {
                            "error": f"effective uncertainty {effective_uncertainty_ms} ms exceeds limit",
                            "code": "HANDSHAKE_UNCERTAINTY_EXCEEDED",
                        },
                    )

                server_mid_ms = 0.5 * (float(ch["server_t0_ms"]) + server_now_ms)
                prod_mid_ms = 0.5 * (float(ch["prod_t0_ms"]) + float(prod_mono))
                self.generation += 1
                self.clock_offset_ms = server_mid_ms - prod_mid_ms
                self.active_epoch = epoch
                self.active_enc_sha = enc_sha
                self.active_prep_sha = prep_sha
                self.active_dim = dim
                self.effective_uncertainty_ms = effective_uncertainty_ms
                self.handshake_expires_server_ms = float(ch["server_t0_ms"]) + self.ttl_ms
                self.handshakes.append(dict(json))
                return self._make_resp(
                    200,
                    {
                        "phase": "confirmed",
                        "handshake_generation": self.generation,
                        "ttl_ms": self.ttl_ms,
                        "server_monotonic_ms": int(round(server_now_ms)),
                        "server_uncertainty_ms": server_uncertainty_ms,
                        "effective_uncertainty_ms": effective_uncertainty_ms,
                    },
                )

            return self._make_resp(400, {"error": f"unsupported clock-handshake phase {phase!r}"})

        if path == "/api/v1/vision/embedding":
            if self.fail_next_embedding_status is not None:
                code = self.fail_next_embedding_status
                body = self.fail_next_embedding_body or {"error": "injected HTTP failure"}
                self.fail_next_embedding_status = None
                self.fail_next_embedding_body = None
                return self._make_resp(code, body)

            required = (
                "frame_id",
                "captured_at_ms",
                "oldest_captured_at_ms",
                "producer_epoch",
                "handshake_generation",
                "encoder_artifact_sha256",
                "preprocess_config_sha256",
                "embedding",
            )
            missing = [k for k in required if k not in json]
            if missing:
                return self._make_resp(400, {"error": f"missing embedding fields: {missing}"})

            if self.generation < 1 or server_now_ms > self.handshake_expires_server_ms:
                return self._make_resp(409, {"error": "handshake expired or missing", "code": "HANDSHAKE_EXPIRED"})
            if json["producer_epoch"] != self.active_epoch:
                return self._make_resp(409, {"error": "producer_epoch mismatch", "code": "EPOCH_MISMATCH"})
            if json["handshake_generation"] != self.generation:
                return self._make_resp(
                    409, {"error": "handshake_generation mismatch", "code": "HANDSHAKE_MISMATCH"}
                )
            if (
                json["encoder_artifact_sha256"] != self.active_enc_sha
                or json["preprocess_config_sha256"] != self.active_prep_sha
            ):
                return self._make_resp(
                    409, {"error": "digest mismatch against handshake", "code": "ARTIFACT_MISMATCH"}
                )

            fid = json["frame_id"]
            cap_ms = json["captured_at_ms"]
            oldest_cap_ms = json["oldest_captured_at_ms"]
            emb = json["embedding"]
            if isinstance(fid, bool) or not isinstance(fid, int) or fid <= self.last_frame_id:
                return self._make_resp(
                    409, {"error": f"non-monotonic frame_id {fid}", "code": "NON_MONOTONIC_FRAME_ID"}
                )
            if isinstance(cap_ms, bool) or not isinstance(cap_ms, int) or cap_ms < self.last_captured_at_ms:
                return self._make_resp(409, {"error": f"non-monotonic captured_at_ms {cap_ms}"})
            if isinstance(oldest_cap_ms, bool) or not isinstance(oldest_cap_ms, int) or oldest_cap_ms < 0:
                return self._make_resp(400, {"error": f"invalid oldest_captured_at_ms {oldest_cap_ms!r}"})
            if oldest_cap_ms > cap_ms:
                return self._make_resp(400, {"error": "oldest_captured_at_ms > captured_at_ms"})

            est_server_cap_ms = float(cap_ms) + self.clock_offset_ms
            est_server_oldest_ms = float(oldest_cap_ms) + self.clock_offset_ms
            if est_server_cap_ms > server_now_ms + self.max_future_skew_ms:
                return self._make_resp(422, {"error": "captured_at_ms in future"})
            if (server_now_ms - est_server_oldest_ms) + float(self.effective_uncertainty_ms) > self.max_staleness_ms:
                return self._make_resp(422, {"error": "oldest_captured_at_ms stale (age + uncertainty)"})

            if not isinstance(emb, list) or len(emb) != self.active_dim or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in emb
            ):
                return self._make_resp(400, {"error": "invalid embedding vector"})

            self.last_frame_id = fid
            self.last_captured_at_ms = cap_ms
            self.embeddings.append(dict(json))
            return self._make_resp(200, {"ok": True, "frame_id": fid})

        raise AssertionError(f"Unexpected path {path}")


def test_preprocess_config_deterministic_rgb_resize_and_normalization(tmp_path: Path) -> None:
    prep_path = tmp_path / "preprocess.json"
    prep_dict = {
        "height": 4,
        "width": 4,
        "layout": "NCHW",
        "scale": 1.0 / 255.0,
        "mean": [0.5, 0.25, 0.0],
        "std": [0.5, 0.5, 1.0],
        "resize_method": "bilinear",
    }
    prep_bytes = (json.dumps(prep_dict, indent=2) + "\n").encode("utf-8")
    prep_path.write_bytes(prep_bytes)

    cfg, sha = load_preprocess_config(prep_path)
    assert sha == hashlib.sha256(prep_bytes).hexdigest()
    assert (cfg.height, cfg.width, cfg.layout) == (4, 4, "NCHW")

    img = np.arange(8 * 6 * 3, dtype=np.uint8).reshape(8, 6, 3)
    out1 = preprocess_rgb_frame(img, cfg)
    out2 = preprocess_rgb_frame(img, cfg)
    assert out1.shape == (1, 3, 4, 4)
    assert out1.dtype == np.float32
    np.testing.assert_array_equal(out1, out2)

    exact_img = np.full((4, 4, 3), 255, dtype=np.uint8)
    out_exact = preprocess_rgb_frame(exact_img, cfg)
    np.testing.assert_allclose(out_exact[0, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(out_exact[0, 1], 1.5, atol=1e-6)
    np.testing.assert_allclose(out_exact[0, 2], 1.0, atol=1e-6)

    bad_path = tmp_path / "bad_prep.json"
    bad_path.write_text(json.dumps({"height": 4, "width": 4, "mean": [0.0, 0.0, 0.0], "std": [1.0, 0.0, 1.0]}))
    with pytest.raises(EmbeddingConfigError, match="strictly positive"):
        load_preprocess_config(bad_path)


def test_embedding_publisher_loads_real_onnx_encoder_and_pins_digests(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")

    w = np.arange(12 * 4, dtype=np.float32).reshape(12, 4) * 0.05
    b = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    enc_bytes = _build_flatten_linear_encoder_onnx(w, b, chw=(3, 2, 2))
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(enc_bytes)

    prep_path = tmp_path / "preprocess.json"
    prep_bytes = json.dumps({"input_size": [2, 2], "layout": "NCHW", "scale": 1.0 / 255.0}).encode("utf-8")
    prep_path.write_bytes(prep_bytes)

    expected_enc_sha = hashlib.sha256(enc_bytes).hexdigest()
    expected_prep_sha = hashlib.sha256(prep_bytes).hexdigest()

    pub = EmbeddingPublisher(
        encoder_path=enc_path,
        preprocess_path=prep_path,
        history_len=1,
        expected_encoder_sha256=expected_enc_sha,
        expected_preprocess_sha256=expected_prep_sha,
    )
    assert pub.encoder_artifact_sha256 == expected_enc_sha
    assert pub.preprocess_config_sha256 == expected_prep_sha
    assert pub.embedding_dim == 4

    frame = np.full((2, 2, 3), 255, dtype=np.uint8)
    emb = pub.encode_frame(frame)
    expected_emb = np.ones((1, 12), dtype=np.float32) @ w + b
    np.testing.assert_allclose(emb, expected_emb.reshape(-1), atol=1e-5)

    with pytest.raises(EmbeddingDigestMismatchError, match="Encoder SHA-256 mismatch"):
        EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            expected_encoder_sha256="0" * 64,
        )
    with pytest.raises(EmbeddingDigestMismatchError, match="Preprocess config SHA-256 mismatch"):
        EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            expected_preprocess_sha256="f" * 64,
        )


def test_embedding_publisher_http_clock_handshake_ttl_refresh_and_monotonic_push(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")

    w = np.ones((3 * 4 * 4, 6), dtype=np.float32) * 0.02
    b = np.zeros((6,), dtype=np.float32)
    enc_bytes = _build_flatten_linear_encoder_onnx(w, b, chw=(3, 4, 4))
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(enc_bytes)

    prep_path = tmp_path / "preprocess.json"
    prep_bytes = json.dumps({"height": 4, "width": 4, "layout": "NCHW"}).encode("utf-8")
    prep_path.write_bytes(prep_bytes)

    enc_sha = hashlib.sha256(enc_bytes).hexdigest()
    prep_sha = hashlib.sha256(prep_bytes).hexdigest()

    client = _StrictMockArmdVisionClient(
        ttl_ms=400.0,
        expected_encoder_sha256=enc_sha,
        expected_preprocess_sha256=prep_sha,
        expected_embedding_dim=6,
        max_staleness_ms=300.0,
    )
    pub = EmbeddingPublisher(
        encoder_path=enc_path,
        preprocess_path=prep_path,
        embedding_dim=6,
        history_len=4,
        max_staleness_ms=300.0,
        max_window_span_ms=700.0,
        client=client,
        producer_epoch=42,
        producer_uncertainty_ms=3,
    )

    frame = np.full((4, 4, 3), 128, dtype=np.uint8)

    # First HTTP push triggers clock-handshake gen=1 at t=1000
    client.sim_producer_now_ms = 1000.0
    pub.publish_frame(frame, captured_at_ms=1000.0, now_ms=1000.0, mode="http")
    # Second & third pushes within TTL reuse gen=1
    client.sim_producer_now_ms = 1100.0
    pub.publish_frame(frame, captured_at_ms=1100.0, now_ms=1100.0, mode="http")
    client.sim_producer_now_ms = 1200.0
    pub.publish_frame(frame, captured_at_ms=1200.0, now_ms=1200.0, mode="http")

    assert len(client.handshakes) == 1
    hs = client.handshakes[0]
    assert hs["producer_monotonic_ms"] == 1000
    assert hs["producer_uncertainty_ms"] == 3
    assert hs["producer_epoch"] == 42
    assert hs["encoder_artifact_sha256"] == enc_sha
    assert hs["preprocess_config_sha256"] == prep_sha
    assert hs["embedding_dim"] == 6
    assert [e["frame_id"] for e in client.embeddings] == [1, 2, 3]
    assert all(e["handshake_generation"] == 1 for e in client.embeddings)

    # At t=1320 (within 100ms margin of 1400ms TTL expiry), proactive refresh occurs -> gen=2
    client.sim_producer_now_ms = 1320.0
    pub.publish_frame(frame, captured_at_ms=1320.0, now_ms=1320.0, mode="http")
    assert len(client.handshakes) == 2
    assert client.handshakes[-1]["producer_monotonic_ms"] == 1320
    assert client.embeddings[-1]["handshake_generation"] == 2
    assert client.embeddings[-1]["frame_id"] == 4
    assert client.embeddings[-1]["captured_at_ms"] == 1320
    assert client.embeddings[-1]["producer_epoch"] == 42
    assert client.embeddings[-1]["encoder_artifact_sha256"] == enc_sha
    assert client.embeddings[-1]["preprocess_config_sha256"] == prep_sha
    assert isinstance(client.embeddings[-1]["embedding"], list)
    assert len(client.embeddings[-1]["embedding"]) == 6

    # Backwards captured_at_ms rejected locally without sending HTTP request
    client.sim_producer_now_ms = 1350.0
    with pytest.raises(EmbeddingStaleError, match="Non-monotonic"):
        pub.publish_frame(frame, captured_at_ms=1300.0, now_ms=1350.0, mode="http")
    assert len(client.embeddings) == 4


def test_c2_live_encoder_provenance_forbids_mixing_and_unapproved_http_fn(tmp_path: Path) -> None:
    enc_path = tmp_path / "encoder.onnx"
    enc_bytes = b"not-a-real-onnx"
    enc_path.write_bytes(enc_bytes)
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(json.dumps({"height": 2, "width": 2, "layout": "NCHW"}).encode("utf-8"))

    # Mixing encoder_path/encoder_bytes and encoder_fn is forbidden
    with pytest.raises(EmbeddingConfigError, match="CANNOT_MIX_ENCODER_PATH_AND_FN"):
        EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            encoder_fn=lambda _x: np.zeros((4,), dtype=np.float32),
            embedding_dim=4,
        )
    with pytest.raises(ValueError, match="CANNOT_MIX_ENCODER_PATH_AND_FN"):
        EmbeddingPublisher(
            encoder_bytes=enc_bytes,
            preprocess_path=prep_path,
            encoder_fn=lambda _x: np.zeros((4,), dtype=np.float32),
            embedding_dim=4,
        )

    # Callable encoder_fn cannot target HTTP delivery to armd without explicit test opt-in,
    # and is ALWAYS forbidden against a real armd_url or ArmdClient even with allow_test_encoder_http=True (C-R2-1).
    from rebot.client import ArmdClient

    strict_peer = _StrictMockArmdVisionClient()
    with pytest.raises(EmbeddingConfigError, match="ENCODER_FN_HTTP_FORBIDDEN"):
        EmbeddingPublisher(
            preprocess_path=prep_path,
            encoder_fn=lambda _x: np.zeros((4,), dtype=np.float32),
            embedding_dim=4,
            client=strict_peer,
        )
    with pytest.raises(EmbeddingConfigError, match="ENCODER_FN_HTTP_FORBIDDEN"):
        EmbeddingPublisher(
            preprocess_path=prep_path,
            encoder_fn=lambda _x: np.zeros((4,), dtype=np.float32),
            embedding_dim=4,
            armd_url="http://127.0.0.1:8765",
            allow_test_encoder_http=True,
        )
    with pytest.raises(EmbeddingConfigError, match="ENCODER_FN_HTTP_FORBIDDEN"):
        EmbeddingPublisher(
            preprocess_path=prep_path,
            encoder_fn=lambda _x: np.zeros((4,), dtype=np.float32),
            embedding_dim=4,
            client=ArmdClient("http://127.0.0.1:8765"),
            allow_test_encoder_http=True,
        )

    # Inprocess-only encoder_fn uses an ephemeral synthetic SHA, never an approved file's SHA
    inproc_pub = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.zeros((4,), dtype=np.float32),
        embedding_dim=4,
    )
    assert inproc_pub.encoder_artifact_sha256 != hashlib.sha256(enc_bytes).hexdigest()
    assert len(inproc_pub.encoder_artifact_sha256) == 64
    with pytest.raises(EmbeddingConfigError, match="ENCODER_FN_HTTP_FORBIDDEN"):
        inproc_pub.publish_frame(np.zeros((2, 2, 3), dtype=np.uint8), mode="http")

    # Explicit test-only flag permits mock HTTP transport for unit tests
    test_http_pub = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        client=strict_peer,
        allow_test_encoder_http=True,
    )
    strict_peer.sim_producer_now_ms = 500.0
    test_http_pub.publish_frame(np.zeros((2, 2, 3), dtype=np.uint8), captured_at_ms=500.0, now_ms=500.0, mode="http")
    assert len(strict_peer.embeddings) == 1


def test_embedding_publisher_inprocess_t4_ring_buffer_and_bilateral_checks(tmp_path: Path) -> None:
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(json.dumps({"height": 2, "width": 2, "layout": "NCHW"}).encode("utf-8"))

    counter = {"idx": 0}

    def _mock_enc(_x: np.ndarray) -> np.ndarray:
        counter["idx"] += 1
        return np.full((4,), float(counter["idx"]), dtype=np.float32)

    pub = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=_mock_enc,
        embedding_dim=4,
        history_len=4,
        max_staleness_ms=300.0,
        max_window_span_ms=700.0,
    )
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    # 10 Hz pushes: t = 100, 200, 300 (incomplete 3/4)
    for ts in (100.0, 200.0, 300.0):
        pub.publish_frame(frame, captured_at_ms=ts, now_ms=ts, mode="inprocess")
    with pytest.raises(EmbeddingWindowError, match="3/4"):
        pub.get_window(now_ms=320.0, state_captured_at_ms=310.0)

    # 4th frame at t=400 -> span = 300 <= 700, age = 50 <= 300, state skew = 30 <= 300
    pub.publish_frame(frame, captured_at_ms=400.0, now_ms=400.0, mode="inprocess")
    emb_flat, meta = pub.get_window_with_meta(now_ms=450.0, state_captured_at_ms=420.0)
    assert emb_flat.shape == (16,)
    assert meta["frame_ids"] == [1, 2, 3, 4]
    assert meta["span_ms"] == pytest.approx(300.0)
    assert meta["age_ms"] == pytest.approx(50.0)

    state_norm = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=np.float32)
    assembled = assemble_embedding_input(state_norm, emb_flat, embedding_dim=4, history_len=4)
    assert assembled.shape == (7 + 16,)
    np.testing.assert_allclose(assembled[:7], state_norm)
    np.testing.assert_allclose(assembled[7:11], [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(assembled[19:23], [4.0, 4.0, 4.0, 4.0])

    # 5th frame at t=500 -> slides window to [200, 300, 400, 500]
    pub.publish_frame(frame, captured_at_ms=500.0, now_ms=500.0, mode="inprocess")
    emb_slid = pub.get_window(now_ms=550.0, state_captured_at_ms=540.0)
    np.testing.assert_allclose(emb_slid[:4], [2.0, 2.0, 2.0, 2.0])
    np.testing.assert_allclose(emb_slid[12:16], [5.0, 5.0, 5.0, 5.0])

    # Stale newest embedding: now=850 - newest=500 = 350 > 300
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub.get_window(now_ms=850.0, state_captured_at_ms=840.0)

    # Bilateral state-to-embedding skew: |state=150 - newest=500| = 350 > 300
    with pytest.raises(EmbeddingStaleError, match="bilateral skew"):
        pub.get_window(now_ms=520.0, state_captured_at_ms=150.0)

    # Future timestamp check (> tolerance 25ms)
    with pytest.raises(EmbeddingStaleError, match="in the future"):
        pub.get_window(now_ms=400.0, state_captured_at_ms=400.0)

    # Window span exceeded (> 700ms): push frame at t=1100 -> window [300, 400, 500, 1100], span=800 > 700
    pub.publish_frame(frame, captured_at_ms=1100.0, now_ms=1100.0, mode="inprocess")
    with pytest.raises(EmbeddingWindowError, match="max_window_span_ms"):
        pub.get_window(now_ms=1150.0, state_captured_at_ms=1140.0)


def test_c3_c4_atomic_push_failures_and_oldest_frame_age_budget(tmp_path: Path) -> None:
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(json.dumps({"height": 2, "width": 2, "layout": "NCHW"}).encode("utf-8"))

    # C3: rejected pushes never mutate ring buffer or advance frame_id / watermark
    pub = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        history_len=2,
        max_staleness_ms=300.0,
        max_window_span_ms=700.0,
    )
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    pub.publish_frame(frame, captured_at_ms=1000.0, now_ms=1000.0, mode="inprocess")
    assert len(pub.ring_buffer) == 1

    # Future-skewed (> 25ms)
    with pytest.raises(EmbeddingStaleError, match="in the future"):
        pub.push_inprocess([1.0, 2.0, 3.0, 4.0], captured_at_ms=1040.0, now_ms=1000.0)
    # C-R2-2: future clip_end_ms / clip_start_ms rejected before mutating _buf
    with pytest.raises(EmbeddingStaleError, match="Clip bounds"):
        pub.push_inprocess(
            [1.0, 2.0, 3.0, 4.0],
            captured_at_ms=1000.0,
            now_ms=1000.0,
            window_start_ms=1000.0,
            window_end_ms=1040.0,
        )
    # Stale at push (> 300ms)
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub.push_inprocess([1.0, 2.0, 3.0, 4.0], captured_at_ms=1050.0, now_ms=1500.0)
    # Non-finite
    with pytest.raises(EmbeddingConfigError, match="non-finite"):
        pub.push_inprocess([1.0, np.nan, 3.0, 4.0], captured_at_ms=1100.0, now_ms=1100.0)
    # Wrong dim
    with pytest.raises(EmbeddingConfigError, match="Expected 1D embedding"):
        pub.push_inprocess([1.0, 2.0], captured_at_ms=1100.0, now_ms=1100.0)

    assert len(pub.ring_buffer) == 1
    assert pub._frame_id == 1

    # Next valid frame gets frame_id == 2 cleanly
    te2 = pub.publish_frame(frame, captured_at_ms=1100.0, now_ms=1100.0, mode="inprocess")
    assert te2.frame_id == 2
    assert len(pub.ring_buffer) == 2

    # C4: oldest-frame age check now - oldest_ms <= max_window_span_ms (not just newest - oldest)
    ring_c4 = EmbeddingRingBuffer(embedding_dim=4, history_len=2, max_staleness_ms=500.0, max_window_span_ms=2000.0)
    ring_c4.push([1.0, 1.0, 1.0, 1.0], captured_at_ms=1000.0, now_ms=1000.0)
    ring_c4.push([2.0, 2.0, 2.0, 2.0], captured_at_ms=2900.0, now_ms=2900.0)
    # At now=3100: newest - oldest = 1900 <= 2000, age = 200 <= 500, BUT oldest_age = 3100 - 1000 = 2100 > 2000!
    with pytest.raises(EmbeddingWindowError, match="Oldest embedding age 2100.0 ms exceeds max_window_span_ms"):
        ring_c4.assemble(now_ms=3100.0, state_captured_at_ms=3050.0)


def test_c8_c10_encoder_latency_and_temporal_clip_bounds(tmp_path: Path) -> None:
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(json.dumps({"height": 2, "width": 2, "layout": "NCHW"}).encode("utf-8"))

    # C8: slow encoder latency is measured by re-sampling monotonic clock after encoding
    def _slow_enc(_x: np.ndarray) -> np.ndarray:
        time.sleep(0.08)
        return np.ones((4,), dtype=np.float32)

    pub_slow = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=_slow_enc,
        embedding_dim=4,
        history_len=1,
        max_staleness_ms=40.0,
        max_window_span_ms=200.0,
    )
    cap_ms = time.monotonic() * 1000.0
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub_slow.publish_frame(np.zeros((2, 2, 3), dtype=np.uint8), captured_at_ms=cap_ms, mode="inprocess")
    assert len(pub_slow.ring_buffer) == 0

    # C10: T=1 temporal clip validation and atomic rejection without clip mutation
    prep_t3 = tmp_path / "preprocess_t3.json"
    prep_t3.write_bytes(
        json.dumps({"height": 2, "width": 2, "layout": "NCHW", "temporal_frames": 3}).encode("utf-8")
    )
    seen_shapes: list[tuple[int, ...]] = []

    def _vid_enc(clip: np.ndarray) -> np.ndarray:
        seen_shapes.append(tuple(clip.shape))
        return np.ones((4,), dtype=np.float32) * float(len(seen_shapes))

    pub_t3 = EmbeddingPublisher(
        preprocess_path=prep_t3,
        encoder_fn=_vid_enc,
        embedding_dim=4,
        history_len=1,
        max_staleness_ms=300.0,
        max_window_span_ms=500.0,
    )
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    pub_t3.publish_frame(frame, captured_at_ms=1000.0, now_ms=1000.0, mode="inprocess")
    pub_t3.publish_frame(frame, captured_at_ms=1100.0, now_ms=1100.0, mode="inprocess")
    assert len(pub_t3._clip_frames) == 2
    assert seen_shapes[-1] == (1, 3, 3, 2, 2)

    # C-R2-6: after an outage > max_window_span_ms (1000/1100 older than 1700 - 500), stale clip frames
    # are evicted cleanly so recovery succeeds instead of deadlocking forever
    te_rec = pub_t3.publish_frame(frame, captured_at_ms=1700.0, now_ms=1700.0, mode="inprocess")
    assert [ts for _, ts in pub_t3._clip_frames] == [1700.0]
    assert te_rec.window_start_ms == pytest.approx(1700.0)
    assert te_rec.window_end_ms == pytest.approx(1700.0)

    # Normal clip build at t=2185 -> span [1700, 2185] = 485 <= 500
    te2 = pub_t3.publish_frame(frame, captured_at_ms=2185.0, now_ms=2185.0, mode="inprocess")
    assert [ts for _, ts in pub_t3._clip_frames] == [1700.0, 2185.0]
    assert te2.window_start_ms == pytest.approx(1700.0)
    assert te2.window_end_ms == pytest.approx(2185.0)

    # Span exceeded without eviction (1700 is <= 500ms old at now=2200, cap=2215 within +25ms skew -> span=515 > 500)
    # rejected atomically without mutating _clip_frames
    with pytest.raises(EmbeddingWindowError, match="Temporal clip span"):
        pub_t3.publish_frame(frame, captured_at_ms=2215.0, now_ms=2200.0, mode="inprocess")
    assert [ts for _, ts in pub_t3._clip_frames] == [1700.0, 2185.0]

    # C-R2-7: failed delivery (slow encode or HTTP failure) never commits new frame to _clip_frames
    def _slow_vid_enc(clip: np.ndarray) -> np.ndarray:
        time.sleep(0.06)
        return np.ones((4,), dtype=np.float32)

    pub_t3_slow = EmbeddingPublisher(
        preprocess_path=prep_t3,
        encoder_fn=_slow_vid_enc,
        embedding_dim=4,
        history_len=1,
        max_staleness_ms=40.0,
        max_window_span_ms=500.0,
    )
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub_t3_slow.publish_frame(frame, captured_at_ms=time.monotonic() * 1000.0, mode="inprocess")
    assert len(pub_t3_slow._clip_frames) == 0


def test_c16_mode_both_shared_frame_id_and_atomic_http_failure(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")

    w = np.ones((3 * 2 * 2, 4), dtype=np.float32) * 0.1
    b = np.zeros((4,), dtype=np.float32)
    enc_bytes = _build_flatten_linear_encoder_onnx(w, b, chw=(3, 2, 2))
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(enc_bytes)
    prep_path = tmp_path / "preprocess.json"
    prep_bytes = json.dumps({"height": 2, "width": 2, "layout": "NCHW"}).encode("utf-8")
    prep_path.write_bytes(prep_bytes)

    client = _StrictMockArmdVisionClient(
        ttl_ms=5000.0,
        expected_encoder_sha256=hashlib.sha256(enc_bytes).hexdigest(),
        expected_preprocess_sha256=hashlib.sha256(prep_bytes).hexdigest(),
        expected_embedding_dim=4,
        max_staleness_ms=300.0,
    )
    pub = EmbeddingPublisher(
        encoder_path=enc_path,
        preprocess_path=prep_path,
        embedding_dim=4,
        history_len=2,
        max_staleness_ms=300.0,
        max_window_span_ms=700.0,
        client=client,
    )
    frame = np.full((2, 2, 3), 255, dtype=np.uint8)

    client.sim_producer_now_ms = 1000.0
    out1 = pub.publish_frame(frame, captured_at_ms=1000.0, now_ms=1000.0, mode="both")
    assert out1["timed_embedding"].frame_id == 1
    assert out1["http_response"]["frame_id"] == 1
    assert client.embeddings[-1]["frame_id"] == 1
    assert len(pub.ring_buffer) == 1

    # Inject HTTP failure -> local ring buffer MUST NOT advance, while transmitted frame_id=2
    # IS consumed (C-R2-11) so a lost ACK / timeout never causes frame_id=2 to be reused.
    client.fail_next_embedding_status = 500
    client.sim_producer_now_ms = 1100.0
    with pytest.raises(EmbeddingError, match="HTTP 500"):
        pub.publish_frame(frame, captured_at_ms=1100.0, now_ms=1100.0, mode="both")
    assert len(pub.ring_buffer) == 1
    assert pub._frame_id == 2
    assert len(client.embeddings) == 1

    # Recovery push shares fresh frame_id=3 on both HTTP and ring buffer
    client.sim_producer_now_ms = 1150.0
    out2 = pub.publish_frame(frame, captured_at_ms=1150.0, now_ms=1150.0, mode="both")
    assert out2["timed_embedding"].frame_id == 3
    assert out2["http_response"]["frame_id"] == 3
    assert len(pub.ring_buffer) == 2
    _, meta = pub.get_window_with_meta(now_ms=1180.0, state_captured_at_ms=1160.0)
    assert meta["frame_ids"] == [1, 3]


def test_embedding_publisher_t1_video_model_and_thread_safety(tmp_path: Path) -> None:
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(json.dumps({"height": 2, "width": 2, "layout": "NCHW", "temporal_frames": 2}).encode("utf-8"))

    seen_shapes: list[tuple[int, ...]] = []

    def _video_enc(clip: np.ndarray) -> np.ndarray:
        seen_shapes.append(tuple(clip.shape))
        return np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float32)

    pub = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=_video_enc,
        embedding_dim=8,
        history_len=1,
        max_staleness_ms=300.0,
        max_window_span_ms=700.0,
    )

    frame = np.full((2, 2, 3), 255, dtype=np.uint8)
    pub.publish_frame(frame, captured_at_ms=100.0, now_ms=100.0, mode="inprocess")
    assert seen_shapes[-1] == (1, 2, 3, 2, 2)

    emb_t1 = pub.get_window(now_ms=150.0, state_captured_at_ms=140.0)
    assert emb_t1.shape == (8,)

    state_norm = np.zeros((7,), dtype=np.float32)
    emb_norm = {"mean": [1.0] * 8, "std": [2.0] * 8}
    combined = assemble_embedding_input(
        state_norm, emb_t1, embedding_dim=8, history_len=1, embedding_norm=emb_norm
    )
    assert combined.shape == (7 + 8,)
    np.testing.assert_allclose(combined[:7], 0.0)
    np.testing.assert_allclose(combined[7:], (np.arange(1, 9, dtype=np.float32) - 1.0) / 2.0)

    ring = EmbeddingRingBuffer(embedding_dim=4, history_len=4, max_staleness_ms=500.0, max_window_span_ms=2000.0)
    errors: list[BaseException] = []
    stop = threading.Event()

    def _producer() -> None:
        try:
            for i in range(1, 50):
                t_ms = time.monotonic() * 1000.0
                ring.push(np.full((4,), float(i), dtype=np.float32), frame_id=i, captured_at_ms=t_ms, now_ms=t_ms)
                time.sleep(0.001)
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop.set()

    def _consumer() -> None:
        try:
            while not stop.is_set():
                try:
                    vec, _ = ring.assemble()
                    assert vec.shape == (16,)
                except (EmbeddingWindowError, EmbeddingStaleError):
                    pass
                time.sleep(0.001)
        except BaseException as exc:
            errors.append(exc)

    tp = threading.Thread(target=_producer)
    tc = threading.Thread(target=_consumer)
    tp.start()
    tc.start()
    tp.join(timeout=5.0)
    tc.join(timeout=5.0)
    assert errors == []


def test_b1_default_producer_uncertainty_is_nonzero_and_2step_timed_handshake(tmp_path: Path) -> None:
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(json.dumps({"height": 2, "width": 2, "layout": "NCHW"}).encode("utf-8"))

    # Default producer_uncertainty_ms is 1 (never 0)
    default_pub = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.zeros((4,), dtype=np.float32),
        embedding_dim=4,
    )
    assert default_pub.producer_uncertainty_ms == 1
    with pytest.raises(EmbeddingConfigError):
        EmbeddingPublisher(
            preprocess_path=prep_path,
            encoder_fn=lambda _x: np.zeros((4,), dtype=np.float32),
            embedding_dim=4,
            producer_uncertainty_ms=-1,
        )
    with pytest.raises(EmbeddingConfigError):
        EmbeddingPublisher(
            preprocess_path=prep_path,
            encoder_fn=lambda _x: np.zeros((4,), dtype=np.float32),
            embedding_dim=4,
            producer_uncertainty_ms=True,  # type: ignore[arg-type]
        )

    # Timed 2-step handshake measures RTT across separate t0/t1 reads and computes midpoint offset
    client = _StrictMockArmdVisionClient(
        ttl_ms=1000.0,
        max_staleness_ms=200.0,
        handshake_rtt_ms=14.0,
        same_host=True,
    )
    pub = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        client=client,
        allow_test_encoder_http=True,
        clock_fn=lambda: client.sim_producer_now_ms,
    )
    client.sim_producer_now_ms = 2000.0
    gen = pub.clock_handshake()
    assert gen == 1
    assert len(client.handshake_requests) == 2
    init_req, confirm_req = client.handshake_requests
    assert init_req["phase"] == "init"
    assert init_req["producer_monotonic_ms"] == 2000
    assert init_req["producer_uncertainty_ms"] == 1
    assert confirm_req["phase"] == "confirm"
    assert confirm_req["producer_monotonic_ms"] == 2014
    assert confirm_req["rtt_ms"] == 14
    # server_uncertainty_ms = ceil(14 / 2) = 7, effective = 7 + 1 = 8
    assert pub._handshake_effective_uncertainty_ms == pytest.approx(8.0)
    assert client.effective_uncertainty_ms == 8

    # Excessive RTT uncertainty is rejected without overwriting existing handshake state
    bad_client = _StrictMockArmdVisionClient(
        ttl_ms=1000.0,
        max_staleness_ms=200.0,
        handshake_rtt_ms=120.0,
        same_host=True,
    )
    bad_pub = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        client=bad_client,
        allow_test_encoder_http=True,
        clock_fn=lambda: bad_client.sim_producer_now_ms,
    )
    with pytest.raises(EmbeddingError, match="handshake RTT|exceeds limit"):
        bad_pub.clock_handshake()
    assert bad_pub.handshake_generation is None


def test_b1_http_push_enforces_oldest_plausible_age_plus_uncertainty(tmp_path: Path) -> None:
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(json.dumps({"height": 2, "width": 2, "layout": "NCHW"}).encode("utf-8"))

    client = _StrictMockArmdVisionClient(
        ttl_ms=5000.0,
        max_staleness_ms=100.0,
        handshake_rtt_ms=20.0,
        same_host=True,
    )
    pub = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        max_staleness_ms=100.0,
        client=client,
        allow_test_encoder_http=True,
        producer_uncertainty_ms=4,
        clock_fn=lambda: client.sim_producer_now_ms,
    )
    client.sim_producer_now_ms = 1000.0
    pub.clock_handshake()
    # server_unc = ceil(20/2) = 10, eff_unc = 10 + 4 = 14
    assert pub._handshake_effective_uncertainty_ms == pytest.approx(14.0)

    # At now=1200, cap=1114 -> age=86, age + unc = 100 <= 100 -> accepted
    client.sim_producer_now_ms = 1200.0
    pub.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1114.0, now_ms=1200.0)
    assert len(client.embeddings) == 1

    # At now=1300, cap=1213 -> age=87 (< 100 alone!), BUT age + unc = 87 + 14 = 101 > 100 -> rejected locally
    client.sim_producer_now_ms = 1300.0
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1213.0, now_ms=1300.0)
    assert len(client.embeddings) == 1
    assert pub._frame_id == 1

    # Also verify server rejects if client had lower local uncertainty than server's effective_uncertainty_ms
    pub._handshake_effective_uncertainty_ms = 0.0
    pub.producer_uncertainty_ms = 0
    with pytest.raises(EmbeddingError, match="422"):
        pub.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1213.0, now_ms=1300.0)
    assert len(client.embeddings) == 1


def test_b2_temporal_clip_sends_oldest_and_newest_timestamps_and_rejects_stale_oldest(tmp_path: Path) -> None:
    prep_t3 = tmp_path / "preprocess_t3.json"
    prep_t3.write_bytes(
        json.dumps({"height": 2, "width": 2, "layout": "NCHW", "temporal_frames": 3}).encode("utf-8")
    )
    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    # 1) mode="http" transmits both oldest_captured_at_ms (clip_start_ms) and captured_at_ms (clip_end_ms)
    client_http = _StrictMockArmdVisionClient(ttl_ms=5000.0, max_staleness_ms=300.0)
    pub_http = EmbeddingPublisher(
        preprocess_path=prep_t3,
        encoder_fn=lambda _clip: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        history_len=2,
        max_staleness_ms=300.0,
        max_window_span_ms=500.0,
        client=client_http,
        allow_test_encoder_http=True,
    )
    client_http.sim_producer_now_ms = 1000.0
    pub_http.publish_frame(frame, captured_at_ms=1000.0, now_ms=1000.0, mode="http")
    client_http.sim_producer_now_ms = 1150.0
    pub_http.publish_frame(frame, captured_at_ms=1150.0, now_ms=1150.0, mode="http")
    assert client_http.embeddings[-1]["oldest_captured_at_ms"] == 1000
    assert client_http.embeddings[-1]["captured_at_ms"] == 1150

    # Clip [1000, 1150, 1295] at now=1295: newest age=0, oldest age=295, unc=2 -> 297 <= 300 -> ok
    client_http.sim_producer_now_ms = 1295.0
    pub_http.publish_frame(frame, captured_at_ms=1295.0, now_ms=1295.0, mode="http")
    assert client_http.embeddings[-1]["oldest_captured_at_ms"] == 1000
    assert client_http.embeddings[-1]["captured_at_ms"] == 1295

    # At t=1460: cand=[1150, 1295, 1460] -> oldest=1150 -> age=310 > 300 (though newest=1460 has age=0)
    client_http.sim_producer_now_ms = 1460.0
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub_http.publish_frame(frame, captured_at_ms=1460.0, now_ms=1460.0, mode="http")
    # _clip_frames was NOT mutated on rejection
    assert [ts for _, ts in pub_http._clip_frames] == [1000.0, 1150.0, 1295.0]
    assert len(client_http.embeddings) == 3

    # 2) mode="both" also transmits oldest_captured_at_ms and rejects stale oldest atomically
    client_both = _StrictMockArmdVisionClient(ttl_ms=5000.0, max_staleness_ms=300.0)
    pub_both = EmbeddingPublisher(
        preprocess_path=prep_t3,
        encoder_fn=lambda _clip: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        history_len=2,
        max_staleness_ms=300.0,
        max_window_span_ms=500.0,
        client=client_both,
        allow_test_encoder_http=True,
    )
    client_both.sim_producer_now_ms = 1000.0
    pub_both.publish_frame(frame, captured_at_ms=1000.0, now_ms=1000.0, mode="both")
    client_both.sim_producer_now_ms = 1150.0
    out_both = pub_both.publish_frame(frame, captured_at_ms=1150.0, now_ms=1150.0, mode="both")
    assert out_both["timed_embedding"].window_start_ms == pytest.approx(1000.0)
    assert out_both["timed_embedding"].window_end_ms == pytest.approx(1150.0)
    assert client_both.embeddings[-1]["oldest_captured_at_ms"] == 1000
    assert client_both.embeddings[-1]["captured_at_ms"] == 1150

    client_both.sim_producer_now_ms = 1320.0
    # cand = [1000, 1150, 1320]: oldest=1000 -> age=320 > 300 (even though newest=1320 has age=0!)
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub_both.publish_frame(frame, captured_at_ms=1320.0, now_ms=1320.0, mode="both")
    assert [ts for _, ts in pub_both._clip_frames] == [1000.0, 1150.0]
    assert len(pub_both.ring_buffer) == 2
    assert len(client_both.embeddings) == 2

    # Explicit oldest_captured_at_ms > captured_at_ms is rejected
    with pytest.raises(EmbeddingConfigError, match="oldest_captured_at_ms"):
        pub_both.push_http(
            np.ones((4,), dtype=np.float32),
            captured_at_ms=1320.0,
            oldest_captured_at_ms=1330.0,
            now_ms=1320.0,
        )


def test_m3_proactive_rtt_margin_renewal_and_structured_409_handling(tmp_path: Path) -> None:
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(json.dumps({"height": 2, "width": 2, "layout": "NCHW"}).encode("utf-8"))

    # 1) Proactive renewal accounts for RTT margin (2 * rtt_ms) and keeps frame_ids monotonic
    client = _StrictMockArmdVisionClient(
        ttl_ms=400.0,
        max_staleness_ms=200.0,
        handshake_rtt_ms=30.0,
        same_host=True,
    )
    pub = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        max_staleness_ms=200.0,
        client=client,
        allow_test_encoder_http=True,
        handshake_ttl_margin_ms=10.0,
        clock_fn=lambda: client.sim_producer_now_ms,
    )
    client.sim_producer_now_ms = 1000.0
    pub.clock_handshake()  # t0=1000, t1=1030, rtt=30, expires=1400
    assert pub.handshake_generation == 1
    assert len(client.handshakes) == 1

    # margin = min(max(10, 2 * 30), 400 * 0.25) = 60 -> renewal window starts at 1400 - 60 = 1340
    client.sim_producer_now_ms = 1330.0
    pub.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1330.0, now_ms=1330.0)
    assert len(client.handshakes) == 1
    assert client.embeddings[-1]["frame_id"] == 1
    assert client.embeddings[-1]["handshake_generation"] == 1

    # At t=1345 >= 1340, proactive 2-step renewal happens before expiry; frame_id continues monotonically
    client.sim_producer_now_ms = 1345.0
    pub.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1345.0, now_ms=1345.0)
    assert len(client.handshakes) == 2
    assert pub.handshake_generation == 2
    assert client.embeddings[-1]["frame_id"] == 2
    assert client.embeddings[-1]["handshake_generation"] == 2

    # 2) Server 409 HANDSHAKE_MISMATCH triggers exactly ONE forced re-handshake and succeeds with newer frame_id
    client.sim_producer_now_ms = 1400.0
    client.generation = 5  # Simulate server generation bump / restart invalidating client's cached gen=2
    pub.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1400.0)
    assert len(client.handshakes) == 3
    assert pub.handshake_generation == 6
    # frame_id=3 failed with 409 HANDSHAKE_MISMATCH, retry allocated strictly newer frame_id=4
    assert client.embeddings[-1]["frame_id"] == 4
    assert client.embeddings[-1]["handshake_generation"] == 6

    # 3) Non-handshake 409 (e.g. ARTIFACT_MISMATCH) is NOT retried and does NOT trigger re-handshake
    hs_before = len(client.handshakes)
    client.fail_next_embedding_status = 409
    client.fail_next_embedding_body = {"error": "digest mismatch against handshake", "code": "ARTIFACT_MISMATCH"}
    client.sim_producer_now_ms = 1450.0
    with pytest.raises(EmbeddingHttpError) as exc_info:
        pub.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1450.0)
    assert exc_info.value.status_code == 409
    assert exc_info.value.error_code == "ARTIFACT_MISMATCH"
    assert len(client.handshakes) == hs_before
    assert pub._frame_id == 5

    # 4) Frame that becomes stale during forced re-handshake renewal is rejected instead of retried
    client.sim_producer_now_ms = 1600.0
    client.generation = 9  # Force 409 HANDSHAKE_MISMATCH on first POST
    client.handshake_rtt_ms = 35.0  # During forced re-handshake, clock advances to 1635; new unc = ceil(35/2)+1 = 19
    # Push frame captured at 1420 (>= previous 1400): at t=1600, age=180 + old_unc(16) = 196 <= 200 (passes pre-check),
    # then 409 HANDSHAKE_MISMATCH -> re-handshake advances clock to 1635 -> age=215 + 19 = 234 > 200 -> rejected!
    emb_count_before = len(client.embeddings)
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1420.0)
    assert len(client.handshakes) == hs_before + 1
    assert len(client.embeddings) == emb_count_before
    assert pub._frame_id == 6


def test_r1_b01_default_clock_measures_handshake_rtt_and_post_handshake_staleness(tmp_path: Path) -> None:
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(json.dumps({"height": 2, "width": 2, "layout": "NCHW"}).encode("utf-8"))

    class _SleepStep1Client:
        def __init__(self, step1_sleep_s: float, max_eff_unc_ms: float = 50.0) -> None:
            self.step1_sleep_s = step1_sleep_s
            self.max_eff_unc_ms = max_eff_unc_ms
            self.handshake_requests: list[dict[str, Any]] = []
            self.embeddings: list[dict[str, Any]] = []
            self.generation = 0

        def request(self, method: str, path: str, json: Any = None, **kwargs: Any) -> Any:
            assert method == "POST"
            if path == "/api/v1/vision/clock-handshake":
                self.handshake_requests.append(dict(json))
                if json["phase"] == "init":
                    time.sleep(self.step1_sleep_s)
                    return _StrictMockArmdVisionClient._make_resp(
                        200,
                        {"phase": "challenge", "challenge_id": "ch-sleep", "server_monotonic_ms": 10000},
                    )
                if json["phase"] == "confirm":
                    rtt_ms = int(json["rtt_ms"])
                    eff_unc = max(1, math.ceil(rtt_ms / 2.0)) + int(json["producer_uncertainty_ms"])
                    if eff_unc > self.max_eff_unc_ms:
                        return _StrictMockArmdVisionClient._make_resp(
                            422,
                            {
                                "error": f"effective uncertainty {eff_unc} ms exceeds limit",
                                "code": "HANDSHAKE_UNCERTAINTY_EXCEEDED",
                            },
                        )
                    self.generation += 1
                    return _StrictMockArmdVisionClient._make_resp(
                        200,
                        {
                            "phase": "confirmed",
                            "handshake_generation": self.generation,
                            "ttl_ms": 5000.0,
                            "effective_uncertainty_ms": eff_unc,
                        },
                    )
            if path == "/api/v1/vision/embedding":
                self.embeddings.append(dict(json))
                return _StrictMockArmdVisionClient._make_resp(200, {"ok": True, "frame_id": json["frame_id"]})
            raise AssertionError(f"Unexpected path {path}")

    # 1) Normal default-clock publish_frame with Step 1 sleep measures t1 > t0, rtt_ms > 0
    client_ok = _SleepStep1Client(step1_sleep_s=0.025, max_eff_unc_ms=200.0)
    pub_ok = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        max_staleness_ms=500.0,
        client=client_ok,
        allow_test_encoder_http=True,
    )
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    pub_ok.publish_frame(frame, mode="http")
    init_req, confirm_req = client_ok.handshake_requests
    assert confirm_req["producer_monotonic_ms"] > init_req["producer_monotonic_ms"]
    assert confirm_req["rtt_ms"] >= 20
    assert len(client_ok.embeddings) == 1

    # 2) Default-clock push_http with synthetic now_ms still measures Step 1 wall elapsed RTT (t1 > t0, rtt_ms > 0)
    #    and excessive Step 1 delay triggers HANDSHAKE_UNCERTAINTY_EXCEEDED
    client_unc = _SleepStep1Client(step1_sleep_s=0.06, max_eff_unc_ms=10.0)
    pub_unc = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        max_staleness_ms=500.0,
        client=client_unc,
        allow_test_encoder_http=True,
    )
    with pytest.raises(EmbeddingHttpError) as exc_info:
        pub_unc.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1000.0, now_ms=1000.0)
    assert exc_info.value.error_code == "HANDSHAKE_UNCERTAINTY_EXCEEDED"
    init_u, confirm_u = client_unc.handshake_requests
    assert confirm_u["producer_monotonic_ms"] > init_u["producer_monotonic_ms"]
    assert confirm_u["rtt_ms"] >= 50
    assert pub_unc.handshake_generation is None
    assert len(client_unc.embeddings) == 0

    # 3) Default-clock normal push_http resamples post_hs_now after handshake so stale frames cannot slip through
    client_stale = _SleepStep1Client(step1_sleep_s=0.04, max_eff_unc_ms=200.0)
    pub_stale = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        max_staleness_ms=35.0,
        client=client_stale,
        allow_test_encoder_http=True,
    )
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub_stale.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=time.monotonic() * 1000.0)
    assert len(client_stale.embeddings) == 0


def test_r1_m01_rejects_legacy_one_step_handshake_and_missing_effective_uncertainty(tmp_path: Path) -> None:
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(json.dumps({"height": 2, "width": 2, "layout": "NCHW"}).encode("utf-8"))

    class _LegacyOneStepClient:
        def __init__(self, reply_body: dict[str, Any], confirm_body: dict[str, Any] | None = None) -> None:
            self.reply_body = reply_body
            self.confirm_body = confirm_body
            self.calls: list[dict[str, Any]] = []

        def request(self, method: str, path: str, json: Any = None, **kwargs: Any) -> Any:
            self.calls.append(dict(json))
            if json.get("phase") == "confirm" and self.confirm_body is not None:
                return _StrictMockArmdVisionClient._make_resp(200, self.confirm_body)
            return _StrictMockArmdVisionClient._make_resp(200, self.reply_body)

    legacy_client = _LegacyOneStepClient({"handshake_generation": 1, "ttl_ms": 5000})
    pub_legacy = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        client=legacy_client,
        allow_test_encoder_http=True,
    )
    with pytest.raises(EmbeddingError, match="timed challenge"):
        pub_legacy.clock_handshake()
    assert pub_legacy._handshake_generation is None
    assert pub_legacy._handshake_expires_at_ms is None
    assert len(legacy_client.calls) == 1

    # Missing or < 1 effective_uncertainty_ms in Step 2 confirm reply is also rejected
    for bad_confirm in (
        {"phase": "confirmed", "handshake_generation": 1, "ttl_ms": 5000},
        {"phase": "confirmed", "handshake_generation": 1, "ttl_ms": 5000, "effective_uncertainty_ms": 0},
    ):
        bad_client = _LegacyOneStepClient(
            {"phase": "challenge", "challenge_id": "ch-1"},
            confirm_body=bad_confirm,
        )
        pub_bad = EmbeddingPublisher(
            preprocess_path=prep_path,
            encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
            embedding_dim=4,
            client=bad_client,
            allow_test_encoder_http=True,
        )
        with pytest.raises(EmbeddingError, match="effective_uncertainty_ms"):
            pub_bad.clock_handshake()
        assert pub_bad._handshake_generation is None


def test_r1_b02_push_http_requires_explicit_oldest_captured_at_ms_for_temporal_clips(tmp_path: Path) -> None:
    prep_t3 = tmp_path / "preprocess_t3.json"
    prep_t3.write_bytes(
        json.dumps({"height": 2, "width": 2, "layout": "NCHW", "temporal_frames": 3}).encode("utf-8")
    )
    client = _StrictMockArmdVisionClient(ttl_ms=5000.0, max_staleness_ms=300.0)
    pub = EmbeddingPublisher(
        preprocess_path=prep_t3,
        encoder_fn=lambda _clip: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        max_staleness_ms=300.0,
        max_window_span_ms=500.0,
        client=client,
        allow_test_encoder_http=True,
    )
    with pytest.raises(EmbeddingConfigError, match="oldest_captured_at_ms is required"):
        pub.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1000.0, now_ms=1000.0)
    assert len(client.handshake_requests) == 0
    assert len(client.embeddings) == 0


def test_r2_b1_default_clock_accounts_for_encoding_and_handshake_elapsed_with_explicit_now_ms(
    tmp_path: Path,
) -> None:
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(json.dumps({"height": 2, "width": 2, "layout": "NCHW"}).encode("utf-8"))

    class _SlowHandshakeAndRetryClient:
        def __init__(self, handshake_sleep_s: float = 0.0, force_409_once: bool = False) -> None:
            self.handshake_sleep_s = handshake_sleep_s
            self.force_409_once = force_409_once
            self.generation = 0
            self.handshakes: list[dict[str, Any]] = []
            self.embeddings: list[dict[str, Any]] = []

        def request(self, method: str, path: str, json: Any = None, **kwargs: Any) -> Any:
            assert method == "POST"
            if path == "/api/v1/vision/clock-handshake":
                self.handshakes.append(dict(json))
                if json["phase"] == "init":
                    if self.handshake_sleep_s > 0.0:
                        time.sleep(self.handshake_sleep_s)
                    return _StrictMockArmdVisionClient._make_resp(
                        200,
                        {"phase": "challenge", "challenge_id": "ch-r2", "server_monotonic_ms": 10000},
                    )
                if json["phase"] == "confirm":
                    self.generation += 1
                    return _StrictMockArmdVisionClient._make_resp(
                        200,
                        {
                            "phase": "confirmed",
                            "handshake_generation": self.generation,
                            "ttl_ms": 5000.0,
                            "effective_uncertainty_ms": 1,
                        },
                    )
            if path == "/api/v1/vision/embedding":
                if self.force_409_once:
                    self.force_409_once = False
                    return _StrictMockArmdVisionClient._make_resp(
                        409,
                        {"error": "handshake expired", "code": "HANDSHAKE_EXPIRED"},
                    )
                self.embeddings.append(dict(json))
                return _StrictMockArmdVisionClient._make_resp(200, {"ok": True, "frame_id": json["frame_id"]})
            raise AssertionError(f"Unexpected path {path}")

    # 1) Slow encoder (0.08s) with default clock and explicit now_ms=1000.0, captured_at_ms=1000.0,
    #    max_staleness_ms=50.0 -> encoding elapsed time pushes post_now past staleness limit.
    def _slow_enc(_x: np.ndarray) -> np.ndarray:
        time.sleep(0.08)
        return np.ones((4,), dtype=np.float32)

    client_enc = _SlowHandshakeAndRetryClient()
    pub_enc = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=_slow_enc,
        embedding_dim=4,
        max_staleness_ms=50.0,
        client=client_enc,
        allow_test_encoder_http=True,
    )
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub_enc.publish_frame(frame, captured_at_ms=1000.0, now_ms=1000.0, mode="http")
    assert len(client_enc.embeddings) == 0
    assert len(client_enc.handshakes) == 0

    # 2) Pre-handshake/handshake elapsed wall time on default clock with explicit now_ms=1000.0
    client_hs = _SlowHandshakeAndRetryClient(handshake_sleep_s=0.07)
    pub_hs = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        max_staleness_ms=50.0,
        client=client_hs,
        allow_test_encoder_http=True,
    )
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub_hs.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1000.0, now_ms=1000.0)
    assert len(client_hs.embeddings) == 0

    # 3) 409 retry path on default clock with explicit now_ms=1000.0 advances post_renew_now by wall elapsed
    client_retry = _SlowHandshakeAndRetryClient(handshake_sleep_s=0.0, force_409_once=True)
    pub_retry = EmbeddingPublisher(
        preprocess_path=prep_path,
        encoder_fn=lambda _x: np.ones((4,), dtype=np.float32),
        embedding_dim=4,
        max_staleness_ms=50.0,
        client=client_retry,
        allow_test_encoder_http=True,
    )
    pub_retry.clock_handshake(now_ms=1000.0)
    client_retry.handshake_sleep_s = 0.07  # Sleep during 409 renewal handshake
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        pub_retry.push_http(np.ones((4,), dtype=np.float32), captured_at_ms=1000.0, now_ms=1000.0)
    assert len(client_retry.embeddings) == 0
