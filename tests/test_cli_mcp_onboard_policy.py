"""Tests for byte-preserving policy digest/upload, rebot-scene export-rmlp, and MCP on-board policy tools."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from http_mock import MockTransport, Response

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402
from test_mcp_server import detector_transport  # noqa: E402
from test_release_gate import _make_external_data_onnx_bytes  # noqa: E402
from test_sdk_onboard_policy import FakePolicyServer  # noqa: E402
from test_snapshot import FakeCamera, load_messages  # noqa: E402
from websockets.sync.server import serve  # noqa: E402

from rebot.client import ArmdClient  # noqa: E402
from rebot_companion.mcp_server import Controller, ToolFail, build_server  # noqa: E402
from rebot_companion.onnx_policy import build_linear_onnx_bytes  # noqa: E402
from rebot_companion.release_gate import (  # noqa: E402
    EMPTY_CALIBRATION_DIGEST,
    RELEASE_GATE_SCHEMA_VERSION,
    ReleaseGateError,
    compute_policy_bundle_digest_bytes,
    compute_policy_digest_from_bytes,
)
from rebot_companion.rmlp_export import (  # noqa: E402
    RmlpActivation,
    RmlpExportError,
    RmlpLayer,
    decode_rmlp_bytes,
    encode_rmlp_bytes,
    extract_mlp_from_onnx_bytes,
)
from rebot_companion.scenes.cli import main as scene_cli_main  # noqa: E402
from rebot_companion.scenes.client import ArmdSandboxClient  # noqa: E402
from rebot_companion.snapshot import DetectionClient, VideoGrabber  # noqa: E402


def _body(res: Any) -> dict[str, Any]:
    texts = [c.text for c in res.content if c.type == "text"]
    return json.loads(texts[-1])


def _make_manifest_bytes(
    *,
    name: str = "custom_nested_pol",
    model_file: str = "weights/model.onnx",
    policy_id: str | None = None,
) -> bytes:
    """Create non-canonical whitespace policy.json bytes (omitting 'id' by default)."""
    payload: dict[str, Any] = {
        "format": "rebot-onnx-policy/v1",
        "name": name,
        "robot": "b601dm",
        "fps": 30,
        "action_dim": 7,
        "unit_mode": "rad",
        "action_space": "joint_positions",
        "joint_names": [f"j{i + 1}" for i in range(7)],
        "model_file": model_file,
        "inputs": {"state": {"name": "observation.state", "shape": [1, 7], "dtype": "float32"}},
        "outputs": {"action": {"name": "action", "shape": [1, 7], "dtype": "float32"}},
    }
    if policy_id is not None:
        payload["id"] = policy_id
    # Deliberately non-standard formatting (4-space indent, sorted keys=False, trailing spaces)
    return (json.dumps(payload, indent=4) + "   \n").encode("utf-8")


def _make_linear_onnx() -> bytes:
    w = np.eye(7, dtype=np.float32) * 0.5
    b = np.full((7,), 0.1, dtype=np.float32)
    return build_linear_onnx_bytes("observation.state", "action", w, b)


def _make_release_gate_bytes(policy_sha256: str) -> bytes:
    gate = {
        "schema_version": RELEASE_GATE_SCHEMA_VERSION,
        "authorization_tier": "supervised_first_run",
        "policy_sha256": policy_sha256,
        "scene_id": "pcb_suction",
        "tool_id": "suction",
        "profile_id": "b601dm",
        "calibration_digest": EMPTY_CALIBRATION_DIGEST,
        "runner_config": {
            "fps": 30,
            "max_speed_scale": 0.3,
            "unit_mode": "rad",
            "action_space": "joint_positions",
        },
        "sim_eval": {
            "seeds_total": 10,
            "seeds_passed": 10,
            "min_success_rate": 0.9,
            "collisions": 0,
            "keepout_violations": 0,
        },
        "prerequisites": {
            "calibration_verified": True,
            "power_cut_witnessed": True,
            "shadow_run_passed": True,
        },
    }
    return (json.dumps(gate, indent=2) + "\n").encode("utf-8")


def _armd_nul_sha256(policy_json_bytes: bytes, model_bytes: bytes, model_rel_posix: str) -> str:
    h = hashlib.sha256()
    for rel, content in (("policy.json", policy_json_bytes), (model_rel_posix, model_bytes)):
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(len(content)).encode("ascii"))
        h.update(b"\x00")
        h.update(content)
    return h.hexdigest()


@pytest.fixture
def camera_url():
    cam = FakeCamera(load_messages(), repeat=True)
    server = serve(cam.handler, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}/"
    cam.stopped.set()
    server.shutdown()


class CombinedPolicyArmd(FakePolicyServer):
    """Fake armd supporting WS policy runtime + safety_describe + sandbox policy upload/list."""

    def __init__(self, follower: str | None = "mock") -> None:
        super().__init__()
        self.follower = follower
        self.profile_id: str | None = "b601dm"
        self.uploaded_policies: dict[str, dict[str, Any]] = {}
        self.step_count = 0

    def observation(self) -> dict[str, Any]:
        obs = super().observation()
        if isinstance(obs.get("policy"), dict):
            obs["policy"] = {
                "action_id": self.action.get("id") if self.action else None,
                "artifact_digest": "sha256:deadbeef",
                "backend": "rmlp",
                "steps": self.step_count,
                "last_input_age_ms": 4.2,
                "last_vision_age_ms": None,
                "vision_frame_id": None,
                **obs["policy"],
            }
        return obs

    def rest(self, req: Any) -> Response:
        path = req.url.path
        if path == "/api/v1/observation/schema":
            resp = super().rest(req)
            data = json.loads(resp.body.decode("utf-8"))
            data["capabilities"]["safety_describe"] = True
            return Response(200, json=data)
        if path == "/api/v1/safety/describe":
            dev: dict[str, Any] = {"name": "fake"}
            if self.follower is not None:
                dev["follower"] = self.follower
            if self.profile_id is not None:
                dev["profile_id"] = self.profile_id
            return Response(
                200,
                json={
                    "device": dev,
                    "hardware": {"physical_estop": False},
                    "stops": [],
                    "faults": [],
                    "limits": {"action_speed_max": {"linear_mps": 0.15, "angular_rps": 1.0}},
                },
            )
        if path == "/api/v1/sandbox/state":
            return Response(200, json={"mode": "none", "active_scene": "default", "active_tool": "default"})
        if path == "/api/v1/sandbox/catalog":
            return Response(
                200,
                json={
                    "mode": "none",
                    "scenes": [],
                    "tools": [],
                    "policies": list(self.uploaded_policies.values()),
                },
            )
        if path == "/api/v1/sandbox/policies" and req.method == "POST":
            body = json.loads(req.content.decode("utf-8"))
            pid = body.get("id") or "unnamed"
            self.uploaded_policies[pid] = body
            return Response(200, json={"id": pid, "files": sorted(body.get("files", {}))})
        if path == "/api/v1/safety/e_stop" and req.method == "POST":
            self.safety_state = "EStop"
            return Response(200, json={"safety_state": self.safety_state, "epoch_id": self.epoch_id})
        return super().rest(req)


@pytest.fixture
def combined_armd():
    srv_obj = CombinedPolicyArmd(follower="mock")
    ws_srv = serve(srv_obj.handler, "127.0.0.1", 0)
    port = ws_srv.socket.getsockname()[1]
    threading.Thread(target=ws_srv.serve_forever, daemon=True).start()
    threading.Thread(target=srv_obj.run_ticker, daemon=True).start()
    srv_obj.url = f"http://127.0.0.1:{port}"
    srv_obj.transport = MockTransport(srv_obj.rest)
    srv_obj.client = ArmdClient(srv_obj.url, transport=srv_obj.transport)
    yield srv_obj
    srv_obj.stop_event.set()
    ws_srv.shutdown()


# ---------------------------------------------------------------------------
# 1. Byte-preserving round-trip, digest, release gate, and export-rmlp
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_byte_preserving_policy_upload_cli_and_mcp_nested_and_digest(
    armd: Any, camera_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pol_dir = tmp_path / "packs" / "nested_pol"
    (pol_dir / "weights").mkdir(parents=True)
    pj_bytes = _make_manifest_bytes(name="nested_pol", model_file="weights/model.onnx", policy_id=None)
    onnx_bytes = _make_linear_onnx()
    (pol_dir / "policy.json").write_bytes(pj_bytes)
    (pol_dir / "weights" / "model.onnx").write_bytes(onnx_bytes)

    expected_sha = _armd_nul_sha256(pj_bytes, onnx_bytes, "weights/model.onnx")
    assert compute_policy_bundle_digest_bytes(pj_bytes, onnx_bytes, "weights/model.onnx") == expected_sha
    assert compute_policy_digest_from_bytes(pj_bytes, onnx_bytes, "weights/model.onnx") == expected_sha

    # 1a. CLI / ArmdSandboxClient.upload_policy preserves policy.json bytes verbatim
    captured_posts: list[dict[str, Any]] = []

    def fake_request(self: Any, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        assert method == "POST" and path == "/api/v1/sandbox/policies"
        assert body is not None
        captured_posts.append(body)
        return {"id": body["id"], "files": sorted(body["files"])}

    monkeypatch.setattr(ArmdSandboxClient, "_request", fake_request)
    cli_client = ArmdSandboxClient("http://127.0.0.1:8765")
    res_cli = cli_client.upload_policy(pol_dir)
    assert res_cli["id"] == "nested_pol"
    uploaded_pj = base64.b64decode(captured_posts[-1]["files"]["policy.json"]["data"])
    uploaded_model = base64.b64decode(captured_posts[-1]["files"]["weights/model.onnx"]["data"])
    assert uploaded_pj == pj_bytes
    assert uploaded_model == onnx_bytes
    assert compute_policy_bundle_digest_bytes(uploaded_pj, uploaded_model, "weights/model.onnx") == expected_sha

    # 1b. MCP upload_sandbox_pack (both directory upload and inline upload) preserves bytes verbatim
    armd.devplat = True
    ctrl = Controller(
        armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        auto_lease=False,
        sandbox_pack_roots=(tmp_path / "packs",),
    )
    async with Client(build_server(ctrl)) as c:
        res_dir = await c.call_tool(
            "upload_sandbox_pack",
            {"kind": "policy", "pack_dir": str(pol_dir), "pack_id": "nested_dir_id"},
        )
        assert not res_dir.is_error, res_dir.content
        assert _body(res_dir)["id"] == "nested_dir_id"
        stored_dir = armd.sandbox_stored_files["policies"]["nested_dir_id"]
        assert stored_dir["policy.json"] == pj_bytes
        assert stored_dir["weights/model.onnx"] == onnx_bytes
        assert (
            compute_policy_bundle_digest_bytes(
                stored_dir["policy.json"], stored_dir["weights/model.onnx"], "weights/model.onnx"
            )
            == expected_sha
        )

        # Inline upload with omitted 'id' and no explicit pack_id (derived from 'name')
        res_inline = await c.call_tool(
            "upload_sandbox_pack",
            {
                "kind": "policy",
                "files": {
                    "policy.json": pj_bytes.decode("utf-8"),
                    "weights/model.onnx": "base64:" + base64.b64encode(onnx_bytes).decode("ascii"),
                },
            },
        )
        assert not res_inline.is_error, res_inline.content
        assert _body(res_inline)["id"] == "nested_pol"
        stored_inline = armd.sandbox_stored_files["policies"]["nested_pol"]
        assert stored_inline["policy.json"] == pj_bytes
        assert stored_inline["weights/model.onnx"] == onnx_bytes

        # Explicit conflicting 'id' inside policy.json vs pack_id override must reject cleanly
        pj_with_id = _make_manifest_bytes(name="conflict_pol", model_file="model.onnx", policy_id="explicit_id")
        res_conflict = await c.call_tool(
            "upload_sandbox_pack",
            {
                "kind": "policy",
                "pack_id": "other_id",
                "files": {
                    "policy.json": pj_with_id.decode("utf-8"),
                    "model.onnx": "base64:" + base64.b64encode(onnx_bytes).decode("ascii"),
                },
            },
        )
        assert res_conflict.is_error is True
        assert _body(res_conflict)["code"] == "INVALID_ARGUMENT"
        assert "conflicts" in _body(res_conflict)["message"]


def test_rmlp_and_mlp_json_skip_onnxruntime_and_verify_release_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom_ort(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("onnxruntime.InferenceSession must not open .rmlp or .mlp.json files")

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(InferenceSession=_boom_ort))

    onnx_bytes = _make_linear_onnx()
    rmlp_bytes = encode_rmlp_bytes(extract_mlp_from_onnx_bytes(onnx_bytes))

    # .rmlp policy upload with matching release_gate.json
    rmlp_dir = tmp_path / "rmlp_pol"
    rmlp_dir.mkdir()
    pj_rmlp = _make_manifest_bytes(name="rmlp_pol", model_file="model.rmlp")
    (rmlp_dir / "policy.json").write_bytes(pj_rmlp)
    (rmlp_dir / "model.rmlp").write_bytes(rmlp_bytes)
    rmlp_sha = compute_policy_bundle_digest_bytes(pj_rmlp, rmlp_bytes, "model.rmlp")
    gate_bytes = _make_release_gate_bytes(rmlp_sha)
    gate_path = tmp_path / "external_gate.json"
    gate_path.write_bytes(gate_bytes)

    posts: list[dict[str, Any]] = []
    monkeypatch.setattr(
        ArmdSandboxClient,
        "_request",
        lambda self, method, path, body=None: posts.append(body or {}) or {"id": (body or {})["id"]},
    )

    client = ArmdSandboxClient("http://127.0.0.1:8765")
    client.upload_policy(rmlp_dir, release_gate_path=gate_path)
    assert len(posts) == 1
    assert base64.b64decode(posts[0]["files"]["policy.json"]["data"]) == pj_rmlp
    assert base64.b64decode(posts[0]["files"]["model.rmlp"]["data"]) == rmlp_bytes
    assert base64.b64decode(posts[0]["files"]["release_gate.json"]["data"]) == gate_bytes

    # .mlp.json policy upload also bypasses ORT
    mlp_json_dir = tmp_path / "mlp_json_pol"
    mlp_json_dir.mkdir()
    pj_mlp = _make_manifest_bytes(name="mlp_json_pol", model_file="model.mlp.json")
    mlp_payload = json.dumps({"layers": []}).encode("utf-8")
    (mlp_json_dir / "policy.json").write_bytes(pj_mlp)
    (mlp_json_dir / "model.mlp.json").write_bytes(mlp_payload)
    client.upload_policy(mlp_json_dir)
    assert len(posts) == 2

    # Corrupt .rmlp file fails closed before upload
    (rmlp_dir / "model.rmlp").write_bytes(b"BAD_MAGIC")
    with pytest.raises(RmlpExportError):
        client.upload_policy(rmlp_dir)
    assert len(posts) == 2


def test_export_rmlp_upload_rejects_old_onnx_gate_without_mutating_originals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pol_dir = tmp_path / "onnx_pol"
    pol_dir.mkdir()
    pj_bytes = _make_manifest_bytes(name="onnx_pol", model_file="model.onnx")
    onnx_bytes = _make_linear_onnx()
    (pol_dir / "policy.json").write_bytes(pj_bytes)
    (pol_dir / "model.onnx").write_bytes(onnx_bytes)

    onnx_sha = compute_policy_bundle_digest_bytes(pj_bytes, onnx_bytes, "model.onnx")
    old_onnx_gate = _make_release_gate_bytes(onnx_sha)
    (pol_dir / "release_gate.json").write_bytes(old_onnx_gate)

    posts: list[dict[str, Any]] = []
    monkeypatch.setattr(
        ArmdSandboxClient,
        "_request",
        lambda self, method, path, body=None: posts.append(body or {}) or {"id": (body or {})["id"]},
    )

    client = ArmdSandboxClient("http://127.0.0.1:8765")
    # Trying to reuse the ONNX release_gate.json during --export-rmlp MUST fail before upload
    with pytest.raises(ReleaseGateError, match="does not match"):
        client.upload_policy(pol_dir, export_rmlp=True, verify_ort=False)
    assert posts == []
    # Original files remain completely untouched
    assert (pol_dir / "policy.json").read_bytes() == pj_bytes
    assert (pol_dir / "model.onnx").read_bytes() == onnx_bytes
    assert (pol_dir / "release_gate.json").read_bytes() == old_onnx_gate
    assert not (pol_dir / "model.rmlp").exists()

    # Removing old gate lets staged export-rmlp upload succeed without mutating original dir
    (pol_dir / "release_gate.json").unlink()
    res = client.upload_policy(pol_dir, export_rmlp=True, verify_ort=False)
    assert res["id"] == "onnx_pol"
    assert len(posts) == 1
    uploaded_files = posts[0]["files"]
    assert set(uploaded_files) == {"policy.json", "model.rmlp"}
    staged_pj = json.loads(base64.b64decode(uploaded_files["policy.json"]["data"]).decode("utf-8"))
    assert staged_pj["model_file"] == "model.rmlp"
    rmlp_data = base64.b64decode(uploaded_files["model.rmlp"]["data"])
    assert len(decode_rmlp_bytes(rmlp_data)) == 1
    assert (pol_dir / "policy.json").read_bytes() == pj_bytes
    assert not (pol_dir / "model.rmlp").exists()


def test_cli_export_rmlp_truthfully_reports_ort_verification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pol_dir = tmp_path / "cli_pol"
    pol_dir.mkdir()
    (pol_dir / "policy.json").write_bytes(_make_manifest_bytes(name="cli_pol", model_file="model.onnx"))
    (pol_dir / "model.onnx").write_bytes(_make_linear_onnx())

    # Case 1: --no-verify-ort -> ort_verified: false
    assert scene_cli_main(["export-rmlp", str(pol_dir), "--out", "out_a.rmlp", "--no-verify-ort", "--json"]) == 0
    out_a = json.loads(capsys.readouterr().out)
    assert out_a["rmlp_file"] == "out_a.rmlp"
    assert out_a["ort_verified"] is False
    assert out_a["max_abs_diff"] is None
    assert "skipped (--no-verify-ort)" in out_a["ort_verification"]
    assert len(decode_rmlp_bytes((pol_dir / "out_a.rmlp").read_bytes())) == 1

    # Case 2: verification requested but ORT unavailable -> error before the output is (re)written
    import rebot_companion.rmlp_export as rmlp_mod

    monkeypatch.setattr(rmlp_mod, "_is_ort_available", lambda: False)
    (pol_dir / "out_b.rmlp").write_bytes(b"previous artifact")
    assert scene_cli_main(["export-rmlp", str(pol_dir), "--out", "out_b.rmlp", "--json"]) == 1
    captured = capsys.readouterr()
    assert "onnxruntime is not installed" in captured.err + captured.out
    assert (pol_dir / "out_b.rmlp").read_bytes() == b"previous artifact"

    # Case 3: ORT available -> ort_verified: true with numeric max_abs_diff
    monkeypatch.setattr(rmlp_mod, "_is_ort_available", lambda: True)
    monkeypatch.setattr(rmlp_mod, "verify_onnx_rmlp_equivalence", lambda *_a, **_kw: 1.5e-7)
    assert scene_cli_main(["export-rmlp", str(pol_dir), "--out", "out_c.rmlp", "--json"]) == 0
    out_c = json.loads(capsys.readouterr().out)
    assert out_c["ort_verified"] is True
    assert out_c["max_abs_diff"] == pytest.approx(1.5e-7)
    assert "verified" in out_c["ort_verification"]

    # Case 4: upload CLI forwards --export-rmlp, --no-verify-ort, --release-gate
    seen_calls: list[dict[str, Any]] = []

    def fake_upload_policy(self: Any, pdir: Any, **kw: Any) -> dict[str, Any]:
        seen_calls.append({"pdir": Path(pdir), **kw})
        return {"id": "cli_pol"}

    monkeypatch.setattr(ArmdSandboxClient, "upload_policy", fake_upload_policy)
    gate_file = tmp_path / "g.json"
    gate_file.write_text("{}", encoding="utf-8")
    assert (
        scene_cli_main(
            [
                "upload",
                str(pol_dir),
                "--export-rmlp",
                "--no-verify-ort",
                "--release-gate",
                str(gate_file),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert seen_calls == [
        {
            "pdir": pol_dir.resolve(),
            "pack_id": None,
            "export_rmlp": True,
            "verify_ort": False,
            "release_gate_path": str(gate_file),
        }
    ]


# ---------------------------------------------------------------------------
# 2. MCP permissions, strict mode allowlist, and UNSUPPORTED handling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_read_only_policy_runtime_status_and_tool_registration(
    combined_armd: CombinedPolicyArmd, camera_url: str
) -> None:
    combined_armd.policy_state = {
        "active": True,
        "policy_id": "pol_ro",
        "mode": "shadow",
        "steps": 42,
        "stop_reason": None,
    }
    combined_armd.step_count = 42
    ctrl = Controller(
        combined_armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(combined_armd.url, transport=detector_transport()),
        read_only=True,
    )
    ctrl.start()
    try:
        async with Client(build_server(ctrl)) as c:
            tool_names = {t.name for t in (await c.list_tools()).tools}
            assert "policy_runtime_status" in tool_names
            assert "run_onboard_policy" not in tool_names
            assert "stop_onboard_policy" not in tool_names

            res = await c.call_tool("policy_runtime_status", {})
            assert not res.is_error, res.content
            data = _body(res)
            assert data["supported"] is True
            assert data["capabilities"]["backends"] == ["rmlp", "onnx"]
            assert data["capabilities"]["inputs"] == ["state", "image"]
            assert "shadow" in data["capabilities"]["modes"]
            assert data["policy"]["active"] is True
            assert data["policy"]["policy_id"] == "pol_ro"
            assert data["policy"]["steps"] == 42
            assert data["policy"]["backend"] == "rmlp"

        # Zero lease acquired or WS commands sent in read_only mode
        assert combined_armd.lease_conn is None
        assert combined_armd.commands == []

        with pytest.raises(ToolFail) as exc_run:
            ctrl.run_onboard_policy("pol_ro", mode="shadow")
        assert exc_run.value.code == "PERMISSION_DENIED"
        with pytest.raises(ToolFail) as exc_stop:
            ctrl.stop_onboard_policy()
        assert exc_stop.value.code == "PERMISSION_DENIED"
    finally:
        ctrl.shutdown()


@pytest.mark.asyncio
async def test_mcp_strict_mode_allowlist_real_arm_gate_and_unsupported(
    combined_armd: CombinedPolicyArmd, camera_url: str
) -> None:
    # 2a. Default sim-guarded mode blocks real/unknown follower even for shadow
    combined_armd.follower = "so-arm101"
    ctrl_default = Controller(
        combined_armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(combined_armd.url, transport=detector_transport()),
        auto_lease=False,
        allow_real_arm=False,
    )
    async with Client(build_server(ctrl_default)) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
        run_props = tools["run_onboard_policy"].input_schema["properties"]
        assert "i_am_at_the_arm" not in run_props
        assert "release_gate" not in run_props

        res_real = await c.call_tool("run_onboard_policy", {"policy_id": "p1", "mode": "shadow"})
        assert res_real.is_error is True
        assert _body(res_real)["code"] == "PERMISSION_DENIED"

        # stopping has no follower check; without a lease of its own there is nothing of ours to stop
        res_stop = await c.call_tool("stop_onboard_policy", {})
        assert res_stop.is_error is True
        assert _body(res_stop)["code"] == "NO_LEASE"

    combined_armd.follower = None
    res_unk = await Client(build_server(ctrl_default)).__aenter__()
    try:
        err_unk = await res_unk.call_tool("run_onboard_policy", {"policy_id": "p1", "mode": "shadow"})
        assert err_unk.is_error is True
        assert _body(err_unk)["code"] == "PERMISSION_DENIED"
    finally:
        await res_unk.__aexit__(None, None, None)

    # 2b. Even with --allow-real-arm, 'live' and 'live_gated' are REJECTED at MCP layer
    combined_armd.follower = "so-arm101"
    ctrl_real = Controller(
        combined_armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(combined_armd.url, transport=detector_transport()),
        auto_lease=True,
        allow_real_arm=True,
    )
    try:
        async with Client(build_server(ctrl_real)) as c:
            for forbidden_mode in ("live", "live_gated", "LIVE", "unknown"):
                rej = await c.call_tool(
                    "run_onboard_policy",
                    {"policy_id": "p1", "mode": forbidden_mode},
                )
                assert rej.is_error is True
                assert _body(rej)["code"] == "INVALID_ARGUMENT"
            assert combined_armd.commands == []

            # 'shadow' and 'live_sim' forward literal mode with NO i_am_at_the_arm and NO release_gate
            combined_armd.auto_complete_after_s = 0.05
            res_shadow = await c.call_tool(
                "run_onboard_policy",
                {"policy_id": "p_sh", "mode": "shadow", "max_seconds": 1.0, "fps": 25.0},
            )
            assert not res_shadow.is_error, res_shadow.content

            res_lsim = await c.call_tool(
                "run_onboard_policy",
                {"policy_id": "p_ls", "mode": "live_sim", "max_seconds": 1.0},
            )
            assert not res_lsim.is_error, res_lsim.content

        starts = [b for p, b in combined_armd.commands if p == "/api/v1/action/policy/start"]
        assert len(starts) == 2
        assert starts[0]["mode"] == "shadow"
        assert starts[1]["mode"] == "live_sim"
        for body_sent in starts:
            assert "i_am_at_the_arm" not in body_sent
            assert "release_gate" not in body_sent
    finally:
        ctrl_real.shutdown()

    # 2c. Old armd lacking capabilities.policy_runtime -> UNSUPPORTED
    combined_armd.policy_runtime_cap = "__OMIT__"
    combined_armd.follower = "mock"
    ctrl_old = Controller(
        combined_armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(combined_armd.url, transport=detector_transport()),
        auto_lease=False,
    )
    try:
        async with Client(build_server(ctrl_old)) as c:
            st_old = await c.call_tool("policy_runtime_status", {})
            assert not st_old.is_error
            assert _body(st_old)["supported"] is False

            run_old = await c.call_tool("run_onboard_policy", {"policy_id": "p1", "mode": "shadow"})
            assert run_old.is_error is True
            assert _body(run_old)["code"] == "UNSUPPORTED"

            stop_old = await c.call_tool("stop_onboard_policy", {})
            assert stop_old.is_error is True
            assert _body(stop_old)["code"] == "UNSUPPORTED"
    finally:
        ctrl_old.shutdown()


# ---------------------------------------------------------------------------
# 3. End-to-end MAX_SECONDS / STOPPED / VISION_STALE & pending-load cancel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_e2e_max_seconds_stopped_vision_stale_and_cancel_during_load(
    combined_armd: CombinedPolicyArmd, camera_url: str
) -> None:
    ctrl = Controller(
        combined_armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(combined_armd.url, transport=detector_transport()),
        auto_lease=True,
    )
    ctrl.start()
    try:
        async with Client(build_server(ctrl)) as c:
            # 3a. MAX_SECONDS completion
            combined_armd.step_count = 30
            combined_armd.auto_complete_after_s = 0.06
            combined_armd.auto_complete_terminal = ("done", None, None, "MAX_SECONDS")
            res_max = await c.call_tool(
                "run_onboard_policy",
                {"policy_id": "pol_max", "mode": "shadow", "max_seconds": 1.0},
            )
            assert not res_max.is_error, res_max.content
            d_max = _body(res_max)
            assert d_max["status"] == "done"
            assert d_max["policy_id"] == "pol_max"
            assert d_max["mode"] == "shadow"
            assert d_max["stop_reason"] == "MAX_SECONDS"
            assert d_max["steps"] == 30
            assert d_max["completed_by_time_limit"] is True
            assert "does not indicate semantic task completion" in d_max["note"]

            # 3b. STOPPED via stop_onboard_policy while run_onboard_policy is running
            combined_armd.auto_complete_after_s = None
            combined_armd.step_count = 12
            run_task = asyncio.create_task(
                c.call_tool("run_onboard_policy", {"policy_id": "pol_stop", "mode": "live_sim", "max_seconds": 5.0})
            )
            for _ in range(50):
                if any(
                    p == "/api/v1/action/policy/start" and b.get("policy_id") == "pol_stop"
                    for p, b in combined_armd.commands
                ):
                    break
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.05)

            stop_res = await c.call_tool("stop_onboard_policy", {})
            assert not stop_res.is_error, stop_res.content
            stop_data = _body(stop_res)
            assert stop_data["stopped"] is True
            assert stop_data["policy"]["stop_reason"] == "STOPPED"

            res_stopped = await run_task
            assert res_stopped.is_error is True
            d_stop = _body(res_stopped)
            assert d_stop["code"] == "STOPPED"
            assert d_stop["stop_reason"] == "STOPPED"
            assert d_stop["status"] == "cancelled"
            assert d_stop["completed_by_time_limit"] is False

            # 3c. Runtime failure: VISION_STALE
            combined_armd.step_count = 7
            combined_armd.auto_complete_after_s = 0.06
            combined_armd.auto_complete_terminal = ("failed", "VISION_STALE", "frame age 450ms", "VISION_STALE")
            res_vis = await c.call_tool(
                "run_onboard_policy",
                {"policy_id": "pol_vis", "mode": "shadow", "max_seconds": 2.0},
            )
            assert res_vis.is_error is True
            d_vis = _body(res_vis)
            assert d_vis["code"] == "VISION_STALE"
            assert d_vis["stop_reason"] == "VISION_STALE"
            assert d_vis["status"] == "failed"
            assert d_vis["steps"] == 7
            assert d_vis["completed_by_time_limit"] is False

            # 3d. Cancellation during pending start/load sends /api/v1/action/policy/stop (NOT motion/stop)
            combined_armd.commands.clear()
            combined_armd.start_delay_s = 0.4
            combined_armd.auto_complete_after_s = None
            cancel_task = asyncio.create_task(
                c.call_tool("run_onboard_policy", {"policy_id": "pol_pend", "mode": "shadow", "max_seconds": 2.0})
            )
            for _ in range(50):
                if any(p == "/api/v1/action/policy/start" for p, _ in combined_armd.commands):
                    break
                await asyncio.sleep(0.02)
            cancel_task.cancel()
            with pytest.raises((asyncio.CancelledError, anyio_cancelled())):
                await cancel_task
            # Wait briefly for delayed start/cancel stop to settle
            for _ in range(30):
                if any(p == "/api/v1/action/policy/stop" for p, _ in combined_armd.commands):
                    break
                await asyncio.sleep(0.03)
            sent_paths = [p for p, _ in combined_armd.commands]
            assert "/api/v1/action/policy/stop" in sent_paths
            assert "/api/v1/motion/stop" not in sent_paths
    finally:
        combined_armd.start_delay_s = 0.0
        ctrl.shutdown()


def anyio_cancelled() -> type[BaseException]:
    import anyio

    return anyio.get_cancelled_exc_class()


@pytest.mark.asyncio
async def test_mcp_run_onboard_policy_cancel_event_prevents_start_and_stops_race(
    combined_armd: CombinedPolicyArmd, camera_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctrl = Controller(
        combined_armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(combined_armd.url, transport=detector_transport()),
        auto_lease=True,
    )
    ctrl.start()
    try:
        # 1. Pre-set cancel_event prevents start_policy completely
        combined_armd.commands.clear()
        pre_cancelled = threading.Event()
        pre_cancelled.set()
        with pytest.raises(ToolFail) as exc_pre:
            ctrl.run_onboard_policy("pol_pre", mode="shadow", cancel_event=pre_cancelled)
        assert exc_pre.value.code == "CANCELLED"
        assert [p for p, _ in combined_armd.commands if p == "/api/v1/action/policy/start"] == []

        # 2. Async MCP cancellation before start_policy runs in the worker never sends /policy/start
        combined_armd.commands.clear()
        gate_entered = threading.Event()
        release_gate = threading.Event()
        orig_cap = ctrl._require_policy_runtime_cap

        def gated_cap(mode: str | None = None) -> dict[str, Any]:
            res = orig_cap(mode)
            gate_entered.set()
            release_gate.wait(timeout=2.0)
            return res

        monkeypatch.setattr(ctrl, "_require_policy_runtime_cap", gated_cap)
        async with Client(build_server(ctrl)) as c:
            task = asyncio.create_task(
                c.call_tool("run_onboard_policy", {"policy_id": "pol_abandoned", "mode": "shadow"})
            )
            assert await asyncio.to_thread(gate_entered.wait, 2.0)
            task.cancel()
            with pytest.raises((asyncio.CancelledError, anyio_cancelled())):
                await task
            release_gate.set()
            await asyncio.sleep(0.05)
        monkeypatch.setattr(ctrl, "_require_policy_runtime_cap", orig_cap)
        assert [p for p, _ in combined_armd.commands if p == "/api/v1/action/policy/start"] == []

        # 3. Cancellation racing with start_policy immediately stops that exact handle
        combined_armd.commands.clear()
        combined_armd.auto_complete_after_s = None
        session = ctrl.actuator()
        race_event = threading.Event()
        orig_start = session.start_policy
        stopped_handles: list[Any] = []
        orig_stop = session.stop_policy

        def racing_start(*args: Any, **kwargs: Any) -> Any:
            h = orig_start(*args, **kwargs)
            race_event.set()
            return h

        def recording_stop(handle: Any = None, **kwargs: Any) -> bool:
            stopped_handles.append(handle)
            return orig_stop(handle, **kwargs)

        def forbidden_wait(*_a: Any, **_kw: Any) -> Any:
            raise AssertionError("wait_policy must not be called after start-race cancellation")

        monkeypatch.setattr(session, "start_policy", racing_start)
        monkeypatch.setattr(session, "stop_policy", recording_stop)
        monkeypatch.setattr(session, "wait_policy", forbidden_wait)

        with pytest.raises(ToolFail) as exc_race:
            ctrl.run_onboard_policy("pol_race", mode="shadow", cancel_event=race_event)
        assert exc_race.value.code == "CANCELLED"
        assert len(stopped_handles) == 1
        assert stopped_handles[0] is not None
        assert stopped_handles[0].policy_id == "pol_race"
        sent_paths = [p for p, _ in combined_armd.commands]
        assert "/api/v1/action/policy/start" in sent_paths
        assert "/api/v1/action/policy/stop" in sent_paths
    finally:
        ctrl.shutdown()


# ---- sandbox uploads / activation through the operator session --------------------------------------


def test_sandbox_client_unlocks_with_pin_and_guards_plaintext(monkeypatch):
    monkeypatch.delenv("REBOT_OPERATOR_TOKEN", raising=False)
    monkeypatch.delenv("REBOT_ALLOW_INSECURE_OPERATOR_AUTH", raising=False)
    calls: list[tuple[str, str | None]] = []

    def handler(req):
        calls.append((req.url.path, req.headers.get("authorization")))
        if req.url.path == "/api/v1/auth/unlock":
            return Response(200, json={"role": "operator", "token": "tok", "expires_in_s": 60})
        if req.headers.get("authorization") != "Bearer tok":
            return Response(403, json={"error": "operator_required", "code": "OPERATOR_REQUIRED", "message": "x"})
        return Response(200, json={"mode": "sim"})

    t = MockTransport(handler)
    client = ArmdSandboxClient("http://127.0.0.1:8765", operator_pin="123456", transport=t)
    assert client.activate("sim", scene="default") == {"mode": "sim"}
    assert [p for p, _ in calls] == ["/api/v1/sandbox/activate", "/api/v1/auth/unlock", "/api/v1/sandbox/activate"]
    assert calls[-1][1] == "Bearer tok"

    from rebot import OperatorRequired, RebotError

    with pytest.raises(OperatorRequired):  # no PIN, no token
        ArmdSandboxClient("http://127.0.0.1:8765", transport=t).activate("sim")
    with pytest.raises(RebotError) as ei:  # plaintext to a non-loopback host
        ArmdSandboxClient("http://192.168.42.1:8765", operator_pin="123456", transport=t).activate("sim")
    assert ei.value.code == "INSECURE_TRANSPORT"
    ok = ArmdSandboxClient(
        "http://192.168.42.1:8765", operator_token="tok", allow_insecure_operator_auth=True, transport=t
    )
    assert ok.activate("sim") == {"mode": "sim"}


@pytest.mark.asyncio
async def test_mcp_stop_onboard_policy_on_a_real_follower(combined_armd: CombinedPolicyArmd, camera_url: str) -> None:
    """stop_onboard_policy is registered like stop and works when armd reports a real follower (default
    sim-guarded mode, no --allow-real-arm): it only stops, while run_onboard_policy stays refused."""
    ctrl = Controller(
        combined_armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(combined_armd.url, transport=detector_transport()),
        auto_lease=True,
        allow_real_arm=False,
    )
    ctrl.start()
    try:
        async with Client(build_server(ctrl)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert {"stop", "stop_onboard_policy"} <= names
            # a run of this server is active (started while armd reported the mock follower) ...
            combined_armd.auto_complete_after_s = None
            combined_armd.step_count = 5
            run_task = asyncio.create_task(
                c.call_tool("run_onboard_policy", {"policy_id": "pol_real", "mode": "shadow", "max_seconds": 5.0})
            )
            for _ in range(50):
                if any(p == "/api/v1/action/policy/start" for p, _ in combined_armd.commands):
                    break
                await asyncio.sleep(0.02)
            await asyncio.sleep(0.05)
            # ... then armd reports a real follower: starting is refused, stopping still works
            combined_armd.follower = "so-arm101"
            stop_res = await c.call_tool("stop_onboard_policy", {})
            assert not stop_res.is_error, stop_res.content
            assert _body(stop_res)["stopped"] is True
            assert any(p == "/api/v1/action/policy/stop" for p, _ in combined_armd.commands)
            assert _body(await run_task)["stop_reason"] == "STOPPED"
            refused = await c.call_tool("run_onboard_policy", {"policy_id": "pol_real", "mode": "shadow"})
            assert _body(refused)["code"] == "PERMISSION_DENIED"
    finally:
        ctrl.shutdown()


# ---------------------------------------------------------------------------
# 4. Regression tests: external ONNX default rejection, RMLP dims, MCP telemetry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_external_onnx_tensor_data_rejected_by_default_in_digest_and_upload(
    armd: Any, camera_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pj_bytes = _make_manifest_bytes(name="ext_pol", model_file="model.onnx")
    ext_onnx = _make_external_data_onnx_bytes()

    # 1. compute_policy_bundle_digest_bytes rejects external ONNX by default for .onnx
    with pytest.raises(ReleaseGateError, match="EXTERNAL"):
        compute_policy_bundle_digest_bytes(pj_bytes, ext_onnx, "model.onnx")

    # Non-ONNX (.rmlp) remains exempt from protobuf scanning
    rmlp_bytes = encode_rmlp_bytes(extract_mlp_from_onnx_bytes(_make_linear_onnx()))
    pj_rmlp = _make_manifest_bytes(name="rmlp_ok", model_file="model.rmlp")
    rmlp_digest = compute_policy_bundle_digest_bytes(pj_rmlp, rmlp_bytes, "model.rmlp")
    assert len(rmlp_digest) == 64

    # 2. CLI upload_policy with release_gate.json rejects external ONNX before HTTP POST
    pol_dir = tmp_path / "ext_pol_dir"
    pol_dir.mkdir()
    (pol_dir / "policy.json").write_bytes(pj_bytes)
    (pol_dir / "model.onnx").write_bytes(ext_onnx)
    raw_digest = compute_policy_bundle_digest_bytes(pj_bytes, ext_onnx, "model.onnx", reject_external_onnx=False)
    gate_bytes = _make_release_gate_bytes(raw_digest)
    (pol_dir / "release_gate.json").write_bytes(gate_bytes)

    posts: list[dict[str, Any]] = []
    monkeypatch.setattr(
        ArmdSandboxClient,
        "_request",
        lambda self, method, path, body=None: posts.append(body or {}) or {"id": "ext_pol"},
    )
    cli_client = ArmdSandboxClient("http://127.0.0.1:8765")
    with pytest.raises(ReleaseGateError, match="EXTERNAL"):
        cli_client.upload_policy(pol_dir)
    assert posts == []

    # 3. MCP upload_sandbox_pack with release_gate.json rejects external ONNX
    armd.devplat = True
    ctrl = Controller(
        armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        auto_lease=False,
    )
    async with Client(build_server(ctrl)) as c:
        res = await c.call_tool(
            "upload_sandbox_pack",
            {
                "kind": "policy",
                "files": {
                    "policy.json": pj_bytes.decode("utf-8"),
                    "model.onnx": "base64:" + base64.b64encode(ext_onnx).decode("ascii"),
                    "release_gate.json": gate_bytes.decode("utf-8"),
                },
            },
        )
        assert res.is_error is True
        err = _body(res)
        assert err["code"] == "INVALID_ARGUMENT"
        assert "EXTERNAL" in err["message"]


@pytest.mark.asyncio
async def test_rmlp_dimension_mismatch_rejected_by_cli_and_mcp(
    armd: Any, camera_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pol_dir = tmp_path / "dim_mismatch_pol"
    pol_dir.mkdir()
    pj_bytes = _make_manifest_bytes(name="dim_mismatch_pol", model_file="model.rmlp")
    bad_rmlp = encode_rmlp_bytes(
        [RmlpLayer(7, 6, RmlpActivation.NONE, np.zeros((6, 7), dtype=np.float32), np.zeros(6, dtype=np.float32))]
    )
    (pol_dir / "policy.json").write_bytes(pj_bytes)
    (pol_dir / "model.rmlp").write_bytes(bad_rmlp)

    # 1. CLI validate rejects out_dim=6 vs action_dim=7
    assert scene_cli_main(["validate", str(pol_dir)]) == 1

    # 2. CLI upload_policy rejects before HTTP POST
    posts: list[dict[str, Any]] = []
    monkeypatch.setattr(
        ArmdSandboxClient,
        "_request",
        lambda self, method, path, body=None: posts.append(body or {}) or {"id": "dim_mismatch_pol"},
    )
    cli_client = ArmdSandboxClient("http://127.0.0.1:8765")
    with pytest.raises(ValueError, match="output_dim \\(6\\).*action_dim \\(7\\)"):
        cli_client.upload_policy(pol_dir)
    assert posts == []

    # 3. MCP upload_sandbox_pack rejects out_dim=6 vs action_dim=7
    armd.devplat = True
    ctrl = Controller(
        armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(armd.url, transport=detector_transport()),
        auto_lease=False,
    )
    async with Client(build_server(ctrl)) as c:
        res = await c.call_tool(
            "upload_sandbox_pack",
            {
                "kind": "policy",
                "files": {
                    "policy.json": pj_bytes.decode("utf-8"),
                    "model.rmlp": "base64:" + base64.b64encode(bad_rmlp).decode("ascii"),
                },
            },
        )
        assert res.is_error is True
        err = _body(res)
        assert err["code"] == "INVALID_ARGUMENT"
        assert "output_dim (6)" in err["message"]
        assert "action_dim (7)" in err["message"]

        # 4. Vision layout top1_box_norm_v1 requires in_dim = action_dim + 6 = 13
        pj_vis = json.loads(pj_bytes.decode("utf-8"))
        pj_vis["vision"] = {"layout": "top1_box_norm_v1"}
        pj_vis_bytes = json.dumps(pj_vis).encode("utf-8")
        rmlp_7x7 = encode_rmlp_bytes(
            [RmlpLayer(7, 7, RmlpActivation.NONE, np.eye(7, dtype=np.float32), np.zeros(7, dtype=np.float32))]
        )
        (pol_dir / "policy.json").write_bytes(pj_vis_bytes)
        (pol_dir / "model.rmlp").write_bytes(rmlp_7x7)
        assert scene_cli_main(["validate", str(pol_dir)]) == 1
        res_vis_bad = await c.call_tool(
            "upload_sandbox_pack",
            {
                "kind": "policy",
                "files": {
                    "policy.json": pj_vis_bytes.decode("utf-8"),
                    "model.rmlp": "base64:" + base64.b64encode(rmlp_7x7).decode("ascii"),
                },
            },
        )
        assert res_vis_bad.is_error is True
        assert "13" in _body(res_vis_bad)["message"]

        # Matching 13 -> 7 RMLP passes CLI validate and MCP upload
        w13 = np.zeros((7, 13), dtype=np.float32)
        rmlp_13x7 = encode_rmlp_bytes(
            [RmlpLayer(13, 7, RmlpActivation.NONE, w13, np.zeros(7, dtype=np.float32))]
        )
        (pol_dir / "model.rmlp").write_bytes(rmlp_13x7)
        assert scene_cli_main(["validate", str(pol_dir)]) == 0
        res_vis_ok = await c.call_tool(
            "upload_sandbox_pack",
            {
                "kind": "policy",
                "files": {
                    "policy.json": pj_vis_bytes.decode("utf-8"),
                    "model.rmlp": "base64:" + base64.b64encode(rmlp_13x7).decode("ascii"),
                },
            },
        )
        assert not res_vis_ok.is_error, res_vis_ok.content


@pytest.mark.asyncio
async def test_mcp_run_onboard_policy_does_not_mix_newer_policy_telemetry(
    combined_armd: CombinedPolicyArmd, camera_url: str
) -> None:
    combined_armd.auto_complete_after_s = None
    ctrl = Controller(
        combined_armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(combined_armd.url, transport=detector_transport()),
        auto_lease=True,
    )
    ctrl.start()
    try:
        # 1. Success path: previous_action matches handle.action_id while status.policy belongs to a newer action
        def supersede_done(aid: int, _body: dict[str, Any]) -> None:
            def worker() -> None:
                with combined_armd.lock:
                    combined_armd.previous_action = {
                        "id": aid,
                        "kind": "policy",
                        "state": "done",
                        "code": None,
                        "message": None,
                        "started_at": 1.0,
                        "finished_at": 2.0,
                    }
                    combined_armd.action = {
                        "id": aid + 1,
                        "kind": "policy",
                        "state": "running",
                        "started_at": 2.0,
                    }
                    combined_armd.policy_state = {
                        "action_id": aid + 1,
                        "active": True,
                        "policy_id": "newer_pol",
                        "mode": "live_sim",
                        "artifact_digest": "sha256:newer",
                        "backend": "onnx",
                        "steps": 999,
                        "stop_reason": "MAX_SECONDS",
                    }
                combined_armd.push_obs()

            threading.Thread(target=worker, daemon=True).start()

        combined_armd.on_start = supersede_done
        async with Client(build_server(ctrl)) as c:
            res_ok = await c.call_tool(
                "run_onboard_policy",
                {"policy_id": "older_pol", "mode": "shadow", "max_seconds": 2.0},
            )
            assert not res_ok.is_error, res_ok.content
            d_ok = _body(res_ok)
            assert d_ok["action_id"] == 10
            assert d_ok["policy_id"] == "older_pol"
            assert d_ok["mode"] == "shadow"
            assert d_ok["artifact_digest"] == "sha256:deadbeef"
            assert d_ok["backend"] == "rmlp"
            assert d_ok["steps"] is None
            assert d_ok["stop_reason"] is None
            assert d_ok["completed_by_time_limit"] is False

            # 2. Failure path: previous_action failed while status.policy belongs to a newer action
            def supersede_fail(aid: int, _body: dict[str, Any]) -> None:
                def worker() -> None:
                    with combined_armd.lock:
                        combined_armd.previous_action = {
                            "id": aid,
                            "kind": "policy",
                            "state": "failed",
                            "code": "JUMP_LIMIT",
                            "message": "joint jump",
                            "started_at": 1.0,
                            "finished_at": 2.0,
                        }
                        combined_armd.action = {
                            "id": aid + 1,
                            "kind": "policy",
                            "state": "running",
                            "started_at": 2.0,
                        }
                        combined_armd.policy_state = {
                            "action_id": aid + 1,
                            "active": True,
                            "policy_id": "newer_pol_2",
                            "mode": "live_sim",
                            "artifact_digest": "sha256:newer2",
                            "backend": "onnx",
                            "steps": 888,
                            "stop_reason": "MAX_SECONDS",
                        }
                    combined_armd.push_obs()

                threading.Thread(target=worker, daemon=True).start()

            combined_armd.on_start = supersede_fail
            res_fail = await c.call_tool(
                "run_onboard_policy",
                {"policy_id": "older_fail", "mode": "shadow", "max_seconds": 2.0},
            )
            assert res_fail.is_error is True
            d_fail = _body(res_fail)
            assert d_fail["code"] == "JUMP_LIMIT"
            assert d_fail["action_id"] == 11
            assert d_fail["policy_id"] == "older_fail"
            assert d_fail["mode"] == "shadow"
            assert d_fail["artifact_digest"] == "sha256:deadbeef"
            assert d_fail["stop_reason"] == "JUMP_LIMIT"
            assert d_fail["steps"] is None
            assert d_fail["completed_by_time_limit"] is False
    finally:
        combined_armd.on_start = None
        ctrl.shutdown()


@pytest.mark.asyncio
async def test_mcp_policy_tools_report_policy_stats_and_warmup(
    combined_armd: CombinedPolicyArmd, camera_url: str
) -> None:
    stats = {
        "steps": 30,
        "overruns": 2,
        "skipped": 0,
        "infer_us": {"p50": 800, "p99": 1500, "max": 2000},
        "period_us": 33333,
    }
    combined_armd.ack_extra = {"warmup_infer_us": {"p50": 700, "max": 1200, "n": 5}, "too_slow": False}
    combined_armd.action_extra = {"policy_stats": stats}
    combined_armd.auto_complete_after_s = 0.06
    ctrl = Controller(
        combined_armd.client,
        VideoGrabber(camera_url, backend="auto"),
        DetectionClient(combined_armd.url, transport=detector_transport()),
        auto_lease=True,
    )
    ctrl.start()
    try:
        async with Client(build_server(ctrl)) as c:
            res = await c.call_tool(
                "run_onboard_policy", {"policy_id": "pol_t", "mode": "shadow", "max_seconds": 1.0}
            )
            assert not res.is_error, res.content
            d = _body(res)
            assert d["policy_stats"]["overruns"] == 2 and d["policy_stats"]["infer_us"]["p99"] == 1500.0
            assert d["warmup_infer_us"] == {"p50": 700.0, "max": 1200.0, "n": 5}
            assert d["too_slow"] is False

            st = await c.call_tool("policy_runtime_status", {})
            assert not st.is_error, st.content
            pol = _body(st)["policy"]
            assert pol["action_id"] == d["action_id"]
            assert pol["policy_stats"]["steps"] == 30
            assert pol["warmup_infer_us"]["n"] == 5 and pol["too_slow"] is False
    finally:
        ctrl.shutdown()
