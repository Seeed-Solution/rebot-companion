"""Tests for Contract C: video_embedding manifest, width budget, export digests, and PC permission matrix."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_companion import policy_runner
from rebot_companion.embedding_publisher import EmbeddingPublisher, EmbeddingStaleError
from rebot_companion.onnx_policy import (
    ONNX_POLICY_FORMAT,
    OnnxPolicyManifest,
    _encode_int,
    _encode_message,
    _encode_string,
    _make_node,
    _make_tensor,
    _make_value_info,
    build_linear_onnx_bytes,
    scaffold_onnx_policy,
    validate_policy_dir,
)
from rebot_companion.policy_export import export_onnx_policy_package
from rebot_companion.policy_export import main as policy_export_main
from rebot_companion.policy_runner import (
    OnnxPolicy,
    PolicyRunner,
    RmlpPolicy,
    RunnerError,
    parse_policy,
)
from rebot_companion.release_gate import (
    EMPTY_CALIBRATION_DIGEST,
    RELEASE_GATE_SCHEMA_VERSION,
    PolicyGateError,
    ReleaseGate,
    ReleaseGateError,
    compute_policy_bundle_digest_bytes,
    load_release_gate,
    record_video_embedding_digests,
    verify_release_gate,
)
from rebot_companion.rmlp_export import (
    RmlpActivation,
    RmlpExportError,
    RmlpLayer,
    encode_rmlp_bytes,
    export_rmlp_for_policy_dir,
    validate_rmlp_against_manifest,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def _joint_names(n: int) -> list[str]:
    return [f"joint_{i + 1}" for i in range(n)]


def _base_manifest(
    *,
    action_dim: int = 7,
    vision: dict[str, Any] | None = None,
    model_file: str = "model.onnx",
    inputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "format": ONNX_POLICY_FORMAT,
        "name": "emb_test_pol",
        "robot": "b601dm" if action_dim == 7 else "so-arm101",
        "fps": 10,
        "action_dim": action_dim,
        "unit_mode": "rad",
        "action_space": "joint_positions",
        "joint_names": _joint_names(action_dim),
        "model_file": model_file,
        "inputs": inputs or {"state": {"name": "observation.state", "shape": [1, action_dim], "dtype": "float32"}},
        "outputs": {"action": {"name": "action", "shape": [1, action_dim], "dtype": "float32"}},
        "normalization": {},
    }
    if vision is not None:
        d["vision"] = vision
    return d


def _build_mlp_onnx_bytes(in_dim: int, out_dim: int) -> bytes:
    w = np.zeros((in_dim, out_dim), dtype=np.float32)
    for i in range(min(in_dim, out_dim)):
        w[i, i] = 1.0
    b = np.zeros((out_dim,), dtype=np.float32)
    return build_linear_onnx_bytes("observation.state", "action", w, b)


def _build_flatten_linear_encoder_onnx(weight: np.ndarray, bias: np.ndarray, *, chw: tuple[int, int, int]) -> bytes:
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


def _write_lerobot_dataset(root: Path, *, dof: int = 7, fps: int = 10) -> Path:
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    names = _joint_names(dof)
    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "unit_mode": "rad",
        "profile_id": "rebot-b601dm" if dof == 7 else "so-arm101",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [dof], "names": names},
            "action": {"dtype": "float32", "shape": [dof], "names": names},
        },
    }
    stats = {
        "observation.state": {"mean": [0.0] * dof, "std": [1.0] * dof},
        "action": {"mean": [0.0] * dof, "std": [1.0] * dof},
    }
    (meta / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (meta / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    return root


def _make_gate_for_dir(pol_dir: Path, *, profile_id: str = "b601dm") -> Path:
    pj = pol_dir / "policy.json"
    pj_bytes = pj.read_bytes()
    raw = json.loads(pj_bytes.decode("utf-8"))
    model_rel = raw.get("model_file", "model.onnx")
    model_bytes = (pol_dir / model_rel).read_bytes()
    digest = compute_policy_bundle_digest_bytes(pj_bytes, model_bytes, model_rel)
    gate_dict: dict[str, Any] = {
        "schema_version": RELEASE_GATE_SCHEMA_VERSION,
        "authorization_tier": "supervised_first_run",
        "policy_sha256": digest,
        "scene_id": "default",
        "tool_id": "default",
        "profile_id": profile_id,
        "calibration_digest": EMPTY_CALIBRATION_DIGEST,
        "runner_config": {
            "fps": int(raw.get("fps", 10)),
            "max_speed_scale": 0.3,
            "unit_mode": raw.get("unit_mode", "rad"),
            "action_space": raw.get("action_space", "joint_positions"),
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
    gate_dict = record_video_embedding_digests(gate_dict, pol_dir)
    gate_path = pol_dir / "release_gate.json"
    gate_path.write_text(json.dumps(gate_dict, indent=2), encoding="utf-8")
    return gate_path


def test_manifest_video_embedding_validation_and_backward_compatibility(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")

    # Non-vision & top1_box_norm_v1 (both source=None and source="detector", C15) remain backward compatible
    non_vis = OnnxPolicyManifest.from_dict(_base_manifest())
    assert non_vis.is_video_embedding is False
    assert "vision" not in non_vis.to_dict()

    for top1_vis in ({"layout": "top1_box_norm_v1"}, {"source": "detector", "layout": "top1_box_norm_v1"}):
        top1 = OnnxPolicyManifest.from_dict(_base_manifest(vision=top1_vis))
        assert top1.is_video_embedding is False
        assert top1.vision_dim == 6
        assert top1.to_dict()["vision"] == top1_vis

    # Valid video_embedding with embedding_norm and integer fps_staleness_budget_ms
    valid_vis = {
        "source": "video_embedding",
        "layout": "embedding_v1",
        "embedding_dim": 8,
        "history_len": 4,
        "max_staleness_ms": 300,
        "max_window_span_ms": 700,
        "fps_staleness_budget_ms": 200,
        "encoder_artifact_sha256": SHA_A,
        "preprocess_config_sha256": SHA_B,
        "embedding_norm": {"mean": [0.0] * 8, "std": [1.0] * 8},
    }
    m = OnnxPolicyManifest.from_dict(_base_manifest(vision=valid_vis))
    assert m.is_video_embedding is True
    assert m.vision_dim == 32
    assert isinstance(m.to_dict()["vision"]["max_staleness_ms"], int)
    assert isinstance(m.to_dict()["vision"]["max_window_span_ms"], int)
    assert isinstance(m.to_dict()["vision"]["fps_staleness_budget_ms"], int)

    # Reject invalid bounds / types / missing fields / C12 & C14 rules
    bad_cases: list[tuple[dict[str, Any], str]] = [
        ({**valid_vis, "history_len": 0}, "history_len"),
        ({**valid_vis, "history_len": True}, "history_len"),
        ({**valid_vis, "max_staleness_ms": 501}, "max_staleness_ms"),
        ({**valid_vis, "max_staleness_ms": 0}, "max_staleness_ms"),
        ({**valid_vis, "max_staleness_ms": 300.0}, "integer"),
        ({**valid_vis, "max_window_span_ms": 2001}, "max_window_span_ms"),
        ({**valid_vis, "max_window_span_ms": 700.0}, "integer"),
        ({**valid_vis, "history_len": 4, "max_staleness_ms": 400, "max_window_span_ms": 300}, "must be >="),
        ({**valid_vis, "fps_staleness_budget_ms": 0}, "fps_staleness_budget_ms"),
        ({**valid_vis, "fps_staleness_budget_ms": -10}, "fps_staleness_budget_ms"),
        ({**valid_vis, "encoder_artifact_sha256": "xyz"}, "encoder_artifact_sha256"),
        ({**valid_vis, "preprocess_config_sha256": "a" * 63}, "preprocess_config_sha256"),
        ({**valid_vis, "embedding_norm": {"mean": [0.0] * 7, "std": [1.0] * 8}}, "mean length"),
        ({**valid_vis, "embedding_norm": {"mean": [0.0] * 8, "std": [0.0] * 8}}, "strictly positive"),
    ]
    for bad_vis, match in bad_cases:
        with pytest.raises(ValueError, match=match):
            OnnxPolicyManifest.from_dict(_base_manifest(vision=bad_vis))

    # C14: duplicate inputs.state.name == inputs.embedding.name rejected in manifest & export
    dup_inputs = {
        "state": {"name": "observation.state", "shape": [1, 7], "dtype": "float32"},
        "embedding": {"name": "observation.state", "shape": [1, 32], "dtype": "float32"},
    }
    with pytest.raises(ValueError, match="must differ|must be distinct"):
        OnnxPolicyManifest.from_dict(_base_manifest(vision=valid_vis, inputs=dup_inputs))

    ds = _write_lerobot_dataset(tmp_path / "ds_c14", dof=7, fps=10)
    enc = tmp_path / "enc.onnx"
    enc.write_bytes(b"enc")
    prep = tmp_path / "prep.json"
    prep.write_text(json.dumps({"height": 4, "width": 4}), encoding="utf-8")
    with pytest.raises(ValueError, match="must differ|must be distinct"):
        export_onnx_policy_package(
            tmp_path / "dup_export",
            _build_mlp_onnx_bytes(7, 7),
            ds,
            robot="b601dm",
            policy_id="dup_export",
            vision={k: v for k, v in valid_vis.items() if not k.endswith("_sha256")},
            encoder_path=enc,
            preprocess_path=prep,
            state_input_name="shared",
            embedding_input_name="shared",
        )


def test_width_budget_1024_enforced_in_onnx_policy_and_rmlp_export(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")

    ok_vis = {
        "source": "video_embedding",
        "layout": "embedding_v1",
        "embedding_dim": 127,
        "history_len": 8,
        "max_staleness_ms": 300,
        "max_window_span_ms": 700,
        "encoder_artifact_sha256": SHA_A,
        "preprocess_config_sha256": SHA_B,
    }
    assert OnnxPolicyManifest.from_dict(_base_manifest(action_dim=7, vision=ok_vis)).vision_dim == 1016

    over_vis = {**ok_vis, "embedding_dim": 128}
    with pytest.raises(ValueError, match="width budget exceeded"):
        OnnxPolicyManifest.from_dict(_base_manifest(action_dim=7, vision=over_vis))

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7)
    enc = tmp_path / "encoder.onnx"
    enc.write_bytes(b"enc")
    prep = tmp_path / "preprocess.json"
    prep.write_text(json.dumps({"height": 4, "width": 4}), encoding="utf-8")

    with pytest.raises(ValueError, match="width budget exceeded"):
        export_onnx_policy_package(
            tmp_path / "over_pkg",
            _build_mlp_onnx_bytes(1031, 7),
            ds,
            robot="b601dm",
            policy_id="over_pkg",
            vision={
                "source": "video_embedding",
                "layout": "embedding_v1",
                "embedding_dim": 128,
                "history_len": 8,
                "max_staleness_ms": 300,
                "max_window_span_ms": 700,
            },
            encoder_path=enc,
            preprocess_path=prep,
        )
    assert not (tmp_path / "over_pkg").exists()

    small_rmlp = encode_rmlp_bytes(
        [RmlpLayer(1024, 7, RmlpActivation.NONE, np.zeros((7, 1024), dtype=np.float32), np.zeros(7, dtype=np.float32))]
    )
    with pytest.raises(ValueError, match="width budget exceeded"):
        validate_rmlp_against_manifest(
            small_rmlp, _base_manifest(action_dim=7, vision=over_vis, model_file="model.rmlp")
        )

    over_dir = tmp_path / "over_rmlp_dir"
    over_dir.mkdir()
    (over_dir / "policy.json").write_text(
        json.dumps(_base_manifest(action_dim=7, vision=over_vis)), encoding="utf-8"
    )
    (over_dir / "model.onnx").write_bytes(_build_mlp_onnx_bytes(7, 7))
    with pytest.raises(RmlpExportError, match="width budget exceeded"):
        export_rmlp_for_policy_dir(over_dir, verify_ort=False)


def test_export_writes_exact_int_and_sha256_pins_and_rmlp_rejects_pin_mismatch(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    enc_bytes = b"frozen-encoder-artifact-v1"
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(enc_bytes)
    prep_bytes = (json.dumps({"height": 4, "width": 4, "layout": "NCHW"}) + "\n").encode("utf-8")
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_bytes(prep_bytes)

    expected_enc_sha = hashlib.sha256(enc_bytes).hexdigest()
    expected_prep_sha = hashlib.sha256(prep_bytes).hexdigest()

    # D=8, T=4 -> in_dim = 7 + 32 = 39
    w = np.zeros((39, 7), dtype=np.float32)
    w[:7, :7] = np.eye(7, dtype=np.float32)
    w[7:14, :7] += 0.1 * np.eye(7, dtype=np.float32)
    b = np.zeros((7,), dtype=np.float32)
    onnx_bytes = build_linear_onnx_bytes("observation.state", "action", w, b)
    onnx_file = tmp_path / "trained.onnx"
    onnx_file.write_bytes(onnx_bytes)

    # C12: CLI export emits integer int for max_staleness_ms / max_window_span_ms / fps_staleness_budget_ms
    pkg_dir = tmp_path / "emb_pkg"
    rc = policy_export_main(
        [
            "--onnx",
            str(onnx_file),
            "--dataset",
            str(ds),
            "--out",
            str(pkg_dir),
            "--robot",
            "b601dm",
            "--vision-source",
            "video_embedding",
            "--embedding-dim",
            "8",
            "--history-len",
            "4",
            "--max-staleness-ms",
            "300",
            "--max-window-span-ms",
            "700",
            "--fps-staleness-budget-ms",
            "200",
            "--encoder",
            str(enc_path),
            "--preprocess",
            str(prep_path),
        ]
    )
    assert rc == 0

    pj_on_disk = json.loads((pkg_dir / "policy.json").read_text(encoding="utf-8"))
    assert type(pj_on_disk["vision"]["max_staleness_ms"]) is int
    assert type(pj_on_disk["vision"]["max_window_span_ms"]) is int
    assert type(pj_on_disk["vision"]["fps_staleness_budget_ms"]) is int
    assert pj_on_disk["vision"]["encoder_artifact_sha256"] == expected_enc_sha
    assert pj_on_disk["vision"]["preprocess_config_sha256"] == expected_prep_sha
    validate_policy_dir(pkg_dir)

    # C13: RMLP export writes missing hashes when omitted, and REJECTS mismatched existing pins atomically
    rmlp_dir = tmp_path / "emb_rmlp_pkg"
    rmlp_dir.mkdir()
    raw_rmlp_pj = dict(pj_on_disk)
    raw_rmlp_pj["vision"] = {
        "source": "video_embedding",
        "layout": "embedding_v1",
        "embedding_dim": 8,
        "history_len": 4,
        "max_staleness_ms": 300,
        "max_window_span_ms": 700,
    }
    (rmlp_dir / "policy.json").write_text(json.dumps(raw_rmlp_pj), encoding="utf-8")
    (rmlp_dir / "model.onnx").write_bytes(onnx_bytes)

    # C-R2-9: out_name colliding with encoder_path or preprocess_path is rejected
    col_dir = tmp_path / "col_rmlp_pkg"
    col_dir.mkdir()
    (col_dir / "policy.json").write_text(json.dumps(raw_rmlp_pj), encoding="utf-8")
    (col_dir / "model.onnx").write_bytes(onnx_bytes)
    col_enc = col_dir / "encoder.onnx"
    col_enc.write_bytes(enc_bytes)
    col_prep = col_dir / "preprocess.json"
    col_prep.write_bytes(prep_bytes)
    for bad_out in ("encoder.onnx", "preprocess.json"):
        with pytest.raises(RmlpExportError, match="must not overwrite"):
            export_rmlp_for_policy_dir(
                col_dir,
                out_name=bad_out,
                encoder_path=col_enc,
                preprocess_path=col_prep,
                verify_ort=False,
            )

    # C-R2-10 & C-R2-12: .rmlp is replaced BEFORE policy.json and failed replace cleans up temp files
    prov = export_rmlp_for_policy_dir(rmlp_dir, encoder_path=enc_path, preprocess_path=prep_path)
    assert prov["input_dim"] == 39
    assert prov["output_dim"] == 7
    assert prov["encoder_artifact_sha256"] == expected_enc_sha
    assert prov["preprocess_config_sha256"] == expected_prep_sha

    import os as _os

    atomic_dir = tmp_path / "atomic_rmlp_pkg"
    atomic_dir.mkdir()
    (atomic_dir / "policy.json").write_text(json.dumps(raw_rmlp_pj), encoding="utf-8")
    (atomic_dir / "model.onnx").write_bytes(onnx_bytes)
    replaced_order: list[str] = []
    real_replace = _os.replace

    def _spy_replace(src: Any, dst: Any) -> None:
        replaced_order.append(Path(dst).name)
        if Path(dst).name == "policy.json":
            raise OSError("simulated replace failure")
        real_replace(src, dst)

    try:
        _os.replace = _spy_replace  # type: ignore[assignment]
        with pytest.raises(OSError, match="simulated replace failure"):
            export_rmlp_for_policy_dir(atomic_dir, encoder_path=enc_path, preprocess_path=prep_path, verify_ort=False)
    finally:
        _os.replace = real_replace  # type: ignore[assignment]
    assert replaced_order == ["model.rmlp", "policy.json"]
    assert list(atomic_dir.glob("*.tmp-*")) == []
    assert not any(p.name.startswith(".") for p in atomic_dir.iterdir())

    other_enc = tmp_path / "other_encoder.onnx"
    other_enc.write_bytes(b"different-encoder-artifact")
    before_rmlp_bytes = (rmlp_dir / "model.rmlp").read_bytes()
    before_pj_bytes = (rmlp_dir / "policy.json").read_bytes()
    with pytest.raises(RmlpExportError, match="encoder_artifact_sha256 .* does not match"):
        export_rmlp_for_policy_dir(rmlp_dir, encoder_path=other_enc, preprocess_path=prep_path)
    assert (rmlp_dir / "model.rmlp").read_bytes() == before_rmlp_bytes
    assert (rmlp_dir / "policy.json").read_bytes() == before_pj_bytes

    # Release gate records encoder_artifact_sha256 and preprocess_config_sha256
    gate_path = _make_gate_for_dir(pkg_dir)
    gate = load_release_gate(gate_path)
    assert gate.encoder_artifact_sha256 == expected_enc_sha
    assert gate.preprocess_config_sha256 == expected_prep_sha

    verified = verify_release_gate(
        gate,
        policy_dir=pkg_dir,
        profile_id="b601dm",
        speed_scale=0.3,
        unit_mode="rad",
        action_space="joint_positions",
        fps=10,
        scene_id="default",
        tool_id="default",
        calibration_digest=EMPTY_CALIBRATION_DIGEST,
        pc_live=False,
    )
    assert verified == gate.policy_sha256

    tampered_gate = ReleaseGate.from_dict({**gate.to_dict(), "encoder_artifact_sha256": "0" * 64})
    with pytest.raises(ReleaseGateError, match="encoder_artifact_sha256"):
        verify_release_gate(
            tampered_gate,
            policy_dir=pkg_dir,
            profile_id="b601dm",
            speed_scale=0.3,
            unit_mode="rad",
            action_space="joint_positions",
            fps=10,
            scene_id="default",
            tool_id="default",
            calibration_digest=EMPTY_CALIBRATION_DIGEST,
            pc_live=False,
        )


def test_pc_permission_matrix_and_mock_sim_shadow_runs(armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("onnxruntime")

    # Create real frozen ONNX encoder + preprocess (honors C2: no encoder_fn + encoder_path mixing)
    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(_build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4)))
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_text(json.dumps({"height": 4, "width": 4, "layout": "NCHW"}), encoding="utf-8")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    b7 = np.zeros((7,), dtype=np.float32)
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, b7)

    emb_onnx_dir = tmp_path / "emb_onnx"
    export_onnx_policy_package(
        emb_onnx_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="emb_onnx",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 300,
            "max_window_span_ms": 700,
            "fps_staleness_budget_ms": 300,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )
    emb_onnx_gate = _make_gate_for_dir(emb_onnx_dir)

    emb_rmlp_dir = tmp_path / "emb_rmlp"
    emb_rmlp_dir.mkdir()
    pj_emb_rmlp = json.loads((emb_onnx_dir / "policy.json").read_text(encoding="utf-8"))
    pj_emb_rmlp["model_file"] = "model.rmlp"
    (emb_rmlp_dir / "policy.json").write_text(json.dumps(pj_emb_rmlp), encoding="utf-8")
    (emb_rmlp_dir / "model.rmlp").write_bytes(
        encode_rmlp_bytes([RmlpLayer(39, 7, RmlpActivation.NONE, w_emb.T, b7)])
    )
    emb_rmlp_gate = _make_gate_for_dir(emb_rmlp_dir)

    plain_rmlp_dir = tmp_path / "plain_rmlp"
    plain_rmlp_dir.mkdir()
    pj_plain = _base_manifest(action_dim=7, model_file="model.rmlp")
    (plain_rmlp_dir / "policy.json").write_text(json.dumps(pj_plain), encoding="utf-8")
    (plain_rmlp_dir / "model.rmlp").write_bytes(
        encode_rmlp_bytes([RmlpLayer(7, 7, RmlpActivation.NONE, np.eye(7, dtype=np.float32), b7)])
    )
    plain_rmlp_gate = _make_gate_for_dir(plain_rmlp_dir)

    top1_onnx_dir = scaffold_onnx_policy(
        tmp_path / "top1_onnx",
        policy_id="top1_onnx",
        action_dim=7,
        robot="b601dm",
        joint_names=_joint_names(7),
    )
    pj_top1 = json.loads((top1_onnx_dir / "policy.json").read_text(encoding="utf-8"))
    pj_top1["vision"] = {"layout": "top1_box_norm_v1"}
    (top1_onnx_dir / "policy.json").write_text(json.dumps(pj_top1), encoding="utf-8")
    top1_gate = _make_gate_for_dir(top1_onnx_dir)

    def _make_pub() -> EmbeddingPublisher:
        pub = EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=300,
            max_window_span_ms=700,
        )
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        now_ms = time.monotonic() * 1000.0
        for i in range(4):
            pub.publish_frame(frame, captured_at_ms=now_ms - (3 - i) * 50.0, now_ms=now_ms, mode="inprocess")
        return pub

    # --- A. Direct verify_release_gate(pc_live=True) permission matrix ---
    with pytest.raises(PolicyGateError, match="VIDEO_EMBEDDING_PC_LIVE_FORBIDDEN"):
        verify_release_gate(
            load_release_gate(emb_onnx_gate),
            policy_dir=emb_onnx_dir,
            profile_id="b601dm",
            speed_scale=0.3,
            unit_mode="rad",
            action_space="joint_positions",
            fps=10,
            scene_id="default",
            tool_id="default",
            calibration_digest=EMPTY_CALIBRATION_DIGEST,
        )
    with pytest.raises(PolicyGateError, match="VIDEO_EMBEDDING_PC_LIVE_FORBIDDEN"):
        verify_release_gate(
            load_release_gate(emb_rmlp_gate),
            policy_dir=emb_rmlp_dir,
            profile_id="b601dm",
            speed_scale=0.3,
            unit_mode="rad",
            action_space="joint_positions",
            fps=10,
            scene_id="default",
            tool_id="default",
            calibration_digest=EMPTY_CALIBRATION_DIGEST,
        )
    with pytest.raises(PolicyGateError, match="RMLP_PC_LIVE_FORBIDDEN"):
        verify_release_gate(
            load_release_gate(plain_rmlp_gate),
            policy_dir=plain_rmlp_dir,
            profile_id="b601dm",
            speed_scale=0.3,
            unit_mode="rad",
            action_space="joint_positions",
            fps=10,
            scene_id="default",
            tool_id="default",
            calibration_digest=EMPTY_CALIBRATION_DIGEST,
        )
    assert (
        verify_release_gate(
            load_release_gate(top1_gate),
            policy_dir=top1_onnx_dir,
            profile_id="b601dm",
            speed_scale=0.3,
            unit_mode="rad",
            action_space="joint_positions",
            fps=30,
            scene_id="default",
            tool_id="default",
            calibration_digest=EMPTY_CALIBRATION_DIGEST,
        )
        == load_release_gate(top1_gate).policy_sha256
    )

    # --- B. PolicyRunner on real follower ("rebot-dm"): live REJECTED for video_embedding & .rmlp ---
    armd.devplat = True
    orig_req = armd.client.request

    def _req_with_profile(method: str, path: str, **kwargs: Any) -> Any:
        res = orig_req(method, path, **kwargs)
        if path == "/api/v1/observation/schema":
            data = res.json()
            data["profile_id"] = "rebot-b601dm"
            res.json = lambda: data  # noqa: E731
        return res

    monkeypatch.setattr(armd.client, "request", _req_with_profile)
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "rebot-dm"}})

    pol_emb_onnx = parse_policy(f"onnx:{emb_onnx_dir}")
    pol_emb_rmlp = parse_policy(f"rmlp:{emb_rmlp_dir}")
    pol_plain_rmlp = parse_policy(str(plain_rmlp_dir))
    assert isinstance(pol_emb_onnx, OnnxPolicy)
    assert isinstance(pol_emb_rmlp, RmlpPolicy)
    assert isinstance(pol_plain_rmlp, RmlpPolicy)

    for pol, gate, pub, pattern in (
        (pol_emb_onnx, emb_onnx_gate, _make_pub(), "VIDEO_EMBEDDING_PC_LIVE_FORBIDDEN"),
        (pol_emb_rmlp, emb_rmlp_gate, _make_pub(), "VIDEO_EMBEDDING_PC_LIVE_FORBIDDEN.*RMLP_PC_LIVE_FORBIDDEN"),
        (pol_plain_rmlp, plain_rmlp_gate, None, "RMLP_PC_LIVE_FORBIDDEN"),
    ):
        with pytest.raises(PolicyGateError, match=pattern):
            PolicyRunner(
                armd.client,
                pol,
                operator_present=True,
                release_gate=gate,
                embedding_publisher=pub,
                max_steps=2,
                max_seconds=2.0,
            ).run()
        assert armd.acquires == [] and armd.commands == [] and armd.servo_log == []

    pol_top1 = parse_policy(f"onnx:{top1_onnx_dir}")
    with pytest.raises(RunnerError, match="P1"):
        PolicyRunner(armd.client, pol_top1, operator_present=True, max_steps=2, max_seconds=1.0).run()
    res_top1 = PolicyRunner(
        armd.client,
        pol_top1,
        operator_present=True,
        release_gate=top1_gate,
        scene_id="default",
        tool_id="default",
        speed_scale=0.3,
        ramp_seconds=0.1,
        max_steps=2,
        max_seconds=2.0,
    ).run()
    assert res_top1.reason == "max_steps" and res_top1.ok

    # --- C. Shadow mode (dry_run=True) on real follower: video_embedding ONNX & RMLP ALLOWED ---
    armd.acquires.clear()
    armd.commands.clear()
    armd.servo_log.clear()
    for pol in (parse_policy(f"onnx:{emb_onnx_dir}"), parse_policy(f"rmlp:{emb_rmlp_dir}")):
        res_shadow = PolicyRunner(
            armd.client,
            pol,
            dry_run=True,
            embedding_publisher=_make_pub(),
            max_steps=2,
            max_seconds=2.0,
        ).run()
        assert res_shadow.reason == "max_steps" and res_shadow.ok
        assert res_shadow.frames == 0
        assert armd.acquires == [] and armd.commands == [] and armd.servo_log == []

    # --- D. mock & sim followers: video_embedding ONNX & RMLP ALLOWED ---
    for follower_name in ("mock", "sim"):
        monkeypatch.setattr(armd.client, "get_safety_describe", lambda fn=follower_name: {"device": {"follower": fn}})
        for pol in (parse_policy(f"onnx:{emb_onnx_dir}"), parse_policy(f"rmlp:{emb_rmlp_dir}")):
            res_sim = PolicyRunner(
                armd.client,
                pol,
                embedding_publisher=_make_pub(),
                ramp_seconds=0.1,
                max_steps=2,
                max_seconds=2.0,
            ).run()
            assert res_sim.reason == "max_steps" and res_sim.ok
            assert res_sim.follower == follower_name

    # --- E. Stale embedding during PolicyRunner run stops cleanly with embedding_stale ---
    stale_pub = EmbeddingPublisher(
        encoder_path=enc_path,
        preprocess_path=prep_path,
        embedding_dim=8,
        history_len=4,
        max_staleness_ms=300,
        max_window_span_ms=700,
    )
    for i in range(4):
        ts = 10.0 + i * 50.0
        stale_pub.publish_frame(np.zeros((4, 4, 3), dtype=np.uint8), captured_at_ms=ts, now_ms=ts, mode="inprocess")
    res_stale = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{emb_onnx_dir}"),
        dry_run=True,
        embedding_publisher=stale_pub,
        max_steps=2,
        max_seconds=2.0,
    ).run()
    assert res_stale.reason == "embedding_stale"


def test_c5_c6_c7_c9_runner_binding_cli_warmup_and_capture_timestamps(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "mock"}})

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_bytes = _build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4))
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(enc_bytes)
    prep_path = tmp_path / "preprocess.json"
    prep_bytes = json.dumps({"height": 4, "width": 4, "layout": "NCHW"}).encode("utf-8")
    prep_path.write_bytes(prep_bytes)

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    b7 = np.zeros((7,), dtype=np.float32)
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, b7)

    pkg_dir = tmp_path / "cli_emb_pkg"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="cli_emb_pkg",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 250,
            "max_window_span_ms": 600,
            "fps_staleness_budget_ms": 120,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )
    # Place encoder.onnx & preprocess.json inside pkg_dir for CLI auto-discovery (C6)
    (pkg_dir / "encoder.onnx").write_bytes(enc_bytes)
    (pkg_dir / "preprocess.json").write_bytes(prep_bytes)

    # C-R2-3: When fps_staleness_budget_ms is omitted, PolicyRunner clamps to round(2000 / fps) in [50, 500]
    pkg_no_budget = tmp_path / "no_budget_pkg"
    export_onnx_policy_package(
        pkg_no_budget,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="no_budget_pkg",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 400,
            "max_window_span_ms": 700,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )
    pub_default = EmbeddingPublisher(
        encoder_path=enc_path,
        preprocess_path=prep_path,
        embedding_dim=8,
        history_len=4,
        max_staleness_ms=500,
        max_window_span_ms=2000,
    )
    PolicyRunner(armd.client, parse_policy(f"onnx:{pkg_no_budget}"), dry_run=True, embedding_publisher=pub_default)
    assert pub_default.ring_buffer.max_staleness_ms == pytest.approx(200.0)  # min(400, round(2000 / 10))
    pub_fast = EmbeddingPublisher(
        encoder_path=enc_path,
        preprocess_path=prep_path,
        embedding_dim=8,
        history_len=4,
        max_staleness_ms=500,
        max_window_span_ms=2000,
    )
    PolicyRunner(armd.client, parse_policy(f"onnx:{pkg_no_budget}"), fps=60, dry_run=True, embedding_publisher=pub_fast)
    assert pub_fast.ring_buffer.max_staleness_ms == pytest.approx(50.0)  # clamp [50, 500]

    # C5: Looser publisher (500 / 2000) is clamped to stricter manifest + fps_staleness_budget_ms (120 / 600)
    pol = parse_policy(f"onnx:{pkg_dir}")
    looser_pub = EmbeddingPublisher(
        encoder_path=pkg_dir / "encoder.onnx",
        preprocess_path=pkg_dir / "preprocess.json",
        embedding_dim=8,
        history_len=4,
        max_staleness_ms=500,
        max_window_span_ms=2000,
    )
    runner_c5 = PolicyRunner(armd.client, pol, dry_run=True, embedding_publisher=looser_pub, max_steps=1)
    assert looser_pub.ring_buffer.max_staleness_ms == pytest.approx(120.0)
    assert looser_pub.ring_buffer.max_window_span_ms == pytest.approx(600.0)
    assert runner_c5._emb_max_staleness_ms == pytest.approx(120.0)
    assert runner_c5._emb_max_window_span_ms == pytest.approx(600.0)
    # Push with age 180ms (> 120ms clamped, < 500ms initial) is rejected
    now_ms = time.monotonic() * 1000.0
    with pytest.raises(EmbeddingStaleError, match="max_staleness_ms"):
        looser_pub.publish_frame(
            np.zeros((4, 4, 3), dtype=np.uint8), captured_at_ms=now_ms - 180.0, now_ms=now_ms, mode="inprocess"
        )

    # C6: CLI auto-discovers encoder.onnx + preprocess.json in policy_dir and binds EmbeddingPublisher
    captured: dict[str, Any] = {}

    class _FakeRunner:
        def __init__(self, client: Any, policy: Any, camera: Any = None, **kwargs: Any) -> None:
            captured["policy"] = policy
            captured["embedding_publisher"] = kwargs.get("embedding_publisher")
            captured["dry_run"] = kwargs.get("dry_run")

        def handle_signal(self, *_args: Any) -> None:
            return None

        def run(self) -> Any:
            return policy_runner.RunResult(reason="max_steps", steps=1, dry_run=True, fps=10, servo_hz=50.0)

    with monkeypatch.context() as mp:
        mp.setattr(policy_runner, "PolicyRunner", _FakeRunner)
        rc = policy_runner.main(["--armd", armd.url, "--policy", str(pkg_dir), "--dry-run", "--max-steps", "1"])
        assert rc == 0
    cli_pub = captured["embedding_publisher"]
    assert isinstance(cli_pub, EmbeddingPublisher)
    assert cli_pub.ring_buffer.max_staleness_ms == pytest.approx(120.0)
    assert cli_pub.ring_buffer.max_window_span_ms == pytest.approx(600.0)

    # C7: T=4 startup warm-up holds cleanly without calling policy.select until 4 real frames arrive
    @dataclass
    class _FakeCamFrame:
        frame: np.ndarray
        seq: int
        captured_at_ms: float

    class _SteppingCamera:
        def __init__(self) -> None:
            self.seq = 0
            self.calls = 0

        def start(self) -> None:
            return None

        def wait_first(self, _timeout: float) -> None:
            return None

        def latest(self) -> tuple[float, _FakeCamFrame] | None:
            self.calls += 1
            if self.calls % 2 == 1 and self.seq < 20:
                self.seq += 1
                now = time.monotonic()
                return (now, _FakeCamFrame(np.zeros((4, 4, 3), dtype=np.uint8), self.seq, now * 1000.0))
            now = time.monotonic()
            return (now, _FakeCamFrame(np.zeros((4, 4, 3), dtype=np.uint8), max(1, self.seq), now * 1000.0))

        def close(self) -> None:
            return None

    pol_c7 = parse_policy(f"onnx:{pkg_dir}")
    pub_c7 = EmbeddingPublisher(
        encoder_path=pkg_dir / "encoder.onnx",
        preprocess_path=pkg_dir / "preprocess.json",
        embedding_dim=8,
        history_len=4,
        max_staleness_ms=500,
        max_window_span_ms=2000,
    )
    select_ring_lens: list[int] = []
    orig_select = pol_c7.select

    def _spy_select(obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        select_ring_lens.append(len(pub_c7.ring_buffer))
        return orig_select(obs, step, t)

    monkeypatch.setattr(pol_c7, "select", _spy_select)
    res_c7 = PolicyRunner(
        armd.client,
        pol_c7,
        _SteppingCamera(),
        dry_run=True,
        embedding_publisher=pub_c7,
        max_steps=2,
        max_seconds=2.0,
    ).run()
    assert res_c7.reason == "max_steps" and res_c7.ok
    assert select_ring_lens and all(n == 4 for n in select_ring_lens)

    # C9: Camera frame with stale captured_at_ms triggers embedding_stale even when cam_rx is fresh!
    class _StaleCaptureCamera:
        def latest(self) -> tuple[float, _FakeCamFrame]:
            now = time.monotonic()
            return (now, _FakeCamFrame(np.zeros((4, 4, 3), dtype=np.uint8), 1, now * 1000.0 - 450.0))

    res_c9 = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{pkg_dir}"),
        _StaleCaptureCamera(),
        dry_run=True,
        embedding_publisher=EmbeddingPublisher(
            encoder_path=pkg_dir / "encoder.onnx",
            preprocess_path=pkg_dir / "preprocess.json",
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=250,
            max_window_span_ms=600,
        ),
        max_steps=2,
        max_seconds=2.0,
    ).run()
    assert res_c9.reason == "embedding_stale"


def test_m8_device_ts_requires_measured_clock_mapping_and_enforces_uncertainty(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "mock"}})

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(_build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4)))
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_text(json.dumps({"height": 4, "width": 4, "layout": "NCHW"}), encoding="utf-8")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    b7 = np.zeros((7,), dtype=np.float32)
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, b7)

    pkg_dir = tmp_path / "m8_pkg"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="m8_pkg",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 200,
            "max_window_span_ms": 600,
            "fps_staleness_budget_ms": 200,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )

    @dataclass
    class _DeviceTsFrame:
        frame: np.ndarray
        seq: int
        device_ts_ms: float

    # 1. Camera yielding only device_ts_ms (even within 100ms of time.monotonic()*1000) is NOT guessed
    # and does NOT substitute receipt time; publish_frame is skipped and shadow evidence reports unknown.
    class _UnmappedDeviceTsCamera:
        def __init__(self) -> None:
            self.seq = 0

        def latest(self) -> tuple[float, _DeviceTsFrame]:
            self.seq += 1
            now = time.monotonic()
            return (now, _DeviceTsFrame(np.zeros((4, 4, 3), dtype=np.uint8), self.seq, now * 1000.0 - 50.0))

    pub_unmapped = EmbeddingPublisher(
        encoder_path=enc_path,
        preprocess_path=prep_path,
        embedding_dim=8,
        history_len=4,
        max_staleness_ms=200,
        max_window_span_ms=600,
    )
    publish_calls: list[Any] = []
    orig_pub = pub_unmapped.publish_frame

    def _spy_publish(*args: Any, **kwargs: Any) -> Any:
        publish_calls.append((args, kwargs))
        return orig_pub(*args, **kwargs)

    monkeypatch.setattr(pub_unmapped, "publish_frame", _spy_publish)
    ev_path = tmp_path / "shadow_unmapped.json"
    res_unmapped = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{pkg_dir}"),
        _UnmappedDeviceTsCamera(),
        dry_run=True,
        write_shadow_evidence=ev_path,
        embedding_publisher=pub_unmapped,
        max_steps=1,
        max_seconds=2.0,
    ).run()
    assert res_unmapped.reason == "embedding_stale"
    assert publish_calls == []
    ev_data = json.loads(ev_path.read_text(encoding="utf-8"))
    assert ev_data["capture_age_ms"] is None
    assert ev_data["capture_age_known"] is False
    assert ev_data["capture_age_source"] == "unknown"
    assert res_unmapped.capture_age_known is False
    assert res_unmapped.capture_age_source == "unknown"

    # 2. Measured CameraClockMapping maps device_ts_ms accurately, enforces age + uncertainty <= budget,
    # and invalidates on camera clock reset (backwards device_ts_ms).
    ticks = iter([1000.0, 1008.0])  # RTT = 8ms -> unc = max(1.0, 4.0) = 4.0ms, offset = 1004 - 5000 = -3996ms
    measured = policy_runner.measure_camera_clock_mapping(
        lambda: 5000.0,
        ttl_ms=5000.0,
        clock_fn=lambda: next(ticks),
    )
    assert measured.offset_ms == pytest.approx(-3996.0)
    assert measured.uncertainty_ms == pytest.approx(4.0)
    assert measured.expires_at_ms == pytest.approx(6008.0)

    # Fresh mapped frames succeed in shadow run and record measured capture age + uncertainty.
    dev_offset_ms = 50_000.0

    class _MappedCamera:
        def __init__(self, age_ms: float = 20.0) -> None:
            self.seq = 0
            self.age_ms = age_ms
            self.reset_on_seq: int | None = None

        def latest(self) -> tuple[float, _DeviceTsFrame]:
            self.seq += 1
            now_s = time.monotonic()
            dev_ts = (now_s * 1000.0 - self.age_ms) - dev_offset_ms
            if self.reset_on_seq is not None and self.seq >= self.reset_on_seq:
                dev_ts = 10.0  # backwards jump simulating camera reboot / clock reset
            return (now_s, _DeviceTsFrame(np.zeros((4, 4, 3), dtype=np.uint8), self.seq, dev_ts))

    ev_mapped_path = tmp_path / "shadow_mapped.json"
    res_mapped = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{pkg_dir}"),
        _MappedCamera(age_ms=20.0),
        dry_run=True,
        write_shadow_evidence=ev_mapped_path,
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=200,
            max_window_span_ms=600,
        ),
        camera_clock_mapping=policy_runner.CameraClockMapping(offset_ms=dev_offset_ms, uncertainty_ms=10.0),
        max_steps=1,
        max_seconds=2.0,
    ).run()
    assert res_mapped.reason == "max_steps" and res_mapped.ok
    ev_mapped = json.loads(ev_mapped_path.read_text(encoding="utf-8"))
    assert ev_mapped["capture_age_known"] is True
    assert ev_mapped["capture_age_source"] == "measured_clock_mapping"
    assert ev_mapped["clock_uncertainty_ms"] == pytest.approx(10.0)
    assert ev_mapped["capture_age_ms"] >= 30.0

    # age (170ms) <= budget (200ms), but age + uncertainty (170 + 50 = 220ms) > budget (200ms) -> stale!
    res_unc_stale = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{pkg_dir}"),
        _MappedCamera(age_ms=170.0),
        dry_run=True,
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=200,
            max_window_span_ms=600,
        ),
        camera_clock_mapping=policy_runner.CameraClockMapping(offset_ms=dev_offset_ms, uncertainty_ms=50.0),
        max_steps=1,
        max_seconds=2.0,
    ).run()
    assert res_unc_stale.reason == "embedding_stale"

    # Camera clock reset (backwards device_ts_ms) invalidates mapping immediately.
    reset_cam = _MappedCamera(age_ms=15.0)
    reset_cam.reset_on_seq = 2
    res_reset = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{pkg_dir}"),
        reset_cam,
        dry_run=True,
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=200,
            max_window_span_ms=600,
        ),
        camera_clock_mapping=policy_runner.CameraClockMapping(offset_ms=dev_offset_ms, uncertainty_ms=5.0),
        max_steps=1,
        max_seconds=2.0,
    ).run()
    assert res_reset.reason == "embedding_stale"
    assert res_reset.capture_age_known is False
    assert res_reset.capture_age_source == "unknown"


def test_m5_startup_ramp_enforces_embedding_freshness(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "sim"}})

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(_build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4)))
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_text(json.dumps({"height": 4, "width": 4, "layout": "NCHW"}), encoding="utf-8")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    b7 = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)  # 0.2 rad gap -> triggers startup ramp
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, b7)

    pkg_dir = tmp_path / "ramp_emb_pkg"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="ramp_emb_pkg",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 100,
            "max_window_span_ms": 500,
            "fps_staleness_budget_ms": 100,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )

    @dataclass
    class _RampCamFrame:
        frame: np.ndarray
        seq: int
        captured_at_ms: float

    # 1. Camera freezes after filling T=4 warm-up -> ramp stops early with embedding_stale.
    class _FreezeDuringRampCamera:
        def __init__(self) -> None:
            self.seq = 0
            self.frozen_ts: float | None = None

        def latest(self) -> tuple[float, _RampCamFrame]:
            now = time.monotonic()
            if self.seq < 4:
                self.seq += 1
                self.frozen_ts = now * 1000.0
            assert self.frozen_ts is not None
            return (
                self.frozen_ts / 1000.0,
                _RampCamFrame(np.zeros((4, 4, 3), dtype=np.uint8), self.seq, self.frozen_ts),
            )

    armd.servo_log.clear()
    res_frozen = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{pkg_dir}"),
        _FreezeDuringRampCamera(),
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=100,
            max_window_span_ms=500,
        ),
        ramp_seconds=0.8,
        max_steps=5,
        max_seconds=3.0,
    ).run()
    assert res_frozen.reason == "embedding_stale"
    assert res_frozen.duration_s < 0.7

    # 2. Frame expires while sender waits for _send_lock during ramp -> stops with embedding_stale
    # and does NOT emit the stale ramp servo frame.
    armd.servo_log.clear()
    runner_lock_delay = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{pkg_dir}"),
        _FreezeDuringRampCamera(),
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=100,
            max_window_span_ms=500,
        ),
        ramp_seconds=0.8,
        max_steps=5,
        max_seconds=3.0,
    )

    real_send_lock = runner_lock_delay._send_lock

    class _DelayedSenderLockProxy:
        def __init__(self) -> None:
            self._delayed_once = False

        def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
            if not self._delayed_once and threading.current_thread().name == "policy-servo":
                self._delayed_once = True
                time.sleep(0.15)
            return real_send_lock.acquire(blocking, timeout)

        def release(self) -> None:
            real_send_lock.release()

        def __enter__(self) -> _DelayedSenderLockProxy:
            self.acquire()
            return self

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            self.release()

    runner_lock_delay._send_lock = _DelayedSenderLockProxy()  # type: ignore[assignment]
    res_delayed = runner_lock_delay.run()
    assert res_delayed.reason == "embedding_stale"
    assert armd.servo_log == []


def test_r1_m12_combines_capture_and_mapping_uncertainty(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "mock"}})

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(_build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4)))
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_text(json.dumps({"height": 4, "width": 4, "layout": "NCHW"}), encoding="utf-8")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    b7 = np.zeros((7,), dtype=np.float32)
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, b7)

    pkg_dir = tmp_path / "m12_pkg"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="m12_pkg",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 100,
            "max_window_span_ms": 500,
            "fps_staleness_budget_ms": 100,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )

    dev_offset_ms = 25_000.0

    @dataclass
    class _UncFrame:
        frame: np.ndarray
        seq: int
        device_ts_ms: float
        capture_uncertainty_ms: float

    class _UncCamera:
        def __init__(self, age_ms: float, cap_unc_ms: float) -> None:
            self.seq = 0
            self.age_ms = age_ms
            self.cap_unc_ms = cap_unc_ms

        def latest(self) -> tuple[float, _UncFrame]:
            self.seq += 1
            now_s = time.monotonic()
            dev_ts = (now_s * 1000.0 - self.age_ms) - dev_offset_ms
            return (
                now_s,
                _UncFrame(np.zeros((4, 4, 3), dtype=np.uint8), self.seq, dev_ts, self.cap_unc_ms),
            )

    # age=60 + capture_unc=50 + mapping_unc=2 = 112 > 100 -> rejected as embedding_stale
    res_fail = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{pkg_dir}"),
        _UncCamera(age_ms=60.0, cap_unc_ms=50.0),
        dry_run=True,
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=100,
            max_window_span_ms=500,
        ),
        camera_clock_mapping=policy_runner.CameraClockMapping(offset_ms=dev_offset_ms, uncertainty_ms=2.0),
        max_steps=1,
        max_seconds=2.0,
    ).run()
    assert res_fail.reason == "embedding_stale"

    # age=60 + capture_unc=10 + mapping_unc=2 = 72 <= 100 -> passes and reports clock_uncertainty_ms == 12.0
    ev_path = tmp_path / "m12_ev.json"
    res_ok = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{pkg_dir}"),
        _UncCamera(age_ms=60.0, cap_unc_ms=10.0),
        dry_run=True,
        write_shadow_evidence=ev_path,
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=100,
            max_window_span_ms=500,
        ),
        camera_clock_mapping=policy_runner.CameraClockMapping(offset_ms=dev_offset_ms, uncertainty_ms=2.0),
        max_steps=1,
        max_seconds=2.0,
    ).run()
    assert res_ok.reason == "max_steps" and res_ok.ok
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    assert ev["capture_age_known"] is True
    assert ev["capture_age_source"] == "measured_clock_mapping"
    assert ev["clock_uncertainty_ms"] == pytest.approx(12.0)


def test_r1_m13_shadow_cli_camera_clock_mapping_flags_and_probe(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "mock"}})

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_bytes = _build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4))
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(enc_bytes)
    prep_path = tmp_path / "preprocess.json"
    prep_bytes = json.dumps({"height": 4, "width": 4, "layout": "NCHW"}).encode("utf-8")
    prep_path.write_bytes(prep_bytes)

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    b7 = np.zeros((7,), dtype=np.float32)
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, b7)

    pkg_dir = tmp_path / "m13_pkg"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="m13_pkg",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 250,
            "max_window_span_ms": 600,
            "fps_staleness_budget_ms": 250,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )
    (pkg_dir / "encoder.onnx").write_bytes(enc_bytes)
    (pkg_dir / "preprocess.json").write_bytes(prep_bytes)

    dev_offset_ms = 33_000.0

    @dataclass
    class _DevFrame:
        frame: np.ndarray
        seq: int
        device_ts_ms: float

    class _DevCamera:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.seq = 0

        def start(self) -> None:
            return None

        def wait_first(self, _timeout: float) -> None:
            return None

        def latest(self) -> tuple[float, _DevFrame]:
            self.seq += 1
            now_s = time.monotonic()
            dev_ts = (now_s * 1000.0 - 20.0) - dev_offset_ms
            return (now_s, _DevFrame(np.zeros((4, 4, 3), dtype=np.uint8), self.seq, dev_ts))

        def close(self) -> None:
            return None

    import rebot_companion.lerobot_recorder as lr_mod

    monkeypatch.setattr(lr_mod, "CameraStream", _DevCamera)

    # 1) Explicit CLI flags --camera-clock-offset-ms and --camera-clock-uncertainty-ms
    ev_cli = tmp_path / "m13_cli_ev.json"
    with monkeypatch.context() as mp:
        mp.setattr(policy_runner, "ArmdClient", lambda _url: armd.client)
        rc_cli = policy_runner.main(
            [
                "--armd",
                armd.url,
                "--policy",
                str(pkg_dir),
                "--camera",
                "ws://fake",
                "--dry-run",
                "--max-steps",
                "1",
                "--write-shadow-evidence",
                str(ev_cli),
                "--camera-clock-offset-ms",
                str(dev_offset_ms),
                "--camera-clock-uncertainty-ms",
                "3.5",
            ]
        )
    assert rc_cli == 0
    ev1 = json.loads(ev_cli.read_text(encoding="utf-8"))
    assert ev1["capture_age_known"] is True
    assert ev1["capture_age_source"] == "measured_clock_mapping"
    assert ev1["clock_uncertainty_ms"] == pytest.approx(3.5)

    # 2) Generic armd.get_state() / armd.client timestamps are NOT used as camera clock mapping
    ev_armd_ignored = tmp_path / "m13_armd_ignored_ev.json"
    with monkeypatch.context() as mp:
        mp.setattr(
            armd.client,
            "get_state",
            lambda: {"device_ts_ms": time.monotonic() * 1000.0 - dev_offset_ms},
            raising=False,
        )
        mp.setattr(
            armd.client,
            "device_time_ms",
            lambda: time.monotonic() * 1000.0 - dev_offset_ms,
            raising=False,
        )
        mp.setattr(policy_runner, "ArmdClient", lambda _url: armd.client)
        rc_ignored = policy_runner.main(
            [
                "--armd",
                armd.url,
                "--policy",
                str(pkg_dir),
                "--camera",
                "ws://fake",
                "--dry-run",
                "--max-steps",
                "1",
                "--write-shadow-evidence",
                str(ev_armd_ignored),
            ]
        )
    assert rc_ignored == 1
    ev2_ignored = json.loads(ev_armd_ignored.read_text(encoding="utf-8"))
    assert ev2_ignored["capture_age_ms"] is None
    assert ev2_ignored["capture_age_known"] is False
    assert ev2_ignored["capture_age_source"] == "unknown"

    # 2b) Stream-bound camera.sample_device_clock_ms() probe produces a measured CameraClockMapping
    class _StreamProbeCamera(_DevCamera):
        def sample_device_clock_ms(self) -> float:
            return time.monotonic() * 1000.0 - dev_offset_ms

    ev_probe = tmp_path / "m13_probe_ev.json"
    with monkeypatch.context() as mp:
        mp.setattr(lr_mod, "CameraStream", _StreamProbeCamera)
        mp.setattr(policy_runner, "ArmdClient", lambda _url: armd.client)
        rc_probe = policy_runner.main(
            [
                "--armd",
                armd.url,
                "--policy",
                str(pkg_dir),
                "--camera",
                "ws://fake",
                "--dry-run",
                "--max-steps",
                "1",
                "--write-shadow-evidence",
                str(ev_probe),
            ]
        )
    assert rc_probe == 0
    ev2 = json.loads(ev_probe.read_text(encoding="utf-8"))
    assert ev2["capture_age_known"] is True
    assert ev2["capture_age_source"] == "measured_clock_mapping"

    # 3) Unavailable probe passes camera_clock_mapping=None cleanly and reports unknown capture age
    ev_none = tmp_path / "m13_none_ev.json"
    seen_mappings: list[Any] = []
    orig_runner_cls = policy_runner.PolicyRunner

    class _SpyRunner(orig_runner_cls):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen_mappings.append(kwargs.get("camera_clock_mapping"))
            super().__init__(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(policy_runner, "ArmdClient", lambda _url: armd.client)
        mp.setattr(policy_runner, "PolicyRunner", _SpyRunner)
        rc_none = policy_runner.main(
            [
                "--armd",
                armd.url,
                "--policy",
                str(pkg_dir),
                "--camera",
                "ws://fake",
                "--dry-run",
                "--max-steps",
                "1",
                "--write-shadow-evidence",
                str(ev_none),
            ]
        )
    assert rc_none == 1
    assert seen_mappings == [None]
    ev3 = json.loads(ev_none.read_text(encoding="utf-8"))
    assert ev3["capture_age_known"] is False
    assert ev3["capture_age_source"] == "unknown"


def test_r1_m14_ramp_enforces_newest_clip_oldest_capture_staleness(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "sim"}})

    enc_w = np.zeros((3 * 3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    # Build temporal_frames=3 encoder: input shape (1, 3, 3, 4, 4)
    from rebot_companion.onnx_policy import (
        _encode_int,
        _encode_message,
        _encode_string,
        _make_node,
        _make_tensor,
        _make_value_info,
    )

    graph = b"".join(
        [
            _encode_message(1, _make_node("Flatten", ["clip"], ["flat"], "n_flat")),
            _encode_message(1, _make_node("MatMul", ["flat", "W"], ["mm"], "n_mm")),
            _encode_message(1, _make_node("Add", ["mm", "B"], ["embedding"], "n_add")),
            _encode_string(2, "clip_enc"),
            _encode_message(5, _make_tensor("W", enc_w)),
            _encode_message(5, _make_tensor("B", enc_b)),
            _encode_message(11, _make_value_info("clip", 1, [1, 3, 3, 4, 4])),
            _encode_message(12, _make_value_info("embedding", 1, [1, 8])),
        ]
    )
    clip_enc_bytes = (
        _encode_int(1, 8)
        + _encode_string(2, "test")
        + _encode_message(7, graph)
        + _encode_message(8, _encode_string(1, "") + _encode_int(2, 13))
    )
    enc_path = tmp_path / "clip_encoder.onnx"
    enc_path.write_bytes(clip_enc_bytes)
    prep_path = tmp_path / "clip_preprocess.json"
    prep_path.write_text(
        json.dumps({"height": 4, "width": 4, "layout": "NCHW", "temporal_frames": 3}),
        encoding="utf-8",
    )

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((15, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    b7 = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, b7)

    pkg_dir = tmp_path / "m14_pkg"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="m14_pkg",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 1,
            "max_staleness_ms": 100,
            "max_window_span_ms": 500,
            "fps_staleness_budget_ms": 100,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )

    @dataclass
    class _ClipFrame:
        frame: np.ndarray
        seq: int
        captured_at_ms: float

    # Sequence of 3 frames spanning 75ms: seq 1 at t0-75ms, seq 2 at t0-10ms, seq 3 at t0 (then holds seq 3).
    # By t0+35ms, oldest clip frame is 110ms old (> 100ms), while newest is 35ms (< 100ms) and span is 110ms (< 500ms).
    class _ClipFreezeCamera:
        def __init__(self) -> None:
            self.seq = 0
            self.t0_ms: float | None = None
            self.ts_list: list[float] = []

        def latest(self) -> tuple[float, _ClipFrame]:
            now_s = time.monotonic()
            if self.t0_ms is None:
                self.t0_ms = now_s * 1000.0
                self.ts_list = [self.t0_ms - 75.0, self.t0_ms - 10.0, self.t0_ms]
            if self.seq < 3:
                self.seq += 1
            cap_ms = self.ts_list[self.seq - 1]
            return (cap_ms / 1000.0, _ClipFrame(np.zeros((4, 4, 3), dtype=np.uint8), self.seq, cap_ms))

    pub = EmbeddingPublisher(
        encoder_path=enc_path,
        preprocess_path=prep_path,
        embedding_dim=8,
        history_len=1,
        max_staleness_ms=100,
        max_window_span_ms=500,
    )
    cam = _ClipFreezeCamera()
    armd.servo_log.clear()
    runner = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{pkg_dir}"),
        cam,
        embedding_publisher=pub,
        ramp_seconds=0.8,
        max_steps=5,
        max_seconds=3.0,
    )
    res = runner.run()
    assert res.reason == "embedding_stale"
    assert res.steps <= 1
    assert res.frames == len(armd.servo_log)
    # Stopped well before a 0.8s ramp (~160 frames at 200Hz) without relying on tight wall-clock thresholds
    assert res.frames < 40
    assert runner._emb_ramp_target_deadline_ms is not None
    assert cam.ts_list[-1] + 100.0 - runner._emb_ramp_target_deadline_ms == pytest.approx(75.0)


def test_r1_m15_long_ramp_stops_when_step0_target_embedding_expires_despite_fresh_frames(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "sim"}})

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(_build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4)))
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_text(json.dumps({"height": 4, "width": 4, "layout": "NCHW"}), encoding="utf-8")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    b7 = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, b7)

    pkg_dir = tmp_path / "m15_pkg"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="m15_pkg",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 100,
            "max_window_span_ms": 500,
            "fps_staleness_budget_ms": 100,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )

    @dataclass
    class _FreshCamFrame:
        frame: np.ndarray
        seq: int
        captured_at_ms: float

    # Camera continuously emits fresh frames at current monotonic time throughout the ramp.
    class _ContinuousFreshCamera:
        def __init__(self) -> None:
            self.seq = 0

        def latest(self) -> tuple[float, _FreshCamFrame]:
            self.seq += 1
            now_s = time.monotonic()
            return (now_s, _FreshCamFrame(np.zeros((4, 4, 3), dtype=np.uint8), self.seq, now_s * 1000.0))

    armd.servo_log.clear()
    res = PolicyRunner(
        armd.client,
        parse_policy(f"onnx:{pkg_dir}"),
        _ContinuousFreshCamera(),
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=100,
            max_window_span_ms=500,
        ),
        ramp_seconds=0.8,
        max_steps=5,
        max_seconds=3.0,
    ).run()
    assert res.reason == "embedding_stale"
    assert res.steps == 1
    assert res.duration_s < 0.5


def test_r2_m5_step0_embedding_expired_during_inference_emits_zero_io_and_zero_servo_including_zero_gap(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "sim"}})

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(_build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4)))
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_text(json.dumps({"height": 4, "width": 4, "layout": "NCHW"}), encoding="utf-8")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)

    @dataclass
    class _FreshCamFrame:
        frame: np.ndarray
        seq: int
        captured_at_ms: float

    class _ContinuousFreshCamera:
        def __init__(self) -> None:
            self.seq = 0

        def latest(self) -> tuple[float, _FreshCamFrame]:
            self.seq += 1
            now_s = time.monotonic()
            return (now_s, _FreshCamFrame(np.zeros((4, 4, 3), dtype=np.uint8), self.seq, now_s * 1000.0))

    for case_name, bias_offset, expiry_point in (
        ("zero_gap_during_inference", 0.0, "during_inference"),
        ("ramp_startup_during_inference", 0.2, "during_inference"),
        ("zero_gap_post_commit", 0.0, "post_commit"),
        ("zero_gap_pre_io", 0.0, "pre_io"),
        ("zero_gap_pre_servo", 0.0, "pre_servo"),
    ):
        w_emb = np.zeros((39, 7), dtype=np.float32)
        w_emb[:7, :7] = np.eye(7, dtype=np.float32)
        b7 = np.array([bias_offset, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, b7)

        pkg_dir = tmp_path / f"m5_step0_{case_name}"
        export_onnx_policy_package(
            pkg_dir,
            onnx_emb_bytes,
            ds,
            robot="b601dm",
            policy_id=f"m5_step0_{case_name}",
            vision={
                "source": "video_embedding",
                "layout": "embedding_v1",
                "embedding_dim": 8,
                "history_len": 4,
                "max_staleness_ms": 80,
                "max_window_span_ms": 500,
                "fps_staleness_budget_ms": 80,
            },
            encoder_path=enc_path,
            preprocess_path=prep_path,
        )

        pol = parse_policy(f"onnx:{pkg_dir}")
        pol.warmup = False
        orig_run_session = pol._run_session
        infer_calls = 0

        def _run_session_with_io(
            obs: dict[str, np.ndarray],
            state: np.ndarray,
            _orig=orig_run_session,
            _pol=pol,
            _point=expiry_point,
        ) -> Any:
            nonlocal infer_calls
            if infer_calls == 0:
                if _point == "during_inference":
                    time.sleep(0.11)
                if _point != "pre_servo":
                    _pol.last_io_updates = {"vacuum": True}
            infer_calls += 1
            return _orig(obs, state)

        pol._run_session = _run_session_with_io  # type: ignore[method-assign]

        injected = False
        if expiry_point == "post_commit":
            orig_commit_gate_now = pol.commit_gate_now

            def _delay_after_commit(*args: Any, _orig=orig_commit_gate_now, **kwargs: Any):
                nonlocal injected
                decision, gate_now = _orig(*args, **kwargs)
                if not injected and decision.submit:
                    injected = True
                    time.sleep(0.11)
                return decision, gate_now

            pol.commit_gate_now = _delay_after_commit  # type: ignore[method-assign]

        sent_io: list[dict[str, Any]] = []
        armd.servo_log.clear()
        runner = PolicyRunner(
            armd.client,
            pol,
            _ContinuousFreshCamera(),
            embedding_publisher=EmbeddingPublisher(
                encoder_path=enc_path,
                preprocess_path=prep_path,
                embedding_dim=8,
                history_len=4,
                max_staleness_ms=80,
                max_window_span_ms=500,
            ),
            io_sender=lambda u, _io=sent_io: _io.append(dict(u)),
            ramp_seconds=0.5,
            max_steps=5,
            max_seconds=3.0,
        )

        if expiry_point == "pre_io":
            orig_verify = runner._verify_live_control_state

            def _delay_before_io(_orig=orig_verify, _r=runner):
                nonlocal injected
                if not injected and _r._emb_ramp_target_deadline_ms is not None:
                    injected = True
                    time.sleep(0.11)
                return _orig()

            runner._verify_live_control_state = _delay_before_io  # type: ignore[method-assign]
        elif expiry_point == "pre_servo":
            orig_write_log = runner._write_log_step

            def _delay_before_servo(*args: Any, _orig=orig_write_log, **kwargs: Any) -> None:
                nonlocal injected
                if not injected and args and args[0] == 0:
                    injected = True
                    time.sleep(0.11)
                _orig(*args, **kwargs)

            runner._write_log_step = _delay_before_servo  # type: ignore[method-assign]

        res = runner.run()
        assert infer_calls >= 1, case_name
        if expiry_point != "during_inference":
            assert injected is True, case_name
        assert res.reason == "embedding_stale", case_name
        if expiry_point != "pre_servo":
            assert res.steps == 0, case_name
        assert res.frames == 0, case_name
        assert sent_io == [], case_name
        assert armd.servo_log == [], case_name


def test_r1_step0_io_expired_immediately_before_dispatch_emits_zero_io_and_stops(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "sim"}})

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(_build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4)))
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_text(json.dumps({"height": 4, "width": 4, "layout": "NCHW"}), encoding="utf-8")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, np.zeros(7, dtype=np.float32))

    pkg_dir = tmp_path / "m1_pre_io_expiry"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="m1_pre_io_expiry",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 80,
            "max_window_span_ms": 500,
            "fps_staleness_budget_ms": 80,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )

    @dataclass
    class _FreshCamFrame:
        frame: np.ndarray
        seq: int
        captured_at_ms: float

    class _ContinuousFreshCamera:
        def __init__(self) -> None:
            self.seq = 0

        def latest(self) -> tuple[float, _FreshCamFrame]:
            self.seq += 1
            now_s = time.monotonic()
            return (now_s, _FreshCamFrame(np.zeros((4, 4, 3), dtype=np.uint8), self.seq, now_s * 1000.0))

    pol = parse_policy(f"onnx:{pkg_dir}")
    pol.warmup = False
    orig_run_session = pol._run_session
    infer_calls = 0

    def _fast_run_session_with_io(obs: dict[str, np.ndarray], state: np.ndarray) -> Any:
        nonlocal infer_calls
        infer_calls += 1
        pol.last_io_updates = {"vacuum": True}
        return orig_run_session(obs, state)

    pol._run_session = _fast_run_session_with_io  # type: ignore[method-assign]

    sent_io: list[dict[str, Any]] = []
    armd.servo_log.clear()
    runner = PolicyRunner(
        armd.client,
        pol,
        _ContinuousFreshCamera(),
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=80,
            max_window_span_ms=500,
        ),
        io_sender=lambda u: sent_io.append(dict(u)),
        ramp_seconds=0.5,
        max_steps=5,
        max_seconds=3.0,
    )

    orig_verify = runner._verify_live_control_state
    delayed_before_io = False

    def _delay_right_before_io():
        nonlocal delayed_before_io
        # Delay once step-0 deadline is committed (after the first check) and right before IO dispatch.
        if not delayed_before_io and runner._emb_ramp_target_deadline_ms is not None:
            delayed_before_io = True
            time.sleep(0.11)
        return orig_verify()

    runner._verify_live_control_state = _delay_right_before_io  # type: ignore[method-assign]
    res = runner.run()
    assert infer_calls >= 1
    assert delayed_before_io is True
    assert res.reason == "embedding_stale"
    assert sent_io == []
    assert armd.servo_log == []
    assert res.frames == 0


def test_r1_zero_gap_start_expired_before_first_servo_send_emits_zero_servo_and_stops(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "sim"}})

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(_build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4)))
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_text(json.dumps({"height": 4, "width": 4, "layout": "NCHW"}), encoding="utf-8")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    # Zero bias -> first_target == here -> worst_gap <= 1e-6 (zero-gap start, ramping=False).
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, np.zeros(7, dtype=np.float32))

    pkg_dir = tmp_path / "m2_zero_gap_pre_servo"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="m2_zero_gap_pre_servo",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 80,
            "max_window_span_ms": 500,
            "fps_staleness_budget_ms": 80,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )

    @dataclass
    class _FreshCamFrame:
        frame: np.ndarray
        seq: int
        captured_at_ms: float

    class _ContinuousFreshCamera:
        def __init__(self) -> None:
            self.seq = 0

        def latest(self) -> tuple[float, _FreshCamFrame]:
            self.seq += 1
            now_s = time.monotonic()
            return (now_s, _FreshCamFrame(np.zeros((4, 4, 3), dtype=np.uint8), self.seq, now_s * 1000.0))

    pol = parse_policy(f"onnx:{pkg_dir}")
    pol.warmup = False
    orig_run_session = pol._run_session
    infer_calls = 0

    def _spy_run_session(obs: dict[str, np.ndarray], state: np.ndarray) -> Any:
        nonlocal infer_calls
        infer_calls += 1
        return orig_run_session(obs, state)

    pol._run_session = _spy_run_session  # type: ignore[method-assign]

    armd.servo_log.clear()
    runner = PolicyRunner(
        armd.client,
        pol,
        _ContinuousFreshCamera(),
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=80,
            max_window_span_ms=500,
        ),
        ramp_seconds=0.5,
        max_steps=5,
        max_seconds=3.0,
    )

    orig_write_log = runner._write_log_step
    delayed_before_servo = False

    def _delay_in_step0_log(*args: Any, **kwargs: Any) -> None:
        nonlocal delayed_before_servo
        if not delayed_before_servo and args and args[0] == 0:
            delayed_before_servo = True
            time.sleep(0.11)
        orig_write_log(*args, **kwargs)

    runner._write_log_step = _delay_in_step0_log  # type: ignore[method-assign]
    res = runner.run()
    assert infer_calls >= 1
    assert delayed_before_servo is True
    assert res.reason == "embedding_stale"
    assert res.frames == 0
    assert armd.servo_log == []


def test_r1_unknown_capture_time_source_frame_rejected_as_embedding_stale(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "sim"}})

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(_build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4)))
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_text(json.dumps({"height": 4, "width": 4, "layout": "NCHW"}), encoding="utf-8")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, np.zeros(7, dtype=np.float32))

    pkg_dir = tmp_path / "m3_unknown_pts_source"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="m3_unknown_pts_source",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 200,
            "max_window_span_ms": 600,
            "fps_staleness_budget_ms": 200,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )

    @dataclass
    class _UnknownSourceFrame:
        frame: np.ndarray
        seq: int
        device_ts_ms: int | None
        capture_time_source: str = "unknown"

    class _UnknownSourceCamera:
        def __init__(self, *, include_numeric_ts: bool) -> None:
            self.seq = 0
            self._include_numeric_ts = include_numeric_ts

        def latest(self) -> tuple[float, _UnknownSourceFrame]:
            self.seq += 1
            now_s = time.monotonic()
            dev_ts = int(now_s * 1000.0) if self._include_numeric_ts else None
            return (
                now_s,
                _UnknownSourceFrame(
                    np.zeros((4, 4, 3), dtype=np.uint8),
                    self.seq,
                    dev_ts,
                    capture_time_source="unknown",
                ),
            )

    from rebot_companion.policy_runner import CameraClockMapping

    mapping = CameraClockMapping(offset_ms=0.0, uncertainty_ms=1.0, source="measured")

    # Both device_ts_ms=None and a spoofed numeric device_ts_ms with capture_time_source="unknown" must be rejected.
    for include_numeric_ts in (False, True):
        pol = parse_policy(f"onnx:{pkg_dir}")
        pol.warmup = False
        res = PolicyRunner(
            armd.client,
            pol,
            _UnknownSourceCamera(include_numeric_ts=include_numeric_ts),
            embedding_publisher=EmbeddingPublisher(
                encoder_path=enc_path,
                preprocess_path=prep_path,
                embedding_dim=8,
                history_len=4,
                max_staleness_ms=200,
                max_window_span_ms=600,
            ),
            camera_clock_mapping=mapping,
            connect_timeout=0.15,
            max_steps=3,
            max_seconds=2.0,
        ).run()
        assert res.reason == "embedding_stale", f"include_numeric_ts={include_numeric_ts}"
        assert res.steps == 0
        assert res.frames == 0
        assert res.frames_unknown_provenance >= 1


def _make_step0_boundary_runner(tmp_path: Path, *, max_staleness_ms: float = 100.0):
    """Build a minimal deterministic video_embedding PolicyRunner with a populated ring buffer at t=1000ms."""
    from unittest.mock import MagicMock

    from rebot_companion.policy_runner import _Segment

    tmp_path.mkdir(parents=True, exist_ok=True)

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(_build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4)))
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_text(json.dumps({"height": 4, "width": 4, "layout": "NCHW"}), encoding="utf-8")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=10)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, np.zeros(7, dtype=np.float32))
    pkg_dir = tmp_path / "boundary_pkg"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="boundary_pkg",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": int(max_staleness_ms),
            "max_window_span_ms": 500,
            "fps_staleness_budget_ms": int(max_staleness_ms),
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )
    pol = parse_policy(f"onnx:{pkg_dir}")
    pub = EmbeddingPublisher(
        encoder_path=enc_path,
        preprocess_path=prep_path,
        embedding_dim=8,
        history_len=4,
        max_staleness_ms=max_staleness_ms,
        max_window_span_ms=500.0,
    )
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    for _ in range(4):
        pub.publish_frame(img, captured_at_ms=1000.0, now_ms=1000.0, mode="inprocess")

    class _DummyCam:
        def latest(self):
            return None

    sent_io: list[dict[str, Any]] = []
    runner = PolicyRunner(
        MagicMock(),
        pol,
        _DummyCam(),
        embedding_publisher=pub,
        io_sender=lambda u: sent_io.append(dict(u)),
        max_steps=5,
        max_seconds=4.0,
    )
    runner._emb_max_staleness_ms = max_staleness_ms
    runner._emb_max_window_span_ms = 500.0
    runner.limits = [(-3.0, 3.0)] * 7
    runner.max_velocities = [2.0] * 7
    runner.lead_cap = 0.2
    runner.result.lead_clips_per_joint = [0] * 7
    zeros = np.zeros(7, dtype=np.float64)
    runner._segment = _Segment(zeros.copy(), zeros.copy(), 1.0, 0.0)
    runner._last_sent = zeros.copy()
    runner._last_target_t = 1.0
    runner._ramp_done.set()
    runner._target_from_step0 = True
    runner._emb_ramp_target_deadline_ms = 1000.0 + max_staleness_ms
    runner._deadline = 5.0
    return runner, pub, sent_io


def test_r2_step0_io_expiry_inside_assembly_emits_zero_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    import rebot_companion.policy_runner as pr_mod

    runner, pub, sent_io = _make_step0_boundary_runner(tmp_path, max_staleness_ms=100.0)
    clock_s = [1.05]  # 1050 ms <= 1100 ms deadline before assembly
    monkeypatch.setattr(pr_mod.time, "monotonic", lambda: clock_s[0])

    orig_assemble = pub.ring_buffer.assemble
    assembled = 0

    def _advancing_assemble(*args: Any, **kwargs: Any):
        nonlocal assembled
        assembled += 1
        res = orig_assemble(*args, **kwargs)
        clock_s[0] = 1.20  # 1200 ms > 1100 ms deadline INSIDE assembly
        return res

    monkeypatch.setattr(pub.ring_buffer, "assemble", _advancing_assemble)
    runner._send_io_update({"vacuum": True}, embedding_deadline_ms=1100.0)

    assert assembled == 1
    assert sent_io == []
    assert runner.result.reason == "embedding_stale"
    assert runner._stop.is_set()


def test_r2_zero_gap_servo_expiry_inside_assembly_emits_zero_servo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    import rebot_companion.policy_runner as pr_mod
    from rebot.client import ArmStatus

    runner, pub, _ = _make_step0_boundary_runner(tmp_path, max_staleness_ms=100.0)
    clock_s = [1.05]  # 1050 ms <= 1100 ms deadline before assembly
    monkeypatch.setattr(pr_mod.time, "monotonic", lambda: clock_s[0])

    obs = ArmStatus(
        timestamp=1.0,
        positions=[0.0] * 7,
        commanded_positions=[0.0] * 7,
        velocities=[0.0] * 7,
        torques=[0.0] * 7,
        temperatures=[25.0] * 7,
        safety_state="Armed",
        is_torqued=True,
        epoch_id=1,
    )
    servo_calls: list[list[float]] = []

    class _FakeSession:
        has_lease = True
        lease_lost = None

        def latest_observation_timed(self):
            return (clock_s[0], obs)

        def servo(self, frame: list[float]) -> None:
            servo_calls.append(list(frame))
            runner._stop.set()  # stop after one frame if the bug allows a send

    runner.session = _FakeSession()  # type: ignore[assignment]
    orig_assemble = pub.ring_buffer.assemble
    assembled = 0

    def _advancing_assemble(*args: Any, **kwargs: Any):
        nonlocal assembled
        assembled += 1
        res = orig_assemble(*args, **kwargs)
        clock_s[0] = 1.20  # 1200 ms > 1100 ms deadline INSIDE assembly
        return res

    monkeypatch.setattr(pub.ring_buffer, "assemble", _advancing_assemble)
    runner._send_loop()

    assert assembled == 1
    assert servo_calls == []
    assert runner.result.frames == 0
    assert runner.result.reason == "embedding_stale"


def test_r2_step0_expiry_after_write_counts_write_without_false_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    import rebot_companion.policy_runner as pr_mod
    from rebot.client import ArmStatus

    # 1. IO boundary: clock expires only AFTER io_sender writes -> IO counted, no false stop.
    runner_io, _, sent_io = _make_step0_boundary_runner(tmp_path / "io_ok", max_staleness_ms=100.0)
    clock_io = [1.05]
    monkeypatch.setattr(pr_mod.time, "monotonic", lambda: clock_io[0])

    def _io_write_then_advance(u: dict[str, Any]) -> None:
        sent_io.append(dict(u))
        clock_io[0] = 1.20  # past 1100 ms deadline AFTER write

    runner_io.io_sender = _io_write_then_advance
    runner_io._send_io_update({"vacuum": True}, embedding_deadline_ms=1100.0)
    assert sent_io == [{"vacuum": True}]
    assert not runner_io._stop.is_set()
    assert runner_io.result.reason == ""

    # 2. Zero-gap servo boundary: clock expires only AFTER session.servo writes -> frame counted, no false stop.
    runner_sv, _, _ = _make_step0_boundary_runner(tmp_path / "sv_ok", max_staleness_ms=100.0)
    clock_sv = [1.05]
    monkeypatch.setattr(pr_mod.time, "monotonic", lambda: clock_sv[0])
    obs = ArmStatus(
        timestamp=1.0,
        positions=[0.0] * 7,
        commanded_positions=[0.0] * 7,
        velocities=[0.0] * 7,
        torques=[0.0] * 7,
        temperatures=[25.0] * 7,
        safety_state="Armed",
        is_torqued=True,
        epoch_id=1,
    )
    servo_calls: list[list[float]] = []

    class _FakeSessionOk:
        has_lease = True
        lease_lost = None

        def latest_observation_timed(self):
            return (clock_sv[0], obs)

        def servo(self, frame: list[float]) -> None:
            servo_calls.append(list(frame))
            clock_sv[0] = 1.20  # past 1100 ms deadline AFTER write
            runner_sv._deadline = 1.20  # end stream normally on next check

    runner_sv.session = _FakeSessionOk()  # type: ignore[assignment]
    runner_sv._send_loop()
    assert len(servo_calls) == 1
    assert runner_sv.result.frames == 1
    assert runner_sv.result.reason == "max_seconds"


def test_r2_unknown_provenance_frame_discarded_nonfatally_and_counted(
    armd, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("onnxruntime")
    from rebot_companion.policy_runner import CameraClockMapping

    monkeypatch.setattr(armd.client, "get_safety_describe", lambda: {"device": {"follower": "sim"}})

    enc_w = np.zeros((3 * 4 * 4, 8), dtype=np.float32)
    enc_b = np.ones((8,), dtype=np.float32)
    enc_path = tmp_path / "encoder.onnx"
    enc_path.write_bytes(_build_flatten_linear_encoder_onnx(enc_w, enc_b, chw=(3, 4, 4)))
    prep_path = tmp_path / "preprocess.json"
    prep_path.write_text(json.dumps({"height": 4, "width": 4, "layout": "NCHW"}), encoding="utf-8")

    ds = _write_lerobot_dataset(tmp_path / "ds", dof=7, fps=20)
    w_emb = np.zeros((39, 7), dtype=np.float32)
    w_emb[:7, :7] = np.eye(7, dtype=np.float32)
    onnx_emb_bytes = build_linear_onnx_bytes("observation.state", "action", w_emb, np.zeros(7, dtype=np.float32))
    pkg_dir = tmp_path / "m3_nonfatal_unknown"
    export_onnx_policy_package(
        pkg_dir,
        onnx_emb_bytes,
        ds,
        robot="b601dm",
        policy_id="m3_nonfatal_unknown",
        vision={
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 8,
            "history_len": 4,
            "max_staleness_ms": 150,
            "max_window_span_ms": 600,
            "fps_staleness_budget_ms": 150,
        },
        encoder_path=enc_path,
        preprocess_path=prep_path,
    )

    @dataclass
    class _ProvenanceFrame:
        frame: np.ndarray
        seq: int
        device_ts_ms: int | None
        capture_time_source: str

    mapping = CameraClockMapping(offset_ms=0.0, uncertainty_ms=1.0, source="measured")

    # 1. One unknown-provenance frame among valid frames -> discarded (not published), run continues & counted.
    class _OneUnknownCamera:
        def __init__(self) -> None:
            self.seq = 0

        def latest(self) -> tuple[float, _ProvenanceFrame]:
            self.seq += 1
            now_s = time.monotonic()
            if self.seq == 5:
                return (
                    now_s,
                    _ProvenanceFrame(
                        np.zeros((4, 4, 3), dtype=np.uint8),
                        self.seq,
                        int(now_s * 1000.0),
                        "unknown",
                    ),
                )
            return (
                now_s,
                _ProvenanceFrame(
                    np.zeros((4, 4, 3), dtype=np.uint8),
                    self.seq,
                    int(now_s * 1000.0),
                    "source_au",
                ),
            )

    pub1 = EmbeddingPublisher(
        encoder_path=enc_path,
        preprocess_path=prep_path,
        embedding_dim=8,
        history_len=4,
        max_staleness_ms=150,
        max_window_span_ms=600,
    )
    published_seqs: list[int] = []
    orig_pub1 = pub1.publish_frame

    def _spy_pub1(frame: Any, *args: Any, **kwargs: Any):
        published_seqs.append(int(getattr(frame, "seq", -1)))
        return orig_pub1(frame, *args, **kwargs)

    monkeypatch.setattr(pub1, "publish_frame", _spy_pub1)
    pol1 = parse_policy(f"onnx:{pkg_dir}")
    pol1.warmup = False
    res1 = PolicyRunner(
        armd.client,
        pol1,
        _OneUnknownCamera(),
        embedding_publisher=pub1,
        camera_clock_mapping=mapping,
        fps=20,
        max_steps=4,
        max_seconds=2.0,
    ).run()
    assert res1.ok and res1.reason == "max_steps", res1
    assert res1.frames_unknown_provenance == 1
    assert 5 not in published_seqs

    # 2. Only unknown-provenance frames after warmup -> continues while valid window is fresh,
    #    then stops with embedding_stale once the freshness budget expires.
    class _UnknownAfterWarmupCamera:
        def __init__(self) -> None:
            self.seq = 0

        def latest(self) -> tuple[float, _ProvenanceFrame]:
            self.seq += 1
            now_s = time.monotonic()
            if self.seq <= 4:
                return (
                    now_s,
                    _ProvenanceFrame(
                        np.zeros((4, 4, 3), dtype=np.uint8),
                        self.seq,
                        int(now_s * 1000.0),
                        "source_au",
                    ),
                )
            return (
                now_s,
                _ProvenanceFrame(
                    np.zeros((4, 4, 3), dtype=np.uint8),
                    self.seq,
                    None,
                    "unknown",
                ),
            )

    pol2 = parse_policy(f"onnx:{pkg_dir}")
    pol2.warmup = False
    res2 = PolicyRunner(
        armd.client,
        pol2,
        _UnknownAfterWarmupCamera(),
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=150,
            max_window_span_ms=600,
        ),
        camera_clock_mapping=mapping,
        fps=20,
        max_steps=20,
        max_seconds=2.0,
    ).run()
    assert res2.reason == "embedding_stale", res2
    assert res2.frames_unknown_provenance >= 1
    assert res2.steps >= 1

    # 3. Only unknown-provenance frames from startup -> stops with embedding_stale after warmup budget.
    class _OnlyUnknownCamera:
        def __init__(self) -> None:
            self.seq = 0

        def latest(self) -> tuple[float, _ProvenanceFrame]:
            self.seq += 1
            now_s = time.monotonic()
            return (
                now_s,
                _ProvenanceFrame(
                    np.zeros((4, 4, 3), dtype=np.uint8),
                    self.seq,
                    None,
                    "unknown",
                ),
            )

    pol3 = parse_policy(f"onnx:{pkg_dir}")
    pol3.warmup = False
    res3 = PolicyRunner(
        armd.client,
        pol3,
        _OnlyUnknownCamera(),
        embedding_publisher=EmbeddingPublisher(
            encoder_path=enc_path,
            preprocess_path=prep_path,
            embedding_dim=8,
            history_len=4,
            max_staleness_ms=150,
            max_window_span_ms=600,
        ),
        camera_clock_mapping=mapping,
        connect_timeout=0.15,
        fps=20,
        max_steps=5,
        max_seconds=2.0,
    ).run()
    assert res3.reason == "embedding_stale", res3
    assert res3.steps == 0
    assert res3.frames == 0
    assert res3.frames_unknown_provenance >= 1
