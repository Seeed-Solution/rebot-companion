"""Tests for policy.json action chunking aligned to the armd contract."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_companion.onnx_policy import (
    MAX_CHUNK_SIZE,
    MAX_OPEN_LOOP_HORIZON_MS,
    MAX_TEMPORAL_ENSEMBLE_K,
    ONNX_POLICY_FORMAT,
    OnnxPolicyManifest,
    _encode_bytes,
    _encode_int,
    _encode_message,
    _encode_string,
    _make_node,
    _make_tensor,
    _make_value_info,
    build_linear_onnx_bytes,
    load_onnx_manifest,
    scaffold_onnx_policy,
    validate_action_output_shape,
    validate_chunking_horizon,
    validate_chunking_spec,
    validate_policy_dir,
)
from rebot_companion.policy_export import export_onnx_policy_package
from rebot_companion.policy_export import main as export_main
from rebot_companion.policy_runner import (
    ChunkEmbeddingLiveContext,
    ChunkEmbeddingProvenance,
    ChunkFreshnessLimits,
    ChunkRunContext,
    ChunkSource,
    CommitGateParams,
    DetectorTargetIdentity,
    OnnxPolicy,
    PolicyRunner,
    RmlpPolicy,
    RunnerError,
    max_cached_chunk_source_age_ms,
    max_policy_input_age_ms,
)
from rebot_companion.rmlp_export import RmlpActivation, RmlpLayer, encode_rmlp_bytes


def _joint_names(n: int = 7) -> list[str]:
    return [f"joint_{i + 1}" for i in range(n)]


def _base_manifest(
    *,
    action_dim: int = 7,
    robot: str = "b601dm",
    fps: int | float | None = 30,
    include_fps: bool = True,
    action_shape: list[int] | None = None,
    chunking: Any = None,
    include_chunking: bool = False,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "format": ONNX_POLICY_FORMAT,
        "name": "chunk_test",
        "robot": robot,
        "action_dim": action_dim,
        "unit_mode": "rad",
        "action_space": "joint_positions",
        "joint_names": _joint_names(action_dim),
        "model_file": "model.onnx",
        "inputs": {
            "state": {
                "name": "observation.state",
                "shape": [1, action_dim],
                "dtype": "float32",
            }
        },
        "outputs": {
            "action": {
                "name": "action",
                "shape": action_shape if action_shape is not None else [1, action_dim],
                "dtype": "float32",
            }
        },
        "normalization": {},
    }
    if include_fps and fps is not None:
        d["fps"] = fps
    if include_chunking or chunking is not None:
        d["chunking"] = chunking
    return d


def _build_reshaped_chunk_onnx_bytes(
    input_name: str,
    output_name: str,
    weight: np.ndarray,
    bias: np.ndarray,
    target_shape: list[int],
) -> bytes:
    """Build a pure-protobuf ONNX model reshaping MatMul(x, W) + B to ``target_shape`` (e.g. [1, K, D] or [K, D])."""
    w = np.asarray(weight, dtype=np.float32)
    b = np.asarray(bias, dtype=np.float32)
    in_dim, _ = w.shape
    shape_arr = np.array(target_shape, dtype=np.int64)
    t_shape = (
        _encode_int(1, len(target_shape))
        + _encode_int(2, 7)  # INT64
        + _encode_string(8, "TargetShape")
        + _encode_bytes(9, shape_arr.tobytes())
    )
    t_w = _make_tensor("W_weight", w)
    t_b = _make_tensor("B_bias", b)

    n_mm = _make_node("MatMul", [input_name, "W_weight"], ["mm_out"], "n_mm")
    n_add = _make_node("Add", ["mm_out", "B_bias"], ["flat_out"], "n_add")
    n_reshape = _make_node("Reshape", ["flat_out", "TargetShape"], [output_name], "n_reshape")

    vi_in = _make_value_info(input_name, 1, [1, in_dim])
    vi_out = _make_value_info(output_name, 1, target_shape)

    graph = b"".join(
        [
            _encode_message(1, n_mm),
            _encode_message(1, n_add),
            _encode_message(1, n_reshape),
            _encode_string(2, "chunk_reshaped_policy_graph"),
            _encode_message(5, t_w),
            _encode_message(5, t_b),
            _encode_message(5, t_shape),
            _encode_message(11, vi_in),
            _encode_message(12, vi_out),
        ]
    )
    opset = _encode_string(1, "") + _encode_int(2, 13)
    return (
        _encode_int(1, 8)
        + _encode_string(2, "rebot-companion")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )


def _write_dataset(root: Path, *, dof: int = 7, fps: int = 20) -> Path:
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    names = _joint_names(dof)
    info = {
        "codebase_version": "v3.0",
        "fps": fps,
        "unit_mode": "rad",
        "profile_id": "b601dm" if dof == 7 else "so-arm101",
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


def _make_chunk_array(values: list[float], dim: int) -> np.ndarray:
    """Build flattened (1, len(values) * dim) float32 chunk where step i has all joints == values[i]."""
    rows = [np.full((dim,), v, dtype=np.float32) for v in values]
    return np.concatenate(rows, axis=0).reshape(1, -1)


def _write_chunk_onnx_policy(
    pol_dir: Path,
    *,
    chunk_size: int = 4,
    replan_every: int = 2,
    temporal_ensemble_k: float | None = None,
    fps: int | None = 20,
    action_dim: int = 7,
    joint_names: list[str] | None = None,
    action_shape: list[int] | None = None,
    normalization: dict[str, list[float]] | None = None,
) -> Path:
    pol_dir.mkdir(parents=True, exist_ok=True)
    chunking: dict[str, Any] = {"chunk_size": chunk_size, "replan_every": replan_every}
    if temporal_ensemble_k is not None:
        chunking["temporal_ensemble_k"] = temporal_ensemble_k
    shape = action_shape or [1, chunk_size * action_dim]
    manifest = _base_manifest(
        action_dim=action_dim,
        fps=fps,
        include_fps=fps is not None,
        action_shape=shape,
        chunking=chunking,
    )
    if joint_names is not None:
        manifest["joint_names"] = list(joint_names)
    if normalization is not None:
        manifest["normalization"] = normalization
    (pol_dir / "policy.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    w = np.zeros((action_dim, chunk_size * action_dim), dtype=np.float32)
    b = np.zeros((chunk_size * action_dim,), dtype=np.float32)
    (pol_dir / "model.onnx").write_bytes(build_linear_onnx_bytes("observation.state", "action", w, b))
    return pol_dir


class _CountingChunkSession:
    """Fake onnxruntime session returning predetermined flattened chunks in order."""

    def __init__(self, chunks: list[np.ndarray], *, delay_on_call: dict[int, float] | None = None) -> None:
        self.chunks = list(chunks)
        self.calls = 0
        self.delay_on_call = delay_on_call or {}

    def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        idx = self.calls
        self.calls += 1
        delay = self.delay_on_call.get(idx, 0.0)
        if delay > 0.0:
            time.sleep(delay)
        return [self.chunks[min(idx, len(self.chunks) - 1)].copy()]


# ---------------------------------------------------------------------------
# 1. Manifest parsing, limits, k bound, horizon cap, flattened shape only
# ---------------------------------------------------------------------------


def test_chunking_manifest_parsing_valid_and_defaults(tmp_path: Path):
    m_none = OnnxPolicyManifest.from_dict(_base_manifest())
    assert m_none.chunking is None
    assert m_none.chunk_size == 1
    assert m_none.replan_every == 1
    assert m_none.temporal_ensemble_k is None
    assert m_none.expected_output_dim == 7
    assert "chunking" not in m_none.to_dict()

    m_null = OnnxPolicyManifest.from_dict(_base_manifest(chunking=None, include_chunking=True))
    assert m_null.chunking is None
    assert "chunking" not in m_null.to_dict()

    m_empty = OnnxPolicyManifest.from_dict(_base_manifest(chunking={}))
    assert m_empty.chunking == {"chunk_size": 1, "replan_every": 1}

    # replan_every defaults to chunk_size when omitted
    m_default_replan = OnnxPolicyManifest.from_dict(
        _base_manifest(fps=20, action_shape=[1, 28], chunking={"chunk_size": 4})
    )
    assert m_default_replan.chunk_size == 4
    assert m_default_replan.replan_every == 4
    assert m_default_replan.temporal_ensemble_k is None
    assert m_default_replan.expected_output_dim == 28

    # Boundary values: chunk_size=128, replan_every=1, temporal_ensemble_k in {0.0, 0.01, 100.0}
    for ok_k in (0, 0.0, 0.01, MAX_TEMPORAL_ENSEMBLE_K):
        m_ok = OnnxPolicyManifest.from_dict(
            _base_manifest(
                fps=20,
                action_shape=[1, MAX_CHUNK_SIZE * 7],
                chunking={"chunk_size": MAX_CHUNK_SIZE, "replan_every": 1, "temporal_ensemble_k": ok_k},
            )
        )
        assert m_ok.chunk_size == MAX_CHUNK_SIZE
        assert m_ok.replan_every == 1
        assert m_ok.temporal_ensemble_k == pytest.approx(float(ok_k))

    # Flattened [K*D] and [1, K*D] output shapes are accepted
    for shape in ([28], [1, 28]):
        m = OnnxPolicyManifest.from_dict(
            _base_manifest(
                fps=20,
                action_shape=shape,
                chunking={"chunk_size": 4, "replan_every": 2, "temporal_ensemble_k": 0.01},
            )
        )
        assert m.chunk_size == 4
        assert m.replan_every == 2

    # Save + reload preserves chunking section
    saved = m.save(tmp_path / "policy.json")
    reloaded = load_onnx_manifest(saved)
    assert reloaded.chunking == {"chunk_size": 4, "replan_every": 2, "temporal_ensemble_k": 0.01}


@pytest.mark.parametrize(
    ("bad_chunking", "expected_field"),
    [
        ("invalid", "chunking"),
        ([4], "chunking"),
        (4, "chunking"),
        ({"chunk_size": 0}, "chunking.chunk_size"),
        ({"chunk_size": -2}, "chunking.chunk_size"),
        ({"chunk_size": MAX_CHUNK_SIZE + 1}, "chunking.chunk_size"),
        ({"chunk_size": True}, "chunking.chunk_size"),
        ({"chunk_size": 4.5}, "chunking.chunk_size"),
        ({"chunk_size": "4"}, "chunking.chunk_size"),
        ({"chunk_size": 4, "replan_every": 0}, "chunking.replan_every"),
        ({"chunk_size": 4, "replan_every": 5}, "chunking.replan_every"),
        ({"chunk_size": 4, "replan_every": True}, "chunking.replan_every"),
        ({"chunk_size": 4, "replan_every": 2.5}, "chunking.replan_every"),
        ({"chunk_size": 4, "temporal_ensemble_k": -0.1}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": 100.001}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": 1.0e300}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": float("nan")}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": float("inf")}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": float("-inf")}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": True}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": "0.1"}, "chunking.temporal_ensemble_k"),
    ],
)
def test_chunking_manifest_rejects_invalid_specs_naming_field(bad_chunking: Any, expected_field: str):
    with pytest.raises(ValueError, match=expected_field):
        validate_chunking_spec(bad_chunking, action_dim=7)

    with pytest.raises(ValueError, match=expected_field):
        OnnxPolicyManifest.from_dict(_base_manifest(fps=20, action_shape=[1, 28], chunking=bad_chunking))


def test_chunking_manifest_rejects_unflattened_and_mismatched_shapes():
    # Unflattened [K, D] and [1, K, D] are rejected with instructions to export [1, 28]
    for unflat in ([4, 7], [1, 4, 7]):
        with pytest.raises(ValueError, match=r"\[1, 28\]") as exc_info:
            validate_action_output_shape(unflat, action_dim=7, chunk_size=4)
        assert "outputs.action.shape" in str(exc_info.value)

        with pytest.raises(ValueError, match=r"\[1, 28\]"):
            OnnxPolicyManifest.from_dict(
                _base_manifest(fps=20, action_shape=unflat, chunking={"chunk_size": 4, "replan_every": 2})
            )

    for chunk_size, bad_shape in [
        (1, [1, 28]),
        (1, [1, 1, 7]),
        (4, [7]),
        (4, [1, 7]),
        (4, [2, 14]),
        (4, [1, 2, 14]),
        (4, [1, 4, 6]),
        (4, [1, 0]),
        (4, []),
    ]:
        with pytest.raises(ValueError, match=r"outputs\.action\.shape"):
            validate_action_output_shape(bad_shape, action_dim=7, chunk_size=chunk_size)


def test_chunking_horizon_over_1000ms_refused_in_manifest_export_and_runner_start(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    assert MAX_OPEN_LOOP_HORIZON_MS == 1000.0

    # 21 * (1000 / 20) = 1050 ms > 1000 ms -> refused at manifest parse naming replan_every and fps
    with pytest.raises(ValueError, match=r"replan_every.*fps"):
        OnnxPolicyManifest.from_dict(
            _base_manifest(fps=20, action_shape=[1, 24 * 7], chunking={"chunk_size": 24, "replan_every": 21})
        )

    # Exact boundary: 20 * (1000 / 20) = 1000 ms -> accepted
    m_exact = OnnxPolicyManifest.from_dict(
        _base_manifest(fps=20, action_shape=[1, 24 * 7], chunking={"chunk_size": 24, "replan_every": 20})
    )
    assert m_exact.replan_every == 20

    # Single-step policy (chunk_size == 1) is exempt from horizon cap
    validate_chunking_horizon({"chunk_size": 1, "replan_every": 1}, 0.5)

    # Manifest omits fps -> accepted at parse, refused at runner start when effective fps yields > 1000 ms
    pol_dir = _write_chunk_onnx_policy(
        tmp_path / "no_fps_horizon",
        chunk_size=24,
        replan_every=15,
        fps=None,
    )
    pol = OnnxPolicy(pol_dir)
    assert pol.manifest.has_explicit_fps is False
    assert "fps" not in pol.manifest.to_dict()

    with pytest.raises(RunnerError, match=r"replan_every.*fps"):
        PolicyRunner(None, pol, fps=10, dry_run=True)

    # Effective fps=20 -> 15 * 50 ms = 750 ms <= 1000 ms -> accepted at runner init
    runner_ok = PolicyRunner(None, pol, fps=20, dry_run=True)
    assert runner_ok.fps == 20


# ---------------------------------------------------------------------------
# 2. Policy export: flattened [1, K*D] only, horizon cap, limits
# ---------------------------------------------------------------------------


def test_export_onnx_policy_package_flattened_chunking_and_cli(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    ds = _write_dataset(tmp_path / "ds", dof=7, fps=20)

    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.1, size=(7, 28)).astype(np.float32)
    b = rng.normal(0.0, 0.1, size=(28,)).astype(np.float32)
    flat_onnx = build_linear_onnx_bytes("observation.state", "action", w, b)
    samples = rng.normal(0.0, 1.0, size=(4, 7)).astype(np.float32)

    res_flat = export_onnx_policy_package(
        tmp_path / "pkg_flat",
        flat_onnx,
        ds,
        policy_id="chunk_flat",
        chunking={"chunk_size": 4, "replan_every": 2, "temporal_ensemble_k": 0.01},
        reference_fn=lambda x: x @ w + b,
        sample_states=samples,
    )
    assert res_flat.manifest.chunking == {"chunk_size": 4, "replan_every": 2, "temporal_ensemble_k": 0.01}
    assert res_flat.manifest.outputs["action"]["shape"] == [1, 28]
    assert res_flat.max_observed_err is not None and res_flat.max_observed_err < 1e-4

    # CLI flags roundtrip
    onnx_file = tmp_path / "flat.onnx"
    onnx_file.write_bytes(flat_onnx)
    cli_out = tmp_path / "pkg_cli"
    rc = export_main(
        [
            "--onnx",
            str(onnx_file),
            "--dataset",
            str(ds),
            "--out",
            str(cli_out),
            "--policy-id",
            "chunk_cli",
            "--chunk-size",
            "4",
            "--replan-every",
            "2",
            "--temporal-ensemble-k",
            "0.05",
            "--json",
        ]
    )
    assert rc == 0
    cli_manifest = load_onnx_manifest(cli_out)
    assert cli_manifest.chunking == {"chunk_size": 4, "replan_every": 2, "temporal_ensemble_k": 0.05}
    assert cli_manifest.outputs["action"]["shape"] == [1, 28]


def test_export_rejects_unflattened_kd_and_1kd_horizon_and_bad_limits(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    ds = _write_dataset(tmp_path / "ds", dof=7, fps=20)
    w = np.zeros((7, 28), dtype=np.float32)
    b = np.zeros((28,), dtype=np.float32)

    # Export MUST reject unflattened [K, D] and [1, K, D] ONNX models with instructions to export [1, K*D]
    for bad_shape, tag in (([4, 7], "kd"), ([1, 4, 7], "1kd")):
        bad_onnx = _build_reshaped_chunk_onnx_bytes("observation.state", "action", w, b, bad_shape)
        out = tmp_path / f"unflat_{tag}"
        with pytest.raises(ValueError, match=r"\[1, 28\]"):
            export_onnx_policy_package(
                out,
                bad_onnx,
                ds,
                policy_id=f"unflat_{tag}",
                chunking={"chunk_size": 4, "replan_every": 2},
            )
        assert not out.exists()

    # Export MUST reject horizon > 1000 ms (21 / 20 Hz = 1050 ms)
    w24 = np.zeros((7, 24 * 7), dtype=np.float32)
    b24 = np.zeros((24 * 7,), dtype=np.float32)
    onnx24 = build_linear_onnx_bytes("observation.state", "action", w24, b24)
    with pytest.raises(ValueError, match=r"replan_every.*fps"):
        export_onnx_policy_package(
            tmp_path / "over_horizon",
            onnx24,
            ds,
            policy_id="over_horizon",
            chunking={"chunk_size": 24, "replan_every": 21},
        )
    assert not (tmp_path / "over_horizon").exists()

    # Reject bad k > 100.0, chunk_size > 128, replan_every > chunk_size, and mismatched single-step model
    single_onnx = build_linear_onnx_bytes(
        "observation.state", "action", np.eye(7, dtype=np.float32), np.zeros(7, dtype=np.float32)
    )
    for bad_chunk, field_pat in (
        ({"chunk_size": 129}, r"chunking\.chunk_size"),
        ({"chunk_size": 4, "replan_every": 5}, r"chunking\.replan_every"),
        ({"chunk_size": 4, "temporal_ensemble_k": -0.1}, r"chunking\.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": 100.001}, r"chunking\.temporal_ensemble_k"),
    ):
        with pytest.raises(ValueError, match=field_pat):
            export_onnx_policy_package(tmp_path / "bad_cfg", single_onnx, ds, policy_id="bad_cfg", chunking=bad_chunk)
        assert not (tmp_path / "bad_cfg").exists()

    with pytest.raises(ValueError, match="incompatible"):
        export_onnx_policy_package(
            tmp_path / "bad_model",
            single_onnx,
            ds,
            policy_id="bad_model",
            chunking={"chunk_size": 4, "replan_every": 2},
        )
    assert not (tmp_path / "bad_model").exists()


# ---------------------------------------------------------------------------
# 3. Exact action values (chunk 4 / replan 2) and elapsed-period skipping
# ---------------------------------------------------------------------------


def test_chunking_replan_and_temporal_ensemble_exact_values(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    dim = 7
    fps = 10
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}
    c0 = _make_chunk_array([0.1, 0.2, 0.3, 0.4], dim)
    c1 = _make_chunk_array([0.5, 0.6, 0.7, 0.8], dim)
    c2 = _make_chunk_array([0.9, 1.0, 1.1, 1.2], dim)

    # Open-loop chunking without temporal ensemble (chunk_size=4, replan_every=2)
    pol_dir = _write_chunk_onnx_policy(
        tmp_path / "no_ens", chunk_size=4, replan_every=2, temporal_ensemble_k=None, fps=fps
    )
    pol = OnnxPolicy(pol_dir)
    sess = _CountingChunkSession([c0, c1, c2])
    pol.session = sess

    a0 = pol.select(obs, step=0, t=0.0)
    a1 = pol.select(obs, step=1, t=1.0 / fps)
    assert sess.calls == 1
    a2 = pol.select(obs, step=2, t=2.0 / fps)
    a3 = pol.select(obs, step=3, t=3.0 / fps)
    assert sess.calls == 2
    a4 = pol.select(obs, step=4, t=4.0 / fps)
    assert sess.calls == 3

    assert np.allclose(a0, 0.1, atol=1e-6)
    assert np.allclose(a1, 0.2, atol=1e-6)
    assert np.allclose(a2, 0.5, atol=1e-6)
    assert np.allclose(a3, 0.6, atol=1e-6)
    assert np.allclose(a4, 0.9, atol=1e-6)

    # Temporal ensembling (chunk_size=4, replan_every=2, k=0.01)
    # Mirrors armd test: chunk0=0.1..0.4, chunk1=0.5..0.8, k=0.01 -> step 2 = (0.3 + e^-0.01*0.5)/(1 + e^-0.01)
    pol_dir2 = _write_chunk_onnx_policy(
        tmp_path / "ens", chunk_size=4, replan_every=2, temporal_ensemble_k=0.01, fps=fps
    )
    pol2 = OnnxPolicy(pol_dir2)
    sess2 = _CountingChunkSession([c0, c1, c2])
    pol2.session = sess2

    e0 = pol2.select(obs, step=0, t=0.0)
    e1 = pol2.select(obs, step=1, t=1.0 / fps)
    e2 = pol2.select(obs, step=2, t=2.0 / fps)
    e3 = pol2.select(obs, step=3, t=3.0 / fps)
    e4 = pol2.select(obs, step=4, t=4.0 / fps)
    assert sess2.calls == 3

    w0 = 1.0
    w1 = math.exp(-0.01)
    assert np.allclose(e0, 0.1, atol=1e-6)
    assert np.allclose(e1, 0.2, atol=1e-6)
    assert np.allclose(e2, (w0 * 0.3 + w1 * 0.5) / (w0 + w1), atol=1e-5)
    assert np.allclose(e3, (w0 * 0.4 + w1 * 0.6) / (w0 + w1), atol=1e-5)
    assert np.allclose(e4, (w0 * 0.7 + w1 * 0.9) / (w0 + w1), atol=1e-5)

    pol2.reset()
    sess2.calls = 0
    assert np.allclose(pol2.select(obs, step=0, t=0.0), 0.1, atol=1e-6)
    assert sess2.calls == 1


def test_temporal_ensemble_k_zero_equal_weights_and_normalization(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    dim = 7
    pol_dir = _write_chunk_onnx_policy(
        tmp_path / "ens_k0",
        chunk_size=4,
        replan_every=2,
        temporal_ensemble_k=0.0,
        fps=10,
        normalization={
            "state_mean": [0.0] * dim,
            "state_std": [1.0] * dim,
            "action_mean": [1.0] * dim,
            "action_std": [2.0] * dim,
        },
    )
    pol = OnnxPolicy(pol_dir)
    pol.session = _CountingChunkSession(
        [_make_chunk_array([0.1, 0.2, 0.3, 0.4], dim), _make_chunk_array([0.5, 0.6, 0.7, 0.8], dim)]
    )
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}

    pol.select(obs, step=0, t=0.0)
    pol.select(obs, step=1, t=0.1)
    # Normalized avg(0.3, 0.5) = 0.4; denormalized 0.4 * 2.0 + 1.0 = 1.8
    assert np.allclose(pol.select(obs, step=2, t=0.2), 1.8, atol=1e-5)


def test_failed_replan_does_not_corrupt_chunk_state(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    dim = 7
    pol_dir = _write_chunk_onnx_policy(
        tmp_path / "fail_atomic", chunk_size=4, replan_every=2, temporal_ensemble_k=0.01, fps=10
    )
    pol = OnnxPolicy(pol_dir)
    c0 = _make_chunk_array([0.1, 0.2, 0.3, 0.4], dim)
    bad_nan = np.full((1, 4 * dim), np.nan, dtype=np.float32)
    pol.session = _CountingChunkSession([c0, bad_nan])
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}

    assert np.allclose(pol.select(obs, step=0, t=0.0), 0.1, atol=1e-6)
    with pytest.raises(ValueError, match="non-finite"):
        pol.select(obs, step=2, t=0.2)
    assert np.allclose(pol.select(obs, step=1, t=0.1), 0.2, atol=1e-6)


def test_chunking_elapsed_period_skipping_direct(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    dim = 7
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}
    c0 = _make_chunk_array([0.1, 0.2, 0.3, 0.4], dim)
    c1 = _make_chunk_array([0.5, 0.6, 0.7, 0.8], dim)
    c2 = _make_chunk_array([0.9, 1.0, 1.1, 1.2], dim)

    # Open-loop skip within chunk (chunk_size=4, replan_every=4): p=0 -> p=2 takes c0[2]=0.3 without replan
    pol_dir = _write_chunk_onnx_policy(
        tmp_path / "skip_open", chunk_size=4, replan_every=4, temporal_ensemble_k=None, fps=30
    )
    pol = OnnxPolicy(pol_dir)
    pol.set_control_fps(10)
    sess = _CountingChunkSession([c0, c1])
    pol.session = sess

    assert np.allclose(pol.select(obs, step=0, t=0.0), 0.1, atol=1e-6)
    assert np.allclose(pol.select(obs, step=1, t=0.22), 0.3, atol=1e-6)
    assert sess.calls == 1
    assert np.allclose(pol.select(obs, step=2, t=0.30), 0.4, atol=1e-6)
    assert sess.calls == 1
    assert np.allclose(pol.select(obs, step=3, t=0.40), 0.5, atol=1e-6)
    assert sess.calls == 2

    # Temporal ensemble discards skipped periods: mirrors armd chunking_temporal_ensemble_discards_skipped_periods
    pol_dir_b = _write_chunk_onnx_policy(
        tmp_path / "skip_ens", chunk_size=4, replan_every=2, temporal_ensemble_k=0.01, fps=10
    )
    pol_b = OnnxPolicy(pol_dir_b)
    sess_b = _CountingChunkSession([c0, c1, c2])
    pol_b.session = sess_b
    w1 = math.exp(-0.01)

    assert np.allclose(pol_b.select(obs, step=0, t=0.0), 0.1, atol=1e-6)
    # Skip to p=2: discards c0[1], replans c1, ensembles c0[2]=0.3 + c1[0]=0.5
    assert np.allclose(pol_b.select(obs, step=1, t=0.2), (0.3 + w1 * 0.5) / (1.0 + w1), atol=1e-5)
    assert sess_b.calls == 2
    # p=3: no replan, ensembles c0[3]=0.4 + c1[1]=0.6
    assert np.allclose(pol_b.select(obs, step=2, t=0.3), (0.4 + w1 * 0.6) / (1.0 + w1), atol=1e-5)
    assert sess_b.calls == 2
    # Skip to p=5: discards c1[2], replans c2, ensembles c1[3]=0.8 + c2[0]=0.9
    assert np.allclose(pol_b.select(obs, step=3, t=0.5), (0.8 + w1 * 0.9) / (1.0 + w1), atol=1e-5)
    assert sess_b.calls == 3

    # Skip larger than buffer discards all stale entries -> unblended fresh c2[0]=0.9
    assert np.allclose(pol_b.select(obs, step=4, t=1.5), 0.9, atol=1e-6)
    assert sess_b.calls == 4


# ---------------------------------------------------------------------------
# 4. Commit gate: period selection, freshness, provenance, and ring clear events
# ---------------------------------------------------------------------------


def test_commit_gate_period_selection_and_boundary_crossing(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    dim = 7
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}
    c0 = _make_chunk_array([0.05, 0.15, 0.25, 0.35], dim)
    origin = 100.0
    period = 0.05  # 20 Hz

    assert max_policy_input_age_ms(20.0) == 100
    assert max_cached_chunk_source_age_ms(20.0, 4) == 300

    gate = CommitGateParams(
        max_fresh_joint_age_ms=100.0,
        max_cached_joint_age_ms=300.0,
        horizon_ms=200.0,
    )

    pol_dir = _write_chunk_onnx_policy(tmp_path / "gate_sel", chunk_size=4, replan_every=4, fps=20)
    pol = OnnxPolicy(pol_dir)
    pol.session = _CountingChunkSession([c0])

    # Planned at t=48ms (period 0 -> staged c0[0]=0.05), then 50ms boundary passes before commit (t=52ms -> period 1):
    # old period-0 target (0.05) must NOT be submitted; period-1 slot (0.15) is selected.
    pol.plan_chunk_step(obs, 0, source=ChunkSource(joint_captured_at=origin + 0.045, joint_base_age_ms=2.0))
    d1 = pol.commit_gate(origin + 0.052, origin, period, None, gate)
    assert d1.submit is True
    assert d1.commit_period == 1
    assert d1.target is not None and np.allclose(d1.target, 0.15, atol=1e-6)
    assert pol.chunk_buffer_len() == 2

    # Already-committed period (t=60ms -> still period 1 <= last_committed_period=1) -> Skip without consuming ring
    d_dup = pol.commit_gate(origin + 0.060, origin, period, 1, gate)
    assert d_dup.submit is False and d_dup.commit_period == 1
    assert pol.chunk_buffer_len() == 2

    # Plan at period 3 (last slot c0[3]=0.35), then 200ms boundary passes before commit (t=202ms -> period 4, missing)
    pol.plan_chunk_step(obs, 3, source=ChunkSource(joint_captured_at=origin + 0.195, joint_base_age_ms=2.0))
    d4 = pol.commit_gate(origin + 0.202, origin, period, 1, gate)
    assert d4.submit is False and d4.commit_period == 4
    assert pol.chunk_buffer_len() == 0


def test_commit_gate_drops_fresh_and_cached_expired_sources_and_replans(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    dim = 7
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}
    c0 = _make_chunk_array([0.1, 0.2, 0.3, 0.4], dim)
    c1 = _make_chunk_array([0.5, 0.6, 0.7, 0.8], dim)
    origin = 200.0
    period = 0.05  # 20 Hz

    # Part 1: fresh inference inside limit at plan (age 94ms <= 100ms), expires before commit in same period
    # (age 107ms > 100ms) -> Skip, drop chunk ring, force replan on period 1.
    pol_a = OnnxPolicy(_write_chunk_onnx_policy(tmp_path / "exp_fresh", chunk_size=4, replan_every=4, fps=20))
    sess_a = _CountingChunkSession([c0, c1])
    pol_a.session = sess_a
    gate_a = CommitGateParams(max_fresh_joint_age_ms=100.0, max_cached_joint_age_ms=300.0, horizon_ms=200.0)

    pol_a.plan_chunk_step(
        obs,
        0,
        source=ChunkSource(joint_captured_at=origin, joint_base_age_ms=92.0),
        freshness=ChunkFreshnessLimits(now_s=origin + 0.002, max_source_joint_age_ms=300.0, horizon_ms=200.0),
    )
    assert sess_a.calls == 1
    d_exp = pol_a.commit_gate(origin + 0.015, origin, period, None, gate_a)
    assert d_exp.submit is False and d_exp.commit_period == 0
    assert pol_a.chunk_buffer_len() == 0

    # Period 1 (t=52ms): fresh source replans immediately -> c1[0]=0.5
    pol_a.plan_chunk_step(obs, 1, source=ChunkSource(joint_captured_at=origin + 0.050, joint_base_age_ms=5.0))
    assert sess_a.calls == 2
    d_next = pol_a.commit_gate(origin + 0.052, origin, period, None, gate_a)
    assert d_next.submit is True and d_next.commit_period == 1
    assert d_next.target is not None and np.allclose(d_next.target, 0.5, atol=1e-6)

    # Part 2: cached entry inside cached limit (195ms <= 200ms) during plan in period 2, expires before commit
    # in same period 2 (205ms > 200ms) -> Skip, drop chunk ring, force replan on period 3.
    pol_b = OnnxPolicy(_write_chunk_onnx_policy(tmp_path / "exp_cached", chunk_size=4, replan_every=4, fps=20))
    sess_b = _CountingChunkSession([c0, c1])
    pol_b.session = sess_b
    gate_b = CommitGateParams(max_fresh_joint_age_ms=100.0, max_cached_joint_age_ms=200.0, horizon_ms=100.0)

    pol_b.plan_chunk_step(obs, 0, source=ChunkSource(joint_captured_at=origin, joint_base_age_ms=90.0))
    d0 = pol_b.commit_gate(origin + 0.002, origin, period, None, gate_b)
    assert d0.submit is True and d0.commit_period == 0

    pol_b.plan_chunk_step(
        obs,
        2,
        source=ChunkSource(joint_captured_at=origin + 0.105, joint_base_age_ms=5.0),
        freshness=ChunkFreshnessLimits(now_s=origin + 0.105, max_source_joint_age_ms=200.0, horizon_ms=100.0),
    )
    assert sess_b.calls == 1
    d_cached_exp = pol_b.commit_gate(origin + 0.115, origin, period, 0, gate_b)
    assert d_cached_exp.submit is False and d_cached_exp.commit_period == 2
    assert pol_b.chunk_buffer_len() == 0

    pol_b.plan_chunk_step(obs, 3, source=ChunkSource(joint_captured_at=origin + 0.150, joint_base_age_ms=5.0))
    assert sess_b.calls == 2
    d_replan = pol_b.commit_gate(origin + 0.152, origin, period, 0, gate_b)
    assert d_replan.submit is True and d_replan.commit_period == 3
    assert d_replan.target is not None and np.allclose(d_replan.target, 0.5, atol=1e-6)


def test_commit_gate_provenance_target_identity_embedding_and_run_context(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    dim = 7
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}
    c0 = _make_chunk_array([0.1, 0.2, 0.3, 0.4], dim)
    origin = 300.0
    period = 0.05

    target_cube = DetectorTargetIdentity.from_detection(None, "cube", [0.10, 0.20, 0.30, 0.40])
    target_other_label = DetectorTargetIdentity.from_detection(None, "cup", [0.10, 0.20, 0.30, 0.40])
    # Slightly jittered box across 10 stationary frames (IoU >= 0.5) must keep the chunk alive (no frame_id).
    pol_stay = OnnxPolicy(_write_chunk_onnx_policy(tmp_path / "det_stay", chunk_size=12, replan_every=12, fps=20))
    c_long = _make_chunk_array([0.05 + 0.01 * i for i in range(12)], dim)
    pol_stay.session = _CountingChunkSession([c_long])
    pol_stay.plan_chunk_step(
        obs, 0, source=ChunkSource(joint_captured_at=origin, joint_base_age_ms=5.0, vision_target=target_cube)
    )
    last_p: int | None = None
    for frame_idx in range(10):
        jitter = 0.004 * (frame_idx % 3 - 1)  # IoU > 0.90 >> 0.5
        same_target = DetectorTargetIdentity.from_detection(
            None, "cube", [0.10 + jitter, 0.20 + jitter, 0.30 + jitter, 0.40 + jitter]
        )
        assert target_cube.matches(same_target)
        gate_stay = CommitGateParams(
            max_fresh_joint_age_ms=100.0,
            max_cached_joint_age_ms=1200.0,
            horizon_ms=600.0,
            vision_target=same_target,
        )
        d_stay = pol_stay.commit_gate(origin + frame_idx * period + 0.005, origin, period, last_p, gate_stay)
        assert d_stay.submit is True and d_stay.commit_period == frame_idx
        last_p = d_stay.commit_period
    assert pol_stay.chunk_buffer_len() == 2

    # Top target replacement (label change or IoU < 0.5 box shift) while presence stays true clears ring and skips
    # IoU = 0.08 / 0.32 = 0.25 < 0.5
    target_low_iou = DetectorTargetIdentity.from_detection(None, "cube", [0.22, 0.20, 0.42, 0.40])
    target_disjoint = DetectorTargetIdentity.from_detection(None, "cube", [0.55, 0.20, 0.75, 0.40])
    assert not target_cube.matches(target_low_iou)
    assert not target_cube.matches(target_disjoint)
    assert not target_cube.matches(target_other_label)
    for idx, replacement in enumerate((target_other_label, target_low_iou, target_disjoint)):
        pol = OnnxPolicy(_write_chunk_onnx_policy(tmp_path / f"det_{idx}", chunk_size=4, replan_every=4, fps=20))
        pol.session = _CountingChunkSession([c0])
        src = ChunkSource(joint_captured_at=origin, joint_base_age_ms=5.0, vision_target=target_cube)
        gate_same = CommitGateParams(
            max_fresh_joint_age_ms=100.0,
            max_cached_joint_age_ms=300.0,
            horizon_ms=200.0,
            vision_target=target_cube,
        )
        pol.plan_chunk_step(obs, 0, source=src)
        assert pol.commit_gate(origin + 0.005, origin, period, None, gate_same).submit is True
        assert pol.chunk_buffer_len() == 3

        gate_replaced = CommitGateParams(
            max_fresh_joint_age_ms=100.0,
            max_cached_joint_age_ms=300.0,
            horizon_ms=200.0,
            vision_target=replacement,
        )
        d1 = pol.commit_gate(origin + 0.055, origin, period, 0, gate_replaced)
        assert d1.submit is False and d1.commit_period == 1
        assert pol.chunk_buffer_len() == 0

    # TrackId matching submits (even if box moves); changed TrackId skips and clears ring
    tid1 = DetectorTargetIdentity.from_detection(42, "cube", [0.1, 0.2, 0.3, 0.4])
    tid1_moved = DetectorTargetIdentity.from_detection(42, "cube", [0.6, 0.6, 0.8, 0.8])
    tid2 = DetectorTargetIdentity.from_detection(43, "cube", [0.1, 0.2, 0.3, 0.4])
    pol_t = OnnxPolicy(_write_chunk_onnx_policy(tmp_path / "det_tid", chunk_size=4, replan_every=4, fps=20))
    pol_t.session = _CountingChunkSession([c0])
    pol_t.plan_chunk_step(obs, 0, source=ChunkSource(joint_captured_at=origin, vision_target=tid1))
    gate_t1 = CommitGateParams(100.0, 300.0, horizon_ms=200.0, vision_target=tid1)
    gate_t1_moved = CommitGateParams(100.0, 300.0, horizon_ms=200.0, vision_target=tid1_moved)
    assert pol_t.commit_gate(origin + 0.005, origin, period, None, gate_t1).submit is True
    assert pol_t.commit_gate(origin + 0.055, origin, period, 0, gate_t1_moved).submit is True
    gate_t2 = CommitGateParams(100.0, 300.0, horizon_ms=200.0, vision_target=tid2)
    assert pol_t.commit_gate(origin + 0.105, origin, period, 1, gate_t2).submit is False
    assert pol_t.chunk_buffer_len() == 0

    # Embedding provenance invalidation & deadline + ChunkRunContext ring clears
    pol_e = OnnxPolicy(_write_chunk_onnx_policy(tmp_path / "emb_ctx", chunk_size=4, replan_every=4, fps=20))
    pol_e.session = _CountingChunkSession([c0])
    prov = ChunkEmbeddingProvenance(
        encoder_artifact_sha256="a" * 64,
        preprocess_config_sha256="b" * 64,
        invalidation_generation=10,
        window_newest_deadline_ms=origin * 1000.0 + 100.0,
        window_oldest_deadline_ms=origin * 1000.0 + 100.0,
    )
    src_e = ChunkSource(joint_captured_at=origin, embedding_provenance=prov, vision_target=target_cube)
    live_ok = ChunkEmbeddingLiveContext(
        encoder_artifact_sha256="a" * 64,
        preprocess_config_sha256="b" * 64,
        invalidation_generation=10,
        now_ms=origin * 1000.0 + 5.0,
    )
    pol_e.plan_chunk_step(obs, 0, source=src_e)
    assert pol_e.chunk_buffer_len() == 4
    # Bumped invalidation_generation clears ring
    assert pol_e.prune_chunk_buffer(
        ChunkFreshnessLimits(
            now_s=origin + 0.005,
            max_source_joint_age_ms=300.0,
            horizon_ms=200.0,
            live_embedding_ctx=ChunkEmbeddingLiveContext(
                encoder_artifact_sha256="a" * 64,
                preprocess_config_sha256="b" * 64,
                invalidation_generation=11,
                now_ms=origin * 1000.0 + 5.0,
            ),
        )
    )
    assert pol_e.chunk_buffer_len() == 0

    # ChunkRunContext clears on stop/fault (active_ok=False), lease revocation, lease change, epoch change, mode switch
    base_ctx = ChunkRunContext(mode="shadow", epoch_id=1, lease_generation=7, active_ok=True)
    for trigger_ctx in (
        ChunkRunContext(mode="shadow", epoch_id=1, lease_generation=7, active_ok=False),
        ChunkRunContext(mode="shadow", epoch_id=1, lease_generation=None, active_ok=True),
        ChunkRunContext(mode="shadow", epoch_id=1, lease_generation=8, active_ok=True),
        ChunkRunContext(mode="shadow", epoch_id=2, lease_generation=7, active_ok=True),
        ChunkRunContext(mode="live", epoch_id=1, lease_generation=7, active_ok=True),
    ):
        pol_e.reset()
        pol_e.sync_run_context(base_ctx)
        pol_e.plan_chunk_step(obs, 0, source=src_e)
        assert pol_e.chunk_buffer_len() == 4
        assert pol_e.sync_run_context(trigger_ctx) is True
        assert pol_e.chunk_buffer_len() == 0

    # Detector target lost (target_cube -> absent) clears ring
    pol_e.reset()
    pol_e.plan_chunk_step(obs, 0, source=src_e)
    assert pol_e.prune_chunk_buffer(
        ChunkFreshnessLimits(
            now_s=origin + 0.005,
            max_source_joint_age_ms=300.0,
            horizon_ms=200.0,
            vision_target=DetectorTargetIdentity.absent(),
            live_embedding_ctx=live_ok,
        )
    )
    assert pol_e.chunk_buffer_len() == 0


def test_policy_runner_overrunning_replan_and_live_ensemble(armd, tmp_path: Path):
    """Mirrors armd chunking_overrunning_replan_commits_current_period_or_nothing + live ensemble."""
    pytest.importorskip("onnxruntime")
    armd.devplat = True
    schema = armd.client.get_schema()
    dim = schema.dof

    # Part A: 60 ms replan at 20 Hz (50 ms period) with chunk_size=4 lands in period 1 (within 100 ms fresh limit)
    # -> commits chunk[1] = 0.15, NOT chunk[0] = 0.05.
    pol_a = OnnxPolicy(
        _write_chunk_onnx_policy(
            tmp_path / "overrun_a",
            chunk_size=4,
            replan_every=2,
            fps=20,
            action_dim=dim,
            joint_names=list(schema.joint_names),
        )
    )
    c0 = _make_chunk_array([0.05, 0.15, 0.25, 0.35], dim)
    # Call 0 = warmup (no delay), call 1 = first shadow step (60 ms delay -> lands in period 1)
    pol_a.session = _CountingChunkSession([c0], delay_on_call={1: 0.060})
    log_a = tmp_path / "overrun_a.jsonl"
    res_a = PolicyRunner(
        armd.client,
        pol_a,
        fps=20,
        dry_run=True,
        max_seconds=0.095,
        stall_s=2.0,
        log_path=log_a,
    ).run()
    assert res_a.reason == "max_seconds", res_a
    assert res_a.steps == 1
    rows_a = [r for r in (json.loads(line) for line in log_a.read_text(encoding="utf-8").splitlines()) if "step" in r]
    assert len(rows_a) == 1
    assert rows_a[0]["action"][0] == pytest.approx(0.15, abs=1e-4)
    assert pol_a.chunk_buffer_len() == 0  # cleared on stop

    # Part B: 115 ms replan at 20 Hz with chunk_size=2 lands in period >= 2 (missing from buffer & > 100 ms fresh limit)
    # -> submits nothing before 140 ms deadline without failing.
    pol_b = OnnxPolicy(
        _write_chunk_onnx_policy(
            tmp_path / "overrun_b",
            chunk_size=2,
            replan_every=2,
            fps=20,
            action_dim=dim,
            joint_names=list(schema.joint_names),
        )
    )
    c_short = _make_chunk_array([0.05, 0.15], dim)
    # Delay both call 1 and any immediate retry call 2 so no fresh replan fits before 140 ms.
    pol_b.session = _CountingChunkSession([c_short], delay_on_call={1: 0.115, 2: 0.115})
    res_b = PolicyRunner(
        armd.client,
        pol_b,
        fps=20,
        dry_run=True,
        max_seconds=0.140,
        stall_s=2.0,
    ).run()
    assert res_b.reason == "max_seconds", res_b
    assert res_b.steps == 0
    assert pol_b.chunk_buffer_len() == 0

    # Part B2: single 115 ms overrun drops c_short without failing, then fast replan commits c_fresh[0] = 0.55.
    pol_b2 = OnnxPolicy(
        _write_chunk_onnx_policy(
            tmp_path / "overrun_b2",
            chunk_size=2,
            replan_every=2,
            fps=20,
            action_dim=dim,
            joint_names=list(schema.joint_names),
        )
    )
    c_fresh = _make_chunk_array([0.55, 0.65], dim)
    # Call 0 = warmup, call 1 = 115 ms overrun (c_short dropped), call 2 = fast replan (c_fresh committed).
    pol_b2.session = _CountingChunkSession([c_short, c_short, c_fresh], delay_on_call={1: 0.115})
    log_b2 = tmp_path / "overrun_b2.jsonl"
    res_b2 = PolicyRunner(
        armd.client,
        pol_b2,
        fps=20,
        dry_run=True,
        max_steps=1,
        max_seconds=2.0,
        stall_s=2.0,
        log_path=log_b2,
    ).run()
    assert res_b2.reason == "max_steps", res_b2
    assert res_b2.steps == 1
    rows_b2 = [
        r for r in (json.loads(line) for line in log_b2.read_text(encoding="utf-8").splitlines()) if "step" in r
    ]
    assert len(rows_b2) == 1
    assert rows_b2[0]["action"][0] == pytest.approx(0.55, abs=1e-4)
    assert pol_b2.chunk_buffer_len() == 0

    # Part C: Live mode (dry_run=False, mock follower) with temporal ensemble k=0.01
    pol_live = OnnxPolicy(
        _write_chunk_onnx_policy(
            tmp_path / "runner_live",
            chunk_size=4,
            replan_every=2,
            temporal_ensemble_k=0.01,
            fps=20,
            action_dim=dim,
            joint_names=list(schema.joint_names),
        )
    )
    home = np.asarray(armd.positions, dtype=np.float32)

    def _home_chunk(offsets: list[float]) -> np.ndarray:
        rows = []
        for off in offsets:
            row = home.copy()
            row[0] += off
            rows.append(row)
        return np.concatenate(rows, axis=0).reshape(1, -1)

    l0 = _home_chunk([0.0, 0.02, 0.04, 0.06])
    l1 = _home_chunk([0.08, 0.10, 0.12, 0.14])
    pol_live.session = _CountingChunkSession([l0, l0, l1])
    live_log = tmp_path / "live.jsonl"
    res_live = PolicyRunner(
        armd.client,
        pol_live,
        fps=20,
        dry_run=False,
        max_steps=3,
        max_seconds=5.0,
        stall_s=2.0,
        park=False,
        log_path=live_log,
    ).run()
    assert res_live.reason == "max_steps", res_live
    live_lines = live_log.read_text(encoding="utf-8").splitlines()
    live_rows = [r for r in (json.loads(line) for line in live_lines) if "step" in r]
    assert len(live_rows) == 3
    h0 = float(home[0])
    assert live_rows[0]["action"][0] == pytest.approx(h0 + 0.0, abs=1e-4)
    assert live_rows[1]["action"][0] == pytest.approx(h0 + 0.02, abs=1e-4)
    w1 = math.exp(-0.01)
    assert live_rows[2]["action"][0] == pytest.approx(h0 + (0.04 + w1 * 0.08) / (1.0 + w1), abs=1e-4)
    assert pol_live.chunk_buffer_len() == 0


def test_rmlp_policy_supports_chunking_and_temporal_ensemble(tmp_path: Path):
    dim = 7
    chunk_size = 4
    pol_dir = tmp_path / "rmlp_chunk"
    pol_dir.mkdir()

    bias = _make_chunk_array([0.1, 0.2, 0.3, 0.4], dim).reshape(-1)
    layer = RmlpLayer(
        in_dim=dim,
        out_dim=chunk_size * dim,
        activation=RmlpActivation.NONE,
        weights=np.zeros((chunk_size * dim, dim), dtype=np.float32),
        bias=bias,
    )
    (pol_dir / "model.rmlp").write_bytes(encode_rmlp_bytes([layer]))
    manifest = _base_manifest(
        action_dim=dim,
        fps=10,
        action_shape=[1, chunk_size * dim],
        chunking={"chunk_size": chunk_size, "replan_every": 2, "temporal_ensemble_k": 0.01},
    )
    manifest["model_file"] = "model.rmlp"
    (pol_dir / "policy.json").write_text(json.dumps(manifest), encoding="utf-8")

    pol = RmlpPolicy(pol_dir)
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}
    assert np.allclose(pol.select(obs, step=0, t=0.0), 0.1, atol=1e-6)
    assert np.allclose(pol.select(obs, step=1, t=0.1), 0.2, atol=1e-6)
    w1 = math.exp(-0.01)
    assert np.allclose(pol.select(obs, step=2, t=0.2), (0.3 + w1 * 0.1) / (1.0 + w1), atol=1e-5)


# ---------------------------------------------------------------------------
# 5. Unchanged no-chunking path
# ---------------------------------------------------------------------------


def test_no_chunking_path_unchanged(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    pol_dir = scaffold_onnx_policy(
        tmp_path / "plain_pol",
        policy_id="plain_pol",
        action_dim=7,
        joint_names=_joint_names(7),
    )
    manifest = validate_policy_dir(pol_dir, check_runtime=True)
    assert manifest.chunking is None
    assert manifest.chunk_size == 1

    pol = OnnxPolicy(pol_dir)
    a0_vec = np.full((1, 7), 0.1, dtype=np.float32)
    a1_vec = np.full((1, 7), 0.2, dtype=np.float32)
    sess = _CountingChunkSession([a0_vec, a1_vec])
    pol.session = sess
    obs = {"observation.state": np.zeros(7, dtype=np.float32)}

    assert np.allclose(pol.select(obs, step=0, t=0.0), 0.1, atol=1e-6)
    assert np.allclose(pol.select(obs, step=1, t=0.0), 0.2, atol=1e-6)
    assert sess.calls == 2


def test_single_step_policy_routes_through_commit_gate(armd, tmp_path: Path):
    pytest.importorskip("onnxruntime")
    armd.devplat = True
    schema = armd.client.get_schema()
    dim = schema.dof

    pol_dir = scaffold_onnx_policy(
        tmp_path / "single_gate",
        policy_id="single_gate",
        action_dim=dim,
        joint_names=list(schema.joint_names),
    )
    pol = OnnxPolicy(pol_dir)
    a0 = np.full((1, dim), 0.12, dtype=np.float32)
    a1 = np.full((1, dim), 0.24, dtype=np.float32)
    pol.session = _CountingChunkSession([a0, a1])
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}
    origin = 500.0
    period = 0.05

    # Direct single-step plan_chunk_step + commit_gate: matching provenance submits; mismatched embedding skips
    prov = ChunkEmbeddingProvenance(
        encoder_artifact_sha256="a" * 64,
        preprocess_config_sha256="b" * 64,
        invalidation_generation=3,
        window_newest_deadline_ms=origin * 1000.0 + 100.0,
        window_oldest_deadline_ms=origin * 1000.0 + 100.0,
    )
    pol.plan_chunk_step(
        obs,
        0,
        source=ChunkSource(joint_captured_at=origin, vision_generation=1, embedding_provenance=prov),
    )
    assert pol.chunk_buffer_len() == 0
    gate_ok = CommitGateParams(
        max_fresh_joint_age_ms=100.0,
        max_cached_joint_age_ms=100.0,
        horizon_ms=0.0,
        vision_generation=1,
        live_embedding_ctx=ChunkEmbeddingLiveContext(
            encoder_artifact_sha256="a" * 64,
            preprocess_config_sha256="b" * 64,
            invalidation_generation=3,
            now_ms=origin * 1000.0 + 10.0,
        ),
    )
    d0 = pol.commit_gate(origin + 0.010, origin, period, None, gate_ok)
    assert d0.submit is True and d0.target is not None and np.allclose(d0.target, 0.12, atol=1e-6)

    # Stale embedding invalidation_generation causes single-step commit_gate to skip submission
    pol.plan_chunk_step(
        obs,
        1,
        source=ChunkSource(joint_captured_at=origin + 0.050, vision_generation=1, embedding_provenance=prov),
    )
    gate_bad_emb = CommitGateParams(
        max_fresh_joint_age_ms=100.0,
        max_cached_joint_age_ms=100.0,
        horizon_ms=0.0,
        vision_generation=1,
        live_embedding_ctx=ChunkEmbeddingLiveContext(
            encoder_artifact_sha256="a" * 64,
            preprocess_config_sha256="b" * 64,
            invalidation_generation=4,
            now_ms=origin * 1000.0 + 60.0,
        ),
    )
    d1 = pol.commit_gate(origin + 0.060, origin, period, 0, gate_bad_emb)
    assert d1.submit is False

    # PolicyRunner shadow run on single-step OnnxPolicy invokes commit_gate_now for every step
    pol_run = OnnxPolicy(pol_dir)
    gate_calls = 0
    orig_gate = pol_run.commit_gate_now

    def _spy_gate(*args, **kwargs):
        nonlocal gate_calls
        gate_calls += 1
        return orig_gate(*args, **kwargs)

    pol_run.commit_gate_now = _spy_gate  # type: ignore[method-assign]
    res = PolicyRunner(armd.client, pol_run, fps=20, dry_run=True, max_steps=3, max_seconds=5.0).run()
    assert res.reason == "max_steps", res
    assert res.steps == 3
    assert gate_calls == 3
