"""Tests for policy.json action chunking: manifest parsing, export, temporal ensembling, and elapsed-period indexing."""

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
    validate_chunking_spec,
    validate_policy_dir,
)
from rebot_companion.policy_export import export_onnx_policy_package
from rebot_companion.policy_export import main as export_main
from rebot_companion.policy_runner import OnnxPolicy, PolicyRunner, RmlpPolicy
from rebot_companion.rmlp_export import RmlpActivation, RmlpLayer, encode_rmlp_bytes


def _joint_names(n: int = 7) -> list[str]:
    return [f"joint_{i + 1}" for i in range(n)]


def _base_manifest(
    *,
    action_dim: int = 7,
    robot: str = "b601dm",
    fps: int = 30,
    action_shape: list[int] | None = None,
    chunking: Any = None,
    include_chunking: bool = False,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "format": ONNX_POLICY_FORMAT,
        "name": "chunk_test",
        "robot": robot,
        "fps": fps,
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
    if include_chunking or chunking is not None:
        d["chunking"] = chunking
    return d


def _build_3d_chunk_onnx_bytes(
    input_name: str,
    output_name: str,
    weight: np.ndarray,
    bias: np.ndarray,
    chunk_size: int,
    action_dim: int,
) -> bytes:
    """Build a pure-protobuf ONNX model: Reshape(MatMul(x, W) + B, [1, chunk_size, action_dim])."""
    w = np.asarray(weight, dtype=np.float32)
    b = np.asarray(bias, dtype=np.float32)
    in_dim, out_dim = w.shape
    assert out_dim == chunk_size * action_dim

    # INT64 TensorProto (data_type=7) for Reshape target shape
    shape_arr = np.array([1, chunk_size, action_dim], dtype=np.int64)
    t_shape = (
        _encode_int(1, 3)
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
    vi_out = _make_value_info(output_name, 1, [1, chunk_size, action_dim])

    graph = b"".join(
        [
            _encode_message(1, n_mm),
            _encode_message(1, n_add),
            _encode_message(1, n_reshape),
            _encode_string(2, "chunk3d_policy_graph"),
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


def _write_dataset(root: Path, *, dof: int = 7, fps: int = 30) -> Path:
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
    """Build flat (1, len(values) * dim) float32 chunk where step i has all joints == values[i]."""
    rows = [np.full((dim,), v, dtype=np.float32) for v in values]
    return np.concatenate(rows, axis=0).reshape(1, -1)


def _write_chunk_onnx_policy(
    pol_dir: Path,
    *,
    chunk_size: int = 4,
    replan_every: int = 2,
    temporal_ensemble_k: float | None = None,
    fps: int = 10,
    action_dim: int = 7,
    joint_names: list[str] | None = None,
    action_shape: list[int] | None = None,
    normalization: dict[str, list[float]] | None = None,
    as_3d: bool = False,
) -> Path:
    pol_dir.mkdir(parents=True, exist_ok=True)
    chunking: dict[str, Any] = {"chunk_size": chunk_size, "replan_every": replan_every}
    if temporal_ensemble_k is not None:
        chunking["temporal_ensemble_k"] = temporal_ensemble_k
    shape = action_shape or ([1, chunk_size, action_dim] if as_3d else [1, chunk_size * action_dim])
    manifest = _base_manifest(
        action_dim=action_dim,
        fps=fps,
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
    if as_3d:
        onnx_bytes = _build_3d_chunk_onnx_bytes("observation.state", "action", w, b, chunk_size, action_dim)
    else:
        onnx_bytes = build_linear_onnx_bytes("observation.state", "action", w, b)
    (pol_dir / "model.onnx").write_bytes(onnx_bytes)
    return pol_dir


class _CountingChunkSession:
    """Fake onnxruntime session returning predetermined chunks in order."""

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
# 1. Manifest parsing and validation limits
# ---------------------------------------------------------------------------


def test_chunking_manifest_parsing_valid_and_defaults(tmp_path: Path):
    # Omitted or null chunking -> defaults to chunk_size=1, omitted on roundtrip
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

    # Empty chunking dict -> chunk_size=1, replan_every=1, temporal_ensemble_k=None
    m_empty = OnnxPolicyManifest.from_dict(_base_manifest(chunking={}))
    assert m_empty.chunking == {"chunk_size": 1, "replan_every": 1}

    # replan_every defaults to chunk_size when omitted
    m_default_replan = OnnxPolicyManifest.from_dict(
        _base_manifest(action_shape=[1, 28], chunking={"chunk_size": 4})
    )
    assert m_default_replan.chunk_size == 4
    assert m_default_replan.replan_every == 4
    assert m_default_replan.temporal_ensemble_k is None
    assert m_default_replan.expected_output_dim == 28

    # Boundary values: chunk_size=128, replan_every=1, temporal_ensemble_k=0
    m_max = OnnxPolicyManifest.from_dict(
        _base_manifest(
            action_shape=[1, MAX_CHUNK_SIZE * 7],
            chunking={"chunk_size": MAX_CHUNK_SIZE, "replan_every": 1, "temporal_ensemble_k": 0},
        )
    )
    assert m_max.chunk_size == MAX_CHUNK_SIZE
    assert m_max.replan_every == 1
    assert m_max.temporal_ensemble_k == 0.0

    # All 4 accepted outputs.action.shape forms for chunk_size=4, action_dim=7
    for shape in ([28], [1, 28], [4, 7], [1, 4, 7]):
        m = OnnxPolicyManifest.from_dict(
            _base_manifest(
                action_shape=shape,
                chunking={"chunk_size": 4, "replan_every": 2, "temporal_ensemble_k": 0.01},
            )
        )
        assert m.chunk_size == 4
        assert m.replan_every == 2
        assert m.temporal_ensemble_k == pytest.approx(0.01)

    # Save + reload preserves chunking section
    saved = m_max.save(tmp_path / "policy.json")
    reloaded = load_onnx_manifest(saved)
    assert reloaded.chunking == {"chunk_size": MAX_CHUNK_SIZE, "replan_every": 1, "temporal_ensemble_k": 0.0}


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
        ({"chunk_size": 4, "temporal_ensemble_k": -0.01}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": float("nan")}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": float("inf")}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": float("-inf")}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": True}, "chunking.temporal_ensemble_k"),
        ({"chunk_size": 4, "temporal_ensemble_k": "0.01"}, "chunking.temporal_ensemble_k"),
    ],
)
def test_chunking_manifest_rejects_invalid_specs_naming_field(bad_chunking: Any, expected_field: str):
    with pytest.raises(ValueError, match=expected_field):
        validate_chunking_spec(bad_chunking, action_dim=7)

    with pytest.raises(ValueError, match=expected_field):
        OnnxPolicyManifest.from_dict(_base_manifest(action_shape=[1, 28], chunking=bad_chunking))


@pytest.mark.parametrize(
    ("chunk_size", "bad_shape"),
    [
        (1, [1, 28]),
        (1, [1, 1, 7]),
        (4, [7]),
        (4, [1, 7]),
        (4, [2, 14]),
        (4, [1, 2, 14]),
        (4, [1, 4, 6]),
        (4, [1, 0]),
        (4, []),
    ],
)
def test_chunking_manifest_rejects_mismatched_action_shape(chunk_size: int, bad_shape: list[int]):
    with pytest.raises(ValueError, match=r"outputs\.action\.shape"):
        validate_action_output_shape(bad_shape, action_dim=7, chunk_size=chunk_size)

    chunking = {"chunk_size": chunk_size} if chunk_size > 1 else None
    with pytest.raises(ValueError, match=r"outputs\.action\.shape"):
        OnnxPolicyManifest.from_dict(_base_manifest(action_shape=bad_shape, chunking=chunking))


# ---------------------------------------------------------------------------
# 2. Policy export with chunking
# ---------------------------------------------------------------------------


def test_export_onnx_policy_package_with_chunking_flat_and_3d(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    ds = _write_dataset(tmp_path / "ds", dof=7, fps=30)

    # 2D flat [1, 28] chunked model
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
    on_disk = json.loads((tmp_path / "pkg_flat" / "policy.json").read_text(encoding="utf-8"))
    assert on_disk["chunking"] == {"chunk_size": 4, "replan_every": 2, "temporal_ensemble_k": 0.01}
    assert on_disk["outputs"]["action"]["shape"] == [1, 28]

    # 3D [1, 4, 7] chunked model
    chunk3d_onnx = _build_3d_chunk_onnx_bytes("observation.state", "action", w, b, chunk_size=4, action_dim=7)
    res_3d = export_onnx_policy_package(
        tmp_path / "pkg_3d",
        chunk3d_onnx,
        ds,
        policy_id="chunk_3d",
        chunking={"chunk_size": 4},
        reference_fn=lambda x: (x @ w + b).reshape(1, 4, 7),
        sample_states=samples,
    )
    assert res_3d.manifest.chunking == {"chunk_size": 4, "replan_every": 4}
    assert res_3d.manifest.outputs["action"]["shape"] == [1, 4, 7]
    assert res_3d.max_observed_err is not None and res_3d.max_observed_err < 1e-4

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


def test_export_onnx_policy_package_rejects_invalid_chunking_and_mismatched_model(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    ds = _write_dataset(tmp_path / "ds", dof=7, fps=30)
    single_onnx = build_linear_onnx_bytes(
        "observation.state", "action", np.eye(7, dtype=np.float32), np.zeros(7, dtype=np.float32)
    )

    with pytest.raises(ValueError, match=r"chunking\.chunk_size"):
        export_onnx_policy_package(
            tmp_path / "bad_cs",
            single_onnx,
            ds,
            policy_id="bad_cs",
            chunking={"chunk_size": 129},
        )
    assert not (tmp_path / "bad_cs").exists()

    with pytest.raises(ValueError, match=r"chunking\.replan_every"):
        export_onnx_policy_package(
            tmp_path / "bad_replan",
            single_onnx,
            ds,
            policy_id="bad_replan",
            chunking={"chunk_size": 4, "replan_every": 5},
        )
    assert not (tmp_path / "bad_replan").exists()

    with pytest.raises(ValueError, match=r"chunking\.temporal_ensemble_k"):
        export_onnx_policy_package(
            tmp_path / "bad_k",
            single_onnx,
            ds,
            policy_id="bad_k",
            chunking={"chunk_size": 4, "temporal_ensemble_k": -0.1},
        )
    assert not (tmp_path / "bad_k").exists()

    # Model outputs [1, 7] but chunk_size=4 expects 28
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
# 3. Exact action values for chunk 4 / replan 2 with and without ensemble
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("as_3d", [False, True])
def test_chunking_replan_and_temporal_ensemble_exact_values(tmp_path: Path, as_3d: bool):
    pytest.importorskip("onnxruntime")
    dim = 7
    fps = 10
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}
    c0 = _make_chunk_array([0.1, 0.2, 0.3, 0.4], dim)
    c1 = _make_chunk_array([0.5, 0.6, 0.7, 0.8], dim)
    c2 = _make_chunk_array([0.9, 1.0, 1.1, 1.2], dim)
    if as_3d:
        c0 = c0.reshape(1, 4, dim)
        c1 = c1.reshape(1, 4, dim)
        c2 = c2.reshape(1, 4, dim)

    # Case 1: Open-loop chunking without temporal ensemble (chunk_size=4, replan_every=2)
    pol_dir = _write_chunk_onnx_policy(
        tmp_path / f"no_ens_{as_3d}",
        chunk_size=4,
        replan_every=2,
        temporal_ensemble_k=None,
        fps=fps,
        as_3d=as_3d,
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

    # Case 2: Temporal ensembling (chunk_size=4, replan_every=2, k=0.01)
    # Mirrors armd test: chunk0=0.1..0.4, chunk1=0.5..0.8, k=0.01 -> step 2 = (0.3 + e^-0.01*0.5)/(1 + e^-0.01)
    pol_dir2 = _write_chunk_onnx_policy(
        tmp_path / f"ens_{as_3d}",
        chunk_size=4,
        replan_every=2,
        temporal_ensemble_k=0.01,
        fps=fps,
        as_3d=as_3d,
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
    expected_e2 = (w0 * 0.3 + w1 * 0.5) / (w0 + w1)
    expected_e3 = (w0 * 0.4 + w1 * 0.6) / (w0 + w1)
    # At step 4, chunk 0 (covering 0..3) has expired; overlaps chunk 1[2]=0.7 (oldest) and chunk 2[0]=0.9
    expected_e4 = (w0 * 0.7 + w1 * 0.9) / (w0 + w1)

    assert np.allclose(e0, 0.1, atol=1e-6)
    assert np.allclose(e1, 0.2, atol=1e-6)
    assert np.allclose(e2, expected_e2, atol=1e-5)
    assert np.allclose(e3, expected_e3, atol=1e-5)
    assert np.allclose(e4, expected_e4, atol=1e-5)

    # reset() clears cached chunks and starts fresh
    pol2.reset()
    sess2.calls = 0
    e0_again = pol2.select(obs, step=0, t=0.0)
    assert sess2.calls == 1
    assert np.allclose(e0_again, 0.1, atol=1e-6)


def test_temporal_ensemble_k_zero_equal_weights_and_normalization(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    dim = 7
    fps = 10
    pol_dir = _write_chunk_onnx_policy(
        tmp_path / "ens_k0",
        chunk_size=4,
        replan_every=2,
        temporal_ensemble_k=0.0,
        fps=fps,
        normalization={
            "state_mean": [0.0] * dim,
            "state_std": [1.0] * dim,
            "action_mean": [1.0] * dim,
            "action_std": [2.0] * dim,
        },
    )
    pol = OnnxPolicy(pol_dir)
    c0 = _make_chunk_array([0.1, 0.2, 0.3, 0.4], dim)
    c1 = _make_chunk_array([0.5, 0.6, 0.7, 0.8], dim)
    pol.session = _CountingChunkSession([c0, c1])
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}

    pol.select(obs, step=0, t=0.0)
    pol.select(obs, step=1, t=0.1)
    a2 = pol.select(obs, step=2, t=0.2)
    # Normalized average of 0.3 and 0.5 with k=0.0 is 0.4; denormalized: 0.4 * 2.0 + 1.0 = 1.8
    assert np.allclose(a2, 1.8, atol=1e-5)


def test_failed_replan_does_not_corrupt_chunk_state(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    dim = 7
    fps = 10
    pol_dir = _write_chunk_onnx_policy(
        tmp_path / "fail_atomic",
        chunk_size=4,
        replan_every=2,
        temporal_ensemble_k=0.01,
        fps=fps,
    )
    pol = OnnxPolicy(pol_dir)
    c0 = _make_chunk_array([0.1, 0.2, 0.3, 0.4], dim)
    bad_nan = np.full((1, 4 * dim), np.nan, dtype=np.float32)
    pol.session = _CountingChunkSession([c0, bad_nan])
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}

    assert np.allclose(pol.select(obs, step=0, t=0.0), 0.1, atol=1e-6)
    with pytest.raises(ValueError, match="non-finite"):
        pol.select(obs, step=2, t=0.2)
    # Chunk 0 was not mutated/dropped by the failed replan; step 1 still reads chunk0[1] without replanning
    assert np.allclose(pol.select(obs, step=1, t=0.1), 0.2, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Elapsed-period skipping (direct + PolicyRunner at --fps)
# ---------------------------------------------------------------------------


def test_chunking_elapsed_period_skipping_direct(tmp_path: Path):
    pytest.importorskip("onnxruntime")
    dim = 7
    obs = {"observation.state": np.zeros(dim, dtype=np.float32)}
    c0 = _make_chunk_array([0.1, 0.2, 0.3, 0.4], dim)
    c1 = _make_chunk_array([0.5, 0.6, 0.7, 0.8], dim)

    # Subcase A: chunk_size=4, replan_every=4 at control_fps=10; jump from t=0.0 to t=0.2 (skipping p=1)
    pol_dir = _write_chunk_onnx_policy(
        tmp_path / "skip_open",
        chunk_size=4,
        replan_every=4,
        temporal_ensemble_k=None,
        fps=30,  # manifest fps differs from control_fps=10
    )
    pol = OnnxPolicy(pol_dir)
    pol.set_control_fps(10)
    sess = _CountingChunkSession([c0, c1])
    pol.session = sess

    a0 = pol.select(obs, step=0, t=0.0)
    assert sess.calls == 1
    assert np.allclose(a0, 0.1, atol=1e-6)

    # Elapsed 2.2 periods at 10 Hz -> period 2 -> chunk0[2] = 0.3 (NOT 0.2), no replan
    a_skip = pol.select(obs, step=1, t=0.22)
    assert sess.calls == 1
    assert np.allclose(a_skip, 0.3, atol=1e-6)

    # Elapsed 3.0 periods -> chunk0[3] = 0.4, still no replan
    a3 = pol.select(obs, step=2, t=0.30)
    assert sess.calls == 1
    assert np.allclose(a3, 0.4, atol=1e-6)

    # Elapsed 4.0 periods -> replans chunk1 -> chunk1[0] = 0.5
    a4 = pol.select(obs, step=3, t=0.40)
    assert sess.calls == 2
    assert np.allclose(a4, 0.5, atol=1e-6)

    # Subcase B: temporal ensemble with skip from p=0 to p=3 (replan_every=2 -> triggers replan at p=3,
    # overlapping chunk0[3]=0.4 and chunk1[0]=0.5), then huge skip to p=10 (expires all old chunks).
    pol_dir_b = _write_chunk_onnx_policy(
        tmp_path / "skip_ens",
        chunk_size=4,
        replan_every=2,
        temporal_ensemble_k=0.01,
        fps=10,
    )
    pol_b = OnnxPolicy(pol_dir_b)
    c2 = _make_chunk_array([0.9, 1.0, 1.1, 1.2], dim)
    sess_b = _CountingChunkSession([c0, c1, c2])
    pol_b.session = sess_b

    assert np.allclose(pol_b.select(obs, step=0, t=0.0), 0.1, atol=1e-6)
    a_p3 = pol_b.select(obs, step=1, t=0.3)
    assert sess_b.calls == 2
    w1 = math.exp(-0.01)
    assert np.allclose(a_p3, (0.4 + w1 * 0.5) / (1.0 + w1), atol=1e-5)

    # Jump past all previous chunks (p=10): only newly planned c2[0]=0.9 applies
    a_p10 = pol_b.select(obs, step=2, t=1.0)
    assert sess_b.calls == 3
    assert np.allclose(a_p10, 0.9, atol=1e-6)


def test_policy_runner_chunking_elapsed_period_skip_at_fps(armd, tmp_path: Path):
    """PolicyRunner indexes chunks by elapsed periods at --fps and skips missed periods on late steps."""
    pytest.importorskip("onnxruntime")
    armd.devplat = True
    schema = armd.client.get_schema()
    dim = schema.dof
    pol_dir = _write_chunk_onnx_policy(
        tmp_path / "runner_skip",
        chunk_size=4,
        replan_every=4,
        temporal_ensemble_k=None,
        fps=30,  # overridden by runner fps=20
        action_dim=dim,
        joint_names=list(schema.joint_names),
    )
    pol = OnnxPolicy(pol_dir)
    c0 = _make_chunk_array([0.05, 0.10, 0.15, 0.20], dim)
    # Call 0 is warmup (no delay), call 1 is step 0 (sleeps 2.25 periods at 20 Hz -> 0.1125 s),
    # so step 1 wakes up at ~2.25 periods -> skips period 1 (0.10) and selects chunk0[2] (0.15)!
    sess = _CountingChunkSession([c0], delay_on_call={1: 0.1125})
    pol.session = sess

    log_path = tmp_path / "run.jsonl"
    res = PolicyRunner(
        armd.client,
        pol,
        fps=20,
        dry_run=True,
        max_steps=2,
        max_seconds=5.0,
        stall_s=2.0,
        log_path=log_path,
    ).run()

    assert res.reason == "max_steps", res
    assert res.late_steps >= 1
    assert sess.calls == 2  # 1 warmup + 1 plan at step 0 (step 1 reused chunk0 without replanning)

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    step_rows = [r for r in rows if "step" in r]
    assert len(step_rows) == 2
    assert step_rows[0]["action"][0] == pytest.approx(0.05, abs=1e-4)
    # Skipped period 1 (0.10) -> landed on period 2 (0.15) or period 3 (0.20) if scheduling took slightly longer
    assert step_rows[1]["action"][0] >= 0.15 - 1e-4

    # Live mode (dry_run=False, mock follower) with temporal ensemble: chunk_size=4, replan_every=2, k=0.01
    pol_live_dir = _write_chunk_onnx_policy(
        tmp_path / "runner_live",
        chunk_size=4,
        replan_every=2,
        temporal_ensemble_k=0.01,
        fps=20,
        action_dim=dim,
        joint_names=list(schema.joint_names),
    )
    pol_live = OnnxPolicy(pol_live_dir)
    # Offset joint 0 from armd's current HOME position so start alignment gap is 0 and no ramp delay occurs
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
    live_sess = _CountingChunkSession([l0, l0, l1])  # call 0 warmup, call 1 step 0 -> l0, call 2 step 2 -> l1
    pol_live.session = live_sess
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


def test_rmlp_policy_supports_chunking_and_temporal_ensemble(tmp_path: Path):
    dim = 7
    chunk_size = 4
    pol_dir = tmp_path / "rmlp_chunk"
    pol_dir.mkdir()

    # Constant-output RMLP: weights=0, bias=[0.1..0.4] repeated across joints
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
    # At t=0.2 (p=2), overlaps c0[2]=0.3 (weight 1) and c1[0]=0.1 (weight e^-0.01)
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

    # Runs inference on every call regardless of t (even repeated t=0.0 or jumped t)
    assert np.allclose(pol.select(obs, step=0, t=0.0), 0.1, atol=1e-6)
    assert np.allclose(pol.select(obs, step=1, t=0.0), 0.2, atol=1e-6)
    assert sess.calls == 2
