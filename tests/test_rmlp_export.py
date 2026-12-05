"""Tests for whitelist ONNX -> RMLP\\x01 converter & equivalence verifier."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rebot_companion.onnx_policy import (
    _encode_bytes,
    _encode_int,
    _encode_message,
    _encode_string,
    _make_node,
    _make_tensor,
    _make_value_info,
    scaffold_onnx_policy,
)
from rebot_companion.rmlp_export import (
    CONVERTER_VERSION,
    MAX_DIM,
    MAX_LAYERS,
    MAX_MACS,
    MAX_PARAMS,
    RMLP_MAGIC,
    RmlpActivation,
    RmlpExportError,
    RmlpLayer,
    decode_rmlp_bytes,
    encode_rmlp_bytes,
    eval_rmlp_numpy,
    export_rmlp_for_policy_dir,
    extract_mlp_from_onnx_bytes,
    verify_onnx_rmlp_equivalence,
)


def _joint_names(n: int) -> list[str]:
    """Joint names for a scaffolded policy (policy.json requires them)."""
    return [f"joint_{i + 1}" for i in range(n)]



def _encode_float_attr(name: str, val: float) -> bytes:
    # AttributeProto: name=1, f=2 (wire 5), type=20 (FLOAT=1)
    return (
        _encode_string(1, name)
        + struct.pack("<B", (2 << 3) | 5)
        + struct.pack("<f", float(val))
        + _encode_int(20, 1)
    )


def _encode_int_attr(name: str, val: int) -> bytes:
    # AttributeProto: name=1, i=3 (wire 0), type=20 (INT=2)
    return _encode_string(1, name) + _encode_int(3, val) + _encode_int(20, 2)


def _encode_str_attr(name: str, val: str) -> bytes:
    # AttributeProto: name=1, s=4 (wire 2), type=20 (STRING=3)
    return _encode_string(1, name) + _encode_string(4, val) + _encode_int(20, 3)


def _make_node_with_attrs(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str,
    attrs: Sequence[bytes] = (),
) -> bytes:
    base = _make_node(op_type, inputs, outputs, name)
    return base + b"".join(_encode_message(5, a) for a in attrs)


def _wrap_onnx_model(
    nodes: Sequence[bytes],
    initializers: Sequence[bytes],
    inputs: Sequence[bytes],
    outputs: Sequence[bytes],
    *,
    ir_version: int = 8,
    opset_version: int = 20,
    graph_name: str = "mlp_test_graph",
) -> bytes:
    graph = b"".join(
        [
            *[_encode_message(1, n) for n in nodes],
            _encode_string(2, graph_name),
            *[_encode_message(5, t) for t in initializers],
            *[_encode_message(11, vi) for vi in inputs],
            *[_encode_message(12, vo) for vo in outputs],
        ]
    )
    opset = _encode_string(1, "") + _encode_int(2, opset_version)
    return (
        _encode_int(1, ir_version)
        + _encode_string(2, "rebot-companion-test")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )


def _reference_gelu(x: np.ndarray) -> np.ndarray:
    xd = np.asarray(x, dtype=np.float64)
    erf_vec = np.vectorize(math.erf, otypes=[np.float64])
    return (0.5 * xd * (1.0 + erf_vec(xd / math.sqrt(2.0)))).astype(np.float32)


def test_rmlp_binary_wire_format_matches_armd_spec() -> None:
    """Exact magic, header fields, activation tags, and little-endian [out_dim, in_dim] layout."""
    # Exact test vector from armd/src/policy_runtime/mlp.rs::tests::mlp_exact_numerical_output_and_activations
    l1 = RmlpLayer(
        in_dim=3,
        out_dim=4,
        activation=RmlpActivation.RELU,
        weights=np.array(
            [
                [1.0, -2.0, 0.5],
                [-1.0, 0.0, 2.0],
                [0.25, 0.5, -0.75],
                [-3.0, -1.0, -2.0],
            ],
            dtype=np.float32,
        ),
        bias=np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float32),
    )
    l2 = RmlpLayer(
        in_dim=4,
        out_dim=2,
        activation=RmlpActivation.TANH,
        weights=np.array(
            [
                [0.5, -0.5, 1.0, 2.0],
                [-1.0, 0.25, 0.5, -0.5],
            ],
            dtype=np.float32,
        ),
        bias=np.array([0.05, -0.1], dtype=np.float32),
    )

    blob = encode_rmlp_bytes([l1, l2])

    expected_bytes = (
        RMLP_MAGIC
        + struct.pack("<I", 2)
        + struct.pack("<IIB", 3, 4, 1)  # tag 1 = Relu
        + struct.pack("<12f", 1.0, -2.0, 0.5, -1.0, 0.0, 2.0, 0.25, 0.5, -0.75, -3.0, -1.0, -2.0)
        + struct.pack("<4f", 0.1, -0.2, 0.3, 0.0)
        + struct.pack("<IIB", 4, 2, 2)  # tag 2 = Tanh
        + struct.pack("<8f", 0.5, -0.5, 1.0, 2.0, -1.0, 0.25, 0.5, -0.5)
        + struct.pack("<2f", 0.05, -0.1)
    )
    assert blob == expected_bytes
    assert blob[:5] == b"RMLP\x01"
    assert struct.unpack_from("<I", blob, 5)[0] == 2

    decoded = decode_rmlp_bytes(blob)
    assert len(decoded) == 2
    assert decoded[0].activation == RmlpActivation.RELU
    assert decoded[1].activation == RmlpActivation.TANH
    np.testing.assert_array_equal(decoded[0].weights, l1.weights)
    np.testing.assert_array_equal(decoded[1].bias, l2.bias)

    x = np.array([1.5, 0.25, -0.5], dtype=np.float32)
    out = eval_rmlp_numpy(decoded, x)
    y0 = math.tanh(0.5 * 0.85 + 1.0 * 1.175 + 0.05)
    y1 = math.tanh(-1.0 * 0.85 + 0.5 * 1.175 - 0.1)
    np.testing.assert_allclose(out, np.array([y0, y1], dtype=np.float32), atol=1e-6)

    # Activation tag mapping check: none=0, relu=1, tanh=2, gelu=3
    for act, tag in [
        (RmlpActivation.NONE, 0),
        (RmlpActivation.RELU, 1),
        (RmlpActivation.TANH, 2),
        (RmlpActivation.GELU, 3),
    ]:
        single = encode_rmlp_bytes(
            [RmlpLayer(1, 1, act, np.array([[1.0]], dtype=np.float32), np.array([0.0], dtype=np.float32))]
        )
        assert single[5 + 4 + 4 + 4] == tag


def test_extract_matmul_add_relu_tanh_gelu_and_gemm_transb() -> None:
    """Tests 2-layer and 3-layer MatMul+Add (Relu/Tanh/Gelu) and Gemm (transB=0/1, non-unit alpha/beta)."""
    rng = np.random.default_rng(42)

    # 1) 3-layer MatMul + Add (including reversed Add(B, mm_out)) with Relu -> Gelu -> Tanh
    w1 = rng.normal(0.0, 0.5, size=(4, 6)).astype(np.float32)
    b1 = rng.normal(0.0, 0.2, size=(6,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.5, size=(6, 5)).astype(np.float32)
    b2 = rng.normal(0.0, 0.2, size=(5,)).astype(np.float32)
    w3 = rng.normal(0.0, 0.5, size=(5, 3)).astype(np.float32)
    b3 = rng.normal(0.0, 0.2, size=(3,)).astype(np.float32)

    onnx_3layer = _wrap_onnx_model(
        nodes=[
            _make_node("MatMul", ["obs", "W1"], ["mm1"], "n_mm1"),
            _make_node("Add", ["mm1", "B1"], ["add1"], "n_add1"),
            _make_node("Relu", ["add1"], ["act1"], "n_relu1"),
            _make_node("MatMul", ["act1", "W2"], ["mm2"], "n_mm2"),
            _make_node("Add", ["B2", "mm2"], ["add2"], "n_add2"),  # reversed Add order
            _make_node("Gelu", ["add2"], ["act2"], "n_gelu2"),
            _make_node("MatMul", ["act2", "W3"], ["mm3"], "n_mm3"),
            _make_node("Add", ["mm3", "B3"], ["add3"], "n_add3"),
            _make_node("Tanh", ["add3"], ["action"], "n_tanh3"),
        ],
        initializers=[
            _make_tensor("W1", w1),
            _make_tensor("B1", b1),
            _make_tensor("W2", w2),
            _make_tensor("B2", b2.reshape(1, 5)),
            _make_tensor("W3", w3),
            _make_tensor("B3", b3),
        ],
        inputs=[_make_value_info("obs", 1, [1, 4])],
        outputs=[_make_value_info("action", 1, [1, 3])],
    )

    art3 = extract_mlp_from_onnx_bytes(onnx_3layer)
    assert len(art3.layers) == 3
    assert [layer.activation for layer in art3.layers] == [
        RmlpActivation.RELU,
        RmlpActivation.GELU,
        RmlpActivation.TANH,
    ]
    assert art3.layers[0].weights.shape == (6, 4)
    np.testing.assert_allclose(art3.layers[0].weights, w1.T)

    x_samples = rng.normal(0.0, 1.5, size=(8, 4)).astype(np.float32)
    h1 = np.maximum(x_samples @ w1 + b1, 0.0)
    h2 = _reference_gelu(h1 @ w2 + b2)
    y_ref = np.tanh(h2 @ w3 + b3).astype(np.float32)
    y_eval = eval_rmlp_numpy(art3, x_samples)
    np.testing.assert_allclose(y_eval, y_ref, atol=1e-5)

    # Round-trip RMLP encode/decode preserves output
    rmlp3 = encode_rmlp_bytes(art3)
    np.testing.assert_allclose(eval_rmlp_numpy(decode_rmlp_bytes(rmlp3), x_samples), y_ref, atol=1e-5)

    # 2) 2-layer Gemm: transB=0 with alpha=0.5, beta=2.0 -> Relu -> transB=1 without bias, alpha=1.25
    gw1 = rng.normal(0.0, 0.5, size=(5, 7)).astype(np.float32)  # [in=5, out=7] (transB=0)
    gb1 = rng.normal(0.0, 0.2, size=(7,)).astype(np.float32)
    gw2 = rng.normal(0.0, 0.5, size=(3, 7)).astype(np.float32)  # [out=3, in=7] (transB=1)

    onnx_gemm = _wrap_onnx_model(
        nodes=[
            _make_node_with_attrs(
                "Gemm",
                ["state", "GW1", "GB1"],
                ["g1"],
                "n_gemm1",
                attrs=[
                    _encode_float_attr("alpha", 0.5),
                    _encode_float_attr("beta", 2.0),
                    _encode_int_attr("transA", 0),
                    _encode_int_attr("transB", 0),
                ],
            ),
            _make_node("Relu", ["g1"], ["g1_relu"], "n_relu"),
            _make_node_with_attrs(
                "Gemm",
                ["g1_relu", "GW2"],
                ["act"],
                "n_gemm2",
                attrs=[
                    _encode_float_attr("alpha", 1.25),
                    _encode_int_attr("transB", 1),
                ],
            ),
        ],
        initializers=[
            _make_tensor("GW1", gw1),
            _make_tensor("GB1", gb1),
            _make_tensor("GW2", gw2),
        ],
        inputs=[_make_value_info("state", 1, [1, 5])],
        outputs=[_make_value_info("act", 1, [1, 3])],
    )

    art_gemm = extract_mlp_from_onnx_bytes(onnx_gemm)
    assert len(art_gemm.layers) == 2
    assert art_gemm.layers[0].activation == RmlpActivation.RELU
    assert art_gemm.layers[1].activation == RmlpActivation.NONE

    xg = rng.normal(0.0, 1.0, size=(6, 5)).astype(np.float32)
    gh1 = np.maximum(0.5 * (xg @ gw1) + 2.0 * gb1, 0.0)
    gy_ref = (1.25 * (gh1 @ gw2.T)).astype(np.float32)
    np.testing.assert_allclose(eval_rmlp_numpy(art_gemm, xg), gy_ref, atol=1e-5)

    # Verify with real onnxruntime when installed
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        pass
    else:
        assert verify_onnx_rmlp_equivalence(onnx_3layer, rmlp3, num_samples=8, atol=1e-5) <= 1e-5
        assert verify_onnx_rmlp_equivalence(onnx_gemm, encode_rmlp_bytes(art_gemm), num_samples=8, atol=1e-5) <= 1e-5


def test_extract_supports_packed_float_data_and_ort_equivalence_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supports proto3 packed dims/float_data and verifies ORT equivalence harness."""
    # Build a TensorProto with packed dims (field 1, wire 2) and packed float_data (field 4, wire 2)
    w = np.array([[1.0, -0.5], [0.25, 2.0]], dtype=np.float32)
    packed_dims = _encode_bytes(1, bytes([2, 2]))
    packed_floats = _encode_bytes(4, np.ascontiguousarray(w, dtype="<f4").tobytes())
    t_w = packed_dims + _encode_int(2, 1) + packed_floats + _encode_string(8, "W")

    onnx_bytes = _wrap_onnx_model(
        nodes=[_make_node("MatMul", ["x", "W"], ["y"], "mm")],
        initializers=[t_w],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
    )
    art = extract_mlp_from_onnx_bytes(onnx_bytes)
    rmlp_bytes = art.to_rmlp_bytes()
    np.testing.assert_allclose(art.layers[0].weights, w.T)

    # Exercise verify_onnx_rmlp_equivalence via fake onnxruntime module
    fake_ort = types.ModuleType("onnxruntime")

    class _FakePort:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSession:
        def __init__(self, model_bytes: bytes, providers: Any = None) -> None:
            assert model_bytes == onnx_bytes

        def get_inputs(self) -> list[_FakePort]:
            return [_FakePort("x")]

        def get_outputs(self) -> list[_FakePort]:
            return [_FakePort("y")]

        def run(self, out_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert out_names == ["y"]
            return [(feed["x"] @ w).astype(np.float32)]

    fake_ort.InferenceSession = _FakeSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    max_diff = verify_onnx_rmlp_equivalence(onnx_bytes, rmlp_bytes, num_samples=8, atol=1e-5, seed=7)
    assert max_diff <= 1e-6


def test_rejects_unsupported_ops_dynamic_shapes_external_data_and_limits() -> None:
    """Negative tests: Conv op, dynamic dim_param, external data_location=1, NaN weight, MAX_DIM, MAX_LAYERS."""
    # 1. Unsupported op: Conv
    conv_onnx = _wrap_onnx_model(
        nodes=[_make_node("Conv", ["x", "W"], ["y"], "n_conv")],
        initializers=[_make_tensor("W", np.ones((2, 2), dtype=np.float32))],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
    )
    with pytest.raises(RmlpExportError, match="Conv"):
        extract_mlp_from_onnx_bytes(conv_onnx)

    # 2. Dynamic / symbolic dimension dim_param="batch"
    dyn_onnx = _wrap_onnx_model(
        nodes=[_make_node("MatMul", ["x", "W"], ["y"], "n_mm")],
        initializers=[_make_tensor("W", np.eye(2, dtype=np.float32))],
        inputs=[_make_value_info("x", 1, ["batch", 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
    )
    with pytest.raises(RmlpExportError, match="batch"):
        extract_mlp_from_onnx_bytes(dyn_onnx)

    # 3. External tensor data (data_location=1)
    ext_tensor = (
        _encode_int(1, 2)
        + _encode_int(1, 2)
        + _encode_int(2, 1)
        + _encode_string(8, "W_ext")
        + _encode_int(14, 1)
    )
    ext_onnx = _wrap_onnx_model(
        nodes=[_make_node("MatMul", ["x", "W_ext"], ["y"], "n_mm")],
        initializers=[ext_tensor],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
    )
    with pytest.raises(RmlpExportError, match="EXTERNAL"):
        extract_mlp_from_onnx_bytes(ext_onnx)

    # 4. NaN weight
    nan_w = np.array([[1.0, float("nan")], [0.0, 1.0]], dtype=np.float32)
    nan_onnx = _wrap_onnx_model(
        nodes=[_make_node("MatMul", ["x", "W"], ["y"], "n_mm")],
        initializers=[_make_tensor("W", nan_w)],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
    )
    with pytest.raises(RmlpExportError, match="non-finite"):
        extract_mlp_from_onnx_bytes(nan_onnx)

    # 5. Exceeding MAX_DIM
    big_dim = MAX_DIM + 1
    big_dim_onnx = _wrap_onnx_model(
        nodes=[_make_node("MatMul", ["x", "W"], ["y"], "n_mm")],
        initializers=[_make_tensor("W", np.zeros((2, big_dim), dtype=np.float32))],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, big_dim])],
    )
    with pytest.raises(RmlpExportError, match="MAX_DIM"):
        extract_mlp_from_onnx_bytes(big_dim_onnx)

    # 6. Exceeding MAX_LAYERS
    layer_nodes: list[bytes] = []
    layer_inits: list[bytes] = []
    prev = "x"
    for i in range(MAX_LAYERS + 1):
        w_name = f"W{i}"
        out_name = "y" if i == MAX_LAYERS else f"h{i}"
        layer_nodes.append(_make_node("MatMul", [prev, w_name], [out_name], f"mm{i}"))
        layer_inits.append(_make_tensor(w_name, np.eye(2, dtype=np.float32)))
        prev = out_name
    too_deep_onnx = _wrap_onnx_model(
        nodes=layer_nodes,
        initializers=layer_inits,
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
    )
    with pytest.raises(RmlpExportError, match="layer count"):
        extract_mlp_from_onnx_bytes(too_deep_onnx)

    # 7. Additional whitelist & structural rejections:
    #    residual skip/branching, unused node, Gemm transA=1, Gelu approximate="tanh", MAX_PARAMS/MAX_MACS
    branch_onnx = _wrap_onnx_model(
        nodes=[
            _make_node("MatMul", ["x", "W1"], ["h1"], "mm1"),
            _make_node("MatMul", ["x", "W2"], ["h2"], "mm2"),
            _make_node("Add", ["h1", "h2"], ["y"], "skip_add"),
        ],
        initializers=[
            _make_tensor("W1", np.eye(2, dtype=np.float32)),
            _make_tensor("W2", np.eye(2, dtype=np.float32)),
        ],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
    )
    with pytest.raises(RmlpExportError, match="Branching"):
        extract_mlp_from_onnx_bytes(branch_onnx)

    unused_onnx = _wrap_onnx_model(
        nodes=[
            _make_node("MatMul", ["x", "W1"], ["y"], "mm1"),
            _make_node("Relu", ["W2"], ["dead"], "dead_relu"),
        ],
        initializers=[
            _make_tensor("W1", np.eye(2, dtype=np.float32)),
            _make_tensor("W2", np.ones((2, 2), dtype=np.float32)),
        ],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
    )
    with pytest.raises(RmlpExportError, match="unused"):
        extract_mlp_from_onnx_bytes(unused_onnx)

    transa_onnx = _wrap_onnx_model(
        nodes=[
            _make_node_with_attrs(
                "Gemm",
                ["x", "W"],
                ["y"],
                "gemm_bad",
                attrs=[_encode_int_attr("transA", 1)],
            )
        ],
        initializers=[_make_tensor("W", np.eye(2, dtype=np.float32))],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
    )
    with pytest.raises(RmlpExportError, match="transA"):
        extract_mlp_from_onnx_bytes(transa_onnx)

    gelu_tanh_onnx = _wrap_onnx_model(
        nodes=[
            _make_node("MatMul", ["x", "W"], ["h"], "mm"),
            _make_node_with_attrs("Gelu", ["h"], ["y"], "gelu_tanh", attrs=[_encode_str_attr("approximate", "tanh")]),
        ],
        initializers=[_make_tensor("W", np.eye(2, dtype=np.float32))],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
    )
    with pytest.raises(RmlpExportError, match="approximate"):
        extract_mlp_from_onnx_bytes(gelu_tanh_onnx)

    # Exceeding MAX_PARAMS via 2 x (1024 x 1024) layers
    w1024 = np.zeros((1024, 1024), dtype=np.float32)
    b1024 = np.zeros((1024,), dtype=np.float32)
    with pytest.raises(RmlpExportError, match="MAX_PARAMS"):
        encode_rmlp_bytes(
            [
                RmlpLayer(1024, 1024, RmlpActivation.NONE, w1024, b1024),
                RmlpLayer(1024, 1024, RmlpActivation.NONE, w1024, b1024),
            ]
        )
    assert MAX_MACS == 4_000_000 and MAX_PARAMS == 2_000_000


def test_export_rmlp_for_policy_dir_preserves_onnx_and_returns_provenance(tmp_path: Path) -> None:
    """End-to-end directory export preserves model.onnx, decodes cleanly, and returns provenance."""
    pol_dir = scaffold_onnx_policy(
        tmp_path / "mlp_pol",
        policy_id="mlp_pol",
        action_dim=7,
        robot="b601dm",
        joint_names=_joint_names(7),
    )

    rng = np.random.default_rng(99)
    w1 = rng.normal(0.0, 0.3, size=(7, 16)).astype(np.float32)
    b1 = rng.normal(0.0, 0.1, size=(16,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.3, size=(16, 7)).astype(np.float32)
    b2 = rng.normal(0.0, 0.1, size=(7,)).astype(np.float32)

    onnx_bytes = _wrap_onnx_model(
        nodes=[
            _make_node("MatMul", ["observation.state", "W1"], ["mm1"], "n_mm1"),
            _make_node("Add", ["mm1", "B1"], ["add1"], "n_add1"),
            _make_node("Relu", ["add1"], ["relu1"], "n_relu1"),
            _make_node("MatMul", ["relu1", "W2"], ["mm2"], "n_mm2"),
            _make_node("Add", ["mm2", "B2"], ["action"], "n_add2"),
        ],
        initializers=[
            _make_tensor("W1", w1),
            _make_tensor("B1", b1),
            _make_tensor("W2", w2),
            _make_tensor("B2", b2),
        ],
        inputs=[_make_value_info("observation.state", 1, [1, 7])],
        outputs=[_make_value_info("action", 1, [1, 7])],
    )
    onnx_path = pol_dir / "model.onnx"
    onnx_path.write_bytes(onnx_bytes)
    policy_json_before = (pol_dir / "policy.json").read_bytes()

    prov = export_rmlp_for_policy_dir(pol_dir)

    assert onnx_path.is_file()
    assert onnx_path.read_bytes() == onnx_bytes
    assert (pol_dir / "policy.json").read_bytes() == policy_json_before

    rmlp_path = pol_dir / "model.rmlp"
    assert rmlp_path.is_file()
    rmlp_bytes = rmlp_path.read_bytes()

    assert prov["rmlp_file"] == "model.rmlp"
    assert prov["rmlp_sha256"] == hashlib.sha256(rmlp_bytes).hexdigest()
    assert prov["source_onnx_sha256"] == hashlib.sha256(onnx_bytes).hexdigest()
    assert prov["converter_version"] == CONVERTER_VERSION
    assert prov["input_dim"] == 7
    assert prov["output_dim"] == 7
    assert prov["num_layers"] == 2
    assert prov["max_abs_diff"] is None or prov["max_abs_diff"] <= 1e-5

    decoded = decode_rmlp_bytes(rmlp_bytes)
    assert len(decoded) == 2
    x = rng.normal(0.0, 1.0, size=(1, 7)).astype(np.float32)
    ref = (np.maximum(x @ w1 + b1, 0.0) @ w2 + b2).astype(np.float32)
    np.testing.assert_allclose(eval_rmlp_numpy(decoded, x), ref, atol=1e-5)

    # Disallow overwriting model.onnx or policy.json via out_name
    with pytest.raises(RmlpExportError, match="overwrite"):
        export_rmlp_for_policy_dir(pol_dir, out_name="model.onnx")
    with pytest.raises(RmlpExportError, match="overwrite"):
        export_rmlp_for_policy_dir(pol_dir, out_name="policy.json")
    assert json.loads((pol_dir / "policy.json").read_text(encoding="utf-8"))["model_file"] == "model.onnx"


def test_eval_rmlp_numpy_matches_armd_accumulation_order_cancellation() -> None:
    """Float32 accumulation starts at bias[o] and adds w[o, i] * x[i] in input order."""
    layer = RmlpLayer(
        in_dim=2,
        out_dim=1,
        activation=RmlpActivation.NONE,
        weights=np.array([[-1e8, 1.0]], dtype=np.float32),
        bias=np.array([1e8], dtype=np.float32),
    )
    out_1d = eval_rmlp_numpy([layer], np.array([1.0, 1.0], dtype=np.float32))
    out_2d = eval_rmlp_numpy([layer], np.array([[1.0, 1.0]], dtype=np.float32))
    assert out_1d.shape == (1,)
    assert out_2d.shape == (1, 1)
    assert float(out_1d[0]) == 1.0
    assert float(out_2d[0, 0]) == 1.0


def test_export_rmlp_protects_symlinked_policy_json(tmp_path: Path) -> None:
    """Symlinked policy.json targets inside policy_dir cannot be overwritten via out_name."""
    pol_dir = scaffold_onnx_policy(
        tmp_path / "sym_pol",
        policy_id="sym_pol",
        action_dim=4,
        robot="b601dm",
        joint_names=_joint_names(4),
    )
    real_policy = pol_dir / "real_policy.json"
    policy_link = pol_dir / "policy.json"
    real_policy.write_bytes(policy_link.read_bytes())
    policy_link.unlink()
    policy_link.symlink_to(real_policy.name)

    onnx_bytes = _wrap_onnx_model(
        nodes=[_make_node("MatMul", ["observation.state", "W"], ["action"], "mm")],
        initializers=[_make_tensor("W", np.eye(4, dtype=np.float32))],
        inputs=[_make_value_info("observation.state", 1, [1, 4])],
        outputs=[_make_value_info("action", 1, [1, 4])],
    )
    (pol_dir / "model.onnx").write_bytes(onnx_bytes)
    expected_bytes = real_policy.read_bytes()

    with pytest.raises(RmlpExportError, match="overwrite"):
        export_rmlp_for_policy_dir(pol_dir, out_name="real_policy.json")
    with pytest.raises(RmlpExportError, match="overwrite"):
        export_rmlp_for_policy_dir(pol_dir, out_name="policy.json")
    assert real_policy.read_bytes() == expected_bytes


def test_extract_rejects_repeated_1024x1024_initializer_before_materializing() -> None:
    """Reusing one 1024x1024 weight across multiple layers fails on cumulative budget without OOM."""
    w_big = np.zeros((1024, 1024), dtype=np.float32)
    nodes = [
        _make_node("MatMul", ["x", "W"], ["h1"], "mm1"),
        _make_node("MatMul", ["h1", "W"], ["h2"], "mm2"),
        _make_node("MatMul", ["h2", "W"], ["h3"], "mm3"),
        _make_node("MatMul", ["h3", "W"], ["y"], "mm4"),
    ]
    onnx_bytes = _wrap_onnx_model(
        nodes=nodes,
        initializers=[_make_tensor("W", w_big)],
        inputs=[_make_value_info("x", 1, [1, 1024])],
        outputs=[_make_value_info("y", 1, [1, 1024])],
    )
    with pytest.raises(RmlpExportError, match="MAX_PARAMS"):
        extract_mlp_from_onnx_bytes(onnx_bytes)


def test_opset_validation_rejects_gelu_opset13_and_accepts_opset20() -> None:
    """Gelu requires opset >= 20; standard ops require opset >= 7 and valid default opset_import."""
    w = np.eye(2, dtype=np.float32)
    nodes = [
        _make_node("MatMul", ["x", "W"], ["h"], "mm"),
        _make_node("Gelu", ["h"], ["y"], "gelu"),
    ]
    gelu_13 = _wrap_onnx_model(
        nodes=nodes,
        initializers=[_make_tensor("W", w)],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
        opset_version=13,
    )
    with pytest.raises(RmlpExportError, match="opset >= 20"):
        extract_mlp_from_onnx_bytes(gelu_13)

    gelu_20 = _wrap_onnx_model(
        nodes=nodes,
        initializers=[_make_tensor("W", w)],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
        opset_version=20,
    )
    art = extract_mlp_from_onnx_bytes(gelu_20)
    assert art.layers[0].activation == RmlpActivation.GELU

    # Ops like MatMul require opset >= 7
    matmul_6 = _wrap_onnx_model(
        nodes=[_make_node("MatMul", ["x", "W"], ["y"], "mm")],
        initializers=[_make_tensor("W", w)],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
        opset_version=6,
    )
    with pytest.raises(RmlpExportError, match="opset >= 7"):
        extract_mlp_from_onnx_bytes(matmul_6)

    # Missing opset_import is rejected
    graph_only = _encode_message(
        7,
        b"".join(
            [
                _encode_message(1, _make_node("MatMul", ["x", "W"], ["y"], "mm")),
                _encode_message(5, _make_tensor("W", w)),
                _encode_message(11, _make_value_info("x", 1, [1, 2])),
                _encode_message(12, _make_value_info("y", 1, [1, 2])),
            ]
        ),
    )
    with pytest.raises(RmlpExportError, match="opset_import"):
        extract_mlp_from_onnx_bytes(graph_only)


def test_rmlp_layer_immutable_snapshots_and_encode_revalidation() -> None:
    """RmlpLayer copies and freezes weights/bias; encode_rmlp_bytes revalidates mutated fields."""
    w_src = np.array([[1.0, 2.0]], dtype=np.float32)
    b_src = np.array([0.5], dtype=np.float32)
    layer = RmlpLayer(2, 1, RmlpActivation.NONE, w_src, b_src)

    assert layer.weights.flags.writeable is False
    assert layer.bias.flags.writeable is False

    w_src[0, 0] = 999.0
    b_src[0] = -999.0
    assert float(layer.weights[0, 0]) == 1.0
    assert float(layer.bias[0]) == 0.5

    with pytest.raises(ValueError):
        layer.weights[0, 0] = 0.0
    with pytest.raises(ValueError):
        layer.bias[0] = 0.0

    # Even if an internal field were forcefully replaced, encode_rmlp_bytes revalidates
    bad_layer = RmlpLayer(
        2,
        1,
        RmlpActivation.NONE,
        np.array([[1.0, 2.0]], dtype=np.float32),
        np.array([0.5], dtype=np.float32),
    )
    object.__setattr__(bad_layer, "weights", np.array([[float("nan"), 2.0]], dtype=np.float32))
    with pytest.raises(RmlpExportError, match="non-finite"):
        encode_rmlp_bytes([bad_layer])


def test_extract_accepts_broadcast_1x1_bias_for_multi_output_layer() -> None:
    """Broadcastable [1, 1] bias initializers expand across out_dim > 1 for Add and Gemm."""
    w = np.array([[1.0, 0.0, -1.0, 2.0], [0.5, 1.5, 0.0, -0.5]], dtype=np.float32)
    b_1x1 = np.array([[0.25]], dtype=np.float32)

    onnx_add = _wrap_onnx_model(
        nodes=[
            _make_node("MatMul", ["x", "W"], ["mm"], "mm"),
            _make_node("Add", ["mm", "B"], ["y"], "add"),
        ],
        initializers=[_make_tensor("W", w), _make_tensor("B", b_1x1)],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 4])],
    )
    art_add = extract_mlp_from_onnx_bytes(onnx_add)
    assert art_add.layers[0].bias.shape == (4,)
    np.testing.assert_allclose(art_add.layers[0].bias, np.full((4,), 0.25, dtype=np.float32))

    x = np.array([[2.0, -4.0]], dtype=np.float32)
    np.testing.assert_allclose(eval_rmlp_numpy(art_add, x), (x @ w + 0.25).astype(np.float32), atol=1e-6)

    onnx_gemm = _wrap_onnx_model(
        nodes=[
            _make_node_with_attrs(
                "Gemm",
                ["x", "W", "B"],
                ["y"],
                "gemm",
                attrs=[_encode_float_attr("beta", 2.0)],
            ),
        ],
        initializers=[_make_tensor("W", w), _make_tensor("B", b_1x1)],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 4])],
    )
    art_gemm = extract_mlp_from_onnx_bytes(onnx_gemm)
    np.testing.assert_allclose(art_gemm.layers[0].bias, np.full((4,), 0.5, dtype=np.float32))
    np.testing.assert_allclose(eval_rmlp_numpy(art_gemm, x), (x @ w + 0.5).astype(np.float32), atol=1e-6)


def test_boundary_probe_inputs_cover_zeros_and_range_endpoints() -> None:
    from rebot_companion.rmlp_export import boundary_probe_inputs

    rad = boundary_probe_inputs({"unit_mode": "rad", "inputs": {"state": {"shape": [1, 7]}}}, 7)
    assert rad.dtype == np.float32 and rad.shape[1] == 7
    assert np.any(np.all(rad == 0.0, axis=1))  # zeros
    assert np.any(np.all(np.isclose(rad, -np.pi), axis=1)) and np.any(np.all(np.isclose(rad, np.pi), axis=1))
    for i in range(7):  # each joint alone at both endpoints
        for end in (-np.pi, np.pi):
            want = np.zeros(7, dtype=np.float32)
            want[i] = end
            assert np.any(np.all(np.isclose(rad, want), axis=1))
    assert rad.shape[0] <= 3 + 2 * 7

    norm = {
        "unit_mode": "so101_norm",
        "inputs": {"state": {"shape": [1, 6]}},
        "normalization": {"state_mean": [0.0] * 5 + [50.0], "state_std": [50.0] * 5 + [25.0]},
    }
    probes = boundary_probe_inputs(norm, 8)  # two extra inputs beyond the state stay 0
    assert probes.shape[1] == 8 and np.all(probes[:, 6:] == 0.0)
    assert np.any(np.all(np.isclose(probes[:, :6], [-2.0] * 5 + [-2.0]), axis=1))  # arm -100, gripper 0
    assert np.any(np.all(np.isclose(probes[:, :6], [2.0] * 5 + [2.0]), axis=1))  # arm 100, gripper 100


def test_verify_checks_extra_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    """Extra probe rows go through ORT too; a mismatch that only shows at an endpoint is caught."""
    w = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    t_w = _make_tensor("W", w)
    onnx_bytes = _wrap_onnx_model(
        nodes=[_make_node("MatMul", ["x", "W"], ["y"], "mm")],
        initializers=[t_w],
        inputs=[_make_value_info("x", 1, [1, 2])],
        outputs=[_make_value_info("y", 1, [1, 2])],
    )
    rmlp_bytes = extract_mlp_from_onnx_bytes(onnx_bytes).to_rmlp_bytes()
    seen: list[np.ndarray] = []
    fake_ort = types.ModuleType("onnxruntime")

    class _Port:
        def __init__(self, name: str) -> None:
            self.name = name

    class _Session:
        def __init__(self, model_bytes: bytes, providers: Any = None) -> None:
            pass

        def get_inputs(self) -> list[_Port]:
            return [_Port("x")]

        def get_outputs(self) -> list[_Port]:
            return [_Port("y")]

        def run(self, out_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            x = feed["x"]
            seen.append(x.copy())
            y = x @ w
            return [np.where(np.abs(x) >= 3.0, y + 1.0, y).astype(np.float32)]  # wrong only near +-pi

    fake_ort.InferenceSession = _Session  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    assert verify_onnx_rmlp_equivalence(onnx_bytes, rmlp_bytes, num_samples=2, seed=1) <= 1e-6
    from rebot_companion.rmlp_export import boundary_probe_inputs

    with pytest.raises(RmlpExportError, match="equivalence check failed"):
        verify_onnx_rmlp_equivalence(onnx_bytes, rmlp_bytes, num_samples=2, extra_samples=boundary_probe_inputs({}, 2))
    with pytest.raises(RmlpExportError, match="extra_samples"):
        verify_onnx_rmlp_equivalence(onnx_bytes, rmlp_bytes, extra_samples=np.zeros((1, 3)))


def test_export_requested_verification_without_ort_keeps_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rebot_companion.rmlp_export as rmlp_mod

    pol_dir = scaffold_onnx_policy(
        tmp_path / "pol",
        policy_id="pol",
        action_dim=7,
        robot="b601dm",
        joint_names=_joint_names(7),
    )
    w = np.eye(7, dtype=np.float32)
    (pol_dir / "model.onnx").write_bytes(
        _wrap_onnx_model(
            nodes=[_make_node("MatMul", ["observation.state", "W"], ["action"], "mm")],
            initializers=[_make_tensor("W", w)],
            inputs=[_make_value_info("observation.state", 1, [1, 7])],
            outputs=[_make_value_info("action", 1, [1, 7])],
        )
    )
    (pol_dir / "model.rmlp").write_bytes(b"previous artifact")
    monkeypatch.setattr(rmlp_mod, "_is_ort_available", lambda: False)
    with pytest.raises(RmlpExportError, match="onnxruntime is not installed"):
        export_rmlp_for_policy_dir(pol_dir)
    assert (pol_dir / "model.rmlp").read_bytes() == b"previous artifact"
    prov = export_rmlp_for_policy_dir(pol_dir, verify_ort=False)  # explicit opt-out still exports
    assert prov["max_abs_diff"] is None
    assert (pol_dir / "model.rmlp").read_bytes() != b"previous artifact"


def _make_video_embedding_policy_dir(base: Path) -> tuple[Path, Path, Path]:
    pol_dir = scaffold_onnx_policy(
        base,
        policy_id="vid_emb_pol",
        action_dim=7,
        robot="b601dm",
        joint_names=_joint_names(7),
    )
    pj = json.loads((pol_dir / "policy.json").read_text(encoding="utf-8"))
    pj["vision"] = {
        "source": "video_embedding",
        "layout": "embedding_v1",
        "embedding_dim": 8,
        "history_len": 4,
        "max_staleness_ms": 300,
        "max_window_span_ms": 700,
    }
    pj["inputs"]["state"]["shape"] = [1, 7]
    (pol_dir / "policy.json").write_text(json.dumps(pj, indent=2) + "\n", encoding="utf-8")

    w = np.eye(39, 7, dtype=np.float32)
    (pol_dir / "model.onnx").write_bytes(
        _wrap_onnx_model(
            nodes=[_make_node("MatMul", ["observation.state", "W"], ["action"], "mm")],
            initializers=[_make_tensor("W", w)],
            inputs=[_make_value_info("observation.state", 1, [1, 39])],
            outputs=[_make_value_info("action", 1, [1, 7])],
        )
    )
    enc_path = pol_dir / "encoder.onnx"
    enc_path.write_bytes(b"dummy-encoder-onnx")
    prep_path = pol_dir / "preprocess.json"
    prep_path.write_text('{"size": [224, 224]}', encoding="utf-8")
    return pol_dir, enc_path, prep_path


def test_export_rmlp_restores_existing_rmlp_on_policy_json_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os as _os

    pol_dir, enc_path, prep_path = _make_video_embedding_policy_dir(tmp_path / "existing_pair")
    orig_rmlp = b"original-rmlp-bytes-v1"
    (pol_dir / "model.rmlp").write_bytes(orig_rmlp)
    orig_pj = (pol_dir / "policy.json").read_bytes()

    real_replace = _os.replace

    def _fail_pj_replace(src: Any, dst: Any) -> None:
        if Path(dst).name == "policy.json":
            raise OSError("simulated policy.json replace failure")
        real_replace(src, dst)

    monkeypatch.setattr(_os, "replace", _fail_pj_replace)
    with pytest.raises(OSError, match="simulated policy.json replace failure"):
        export_rmlp_for_policy_dir(
            pol_dir,
            encoder_path=enc_path,
            preprocess_path=prep_path,
            verify_ort=False,
        )

    assert (pol_dir / "model.rmlp").read_bytes() == orig_rmlp
    assert (pol_dir / "policy.json").read_bytes() == orig_pj
    assert not any(p.name.startswith(".") for p in pol_dir.iterdir())


def test_export_rmlp_removes_fresh_rmlp_on_policy_json_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os as _os

    pol_dir, enc_path, prep_path = _make_video_embedding_policy_dir(tmp_path / "fresh_pair")
    orig_pj = (pol_dir / "policy.json").read_bytes()
    assert not (pol_dir / "model.rmlp").exists()

    real_replace = _os.replace

    def _fail_pj_replace(src: Any, dst: Any) -> None:
        if Path(dst).name == "policy.json":
            raise OSError("simulated fresh policy.json replace failure")
        real_replace(src, dst)

    monkeypatch.setattr(_os, "replace", _fail_pj_replace)
    with pytest.raises(OSError, match="simulated fresh policy.json replace failure"):
        export_rmlp_for_policy_dir(
            pol_dir,
            encoder_path=enc_path,
            preprocess_path=prep_path,
            verify_ort=False,
        )

    assert not (pol_dir / "model.rmlp").exists()
    assert (pol_dir / "policy.json").read_bytes() == orig_pj
    assert not any(p.name.startswith(".") for p in pol_dir.iterdir())


def test_export_rmlp_retains_backup_when_restore_also_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os as _os

    pol_dir, enc_path, prep_path = _make_video_embedding_policy_dir(tmp_path / "restore_fail")
    orig_rmlp = b"original-rmlp-bytes-v2"
    (pol_dir / "model.rmlp").write_bytes(orig_rmlp)

    real_replace = _os.replace

    def _fail_pj_and_restore(src: Any, dst: Any) -> None:
        dst_path = Path(dst)
        src_path = Path(src)
        if dst_path.name == "policy.json":
            raise OSError("simulated policy.json failure")
        if dst_path.name == "model.rmlp" and ".bak-" in src_path.name:
            raise OSError("simulated restore failure")
        real_replace(src, dst)

    monkeypatch.setattr(_os, "replace", _fail_pj_and_restore)
    with pytest.raises(RmlpExportError, match=r"recovery copy retained at .*\.model\.rmlp\.bak-") as exc_info:
        export_rmlp_for_policy_dir(
            pol_dir,
            encoder_path=enc_path,
            preprocess_path=prep_path,
            verify_ort=False,
        )

    bak_files = list(pol_dir.glob(".model.rmlp.bak-*"))
    assert len(bak_files) == 1
    assert str(bak_files[0]) in str(exc_info.value)
    assert bak_files[0].read_bytes() == orig_rmlp
    assert list(pol_dir.glob("*.tmp-*")) == []


def test_r1_m10_cross_process_export_lock_serializes_concurrent_writers(tmp_path: Path) -> None:
    import subprocess

    pol_dir, enc_path, prep_path = _make_video_embedding_policy_dir(tmp_path / "concurrent_pair")
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from rebot_companion.rmlp_export import export_rmlp_for_policy_dir\n"
        "prov = export_rmlp_for_policy_dir("
        "Path(sys.argv[1]), encoder_path=Path(sys.argv[2]), preprocess_path=Path(sys.argv[3]), verify_ort=False)\n"
        "print(json.dumps(prov))\n"
    )
    p1 = subprocess.Popen(
        [sys.executable, "-c", script, str(pol_dir), str(enc_path), str(prep_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", script, str(pol_dir), str(enc_path), str(prep_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out1, err1 = p1.communicate(timeout=15)
    out2, err2 = p2.communicate(timeout=15)
    assert p1.returncode == 0, err1
    assert p2.returncode == 0, err2

    prov1 = json.loads(out1)
    prov2 = json.loads(out2)
    actual_rmlp = (pol_dir / "model.rmlp").read_bytes()
    actual_sha = hashlib.sha256(actual_rmlp).hexdigest()
    assert prov1["rmlp_sha256"] == actual_sha
    assert prov2["rmlp_sha256"] == actual_sha
    pj = json.loads((pol_dir / "policy.json").read_text(encoding="utf-8"))
    assert pj["vision"]["encoder_artifact_sha256"] == hashlib.sha256(enc_path.read_bytes()).hexdigest()
    assert pj["vision"]["preprocess_config_sha256"] == hashlib.sha256(prep_path.read_bytes()).hexdigest()
    assert not any(p.name.startswith(".") for p in pol_dir.iterdir())


def test_r1_m11_unlink_failure_during_fresh_rollback_raises_rmlp_export_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os as _os

    pol_dir, enc_path, prep_path = _make_video_embedding_policy_dir(tmp_path / "unlink_fail")
    real_replace = _os.replace
    real_unlink = Path.unlink

    def _fail_pj_replace(src: Any, dst: Any) -> None:
        if Path(dst).name == "policy.json":
            raise OSError("simulated policy.json replace failure")
        real_replace(src, dst)

    def _fail_rmlp_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name == "model.rmlp":
            raise OSError("simulated model.rmlp unlink failure")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(_os, "replace", _fail_pj_replace)
    monkeypatch.setattr(Path, "unlink", _fail_rmlp_unlink)
    with pytest.raises(
        RmlpExportError,
        match=(
            r"simulated policy\.json replace failure.*"
            r"simulated model\.rmlp unlink failure.*"
            r"inconsistent model retained"
        ),
    ):
        export_rmlp_for_policy_dir(
            pol_dir,
            encoder_path=enc_path,
            preprocess_path=prep_path,
            verify_ort=False,
        )


def test_r1_m01_export_dir_lock_registry_is_bounded_after_completion(tmp_path: Path) -> None:
    import rebot_companion.rmlp_export as rmlp_mod

    for i in range(4):
        pol_dir, enc_path, prep_path = _make_video_embedding_policy_dir(tmp_path / f"dir_{i}")
        export_rmlp_for_policy_dir(
            pol_dir,
            encoder_path=enc_path,
            preprocess_path=prep_path,
            verify_ort=False,
        )
    assert len(rmlp_mod._EXPORT_DIR_LOCKS) == 0


def test_r2_m7_concurrent_exports_with_different_encoders_serialize_and_reject_second(
    tmp_path: Path,
) -> None:
    import threading

    pol_dir, enc1_path, prep_path = _make_video_embedding_policy_dir(tmp_path / "concurrent_diff")
    enc2_path = tmp_path / "encoder_alt.onnx"
    enc2_path.write_bytes(b"alternative-encoder-onnx-bytes")

    barrier = threading.Barrier(2)
    results: list[tuple[str, dict[str, Any] | None, BaseException | None]] = []
    results_lock = threading.Lock()

    def _run(tag: str, enc: Path) -> None:
        barrier.wait(timeout=5.0)
        try:
            prov = export_rmlp_for_policy_dir(
                pol_dir,
                encoder_path=enc,
                preprocess_path=prep_path,
                verify_ort=False,
            )
            with results_lock:
                results.append((tag, prov, None))
        except BaseException as exc:
            with results_lock:
                results.append((tag, None, exc))

    t1 = threading.Thread(target=_run, args=("enc1", enc1_path))
    t2 = threading.Thread(target=_run, args=("enc2", enc2_path))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert len(results) == 2
    successes = [(tag, prov) for tag, prov, exc in results if exc is None]
    failures = [(tag, exc) for tag, prov, exc in results if exc is not None]
    assert len(successes) == 1
    assert len(failures) == 1
    win_tag, win_prov = successes[0]
    assert win_prov is not None
    _, fail_exc = failures[0]
    assert isinstance(fail_exc, RmlpExportError)
    assert "does not match supplied encoder_path" in str(fail_exc)

    expected_enc_path = enc1_path if win_tag == "enc1" else enc2_path
    expected_enc_sha = hashlib.sha256(expected_enc_path.read_bytes()).hexdigest()
    pj = json.loads((pol_dir / "policy.json").read_text(encoding="utf-8"))
    assert pj["vision"]["encoder_artifact_sha256"] == expected_enc_sha
    assert win_prov["encoder_artifact_sha256"] == expected_enc_sha
    assert hashlib.sha256((pol_dir / "model.rmlp").read_bytes()).hexdigest() == win_prov["rmlp_sha256"]
    assert not any(p.name.startswith(".") for p in pol_dir.iterdir())


def test_export_rmlp_rollback_preserves_original_mode_and_best_effort_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os as _os
    import stat

    pol_dir, enc_path, prep_path = _make_video_embedding_policy_dir(tmp_path / "mode_owner_restore")
    rmlp_path = pol_dir / "model.rmlp"
    orig_rmlp = b"original-rmlp-bytes-mode-test"
    rmlp_path.write_bytes(orig_rmlp)
    _os.chmod(rmlp_path, 0o644)
    orig_stat = rmlp_path.stat()
    assert stat.S_IMODE(orig_stat.st_mode) == 0o644

    real_replace = _os.replace
    chown_calls: list[tuple[int, int]] = []

    def _fail_pj_replace(src: Any, dst: Any) -> None:
        if Path(dst).name == "policy.json":
            raise OSError("simulated policy.json replace failure")
        real_replace(src, dst)

    def _mock_chown_eperm(*args: Any) -> None:
        # Both fchown(fd, uid, gid) and chown(path, uid, gid) pass (uid, gid) as args[1:3]
        chown_calls.append((int(args[1]), int(args[2])))
        raise PermissionError("simulated non-root EPERM on chown")

    monkeypatch.setattr(_os, "replace", _fail_pj_replace)
    if hasattr(_os, "fchown"):
        monkeypatch.setattr(_os, "fchown", _mock_chown_eperm)
    if hasattr(_os, "chown"):
        monkeypatch.setattr(_os, "chown", _mock_chown_eperm)

    with pytest.raises(OSError, match="simulated policy.json replace failure"):
        export_rmlp_for_policy_dir(
            pol_dir,
            encoder_path=enc_path,
            preprocess_path=prep_path,
            verify_ort=False,
        )

    assert rmlp_path.read_bytes() == orig_rmlp
    assert stat.S_IMODE(rmlp_path.stat().st_mode) == 0o644
    assert chown_calls == [(orig_stat.st_uid, orig_stat.st_gid)]
    assert not any(p.name.startswith(".") for p in pol_dir.iterdir())
