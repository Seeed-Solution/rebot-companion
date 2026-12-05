"""Whitelist ONNX MLP -> ``RMLP\\x01`` converter, evaluator, and equivalence verifier.

Converts pure-MLP ONNX models (``MatMul`` + optional ``Add``, or ``Gemm``, with optional
``Relu`` / ``Tanh`` / ``Gelu`` activations) into ``armd``'s zero-dependency binary
``RMLP\\x01`` format without requiring ``onnx`` or ``torch``.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import stat
import struct
import tempfile
import threading

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from .onnx_policy import (
    EMBEDDING_V1_LAYOUT,
    TOP1_BOX_NORM_V1_LAYOUT,
    VIDEO_EMBEDDING_SOURCE,
    validate_chunking_spec,
    validate_vision_spec,
)
from .release_gate import ReleaseGateError, _resolve_policy_dir_files, reject_external_onnx_data

RMLP_MAGIC = b"RMLP\x01"
MAX_LAYERS = 16
MAX_DIM = 1024
MAX_PARAMS = 2_000_000
MAX_MACS = 4_000_000
CONVERTER_VERSION = "rmlp-export/v1"

_ONNX_FLOAT = 1
_MAX_PROTO_DEPTH = 32
_WHITELISTED_OPS = frozenset({"MatMul", "Add", "Gemm", "Relu", "Tanh", "Gelu"})
_ACTIVATION_OPS = frozenset({"Relu", "Tanh", "Gelu"})
_MIN_OPSET_BY_OP: dict[str, int] = {
    "MatMul": 7,
    "Add": 7,
    "Relu": 7,
    "Tanh": 7,
    "Gemm": 7,
    "Gelu": 20,
}


class RmlpExportError(RuntimeError):
    """Raised when an ONNX graph or RMLP artifact violates the whitelist or wire contract."""


class RmlpActivation(str, Enum):
    """Supported per-layer activations matching ``armd::policy_runtime::mlp::Activation``."""

    NONE = "none"
    RELU = "relu"
    TANH = "tanh"
    GELU = "gelu"


_ACTIVATION_TO_TAG: dict[str, int] = {
    "none": 0,
    "identity": 0,
    "linear": 0,
    "relu": 1,
    "tanh": 2,
    "gelu": 3,
}

_TAG_TO_ACTIVATION: dict[int, RmlpActivation] = {
    0: RmlpActivation.NONE,
    1: RmlpActivation.RELU,
    2: RmlpActivation.TANH,
    3: RmlpActivation.GELU,
}

_OP_TO_ACTIVATION: dict[str, RmlpActivation] = {
    "Relu": RmlpActivation.RELU,
    "Tanh": RmlpActivation.TANH,
    "Gelu": RmlpActivation.GELU,
}


def _normalize_activation(act: RmlpActivation | str | int) -> RmlpActivation:
    if isinstance(act, RmlpActivation):
        return act
    if isinstance(act, int) and not isinstance(act, bool):
        if act not in _TAG_TO_ACTIVATION:
            raise RmlpExportError(f"Unknown RMLP activation tag {act}; expected 0..3")
        return _TAG_TO_ACTIVATION[act]
    if isinstance(act, str):
        key = act.strip().lower()
        if key in _ACTIVATION_TO_TAG:
            return _TAG_TO_ACTIVATION[_ACTIVATION_TO_TAG[key]]
    raise RmlpExportError(f"Unknown RMLP activation {act!r}; expected none, relu, tanh, or gelu")


def _activation_tag(act: RmlpActivation | str | int) -> int:
    return _ACTIVATION_TO_TAG[_normalize_activation(act).value]


@dataclass(frozen=True)
class RmlpLayer:
    """Single dense layer in ``armd`` row-major ``[out_dim, in_dim]`` layout."""

    in_dim: int
    out_dim: int
    activation: RmlpActivation
    weights: np.ndarray
    bias: np.ndarray

    def __post_init__(self) -> None:
        if isinstance(self.in_dim, bool) or not isinstance(self.in_dim, int) or self.in_dim <= 0:
            raise RmlpExportError(f"Layer in_dim must be a positive int, got {self.in_dim!r}")
        if isinstance(self.out_dim, bool) or not isinstance(self.out_dim, int) or self.out_dim <= 0:
            raise RmlpExportError(f"Layer out_dim must be a positive int, got {self.out_dim!r}")

        norm_act = _normalize_activation(self.activation)
        object.__setattr__(self, "activation", norm_act)

        w = np.array(self.weights, dtype=np.float32, copy=True, order="C")
        if w.shape == (self.out_dim * self.in_dim,):
            w = w.reshape((self.out_dim, self.in_dim))
        if w.shape != (self.out_dim, self.in_dim):
            raise RmlpExportError(
                f"Layer weights shape {w.shape} does not match ({self.out_dim}, {self.in_dim})"
            )
        if not np.all(np.isfinite(w)):
            raise RmlpExportError("Layer weights contain non-finite values")
        w.setflags(write=False)

        b = np.array(self.bias, dtype=np.float32, copy=True, order="C").reshape(-1)
        if b.shape != (self.out_dim,):
            raise RmlpExportError(f"Layer bias length {b.shape[0]} does not match out_dim {self.out_dim}")
        if not np.all(np.isfinite(b)):
            raise RmlpExportError("Layer bias contains non-finite values")
        b.setflags(write=False)

        object.__setattr__(self, "weights", w)
        object.__setattr__(self, "bias", b)


@dataclass(frozen=True)
class RmlpArtifact:
    """Validated MLP extracted from a whitelisted ONNX model."""

    layers: tuple[RmlpLayer, ...]
    input_name: str
    output_name: str
    input_dim: int
    output_dim: int
    total_params: int
    total_macs: int
    source_onnx_sha256: str

    def to_rmlp_bytes(self) -> bytes:
        """Encode extracted layers into ``RMLP\\x01`` binary wire bytes."""
        return encode_rmlp_bytes(self.layers)


def _validate_layer_sequence(layers_or_artifact: RmlpArtifact | Sequence[RmlpLayer]) -> tuple[RmlpLayer, ...]:
    raw_layers = layers_or_artifact.layers if isinstance(layers_or_artifact, RmlpArtifact) else layers_or_artifact
    if not isinstance(raw_layers, Sequence) or isinstance(raw_layers, (bytes, bytearray, str)):
        raise RmlpExportError(f"Expected a sequence of RmlpLayer, got {type(layers_or_artifact).__name__}")
    layers = tuple(raw_layers)
    if not layers or len(layers) > MAX_LAYERS:
        raise RmlpExportError(f"MLP layer count {len(layers)} must be in 1..=MAX_LAYERS ({MAX_LAYERS})")

    total_params = 0
    total_macs = 0
    for idx, layer in enumerate(layers):
        if not isinstance(layer, RmlpLayer):
            raise RmlpExportError(f"Layer {idx} must be RmlpLayer, got {type(layer).__name__}")
        if layer.in_dim <= 0 or layer.in_dim > MAX_DIM or layer.out_dim <= 0 or layer.out_dim > MAX_DIM:
            raise RmlpExportError(
                f"Layer {idx} dims ({layer.in_dim}, {layer.out_dim}) must be in 1..=MAX_DIM ({MAX_DIM})"
            )
        if idx > 0 and layer.in_dim != layers[idx - 1].out_dim:
            raise RmlpExportError(
                f"Layer {idx} in_dim ({layer.in_dim}) does not match previous out_dim ({layers[idx - 1].out_dim})"
            )
        macs = layer.in_dim * layer.out_dim
        total_macs += macs
        total_params += macs + layer.out_dim
        if total_params > MAX_PARAMS:
            raise RmlpExportError(f"MLP parameter count {total_params} exceeds MAX_PARAMS ({MAX_PARAMS})")
        if total_macs > MAX_MACS:
            raise RmlpExportError(f"MLP MAC count {total_macs} exceeds MAX_MACS ({MAX_MACS})")

    return layers


# ---------------------------------------------------------------------------
# Pure-Python ONNX Protobuf Reader
# ---------------------------------------------------------------------------


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise RmlpExportError("Truncated protobuf varint in ONNX model")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            raise RmlpExportError("Malformed protobuf varint in ONNX model")


def _to_signed_int64(val: int) -> int:
    return val - (1 << 64) if val >= (1 << 63) else val


def _iter_pb_fields(buf: memoryview) -> Iterator[tuple[int, int, int | memoryview]]:
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0:
            raise RmlpExportError("Invalid protobuf field number 0 in ONNX model")
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            if pos + 8 > n:
                raise RmlpExportError("Truncated 64-bit protobuf field in ONNX model")
            sub = buf[pos : pos + 8]
            pos += 8
            yield field_num, wire_type, sub
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            if pos + length > n:
                raise RmlpExportError("Truncated length-delimited protobuf field in ONNX model")
            sub = buf[pos : pos + length]
            pos += length
            yield field_num, wire_type, sub
        elif wire_type == 5:
            if pos + 4 > n:
                raise RmlpExportError("Truncated 32-bit protobuf field in ONNX model")
            sub = buf[pos : pos + 4]
            pos += 4
            yield field_num, wire_type, sub
        else:
            raise RmlpExportError(f"Unsupported protobuf wire type {wire_type} in ONNX model")


def _decode_str(val: memoryview, label: str) -> str:
    try:
        return bytes(val).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RmlpExportError(f"Invalid UTF-8 in ONNX {label}: {exc}") from exc


def _parse_packed_varints(buf: memoryview) -> list[int]:
    out: list[int] = []
    pos = 0
    n = len(buf)
    while pos < n:
        v, pos = _read_varint(buf, pos)
        out.append(v)
    return out


def _parse_tensor_proto(buf: memoryview) -> tuple[str, np.ndarray]:
    name = ""
    dims: list[int] = []
    data_type: int | None = None
    raw_data: bytes | None = None
    float_chunks: list[np.ndarray] = []
    data_location = 0
    has_external = False
    unsupported_data_field: int | None = None

    for field_num, wire_type, val in _iter_pb_fields(buf):
        if field_num == 1:  # repeated int64 dims (unpacked or packed)
            if wire_type == 0 and isinstance(val, int):
                dims.append(_to_signed_int64(val))
            elif wire_type == 2 and isinstance(val, memoryview):
                dims.extend(_to_signed_int64(v) for v in _parse_packed_varints(val))
            else:
                raise RmlpExportError(f"Malformed TensorProto.dims wire_type={wire_type}")
        elif field_num == 2 and wire_type == 0 and isinstance(val, int):
            data_type = _to_signed_int64(val)
        elif field_num == 4:  # repeated float float_data (unpacked wire_type=5 or packed wire_type=2)
            if wire_type == 5 and isinstance(val, memoryview):
                float_chunks.append(np.frombuffer(val, dtype="<f4").copy())
            elif wire_type == 2 and isinstance(val, memoryview):
                if len(val) % 4 != 0:
                    raise RmlpExportError("Malformed packed TensorProto.float_data byte length")
                float_chunks.append(np.frombuffer(val, dtype="<f4").copy())
            else:
                raise RmlpExportError(f"Malformed TensorProto.float_data wire_type={wire_type}")
        elif field_num in (5, 6, 7, 10, 11):  # int32 / string / int64 / double / uint64
            unsupported_data_field = field_num
        elif field_num == 8 and wire_type == 2 and isinstance(val, memoryview):
            name = _decode_str(val, "TensorProto.name")
        elif field_num == 9 and wire_type == 2 and isinstance(val, memoryview):
            raw_data = bytes(val)
        elif field_num == 13 and wire_type == 2:
            has_external = True
        elif field_num == 14 and wire_type == 0 and isinstance(val, int):
            data_location = _to_signed_int64(val)

    label = f" {name!r}" if name else ""
    if not name:
        raise RmlpExportError("ONNX initializer TensorProto is missing a name")
    if data_location != 0 or has_external:
        raise RmlpExportError(f"ONNX tensor{label} uses external tensor data (data_location={data_location})")
    if data_type != _ONNX_FLOAT:
        raise RmlpExportError(
            f"ONNX initializer{label} has data_type={data_type}; only FLOAT (float32, data_type=1) is supported"
        )
    if unsupported_data_field is not None:
        raise RmlpExportError(f"ONNX initializer{label} contains non-float32 data field {unsupported_data_field}")

    for d in dims:
        if d <= 0:
            raise RmlpExportError(f"ONNX initializer{label} has non-positive dim {d} in dims={dims}")
    expected_numel = math.prod(dims) if dims else 1

    has_raw = raw_data is not None and len(raw_data) > 0
    has_float = len(float_chunks) > 0
    if has_raw and has_float:
        raise RmlpExportError(f"ONNX initializer{label} specifies both raw_data and float_data")
    if not has_raw and not has_float:
        raise RmlpExportError(f"ONNX initializer{label} is missing tensor data (no raw_data or float_data)")

    if has_raw:
        assert raw_data is not None
        if len(raw_data) != expected_numel * 4:
            raise RmlpExportError(
                f"ONNX initializer{label} raw_data size {len(raw_data)} bytes != expected {expected_numel * 4} bytes"
            )
        arr = np.frombuffer(raw_data, dtype="<f4").astype(np.float32, copy=True)
    else:
        arr = np.concatenate(float_chunks).astype(np.float32, copy=False)
        if arr.size != expected_numel:
            raise RmlpExportError(
                f"ONNX initializer{label} float_data length {arr.size} != expected {expected_numel}"
            )

    if not np.all(np.isfinite(arr)):
        raise RmlpExportError(f"ONNX initializer{label} contains non-finite (NaN/Inf) values")

    return name, arr.reshape(tuple(dims))


def _parse_dimension(buf: memoryview, tensor_label: str) -> int:
    dim_value: int | None = None
    dim_param: str | None = None
    for field_num, wire_type, val in _iter_pb_fields(buf):
        if field_num == 1 and wire_type == 0 and isinstance(val, int):
            dim_value = _to_signed_int64(val)
        elif field_num == 2 and wire_type == 2 and isinstance(val, memoryview):
            dim_param = _decode_str(val, f"{tensor_label}.dim_param")
    if dim_param is not None:
        raise RmlpExportError(f"Dynamic/symbolic dimension {dim_param!r} in {tensor_label} is not supported")
    if dim_value is None or dim_value <= 0:
        raise RmlpExportError(f"Non-static or invalid dimension {dim_value!r} in {tensor_label}")
    return dim_value


def _parse_value_info(buf: memoryview, role: str) -> tuple[str, tuple[int, ...]]:
    name = ""
    type_buf: memoryview | None = None
    for field_num, wire_type, val in _iter_pb_fields(buf):
        if field_num == 1 and wire_type == 2 and isinstance(val, memoryview):
            name = _decode_str(val, f"{role}.name")
        elif field_num == 2 and wire_type == 2 and isinstance(val, memoryview):
            type_buf = val
    if not name:
        raise RmlpExportError(f"ONNX graph {role} is missing a name")
    if type_buf is None:
        raise RmlpExportError(f"ONNX graph {role} {name!r} is missing TypeProto")

    tensor_type_buf: memoryview | None = None
    for field_num, wire_type, val in _iter_pb_fields(type_buf):
        if field_num == 1 and wire_type == 2 and isinstance(val, memoryview):
            tensor_type_buf = val
        elif field_num in (4, 5, 8, 9):
            raise RmlpExportError(f"ONNX graph {role} {name!r} has non-tensor TypeProto field {field_num}")
    if tensor_type_buf is None:
        raise RmlpExportError(f"ONNX graph {role} {name!r} must be a tensor type")

    elem_type: int | None = None
    shape_buf: memoryview | None = None
    for field_num, wire_type, val in _iter_pb_fields(tensor_type_buf):
        if field_num == 1 and wire_type == 0 and isinstance(val, int):
            elem_type = _to_signed_int64(val)
        elif field_num == 2 and wire_type == 2 and isinstance(val, memoryview):
            shape_buf = val

    if elem_type != _ONNX_FLOAT:
        raise RmlpExportError(
            f"ONNX graph {role} {name!r} has elem_type={elem_type}; only FLOAT (1) is supported"
        )
    if shape_buf is None:
        raise RmlpExportError(f"ONNX graph {role} {name!r} is missing static TensorShapeProto")

    dims: list[int] = []
    for field_num, wire_type, val in _iter_pb_fields(shape_buf):
        if field_num == 1 and wire_type == 2 and isinstance(val, memoryview):
            dims.append(_parse_dimension(val, f"{role} {name!r}"))

    if len(dims) != 2 or dims[0] != 1:
        raise RmlpExportError(
            f"ONNX graph {role} {name!r} must have static 2D shape [1, dim], got {dims}"
        )
    return name, (dims[0], dims[1])


@dataclass(frozen=True)
class _OnnxAttr:
    name: str
    attr_type: int | None
    f: float | None
    i: int | None
    s: str | None


@dataclass(frozen=True)
class _OnnxNode:
    op_type: str
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attrs: dict[str, _OnnxAttr]


def _parse_attribute_proto(buf: memoryview) -> _OnnxAttr:
    name = ""
    attr_type: int | None = None
    f_val: float | None = None
    i_val: int | None = None
    s_val: str | None = None
    for field_num, wire_type, val in _iter_pb_fields(buf):
        if field_num == 1 and wire_type == 2 and isinstance(val, memoryview):
            name = _decode_str(val, "AttributeProto.name")
        elif field_num == 2 and wire_type == 5 and isinstance(val, memoryview):
            f_val = struct.unpack("<f", val)[0]
        elif field_num == 3 and wire_type == 0 and isinstance(val, int):
            i_val = _to_signed_int64(val)
        elif field_num == 4 and wire_type == 2 and isinstance(val, memoryview):
            s_val = _decode_str(val, f"AttributeProto({name or '?'}).s")
        elif field_num == 20 and wire_type == 0 and isinstance(val, int):
            attr_type = _to_signed_int64(val)
        elif field_num in (5, 6, 7, 8, 9, 10, 11, 21, 22, 23):
            raise RmlpExportError(f"Unsupported AttributeProto payload field {field_num} on attribute {name!r}")
    if not name:
        raise RmlpExportError("ONNX NodeProto contains an unnamed AttributeProto")
    return _OnnxAttr(name=name, attr_type=attr_type, f=f_val, i=i_val, s=s_val)


def _parse_node_proto(buf: memoryview) -> _OnnxNode:
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op_type = ""
    domain = ""
    attrs: dict[str, _OnnxAttr] = {}

    for field_num, wire_type, val in _iter_pb_fields(buf):
        if field_num == 1 and wire_type == 2 and isinstance(val, memoryview):
            inputs.append(_decode_str(val, "NodeProto.input"))
        elif field_num == 2 and wire_type == 2 and isinstance(val, memoryview):
            outputs.append(_decode_str(val, "NodeProto.output"))
        elif field_num == 3 and wire_type == 2 and isinstance(val, memoryview):
            name = _decode_str(val, "NodeProto.name")
        elif field_num == 4 and wire_type == 2 and isinstance(val, memoryview):
            op_type = _decode_str(val, "NodeProto.op_type")
        elif field_num == 5 and wire_type == 2 and isinstance(val, memoryview):
            attr = _parse_attribute_proto(val)
            attrs[attr.name] = attr
        elif field_num == 7 and wire_type == 2 and isinstance(val, memoryview):
            domain = _decode_str(val, "NodeProto.domain")

    if domain not in ("", "ai.onnx"):
        raise RmlpExportError(f"Unsupported ONNX operator domain {domain!r} on node {name or op_type!r}")
    if not op_type:
        raise RmlpExportError(f"ONNX NodeProto {name!r} is missing op_type")
    if op_type not in _WHITELISTED_OPS:
        raise RmlpExportError(
            f"Unsupported ONNX op {op_type!r} (node {name!r}); "
            f"only {sorted(_WHITELISTED_OPS)} are supported"
        )
    if len(outputs) != 1 or not outputs[0]:
        raise RmlpExportError(f"ONNX node {name or op_type!r} must have exactly 1 non-empty output, got {outputs!r}")

    return _OnnxNode(
        op_type=op_type,
        name=name,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        attrs=attrs,
    )


def _extract_bias_1d(arr: np.ndarray, out_dim: int, label: str) -> np.ndarray:
    if arr.shape == (out_dim,):
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.shape == (1, out_dim):
        return np.ascontiguousarray(arr.reshape((out_dim,)), dtype=np.float32)
    if arr.shape in ((), (1,), (1, 1)):
        return np.full((out_dim,), np.float32(arr.reshape(-1)[0]), dtype=np.float32)
    raise RmlpExportError(
        f"Bias tensor {label!r} shape {arr.shape} is incompatible with out_dim={out_dim}"
    )


def _parse_gemm_attrs(node: _OnnxNode) -> tuple[float, float, int]:
    alpha = 1.0
    beta = 1.0
    trans_a = 0
    trans_b = 0
    for attr_name, attr in node.attrs.items():
        if attr_name == "alpha":
            if attr.f is None or not math.isfinite(attr.f):
                raise RmlpExportError(f"Gemm node {node.name!r} has invalid alpha {attr.f!r}")
            alpha = float(attr.f)
        elif attr_name == "beta":
            if attr.f is None or not math.isfinite(attr.f):
                raise RmlpExportError(f"Gemm node {node.name!r} has invalid beta {attr.f!r}")
            beta = float(attr.f)
        elif attr_name == "transA":
            if attr.i is None:
                raise RmlpExportError(f"Gemm node {node.name!r} transA must be an integer")
            trans_a = attr.i
        elif attr_name == "transB":
            if attr.i is None:
                raise RmlpExportError(f"Gemm node {node.name!r} transB must be an integer")
            trans_b = attr.i
        else:
            raise RmlpExportError(f"Unsupported Gemm attribute {attr_name!r} on node {node.name!r}")
    if trans_a != 0:
        raise RmlpExportError(f"Gemm node {node.name!r} has unsupported transA={trans_a}; expected 0")
    if trans_b not in (0, 1):
        raise RmlpExportError(f"Gemm node {node.name!r} has unsupported transB={trans_b}; expected 0 or 1")
    return alpha, beta, trans_b


def _parse_activation_node(node: _OnnxNode, expected_input: str) -> RmlpActivation:
    if len(node.inputs) != 1 or node.inputs[0] != expected_input:
        raise RmlpExportError(
            f"Activation node {node.name or node.op_type!r} must take single input {expected_input!r}, "
            f"got {list(node.inputs)!r}"
        )
    if node.op_type == "Gelu":
        for attr_name, attr in node.attrs.items():
            if attr_name != "approximate":
                raise RmlpExportError(f"Unsupported Gelu attribute {attr_name!r} on node {node.name!r}")
            if attr.s is None or attr.s != "none":
                raise RmlpExportError(
                    f"Gelu node {node.name!r} uses unsupported approximate={attr.s!r}; only 'none' is supported"
                )
    elif node.attrs:
        raise RmlpExportError(
            f"{node.op_type} node {node.name!r} has unsupported attributes {sorted(node.attrs)}"
        )
    return _OP_TO_ACTIVATION[node.op_type]


def _parse_opset_import(buf: memoryview) -> tuple[str, int | None]:
    domain = ""
    version: int | None = None
    for field_num, wire_type, val in _iter_pb_fields(buf):
        if field_num == 1 and wire_type == 2 and isinstance(val, memoryview):
            domain = _decode_str(val, "OperatorSetIdProto.domain")
        elif field_num == 2 and wire_type == 0 and isinstance(val, int):
            version = _to_signed_int64(val)
    return domain, version


def _check_layer_budget(
    *,
    layer_idx: int,
    in_dim: int,
    out_dim: int,
    running_layers: int,
    running_params: int,
    running_macs: int,
) -> tuple[int, int, int]:
    new_layers = running_layers + 1
    if new_layers > MAX_LAYERS:
        raise RmlpExportError(
            f"MLP layer count {new_layers} must be in 1..=MAX_LAYERS ({MAX_LAYERS})"
        )
    if in_dim <= 0 or in_dim > MAX_DIM or out_dim <= 0 or out_dim > MAX_DIM:
        raise RmlpExportError(
            f"Layer {layer_idx} dims ({in_dim}, {out_dim}) must be in 1..=MAX_DIM ({MAX_DIM})"
        )
    macs = in_dim * out_dim
    new_macs = running_macs + macs
    new_params = running_params + macs + out_dim
    if new_params > MAX_PARAMS:
        raise RmlpExportError(f"MLP parameter count {new_params} exceeds MAX_PARAMS ({MAX_PARAMS})")
    if new_macs > MAX_MACS:
        raise RmlpExportError(f"MLP MAC count {new_macs} exceeds MAX_MACS ({MAX_MACS})")
    return new_layers, new_params, new_macs


def extract_mlp_from_onnx_bytes(onnx_bytes: bytes) -> RmlpArtifact:
    """Parse a whitelisted pure-MLP ONNX ModelProto and return an :class:`RmlpArtifact`.

    Rejects external tensor data, dynamic/symbolic shapes, non-float32 tensors,
    unsupported ops, branching/residual skip connections, unused nodes, broken
    tensor wiring, and models exceeding ``armd`` hard limits.
    """
    if not isinstance(onnx_bytes, (bytes, bytearray)) or not onnx_bytes:
        raise RmlpExportError("ONNX model bytes must be non-empty")
    raw_bytes = bytes(onnx_bytes)

    try:
        reject_external_onnx_data(raw_bytes)
    except ReleaseGateError as exc:
        raise RmlpExportError(str(exc)) from exc

    mv = memoryview(raw_bytes)
    graph_buf: memoryview | None = None
    default_opset: int | None = None
    for field_num, wire_type, val in _iter_pb_fields(mv):
        if field_num == 7 and wire_type == 2 and isinstance(val, memoryview):
            if graph_buf is not None:
                raise RmlpExportError("ONNX ModelProto contains multiple GraphProto definitions")
            graph_buf = val
        elif field_num == 8 and wire_type == 2 and isinstance(val, memoryview):
            domain, version = _parse_opset_import(val)
            if domain in ("", "ai.onnx"):
                if version is None or version < 1:
                    raise RmlpExportError(
                        f"ONNX ModelProto default-domain opset_import must have version >= 1, got {version!r}"
                    )
                if default_opset is not None:
                    raise RmlpExportError(
                        "ONNX ModelProto contains duplicate default-domain opset_import entries"
                    )
                default_opset = version
    if graph_buf is None:
        raise RmlpExportError("ONNX ModelProto is missing top-level graph")
    if default_opset is None:
        raise RmlpExportError("ONNX ModelProto is missing a default-domain opset_import (version >= 1)")

    nodes: list[_OnnxNode] = []
    initializers: dict[str, np.ndarray] = {}
    graph_inputs: list[tuple[str, tuple[int, int]]] = []
    graph_outputs: list[tuple[str, tuple[int, int]]] = []

    for field_num, wire_type, val in _iter_pb_fields(graph_buf):
        if wire_type != 2 or not isinstance(val, memoryview):
            continue
        if field_num == 1:
            node = _parse_node_proto(val)
            min_opset = _MIN_OPSET_BY_OP[node.op_type]
            if default_opset < min_opset:
                raise RmlpExportError(
                    f"ONNX op {node.op_type!r} (node {node.name!r}) requires default opset >= {min_opset}, "
                    f"got opset {default_opset}"
                )
            nodes.append(node)
        elif field_num == 5:
            t_name, t_arr = _parse_tensor_proto(val)
            if t_name in initializers:
                raise RmlpExportError(f"Duplicate ONNX initializer {t_name!r}")
            initializers[t_name] = t_arr
        elif field_num == 11:
            graph_inputs.append(_parse_value_info(val, "input"))
        elif field_num == 12:
            graph_outputs.append(_parse_value_info(val, "output"))
        elif field_num == 15:
            raise RmlpExportError("ONNX graph contains sparse_initializer which is not supported")

    runtime_inputs = [(n, s) for n, s in graph_inputs if n not in initializers]
    if len(runtime_inputs) != 1:
        raise RmlpExportError(
            f"MLP ONNX graph must have exactly 1 runtime input, got {[n for n, _ in runtime_inputs]!r}"
        )
    if len(graph_outputs) != 1:
        raise RmlpExportError(
            f"MLP ONNX graph must have exactly 1 output, got {[n for n, _ in graph_outputs]!r}"
        )
    if not nodes:
        raise RmlpExportError("ONNX graph contains no compute nodes")

    input_name, (_, input_dim) = runtime_inputs[0]
    output_name, (_, output_dim) = graph_outputs[0]
    if input_name == output_name:
        raise RmlpExportError("ONNX graph input and output cannot be identical (identity pass-through)")

    produced_names: set[str] = set()
    consumers: dict[str, list[int]] = {}
    for idx, node in enumerate(nodes):
        out_t = node.outputs[0]
        if out_t in produced_names or out_t == input_name or out_t in initializers:
            raise RmlpExportError(f"ONNX graph tensor {out_t!r} has colliding producer/input/initializer name")
        produced_names.add(out_t)
        for inp_t in node.inputs:
            if inp_t:
                consumers.setdefault(inp_t, []).append(idx)

    if consumers.get(output_name):
        raise RmlpExportError(
            f"ONNX graph output {output_name!r} is consumed by downstream node(s); branching is not supported"
        )

    layers: list[RmlpLayer] = []
    visited: set[int] = set()
    current_tensor = input_name
    current_dim = input_dim
    running_layers = 0
    running_params = 0
    running_macs = 0

    def _next_consumer(tensor_name: str) -> int:
        node_indices = consumers.get(tensor_name, [])
        if len(node_indices) == 0:
            raise RmlpExportError(
                f"Broken ONNX tensor wiring: tensor {tensor_name!r} has no consumer before output {output_name!r}"
            )
        if len(node_indices) > 1:
            raise RmlpExportError(
                f"Branching / residual skip connection at tensor {tensor_name!r} "
                f"(consumed by {len(node_indices)} nodes)"
            )
        node_idx = node_indices[0]
        if node_idx in visited:
            raise RmlpExportError(f"Cycle detected at ONNX node {nodes[node_idx].name or node_idx!r}")
        return node_idx

    while current_tensor != output_name:
        lin_idx = _next_consumer(current_tensor)
        lin_node = nodes[lin_idx]
        visited.add(lin_idx)

        if lin_node.op_type == "MatMul":
            if lin_node.attrs:
                raise RmlpExportError(f"MatMul node {lin_node.name!r} has unexpected attributes")
            if len(lin_node.inputs) != 2 or lin_node.inputs[0] != current_tensor:
                raise RmlpExportError(
                    f"MatMul node {lin_node.name!r} must have inputs ({current_tensor!r}, <W>), "
                    f"got {list(lin_node.inputs)!r}"
                )
            w_name = lin_node.inputs[1]
            if w_name not in initializers:
                raise RmlpExportError(f"MatMul weight {w_name!r} must be a static initializer")
            w_raw = initializers[w_name]
            if w_raw.ndim != 2 or w_raw.shape[0] != current_dim:
                raise RmlpExportError(
                    f"MatMul weight {w_name!r} shape {w_raw.shape} is incompatible with input dim {current_dim}"
                )
            out_dim = int(w_raw.shape[1])
            running_layers, running_params, running_macs = _check_layer_budget(
                layer_idx=len(layers),
                in_dim=current_dim,
                out_dim=out_dim,
                running_layers=running_layers,
                running_params=running_params,
                running_macs=running_macs,
            )
            w_row_major = np.ascontiguousarray(w_raw.T, dtype=np.float32)
            current_tensor = lin_node.outputs[0]

            bias_vec = np.zeros((out_dim,), dtype=np.float32)
            if current_tensor != output_name:
                maybe_next_idx = _next_consumer(current_tensor)
                maybe_next = nodes[maybe_next_idx]
                if maybe_next.op_type == "Add":
                    if maybe_next.attrs:
                        raise RmlpExportError(f"Add node {maybe_next.name!r} has unexpected attributes")
                    if len(maybe_next.inputs) != 2:
                        raise RmlpExportError(f"Add node {maybe_next.name!r} must have 2 inputs")
                    a0, a1 = maybe_next.inputs
                    if a0 == current_tensor and a1 in initializers:
                        b_name = a1
                    elif a1 == current_tensor and a0 in initializers:
                        b_name = a0
                    else:
                        raise RmlpExportError(
                            f"Add node {maybe_next.name!r} must combine {current_tensor!r} with an initializer bias "
                            f"(got {list(maybe_next.inputs)!r}; residual skip connections are not supported)"
                        )
                    bias_vec = _extract_bias_1d(initializers[b_name], out_dim, b_name)
                    visited.add(maybe_next_idx)
                    current_tensor = maybe_next.outputs[0]

        elif lin_node.op_type == "Gemm":
            alpha, beta, trans_b = _parse_gemm_attrs(lin_node)
            if len(lin_node.inputs) not in (2, 3) or lin_node.inputs[0] != current_tensor:
                raise RmlpExportError(
                    f"Gemm node {lin_node.name!r} must have inputs ({current_tensor!r}, <W>[, <B>]), "
                    f"got {list(lin_node.inputs)!r}"
                )
            w_name = lin_node.inputs[1]
            if w_name not in initializers:
                raise RmlpExportError(f"Gemm weight {w_name!r} must be a static initializer")
            w_raw = initializers[w_name]
            if w_raw.ndim != 2:
                raise RmlpExportError(f"Gemm weight {w_name!r} must be 2D, got shape {w_raw.shape}")
            if trans_b == 0:
                if w_raw.shape[0] != current_dim:
                    raise RmlpExportError(
                        f"Gemm(transB=0) weight {w_name!r} shape {w_raw.shape} != ({current_dim}, out_dim)"
                    )
                out_dim = int(w_raw.shape[1])
                w_oriented = w_raw.T
            else:
                if w_raw.shape[1] != current_dim:
                    raise RmlpExportError(
                        f"Gemm(transB=1) weight {w_name!r} shape {w_raw.shape} != (out_dim, {current_dim})"
                    )
                out_dim = int(w_raw.shape[0])
                w_oriented = w_raw

            running_layers, running_params, running_macs = _check_layer_budget(
                layer_idx=len(layers),
                in_dim=current_dim,
                out_dim=out_dim,
                running_layers=running_layers,
                running_params=running_params,
                running_macs=running_macs,
            )
            w_row_major = np.ascontiguousarray(w_oriented.astype(np.float32) * np.float32(alpha), dtype=np.float32)
            if not np.all(np.isfinite(w_row_major)):
                raise RmlpExportError(f"Gemm node {lin_node.name!r} scaled weight is non-finite")

            if len(lin_node.inputs) == 3 and lin_node.inputs[2]:
                b_name = lin_node.inputs[2]
                if b_name not in initializers:
                    raise RmlpExportError(f"Gemm bias {b_name!r} must be a static initializer")
                b_raw = _extract_bias_1d(initializers[b_name], out_dim, b_name)
                bias_vec = np.ascontiguousarray(b_raw * np.float32(beta), dtype=np.float32)
                if not np.all(np.isfinite(bias_vec)):
                    raise RmlpExportError(f"Gemm node {lin_node.name!r} scaled bias is non-finite")
            else:
                bias_vec = np.zeros((out_dim,), dtype=np.float32)

            current_tensor = lin_node.outputs[0]

        else:
            raise RmlpExportError(
                f"Expected linear layer (MatMul or Gemm) at tensor {current_tensor!r}, "
                f"found {lin_node.op_type!r} (node {lin_node.name!r})"
            )

        activation = RmlpActivation.NONE
        if current_tensor != output_name:
            act_idx = _next_consumer(current_tensor)
            act_node = nodes[act_idx]
            if act_node.op_type in _ACTIVATION_OPS:
                activation = _parse_activation_node(act_node, current_tensor)
                visited.add(act_idx)
                current_tensor = act_node.outputs[0]

        layers.append(
            RmlpLayer(
                in_dim=current_dim,
                out_dim=out_dim,
                activation=activation,
                weights=w_row_major,
                bias=bias_vec,
            )
        )
        current_dim = out_dim

    if len(visited) != len(nodes):
        unused = [nodes[i].name or f"{nodes[i].op_type}#{i}" for i in range(len(nodes)) if i not in visited]
        raise RmlpExportError(f"ONNX graph contains unused/disconnected nodes: {unused}")

    if current_dim != output_dim:
        raise RmlpExportError(
            f"Final layer output dim ({current_dim}) does not match graph output dim ({output_dim})"
        )

    validated = _validate_layer_sequence(layers)
    total_macs = sum(layer.in_dim * layer.out_dim for layer in validated)
    total_params = sum(layer.in_dim * layer.out_dim + layer.out_dim for layer in validated)

    return RmlpArtifact(
        layers=validated,
        input_name=input_name,
        output_name=output_name,
        input_dim=input_dim,
        output_dim=output_dim,
        total_params=total_params,
        total_macs=total_macs,
        source_onnx_sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )


# ---------------------------------------------------------------------------
# RMLP\x01 Binary Encoder, Decoder & Pure-NumPy Evaluator
# ---------------------------------------------------------------------------


def encode_rmlp_bytes(layers: RmlpArtifact | Sequence[RmlpLayer]) -> bytes:
    """Encode validated MLP layers into ``armd``'s exact ``RMLP\\x01`` binary format."""
    validated = _validate_layer_sequence(layers)
    chunks = [RMLP_MAGIC, struct.pack("<I", len(validated))]
    for idx, layer in enumerate(validated):
        w = np.ascontiguousarray(layer.weights, dtype="<f4")
        if w.shape != (layer.out_dim, layer.in_dim):
            raise RmlpExportError(
                f"Layer {idx} weights shape {w.shape} does not match ({layer.out_dim}, {layer.in_dim})"
            )
        if not np.all(np.isfinite(w)):
            raise RmlpExportError(f"Layer {idx} weights contain non-finite values")

        b = np.ascontiguousarray(layer.bias, dtype="<f4")
        if b.shape != (layer.out_dim,):
            raise RmlpExportError(
                f"Layer {idx} bias shape {b.shape} does not match ({layer.out_dim},)"
            )
        if not np.all(np.isfinite(b)):
            raise RmlpExportError(f"Layer {idx} bias contains non-finite values")

        chunks.append(struct.pack("<IIB", layer.in_dim, layer.out_dim, _activation_tag(layer.activation)))
        chunks.append(w.tobytes(order="C"))
        chunks.append(b.tobytes(order="C"))
    return b"".join(chunks)


def decode_rmlp_bytes(data: bytes | bytearray | memoryview) -> list[RmlpLayer]:
    """Decode ``RMLP\\x01`` binary bytes into a list of :class:`RmlpLayer`, enforcing hard limits."""
    buf = memoryview(data)
    if len(buf) < 9 or bytes(buf[:5]) != RMLP_MAGIC:
        raise RmlpExportError("Invalid RMLP header (expected magic RMLP\\x01)")

    num_layers = struct.unpack_from("<I", buf, 5)[0]
    if num_layers == 0 or num_layers > MAX_LAYERS:
        raise RmlpExportError(f"RMLP num_layers {num_layers} must be in 1..=MAX_LAYERS ({MAX_LAYERS})")

    pos = 9
    total_params = 0
    total_macs = 0
    prev_out_dim: int | None = None
    layers: list[RmlpLayer] = []

    for idx in range(num_layers):
        if pos + 9 > len(buf):
            raise RmlpExportError(f"Truncated RMLP layer {idx} header")
        in_dim, out_dim, act_tag = struct.unpack_from("<IIB", buf, pos)
        pos += 9

        if act_tag not in _TAG_TO_ACTIVATION:
            raise RmlpExportError(f"Unknown RMLP activation tag {act_tag} at layer {idx}")
        if in_dim == 0 or in_dim > MAX_DIM or out_dim == 0 or out_dim > MAX_DIM:
            raise RmlpExportError(
                f"RMLP layer {idx} dims ({in_dim}, {out_dim}) must be in 1..=MAX_DIM ({MAX_DIM})"
            )
        if prev_out_dim is not None and in_dim != prev_out_dim:
            raise RmlpExportError(
                f"RMLP layer {idx} in_dim ({in_dim}) != previous out_dim ({prev_out_dim})"
            )
        prev_out_dim = out_dim

        w_count = in_dim * out_dim
        total_macs += w_count
        total_params += w_count + out_dim
        if total_params > MAX_PARAMS:
            raise RmlpExportError(f"RMLP parameter count {total_params} exceeds MAX_PARAMS ({MAX_PARAMS})")
        if total_macs > MAX_MACS:
            raise RmlpExportError(f"RMLP MAC count {total_macs} exceeds MAX_MACS ({MAX_MACS})")

        w_bytes = w_count * 4
        b_bytes = out_dim * 4
        if pos + w_bytes + b_bytes > len(buf):
            raise RmlpExportError(f"Truncated RMLP layer {idx} payload")

        weights = np.frombuffer(buf[pos : pos + w_bytes], dtype="<f4").astype(np.float32, copy=True).reshape(
            (out_dim, in_dim)
        )
        pos += w_bytes
        bias = np.frombuffer(buf[pos : pos + b_bytes], dtype="<f4").astype(np.float32, copy=True).reshape((out_dim,))
        pos += b_bytes

        layers.append(
            RmlpLayer(
                in_dim=in_dim,
                out_dim=out_dim,
                activation=_TAG_TO_ACTIVATION[act_tag],
                weights=weights,
                bias=bias,
            )
        )

    if pos != len(buf):
        raise RmlpExportError(f"RMLP payload has {len(buf) - pos} trailing bytes")

    return layers


def _erf_f64_abramowitz_stegun(x: np.ndarray) -> np.ndarray:
    """Match ``erf_f64`` in ``armd/src/policy_runtime/mlp.rs`` (Abramowitz & Stegun 7.1.26)."""
    sign = np.where(x < 0.0, -1.0, 1.0)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592
    ) * t
    return sign * (1.0 - poly * np.exp(-ax * ax))


def eval_rmlp_numpy(layers: RmlpArtifact | Sequence[RmlpLayer], x: np.ndarray) -> np.ndarray:
    """Evaluate RMLP layers in float32 using NumPy, matching ``armd::MlpBackend::infer``."""
    validated = _validate_layer_sequence(layers)
    arr = np.asarray(x, dtype=np.float32)
    squeeze_1d = arr.ndim == 1
    if squeeze_1d:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != validated[0].in_dim:
        raise RmlpExportError(
            f"Input shape {np.asarray(x).shape} is incompatible with expected in_dim={validated[0].in_dim}"
        )
    if not np.all(np.isfinite(arr)):
        raise RmlpExportError("Input to eval_rmlp_numpy contains non-finite values")

    h = arr
    inv_sqrt2 = math.sqrt(0.5)
    for layer in validated:
        # Match armd::MlpBackend::infer float32 accumulation order:
        # start from bias[o] and add w[o, i] * x[i] for i in 0..in_dim-1.
        acc = np.broadcast_to(layer.bias, (h.shape[0], layer.out_dim)).astype(np.float32, copy=True)
        for i in range(layer.in_dim):
            prod = np.multiply(h[:, i : i + 1], layer.weights[:, i], dtype=np.float32)
            np.add(acc, prod, out=acc, dtype=np.float32)
        z = acc
        if layer.activation is RmlpActivation.NONE:
            h = z
        elif layer.activation is RmlpActivation.RELU:
            h = np.maximum(z, np.float32(0.0))
        elif layer.activation is RmlpActivation.TANH:
            h = np.tanh(z).astype(np.float32, copy=False)
        elif layer.activation is RmlpActivation.GELU:
            zd = z.astype(np.float64)
            h = (0.5 * zd * (1.0 + _erf_f64_abramowitz_stegun(zd * inv_sqrt2))).astype(np.float32)
        if not np.all(np.isfinite(h)):
            raise RmlpExportError("eval_rmlp_numpy produced non-finite activations")

    return h[0] if squeeze_1d else h


# ---------------------------------------------------------------------------
# Equivalence Verification & Policy Package Export
# ---------------------------------------------------------------------------


def verify_onnx_rmlp_equivalence(
    onnx_bytes: bytes | bytearray | memoryview,
    rmlp_bytes: bytes | bytearray | memoryview,
    *,
    num_samples: int = 8,
    atol: float = 1e-5,
    seed: int = 0,
    extra_samples: np.ndarray | Sequence[Sequence[float]] | None = None,
) -> float:
    """Cross-check ``onnxruntime`` vs :func:`eval_rmlp_numpy` on deterministic random samples.

    ``extra_samples`` (shape ``(n, in_dim)``, model input space) are checked as well, e.g.
    :func:`boundary_probe_inputs` (zeros and joint / gripper range endpoints)."""
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
        raise RmlpExportError(f"num_samples must be >= 1, got {num_samples!r}")
    if isinstance(atol, bool) or not isinstance(atol, (int, float)) or not math.isfinite(atol) or atol <= 0.0:
        raise RmlpExportError(f"atol must be a positive finite number, got {atol!r}")

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RmlpExportError(
            "onnxruntime is required for ONNX/RMLP numerical equivalence verification"
        ) from exc

    layers = decode_rmlp_bytes(rmlp_bytes)
    in_dim = layers[0].in_dim
    out_dim = layers[-1].out_dim

    session = ort.InferenceSession(bytes(onnx_bytes), providers=["CPUExecutionProvider"])
    sess_inputs = session.get_inputs()
    sess_outputs = session.get_outputs()
    if len(sess_inputs) != 1 or len(sess_outputs) != 1:
        raise RmlpExportError(
            f"Expected 1 input and 1 output in ONNX session, got {len(sess_inputs)} inputs, {len(sess_outputs)} outputs"
        )
    in_name = sess_inputs[0].name
    out_name = sess_outputs[0].name

    rng = np.random.default_rng(seed)
    samples = rng.normal(loc=0.0, scale=1.0, size=(num_samples, in_dim)).astype(np.float32)
    if extra_samples is not None:
        extra = np.asarray(extra_samples, dtype=np.float32)
        if extra.ndim != 2 or extra.shape[1] != in_dim:
            raise RmlpExportError(f"extra_samples must have shape (n, {in_dim}), got {extra.shape}")
        if not np.all(np.isfinite(extra)):
            raise RmlpExportError("extra_samples must be finite")
        samples = np.concatenate([samples, extra], axis=0)
    num_samples = int(samples.shape[0])

    max_abs_diff = 0.0
    for idx in range(num_samples):
        x_batch = np.ascontiguousarray(samples[idx : idx + 1], dtype=np.float32)
        ort_out = np.asarray(session.run([out_name], {in_name: x_batch})[0], dtype=np.float32)
        rmlp_out = eval_rmlp_numpy(layers, x_batch)
        if ort_out.shape != (1, out_dim):
            raise RmlpExportError(f"ONNX output shape {ort_out.shape} != expected (1, {out_dim})")
        if not np.all(np.isfinite(ort_out)):
            raise RmlpExportError(f"ONNX inference produced non-finite output at sample {idx}")
        diff = float(np.max(np.abs(ort_out - rmlp_out)))
        max_abs_diff = max(max_abs_diff, diff)

    if max_abs_diff > float(atol):
        raise RmlpExportError(
            f"ONNX/RMLP equivalence check failed: max_abs_diff={max_abs_diff:.6g} > atol={float(atol):.6g}"
        )
    return max_abs_diff


def boundary_probe_inputs(manifest: dict[str, Any] | None, in_dim: int) -> np.ndarray:
    """Deterministic edge-case inputs for the equivalence check, in model input space.

    Rows: zeros; the normalized raw-zero state; every state dimension at its low and high range
    endpoint together; each dimension alone at its low / high endpoint (others at the normalized zero).
    Ranges follow the manifest's ``unit_mode`` (``so101_norm``: arm joints ``[-100, 100]``, gripper (last
    state dimension) ``[0, 100]``; ``rad``: ``[-pi, pi]``, the fallback joint range of
    :mod:`rebot_companion.units`) and are normalized with ``normalization.state_mean`` / ``state_std``
    when present. Inputs beyond the state dimensions stay 0. At most ``3 + 2 * state_dim`` rows.
    """
    if isinstance(in_dim, bool) or not isinstance(in_dim, int) or in_dim < 1:
        raise RmlpExportError(f"in_dim must be >= 1, got {in_dim!r}")
    m = manifest if isinstance(manifest, dict) else {}
    state_dim = in_dim
    shape = ((m.get("inputs") or {}).get("state") or {}).get("shape") if isinstance(m.get("inputs"), dict) else None
    if isinstance(shape, (list, tuple)) and shape and isinstance(shape[-1], int) and shape[-1] > 0:
        state_dim = min(int(shape[-1]), in_dim)
    if m.get("unit_mode") == "so101_norm":
        lo = np.full(state_dim, -100.0)
        hi = np.full(state_dim, 100.0)
        lo[-1] = 0.0  # gripper openness
    else:
        lo = np.full(state_dim, -math.pi)
        hi = np.full(state_dim, math.pi)
    raw_zero = np.zeros(state_dim)
    norm = m.get("normalization") if isinstance(m.get("normalization"), dict) else {}
    mean, std = norm.get("state_mean"), norm.get("state_std")

    def to_model(v: np.ndarray) -> np.ndarray:
        out = np.zeros(in_dim)
        if isinstance(mean, (list, tuple)) and isinstance(std, (list, tuple)) and len(mean) == len(std) >= state_dim:
            mu = np.asarray(mean[:state_dim], dtype=np.float64)
            sd = np.asarray(std[:state_dim], dtype=np.float64)
            sd = np.where(np.abs(sd) > 1e-12, sd, 1.0)
            v = (v - mu) / sd
        out[:state_dim] = v
        return out

    rows = [np.zeros(in_dim), to_model(raw_zero), to_model(lo), to_model(hi)]
    for i in range(state_dim):
        for end in (lo, hi):
            v = raw_zero.copy()
            v[i] = end[i]
            rows.append(to_model(v))
    out = np.asarray(rows, dtype=np.float32)
    # drop duplicate rows (e.g. zeros twice without normalization) to keep the check cheap
    _, idx = np.unique(out, axis=0, return_index=True)
    return out[np.sort(idx)]


def _is_ort_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def require_ort_for_verification() -> None:
    """Raise :class:`RmlpExportError` when ONNX Runtime is missing for a requested equivalence check."""
    if not _is_ort_available():
        raise RmlpExportError(
            "ONNX/RMLP equivalence verification was requested but onnxruntime is not installed; "
            "install it (uv sync --extra onnx) or pass --no-verify-ort / verify_ort=False to skip the check"
        )


def _manifest_dict(policy_json_bytes: bytes) -> dict[str, Any]:
    try:
        data = json.loads(policy_json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_bytes_atomic(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp-", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_paired_bytes_atomic(
    first_target: Path,
    first_payload: bytes,
    second_target: Path,
    second_payload: bytes,
) -> None:
    """Atomically stage two files with fsync and replace ``first_target`` before ``second_target``.

    Backs up an existing ``first_target`` (preserving mode and best-effort owner) and restores it
    if replacing ``second_target`` fails, or removes newly created ``first_target``.
    """
    first_target.parent.mkdir(parents=True, exist_ok=True)
    second_target.parent.mkdir(parents=True, exist_ok=True)
    fd_1: int | None = None
    fd_2: int | None = None
    fd_bak: int | None = None
    tmp_1: Path | None = None
    tmp_2: Path | None = None
    backup_1: Path | None = None
    retain_backup = False
    try:
        had_existing_first = first_target.exists()
        if had_existing_first:
            orig_stat = first_target.stat()
            orig_mode = stat.S_IMODE(orig_stat.st_mode)
            orig_first_bytes = first_target.read_bytes()
            fd_bak, backup_1_name = tempfile.mkstemp(
                prefix=f".{first_target.name}.bak-",
                dir=str(first_target.parent),
            )
            backup_1 = Path(backup_1_name)
            with os.fdopen(fd_bak, "wb") as fb:
                fd_bak = None
                fb.write(orig_first_bytes)
                fb.flush()
                bak_fd = fb.fileno()
                if hasattr(os, "fchown"):
                    try:
                        os.fchown(bak_fd, orig_stat.st_uid, orig_stat.st_gid)
                    except OSError:
                        pass
                elif hasattr(os, "chown"):
                    try:
                        os.chown(backup_1, orig_stat.st_uid, orig_stat.st_gid)
                    except OSError:
                        pass
                if hasattr(os, "fchmod"):
                    os.fchmod(bak_fd, orig_mode)
                else:
                    os.chmod(backup_1, orig_mode)
                os.fsync(bak_fd)

        fd_1, tmp_1_name = tempfile.mkstemp(prefix=f".{first_target.name}.tmp-", dir=str(first_target.parent))
        tmp_1 = Path(tmp_1_name)
        with os.fdopen(fd_1, "wb") as f1:
            fd_1 = None
            f1.write(first_payload)
            f1.flush()
            os.fsync(f1.fileno())
        fd_2, tmp_2_name = tempfile.mkstemp(prefix=f".{second_target.name}.tmp-", dir=str(second_target.parent))
        tmp_2 = Path(tmp_2_name)
        with os.fdopen(fd_2, "wb") as f2:
            fd_2 = None
            f2.write(second_payload)
            f2.flush()
            os.fsync(f2.fileno())

        os.replace(tmp_1, first_target)
        tmp_1 = None
        try:
            os.replace(tmp_2, second_target)
            tmp_2 = None
        except BaseException as replace_exc:
            if had_existing_first and backup_1 is not None:
                try:
                    os.replace(backup_1, first_target)
                    backup_1 = None
                except OSError as restore_exc:
                    retain_backup = True
                    raise RmlpExportError(
                        f"{second_target.name} replace failed ({replace_exc}); failed to restore {first_target} "
                        f"({restore_exc}); recovery copy retained at {backup_1}"
                    ) from replace_exc
            else:
                try:
                    first_target.unlink(missing_ok=True)
                except OSError as unlink_exc:
                    raise RmlpExportError(
                        f"{second_target.name} replace failed ({replace_exc}); "
                        f"failed to remove newly written {first_target} ({unlink_exc}); "
                        f"inconsistent model retained at {first_target}"
                    ) from replace_exc
            raise

        _fsync_dir_best_effort(first_target.parent)
        if second_target.parent != first_target.parent:
            _fsync_dir_best_effort(second_target.parent)
    finally:
        for fd in (fd_1, fd_2, fd_bak):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        for leftover in (tmp_1, tmp_2, None if retain_backup else backup_1):
            if leftover is not None:
                leftover.unlink(missing_ok=True)


def _resolve_manifest_state_dim(manifest_dict: dict[str, Any], action_dim: int) -> int:
    raw_inputs = manifest_dict.get("inputs")
    if isinstance(raw_inputs, dict) and isinstance(raw_inputs.get("state"), dict):
        shape = raw_inputs["state"].get("shape")
        if (
            isinstance(shape, (list, tuple))
            and shape
            and isinstance(shape[-1], int)
            and not isinstance(shape[-1], bool)
            and shape[-1] > 0
        ):
            return int(shape[-1])
    return action_dim


def _compute_file_sha256(path: str | Path, label: str, *, require_json_dict: bool = False) -> str:
    try:
        p = Path(path).expanduser().resolve()
    except OSError as exc:
        raise RmlpExportError(f"Cannot resolve {label} path {path!r}: {exc}") from exc
    if not p.is_file():
        raise RmlpExportError(f"{label} file not found: {p}")
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise RmlpExportError(f"Failed to read {label} file {p}: {exc}") from exc
    if not data:
        raise RmlpExportError(f"{label} file is empty: {p}")
    if require_json_dict:
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RmlpExportError(f"{label} is not valid UTF-8 JSON ({p}): {exc}") from exc
        if not isinstance(parsed, dict):
            raise RmlpExportError(f"{label} must contain a JSON object ({p})")
    return hashlib.sha256(data).hexdigest()


_EXPORT_DIR_LOCKS_GUARD = threading.Lock()
_EXPORT_DIR_LOCKS: dict[Path, list[Any]] = {}


@contextlib.contextmanager
def _export_dir_lock(directory: Path) -> Iterator[None]:
    resolved = directory.resolve()
    with _EXPORT_DIR_LOCKS_GUARD:
        entry = _EXPORT_DIR_LOCKS.get(resolved)
        if entry is None:
            entry = [threading.Lock(), 0]
            _EXPORT_DIR_LOCKS[resolved] = entry
        entry[1] += 1
        thread_lock: threading.Lock = entry[0]

    try:
        with thread_lock:
            lock_fd: int | None = None
            if fcntl is not None:
                digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:24]
                lock_path = Path(tempfile.gettempdir()) / f"rebot-rmlp-export-{digest}.lock"
                lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX)
                except BaseException:
                    os.close(lock_fd)
                    raise
            try:
                yield
            finally:
                if lock_fd is not None:
                    try:
                        if fcntl is not None:
                            fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    finally:
                        os.close(lock_fd)
    finally:
        with _EXPORT_DIR_LOCKS_GUARD:
            cur = _EXPORT_DIR_LOCKS.get(resolved)
            if cur is entry:
                entry[1] -= 1
                if entry[1] <= 0:
                    _EXPORT_DIR_LOCKS.pop(resolved, None)


def _fsync_dir_best_effort(directory: Path) -> None:
    if os.name != "posix":
        return
    dir_fd: int | None = None
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        if dir_fd is not None:
            try:
                os.close(dir_fd)
            except OSError:
                pass


def export_rmlp_for_policy_dir(
    policy_dir: str | Path,
    *,
    out_name: str = "model.rmlp",
    verify_ort: bool = True,
    encoder_path: str | Path | None = None,
    preprocess_path: str | Path | None = None,
) -> dict[str, Any]:
    """Convert ``policy_dir``'s referenced ONNX model to ``RMLP\\x01`` and return provenance metadata."""
    if not isinstance(out_name, str) or not out_name.strip():
        raise RmlpExportError(f"out_name must be a non-empty relative path, got {out_name!r}")
    rel_out = Path(out_name.strip())
    if rel_out.is_absolute() or any(part == ".." for part in rel_out.parts):
        raise RmlpExportError(f"out_name must be a safe relative path inside policy_dir, got {out_name!r}")

    if (encoder_path is not None) != (preprocess_path is not None):
        raise RmlpExportError("Both encoder_path and preprocess_path must be provided together")

    try:
        lock_dir = Path(policy_dir).expanduser().resolve()
    except OSError as exc:
        raise RmlpExportError(f"Cannot resolve policy directory {policy_dir!r}: {exc}") from exc

    with _export_dir_lock(lock_dir):
        try:
            dir_path, policy_json_path, _pj_bytes, _model_rel, model_path, onnx_bytes = _resolve_policy_dir_files(
                policy_dir
            )
        except ReleaseGateError as exc:
            raise RmlpExportError(str(exc)) from exc

        target_path = (dir_path / rel_out).resolve()
        try:
            out_rel_posix = target_path.relative_to(dir_path).as_posix()
        except ValueError:
            raise RmlpExportError(f"out_name {out_name!r} escapes {dir_path}") from None
        forbidden_targets = {model_path.resolve(), policy_json_path.resolve()}
        if encoder_path is not None:
            forbidden_targets.add(Path(encoder_path).expanduser().resolve())
        if preprocess_path is not None:
            forbidden_targets.add(Path(preprocess_path).expanduser().resolve())
        if target_path in forbidden_targets:
            raise RmlpExportError(f"out_name {out_name!r} must not overwrite {target_path.name}")

        manifest_dict = copy.deepcopy(_manifest_dict(_pj_bytes))
        vision_cfg = manifest_dict.get("vision")
        update_manifest_hashes = False
        if encoder_path is not None and preprocess_path is not None:
            if not isinstance(vision_cfg, dict) or (
                vision_cfg.get("source") != VIDEO_EMBEDDING_SOURCE and vision_cfg.get("layout") != EMBEDDING_V1_LAYOUT
            ):
                raise RmlpExportError(
                    "encoder_path and preprocess_path require vision.source='video_embedding' in policy.json"
                )
            enc_sha = _compute_file_sha256(encoder_path, "encoder_artifact")
            prep_sha = _compute_file_sha256(preprocess_path, "preprocess_config", require_json_dict=True)
            for key, actual_sha, arg_label in (
                ("encoder_artifact_sha256", enc_sha, "encoder_path"),
                ("preprocess_config_sha256", prep_sha, "preprocess_path"),
            ):
                existing = vision_cfg.get(key)
                if existing is not None and str(existing).strip().lower() != actual_sha:
                    raise RmlpExportError(
                        f"Existing policy.json vision.{key} ({existing}) does not match "
                        f"supplied {arg_label} ({actual_sha})"
                    )
                if existing is None:
                    vision_cfg[key] = actual_sha
                    update_manifest_hashes = True
            if update_manifest_hashes:
                manifest_dict["vision"] = vision_cfg

        if vision_cfg is not None:
            raw_action_dim = manifest_dict.get("action_dim")
            if isinstance(raw_action_dim, bool) or not isinstance(raw_action_dim, int):
                raise RmlpExportError(f"policy.json action_dim must be an int, got {raw_action_dim!r}")
            state_dim = _resolve_manifest_state_dim(manifest_dict, int(raw_action_dim))
            try:
                manifest_dict["vision"] = validate_vision_spec(vision_cfg, state_dim=state_dim)
            except ValueError as exc:
                raise RmlpExportError(str(exc)) from exc

        if verify_ort:
            require_ort_for_verification()

        artifact = extract_mlp_from_onnx_bytes(onnx_bytes)
        rmlp_bytes = artifact.to_rmlp_bytes()
        decode_rmlp_bytes(rmlp_bytes)

        if vision_cfg is not None:
            try:
                validate_rmlp_against_manifest(rmlp_bytes, manifest_dict)
            except ValueError as exc:
                raise RmlpExportError(str(exc)) from exc

        max_abs_diff: float | None = None
        if verify_ort:
            # every check runs before the output file is replaced
            max_abs_diff = verify_onnx_rmlp_equivalence(
                onnx_bytes,
                rmlp_bytes,
                extra_samples=boundary_probe_inputs(manifest_dict, artifact.input_dim),
            )

        if update_manifest_hashes:
            manifest_bytes = (json.dumps(manifest_dict, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            # Publish .rmlp before policy.json so the manifest never points to an unpublished binary.
            _write_paired_bytes_atomic(target_path, rmlp_bytes, policy_json_path.resolve(), manifest_bytes)
        else:
            _write_bytes_atomic(target_path, rmlp_bytes)

    prov: dict[str, Any] = {
        "rmlp_file": out_rel_posix,
        "rmlp_sha256": hashlib.sha256(rmlp_bytes).hexdigest(),
        "source_onnx_sha256": artifact.source_onnx_sha256,
        "converter_version": CONVERTER_VERSION,
        "input_dim": artifact.input_dim,
        "output_dim": artifact.output_dim,
        "num_layers": len(artifact.layers),
        "max_abs_diff": max_abs_diff,
    }
    vis = manifest_dict.get("vision")
    if isinstance(vis, dict) and vis.get("source") == VIDEO_EMBEDDING_SOURCE:
        prov["encoder_artifact_sha256"] = vis["encoder_artifact_sha256"]
        prov["preprocess_config_sha256"] = vis["preprocess_config_sha256"]
    return prov


def validate_rmlp_against_manifest(
    rmlp_bytes: bytes | bytearray | memoryview,
    manifest_dict: dict[str, Any],
) -> list[RmlpLayer]:
    """Decode ``rmlp_bytes`` and verify input/output dimensions and vision width budget against ``policy.json``."""
    layers = decode_rmlp_bytes(rmlp_bytes)
    if not isinstance(manifest_dict, dict):
        raise ValueError(f"policy.json manifest must be a dict, got {type(manifest_dict).__name__}")
    raw_action_dim = manifest_dict.get("action_dim")
    if isinstance(raw_action_dim, bool) or not isinstance(raw_action_dim, int):
        raise ValueError(f"policy.json action_dim must be an int, got {raw_action_dim!r}")
    action_dim = int(raw_action_dim)
    state_dim = _resolve_manifest_state_dim(manifest_dict, action_dim)

    vision_cfg = manifest_dict.get("vision")
    vision_dim = 0
    if vision_cfg is not None:
        validated_vision = validate_vision_spec(vision_cfg, state_dim=state_dim)
        if validated_vision.get("source") == VIDEO_EMBEDDING_SOURCE:
            vision_dim = int(validated_vision["embedding_dim"]) * int(validated_vision["history_len"])
        elif validated_vision.get("layout") == TOP1_BOX_NORM_V1_LAYOUT:
            vision_dim = 6

    chunking_cfg = manifest_dict.get("chunking")
    chunk_size = 1
    if chunking_cfg is not None:
        validated_chunking = validate_chunking_spec(chunking_cfg, action_dim=action_dim)
        chunk_size = int(validated_chunking["chunk_size"])

    expected_in = state_dim + vision_dim
    expected_out = action_dim * chunk_size
    actual_in = layers[0].in_dim
    actual_out = layers[-1].out_dim
    if actual_in != expected_in:
        raise ValueError(
            f"RMLP input_dim ({actual_in}) does not match policy.json expected input dim "
            f"({expected_in} = state_dim {state_dim} + vision_dim {vision_dim})"
        )
    if actual_out != expected_out:
        if chunk_size > 1:
            raise ValueError(
                f"RMLP output_dim ({actual_out}) does not match policy.json "
                f"chunk_size * action_dim ({chunk_size} * {action_dim} = {expected_out})"
            )
        raise ValueError(
            f"RMLP output_dim ({actual_out}) does not match policy.json action_dim ({action_dim})"
        )
    return layers


__all__ = [
    "CONVERTER_VERSION",
    "MAX_DIM",
    "MAX_LAYERS",
    "MAX_MACS",
    "MAX_PARAMS",
    "RMLP_MAGIC",
    "RmlpActivation",
    "RmlpArtifact",
    "RmlpExportError",
    "RmlpLayer",
    "boundary_probe_inputs",
    "decode_rmlp_bytes",
    "encode_rmlp_bytes",
    "eval_rmlp_numpy",
    "export_rmlp_for_policy_dir",
    "extract_mlp_from_onnx_bytes",
    "require_ort_for_verification",
    "validate_rmlp_against_manifest",
    "verify_onnx_rmlp_equivalence",
]
