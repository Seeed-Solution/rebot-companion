"""Unified ONNX Policy runtime, validator and scaffolder for reBot companion.

Contract specification: ``policy.json`` + ``model.onnx``.
Usable in both Python (onnxruntime) and browser / web cockpit (onnxruntime-web).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .onnx_manifest import _SHA256_HEX_RE as _SHA256_HEX_RE
from .onnx_manifest import EMBEDDING_V1_LAYOUT as EMBEDDING_V1_LAYOUT
from .onnx_manifest import MAX_CHUNK_SIZE as MAX_CHUNK_SIZE
from .onnx_manifest import MAX_EMBEDDING_STALENESS_MS as MAX_EMBEDDING_STALENESS_MS
from .onnx_manifest import MAX_EMBEDDING_WINDOW_SPAN_MS as MAX_EMBEDDING_WINDOW_SPAN_MS
from .onnx_manifest import MAX_OPEN_LOOP_HORIZON_MS as MAX_OPEN_LOOP_HORIZON_MS
from .onnx_manifest import MAX_POLICY_INPUT_DIM as MAX_POLICY_INPUT_DIM
from .onnx_manifest import MAX_POLICY_OUTPUT_DIM as MAX_POLICY_OUTPUT_DIM
from .onnx_manifest import MAX_TEMPORAL_ENSEMBLE_K as MAX_TEMPORAL_ENSEMBLE_K
from .onnx_manifest import ONNX_POLICY_FORMAT as ONNX_POLICY_FORMAT
from .onnx_manifest import ROBOT_ALIASES as ROBOT_ALIASES
from .onnx_manifest import SUPPORTED_ACTION_DIMS as SUPPORTED_ACTION_DIMS
from .onnx_manifest import SUPPORTED_ROBOTS as SUPPORTED_ROBOTS
from .onnx_manifest import SUPPORTED_UNIT_MODES as SUPPORTED_UNIT_MODES
from .onnx_manifest import TOP1_BOX_NORM_V1_LAYOUT as TOP1_BOX_NORM_V1_LAYOUT
from .onnx_manifest import VIDEO_EMBEDDING_SOURCE as VIDEO_EMBEDDING_SOURCE
from .onnx_manifest import OnnxPolicyManifest as OnnxPolicyManifest
from .onnx_manifest import _is_valid_onnx_batch_dim as _is_valid_onnx_batch_dim
from .onnx_manifest import _onnx_dim_matches as _onnx_dim_matches
from .onnx_manifest import _parse_joint_names as _parse_joint_names
from .onnx_manifest import _require_bounded_ms as _require_bounded_ms
from .onnx_manifest import _require_pos_int as _require_pos_int
from .onnx_manifest import _require_sha256_hex as _require_sha256_hex
from .onnx_manifest import allowed_concrete_action_shapes as allowed_concrete_action_shapes
from .onnx_manifest import canonical_robot_id as canonical_robot_id
from .onnx_manifest import format_expected_action_shapes as format_expected_action_shapes
from .onnx_manifest import is_compatible_onnx_action_shape as is_compatible_onnx_action_shape
from .onnx_manifest import is_unflattened_chunk_onnx_shape as is_unflattened_chunk_onnx_shape
from .onnx_manifest import load_onnx_manifest as load_onnx_manifest
from .onnx_manifest import validate_action_output_shape as validate_action_output_shape
from .onnx_manifest import validate_chunking_horizon as validate_chunking_horizon
from .onnx_manifest import validate_chunking_spec as validate_chunking_spec
from .onnx_manifest import validate_execution_contract as validate_execution_contract
from .onnx_manifest import validate_image_spec as validate_image_spec
from .onnx_manifest import validate_normalization_stats as validate_normalization_stats
from .onnx_manifest import validate_policy_dir as validate_policy_dir
from .onnx_manifest import validate_vision_spec as validate_vision_spec
from .onnx_residual import ALLOWED_RESIDUAL_KEYS as ALLOWED_RESIDUAL_KEYS
from .onnx_residual import ALLOWED_RESIDUAL_NORM_KEYS as ALLOWED_RESIDUAL_NORM_KEYS
from .onnx_residual import ResidualActionNorm as ResidualActionNorm
from .onnx_residual import ResidualPolicySpec as ResidualPolicySpec
from .onnx_residual import is_rmlp_path as is_rmlp_path
from .onnx_residual import parse_residual_spec as parse_residual_spec
from .onnx_residual import validate_residual_spec as validate_residual_spec

# ---------------------------------------------------------------------------
# Pure-Python Minimal ONNX Protobuf Wire-Format Serializer
# ---------------------------------------------------------------------------


def _encode_varint(value: int) -> bytes:
    """Encode an integer as a standard protobuf varint (64-bit safe)."""
    bits = value & 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        b = bits & 0x7F
        bits >>= 7
        if bits:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _encode_tag(field_number: int, wire_type: int) -> bytes:
    return _encode_varint((field_number << 3) | wire_type)


def _encode_int(field_number: int, val: int) -> bytes:
    return _encode_tag(field_number, 0) + _encode_varint(val)


def _encode_string(field_number: int, s: str) -> bytes:
    b = s.encode("utf-8")
    return _encode_tag(field_number, 2) + _encode_varint(len(b)) + b


def _encode_bytes(field_number: int, b: bytes) -> bytes:
    return _encode_tag(field_number, 2) + _encode_varint(len(b)) + b


def _encode_message(field_number: int, msg: bytes) -> bytes:
    return _encode_tag(field_number, 2) + _encode_varint(len(msg)) + msg


def _make_dim(d: int | str) -> bytes:
    # Dimension: 1=dim_value (int64), 2=dim_param (string)
    if isinstance(d, int):
        return _encode_int(1, d)
    return _encode_string(2, str(d))


def _make_shape(dims: Sequence[int | str]) -> bytes:
    # TensorShapeProto: repeated Dimension dim = 1
    return b"".join(_encode_message(1, _make_dim(d)) for d in dims)


def _make_tensor_type(elem_type: int, dims: Sequence[int | str]) -> bytes:
    # TypeProto.Tensor: elem_type=1, shape=2
    t = _encode_int(1, elem_type) + _encode_message(2, _make_shape(dims))
    # TypeProto: tensor_type = 1
    return _encode_message(1, t)


def _make_value_info(name: str, elem_type: int, dims: Sequence[int | str]) -> bytes:
    # ValueInfoProto: name=1, type=2
    return _encode_string(1, name) + _encode_message(2, _make_tensor_type(elem_type, dims))


def _make_tensor(name: str, array: np.ndarray) -> bytes:
    # TensorProto: dims=1, data_type=2 (FLOAT=1), name=8, raw_data=9
    arr_f32 = np.ascontiguousarray(array, dtype=np.float32)
    b_dims = b"".join(_encode_int(1, int(d)) for d in arr_f32.shape)
    b_dtype = _encode_int(2, 1)  # FLOAT
    b_name = _encode_string(8, name)
    b_raw = _encode_bytes(9, arr_f32.tobytes())
    return b_dims + b_dtype + b_name + b_raw


def _make_node(op_type: str, inputs: Sequence[str], outputs: Sequence[str], name: str = "") -> bytes:
    # NodeProto: input=1, output=2, name=3, op_type=4
    parts = []
    for inp in inputs:
        parts.append(_encode_string(1, inp))
    for out in outputs:
        parts.append(_encode_string(2, out))
    if name:
        parts.append(_encode_string(3, name))
    parts.append(_encode_string(4, op_type))
    return b"".join(parts)


def build_linear_onnx_bytes(
    input_name: str,
    output_name: str,
    weight: np.ndarray,
    bias: np.ndarray,
    ir_version: int = 8,
    opset_version: int = 13,
) -> bytes:
    """Build a minimal valid ONNX ModelProto bytes representing ``output = input @ weight + bias``.

    Uses ONLY Python standard library + numpy with zero dependency on the onnx or torch
    packages. Produces a ModelProto compatible with both onnxruntime and onnxruntime-web.

    Args:
        input_name: Name of the input tensor (e.g. "observation.state").
        output_name: Name of the output tensor (e.g. "action").
        weight: 2D numpy array of shape (in_dim, out_dim).
        bias: 1D numpy array of shape (out_dim,).
        ir_version: ONNX IR version (default 8).
        opset_version: ONNX operator set version (default 13).
    """
    w = np.asarray(weight, dtype=np.float32)
    b = np.asarray(bias, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"weight must be a 2D array, got shape {w.shape}")
    in_dim, out_dim = w.shape
    if b.ndim == 2 and b.shape[0] == 1:
        b = b.squeeze(0)
    if b.ndim != 1 or b.shape[0] != out_dim:
        raise ValueError(f"bias shape must match out_dim {out_dim}, got {b.shape}")

    t_w = _make_tensor("W_weight", w)
    t_b = _make_tensor("B_bias", b)

    node_matmul = _make_node("MatMul", [input_name, "W_weight"], ["linear_mm_out"], "node_matmul")
    node_add = _make_node("Add", ["linear_mm_out", "B_bias"], [output_name], "node_add")

    vi_in = _make_value_info(input_name, 1, [1, in_dim])
    vi_out = _make_value_info(output_name, 1, [1, out_dim])

    # GraphProto: node=1, name=2, initializer=5, input=11, output=12
    graph_parts = [
        _encode_message(1, node_matmul),
        _encode_message(1, node_add),
        _encode_string(2, "linear_policy_graph"),
        _encode_message(5, t_w),
        _encode_message(5, t_b),
        _encode_message(11, vi_in),
        _encode_message(12, vi_out),
    ]
    graph = b"".join(graph_parts)

    # OperatorSetIdProto: domain=1, version=2
    opset = _encode_string(1, "") + _encode_int(2, opset_version)

    # ModelProto: ir_version=1, producer_name=2, graph=7, opset_import=8
    model = (
        _encode_int(1, ir_version)
        + _encode_string(2, "rebot-companion")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )
    return model


def _build_multimodal_linear_onnx_bytes(
    state_input_name: str,
    image_input_name: str,
    output_name: str,
    action_dim: int,
    image_shape: tuple[int, int, int] = (3, 224, 224),
    image_layout: str = "NCHW",
    ir_version: int = 8,
    opset_version: int = 13,
) -> bytes:
    """Build a minimal valid multimodal ONNX ModelProto bytes with state and wrist image.

    Graph (NCHW):
        state_mm = MatMul(state, I)
        gap_out = GlobalAveragePool(image)
        flat_out = Flatten(gap_out)
        img_mm = MatMul(flat_out, zeros)
        state_b = Add(state_mm, zeros)
        action = Add(state_b, img_mm)

    Graph (NHWC):
        state_mm = MatMul(state, I)
        flat_out = Flatten(image)
        img_mm = MatMul(flat_out, zeros)
        state_b = Add(state_mm, zeros)
        action = Add(state_b, img_mm)
    """
    w_state = np.eye(action_dim, dtype=np.float32)
    b_state = np.zeros(action_dim, dtype=np.float32)

    is_nhwc = image_layout.upper() == "NHWC"
    if is_nhwc:
        in_img_features = int(np.prod(image_shape))
        w_img = np.zeros((in_img_features, action_dim), dtype=np.float32)
    else:
        w_img = np.zeros((image_shape[0], action_dim), dtype=np.float32)

    t_w = _make_tensor("W_state", w_state)
    t_b = _make_tensor("B_state", b_state)
    t_w_img = _make_tensor("W_img", w_img)

    n_state_mm = _make_node("MatMul", [state_input_name, "W_state"], ["state_mm"], "n_state_mm")
    if is_nhwc:
        n_flat = _make_node("Flatten", [image_input_name], ["flat_out"], "n_flat")
        img_nodes = [n_flat]
    else:
        n_gap = _make_node("GlobalAveragePool", [image_input_name], ["gap_out"], "n_gap")
        n_flat = _make_node("Flatten", ["gap_out"], ["flat_out"], "n_flat")
        img_nodes = [n_gap, n_flat]
    n_img_mm = _make_node("MatMul", ["flat_out", "W_img"], ["img_mm"], "n_img_mm")
    n_state_b = _make_node("Add", ["state_mm", "B_state"], ["state_b"], "n_state_b")
    n_out = _make_node("Add", ["state_b", "img_mm"], [output_name], "n_out")

    vi_state = _make_value_info(state_input_name, 1, [1, action_dim])
    vi_image = _make_value_info(image_input_name, 1, [1, *image_shape])
    vi_out = _make_value_info(output_name, 1, [1, action_dim])

    graph_parts = [
        _encode_message(1, n_state_mm),
        *[_encode_message(1, node) for node in img_nodes],
        _encode_message(1, n_img_mm),
        _encode_message(1, n_state_b),
        _encode_message(1, n_out),
        _encode_string(2, "multimodal_policy_graph"),
        _encode_message(5, t_w),
        _encode_message(5, t_b),
        _encode_message(5, t_w_img),
        _encode_message(11, vi_state),
        _encode_message(11, vi_image),
        _encode_message(12, vi_out),
    ]
    graph = b"".join(graph_parts)
    opset = _encode_string(1, "") + _encode_int(2, opset_version)

    model = (
        _encode_int(1, ir_version)
        + _encode_string(2, "rebot-companion")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )
    return model


def resolve_scaffold_joint_names(
    joint_names: Sequence[str] | None,
    host: str | None,
    action_dim: int,
    *,
    transport: Any = None,
) -> tuple[str, ...]:
    """``joint_names`` for a scaffolded policy: given explicitly, or read from armd's observation schema."""
    if joint_names is not None and host is not None:
        raise ValueError("pass either joint_names or host, not both")
    source = "joint_names"
    if joint_names is None:
        if host is None:
            raise ValueError(
                "joint_names is required for a policy package (armd refuses one without them): pass "
                "joint_names=[...] in armd's joint order, or host=<armd address> to read them from "
                "GET /api/v1/observation/schema (rebot-scene init --kind policy --host / --joint-names)"
            )
        from rebot._http import host_url
        from rebot.client import ArmdClient

        url = host_url("http", host, 8765)
        joint_names = ArmdClient(url, transport=transport).get_schema().joint_names
        source = f"armd at {url}"
        if not joint_names:
            raise ValueError(f"{source} reports no joint_names in its observation schema")
    names = _parse_joint_names(list(joint_names), "joint_names")
    if len(names) != action_dim:
        raise ValueError(f"{source} gives {len(names)} joint names, but action_dim is {action_dim}")
    return names


def scaffold_onnx_policy(
    target_dir: str | Path,
    policy_id: str,
    action_dim: int = 7,
    robot: str = "b601dm",
    include_image: bool = False,
    overwrite: bool = False,
    image_layout: str = "NCHW",
    *,
    joint_names: Sequence[str] | None = None,
    host: str | None = None,
    transport: Any = None,
) -> Path:
    """Scaffold a new valid ONNX policy package directory with ``policy.json`` and ``model.onnx``.

    ``policy.json`` always carries ``joint_names`` (armd rc12 refuses a policy without them): pass them
    (armd's joint order, as in ``GET /api/v1/observation/schema``) or ``host`` to read them from that armd.
    Without either, or with a count other than ``action_dim``, it raises ``ValueError``.

    Args:
        target_dir: Directory where the policy package will be created.
        policy_id: Unique identifier / name for the policy.
        action_dim: Number of action degrees of freedom (6 or 7).
        robot: Target robot ("b601dm" or "so-arm101").
        include_image: Whether to wire a wrist camera image input into the manifest and model.
        overwrite: Whether to overwrite existing files if target_dir exists.
        image_layout: Tensor layout for the image input ("NCHW" or "NHWC").
        joint_names: Joint names in armd's order, one per action dimension.
        host: armd address (``192.168.42.1``, ``host:port`` or a URL) to read ``joint_names`` from instead.
        transport: HTTP transport for ``host`` (tests).

    Returns:
        The Path to the created policy directory.
    """
    names = resolve_scaffold_joint_names(joint_names, host, action_dim, transport=transport)
    dest = Path(target_dir).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Target directory {dest} already exists and overwrite is False")

    dest.mkdir(parents=True, exist_ok=True)

    state_input_name = "observation.state"
    image_input_name = "observation.images.wrist"
    action_output_name = "action"

    inputs: dict[str, dict[str, Any]] = {
        "state": {
            "name": state_input_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        }
    }
    if include_image:
        layout_upper = image_layout.upper()
        if layout_upper not in ("NCHW", "NHWC"):
            raise ValueError(f"image_layout must be 'NCHW' or 'NHWC', got {image_layout!r}")
        shape = [1, 3, 224, 224] if layout_upper == "NCHW" else [1, 224, 224, 3]
        inputs["image"] = {
            "name": image_input_name,
            "shape": shape,
            "dtype": "float32",
            "layout": layout_upper,
            "scale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        }

    outputs: dict[str, dict[str, Any]] = {
        "action": {
            "name": action_output_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        }
    }

    manifest = OnnxPolicyManifest(
        format=ONNX_POLICY_FORMAT,
        name=policy_id,
        robot=robot,
        fps=30,
        action_dim=action_dim,
        unit_mode="rad",
        model_file="model.onnx",
        inputs=inputs,
        outputs=outputs,
        normalization={},
        description=f"Scaffolded ONNX policy {policy_id}",
        joint_names=names,
    )
    manifest.save(dest / "policy.json")

    if include_image:
        onnx_bytes = _build_multimodal_linear_onnx_bytes(
            state_input_name=state_input_name,
            image_input_name=image_input_name,
            output_name=action_output_name,
            action_dim=action_dim,
            image_shape=(3, 224, 224) if layout_upper == "NCHW" else (224, 224, 3),
            image_layout=layout_upper,
        )
    else:
        w = np.eye(action_dim, dtype=np.float32)
        b = np.zeros(action_dim, dtype=np.float32)
        onnx_bytes = build_linear_onnx_bytes(state_input_name, action_output_name, w, b)

    (dest / "model.onnx").write_bytes(onnx_bytes)
    return dest


DEFAULT_CLOSED_LOOP_TARGET_Q = [0.08, -0.35, 0.55, 0.0, 1.15, 0.0, 0.0]
DEFAULT_CLOSED_LOOP_W_IMG = np.array(
    [
        [0.02, -0.02, 0.01, 0.0, 0.01, 0.0, 0.0],
        [-0.03, 0.03, 0.02, 0.0, -0.02, 0.0, 0.0],
        [0.01, -0.01, 0.0, 0.0, 0.01, 0.0, 0.0],
    ],
    dtype=np.float32,
)


def build_closed_loop_multimodal_onnx_bytes(
    state_input_name: str = "observation.state",
    image_input_name: str = "observation.images.wrist",
    output_name: str = "action",
    action_dim: int = 7,
    target_q: Sequence[float] | None = None,
    state_gain: float = 0.88,
    image_layout: str = "NCHW",
    image_hw: tuple[int, int] = (64, 64),
    w_img: np.ndarray | None = None,
    ir_version: int = 8,
    opset_version: int = 13,
) -> bytes:
    """Build an ONNX ModelProto for closed-loop contraction + camera control.

    The model computes:
        action = state @ W_state + B_state + image_features @ W_img
    where W_state = state_gain * I, B_state = (1.0 - state_gain) * target_q.
    """
    if target_q is None:
        target_arr = np.array(DEFAULT_CLOSED_LOOP_TARGET_Q[:action_dim], dtype=np.float32)
    else:
        target_arr = np.asarray(target_q, dtype=np.float32).reshape(-1)
        if target_arr.shape[0] != action_dim:
            raise ValueError(f"target_q length ({target_arr.shape[0]}) must match action_dim ({action_dim})")

    w_state = (float(state_gain) * np.eye(action_dim)).astype(np.float32)
    b_state = ((1.0 - float(state_gain)) * target_arr).astype(np.float32)

    if w_img is None:
        base_w_img = DEFAULT_CLOSED_LOOP_W_IMG[:, :action_dim]
    else:
        base_w_img = np.asarray(w_img, dtype=np.float32)

    layout = image_layout.upper()
    h, w = int(image_hw[0]), int(image_hw[1])
    is_nhwc = layout == "NHWC"

    if is_nhwc:
        img_shape = (h, w, 3)
        w_img_tensor = np.tile(base_w_img / float(h * w), (h * w, 1)).astype(np.float32)
    else:
        img_shape = (3, h, w)
        w_img_tensor = base_w_img.astype(np.float32)

    t_w = _make_tensor("W_state", w_state)
    t_b = _make_tensor("B_state", b_state)
    t_w_img = _make_tensor("W_img", w_img_tensor)

    n_state_mm = _make_node("MatMul", [state_input_name, "W_state"], ["state_mm"], "n_state_mm")
    if is_nhwc:
        n_flat = _make_node("Flatten", [image_input_name], ["flat_out"], "n_flat")
        img_nodes = [n_flat]
    else:
        n_gap = _make_node("GlobalAveragePool", [image_input_name], ["gap_out"], "n_gap")
        n_flat = _make_node("Flatten", ["gap_out"], ["flat_out"], "n_flat")
        img_nodes = [n_gap, n_flat]
    n_img_mm = _make_node("MatMul", ["flat_out", "W_img"], ["img_mm"], "n_img_mm")
    n_state_b = _make_node("Add", ["state_mm", "B_state"], ["state_b"], "n_state_b")
    n_out = _make_node("Add", ["state_b", "img_mm"], [output_name], "n_out")

    vi_state = _make_value_info(state_input_name, 1, [1, action_dim])
    vi_image = _make_value_info(image_input_name, 1, [1, *img_shape])
    vi_out = _make_value_info(output_name, 1, [1, action_dim])

    graph_parts = [
        _encode_message(1, n_state_mm),
        *[_encode_message(1, node) for node in img_nodes],
        _encode_message(1, n_img_mm),
        _encode_message(1, n_state_b),
        _encode_message(1, n_out),
        _encode_string(2, "closed_loop_multimodal_policy_graph"),
        _encode_message(5, t_w),
        _encode_message(5, t_b),
        _encode_message(5, t_w_img),
        _encode_message(11, vi_state),
        _encode_message(11, vi_image),
        _encode_message(12, vi_out),
    ]
    graph = b"".join(graph_parts)
    opset = _encode_string(1, "") + _encode_int(2, opset_version)

    model = (
        _encode_int(1, ir_version)
        + _encode_string(2, "rebot-companion")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )
    return model


def scaffold_closed_loop_demo_policy(
    target_dir: str | Path,
    policy_id: str = "pcb_visual_servo",
    action_dim: int = 7,
    robot: str = "b601dm",
    target_q: Sequence[float] | None = None,
    state_gain: float = 0.88,
    image_layout: str = "NCHW",
    image_hw: tuple[int, int] = (64, 64),
    overwrite: bool = False,
) -> Path:
    """Scaffold a Level-5 closed-loop multimodal policy with camera and proprioceptive state inputs."""
    dest = Path(target_dir).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Target directory {dest} already exists and overwrite is False")

    dest.mkdir(parents=True, exist_ok=True)

    state_input_name = "observation.state"
    image_input_name = "observation.images.wrist"
    action_output_name = "action"

    layout_upper = image_layout.upper()
    if layout_upper not in ("NCHW", "NHWC"):
        raise ValueError(f"image_layout must be 'NCHW' or 'NHWC', got {image_layout!r}")
    h, w = int(image_hw[0]), int(image_hw[1])
    shape = [1, 3, h, w] if layout_upper == "NCHW" else [1, h, w, 3]

    inputs: dict[str, dict[str, Any]] = {
        "state": {
            "name": state_input_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        },
        "image": {
            "name": image_input_name,
            "shape": shape,
            "dtype": "float32",
            "layout": layout_upper,
            "scale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
    }

    outputs: dict[str, dict[str, Any]] = {
        "action": {
            "name": action_output_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        }
    }

    manifest = OnnxPolicyManifest(
        format=ONNX_POLICY_FORMAT,
        name=policy_id,
        robot=robot,
        fps=30,
        action_dim=action_dim,
        unit_mode="rad",
        model_file="model.onnx",
        inputs=inputs,
        outputs=outputs,
        normalization={},
        description=f"Closed-loop Level 5 multimodal policy {policy_id}",
    )
    manifest.save(dest / "policy.json")

    onnx_bytes = build_closed_loop_multimodal_onnx_bytes(
        state_input_name=state_input_name,
        image_input_name=image_input_name,
        output_name=action_output_name,
        action_dim=action_dim,
        target_q=target_q,
        state_gain=state_gain,
        image_layout=layout_upper,
        image_hw=(h, w),
    )
    (dest / "model.onnx").write_bytes(onnx_bytes)
    return dest


def build_pcb_visual_servo_onnx_bytes(
    image_input_name: str = "observation.images.policy_cam",
    state_input_name: str = "observation.state",
    output_name: str = "action",
    action_dim: int = 7,
    cam_pos: tuple[float, float, float] = (0.23, -0.14, 0.34),
    fovy_deg: float = 45.0,
    plane_z: float = 0.011,
    image_hw: tuple[int, int] = (64, 64),
    image_y_up: bool = False,
    ir_version: int = 8,
    opset_version: int = 13,
) -> bytes:
    """Build an opset-13 ONNX ModelProto computing spatial visual-servo target from policy_cam.

    Computes:
      1) Green-excess per-pixel mask via 1x1 Conv (W=[[-0.6, 1.0, -0.6]], B=[-0.06]) -> Relu -> Flatten -> [1, 4096].
      2) Metric spatial coordinates from camera extrinsics:
         d = cam_z - plane_z = 0.34 - 0.011 = 0.329 m.
         S = d * tan(fovy / 2) = 0.13627638 m.
         dx = (col - 31.5) / 32.0 * S.
         dy = (31.5 - row) / 32.0 * S (when image_y_up is False).
         Centroid = (sum(M * dx) / (sum(M) + eps), sum(M * dy) / (sum(M) + eps)).
      3) Cartesian target [cam_x + dx, cam_y + dy, plane_z, 0, 0, 0, 1.0].
      4) Adds state @ 0 to link observation.state without altering action.
    """
    h, w = int(image_hw[0]), int(image_hw[1])
    n_pixels = h * w
    cam_x, cam_y, cam_z = float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])
    d = cam_z - float(plane_z)
    fovy_rad = math.radians(float(fovy_deg))
    s_half = d * math.tan(fovy_rad / 2.0)

    cols = np.tile(np.arange(w, dtype=np.float32), h)
    rows = np.repeat(np.arange(h, dtype=np.float32), w)

    half_w = float(w) / 2.0
    half_h = float(h) / 2.0
    dx_grid = ((cols - (half_w - 0.5)) / half_w * s_half).astype(np.float32)
    if image_y_up:
        dy_grid = ((rows - (half_h - 0.5)) / half_h * s_half).astype(np.float32)
    else:
        dy_grid = (((half_h - 0.5) - rows) / half_h * s_half).astype(np.float32)

    w_uv = np.column_stack([dx_grid, dy_grid]).astype(np.float32)
    w_ones = np.ones((n_pixels, 1), dtype=np.float32)

    # Conv 1x1: W=[1, 3, 1, 1], B=[1]
    w_conv = np.array([[[[-0.6]], [[1.0]], [[-0.6]]]], dtype=np.float32)
    b_conv = np.array([-0.06], dtype=np.float32)

    eps_val = np.array([[1e-6]], dtype=np.float32)

    w_act = np.zeros((2, action_dim), dtype=np.float32)
    w_act[0, 0] = 1.0
    w_act[1, 1] = 1.0

    b_act = np.zeros((action_dim,), dtype=np.float32)
    b_act[0] = cam_x
    b_act[1] = cam_y
    if action_dim > 2:
        b_act[2] = float(plane_z)
    if action_dim > 6:
        b_act[6] = 1.0  # vacuum tool activate

    w_state = np.zeros((action_dim, action_dim), dtype=np.float32)

    t_w_conv = _make_tensor("W_conv", w_conv)
    t_b_conv = _make_tensor("B_conv", b_conv)
    t_w_uv = _make_tensor("W_uv", w_uv)
    t_w_ones = _make_tensor("W_ones", w_ones)
    t_eps = _make_tensor("Eps", eps_val)
    t_w_act = _make_tensor("W_act", w_act)
    t_b_act = _make_tensor("B_act", b_act)
    t_w_state = _make_tensor("W_state", w_state)

    n_conv = _make_node("Conv", [image_input_name, "W_conv", "B_conv"], ["conv_out"], "n_conv")
    n_relu = _make_node("Relu", ["conv_out"], ["relu_out"], "n_relu")
    n_flat = _make_node("Flatten", ["relu_out"], ["M_flat"], "n_flat")

    n_num = _make_node("MatMul", ["M_flat", "W_uv"], ["dxy_num"], "n_num")
    n_den = _make_node("MatMul", ["M_flat", "W_ones"], ["den_raw"], "n_den")
    n_den_eps = _make_node("Add", ["den_raw", "Eps"], ["den_safe"], "n_den_eps")
    n_dxy = _make_node("Div", ["dxy_num", "den_safe"], ["dxy"], "n_dxy")

    n_act_mm = _make_node("MatMul", ["dxy", "W_act"], ["act_xy_dim"], "n_act_mm")
    n_act_base = _make_node("Add", ["act_xy_dim", "B_act"], ["act_base"], "n_act_base")

    n_state_mm = _make_node("MatMul", [state_input_name, "W_state"], ["state_dummy"], "n_state_mm")
    n_action = _make_node("Add", ["act_base", "state_dummy"], [output_name], "n_action")

    vi_img = _make_value_info(image_input_name, 1, [1, 3, h, w])
    vi_state = _make_value_info(state_input_name, 1, [1, action_dim])
    vi_action = _make_value_info(output_name, 1, [1, action_dim])

    graph_parts = [
        _encode_message(1, n_conv),
        _encode_message(1, n_relu),
        _encode_message(1, n_flat),
        _encode_message(1, n_num),
        _encode_message(1, n_den),
        _encode_message(1, n_den_eps),
        _encode_message(1, n_dxy),
        _encode_message(1, n_act_mm),
        _encode_message(1, n_act_base),
        _encode_message(1, n_state_mm),
        _encode_message(1, n_action),
        _encode_string(2, "pcb_visual_servo_graph"),
        _encode_message(5, t_w_conv),
        _encode_message(5, t_b_conv),
        _encode_message(5, t_w_uv),
        _encode_message(5, t_w_ones),
        _encode_message(5, t_eps),
        _encode_message(5, t_w_act),
        _encode_message(5, t_b_act),
        _encode_message(5, t_w_state),
        _encode_message(11, vi_img),
        _encode_message(11, vi_state),
        _encode_message(12, vi_action),
    ]
    graph = b"".join(graph_parts)
    opset = _encode_string(1, "") + _encode_int(2, opset_version)

    return (
        _encode_int(1, ir_version)
        + _encode_string(2, "rebot-companion")
        + _encode_message(7, graph)
        + _encode_message(8, opset)
    )


def scaffold_pcb_visual_servo_policy(
    target_dir: str | Path,
    policy_id: str = "pcb_visual_servo",
    action_dim: int = 7,
    robot: str = "b601dm",
    cam_pos: tuple[float, float, float] = (0.23, -0.14, 0.34),
    fovy_deg: float = 45.0,
    plane_z: float = 0.011,
    image_hw: tuple[int, int] = (64, 64),
    image_y_up: bool = False,
    overwrite: bool = False,
) -> Path:
    """Scaffold a visual-servo policy estimating PCB world centroid from overhead camera."""
    dest = Path(target_dir).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Target directory {dest} already exists and overwrite is False")

    dest.mkdir(parents=True, exist_ok=True)

    image_input_name = "observation.images.policy_cam"
    state_input_name = "observation.state"
    action_output_name = "action"

    h, w = int(image_hw[0]), int(image_hw[1])
    inputs: dict[str, dict[str, Any]] = {
        "state": {
            "name": state_input_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        },
        "image": {
            "name": image_input_name,
            "shape": [1, 3, h, w],
            "dtype": "float32",
            "layout": "NCHW",
            "scale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
    }

    outputs: dict[str, dict[str, Any]] = {
        "action": {
            "name": action_output_name,
            "shape": [1, action_dim],
            "dtype": "float32",
        }
    }

    manifest = OnnxPolicyManifest(
        format=ONNX_POLICY_FORMAT,
        name=policy_id,
        robot=robot,
        fps=30,
        action_dim=action_dim,
        unit_mode="rad",
        model_file="model.onnx",
        inputs=inputs,
        outputs=outputs,
        normalization={},
        description=f"Overhead visual servo policy {policy_id} for PCB centroid alignment",
        action_space="cartesian_xy_target",
        image_y_up=image_y_up,
    )
    manifest.save(dest / "policy.json")

    onnx_bytes = build_pcb_visual_servo_onnx_bytes(
        image_input_name=image_input_name,
        state_input_name=state_input_name,
        output_name=action_output_name,
        action_dim=action_dim,
        cam_pos=cam_pos,
        fovy_deg=fovy_deg,
        plane_z=plane_z,
        image_hw=(h, w),
        image_y_up=image_y_up,
    )
    (dest / "model.onnx").write_bytes(onnx_bytes)
    return dest


def export_pytorch_to_onnx(
    model: Any,
    dummy_inputs: Any,
    output_path: str | Path,
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    dynamic_axes: dict[str, Any] | None = None,
    opset_version: int = 13,
    **kwargs: Any,
) -> Path:
    """Export a PyTorch model to an ONNX file.

    Requires PyTorch. Lazy imports torch so importing this module never requires PyTorch.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(f"PyTorch is required for ONNX export: {exc}") from exc

    dest = Path(output_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy_inputs,
        str(dest),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        **kwargs,
    )
    return dest
