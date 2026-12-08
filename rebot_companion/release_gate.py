"""Double release interlock (`rebot-release-gate/v1`) for real-hardware ONNX policy execution.

Binds an immutable policy artifact digest (`policy.json` + `model.onnx` SHA-256),
target robot/scene/tool/calibration identity, runner limits, simulation evaluation
thresholds, and human-verified safety prerequisites before `rebot-policy` is permitted
to acquire a control lease or enable torque on a real or unknown follower.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .onnx_policy import OnnxPolicyManifest, canonical_robot_id, load_onnx_manifest
from .onnx_residual import parse_residual_model_file, same_file_identity, validate_lexical_relative_path

RELEASE_GATE_SCHEMA_VERSION = "rebot-release-gate/v1"
SHADOW_EVIDENCE_SCHEMA_VERSION = "rebot-shadow-evidence/v1"
EMPTY_CALIBRATION_DIGEST = hashlib.sha256(b"rebot-calibration:none/v1").hexdigest()
AUTHORIZATION_TIERS = ("supervised_first_run", "production_release")
SUPERVISED_FIRST_RUN_MAX_SPEED_SCALE = 0.3
MIN_SIM_EVAL_SEEDS = 10
SUPPORTED_RUNNER_UNIT_MODES = ("rad", "so101_norm", "deg")
_SHA256_HEX_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
_MAX_ONNX_PROTO_DEPTH = 32


class ReleaseGateError(RuntimeError):
    """Raised when a release gate artifact or runtime check fails closed."""


class RunnerError(RuntimeError):
    """The run could not start."""


class PolicyGateError(ReleaseGateError, RunnerError):
    """Raised when policy execution violates the PC/onboard permission matrix."""


def _require_dict(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ReleaseGateError(f"{label} must be a JSON object, got {type(value).__name__}")
    return value


def _require_non_empty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ReleaseGateError(f"{label} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_sha256_hex(value: Any, label: str) -> str:
    s = _require_non_empty_str(value, label)
    if not _SHA256_HEX_RE.fullmatch(s):
        raise ReleaseGateError(f"{label} must be a 64-character SHA-256 hex digest, got {value!r}")
    return s.lower()


def _require_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ReleaseGateError(f"{label} must be an integer, got {value!r}")
    return value


def _require_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReleaseGateError(f"{label} must be a finite number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ReleaseGateError(f"{label} must be a finite number, got {value!r}")
    return v


def _require_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ReleaseGateError(f"{label} must be a boolean, got {value!r}")
    return value


# ---------------------------------------------------------------------------
# Pure-Python ONNX Protobuf External-Tensor-Data Scanner
# ---------------------------------------------------------------------------


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ReleaseGateError("Truncated protobuf varint in ONNX model")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            raise ReleaseGateError("Malformed protobuf varint in ONNX model")


def _iter_pb_fields(buf: memoryview) -> Iterator[tuple[int, int, int | memoryview | None]]:
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0:
            raise ReleaseGateError("Invalid protobuf field number 0 in ONNX model")
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            if pos + 8 > n:
                raise ReleaseGateError("Truncated 64-bit protobuf field in ONNX model")
            pos += 8
            yield field_num, wire_type, None
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            if pos + length > n:
                raise ReleaseGateError("Truncated length-delimited protobuf field in ONNX model")
            sub = buf[pos : pos + length]
            pos += length
            yield field_num, wire_type, sub
        elif wire_type == 5:
            if pos + 4 > n:
                raise ReleaseGateError("Truncated 32-bit protobuf field in ONNX model")
            pos += 4
            yield field_num, wire_type, None
        else:
            raise ReleaseGateError(f"Unsupported protobuf wire type {wire_type} in ONNX model")


def _check_tensor_proto(buf: memoryview) -> None:
    tensor_name = ""
    has_external_data = False
    data_location: int | None = None
    for field_num, wire_type, val in _iter_pb_fields(buf):
        if field_num == 8 and wire_type == 2 and isinstance(val, memoryview):
            try:
                tensor_name = bytes(val).decode("utf-8", errors="replace")
            except Exception:
                tensor_name = "<decode-error>"
        elif field_num == 13 and wire_type == 2:
            has_external_data = True
        elif field_num == 14 and wire_type == 0 and isinstance(val, int):
            data_location = val
    label = f" {tensor_name!r}" if tensor_name else ""
    if data_location is not None and data_location != 0:
        raise ReleaseGateError(
            f"ONNX tensor{label} declares data_location={data_location} (EXTERNAL); "
            "external tensor data is forbidden"
        )
    if has_external_data:
        raise ReleaseGateError(
            f"ONNX tensor{label} declares external_data; external tensor data is forbidden"
        )


def _check_sparse_tensor_proto(buf: memoryview) -> None:
    for field_num, wire_type, val in _iter_pb_fields(buf):
        if field_num in (1, 2) and wire_type == 2 and isinstance(val, memoryview):
            _check_tensor_proto(val)


def _check_attribute_proto(buf: memoryview, depth: int) -> None:
    for field_num, wire_type, val in _iter_pb_fields(buf):
        if wire_type != 2 or not isinstance(val, memoryview):
            continue
        if field_num in (5, 10):  # t, tensors
            _check_tensor_proto(val)
        elif field_num in (6, 11):  # g, graphs
            _check_graph_proto(val, depth + 1)
        elif field_num in (22, 23):  # sparse_tensor, sparse_tensors
            _check_sparse_tensor_proto(val)


def _check_node_proto(buf: memoryview, depth: int) -> None:
    for field_num, wire_type, val in _iter_pb_fields(buf):
        if field_num == 5 and wire_type == 2 and isinstance(val, memoryview):
            _check_attribute_proto(val, depth)


def _check_graph_proto(buf: memoryview, depth: int) -> None:
    if depth > _MAX_ONNX_PROTO_DEPTH:
        raise ReleaseGateError("ONNX graph nesting exceeds maximum supported depth")
    for field_num, wire_type, val in _iter_pb_fields(buf):
        if wire_type != 2 or not isinstance(val, memoryview):
            continue
        if field_num == 1:  # node
            _check_node_proto(val, depth)
        elif field_num == 5:  # initializer
            _check_tensor_proto(val)
        elif field_num == 15:  # sparse_initializer
            _check_sparse_tensor_proto(val)


def _check_function_proto(buf: memoryview, depth: int) -> None:
    for field_num, wire_type, val in _iter_pb_fields(buf):
        if wire_type != 2 or not isinstance(val, memoryview):
            continue
        if field_num == 7:  # node
            _check_node_proto(val, depth)
        elif field_num == 11:  # attribute_proto
            _check_attribute_proto(val, depth)


def reject_external_onnx_data(model_bytes: bytes) -> None:
    """Fail closed if any TensorProto in an ONNX ModelProto uses external tensor storage."""
    if not isinstance(model_bytes, (bytes, bytearray)) or not model_bytes:
        raise ReleaseGateError("ONNX model bytes must be non-empty")
    mv = memoryview(model_bytes)
    for field_num, wire_type, val in _iter_pb_fields(mv):
        if wire_type != 2 or not isinstance(val, memoryview):
            continue
        if field_num == 7:  # graph
            _check_graph_proto(val, 0)
        elif field_num == 25:  # functions
            _check_function_proto(val, 0)


# ---------------------------------------------------------------------------
# Immutable Snapshot, Policy Digest & Calibration Digest
# ---------------------------------------------------------------------------


def _resolve_policy_dir_files(policy_dir: str | Path) -> tuple[Path, Path, bytes, str, Path, bytes]:
    """Resolve and read `policy.json` and the declared model file inside `policy_dir` once."""
    try:
        dir_path = Path(policy_dir).expanduser().resolve()
    except OSError as exc:
        raise ReleaseGateError(f"Cannot resolve policy directory {policy_dir!r}: {exc}") from exc
    if not dir_path.is_dir():
        raise ReleaseGateError(f"Policy directory does not exist: {dir_path}")

    policy_json_path = dir_path / "policy.json"
    if not policy_json_path.is_file():
        raise ReleaseGateError(f"Policy manifest not found: {policy_json_path}")

    try:
        policy_json_bytes = policy_json_path.read_bytes()
    except OSError as exc:
        raise ReleaseGateError(f"Failed to read {policy_json_path}: {exc}") from exc

    try:
        raw_manifest = json.loads(policy_json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReleaseGateError(f"Invalid JSON in {policy_json_path}: {exc}") from exc
    if not isinstance(raw_manifest, dict):
        raise ReleaseGateError(f"{policy_json_path} must contain a JSON object")

    raw_model_file = raw_manifest.get("model_file", "model.onnx")
    model_file = _require_non_empty_str(raw_model_file, "policy.json model_file")
    rel_model = Path(model_file)
    if rel_model.is_absolute() or any(part == ".." for part in rel_model.parts):
        raise ReleaseGateError(f"policy.json model_file must be a safe relative path, got {model_file!r}")

    model_path = (dir_path / rel_model).resolve()
    try:
        model_rel_posix = model_path.relative_to(dir_path).as_posix()
    except ValueError:
        raise ReleaseGateError(f"policy.json model_file {model_file!r} escapes {dir_path}") from None

    if not model_path.is_file():
        raise ReleaseGateError(f"ONNX model file not found: {model_path}")
    try:
        model_bytes = model_path.read_bytes()
    except OSError as exc:
        raise ReleaseGateError(f"Failed to read {model_path}: {exc}") from exc
    if not model_bytes:
        raise ReleaseGateError(f"ONNX model file is empty: {model_path}")

    return dir_path, policy_json_path, policy_json_bytes, model_rel_posix, model_path, model_bytes


@dataclass(frozen=True)
class PolicyBundleSnapshot:
    """Immutable in-memory snapshot of a single-model or residual policy directory."""

    dir_path: Path
    policy_json_path: Path
    policy_json_bytes: bytes
    model_rel_posix: str
    model_path: Path
    model_bytes: bytes
    residual_rel_posix: str | None
    residual_path: Path | None
    residual_bytes: bytes | None
    digest: str


def compute_residual_policy_bundle_digest_bytes(
    policy_json_bytes: bytes,
    model_bytes: bytes,
    model_rel_posix: str,
    residual_bytes: bytes,
    residual_rel_posix: str,
) -> str:
    """Compute the deterministic 3-entry SHA-256 digest matching ``armd``'s ``compute_residual_release_digest``.

    Hashes entries in order: ``policy.json``, base model, residual model using
    ``path || NUL || decimal_byte_length || NUL || bytes``.
    """
    if not isinstance(policy_json_bytes, (bytes, bytearray)) or not policy_json_bytes:
        raise ReleaseGateError("policy.json bytes must be non-empty")
    if not isinstance(model_bytes, (bytes, bytearray)) or not model_bytes:
        raise ReleaseGateError("model bytes must be non-empty")
    if not isinstance(residual_bytes, (bytes, bytearray)) or not residual_bytes:
        raise ReleaseGateError("residual model bytes must be non-empty")
    base_rel = _require_non_empty_str(model_rel_posix, "model_rel_posix")
    res_rel = _require_non_empty_str(residual_rel_posix, "residual_rel_posix")

    h = hashlib.sha256()
    for rel_name, content in (
        ("policy.json", bytes(policy_json_bytes)),
        (base_rel, bytes(model_bytes)),
        (res_rel, bytes(residual_bytes)),
    ):
        h.update(rel_name.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(len(content)).encode("ascii"))
        h.update(b"\x00")
        h.update(content)
    return h.hexdigest()


def compute_policy_bundle_digest_bytes(
    policy_json_bytes: bytes,
    model_bytes: bytes,
    model_rel_posix: str = "model.onnx",
    *,
    reject_external_onnx: bool | None = None,
    residual_bytes: bytes | None = None,
    residual_rel_posix: str | None = None,
) -> str:
    """Compute a deterministic NUL-separated SHA-256 digest over ``policy.json`` and model bytes.

    Matches ``armd``'s ``manifest/snapshot.rs`` policy bundle digest for ``.onnx``, ``.rmlp``, and
    ``.mlp.json`` artifacts without forcing ONNX protobuf scanning on non-ONNX artifacts.
    When ``residual_bytes`` and ``residual_rel_posix`` are both supplied, hashes the 3-entry order
    ``policy.json`` -> base -> residual; when both are omitted, the 2-entry digest is unchanged.
    """
    if (residual_bytes is None) != (residual_rel_posix is None):
        raise ReleaseGateError("residual_bytes and residual_rel_posix must be provided together")
    if residual_bytes is not None and residual_rel_posix is not None:
        return compute_residual_policy_bundle_digest_bytes(
            policy_json_bytes,
            model_bytes,
            model_rel_posix,
            residual_bytes,
            residual_rel_posix,
        )
    if not isinstance(policy_json_bytes, (bytes, bytearray)) or not policy_json_bytes:
        raise ReleaseGateError("policy.json bytes must be non-empty")
    if not isinstance(model_bytes, (bytes, bytearray)) or not model_bytes:
        raise ReleaseGateError("model bytes must be non-empty")
    rel = _require_non_empty_str(model_rel_posix, "model_rel_posix")
    should_reject = rel.lower().endswith(".onnx") if reject_external_onnx is None else bool(reject_external_onnx)
    if should_reject:
        reject_external_onnx_data(bytes(model_bytes))

    h = hashlib.sha256()
    for rel_name, content in (("policy.json", bytes(policy_json_bytes)), (rel, bytes(model_bytes))):
        h.update(rel_name.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(len(content)).encode("ascii"))
        h.update(b"\x00")
        h.update(content)
    return h.hexdigest()


def _resolve_policy_dir_bundle(
    policy_dir: str | Path,
    *,
    reject_external_onnx: bool | None = None,
) -> PolicyBundleSnapshot:
    """Read ``policy.json``, base model, and optional residual model once and compute the bundle digest."""
    dir_path, policy_json_path, policy_json_bytes, model_rel_posix, model_path, model_bytes = (
        _resolve_policy_dir_files(policy_dir)
    )
    raw_manifest = json.loads(policy_json_bytes.decode("utf-8"))
    raw_residual = raw_manifest.get("residual")
    if raw_residual is None:
        digest = compute_policy_bundle_digest_bytes(
            policy_json_bytes,
            model_bytes,
            model_rel_posix,
            reject_external_onnx=reject_external_onnx,
        )
        return PolicyBundleSnapshot(
            dir_path=dir_path,
            policy_json_path=policy_json_path,
            policy_json_bytes=policy_json_bytes,
            model_rel_posix=model_rel_posix,
            model_path=model_path,
            model_bytes=model_bytes,
            residual_rel_posix=None,
            residual_path=None,
            residual_bytes=None,
            digest=digest,
        )

    if not isinstance(raw_residual, dict):
        raise ReleaseGateError("policy.json residual must be a JSON object")
    try:
        validate_lexical_relative_path(str(raw_manifest.get("model_file", "model.onnx")), "model_file")
        res_model_file = parse_residual_model_file(raw_residual)
    except ValueError as exc:
        raise ReleaseGateError(str(exc)) from exc

    res_path = (dir_path / Path(res_model_file)).resolve()
    try:
        res_rel_posix = res_path.relative_to(dir_path).as_posix()
    except ValueError:
        raise ReleaseGateError(f"policy.json residual.model_file {res_model_file!r} escapes {dir_path}") from None
    if not res_rel_posix or res_rel_posix == ".":
        raise ReleaseGateError(f"policy.json residual.model_file {res_model_file!r} is not a file inside {dir_path}")
    if res_path == model_path or res_rel_posix == model_rel_posix or same_file_identity(model_path, res_path):
        raise ReleaseGateError(
            f"policy.json residual.model_file {res_model_file!r} must not alias base model_file {model_rel_posix!r}"
        )
    policy_json_canon = policy_json_path.resolve()
    if res_path == policy_json_canon or res_rel_posix == "policy.json" or same_file_identity(
        policy_json_canon, res_path
    ):
        raise ReleaseGateError("policy.json residual.model_file must not alias policy.json")
    if not res_path.is_file():
        raise ReleaseGateError(f"Residual model file not found: {res_path}")
    try:
        res_bytes = res_path.read_bytes()
    except OSError as exc:
        raise ReleaseGateError(f"Failed to read {res_path}: {exc}") from exc
    if not res_bytes:
        raise ReleaseGateError(f"Residual model file is empty: {res_path}")

    digest = compute_residual_policy_bundle_digest_bytes(
        policy_json_bytes,
        model_bytes,
        model_rel_posix,
        res_bytes,
        res_rel_posix,
    )
    return PolicyBundleSnapshot(
        dir_path=dir_path,
        policy_json_path=policy_json_path,
        policy_json_bytes=policy_json_bytes,
        model_rel_posix=model_rel_posix,
        model_path=model_path,
        model_bytes=model_bytes,
        residual_rel_posix=res_rel_posix,
        residual_path=res_path,
        residual_bytes=res_bytes,
        digest=digest,
    )


def compute_policy_digest_from_bytes(
    policy_json_bytes: bytes,
    model_bytes: bytes,
    model_rel_posix: str = "model.onnx",
) -> str:
    """Compute a deterministic SHA-256 digest from in-memory ``policy.json`` and ONNX bytes."""
    if not isinstance(model_bytes, (bytes, bytearray)) or not model_bytes:
        raise ReleaseGateError("ONNX model bytes must be non-empty")
    reject_external_onnx_data(bytes(model_bytes))
    return compute_policy_bundle_digest_bytes(policy_json_bytes, model_bytes, model_rel_posix)


def load_immutable_onnx_snapshot(policy_dir: str | Path) -> tuple[Path, bytes, str, bytes, str]:
    """Read an ONNX policy package once into memory, reject external data, and compute its digest."""
    dir_path, _, policy_json_bytes, model_rel_posix, _, model_bytes = _resolve_policy_dir_files(policy_dir)
    digest = compute_policy_digest_from_bytes(policy_json_bytes, model_bytes, model_rel_posix)
    return dir_path, policy_json_bytes, model_rel_posix, model_bytes, digest


def compute_policy_digest(policy_dir: str | Path) -> str:
    """Compute a deterministic SHA-256 digest over ``policy.json`` and its declared model file(s)."""
    return _resolve_policy_dir_bundle(policy_dir).digest


def compute_calibration_digest(calib_path: str | Path | None = None) -> str:
    """Return SHA-256 hex digest of ``calib_path``, or :data:`EMPTY_CALIBRATION_DIGEST` when None."""
    if calib_path is None:
        return EMPTY_CALIBRATION_DIGEST
    try:
        p = Path(calib_path).expanduser().resolve()
    except OSError as exc:
        raise ReleaseGateError(f"Cannot resolve calibration path {calib_path!r}: {exc}") from exc
    if not p.is_file():
        raise ReleaseGateError(f"Calibration file does not exist: {p}")
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise ReleaseGateError(f"Failed to read calibration file {p}: {exc}") from exc
    if not data:
        raise ReleaseGateError(f"Calibration file is empty: {p}")
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# ReleaseGate Schema & Verification
# ---------------------------------------------------------------------------


def _validate_real_run_record(rec: Any, expected_policy_sha256: str) -> dict[str, Any]:
    rec_dict = _require_dict(rec, "supervised_real_run_record")
    if not rec_dict:
        raise ReleaseGateError("supervised_real_run_record must not be empty")
    passed = _require_bool(rec_dict.get("passed"), "supervised_real_run_record.passed")
    if passed is not True:
        raise ReleaseGateError("production_release supervised_real_run_record.passed must be True")
    rec_sha = _require_sha256_hex(rec_dict.get("policy_sha256"), "supervised_real_run_record.policy_sha256")
    if rec_sha != expected_policy_sha256:
        raise ReleaseGateError(
            f"supervised_real_run_record.policy_sha256 ({rec_sha}) "
            f"does not match gate policy_sha256 ({expected_policy_sha256})"
        )
    return dict(rec_dict)


@dataclass
class ReleaseGate:
    """Validated representation of a ``rebot-release-gate/v1`` authorization document."""

    schema_version: str
    authorization_tier: str
    policy_sha256: str
    scene_id: str
    tool_id: str
    profile_id: str
    calibration_digest: str
    runner_config: dict[str, Any]
    sim_eval: dict[str, Any]
    prerequisites: dict[str, Any]
    supervised_real_run_record: dict[str, Any] | None = None
    encoder_artifact_sha256: str | None = None
    preprocess_config_sha256: str | None = None
    source_path: Path | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the release gate to a plain JSON-compatible dictionary."""
        d = {
            "schema_version": self.schema_version,
            "authorization_tier": self.authorization_tier,
            "policy_sha256": self.policy_sha256,
            "scene_id": self.scene_id,
            "tool_id": self.tool_id,
            "profile_id": self.profile_id,
            "calibration_digest": self.calibration_digest,
            "runner_config": dict(self.runner_config),
            "sim_eval": dict(self.sim_eval),
            "prerequisites": dict(self.prerequisites),
        }
        if self.supervised_real_run_record is not None:
            d["supervised_real_run_record"] = dict(self.supervised_real_run_record)
        if self.encoder_artifact_sha256 is not None:
            d["encoder_artifact_sha256"] = self.encoder_artifact_sha256
        if self.preprocess_config_sha256 is not None:
            d["preprocess_config_sha256"] = self.preprocess_config_sha256
        return d

    def save(self, path: str | Path) -> Path:
        """Write the release gate document as UTF-8 JSON."""
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source_path: Path | None = None) -> ReleaseGate:
        """Parse and structurally validate a release gate dictionary (fail-closed)."""
        raw = _require_dict(data, "release_gate")

        schema_version = _require_non_empty_str(raw.get("schema_version"), "schema_version")
        if schema_version != RELEASE_GATE_SCHEMA_VERSION:
            raise ReleaseGateError(
                f"Unsupported release gate schema_version {schema_version!r}; "
                f"expected {RELEASE_GATE_SCHEMA_VERSION!r}"
            )

        authorization_tier = _require_non_empty_str(raw.get("authorization_tier"), "authorization_tier")
        if authorization_tier not in AUTHORIZATION_TIERS:
            raise ReleaseGateError(
                f"Unsupported authorization_tier {authorization_tier!r}; expected one of {AUTHORIZATION_TIERS}"
            )

        policy_sha256 = _require_sha256_hex(raw.get("policy_sha256"), "policy_sha256")
        scene_id = _require_non_empty_str(raw.get("scene_id"), "scene_id")
        tool_id = _require_non_empty_str(raw.get("tool_id"), "tool_id")
        profile_id = _require_non_empty_str(raw.get("profile_id"), "profile_id")
        if canonical_robot_id(profile_id) is None:
            raise ReleaseGateError(f"profile_id {profile_id!r} cannot be normalized")
        calibration_digest = _require_non_empty_str(raw.get("calibration_digest"), "calibration_digest")

        raw_rc = _require_dict(raw.get("runner_config"), "runner_config")
        fps = _require_int(raw_rc.get("fps"), "runner_config.fps")
        if fps <= 0:
            raise ReleaseGateError(f"runner_config.fps must be > 0, got {fps!r}")
        max_speed_scale = _require_finite_float(raw_rc.get("max_speed_scale"), "runner_config.max_speed_scale")
        if not (0.1 <= max_speed_scale <= 1.0):
            raise ReleaseGateError(f"runner_config.max_speed_scale must be in [0.1, 1.0], got {max_speed_scale!r}")
        unit_mode = _require_non_empty_str(raw_rc.get("unit_mode"), "runner_config.unit_mode")
        if unit_mode not in SUPPORTED_RUNNER_UNIT_MODES:
            raise ReleaseGateError(
                f"runner_config.unit_mode must be one of {SUPPORTED_RUNNER_UNIT_MODES}, got {unit_mode!r}"
            )
        action_space = _require_non_empty_str(raw_rc.get("action_space"), "runner_config.action_space")
        runner_config = {
            "fps": fps,
            "max_speed_scale": max_speed_scale,
            "unit_mode": unit_mode,
            "action_space": action_space,
        }

        raw_sim = _require_dict(raw.get("sim_eval"), "sim_eval")
        seeds_total = _require_int(raw_sim.get("seeds_total"), "sim_eval.seeds_total")
        seeds_passed = _require_int(raw_sim.get("seeds_passed"), "sim_eval.seeds_passed")
        min_success_rate = _require_finite_float(raw_sim.get("min_success_rate"), "sim_eval.min_success_rate")
        if not (0.0 < min_success_rate <= 1.0):
            raise ReleaseGateError(f"sim_eval.min_success_rate must be in (0.0, 1.0], got {min_success_rate!r}")
        collisions = _require_int(raw_sim.get("collisions"), "sim_eval.collisions")
        keepout_violations = _require_int(raw_sim.get("keepout_violations"), "sim_eval.keepout_violations")
        sim_eval = {
            "seeds_total": seeds_total,
            "seeds_passed": seeds_passed,
            "min_success_rate": min_success_rate,
            "collisions": collisions,
            "keepout_violations": keepout_violations,
        }

        raw_pre = _require_dict(raw.get("prerequisites"), "prerequisites")
        calibration_verified = _require_bool(raw_pre.get("calibration_verified"), "prerequisites.calibration_verified")
        power_cut_witnessed = _require_bool(raw_pre.get("power_cut_witnessed"), "prerequisites.power_cut_witnessed")
        shadow_run_passed = _require_bool(raw_pre.get("shadow_run_passed"), "prerequisites.shadow_run_passed")
        prerequisites: dict[str, Any] = {
            "calibration_verified": calibration_verified,
            "power_cut_witnessed": power_cut_witnessed,
            "shadow_run_passed": shadow_run_passed,
        }
        if "shadow_evidence_sha256" in raw_pre and raw_pre["shadow_evidence_sha256"] is not None:
            prerequisites["shadow_evidence_sha256"] = _require_sha256_hex(
                raw_pre["shadow_evidence_sha256"], "prerequisites.shadow_evidence_sha256"
            )

        raw_rec = raw.get("supervised_real_run_record")
        supervised_real_run_record: dict[str, Any] | None = None
        if raw_rec is not None:
            if authorization_tier == "production_release":
                supervised_real_run_record = _validate_real_run_record(raw_rec, policy_sha256)
            else:
                rec_dict = _require_dict(raw_rec, "supervised_real_run_record")
                if not rec_dict:
                    raise ReleaseGateError("supervised_real_run_record must not be empty when provided")
                supervised_real_run_record = dict(rec_dict)
        elif authorization_tier == "production_release":
            raise ReleaseGateError(
                "authorization_tier 'production_release' requires a non-empty 'supervised_real_run_record'"
            )

        raw_enc_sha = raw.get("encoder_artifact_sha256")
        raw_prep_sha = raw.get("preprocess_config_sha256")
        if (raw_enc_sha is not None) != (raw_prep_sha is not None):
            raise ReleaseGateError(
                "Both encoder_artifact_sha256 and preprocess_config_sha256 must be provided together"
            )
        encoder_artifact_sha256 = (
            _require_sha256_hex(raw_enc_sha, "encoder_artifact_sha256") if raw_enc_sha is not None else None
        )
        preprocess_config_sha256 = (
            _require_sha256_hex(raw_prep_sha, "preprocess_config_sha256") if raw_prep_sha is not None else None
        )

        return cls(
            schema_version=schema_version,
            authorization_tier=authorization_tier,
            policy_sha256=policy_sha256,
            scene_id=scene_id,
            tool_id=tool_id,
            profile_id=profile_id,
            calibration_digest=calibration_digest,
            runner_config=runner_config,
            sim_eval=sim_eval,
            prerequisites=prerequisites,
            supervised_real_run_record=supervised_real_run_record,
            encoder_artifact_sha256=encoder_artifact_sha256,
            preprocess_config_sha256=preprocess_config_sha256,
            source_path=source_path,
        )


def load_release_gate(path: str | Path) -> ReleaseGate:
    """Load and parse a ``rebot-release-gate/v1`` JSON file (fail-closed)."""
    try:
        gate_path = Path(path).expanduser().resolve()
    except OSError as exc:
        raise ReleaseGateError(f"Cannot resolve release gate path {path!r}: {exc}") from exc
    if not gate_path.is_file():
        raise ReleaseGateError(f"Release gate file does not exist: {gate_path}")
    try:
        raw_text = gate_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReleaseGateError(f"Failed to read release gate file {gate_path}: {exc}") from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ReleaseGateError(f"Invalid JSON in release gate file {gate_path}: {exc}") from exc
    return ReleaseGate.from_dict(data, source_path=gate_path)


def _verify_shadow_evidence_file(
    shadow_evidence_path: str | Path,
    *,
    expected_ev_sha: str | None,
    expected_policy_sha256: str,
    expected_canon_profile: str,
    expected_fps: int,
) -> None:
    try:
        ev_path = Path(shadow_evidence_path).expanduser().resolve()
    except OSError as exc:
        raise ReleaseGateError(f"Cannot resolve shadow evidence path {shadow_evidence_path!r}: {exc}") from exc
    if not ev_path.is_file():
        raise ReleaseGateError(f"Shadow evidence file does not exist: {ev_path}")
    try:
        ev_bytes = ev_path.read_bytes()
    except OSError as exc:
        raise ReleaseGateError(f"Failed to read shadow evidence {ev_path}: {exc}") from exc

    if expected_ev_sha is not None:
        actual_ev_sha = hashlib.sha256(ev_bytes).hexdigest()
        if actual_ev_sha != expected_ev_sha:
            raise ReleaseGateError(
                f"Shadow evidence SHA-256 mismatch: expected {expected_ev_sha}, got {actual_ev_sha}"
            )

    try:
        ev_data = json.loads(ev_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReleaseGateError(f"Failed to parse shadow evidence {ev_path}: {exc}") from exc
    ev_dict = _require_dict(ev_data, "shadow_evidence")

    ev_schema = _require_non_empty_str(ev_dict.get("schema_version"), "shadow_evidence.schema_version")
    if ev_schema != SHADOW_EVIDENCE_SCHEMA_VERSION:
        raise ReleaseGateError(
            f"Shadow evidence schema_version {ev_schema!r} != {SHADOW_EVIDENCE_SCHEMA_VERSION!r}"
        )
    if _require_bool(ev_dict.get("dry_run"), "shadow_evidence.dry_run") is not True:
        raise ReleaseGateError("Shadow evidence dry_run must be True")
    if _require_bool(ev_dict.get("shadow_run_passed"), "shadow_evidence.shadow_run_passed") is not True:
        raise ReleaseGateError(f"Shadow evidence {ev_path} does not report shadow_run_passed=True")

    ev_policy_sha = _require_sha256_hex(ev_dict.get("policy_sha256"), "shadow_evidence.policy_sha256")
    if ev_policy_sha != expected_policy_sha256:
        raise ReleaseGateError(
            f"Shadow evidence policy_sha256 {ev_policy_sha!r} does not match gate {expected_policy_sha256!r}"
        )

    ev_profile = _require_non_empty_str(ev_dict.get("profile_id"), "shadow_evidence.profile_id")
    ev_canon_profile = canonical_robot_id(ev_profile)
    if ev_canon_profile != expected_canon_profile:
        raise ReleaseGateError(
            f"Shadow evidence profile_id {ev_profile!r} ({ev_canon_profile}) "
            f"does not match gate profile_id ({expected_canon_profile})"
        )

    ev_fps = _require_int(ev_dict.get("fps"), "shadow_evidence.fps")
    if ev_fps != expected_fps:
        raise ReleaseGateError(f"Shadow evidence fps ({ev_fps}) does not match gate fps ({expected_fps})")

    ev_steps = _require_int(ev_dict.get("steps"), "shadow_evidence.steps")
    if ev_steps <= 0:
        raise ReleaseGateError(f"Shadow evidence steps must be > 0, got {ev_steps}")

    ev_violations = ev_dict.get("violations")
    if isinstance(ev_violations, list):
        if len(ev_violations) != 0:
            raise ReleaseGateError(f"Shadow evidence violations must be empty, got {len(ev_violations)} item(s)")
    elif isinstance(ev_violations, int) and not isinstance(ev_violations, bool):
        if ev_violations != 0:
            raise ReleaseGateError(f"Shadow evidence violations must be 0, got {ev_violations}")
    else:
        raise ReleaseGateError(
            f"Shadow evidence violations must be an empty list or 0, got {ev_violations!r}"
        )


def record_video_embedding_digests(
    gate_or_dict: ReleaseGate | dict[str, Any],
    policy_dir_or_manifest: str | Path | OnnxPolicyManifest,
) -> ReleaseGate | dict[str, Any]:
    """Record ``encoder_artifact_sha256`` and ``preprocess_config_sha256`` onto a ``rebot-release-gate/v1`` artifact.

    When ``policy_dir_or_manifest`` is a ``video_embedding`` policy, extracts both SHA-256 digests
    from ``manifest.vision`` and binds them to ``gate_or_dict`` (failing closed on conflict).
    For non-``video_embedding`` policies, verifies no encoder/preprocess digests are bound and
    returns ``gate_or_dict`` unchanged.
    """
    manifest = (
        policy_dir_or_manifest
        if isinstance(policy_dir_or_manifest, OnnxPolicyManifest)
        else load_onnx_manifest(policy_dir_or_manifest)
    )
    if not manifest.is_video_embedding:
        existing_enc = (
            gate_or_dict.encoder_artifact_sha256
            if isinstance(gate_or_dict, ReleaseGate)
            else gate_or_dict.get("encoder_artifact_sha256")
        )
        existing_prep = (
            gate_or_dict.preprocess_config_sha256
            if isinstance(gate_or_dict, ReleaseGate)
            else gate_or_dict.get("preprocess_config_sha256")
        )
        if existing_enc is not None or existing_prep is not None:
            raise ReleaseGateError(
                "Non-video_embedding policy cannot bind encoder_artifact_sha256 or preprocess_config_sha256"
            )
        return gate_or_dict

    assert manifest.vision is not None
    expected_digests = {
        "encoder_artifact_sha256": _require_sha256_hex(
            manifest.vision.get("encoder_artifact_sha256"), "manifest.vision.encoder_artifact_sha256"
        ),
        "preprocess_config_sha256": _require_sha256_hex(
            manifest.vision.get("preprocess_config_sha256"), "manifest.vision.preprocess_config_sha256"
        ),
    }

    if isinstance(gate_or_dict, ReleaseGate):
        out = gate_or_dict.to_dict()
        source_path = gate_or_dict.source_path
    elif isinstance(gate_or_dict, dict):
        out = dict(gate_or_dict)
        source_path = None
    else:
        raise ReleaseGateError(f"Expected ReleaseGate or dict, got {type(gate_or_dict).__name__}")

    for field_name, manifest_sha in expected_digests.items():
        if out.get(field_name) is not None:
            cur_sha = _require_sha256_hex(out[field_name], field_name)
            if cur_sha != manifest_sha:
                raise ReleaseGateError(f"ReleaseGate {field_name} ({cur_sha}) conflicts with manifest ({manifest_sha})")
        out[field_name] = manifest_sha

    return ReleaseGate.from_dict(out, source_path=source_path) if isinstance(gate_or_dict, ReleaseGate) else out


def verify_release_gate(
    gate: ReleaseGate,
    *,
    policy_dir: str | Path | None = None,
    policy_sha256: str | None = None,
    manifest: OnnxPolicyManifest | None = None,
    profile_id: str | None = None,
    speed_scale: float = 0.3,
    unit_mode: str | None = None,
    action_space: str | None = None,
    fps: int | None = None,
    scene_id: str | None = None,
    tool_id: str | None = None,
    calibration_digest: str | None = None,
    shadow_evidence_path: str | Path | None = None,
    pc_live: bool = True,
) -> str:
    """Fail-closed verification of a :class:`ReleaseGate` against policy snapshot and runtime bindings.

    When ``pc_live=True`` (the default for PC ``rebot-policy``), ``video_embedding`` policies
    (ONNX and RMLP) and all ``.rmlp`` policies are rejected with :class:`PolicyGateError`,
    directing real-arm execution to ``armd`` onboard ``live_gated``.
    Returns the verified ``policy_sha256`` digest on success; raises :class:`ReleaseGateError` on any violation.
    """
    if not isinstance(gate, ReleaseGate):
        raise ReleaseGateError(f"Expected ReleaseGate instance, got {type(gate).__name__}")

    validated = ReleaseGate.from_dict(asdict(gate), source_path=gate.source_path)

    # 1. Verify immutable policy snapshot digest and manifest binding (no post-load disk TOCTOU)
    if policy_sha256 is not None and manifest is not None:
        actual_digest = _require_sha256_hex(policy_sha256, "runtime policy_sha256")
        resolved_manifest = manifest
    else:
        if policy_dir is None:
            raise ReleaseGateError("Either (policy_sha256, manifest) or policy_dir is required")
        snap = _resolve_policy_dir_bundle(policy_dir)
        actual_digest = (
            _require_sha256_hex(policy_sha256, "runtime policy_sha256")
            if policy_sha256 is not None
            else snap.digest
        )
        if manifest is not None:
            resolved_manifest = manifest
        else:
            try:
                raw_m = json.loads(snap.policy_json_bytes.decode("utf-8"))
                resolved_manifest = OnnxPolicyManifest.from_dict(raw_m)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                raise ReleaseGateError(f"Failed to parse ONNX policy manifest in {policy_dir}: {exc}") from exc

    is_rmlp = str(resolved_manifest.model_file).lower().endswith(".rmlp")
    is_video_emb = resolved_manifest.is_video_embedding
    if pc_live:
        if is_video_emb:
            extra = " (and RMLP_PC_LIVE_FORBIDDEN)" if is_rmlp else ""
            raise PolicyGateError(
                f"VIDEO_EMBEDDING_PC_LIVE_FORBIDDEN{extra}: PC live execution of video_embedding policies "
                "is forbidden; run onboard via armd live_gated"
            )
        if is_rmlp:
            raise PolicyGateError(
                "RMLP_PC_LIVE_FORBIDDEN: PC live execution of .rmlp policies is forbidden; "
                "run onboard via armd live_gated"
            )

    if is_video_emb:
        assert resolved_manifest.vision is not None
        if validated.encoder_artifact_sha256 is None or validated.preprocess_config_sha256 is None:
            raise ReleaseGateError(
                "Release gate for video_embedding policy must record encoder_artifact_sha256 "
                "and preprocess_config_sha256"
            )
        for field_name in ("encoder_artifact_sha256", "preprocess_config_sha256"):
            expected_sha = _require_sha256_hex(
                resolved_manifest.vision.get(field_name), f"manifest.vision.{field_name}"
            )
            actual_field = getattr(validated, field_name)
            if actual_field != expected_sha:
                raise ReleaseGateError(
                    f"Release gate {field_name} ({actual_field}) does not match manifest ({expected_sha})"
                )
    elif validated.encoder_artifact_sha256 is not None or validated.preprocess_config_sha256 is not None:
        raise ReleaseGateError(
            "Non-video_embedding policy cannot bind encoder_artifact_sha256 / preprocess_config_sha256"
        )

    if actual_digest != validated.policy_sha256:
        raise ReleaseGateError(
            f"Policy SHA-256 mismatch: gate binds {validated.policy_sha256}, "
            f"but runtime policy computed {actual_digest}"
        )

    # 2. Verify profile_id identity via canonical_robot_id
    canon_gate_profile = canonical_robot_id(validated.profile_id)
    assert canon_gate_profile is not None
    canon_runtime_profile = canonical_robot_id(profile_id)
    if canon_runtime_profile is None:
        raise ReleaseGateError("Runtime arm schema did not report a non-empty 'profile_id'")
    if canon_gate_profile != canon_runtime_profile:
        raise ReleaseGateError(
            f"Release gate profile_id {validated.profile_id!r} ({canon_gate_profile}) "
            f"does not match runtime arm profile_id {profile_id!r} ({canon_runtime_profile})"
        )
    canon_manifest_robot = canonical_robot_id(resolved_manifest.robot)
    if canon_manifest_robot != canon_gate_profile:
        raise ReleaseGateError(
            f"ONNX manifest robot {resolved_manifest.robot!r} ({canon_manifest_robot}) "
            f"does not match release gate profile_id {validated.profile_id!r} ({canon_gate_profile})"
        )

    # 3. Verify runner_config bindings and supervised_first_run speed ceiling
    rc = validated.runner_config
    runtime_speed = _require_finite_float(speed_scale, "speed_scale")
    if not (0.1 <= runtime_speed <= 1.0):
        raise ReleaseGateError(f"Runtime speed_scale {runtime_speed!r} must be in [0.1, 1.0]")

    if validated.authorization_tier == "supervised_first_run":
        if rc["max_speed_scale"] > SUPERVISED_FIRST_RUN_MAX_SPEED_SCALE + 1e-12:
            raise ReleaseGateError(
                f"supervised_first_run gate runner_config.max_speed_scale ({rc['max_speed_scale']}) "
                f"exceeds mandatory limit {SUPERVISED_FIRST_RUN_MAX_SPEED_SCALE}"
            )
        if runtime_speed > SUPERVISED_FIRST_RUN_MAX_SPEED_SCALE + 1e-12:
            raise ReleaseGateError(
                f"supervised_first_run restricts speed_scale <= {SUPERVISED_FIRST_RUN_MAX_SPEED_SCALE}, "
                f"got {runtime_speed}"
            )

    if runtime_speed > rc["max_speed_scale"] + 1e-12:
        raise ReleaseGateError(
            f"Runtime speed_scale ({runtime_speed}) exceeds release gate max_speed_scale ({rc['max_speed_scale']})"
        )

    runtime_unit_mode = _require_non_empty_str(unit_mode, "runtime unit_mode")
    if runtime_unit_mode != rc["unit_mode"]:
        raise ReleaseGateError(
            f"Runtime unit_mode {runtime_unit_mode!r} does not match "
            f"release gate runner_config.unit_mode {rc['unit_mode']!r}"
        )
    if resolved_manifest.has_explicit_unit_mode and resolved_manifest.unit_mode != rc["unit_mode"]:
        raise ReleaseGateError(
            f"ONNX manifest unit_mode {resolved_manifest.unit_mode!r} does not match "
            f"release gate runner_config.unit_mode {rc['unit_mode']!r}"
        )

    runtime_action_space = _require_non_empty_str(action_space, "runtime action_space")
    if runtime_action_space != rc["action_space"]:
        raise ReleaseGateError(
            f"Runtime action_space {runtime_action_space!r} does not match "
            f"release gate runner_config.action_space {rc['action_space']!r}"
        )
    if resolved_manifest.action_space != rc["action_space"]:
        raise ReleaseGateError(
            f"ONNX manifest action_space {resolved_manifest.action_space!r} does not match "
            f"release gate runner_config.action_space {rc['action_space']!r}"
        )

    runtime_fps = _require_int(fps, "runtime fps")
    if runtime_fps != rc["fps"]:
        raise ReleaseGateError(
            f"Runtime fps ({runtime_fps}) does not match release gate runner_config.fps ({rc['fps']})"
        )
    if resolved_manifest.fps is not None and int(resolved_manifest.fps) != rc["fps"]:
        raise ReleaseGateError(
            f"ONNX manifest fps ({resolved_manifest.fps}) does not match "
            f"release gate runner_config.fps ({rc['fps']})"
        )

    # 4. Mandatory scene_id, tool_id, and calibration_digest bindings
    runtime_scene_id = _require_non_empty_str(scene_id, "runtime scene_id")
    if runtime_scene_id != validated.scene_id:
        raise ReleaseGateError(
            f"Runtime scene_id {runtime_scene_id!r} does not match release gate {validated.scene_id!r}"
        )

    runtime_tool_id = _require_non_empty_str(tool_id, "runtime tool_id")
    if runtime_tool_id != validated.tool_id:
        raise ReleaseGateError(
            f"Runtime tool_id {runtime_tool_id!r} does not match release gate {validated.tool_id!r}"
        )

    runtime_calib = _require_non_empty_str(calibration_digest, "runtime calibration_digest")
    if runtime_calib != validated.calibration_digest:
        raise ReleaseGateError(
            f"Runtime calibration_digest {runtime_calib!r} does not match "
            f"release gate {validated.calibration_digest!r}"
        )

    # 5. Verify simulation evaluation gate
    sim = validated.sim_eval
    if sim["seeds_total"] < MIN_SIM_EVAL_SEEDS:
        raise ReleaseGateError(
            f"sim_eval.seeds_total ({sim['seeds_total']}) must be >= {MIN_SIM_EVAL_SEEDS}"
        )
    if sim["seeds_passed"] < 0 or sim["seeds_passed"] > sim["seeds_total"]:
        raise ReleaseGateError(
            f"sim_eval.seeds_passed ({sim['seeds_passed']}) out of range [0, {sim['seeds_total']}]"
        )
    success_rate = sim["seeds_passed"] / sim["seeds_total"]
    if success_rate + 1e-12 < sim["min_success_rate"]:
        raise ReleaseGateError(
            f"sim_eval success rate {sim['seeds_passed']}/{sim['seeds_total']} ({success_rate:.3f}) "
            f"is below min_success_rate ({sim['min_success_rate']:.3f})"
        )
    if sim["collisions"] != 0:
        raise ReleaseGateError(f"sim_eval.collisions must be 0, got {sim['collisions']}")
    if sim["keepout_violations"] != 0:
        raise ReleaseGateError(f"sim_eval.keepout_violations must be 0, got {sim['keepout_violations']}")

    # 6. Verify human/shadow prerequisites (mandatory shadow_evidence_sha256 verification when declared)
    pre = validated.prerequisites
    if pre["calibration_verified"] is not True:
        raise ReleaseGateError("prerequisites.calibration_verified must be True")
    if pre["power_cut_witnessed"] is not True:
        raise ReleaseGateError("prerequisites.power_cut_witnessed must be True")
    if pre["shadow_run_passed"] is not True:
        raise ReleaseGateError("prerequisites.shadow_run_passed must be True")

    expected_ev_sha = pre.get("shadow_evidence_sha256")
    if expected_ev_sha is not None:
        if shadow_evidence_path is None:
            raise ReleaseGateError(
                "Release gate declares prerequisites.shadow_evidence_sha256; --shadow-evidence <path> is required"
            )
        _verify_shadow_evidence_file(
            shadow_evidence_path,
            expected_ev_sha=expected_ev_sha,
            expected_policy_sha256=validated.policy_sha256,
            expected_canon_profile=canon_gate_profile,
            expected_fps=rc["fps"],
        )
    elif shadow_evidence_path is not None:
        _verify_shadow_evidence_file(
            shadow_evidence_path,
            expected_ev_sha=None,
            expected_policy_sha256=validated.policy_sha256,
            expected_canon_profile=canon_gate_profile,
            expected_fps=rc["fps"],
        )

    # 7. Verify production_release supervised real-run record
    if validated.authorization_tier == "production_release":
        _validate_real_run_record(validated.supervised_real_run_record, validated.policy_sha256)

    return actual_digest
