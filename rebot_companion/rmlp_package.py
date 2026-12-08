from __future__ import annotations

import contextlib
import hashlib
import json
import logging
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
    TOP1_BOX_NORM_V1_LAYOUT,
    VIDEO_EMBEDDING_SOURCE,
    validate_chunking_spec,
    validate_vision_spec,
)
from .onnx_residual import is_rmlp_path, parse_residual_spec

log = logging.getLogger("rebot_companion.rmlp_package")

RMLP_MAGIC = b"RMLP\x01"
MAX_LAYERS = 16
MAX_DIM = 1024
MAX_PARAMS = 2_000_000
MAX_MACS = 4_000_000
SG2002_LAUNCH_MAX_PARAMS = 100_000
SG2002_LAUNCH_MAX_MACS = 100_000
CONVERTER_VERSION = "rmlp-export/v1"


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


@dataclass(frozen=True)
class RmlpBudget:
    """Zero-weight-allocation preflight summary of an ``RMLP\\x01`` artifact's layer table."""

    num_layers: int
    input_dim: int
    output_dim: int
    params: int
    macs: int


def preflight_rmlp_budget(data: bytes | bytearray | memoryview) -> RmlpBudget:
    """Preflight an ``RMLP\\x01`` binary artifact without allocating weight arrays.

    Matches ``armd::policy_runtime::mlp::preflight_rmlp_budget``: validates header magic,
    layer count, layer dims, activation tags, parameter/MAC hard ceilings (``MAX_PARAMS`` /
    ``MAX_MACS``), and exact payload byte length.
    """
    buf = memoryview(data)
    if len(buf) < 9 or bytes(buf[:5]) != RMLP_MAGIC:
        raise RmlpExportError("Invalid RMLP header (expected magic RMLP\\x01)")

    num_layers = struct.unpack_from("<I", buf, 5)[0]
    if num_layers == 0 or num_layers > MAX_LAYERS:
        raise RmlpExportError(f"RMLP num_layers {num_layers} must be in 1..=MAX_LAYERS ({MAX_LAYERS})")

    pos = 9
    total_params = 0
    total_macs = 0
    first_in_dim = 0
    prev_out_dim: int | None = None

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
        if idx == 0:
            first_in_dim = in_dim
        if prev_out_dim is not None and in_dim != prev_out_dim:
            raise RmlpExportError(
                f"RMLP layer {idx} in_dim ({in_dim}) != previous out_dim ({prev_out_dim})"
            )
        prev_out_dim = out_dim

        w_count = in_dim * out_dim
        total_macs += w_count
        total_params += w_count + out_dim
        if total_params > MAX_PARAMS:
            raise RmlpExportError(
                f"POLICY_TOO_LARGE: RMLP parameter count {total_params} exceeds MAX_PARAMS ({MAX_PARAMS})"
            )
        if total_macs > MAX_MACS:
            raise RmlpExportError(
                f"POLICY_TOO_LARGE: RMLP MAC count {total_macs} exceeds MAX_MACS ({MAX_MACS})"
            )

        needed = (w_count + out_dim) * 4
        if pos + needed > len(buf):
            raise RmlpExportError(f"Truncated RMLP layer {idx} payload")
        pos += needed

    if pos != len(buf):
        raise RmlpExportError(f"RMLP payload has {len(buf) - pos} trailing bytes")

    return RmlpBudget(
        num_layers=num_layers,
        input_dim=first_in_dim,
        output_dim=prev_out_dim or 0,
        params=total_params,
        macs=total_macs,
    )


def preflight_rmlp_pair_budget(
    base_bytes: bytes | bytearray | memoryview,
    residual_bytes: bytes | bytearray | memoryview,
) -> tuple[RmlpBudget, RmlpBudget, list[str]]:
    """Preflight a base + residual ``RMLP\\x01`` pair before allocating weights.

    Enforces ``MAX_PARAMS`` (2M) and ``MAX_MACS`` (4M) hard ceilings across the combined pair
    (raising ``RmlpExportError("POLICY_TOO_LARGE: ...")``) and returns warnings when combined
    parameters or MACs exceed the SG2002 launch ceiling (100k / 100k).
    """
    base = preflight_rmlp_budget(base_bytes)
    residual = preflight_rmlp_budget(residual_bytes)
    combined_params = base.params + residual.params
    combined_macs = base.macs + residual.macs
    if combined_params > MAX_PARAMS:
        raise RmlpExportError(
            f"POLICY_TOO_LARGE: combined base + residual RMLP parameter count {combined_params} "
            f"exceeds MAX_PARAMS ({MAX_PARAMS})"
        )
    if combined_macs > MAX_MACS:
        raise RmlpExportError(
            f"POLICY_TOO_LARGE: combined base + residual RMLP MAC count {combined_macs} "
            f"exceeds MAX_MACS ({MAX_MACS})"
        )
    warnings: list[str] = []
    if combined_params > SG2002_LAUNCH_MAX_PARAMS or combined_macs > SG2002_LAUNCH_MAX_MACS:
        msg = (
            f"Combined base + residual RMLP budget ({combined_params} params, {combined_macs} MACs) "
            f"exceeds SG2002 launch ceiling ({SG2002_LAUNCH_MAX_PARAMS} params, {SG2002_LAUNCH_MAX_MACS} MACs)"
        )
        log.warning("%s", msg)
        warnings.append(msg)
    return base, residual, warnings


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


def _write_staged_files_atomic(entries: Sequence[tuple[Path, bytes]]) -> None:
    """Atomically stage and commit N files in order, rolling back earlier writes on failure.

    Callers should pass model binaries before ``policy.json`` so the manifest is never
    published pointing at missing artifacts.
    """
    if not entries:
        return
    if len(entries) == 1:
        _write_bytes_atomic(entries[0][0], entries[0][1])
        return
    if len(entries) == 2:
        _write_paired_bytes_atomic(entries[0][0], entries[0][1], entries[1][0], entries[1][1])
        return

    staged: list[tuple[Path, Path | None, Path | None, bool]] = []
    committed: list[tuple[Path, Path | None, bool]] = []
    try:
        for target, payload in entries:
            target.parent.mkdir(parents=True, exist_ok=True)
            had_existing = target.exists()
            backup: Path | None = None
            if had_existing:
                orig_stat = target.stat()
                orig_mode = stat.S_IMODE(orig_stat.st_mode)
                fd_bak, bak_name = tempfile.mkstemp(prefix=f".{target.name}.bak-", dir=str(target.parent))
                backup = Path(bak_name)
                with os.fdopen(fd_bak, "wb") as fb:
                    fb.write(target.read_bytes())
                    fb.flush()
                    if hasattr(os, "fchmod"):
                        os.fchmod(fb.fileno(), orig_mode)
                    else:
                        os.chmod(backup, orig_mode)
                    os.fsync(fb.fileno())
            fd_tmp, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp-", dir=str(target.parent))
            tmp_path = Path(tmp_name)
            with os.fdopen(fd_tmp, "wb") as ft:
                ft.write(payload)
                ft.flush()
                os.fsync(ft.fileno())
            staged.append((target, tmp_path, backup, had_existing))

        for idx, (target, tmp_path, backup, had_existing) in enumerate(staged):
            assert tmp_path is not None
            try:
                os.replace(tmp_path, target)
            except BaseException:
                for prev_target, prev_bak, prev_had in reversed(committed):
                    try:
                        if prev_had and prev_bak is not None:
                            os.replace(prev_bak, prev_target)
                        else:
                            prev_target.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise
            staged[idx] = (target, None, backup, had_existing)
            committed.append((target, backup, had_existing))

        seen_dirs: set[Path] = set()
        for target, _ in entries:
            if target.parent not in seen_dirs:
                _fsync_dir_best_effort(target.parent)
                seen_dirs.add(target.parent)
    finally:
        for _target, tmp_path, backup, _had in staged:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            if backup is not None:
                backup.unlink(missing_ok=True)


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


def validate_rmlp_pair_against_manifest(
    base_rmlp_bytes: bytes | bytearray | memoryview,
    residual_rmlp_bytes: bytes | bytearray | memoryview,
    manifest_dict: dict[str, Any],
) -> tuple[list[RmlpLayer], list[RmlpLayer], list[str]]:
    """Preflight and decode a base + residual ``RMLP\\x01`` pair against ``policy.json``.

    Enforces combined 2M param / 4M MAC hard ceilings (warning above 100k / 100k SG2002
    launch ceiling) and verifies both models' input/output dimensions against the manifest.
    """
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

    base_model_file = str(manifest_dict.get("model_file", "model.onnx"))
    action_space = str(manifest_dict.get("action_space", "joint_positions")).strip()
    expected_base_in = state_dim + vision_dim
    res_spec = parse_residual_spec(
        manifest_dict.get("residual"),
        base_model_file=base_model_file,
        action_dim=action_dim,
        action_space=action_space,
        chunk_size=chunk_size,
        base_expected_input_dim=expected_base_in,
    )
    if res_spec is None:
        raise ValueError("INVALID_POLICY: manifest is missing required 'residual' section")
    if not is_rmlp_path(base_model_file) or not is_rmlp_path(res_spec.model_file):
        raise ValueError("UNSUPPORTED_BACKEND: residual policies require .rmlp base and residual models")

    base_budget, res_budget, warnings = preflight_rmlp_pair_budget(base_rmlp_bytes, residual_rmlp_bytes)
    if base_budget.input_dim != expected_base_in:
        raise ValueError(
            f"INVALID_POLICY: base RMLP input_dim ({base_budget.input_dim}) does not match expected "
            f"({expected_base_in} = state_dim {state_dim} + vision_dim {vision_dim})"
        )
    if base_budget.output_dim != action_dim:
        raise ValueError(
            f"INVALID_POLICY: base RMLP output_dim ({base_budget.output_dim}) does not match action_dim ({action_dim})"
        )

    expected_res_in = res_spec.expected_input_dim(expected_base_in, action_dim)
    if res_budget.input_dim != expected_res_in:
        raise ValueError(
            f"INVALID_POLICY: residual RMLP input_dim ({res_budget.input_dim}) does not match expected "
            f"({expected_res_in})"
        )
    if res_budget.output_dim != action_dim:
        raise ValueError(
            f"INVALID_POLICY: residual RMLP output_dim ({res_budget.output_dim}) does not match "
            f"action_dim ({action_dim})"
        )

    return decode_rmlp_bytes(base_rmlp_bytes), decode_rmlp_bytes(residual_rmlp_bytes), warnings
