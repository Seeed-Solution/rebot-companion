"""Strict parsing and structural validation for the manifest ``residual`` section.

Matches ``armd/src/policy_runtime/manifest/residual.rs`` (Phase A: joint-space Residual RL
with two ``.rmlp`` models and ``chunk_size == 1``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

ALLOWED_RESIDUAL_KEYS: tuple[str, ...] = (
    "model_file",
    "scale",
    "max_residual",
    "input_includes_base_action",
    "normalization",
)
_ALLOWED_RESIDUAL_KEY_SET = frozenset(ALLOWED_RESIDUAL_KEYS)

ALLOWED_RESIDUAL_NORM_KEYS: tuple[str, ...] = ("action_mean", "action_std")
_ALLOWED_RESIDUAL_NORM_KEY_SET = frozenset(ALLOWED_RESIDUAL_NORM_KEYS)

MAX_POLICY_INPUT_WIDTH = 1024
MAX_RMLP_DIM = 1024


@dataclass(frozen=True)
class ResidualActionNorm:
    """Output-only denormalization statistics for a residual policy branch."""

    action_mean: tuple[float, ...]
    action_std: tuple[float, ...]

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "action_mean": list(self.action_mean),
            "action_std": list(self.action_std),
        }


@dataclass(frozen=True)
class ResidualPolicySpec:
    """Validated manifest specification for a joint-space residual RL bundle."""

    model_file: str
    scale: tuple[float, ...]
    max_residual: tuple[float, ...]
    input_includes_base_action: bool
    normalization: ResidualActionNorm | None = None

    def expected_input_dim(self, base_expected_input_dim: int, action_dim: int) -> int:
        if self.input_includes_base_action:
            return int(base_expected_input_dim) + int(action_dim)
        return int(base_expected_input_dim)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model_file": self.model_file,
            "scale": list(self.scale),
            "max_residual": list(self.max_residual),
            "input_includes_base_action": bool(self.input_includes_base_action),
        }
        if self.normalization is not None:
            out["normalization"] = self.normalization.to_dict()
        return out


def is_rmlp_path(path: str) -> bool:
    """Return ``True`` when ``path`` has a ``.rmlp`` extension (ASCII case-insensitive)."""
    return isinstance(path, str) and path.lower().endswith(".rmlp")


def validate_lexical_relative_path(rel: str, label: str = "model_file") -> str:
    """Validate that ``rel`` is a safe lexical relative path (matches armd ``validate_lexical_relative_path``)."""
    if not isinstance(rel, str):
        raise ValueError(f"INVALID_POLICY: {label} must be a non-empty string, got {rel!r}")
    trimmed = rel.strip()
    if not trimmed:
        raise ValueError(f"INVALID_POLICY: {label} must not be empty")
    if trimmed != rel:
        raise ValueError(f"INVALID_POLICY: {label} must not have leading/trailing whitespace: {rel!r}")
    if "\x00" in rel or rel.startswith("/") or rel.startswith("\\"):
        raise ValueError(f"INVALID_POLICY: {label} must be a safe relative path, got {rel!r}")
    if len(rel) >= 2 and rel[0].isascii() and rel[0].isalpha() and rel[1] == ":":
        raise ValueError(f"INVALID_POLICY: {label} must not contain a drive prefix, got {rel!r}")
    p = Path(rel)
    if p.is_absolute():
        raise ValueError(f"INVALID_POLICY: {label} must be relative, got {rel!r}")
    for part in p.parts:
        if part == ".." or part in ("/", "\\"):
            raise ValueError(f"INVALID_POLICY: {label} contains forbidden path component: {rel!r}")
    # Also guard backslash-separated parent traversal on POSIX hosts.
    if "\\" in rel and any(seg == ".." for seg in rel.replace("\\", "/").split("/")):
        raise ValueError(f"INVALID_POLICY: {label} contains forbidden path component: {rel!r}")
    return trimmed


def normalize_lexical_rel_path(rel: str) -> str:
    """Normalize a lexically validated relative path by stripping ``.`` segments for alias detection."""
    parts = [seg for seg in PurePosixPath(rel.replace("\\", "/")).parts if seg not in ("", ".")]
    return "/".join(parts)


def same_file_identity(path_a: Path, path_b: Path) -> bool:
    """Return ``True`` if ``path_a`` and ``path_b`` refer to the same underlying file (dev/ino)."""
    try:
        return os.path.samefile(path_a, path_b)
    except OSError:
        return False


def parse_residual_model_file(res_obj: dict[str, Any]) -> str:
    """Extract and lexically validate ``residual.model_file`` from a residual manifest dict."""
    if "model_file" not in res_obj or res_obj["model_file"] is None:
        raise ValueError("INVALID_POLICY: missing required field 'residual.model_file'")
    raw = res_obj["model_file"]
    if not isinstance(raw, str):
        raise ValueError(f"INVALID_POLICY: residual.model_file must be a non-empty string, got {raw!r}")
    return validate_lexical_relative_path(raw, "residual.model_file")


def _parse_bounded_f32(raw: Any, label: str, *, strictly_positive: bool) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"INVALID_POLICY: {label} must be a finite number, got {raw!r}")
    f64_val = float(raw)
    if not math.isfinite(f64_val):
        raise ValueError(f"INVALID_POLICY: {label} is non-finite: {raw!r}")
    with np.errstate(over="ignore", invalid="ignore"):
        f32_val = float(np.float32(f64_val))
    if not math.isfinite(f32_val):
        raise ValueError(f"INVALID_POLICY: {label} overflows f32 (non-finite): {raw!r}")
    if strictly_positive:
        if f64_val <= 0.0 or f32_val <= 0.0:
            raise ValueError(f"INVALID_POLICY: {label} must be strictly > 0.0, got {f64_val}")
        return f32_val
    if f64_val < 0.0 or f32_val < 0.0:
        raise ValueError(f"INVALID_POLICY: {label} must be >= 0.0, got {f64_val}")
    return 0.0 if f32_val == 0.0 else f32_val


def _parse_f32_vec(raw: Any, label: str, expected_len: int, *, strictly_positive: bool) -> tuple[float, ...]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"INVALID_POLICY: {label} must be an array of {expected_len} finite numbers")
    if len(raw) != expected_len:
        raise ValueError(
            f"INVALID_POLICY: {label} length ({len(raw)}) does not match expected action_dim ({expected_len})"
        )
    out: list[float] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"INVALID_POLICY: {label}[{idx}] must be a finite number, got {item!r}")
        f64_val = float(item)
        if not math.isfinite(f64_val):
            raise ValueError(f"INVALID_POLICY: {label}[{idx}] is non-finite: {item!r}")
        with np.errstate(over="ignore", invalid="ignore"):
            f32_val = float(np.float32(f64_val))
        if not math.isfinite(f32_val):
            raise ValueError(f"INVALID_POLICY: {label}[{idx}] overflows f32 (non-finite): {item!r}")
        if strictly_positive and (f64_val <= 0.0 or f32_val <= 0.0):
            raise ValueError(f"INVALID_POLICY: {label}[{idx}] must be strictly > 0.0, got {f64_val}")
        out.append(0.0 if f32_val == 0.0 else f32_val)
    return tuple(out)


def _parse_scalar_or_vec(
    raw: Any,
    label: str,
    action_dim: int,
    *,
    strictly_positive: bool,
) -> tuple[float, ...]:
    if raw is None:
        raise ValueError(f"INVALID_POLICY: missing required field '{label}'")
    if isinstance(raw, (list, tuple)):
        if len(raw) != action_dim:
            raise ValueError(
                f"INVALID_POLICY: {label} length ({len(raw)}) does not match action_dim ({action_dim})"
            )
        return tuple(
            _parse_bounded_f32(item, f"{label}[{idx}]", strictly_positive=strictly_positive)
            for idx, item in enumerate(raw)
        )
    if not isinstance(raw, bool) and isinstance(raw, (int, float)):
        val = _parse_bounded_f32(raw, label, strictly_positive=strictly_positive)
        return tuple([val] * action_dim)
    raise ValueError(
        f"INVALID_POLICY: {label} must be a finite number or an array of {action_dim} finite numbers"
    )


def _parse_residual_normalization(raw: Any, action_dim: int) -> ResidualActionNorm | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(
            f"INVALID_POLICY: residual.normalization must be a JSON object, got {type(raw).__name__}"
        )
    for key in raw:
        if key not in _ALLOWED_RESIDUAL_NORM_KEY_SET:
            raise ValueError(
                f"INVALID_POLICY: unknown field 'residual.normalization.{key}'; "
                "residual normalization is output-only (action_mean, action_std)"
            )
    mean_raw = raw.get("action_mean")
    std_raw = raw.get("action_std")
    if mean_raw is None or std_raw is None:
        raise ValueError(
            "INVALID_POLICY: residual.normalization requires paired 'action_mean' and 'action_std'"
        )
    action_mean = _parse_f32_vec(
        mean_raw, "residual.normalization.action_mean", action_dim, strictly_positive=False
    )
    action_std = _parse_f32_vec(
        std_raw, "residual.normalization.action_std", action_dim, strictly_positive=True
    )
    return ResidualActionNorm(action_mean=action_mean, action_std=action_std)


def parse_residual_spec(
    raw: Any,
    *,
    base_model_file: str,
    action_dim: int,
    action_space: str,
    chunk_size: int,
    base_expected_input_dim: int,
) -> ResidualPolicySpec | None:
    """Parse and strictly validate the optional top-level ``residual`` manifest section.

    Mirrors ``armd::policy_runtime::manifest::residual::parse_residual_section``.
    Malformed fields/paths/dimensions/chunking raise ``ValueError("INVALID_POLICY: ...")``;
    non-``.rmlp`` base or residual models raise ``ValueError("UNSUPPORTED_BACKEND: ...")``.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"INVALID_POLICY: residual must be a JSON object, got {type(raw).__name__}")

    for key in raw:
        if key not in _ALLOWED_RESIDUAL_KEY_SET:
            allowed = ", ".join(ALLOWED_RESIDUAL_KEYS)
            raise ValueError(f"INVALID_POLICY: unknown field 'residual.{key}'; allowed keys: {allowed}")

    model_file = parse_residual_model_file(raw)
    res_norm = normalize_lexical_rel_path(model_file)
    base_norm = normalize_lexical_rel_path(base_model_file)
    if not res_norm or res_norm == base_norm:
        raise ValueError(
            f"INVALID_POLICY: residual.model_file {model_file!r} must not alias base model_file {base_model_file!r}"
        )
    if res_norm == "policy.json":
        raise ValueError("INVALID_POLICY: residual.model_file must not alias policy.json")

    scale = _parse_scalar_or_vec(raw.get("scale"), "residual.scale", action_dim, strictly_positive=False)
    max_residual = _parse_scalar_or_vec(
        raw.get("max_residual"), "residual.max_residual", action_dim, strictly_positive=True
    )

    if "input_includes_base_action" not in raw:
        raise ValueError("INVALID_POLICY: missing required field 'residual.input_includes_base_action'")
    incl_base = raw["input_includes_base_action"]
    if not isinstance(incl_base, bool):
        raise ValueError(
            f"INVALID_POLICY: residual.input_includes_base_action must be a boolean, got {incl_base!r}"
        )

    normalization = _parse_residual_normalization(raw.get("normalization"), action_dim)

    if action_space != "joint_positions":
        raise ValueError(
            f"INVALID_POLICY: residual policies require action_space 'joint_positions', got {action_space!r}"
        )
    if int(chunk_size) != 1:
        raise ValueError(
            f"INVALID_POLICY: residual policies require chunking.chunk_size == 1, got {chunk_size}"
        )

    spec = ResidualPolicySpec(
        model_file=model_file,
        scale=scale,
        max_residual=max_residual,
        input_includes_base_action=incl_base,
        normalization=normalization,
    )

    res_in_dim = spec.expected_input_dim(base_expected_input_dim, action_dim)
    if res_in_dim > MAX_POLICY_INPUT_WIDTH or res_in_dim > MAX_RMLP_DIM:
        raise ValueError(
            f"INVALID_POLICY: residual input width ({res_in_dim}) exceeds budget ({MAX_POLICY_INPUT_WIDTH})"
        )

    if not is_rmlp_path(base_model_file):
        raise ValueError(
            f"UNSUPPORTED_BACKEND: residual policies require .rmlp base model, got {base_model_file!r}"
        )
    if not is_rmlp_path(spec.model_file):
        raise ValueError(
            f"UNSUPPORTED_BACKEND: residual policies require .rmlp residual model, got {spec.model_file!r}"
        )

    return spec


def validate_residual_spec(
    raw: Any,
    *,
    base_model_file: str,
    action_dim: int,
    action_space: str,
    chunk_size: int,
    base_expected_input_dim: int,
) -> dict[str, Any] | None:
    """Validate ``residual`` and return its normalized JSON-serializable dict (or ``None``)."""
    spec = parse_residual_spec(
        raw,
        base_model_file=base_model_file,
        action_dim=action_dim,
        action_space=action_space,
        chunk_size=chunk_size,
        base_expected_input_dim=base_expected_input_dim,
    )
    return spec.to_dict() if spec is not None else None


def resolve_safe_bundle_file(
    policy_dir: Path,
    rel: str,
    label: str,
    *,
    must_exist: bool = True,
) -> tuple[Path, str]:
    """Resolve ``rel`` inside ``policy_dir``, rejecting lexical escapes and symlink escapes."""
    clean = validate_lexical_relative_path(rel, label)
    dir_canon = policy_dir.resolve()
    candidate = (dir_canon / clean).resolve()
    try:
        rel_posix = candidate.relative_to(dir_canon).as_posix()
    except ValueError:
        raise ValueError(
            f"INVALID_POLICY: {label} {rel!r} resolves outside policy directory {dir_canon}"
        ) from None
    if not rel_posix or rel_posix == ".":
        raise ValueError(f"INVALID_POLICY: {label} {rel!r} is not a file inside policy directory")
    if must_exist and not candidate.is_file():
        raise FileNotFoundError(f"{label} declared in manifest not found: {candidate}")
    return candidate, rel_posix


def validate_residual_file_in_dir(
    policy_dir: Path,
    base_model_file: str,
    residual_model_file: str,
    *,
    must_exist: bool = True,
) -> tuple[Path, str]:
    """Verify residual model path containment and non-aliasing against base model and ``policy.json``."""
    dir_canon = policy_dir.resolve()
    policy_json_canon = (dir_canon / "policy.json").resolve()
    base_canon, base_rel = resolve_safe_bundle_file(
        dir_canon, base_model_file, "model_file", must_exist=must_exist
    )
    res_canon, res_rel = resolve_safe_bundle_file(
        dir_canon, residual_model_file, "residual.model_file", must_exist=must_exist
    )
    if res_canon == base_canon or res_rel == base_rel or same_file_identity(base_canon, res_canon):
        raise ValueError(
            f"INVALID_POLICY: residual.model_file {residual_model_file!r} must not alias "
            f"base model_file {base_model_file!r}"
        )
    if res_canon == policy_json_canon or res_rel == "policy.json" or same_file_identity(policy_json_canon, res_canon):
        raise ValueError("INVALID_POLICY: residual.model_file must not alias policy.json")
    return res_canon, res_rel


__all__ = [
    "ALLOWED_RESIDUAL_KEYS",
    "ALLOWED_RESIDUAL_NORM_KEYS",
    "MAX_POLICY_INPUT_WIDTH",
    "MAX_RMLP_DIM",
    "ResidualActionNorm",
    "ResidualPolicySpec",
    "is_rmlp_path",
    "normalize_lexical_rel_path",
    "parse_residual_model_file",
    "parse_residual_spec",
    "resolve_safe_bundle_file",
    "same_file_identity",
    "validate_lexical_relative_path",
    "validate_residual_file_in_dir",
    "validate_residual_spec",
]
