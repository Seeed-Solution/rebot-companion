"""Shared evaluation scoring, evidence validation, placements loading, and schema-1 reporting.

Matches ``examples/scenes/module_assembly/eval_lite.py`` stage and aggregation semantics:
* Stages: ``grasp`` (sim ``module_grasped``), ``mate`` (sim ``module_mated``),
  ``latch`` (sim ``latch_closed``). Success is ``latch``.
* ``final_xy_err_mm`` is Euclidean XY distance in millimetres rounded to 1 decimal place,
  bound to the configured ``target_xy_m``.
* ``grasp_rate``, ``mate_rate``, ``latch_rate`` are ``round(count / max(1, n_evaluated), 4)``.
* ``success_median_xy_err_mm`` is ``round(median(final_xy_err_mm among latched trials), 2)``,
  or ``None`` (JSON ``null``) when no valid trial latched (legacy ``eval_lite.py`` writes ``NaN``).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..release_gate import ReleaseGateError, _resolve_policy_dir_files, compute_policy_bundle_digest_bytes

EVAL_REPORT_SCHEMA_VERSION = 1
PLACEMENTS_SCHEMA_VERSION = 1
DEFAULT_SCENE = "module_assembly"
DEFAULT_TARGET_XY_M: tuple[float, float] = (0.26, 0.07)
STAGES: tuple[str, str, str] = ("grasp", "mate", "latch")
SIM_STAGE_KEYS: dict[str, str] = {
    "grasp": "module_grasped",
    "mate": "module_mated",
    "latch": "latch_closed",
}
STAGE_ROW_KEYS: dict[str, str] = {"grasp": "grasped", "mate": "mated", "latch": "latched"}
VALID_EVIDENCE_SOURCES = frozenset({"operator", "sim", "measurement", "sensor"})
_SHA256_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")


class S2REvalError(RuntimeError):
    """Raised when evaluation pre-flight, placements validation, or setup fails closed."""


@dataclass(frozen=True)
class FixturePlacement:
    """One indexed physical fixture placement in base frame."""

    id: str
    index: int
    start_pose_base: dict[str, Any]
    repeats: int = 1
    label: str = ""
    notes: str = ""


@dataclass(frozen=True)
class PlacementsConfig:
    """Validated versioned placements file (``schema: 1``)."""

    schema: int
    scene: str
    scan_pose: str
    target_xy_m: tuple[float, float]
    fixtures: tuple[FixturePlacement, ...]
    sha256: str
    path: Path


@dataclass(frozen=True)
class TrialPlan:
    """Expanded single trial entry from :class:`PlacementsConfig`."""

    trial_index: int
    fixture: FixturePlacement
    repeat_index: int
    repeat_total: int
    scan_pose: str

    @property
    def trial_id(self) -> str:
        return f"{self.fixture.id}#r{self.repeat_index}"


ResetConfirmFn = Callable[[TrialPlan, PlacementsConfig], bool]
RubricInputFn = Callable[[TrialPlan, dict[str, Any]], Mapping[str, Any] | None]


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool) or (
        type(value).__name__ in ("bool", "bool_") and type(value).__module__.split(".")[0] == "numpy"
    )


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_finite_float(value: Any, *, allow_negative: bool = True) -> float | None:
    if _is_bool(value) or not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    val = float(value)
    if not math.isfinite(val) or (not allow_negative and val < 0.0):
        return None
    return val


def _parse_strict_bool(value: Any) -> bool | None:
    return bool(value) if _is_bool(value) else None


def _normalize_source(raw: Any, *, default: str | None = None) -> str | None:
    if raw is None:
        return default
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    return s if s else None


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value.strip()))


def compute_xy_error_mm(
    pos_xy_m: Sequence[float],
    target_xy_m: Sequence[float] = DEFAULT_TARGET_XY_M,
) -> float:
    """Return Euclidean XY error in millimetres between ``pos_xy_m[:2]`` and ``target_xy_m[:2]``."""
    if isinstance(pos_xy_m, (str, bytes)) or len(pos_xy_m) < 2:
        raise ValueError(f"pos_xy_m must have at least 2 numeric coordinates, got {pos_xy_m!r}")
    if isinstance(target_xy_m, (str, bytes)) or len(target_xy_m) != 2:
        raise ValueError(f"target_xy_m must have exactly 2 numeric coordinates, got {target_xy_m!r}")

    px, py = _parse_finite_float(pos_xy_m[0]), _parse_finite_float(pos_xy_m[1])
    tx, ty = _parse_finite_float(target_xy_m[0]), _parse_finite_float(target_xy_m[1])
    if px is None or py is None:
        raise ValueError(f"pos_xy_m coordinates must be finite numbers, got {pos_xy_m!r}")
    if tx is None or ty is None:
        raise ValueError(f"target_xy_m coordinates must be finite numbers, got {target_xy_m!r}")

    pos = np.array([px, py], dtype=np.float64)
    target = np.array([tx, ty], dtype=np.float64)
    return float(np.linalg.norm(pos - target) * 1000.0)


def score_sim_trial(
    seed: int,
    stages: Mapping[str, Any] | None,
    bracket_pos_m: Sequence[float],
    *,
    target_xy_m: Sequence[float] = DEFAULT_TARGET_XY_M,
) -> dict[str, Any]:
    """Score one simulation rollout matching ``eval_lite.py:167-178`` semantics."""
    if _is_bool(seed) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    stage_map = stages if isinstance(stages, Mapping) else {}
    grasped = bool(stage_map.get(SIM_STAGE_KEYS["grasp"], False))
    mated = bool(stage_map.get(SIM_STAGE_KEYS["mate"], False))
    latched = bool(stage_map.get(SIM_STAGE_KEYS["latch"], False))
    xy_err_mm = round(compute_xy_error_mm(bracket_pos_m, target_xy_m=target_xy_m), 1)
    return {
        "seed": int(seed),
        "grasped": grasped,
        "mated": mated,
        "latched": latched,
        "success": latched,
        "final_xy_err_mm": xy_err_mm,
    }


def _normalize_stage_entry(raw: Any, *, default_source: str = "operator") -> tuple[bool | None, dict[str, Any] | None]:
    if raw is None:
        return None, None
    b = _parse_strict_bool(raw)
    if b is not None:
        return b, {"passed": b, "source": default_source}
    if isinstance(raw, Mapping):
        passed = _parse_strict_bool(raw.get("passed"))
        source = _normalize_source(raw.get("source"), default=default_source)
        if passed is None or source is None:
            return None, None
        entry: dict[str, Any] = {"passed": passed, "source": source}
        note = raw.get("note")
        if isinstance(note, str) and note.strip():
            entry["note"] = note.strip()
        return passed, entry
    return None, None


def _parse_xy_pair(coords: Any) -> tuple[float, float] | None:
    if not isinstance(coords, Sequence) or isinstance(coords, (str, bytes)) or len(coords) < 2:
        return None
    x, y = _parse_finite_float(coords[0]), _parse_finite_float(coords[1])
    return (x, y) if (x is not None and y is not None) else None


def _normalize_xy_entry(
    raw: Any,
    *,
    target_xy_m: Sequence[float] = DEFAULT_TARGET_XY_M,
    measured_xy_m: Sequence[float] | None = None,
    default_source: str = "operator",
) -> tuple[float | None, dict[str, Any] | None, str | None]:
    """Parse final bracket XY error (mm) bound to ``target_xy_m``.

    Returns ``(value_mm, normalized_dict, error_code_or_None)``.
    """
    cfg_target = _parse_xy_pair(target_xy_m)
    if cfg_target is None:
        return None, None, "invalid_target_xy_m"
    cfg_target_list = [round(cfg_target[0], 6), round(cfg_target[1], 6)]

    # Support measured_xy_m passed directly alongside or instead of final_xy_err_mm.
    if raw is None and measured_xy_m is not None:
        meas = _parse_xy_pair(measured_xy_m)
        if meas is None:
            return None, None, "final_xy_err_mm"
        val_mm = round(compute_xy_error_mm(meas, cfg_target), 1)
        return (
            val_mm,
            {
                "value_mm": val_mm,
                "source": default_source,
                "measured_xy_m": [round(meas[0], 6), round(meas[1], 6)],
                "target_xy_m": cfg_target_list,
            },
            None,
        )

    if raw is None:
        return None, None, "final_xy_err_mm"

    val = _parse_finite_float(raw, allow_negative=False)
    if val is not None:
        rounded = round(val, 1)
        entry: dict[str, Any] = {"value_mm": rounded, "source": default_source, "target_xy_m": cfg_target_list}
        if measured_xy_m is not None:
            meas = _parse_xy_pair(measured_xy_m)
            if meas is None:
                return None, None, "final_xy_err_mm"
            expected = round(compute_xy_error_mm(meas, cfg_target), 1)
            if abs(rounded - expected) > 0.15:
                bad_entry = {**entry, "measured_xy_m": [round(meas[0], 6), round(meas[1], 6)]}
                return None, bad_entry, "final_xy_err_target_mismatch"
            entry["measured_xy_m"] = [round(meas[0], 6), round(meas[1], 6)]
        return rounded, entry, None

    if isinstance(raw, Mapping):
        source = _normalize_source(raw.get("source"), default=default_source)
        if source is None:
            return None, None, "final_xy_err_mm"
        if "target_xy_m" in raw and raw["target_xy_m"] is not None:
            given_target = _parse_xy_pair(raw["target_xy_m"])
            if given_target is None or (
                abs(given_target[0] - cfg_target[0]) > 1e-6 or abs(given_target[1] - cfg_target[1]) > 1e-6
            ):
                return None, dict(raw), "final_xy_err_target_mismatch"

        raw_meas = raw.get("measured_xy_m", measured_xy_m)
        meas = _parse_xy_pair(raw_meas) if raw_meas is not None else None
        if raw_meas is not None and meas is None:
            return None, dict(raw), "final_xy_err_mm"

        raw_val = raw.get("value_mm")
        val = _parse_finite_float(raw_val, allow_negative=False) if raw_val is not None else None
        if raw_val is not None and val is None:
            return None, dict(raw), "final_xy_err_mm"

        if meas is not None:
            computed = round(compute_xy_error_mm(meas, cfg_target), 1)
            if val is not None and abs(round(val, 1) - computed) > 0.15:
                return None, dict(raw), "final_xy_err_target_mismatch"
            rounded = computed
        elif val is not None:
            rounded = round(val, 1)
        else:
            return None, dict(raw), "final_xy_err_mm"

        entry = {"value_mm": rounded, "source": source, "target_xy_m": cfg_target_list}
        if meas is not None:
            entry["measured_xy_m"] = [round(meas[0], 6), round(meas[1], 6)]
        note = raw.get("note")
        if isinstance(note, str) and note.strip():
            entry["note"] = note.strip()
        return rounded, entry, None

    return None, None, "final_xy_err_mm"


def _validate_held_observation(obs: Any) -> bool:
    if not isinstance(obs, Mapping) or obs.get("captured_while_held") is not True:
        return False
    positions = obs.get("positions_rad")
    if not isinstance(positions, Sequence) or isinstance(positions, (str, bytes)) or not positions:
        return False
    return all(_parse_finite_float(p) is not None for p in positions)


def score_trial_evidence(
    *,
    stages: Mapping[str, Any] | None,
    final_xy_err_mm: Any,
    held_observation: Mapping[str, Any] | None = None,
    target_xy_m: Sequence[float] = DEFAULT_TARGET_XY_M,
    measured_xy_m: Sequence[float] | None = None,
    require_held_observation: bool = True,
    camera_required: bool = False,
    camera_evidence: Mapping[str, Any] | None = None,
    rubric_binding: Mapping[str, Any] | None = None,
    default_source: str = "operator",
    extra_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate trial evidence and compute stage scores; any missing/invalid evidence invalidates the trial."""
    missing: list[str] = []
    if require_held_observation and not _validate_held_observation(held_observation):
        missing.append("held_observation")

    if camera_required:
        if not isinstance(camera_evidence, Mapping) or camera_evidence.get("ok") is not True:
            err = camera_evidence.get("error") if isinstance(camera_evidence, Mapping) else None
            missing.append(str(err) if isinstance(err, str) and err else "camera_frame")
        elif not _is_sha256_hex(camera_evidence.get("sha256")):
            missing.append("camera_frame_sha256")
    elif isinstance(camera_evidence, Mapping) and camera_evidence.get("ok") is False:
        err = camera_evidence.get("error")
        missing.append(str(err) if isinstance(err, str) and err else "camera_frame")

    if isinstance(rubric_binding, Mapping) and rubric_binding.get("verified") is False:
        err = rubric_binding.get("error")
        missing.append(str(err) if isinstance(err, str) and err else "rubric_binding")

    stage_input = stages if isinstance(stages, Mapping) else {}
    stage_values: dict[str, bool | None] = {}
    stage_evidence: dict[str, dict[str, Any] | None] = {}
    for stage in STAGES:
        raw_stage = stage_input.get(stage)
        if raw_stage is None and SIM_STAGE_KEYS[stage] in stage_input:
            raw_stage = stage_input.get(SIM_STAGE_KEYS[stage])
        passed, norm = _normalize_stage_entry(raw_stage, default_source=default_source)
        stage_values[stage] = passed
        stage_evidence[stage] = norm
        if passed is None:
            missing.append(f"stage.{stage}")

    xy_mm, xy_evidence, xy_err_code = _normalize_xy_entry(
        final_xy_err_mm,
        target_xy_m=target_xy_m,
        measured_xy_m=measured_xy_m,
        default_source=default_source,
    )
    if xy_mm is None:
        missing.append(xy_err_code or "final_xy_err_mm")

    evidence: dict[str, Any] = {
        "held_observation": dict(held_observation) if isinstance(held_observation, Mapping) else None,
        "stages": stage_evidence,
        "final_xy_err_mm": xy_evidence,
    }
    if camera_evidence is not None:
        evidence["final_frame"] = dict(camera_evidence)
    if rubric_binding is not None:
        evidence["rubric_binding"] = dict(rubric_binding)
    if isinstance(extra_evidence, Mapping):
        for k, v in extra_evidence.items():
            if k not in evidence:
                evidence[k] = v

    if missing:
        return {
            "status": "invalid",
            "valid": False,
            "missing_evidence": missing,
            "grasped": None,
            "mated": None,
            "latched": None,
            "success": None,
            "final_xy_err_mm": None,
            "evidence": evidence,
        }

    grasped = bool(stage_values["grasp"])
    mated = bool(stage_values["mate"])
    latched = bool(stage_values["latch"])
    return {
        "status": "evaluated",
        "valid": True,
        "missing_evidence": [],
        "grasped": grasped,
        "mated": mated,
        "latched": latched,
        "success": latched,
        "final_xy_err_mm": xy_mm,
        "evidence": evidence,
    }


def summarize_trials(trials: Sequence[Mapping[str, Any]], *, planned: int | None = None) -> dict[str, Any]:
    """Aggregate stage counts, rates, denominators (incl. ``early_stop``), and median latched XY error."""
    attempted = len(trials)
    n_planned = attempted if planned is None else int(planned)
    if n_planned < 0:
        raise ValueError(f"planned must be >= 0, got {planned!r}")

    evaluated_rows: list[Mapping[str, Any]] = []
    early_stop_count = 0
    invalid_count = 0
    aborted_count = 0
    for row in trials:
        status = row.get("status")
        valid = row.get("valid", True)
        if status == "aborted":
            aborted_count += 1
        elif status == "early_stop":
            early_stop_count += 1
        elif status == "invalid" or not valid:
            invalid_count += 1
        else:
            evaluated_rows.append(row)

    n_eval = len(evaluated_rows)
    grasped_count = sum(1 for r in evaluated_rows if bool(r.get("grasped", False)))
    mated_count = sum(1 for r in evaluated_rows if bool(r.get("mated", False)))
    latched_rows = [r for r in evaluated_rows if bool(r.get("latched", False))]
    latched_count = len(latched_rows)

    latched_errs = [
        err
        for r in latched_rows
        if (err := _parse_finite_float(r.get("final_xy_err_mm"), allow_negative=False)) is not None
    ]
    med_err = round(float(np.median(latched_errs)), 2) if latched_errs else None
    denom = max(1, n_eval)
    latch_rate = round(latched_count / denom, 4)

    return {
        "denominators": {
            "planned": n_planned,
            "attempted": attempted,
            "evaluated": n_eval,
            "early_stop": early_stop_count,
            "invalid": invalid_count,
            "aborted": aborted_count,
        },
        "summary": {
            "grasped_count": grasped_count,
            "mated_count": mated_count,
            "latched_count": latched_count,
            "success_count": latched_count,
            "grasp_rate": round(grasped_count / denom, 4),
            "mate_rate": round(mated_count / denom, 4),
            "latch_rate": latch_rate,
            "success_rate": latch_rate,
            "planned_latch_rate": round(latched_count / max(1, n_planned), 4),
            "success_median_xy_err_mm": med_err,
        },
    }


def build_eval_lite_report(rows: Sequence[Mapping[str, Any]], *, scene: str = DEFAULT_SCENE) -> dict[str, Any]:
    """Build the ``eval_lite.py``-compatible report payload from sim rows."""
    agg = summarize_trials(rows, planned=len(rows))
    s = agg["summary"]
    return {
        "scene": scene,
        "num_seeds": agg["denominators"]["evaluated"],
        "grasped_count": s["grasped_count"],
        "mated_count": s["mated_count"],
        "latched_count": s["latched_count"],
        "grasp_rate": s["grasp_rate"],
        "mate_rate": s["mate_rate"],
        "latch_rate": s["latch_rate"],
        "success_median_xy_err_mm": s["success_median_xy_err_mm"],
        "per_seed": [dict(r) for r in rows],
    }


def build_eval_report(
    *,
    scene: str,
    started_at_utc: str,
    hashes: Mapping[str, Any],
    device: Mapping[str, Any],
    limits: Mapping[str, Any],
    planned: int,
    trials: Sequence[Mapping[str, Any]],
    completed: bool,
    aborted: bool = False,
    abort_reason: str | None = None,
    abort_detail: str | None = None,
    updated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build the versioned (``schema: 1``) real-arm evaluation JSON report."""
    agg = summarize_trials(trials, planned=planned)
    abort_reasons: list[dict[str, Any]] = []
    for t in trials:
        reason = t.get("abort_reason")
        if reason:
            abort_reasons.append(
                {
                    "trial_index": t.get("trial_index"),
                    "trial_id": t.get("trial_id"),
                    "fixture_id": t.get("fixture_id"),
                    "repeat_index": t.get("repeat_index"),
                    "reason": reason,
                    "detail": t.get("abort_detail"),
                    "safety_fault": bool(t.get("safety_fault", False)),
                }
            )
    if aborted and abort_reason and not any(a["reason"] == abort_reason for a in abort_reasons):
        abort_reasons.append(
            {
                "trial_index": None,
                "trial_id": None,
                "fixture_id": None,
                "repeat_index": None,
                "reason": abort_reason,
                "detail": abort_detail,
                "safety_fault": abort_reason in ("fault", "estop", "collision_hold", "blocked"),
            }
        )

    return {
        "schema": EVAL_REPORT_SCHEMA_VERSION,
        "scene": str(scene),
        "started_at_utc": str(started_at_utc),
        "updated_at_utc": str(updated_at_utc or _utc_now_iso()),
        "completed": bool(completed),
        "aborted": bool(aborted),
        "abort_reason": abort_reason,
        "abort_detail": abort_detail,
        "hashes": dict(hashes),
        "device": dict(device),
        "limits": dict(limits),
        "denominators": agg["denominators"],
        "summary": agg["summary"],
        "abort_reasons": abort_reasons,
        "trials": [dict(t) for t in trials],
    }


def write_eval_report_atomic(path: str | Path, report: Mapping[str, Any]) -> Path:
    """Atomically serialize and replace ``path`` with strict JSON (no NaN/Infinity)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    tmp = dst.parent / f".{dst.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def _req_int(value: Any, label: str, *, min_value: int | None = None) -> int:
    if _is_bool(value) or not isinstance(value, int):
        raise S2REvalError(f"{label} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise S2REvalError(f"{label} must be >= {min_value}, got {value!r}")
    return int(value)


def _req_float(value: Any, label: str, *, positive: bool = False) -> float:
    val = _parse_finite_float(value)
    if val is None or (positive and val <= 0.0):
        raise S2REvalError(f"{label} must be a finite{' positive' if positive else ''} number, got {value!r}")
    return val


def _req_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise S2REvalError(f"{label} must be a non-empty string, got {value!r}")
    return value.strip()


def _req_vec(value: Any, length: int, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise S2REvalError(f"{label} must be a list of {length} finite numbers, got {value!r}")
    return [_req_float(item, f"{label}[{idx}]") for idx, item in enumerate(value)]


def load_placements(path: str | Path) -> PlacementsConfig:
    """Read, hash, and fail-closed validate a versioned placements JSON file (``schema: 1``)."""
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise S2REvalError(f"placements file not found: {file_path}")
    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        raise S2REvalError(f"failed to read placements file {file_path}: {exc}") from exc
    if not raw_bytes:
        raise S2REvalError(f"placements file is empty: {file_path}")

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise S2REvalError(f"invalid JSON in placements file {file_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise S2REvalError(f"placements file {file_path} must be a JSON object, got {type(data).__name__}")

    schema_val = data.get("schema")
    if _is_bool(schema_val) or schema_val != PLACEMENTS_SCHEMA_VERSION:
        raise S2REvalError(f"placements schema must be {PLACEMENTS_SCHEMA_VERSION}, got {schema_val!r} in {file_path}")

    scan_pose = _req_str(data.get("scan_pose"), "placements.scan_pose")
    scene = _req_str(data.get("scene", DEFAULT_SCENE), "placements.scene")
    raw_target = data.get("target_xy_m")
    target_vec = list(DEFAULT_TARGET_XY_M) if raw_target is None else _req_vec(raw_target, 2, "placements.target_xy_m")

    raw_fixtures = data.get("fixtures")
    if not isinstance(raw_fixtures, list) or not raw_fixtures:
        raise S2REvalError("placements.fixtures must be a non-empty list")

    fixtures: list[FixturePlacement] = []
    seen_ids: set[str] = set()
    seen_indices: set[int] = set()
    for pos, item in enumerate(raw_fixtures):
        prefix = f"placements.fixtures[{pos}]"
        if not isinstance(item, dict):
            raise S2REvalError(f"{prefix} must be a JSON object, got {type(item).__name__}")
        fid = _req_str(item.get("id"), f"{prefix}.id")
        if fid in seen_ids:
            raise S2REvalError(f"duplicate fixture id {fid!r} in {file_path}")
        seen_ids.add(fid)

        fidx = _req_int(item.get("index"), f"{prefix}.index", min_value=0)
        if fidx in seen_indices:
            raise S2REvalError(f"duplicate fixture index {fidx} in {file_path}")
        seen_indices.add(fidx)

        raw_pose = item.get("start_pose_base")
        if not isinstance(raw_pose, dict):
            raise S2REvalError(f"{prefix}.start_pose_base must be a JSON object")
        xyz_m = _req_vec(raw_pose.get("xyz_m"), 3, f"{prefix}.start_pose_base.xyz_m")
        has_yaw = raw_pose.get("yaw_rad") is not None
        has_rpy = raw_pose.get("rpy_rad") is not None
        if has_yaw and has_rpy:
            raise S2REvalError(f"{prefix}.start_pose_base must specify either yaw_rad or rpy_rad, not both")
        start_pose_base: dict[str, Any] = {"xyz_m": xyz_m}
        if has_rpy:
            start_pose_base["rpy_rad"] = _req_vec(raw_pose["rpy_rad"], 3, f"{prefix}.start_pose_base.rpy_rad")
        else:
            start_pose_base["yaw_rad"] = _req_float(raw_pose.get("yaw_rad", 0.0), f"{prefix}.start_pose_base.yaw_rad")

        repeats = _req_int(item.get("repeats", 1), f"{prefix}.repeats", min_value=1)
        label = item.get("label", "")
        notes = item.get("notes", "")
        if not isinstance(label, str):
            raise S2REvalError(f"{prefix}.label must be a string, got {label!r}")
        if not isinstance(notes, str):
            raise S2REvalError(f"{prefix}.notes must be a string, got {notes!r}")
        fixtures.append(FixturePlacement(fid, fidx, start_pose_base, repeats, label.strip(), notes.strip()))

    return PlacementsConfig(
        schema=PLACEMENTS_SCHEMA_VERSION,
        scene=scene,
        scan_pose=scan_pose,
        target_xy_m=(target_vec[0], target_vec[1]),
        fixtures=tuple(fixtures),
        sha256=sha256_hex,
        path=file_path.resolve(),
    )


def expand_trial_plan(placements: PlacementsConfig) -> list[TrialPlan]:
    """Expand fixtures and per-fixture repeat counts into an ordered list of trials."""
    plan: list[TrialPlan] = []
    for fixture in placements.fixtures:
        for repeat_idx in range(fixture.repeats):
            plan.append(TrialPlan(len(plan), fixture, repeat_idx, fixture.repeats, placements.scan_pose))
    return plan


def load_rubric_file(path: str | Path) -> list[dict[str, Any]]:
    """Load preloaded rubric entries bound to ``trial_id`` and ``evidence_sha256``."""
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise S2REvalError(f"rubric file not found: {file_path}")
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise S2REvalError(f"failed to parse rubric file {file_path}: {exc}") from exc
    items = raw["trials"] if isinstance(raw, dict) and isinstance(raw.get("trials"), list) else raw
    if not isinstance(items, list) or not items or any(not isinstance(e, dict) for e in items):
        raise S2REvalError(f'rubric file {file_path} must be a non-empty JSON list or {{"trials": [...]}}')
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(items):
        tid = _req_str(entry.get("trial_id"), f"rubric[{idx}].trial_id")
        if tid in seen_ids:
            raise S2REvalError(f"duplicate trial_id {tid!r} in rubric file {file_path}")
        seen_ids.add(tid)
        ev_sha = entry.get("evidence_sha256")
        if not _is_sha256_hex(ev_sha):
            raise S2REvalError(
                f"rubric[{idx}].evidence_sha256 must be a 64-character SHA-256 hex digest bound to trial evidence"
            )
        norm = dict(entry)
        norm["trial_id"] = tid
        norm["evidence_sha256"] = str(ev_sha).strip().lower()
        out.append(norm)
    return out


def make_rubric_file_provider(entries: Sequence[Mapping[str, Any]]) -> RubricInputFn:
    """Return a :data:`RubricInputFn` that enforces ``trial_id`` and ``evidence_sha256`` binding."""
    by_id: dict[str, dict[str, Any]] = {}
    for entry in entries:
        tid = str(entry.get("trial_id") or "").strip()
        if tid:
            by_id[tid] = dict(entry)

    def _provide(trial: TrialPlan, held_obs: dict[str, Any]) -> Mapping[str, Any] | None:
        entry = by_id.get(trial.trial_id)
        actual_sha = str(held_obs.get("evidence_sha256") or "").strip().lower()
        if entry is None:
            return {
                "rubric_binding": {
                    "verified": False,
                    "error": "rubric_trial_id_missing",
                    "expected_trial_id": trial.trial_id,
                    "actual_evidence_sha256": actual_sha or None,
                }
            }
        expected_sha = str(entry.get("evidence_sha256") or "").strip().lower()
        if not actual_sha or expected_sha != actual_sha:
            return {
                "rubric_binding": {
                    "verified": False,
                    "error": "rubric_evidence_sha256_mismatch",
                    "trial_id": trial.trial_id,
                    "expected_evidence_sha256": expected_sha or None,
                    "actual_evidence_sha256": actual_sha or None,
                }
            }
        return {
            **entry,
            "rubric_binding": {
                "verified": True,
                "trial_id": trial.trial_id,
                "evidence_sha256": actual_sha,
                "source": "rubric_file",
            },
        }

    return _provide


def compute_policy_hash(policy_spec: str) -> tuple[str, str]:
    """Return ``(sha256_hex, hash_kind)`` for a policy bundle directory or runner policy spec."""
    spec = policy_spec.strip()
    candidate_str: str | None = None
    if spec.startswith(("onnx:", "rmlp:")):
        candidate_str = spec.split(":", 1)[1]
    elif not spec.startswith(("scripted:", "replay:", "sine:")):
        candidate_str = spec

    if candidate_str is not None:
        candidate = Path(candidate_str).expanduser()
        if (candidate.is_dir() and (candidate / "policy.json").is_file()) or (
            candidate.is_file() and candidate.name == "policy.json"
        ):
            bundle_dir = candidate if candidate.is_dir() else candidate.parent
            try:
                _, _, manifest_bytes, model_rel, _, model_bytes = _resolve_policy_dir_files(bundle_dir)
                return compute_policy_bundle_digest_bytes(manifest_bytes, model_bytes, model_rel), "bundle"
            except ReleaseGateError as exc:
                raise S2REvalError(f"failed to hash policy bundle {bundle_dir}: {exc}") from exc
        if candidate.is_dir():
            resolved = candidate.resolve()
            files = sorted(p for p in resolved.rglob("*") if p.is_file())
            if not files:
                raise S2REvalError(f"policy directory is empty: {resolved}")
            h = hashlib.sha256()
            for fp in files:
                content = fp.read_bytes()
                h.update(fp.relative_to(resolved).as_posix().encode() + b"\x00")
                h.update(str(len(content)).encode("ascii") + b"\x00" + content)
            return h.hexdigest(), "directory"

    s = spec[len("scripted:") :] if spec.startswith("scripted:") else spec
    if s.startswith("replay:"):
        root_str, sep, ep = s[len("replay:") :].rpartition(":")
        info_path = Path(root_str).expanduser() / "meta" / "info.json" if (sep and root_str and ep.isdigit()) else None
        if info_path is not None and info_path.is_file():
            h = hashlib.sha256()
            h.update(f"replay:{ep}\0".encode() + info_path.read_bytes())
            return h.hexdigest(), "replay"

    return hashlib.sha256(f"policy-spec:{spec}".encode()).hexdigest(), "spec"
