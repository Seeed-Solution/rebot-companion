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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .onnx_policy import canonical_robot_id, load_onnx_manifest

RELEASE_GATE_SCHEMA_VERSION = "rebot-release-gate/v1"
AUTHORIZATION_TIERS = ("supervised_first_run", "production_release")
SUPERVISED_FIRST_RUN_MAX_SPEED_SCALE = 0.3
MIN_SIM_EVAL_SEEDS = 10
SUPPORTED_RUNNER_UNIT_MODES = ("rad", "so101_norm", "deg")
_SHA256_HEX_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")


class ReleaseGateError(RuntimeError):
    """Raised when a release gate artifact or runtime check fails closed."""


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


def _resolve_policy_dir_files(policy_dir: str | Path) -> tuple[Path, Path, bytes, str, Path, bytes]:
    """Resolve and validate `policy.json` and the declared model file inside `policy_dir`."""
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


def compute_policy_digest(policy_dir: str | Path) -> str:
    """Compute a deterministic SHA-256 digest over ``policy.json`` and ``model.onnx``."""
    _, _, policy_json_bytes, model_rel_posix, _, model_bytes = _resolve_policy_dir_files(policy_dir)
    h = hashlib.sha256()
    for rel_name, content in (("policy.json", policy_json_bytes), (model_rel_posix, model_bytes)):
        h.update(rel_name.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(len(content)).encode("ascii"))
        h.update(b"\x00")
        h.update(content)
    return h.hexdigest()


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
            rec_dict = _require_dict(raw_rec, "supervised_real_run_record")
            if not rec_dict:
                raise ReleaseGateError("supervised_real_run_record must not be empty when provided")
            supervised_real_run_record = dict(rec_dict)
        elif authorization_tier == "production_release":
            raise ReleaseGateError(
                "authorization_tier 'production_release' requires a non-empty 'supervised_real_run_record'"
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


def verify_release_gate(
    gate: ReleaseGate,
    *,
    policy_dir: str | Path,
    profile_id: str | None,
    speed_scale: float,
    unit_mode: str | None = None,
    action_space: str | None = None,
    fps: int | None = None,
    scene_id: str | None = None,
    tool_id: str | None = None,
    calibration_digest: str | None = None,
    shadow_evidence_path: str | Path | None = None,
) -> str:
    """Fail-closed verification of a :class:`ReleaseGate` against policy artifact and runtime parameters.

    Returns the verified ``policy_sha256`` digest on success; raises :class:`ReleaseGateError` on any violation.
    """
    if not isinstance(gate, ReleaseGate):
        raise ReleaseGateError(f"Expected ReleaseGate instance, got {type(gate).__name__}")

    # Re-validate structure & types in case ReleaseGate was instantiated directly in Python
    validated = ReleaseGate.from_dict(asdict(gate), source_path=gate.source_path)

    # 1. Verify policy artifact digest and manifest binding
    actual_digest = compute_policy_digest(policy_dir)
    if actual_digest != validated.policy_sha256:
        raise ReleaseGateError(
            f"Policy SHA-256 mismatch: gate binds {validated.policy_sha256}, "
            f"but {Path(policy_dir)} computed {actual_digest}"
        )

    try:
        manifest = load_onnx_manifest(policy_dir)
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise ReleaseGateError(f"Failed to load ONNX policy manifest in {policy_dir}: {exc}") from exc

    # 2. Verify profile_id identity via canonical_robot_id
    canon_gate_profile = canonical_robot_id(validated.profile_id)
    canon_runtime_profile = canonical_robot_id(profile_id)
    if canon_runtime_profile is None:
        raise ReleaseGateError("Runtime arm schema did not report a non-empty 'profile_id'")
    if canon_gate_profile != canon_runtime_profile:
        raise ReleaseGateError(
            f"Release gate profile_id {validated.profile_id!r} ({canon_gate_profile}) "
            f"does not match runtime arm profile_id {profile_id!r} ({canon_runtime_profile})"
        )
    canon_manifest_robot = canonical_robot_id(manifest.robot)
    if canon_manifest_robot != canon_gate_profile:
        raise ReleaseGateError(
            f"ONNX manifest robot {manifest.robot!r} ({canon_manifest_robot}) "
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

    if unit_mode is not None and unit_mode != rc["unit_mode"]:
        raise ReleaseGateError(
            f"Runtime unit_mode {unit_mode!r} does not match release gate runner_config.unit_mode {rc['unit_mode']!r}"
        )
    if manifest.has_explicit_unit_mode and manifest.unit_mode != rc["unit_mode"]:
        raise ReleaseGateError(
            f"ONNX manifest unit_mode {manifest.unit_mode!r} does not match "
            f"release gate runner_config.unit_mode {rc['unit_mode']!r}"
        )

    if action_space is not None and action_space != rc["action_space"]:
        raise ReleaseGateError(
            f"Runtime action_space {action_space!r} does not match "
            f"release gate runner_config.action_space {rc['action_space']!r}"
        )
    if manifest.action_space != rc["action_space"]:
        raise ReleaseGateError(
            f"ONNX manifest action_space {manifest.action_space!r} does not match "
            f"release gate runner_config.action_space {rc['action_space']!r}"
        )

    if fps is not None:
        runtime_fps = _require_int(fps, "fps")
        if runtime_fps != rc["fps"]:
            raise ReleaseGateError(
                f"Runtime fps ({runtime_fps}) does not match release gate runner_config.fps ({rc['fps']})"
            )

    if scene_id is not None and scene_id != validated.scene_id:
        raise ReleaseGateError(f"Runtime scene_id {scene_id!r} does not match release gate {validated.scene_id!r}")
    if tool_id is not None and tool_id != validated.tool_id:
        raise ReleaseGateError(f"Runtime tool_id {tool_id!r} does not match release gate {validated.tool_id!r}")
    if calibration_digest is not None and calibration_digest != validated.calibration_digest:
        raise ReleaseGateError(
            f"Runtime calibration_digest {calibration_digest!r} does not match "
            f"release gate {validated.calibration_digest!r}"
        )

    # 4. Verify simulation evaluation gate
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

    # 5. Verify human/shadow prerequisites
    pre = validated.prerequisites
    if pre["calibration_verified"] is not True:
        raise ReleaseGateError("prerequisites.calibration_verified must be True")
    if pre["power_cut_witnessed"] is not True:
        raise ReleaseGateError("prerequisites.power_cut_witnessed must be True")
    if pre["shadow_run_passed"] is not True:
        raise ReleaseGateError("prerequisites.shadow_run_passed must be True")

    if shadow_evidence_path is not None:
        ev_path = Path(shadow_evidence_path).expanduser().resolve()
        if not ev_path.is_file():
            raise ReleaseGateError(f"Shadow evidence file does not exist: {ev_path}")
        try:
            ev_bytes = ev_path.read_bytes()
            ev_data = json.loads(ev_bytes.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReleaseGateError(f"Failed to parse shadow evidence {ev_path}: {exc}") from exc
        if not isinstance(ev_data, dict) or ev_data.get("shadow_run_passed") is not True:
            raise ReleaseGateError(f"Shadow evidence {ev_path} does not report shadow_run_passed=True")
        if ev_data.get("policy_sha256") != validated.policy_sha256:
            raise ReleaseGateError(
                f"Shadow evidence policy_sha256 {ev_data.get('policy_sha256')!r} "
                f"does not match gate {validated.policy_sha256!r}"
            )
        expected_ev_sha = pre.get("shadow_evidence_sha256")
        if expected_ev_sha is not None:
            actual_ev_sha = hashlib.sha256(ev_bytes).hexdigest()
            if actual_ev_sha != expected_ev_sha:
                raise ReleaseGateError(
                    f"Shadow evidence SHA-256 mismatch: expected {expected_ev_sha}, got {actual_ev_sha}"
                )

    # 6. Verify production_release supervised real-run record
    if validated.authorization_tier == "production_release":
        rec = validated.supervised_real_run_record
        if not isinstance(rec, dict) or not rec:
            raise ReleaseGateError(
                "production_release requires a non-empty supervised_real_run_record"
            )
        if "passed" in rec and rec["passed"] is not True:
            raise ReleaseGateError("production_release supervised_real_run_record.passed must be True")
        if "policy_sha256" in rec:
            rec_sha = _require_sha256_hex(rec["policy_sha256"], "supervised_real_run_record.policy_sha256")
            if rec_sha != validated.policy_sha256:
                raise ReleaseGateError(
                    f"supervised_real_run_record.policy_sha256 ({rec_sha}) "
                    f"does not match gate policy_sha256 ({validated.policy_sha256})"
                )

    return actual_digest
