from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

from rebot.client import ObservationSchema
from rebot.errors import RebotError

from . import units
from .onnx_policy import (
    OnnxPolicyManifest,
    canonical_robot_id,
    validate_execution_contract,
)
from .policy_models import (
    LeRobotPolicy,
    OnnxPolicy,
    Policy,
    ReplayPolicy,
    RmlpPolicy,
    SinePolicy,
    _is_video_embedding_policy,
    log,
)
from .release_gate import (
    EMPTY_CALIBRATION_DIGEST,
    SHADOW_EVIDENCE_SCHEMA_VERSION,
    PolicyGateError,
    ReleaseGate,
    ReleaseGateError,
    RunnerError,
    load_release_gate,
    verify_release_gate,
)

SIM_FOLLOWERS = ("mock", "sim")
DEFAULT_LEAD_RAD = 0.2  # armd's servo_max_lead_rad default (control_safety_contract.md)
LIMIT_MARGIN = 1e-3  # rad inside the joint limits
DEFAULT_MAX_VELOCITY_RAD_S = 0.6  # conservative fallback when schema omits max_velocity


def _check_lerobot_calib_compatible(
    lerobot_calib: str | Path | None,
    action_units: str,
    state_units: str,
) -> None:
    if lerobot_calib is not None and ("deg" in (action_units, state_units)):
        raise RunnerError(
            "--lerobot-calib is incompatible with 'deg' unit mode; it calibrates 'so101_norm' [-100, 100] ranges"
        )


def _write_shadow_evidence_atomic(target: Path, payload: dict[str, Any]) -> None:
    """Atomically publish a shadow-evidence JSON receipt via temp file + fsync + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(serialized)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _write_early_shadow_failure_evidence(
    args: argparse.Namespace,
    policy: Policy | None,
    *,
    reason: str,
    detail: str,
) -> None:
    if not (getattr(args, "dry_run", False) and getattr(args, "write_shadow_evidence", None)):
        return
    fps_val = args.fps if getattr(args, "fps", None) is not None else getattr(policy, "fps", None)
    payload = {
        "schema_version": SHADOW_EVIDENCE_SCHEMA_VERSION,
        "run_id": uuid.uuid4().hex,
        "policy": getattr(policy, "name", str(args.policy)),
        "policy_sha256": getattr(policy, "policy_sha256", None),
        "profile_id": None,
        "canonical_profile_id": None,
        "follower": None,
        "fps": int(fps_val) if isinstance(fps_val, int) and not isinstance(fps_val, bool) else 0,
        "steps": 0,
        "frames": 0,
        "reason": reason,
        "detail": detail,
        "violations": [
            {"type": reason, "detail": detail},
            {"type": "no_steps_executed", "detail": "shadow run failed before executing policy steps"},
        ],
        "shadow_run_passed": False,
        "dry_run": True,
    }
    _write_shadow_evidence_atomic(Path(args.write_shadow_evidence), payload)


class _PolicyRunnerPreflightMixin:
    def _read_arm(self) -> None:
        follower = None
        try:
            describe = self.client.get_safety_describe()
            follower = (describe.get("device") or {}).get("follower")
            hz = (describe.get("timing") or {}).get("control_hz")
            if isinstance(hz, (int, float)) and math.isfinite(hz) and hz > 0:
                self._control_hz = float(hz)
        except (RebotError, OSError, ValueError) as exc:
            log.info("no safety description (%s); follower unknown", exc)
        self.result.follower = follower
        if not self.dry_run and follower not in SIM_FOLLOWERS:
            policy_manifest = getattr(self.policy, "manifest", None)
            is_rmlp = isinstance(self.policy, RmlpPolicy) or (
                isinstance(policy_manifest, OnnxPolicyManifest)
                and str(policy_manifest.model_file).lower().endswith(".rmlp")
            )
            is_video_emb = _is_video_embedding_policy(self.policy)
            if is_video_emb:
                extra = " (and RMLP_PC_LIVE_FORBIDDEN)" if is_rmlp else ""
                raise PolicyGateError(
                    f"VIDEO_EMBEDDING_PC_LIVE_FORBIDDEN{extra}: armd follower is {follower or 'unknown'} "
                    "(not mock/sim); PC live execution of video_embedding policies is forbidden. "
                    "Use --dry-run (shadow mode) on PC, or run onboard via armd live_gated."
                )
            if is_rmlp:
                raise PolicyGateError(
                    f"RMLP_PC_LIVE_FORBIDDEN: armd follower is {follower or 'unknown'} "
                    "(not mock/sim); PC live execution of .rmlp policies is forbidden. "
                    "Use --dry-run (shadow mode) on PC, or run onboard via armd live_gated."
                )
            if self._is_learned_policy():
                if self.release_gate is None:
                    raise RunnerError(
                        f"armd follower is {follower or 'unknown'} (not mock/sim): live execution of learned policy "
                        f"{self.policy.name!r} on real hardware is blocked pending the P1 release gate, "
                        "even when --i-am-at-the-arm is set. Use --dry-run (shadow mode) to evaluate without actuation."
                    )
                if not isinstance(self.policy, OnnxPolicy):
                    raise RunnerError(
                        f"armd follower is {follower or 'unknown'} (not mock/sim): --release-gate only supports "
                        f"OnnxPolicy (rebot-onnx-policy/v1), got {type(self.policy).__name__}."
                    )
                if not self.operator_present:
                    raise RunnerError(
                        f"armd follower is {follower or 'unknown'} (not mock/sim): live execution with --release-gate "
                        "still requires --i-am-at-the-arm."
                    )
            elif not self.operator_present:
                raise RunnerError(
                    f"armd follower is {follower or 'unknown'} (not mock/sim): the policy would move a real arm. "
                    "Stand at the arm with a way to cut power and pass --i-am-at-the-arm."
                )
        res = self.client.request("GET", "/api/v1/observation/schema")
        res.raise_for_status()
        raw_schema = res.json()
        schema = ObservationSchema.from_dict(raw_schema)
        self.schema = schema
        self.dof = schema.dof
        self.gripper_joint = schema.gripper_joint

        try:
            limits = [
                (float(lim["min_position"]), float(lim["max_position"])) for lim in raw_schema.get("limits") or []
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise RunnerError(f"armd schema joint limits are malformed: {exc}") from exc
        if len(limits) != self.dof or not all(
            math.isfinite(lo) and math.isfinite(hi) and hi - lo > 2 * LIMIT_MARGIN for lo, hi in limits
        ):
            raise RunnerError(f"armd schema joint limits are unusable (need {self.dof} finite min < max): {limits}")
        self.limits = limits

        max_velocities: list[float] = []
        for idx, lim in enumerate(raw_schema.get("limits") or []):
            raw_v = lim.get("max_velocity") if isinstance(lim, dict) else getattr(lim, "max_velocity", None)
            if raw_v is None:
                max_velocities.append(DEFAULT_MAX_VELOCITY_RAD_S)
            else:
                if isinstance(raw_v, bool):
                    raise RunnerError(f"armd schema joint {idx + 1} max_velocity must be numeric, got {raw_v!r}")
                try:
                    vf = float(raw_v)
                except (TypeError, ValueError) as exc:
                    raise RunnerError(f"armd schema joint {idx + 1} max_velocity is malformed: {exc}") from exc
                if not math.isfinite(vf) or vf <= 0:
                    raise RunnerError(
                        f"armd schema joint {idx + 1} max_velocity must be finite > 0, got {raw_v!r}"
                    )
                max_velocities.append(vf)
        self.max_velocities = max_velocities

        self.closed_rad, self.open_rad = units.resolve_schema_gripper_bounds(
            schema.gripper_policy, limits, self.gripper_joint
        )

        if self.lerobot_calib is not None:
            if not (
                self.dof == 6 and self.gripper_joint == 5 and (self.schema is None or self.schema.arm_dof in (None, 5))
            ):
                raise RunnerError(
                    f"--lerobot-calib requires a 6-DOF arm with gripper_joint=5 (got dof={self.dof}, "
                    f"gripper_joint={self.gripper_joint}, arm_dof={getattr(self.schema, 'arm_dof', None)})"
                )
            if self.schema is None or getattr(self.schema, "feetech_joints", None) is None:
                log.warning(
                    "PolicyRunner: --lerobot-calib used but follower feetech_joints schema is missing; "
                    "assuming default direction and center ticks"
                )
            calib_path = Path(self.lerobot_calib).expanduser().resolve()
            if not calib_path.is_file():
                raise RunnerError(f"calibration file not found: {calib_path}")
            try:
                calib_bytes = calib_path.read_bytes()
            except OSError as exc:
                raise RunnerError(f"failed to read calibration file {calib_path}: {exc}") from exc
            if not calib_bytes:
                raise RunnerError(f"calibration file is empty: {calib_path}")
            self._lerobot_calib_digest = hashlib.sha256(calib_bytes).hexdigest()
            tmp_calib: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    suffix=".json",
                    delete=False,
                ) as tf:
                    tmp_calib = tf.name
                    tf.write(calib_bytes)
                    tf.flush()
                l_limits, l_closed, l_open = units.load_lerobot_norm_bounds(tmp_calib, schema=self.schema)
            finally:
                if tmp_calib is not None:
                    try:
                        os.unlink(tmp_calib)
                    except OSError:
                        pass
            self._lerobot_limits = l_limits
            self._lerobot_closed_rad = l_closed
            self._lerobot_open_rad = l_open

        lead = raw_schema.get("servo_max_lead_rad")
        self.lead = float(lead) if isinstance(lead, (int, float)) and lead > 0 else DEFAULT_LEAD_RAD

        policy_dof = None
        if hasattr(self.policy, "action_dim") and self.policy.action_dim is not None:
            policy_dof = self.policy.action_dim
        elif (
            hasattr(self.policy, "actions")
            and hasattr(self.policy.actions, "shape")
            and len(self.policy.actions.shape) > 1
        ):
            policy_dof = int(self.policy.actions.shape[1])
        elif hasattr(self.policy, "dof"):
            policy_dof = self.policy.dof

        if policy_dof is not None and policy_dof != self.dof:
            raise RunnerError(f"policy action dimension ({policy_dof}) does not match arm DOF ({self.dof})")

        raw_as = getattr(self.policy, "action_space", None)
        if isinstance(raw_as, str) and raw_as != "joint_positions":
            raise RunnerError(
                f"policy {self.policy.name!r} uses action_space={raw_as!r}; only 'joint_positions' is supported"
            )
        manifest = getattr(self.policy, "manifest", None)
        if isinstance(manifest, OnnxPolicyManifest):
            effective_strict = (follower not in SIM_FOLLOWERS) or bool(self.strict_manifest)
            try:
                validate_execution_contract(
                    manifest,
                    schema,
                    follower=follower,
                    strict=effective_strict,
                )
            except ValueError as exc:
                raise RunnerError(str(exc)) from exc

        if isinstance(self.policy, SinePolicy):
            self.policy.bind_schema(schema)

        prof = (schema.profile_id or "").lower()
        is_so_arm = (
            prof.startswith("so_arm")
            or prof.startswith("so-arm")
            or schema.arm_dof == 5
            or (self.dof == 6 and self.gripper_joint is not None)
        )
        is_learned_or_replay = isinstance(self.policy, (LeRobotPolicy, ReplayPolicy, OnnxPolicy, RmlpPolicy))
        require_meta = is_learned_or_replay and is_so_arm

        policy_info = getattr(self.policy, "info", None)
        if isinstance(self.policy, LeRobotPolicy) and policy_info is None:
            extracted_stats = None
            for proc in (getattr(self.policy, "pre", None), getattr(self.policy, "post", None)):
                if proc is not None and hasattr(proc, "stats") and isinstance(proc.stats, dict):
                    extracted_stats = proc.stats
                    break
            if extracted_stats:
                policy_info = {"stats": extracted_stats}
            elif not is_so_arm:
                log.warning("LeRobotPolicy metadata/stats unavailable; falling back to rad units on 7-DOF arm")

        if isinstance(self.policy, SinePolicy):
            if self.action_units_requested not in ("auto", "rad") or self.state_units_requested not in ("auto", "rad"):
                raise RunnerError("sine policy works in radians only; omit --state-units/--action-units or pass 'rad'")
            self.action_units = "rad"
            self.state_units = "rad"
        else:
            try:
                self.action_units = units.resolve_unit_mode(
                    self.action_units_requested, policy_info, require_metadata=require_meta
                )
                self.state_units = units.resolve_unit_mode(
                    self.state_units_requested, policy_info, require_metadata=require_meta
                )
            except ValueError as exc:
                raise RunnerError(str(exc)) from exc

        _check_lerobot_calib_compatible(self.lerobot_calib, self.action_units, self.state_units)

        if isinstance(policy_info, dict):
            meta_unit = policy_info.get("unit_mode") or policy_info.get("rebot_unit_mode")
            if meta_unit is not None:
                meta_unit_str = str(meta_unit).strip()
                if meta_unit_str:
                    if self.action_units_requested != "auto" and self.action_units_requested != meta_unit_str:
                        if not self.override_unit_mode:
                            raise RunnerError(
                                f"explicit action_units {self.action_units_requested!r} conflicts with policy "
                                f"metadata unit_mode {meta_unit_str!r}; pass --override-unit-mode to force"
                            )
                        log.warning(
                            "explicit action_units %r differs from policy metadata unit_mode %r",
                            self.action_units_requested,
                            meta_unit_str,
                        )
                    if self.state_units_requested != "auto" and self.state_units_requested != meta_unit_str:
                        if not self.override_unit_mode:
                            raise RunnerError(
                                f"explicit state_units {self.state_units_requested!r} conflicts with policy "
                                f"metadata unit_mode {meta_unit_str!r}; pass --override-unit-mode to force"
                            )
                        log.warning(
                            "explicit state_units %r differs from policy metadata unit_mode %r",
                            self.state_units_requested,
                            meta_unit_str,
                        )

        if (
            any(m in ("so101_norm", "deg") for m in (self.action_units, self.state_units))
            and self.lerobot_calib is None
        ):
            norm_b = policy_info.get("normalization_bounds") if isinstance(policy_info, dict) else None
            if isinstance(norm_b, dict) and ("limits" in norm_b or "closed_rad" in norm_b or "open_rad" in norm_b):
                rec_lims = norm_b.get("limits")
                if rec_lims is not None:
                    if not isinstance(rec_lims, (list, tuple)) or len(rec_lims) != self.dof:
                        lims_len = len(rec_lims) if isinstance(rec_lims, (list, tuple)) else "invalid"
                        raise RunnerError(
                            f"normalization_bounds limits length ({lims_len}) does not match arm DOF ({self.dof})"
                        )
                    parsed_lims = []
                    for i, lim in enumerate(rec_lims):
                        if not isinstance(lim, (list, tuple)) or len(lim) != 2:
                            raise RunnerError(
                                f"normalization_bounds limits[{i}] must be sequence of length 2, got {lim!r}"
                            )
                        try:
                            lo = float(lim[0])
                            hi = float(lim[1])
                        except (ValueError, TypeError) as exc:
                            raise RunnerError(
                                f"normalization_bounds limits[{i}] values must be floats, got {lim!r}: {exc}"
                            ) from exc
                        if not (math.isfinite(lo) and math.isfinite(hi)):
                            raise RunnerError(
                                f"normalization_bounds limits[{i}] values must be finite floats, got ({lo}, {hi})"
                            )
                        if abs(hi - lo) <= 1e-6:
                            raise RunnerError(
                                f"normalization_bounds limits[{i}] range must satisfy "
                                f"abs(hi - lo) > 1e-6, got ({lo}, {hi})"
                            )
                        parsed_lims.append((lo, hi))
                    self._recorded_limits = parsed_lims

                if "closed_rad" in norm_b and norm_b.get("closed_rad") is not None:
                    val = norm_b["closed_rad"]
                    try:
                        c_rad = float(val)
                    except (ValueError, TypeError) as exc:
                        raise RunnerError(f"normalization_bounds closed_rad must be float, got {val!r}: {exc}") from exc
                    if not math.isfinite(c_rad):
                        raise RunnerError(f"normalization_bounds closed_rad must be finite, got {val!r}")
                    self._recorded_closed_rad = c_rad

                if "open_rad" in norm_b and norm_b.get("open_rad") is not None:
                    val = norm_b["open_rad"]
                    try:
                        o_rad = float(val)
                    except (ValueError, TypeError) as exc:
                        raise RunnerError(f"normalization_bounds open_rad must be float, got {val!r}: {exc}") from exc
                    if not math.isfinite(o_rad):
                        raise RunnerError(f"normalization_bounds open_rad must be finite, got {val!r}")
                    self._recorded_open_rad = o_rad

                if self._recorded_closed_rad is not None and self._recorded_open_rad is not None:
                    if abs(self._recorded_open_rad - self._recorded_closed_rad) <= 1e-6:
                        raise RunnerError(
                            f"normalization_bounds open_rad ({self._recorded_open_rad}) and "
                            f"closed_rad ({self._recorded_closed_rad}) must satisfy abs(open_rad - closed_rad) > 1e-6"
                        )
            elif (self.action_units == "so101_norm" or self.state_units == "so101_norm") and not (
                isinstance(policy_info, dict) and policy_info.get("rebot_unit_mode")
            ):
                log.warning(
                    "so101_norm is active without --lerobot-calib and without 'rebot_unit_mode' in metadata; "
                    "normalizing using armd schema joint limits (rebot-record convention). "
                    "If running an external LeRobot policy, pass --lerobot-calib <calib.json> to align motor ranges."
                )

        if self.release_gate is not None and not self.dry_run:
            if not isinstance(self.policy, OnnxPolicy):
                raise RunnerError(
                    f"--release-gate only supports OnnxPolicy (rebot-onnx-policy/v1), got {type(self.policy).__name__}"
                )
            policy_sha256 = getattr(self.policy, "policy_sha256", None)
            policy_manifest = getattr(self.policy, "manifest", None)
            if not isinstance(policy_sha256, str) or not isinstance(policy_manifest, OnnxPolicyManifest):
                raise RunnerError(
                    "OnnxPolicy is missing immutable snapshot digest/manifest; cannot verify release gate"
                )
            if self.action_units != self.state_units:
                raise RunnerError(
                    f"action_units ({self.action_units!r}) and state_units ({self.state_units!r}) "
                    "must match under --release-gate"
                )
            try:
                gate = (
                    self.release_gate
                    if isinstance(self.release_gate, ReleaseGate)
                    else load_release_gate(self.release_gate)
                )
                eff_scene_id, eff_tool_id, eff_calib_digest = self._resolve_release_gate_context()
                verified_digest = verify_release_gate(
                    gate,
                    policy_sha256=policy_sha256,
                    manifest=policy_manifest,
                    profile_id=schema.profile_id,
                    speed_scale=self.speed_scale,
                    unit_mode=self.action_units,
                    action_space=policy_manifest.action_space,
                    fps=self.fps,
                    scene_id=eff_scene_id,
                    tool_id=eff_tool_id,
                    calibration_digest=eff_calib_digest,
                    shadow_evidence_path=self.shadow_evidence,
                )
            except ReleaseGateError as exc:
                raise RunnerError(str(exc)) from exc
            log.info(
                "Release gate verified (tier=%s, profile=%s, policy_sha256=%s)",
                gate.authorization_tier,
                gate.profile_id,
                verified_digest[:12],
            )

    def _resolve_release_gate_context(self) -> tuple[str | None, str | None, str]:
        """Resolve runtime ``(scene_id, tool_id, calibration_digest)`` for release-gate verification."""
        scene_id = self.scene_id.strip() if isinstance(self.scene_id, str) and self.scene_id.strip() else None
        tool_id = self.tool_id.strip() if isinstance(self.tool_id, str) and self.tool_id.strip() else None

        sandbox_state: dict[str, Any] | None = None
        try:
            raw_state = self._sandbox_get("/api/v1/sandbox/state")
            if isinstance(raw_state, dict):
                sandbox_state = raw_state
        except Exception:
            sandbox_state = None

        if sandbox_state is not None:
            sb_mode = sandbox_state.get("mode")
            sb_scene = sandbox_state.get("active_scene")
            sb_tool = sandbox_state.get("active_tool")
            sb_scene_str = sb_scene.strip() if isinstance(sb_scene, str) and sb_scene.strip() else None
            sb_tool_str = sb_tool.strip() if isinstance(sb_tool, str) and sb_tool.strip() else None
            if sb_mode in ("sim", "wasm"):
                if scene_id is not None and sb_scene_str is not None and sb_scene_str != scene_id:
                    raise RunnerError(
                        f"Runtime scene_id {scene_id!r} conflicts with armd active_scene {sb_scene_str!r}"
                    )
                if tool_id is not None and sb_tool_str is not None and sb_tool_str != tool_id:
                    raise RunnerError(
                        f"Runtime tool_id {tool_id!r} conflicts with armd active_tool {sb_tool_str!r}"
                    )
            else:
                if scene_id is not None and sb_scene_str not in (None, "default") and sb_scene_str != scene_id:
                    raise RunnerError(
                        f"Runtime scene_id {scene_id!r} conflicts with armd active_scene {sb_scene_str!r}"
                    )
                if tool_id is not None and sb_tool_str not in (None, "default") and sb_tool_str != tool_id:
                    raise RunnerError(
                        f"Runtime tool_id {tool_id!r} conflicts with armd active_tool {sb_tool_str!r}"
                    )
            if scene_id is None and sb_scene_str is not None:
                scene_id = sb_scene_str
            if tool_id is None and sb_tool_str is not None:
                tool_id = sb_tool_str

        if self.lerobot_calib is not None:
            calib_file_digest = self._lerobot_calib_digest
            if calib_file_digest is None:
                raise RunnerError("Internal error: --lerobot-calib digest was not captured during _read_arm()")
            if isinstance(self.calibration_digest, str) and self.calibration_digest.strip():
                explicit_calib = self.calibration_digest.strip()
                if explicit_calib != calib_file_digest:
                    raise RunnerError(
                        f"Explicit calibration_digest {explicit_calib!r} does not match "
                        f"--lerobot-calib file SHA-256 {calib_file_digest!r}"
                    )
            calib_digest = calib_file_digest
        elif isinstance(self.calibration_digest, str) and self.calibration_digest.strip():
            explicit_calib = self.calibration_digest.strip()
            if explicit_calib != EMPTY_CALIBRATION_DIGEST:
                raise RunnerError(
                    "Explicit --calibration-digest without --lerobot-calib must match "
                    f"EMPTY_CALIBRATION_DIGEST ({EMPTY_CALIBRATION_DIGEST}), got {explicit_calib!r}"
                )
            calib_digest = EMPTY_CALIBRATION_DIGEST
        else:
            calib_digest = EMPTY_CALIBRATION_DIGEST

        return scene_id, tool_id, calib_digest

    def _sync_capture_age_result(self) -> None:
        self.result.capture_age_ms = self._emb_capture_age_ms
        self.result.capture_age_known = self._emb_capture_age_known
        self.result.capture_age_source = self._emb_capture_age_source
        self.result.clock_uncertainty_ms = self._emb_clock_uncertainty_ms

    def _build_shadow_evidence(self) -> dict[str, Any]:
        policy_sha256: str | None = getattr(self.policy, "policy_sha256", None)
        violations: list[dict[str, Any]] = []
        if not self.result.ok:
            violations.append(
                {
                    "type": self.result.reason or "unknown",
                    "detail": self.result.detail,
                }
            )
        if self.result.steps <= 0:
            violations.append({"type": "no_steps_executed", "detail": "shadow run executed 0 policy steps"})
        if self.result.limit_clipped_frames > 0:
            violations.append(
                {
                    "type": "joint_limit_clipped",
                    "count": int(self.result.limit_clipped_frames),
                    "detail": f"{self.result.limit_clipped_frames} shadow step(s) exceeded joint limits",
                }
            )
        shadow_run_passed = bool(self.result.ok and self.result.steps > 0 and not violations)
        profile_id = self.schema.profile_id if self.schema is not None else None
        return {
            "schema_version": SHADOW_EVIDENCE_SCHEMA_VERSION,
            "run_id": self._shadow_run_id or uuid.uuid4().hex,
            "policy": self.policy.name,
            "policy_sha256": policy_sha256,
            "profile_id": profile_id,
            "canonical_profile_id": canonical_robot_id(profile_id),
            "follower": self.result.follower,
            "fps": self.fps,
            "steps": int(self.result.steps),
            "frames": int(self.result.frames),
            "reason": self.result.reason,
            "detail": self.result.detail,
            "capture_age_ms": self._emb_capture_age_ms,
            "capture_age_known": self._emb_capture_age_known,
            "capture_age_source": self._emb_capture_age_source,
            "clock_uncertainty_ms": self._emb_clock_uncertainty_ms,
            "frames_unknown_provenance": int(self.result.frames_unknown_provenance),
            "violations": violations,
            "shadow_run_passed": shadow_run_passed,
            "dry_run": True,
        }

    def _write_shadow_evidence_file(self) -> None:
        assert self.write_shadow_evidence is not None
        _write_shadow_evidence_atomic(self.write_shadow_evidence, self._build_shadow_evidence())
