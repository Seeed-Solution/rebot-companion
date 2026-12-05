"""stdio MCP server exposing the reBot arm, camera snapshots and detections to an agent.

Launch (needs the ``agent`` extra)::

    uv run --directory <repo> --extra agent rebot-mcp \\
        --armd http://192.168.42.1:8765 --camera-ws ws://192.168.42.1:8001/

Logs go to stderr; stdout is the MCP channel.

Lease rules (rebot-armd binds actuator authority to one WebSocket lease):

* At startup the server tries a non-force lease. If the web cockpit or another client holds it,
  the server stays up without it and actuator tools return ``LEASE_BUSY``. The server never
  sends ``force=true`` on its own.
* While it holds the lease, heartbeats every 150 ms keep it; the cockpit's non-force retry
  cannot take it. If the cockpit preempts (its confirm button), tools return ``LEASE_LOST``
  and control comes back only through ``take_control``.
* By default the agent cannot take control from the cockpit, clear faults, or change safety
  configuration: ``take_control`` only acquires a free lease, ``clear_fault`` is not exposed (so
  after an E-stop or fault a person clears it in the web cockpit), and ``set_keepout`` /
  ``set_collision_guard`` are hidden (keep-out and collision guard are read-only).
  ``--allow-preempt`` adds ``take_control(force=true)``, ``--allow-clear-fault`` adds the
  ``clear_fault`` tool, and ``--allow-safety-config`` adds ``set_keepout`` and
  ``set_collision_guard``.

Operator PIN (armd started with one, rebot-armd >= 1.4.1): operator-only calls (detection trigger, pose
saves, calibration, ...) need an operator session. ``--operator-pin`` or ``$REBOT_OPERATOR_PIN`` (preferred:
a command-line value is visible in the process list) gives the server the PIN; it unlocks on demand and
keeps the token in memory. No tool unlocks, locks or reveals the PIN: the model never sees it. Without a
PIN those tools return ``OPERATOR_REQUIRED``.

Built on the mcp 2.x ``MCPServer`` API (the 1.x ``FastMCP`` class was renamed).
"""

from __future__ import annotations

import argparse
from ._grasp_tool_docs import GRASP_DRY_RUN_TOOL_DESC
import errno
import functools
import inspect
import json
import logging
import math
import os
import re
import stat
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
from mcp.server.mcpserver import Image, MCPServer
from mcp.types import CallToolResult, TextContent
from pydantic import BaseModel, Field, StrictInt
from scipy.spatial.transform import Rotation

from rebot._auth import PIN_ENV, pin_from_env
from rebot.client import (
    SANDBOX_MAX_FILES,
    SANDBOX_MAX_TOTAL_BYTES,
    SANDBOX_MAX_WIRE_BYTES,
    SANDBOX_PACK_ID_RE,
    ActionFailed,
    ActionResult,
    ArmCommandRejected,
    ArmConnectionError,
    ArmdClient,
    ArmFaultError,
    ArmSession,
    ArmStatus,
    LeaseError,
    MotionTimeout,
    ObservationSchema,
    check_sandbox_path_tree_conflicts,
    validate_sandbox_rel_path,
)
from rebot.detection import (
    DEFAULT_TRIGGER_PIPELINES,
    DetectionClient,
    DetectorUnavailable,
    parse_detections,
)
from rebot.errors import OperatorRequired, RebotError, UnsupportedError
from rebot.measure import MULTIVIEW_CAPABILITY
from rebot.teach import SequenceResult

from . import calibration, kinematics, units
from .onnx_policy import validate_policy_dir
from .release_gate import ReleaseGate, ReleaseGateError, compute_policy_bundle_digest_bytes
from .rmlp_export import RmlpExportError, validate_rmlp_against_manifest
from .scenes.client import (
    SCENE_TOOL_MAX_TOTAL_BYTES,
    decode_inline_pack_files,
    encode_sandbox_wire_files,
    validate_scene_tool_pack_files,
)
from .scenes.spec import (
    list_builtin_packs,
    validate_scene_dir,
    validate_tool_dir,
)
from .snapshot import (
    CameraUnavailable,
    SnapshotError,
    SnapshotTimeout,
    VideoGrabber,
    annotated_snapshot,
)

log = logging.getLogger("rebot_mcp")

GRIP_CLOSED_RAD = 0.0  # armd GripperPolicy::rebot_dm closed_rad (cockpit CFG.gripClosed)
GRIP_OPEN_RAD = -5.7  # open_rad (cockpit CFG.gripOpen)
MAX_LINEAR_MPS = 0.15
_SCHEMA_RETRY_COOLDOWN_S = 5.0
MAX_STEP_M = 0.30
MAX_ROT_DEG = 90.0
SIM_FOLLOWERS = frozenset({"mock", "sim"})
ONBOARD_POLICY_MODES = frozenset({"shadow", "live_sim"})
MAX_ONBOARD_POLICY_SECONDS = 300.0

# Tool argument types (module level: annotations are evaluated from module globals).
Speed = Annotated[float | None, Field(gt=0, le=MAX_LINEAR_MPS, description="linear speed, m/s (default 0.05)")]
Vec3 = Annotated[list[float], Field(min_length=3, max_length=3)]


class KeepoutBox(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    min_m: Vec3
    max_m: Vec3


Step = Annotated[float | None, Field(ge=-MAX_STEP_M, le=MAX_STEP_M)]
Rot = Annotated[float | None, Field(ge=-MAX_ROT_DEG, le=MAX_ROT_DEG)]

HINTS = {
    "LEASE_BUSY": "the web cockpit or another client holds control; ask the user to release it, "
    "or call take_control(force=true) after the user confirms",
    "LEASE_LOST": "control was taken by another client",
    "NO_LEASE": "this server does not hold control; call take_control",
    "PREEMPT_COOLDOWN": "armd refuses another takeover this soon; retry after remaining_ms",
    "ESTOP_ACTIVE": "check the scene with the user, then clear_fault and enable",
    "NOT_ARMED": "call enable",
    "WORKSPACE_VIOLATION": "choose a closer or higher target",
    "IK_UNREACHABLE": 'choose a closer or higher target; if the message says try yaw: "outward", '
    "call move_to with yaw_outward=true",
    "IK_BRANCH_FLIP": 'choose a closer or higher target; if the message says try yaw: "outward", '
    'call move_to with yaw_outward=true; if it says try path: "joint", call move_to with path="joint"',
    "MOTION_TIMEOUT": "stop was sent",
    "TRACKING_STALL": "arm may be blocked; check with snapshot",
    "EPOCH_MISMATCH": "the arm was e-stopped or faulted meanwhile; check get_state",
    "BUSY": "another motion tool call is still running",
    "POSE_NOT_FOUND": "call list_poses; teach the pose with save_pose or in the web cockpit",
    "PLACE_TIMEOUT": "the place did not finish; stop was sent; check the scene with snapshot",
    "UNSUPPORTED": "update rebot-armd on the device",
    "COLLISION": "the arm stopped on contact and resumes by itself; check the workspace, call get_state until "
    "collision.active is false, then retry once",
    "COLLISION_HOLD": "the arm is holding after a collision; wait until get_state shows collision.active false, "
    "then retry",
    "OPERATOR_REQUIRED": "this operation requires operator authentication; restart rebot-mcp with --operator-token "
    "(or set REBOT_OPERATOR_TOKEN) after obtaining an operator token, or with --operator-pin / REBOT_OPERATOR_PIN "
    "set (it unlocks on demand); otherwise ask the user to do the step in the web cockpit. Do not ask the user "
    "for the PIN",
    "POLICY_REVISION_MISMATCH": (
        "configuration changed concurrently on armd; re-read the current configuration and retry"
    ),
    "PERSIST_FAILED": "armd failed to persist configuration to disk; check device storage",
    "POLICY_TOO_SLOW": "inference is slower than the requested fps; use a smaller model or a lower fps "
    "(the message gives the highest fps the model holds); a shadow run reports too_slow and policy_stats",
    "SAFETY_PROFILE_INCOMPLETE": (
        "safety profile on armd is incomplete; check robot safety configuration before retrying"
    ),
    "SEQUENCE_NOT_FOUND": "call list_sequences; sequences are created in the web cockpit or with the SDK",
    "SEQUENCE_REF_MISSING": "a step references a pose or episode that no longer exists; "
    "fix the sequence in the cockpit",
    "DATA_STALE": "a pose or episode was taught before the joint zero changed; ask the user to check it in the "
    "cockpit. Pass allow_stale=true only after the user confirmed it",
    "CALIBRATION_CHANGED": "the calibration changed during the run; check get_state and start again",
    "PLAN_STALE": "the workspace or arm state changed during the run; check get_state and start again",
    "IN_USE": "a sequence references it; remove the reference first",
    "RECORDER_BUSY": "another client is recording; ask the user to stop that recording first",
    "RECORDER_NOT_OWNER": "only the client that started the recording can stop it",
    "IMPORT_INVALID": "armd refused the episode; see reason",
    "ARM_MOVING": "measure with the arm at rest; wait until the motion has finished",
    "DETECTION_UNAVAILABLE": "the vision provider did not answer; check the camera and detector, then retry",
    "TOO_FEW_POINTS": "too few points on the object to triangulate; light it evenly, use more views or a larger "
    "baseline_m",
    "TARGET_LOST": "the object left the view; start where the whole object is in view or use a smaller baseline_m",
    "MOTOR_SCAN_ARMED": "park or disable torque before running motor_scan (refused while torqued or moving)",
}

SINGLE_VIEW_NOTE = (
    "single-view depth-model estimate based on this frame's table fit; on the real arm the table residual was "
    "4-19 mm and a toy banana's height read 32-54 mm across views. Verify against an object of known size; "
    "use measure_objects_multiview for accurate sizes"
)

POSE_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

INSTRUCTIONS_BASE = """Controls a reBot B601-DM arm through rebot-armd, plus the wrist/scene camera.
Coordinates: metres in the arm base frame (x forward, y left, z up); poses are of end_link.
Use snapshot / snapshot_annotated / detect / grasp_dry_run to inspect before moving. e_stop always works.
Named poses (list_poses, save_pose, move_to_pose) and place need a recent armd; save_pose changes
the device's saved configuration, so use it only when the user asks.
recover clears only faults armd marks recoverable; a COLLISION fault is never cleared by recover.
The collision guard (collision_guard_status) is off by default and its thresholds are uncalibrated
placeholders.
Virtual sandbox tools (sandbox_catalog, sandbox_status, upload_sandbox_pack, upload_scene_pack,
upload_tool_pack, activate_sandbox) list, upload, and activate simulation scene/tool/policy packs
on armd without moving a physical arm.
Sequences (list_sequences, run_sequence) and episodes (list_episodes) need armd capability 'teach'.
run_sequence moves the arm through every step: check the steps and speeds with list_sequences, keep the
first run of a sequence at speed_scale <= 0.5, and make sure the user is at the arm.
measure_objects is a single-view depth-model estimate (verify it against an object of known size);
measure_objects_multiview moves the arm around the object and triangulates (no depth model): the user
must be at the arm for the first runs.
motor_scan runs a read-only commissioning motor identity scan without torque (refused while torqued or moving)."""


def build_instructions(
    allow_clear_fault: bool,
    allow_preempt: bool,
    allow_safety_config: bool = False,
    *,
    read_only: bool = False,
    sim_only: bool = False,
    allow_real_arm: bool = False,
) -> str:
    if read_only:
        return (
            f"{INSTRUCTIONS_BASE}\n"
            "Safety mode: --read-only is active. Only read-only observation, perception, diagnostics "
            "(including motor_scan), grasp_dry_run, "
            "and e_stop are exposed; this server never acquires a control lease or moves/configures the arm."
        )
    if sim_only:
        mode_line = (
            "Safety mode: --sim-only is active (takes precedence over --allow-real-arm). Motion, torque, "
            "lease acquisition, configuration writes (including save_pose), and sandbox upload/activate are "
            "permitted only when safety_describe.device.follower is 'mock' or 'sim'."
        )
    elif allow_real_arm:
        mode_line = (
            "Safety mode: --allow-real-arm is active. Motion, lease acquisition, and write tools are allowed "
            "on real or unknown followers."
        )
    else:
        mode_line = (
            "Safety mode: default sim-guarded mode (--allow-real-arm not set). Motion, lease acquisition, "
            "and write tools are permitted only when safety_describe.device.follower is 'mock' or 'sim'; "
            "real or unknown followers are restricted to read-only tools and e_stop."
        )
    lease = (
        "Control lease: the web cockpit and this server share one control lease. If a tool returns "
        "LEASE_BUSY, ask the user to release control in the cockpit"
        + (
            ", or call take_control(force=true) only after the user explicitly confirms. Never retry force on your own."
            if allow_preempt
            else ", then call take_control. This server cannot take control from the cockpit."
        )
    )
    fault = (
        "After an E-stop or fault, check the scene with the user before clear_fault and enable."
        if allow_clear_fault
        else "After an E-stop or fault, stop and ask the user to check the arm and clear the fault in the "
        "web cockpit; this server cannot clear faults. Then call enable."
    )
    safety_config = (
        "Safety config: set_keepout and set_collision_guard change the device's saved configuration, so use "
        "them only when the user asks."
        if allow_safety_config
        else "Safety config: keep-out boxes (get_keepout) and collision guard (collision_guard_status) are "
        "read-only on this server and must be changed by the operator in the web cockpit."
    )
    return f"{INSTRUCTIONS_BASE}\n{mode_line}\n{lease}\n{fault}\n{safety_config}"


INSTRUCTIONS = build_instructions(False, False, False)

HUMAN_CLEAR_HINT = (
    "ask the user to check the arm and clear the fault in the web cockpit (this server cannot clear faults), "
    "then call enable"
)
OPERATOR_HINT = HINTS["OPERATOR_REQUIRED"]
HUMAN_RELEASE_HINT = (
    "the web cockpit or another client holds control; ask the user to release it in the cockpit, then call take_control"
)


def apply_policy(fail: ToolFail, allow_clear_fault: bool, allow_preempt: bool) -> ToolFail:
    """Rewrite hints that point at tools this server does not expose."""
    if not allow_clear_fault and fail.code in ("ESTOP_ACTIVE", "FAULT", "FAULT_ACTIVE"):
        fail.hint = HUMAN_CLEAR_HINT
    if not allow_preempt and fail.code == "LEASE_BUSY":
        fail.hint = HUMAN_RELEASE_HINT
    return fail


class ToolFail(Exception):
    """Anticipated tool failure, returned to the agent as ``is_error`` JSON."""

    def __init__(self, code: str, message: str = "", hint: str | None = None, **extra: Any) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.hint = hint if hint is not None else HINTS.get(code)
        self.extra = extra

    def payload(self, safety_state: str | None) -> dict:
        d: dict = {"code": self.code, "message": self.message}
        if self.hint:
            d["hint"] = self.hint
        d["safety_state"] = safety_state
        d.update(self.extra)
        return d


def map_exception(exc: BaseException) -> ToolFail | None:
    """SDK / snapshot exceptions -> ToolFail; None for unexpected errors."""
    if isinstance(exc, ToolFail):
        return exc
    if isinstance(exc, UnsupportedError):
        return ToolFail("UNSUPPORTED", str(exc))
    if isinstance(exc, OperatorRequired):
        return ToolFail("OPERATOR_REQUIRED", exc.message, OPERATOR_HINT)
    if isinstance(exc, ActionFailed):
        hint = None
        if exc.code == "FAULT":
            hint = f"armd fault: {exc.message}; call clear_fault then enable"
        return ToolFail(
            exc.code,
            exc.message,
            hint,
            action_id=exc.status.id if exc.status else None,
            **exc.violation_details(),
        )
    if isinstance(exc, ArmCommandRejected):
        message = str(exc.raw.get("message") or exc.code)
        hint = None
        if exc.code == "FAULT_ACTIVE":
            hint = "the arm is faulted; check get_state.fault_reason, then clear_fault and enable"
        elif exc.code in ("INVALID_PIN", "RATE_LIMITED"):
            hint = f"the operator PIN configured for rebot-mcp was refused; ask the user to check ${PIN_ENV}"
        return ToolFail(exc.code, message, hint, **exc.violation_details())
    if isinstance(exc, MotionTimeout):
        return ToolFail("MOTION_TIMEOUT", str(exc))
    if isinstance(exc, ArmFaultError):
        if exc.status.e_stopped:
            return ToolFail("ESTOP_ACTIVE", str(exc))
        if exc.code == "COLLISION":
            return ToolFail(
                "COLLISION",
                str(exc),
                "repeated collisions latched a fault; "
                "ask the user to check the workspace and clear it in the web cockpit",
            )
        return ToolFail("FAULT", str(exc), f"armd fault: {exc.status.fault_reason}; call clear_fault then enable")
    if isinstance(exc, LeaseError):
        if exc.reason == "controller_busy":
            return ToolFail("LEASE_BUSY", str(exc))
        if exc.reason == "preemption_cooldown":
            return ToolFail("PREEMPT_COOLDOWN", str(exc), remaining_ms=exc.raw.get("remaining_ms"))
        if exc.reason in ("OPERATOR_REQUIRED", "operator_required"):
            return ToolFail("OPERATOR_REQUIRED", str(exc))
        return ToolFail("LEASE_LOST", str(exc))
    if isinstance(exc, ArmConnectionError):  # includes HTTP errors (rebot._http.HttpError)
        return ToolFail("ARMD_UNAVAILABLE", str(exc), "check that armd is reachable")
    if isinstance(exc, SnapshotTimeout):
        return ToolFail("SNAPSHOT_TIMEOUT", str(exc))
    if isinstance(exc, CameraUnavailable):
        return ToolFail("CAMERA_UNAVAILABLE", str(exc))
    if isinstance(exc, SnapshotError):
        return ToolFail("SNAPSHOT_FAILED", str(exc))
    if isinstance(exc, DetectorUnavailable):
        return ToolFail("DETECTOR_UNAVAILABLE", str(exc))
    if isinstance(exc, RebotError):
        return ToolFail(exc.code, exc.message or str(exc))
    if isinstance(exc, ValueError):
        return ToolFail("INVALID_ARGUMENT", str(exc))
    return None


def _r(v: float, nd: int = 4) -> float:
    return round(float(v), nd)


def tcp_dict(
    positions: list[float],
    joint_map: kinematics.JointMap = kinematics.B601DM_JOINT_MAP,
    *,
    tcp_offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> dict | None:
    """Host FK of TCP (``kinematics.tcp_pose_from_joints``): xyz m, rpy deg, quat [w, x, y, z]."""
    if len(positions) < 6:
        return None
    T = kinematics.tcp_pose_from_joints(positions, joint_map=joint_map, tcp_offset=tcp_offset)
    x, y, z, w = Rotation.from_matrix(T.rotation).as_quat()
    return {
        "xyz_m": [_r(v) for v in T.translation],
        "rpy_deg": [_r(v, 2) for v in T.to_euler_deg()],
        "quat": [_r(w, 5), _r(x, 5), _r(y, 5), _r(z, 5)],
    }


def gripper_fraction(
    rad: float,
    closed_rad: float = GRIP_CLOSED_RAD,
    open_rad: float = GRIP_OPEN_RAD,
) -> float:
    span = open_rad - closed_rad
    if abs(span) < 1e-6:
        return 0.0
    return max(0.0, min(1.0, (rad - closed_rad) / span))


def _tcp_rpy_rad(obs_tcp: Any) -> list[float] | None:
    """Extract TCP orientation as [roll, pitch, yaw] in radians from obs_tcp.

    Tries rpy_rad first; if missing or < 3 items, tries quat_wxyz ([w, x, y, z]).
    """
    if obs_tcp is None:
        return None
    rpy_rad = obs_tcp.get("rpy_rad") if hasattr(obs_tcp, "get") else getattr(obs_tcp, "rpy_rad", None)
    if rpy_rad is not None and len(rpy_rad) >= 3 and all(math.isfinite(x) for x in rpy_rad[:3]):
        return [float(x) for x in rpy_rad[:3]]
    quat = (
        obs_tcp.get("quat_wxyz") if hasattr(obs_tcp, "get") else getattr(obs_tcp, "quat_wxyz", None)
    ) or (
        obs_tcp.get("quat") if hasattr(obs_tcp, "get") else getattr(obs_tcp, "quat", None)
    )
    if quat is not None and len(quat) == 4 and all(math.isfinite(x) for x in quat):
        norm_sq = sum(float(x) * float(x) for x in quat)
        if norm_sq > 1e-9:
            q = [float(x) for x in quat]
            # Rotation.from_quat expects [x, y, z, w]; quat_wxyz is [w, x, y, z]
            euler = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_euler("xyz")
            return [float(v) for v in euler]
    return None


def _normalize_follower(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    val = raw.strip()
    return val if val else None


def _is_sim_follower(follower: str | None) -> bool:
    return follower is not None and follower.lower() in SIM_FOLLOWERS


class Controller:
    """Lease and SDK state behind the MCP tools (synchronous; tools call it from worker threads)."""

    def __init__(
        self,
        client: ArmdClient,
        grabber: VideoGrabber,
        detector: DetectionClient,
        client_id: str = "rebot-mcp",
        auto_lease: bool = True,
        sandbox_pack_roots: tuple[Path | str, ...] = (),
        allow_safety_config: bool = False,
        operator_token: str | None = None,
        read_only: bool = False,
        sim_only: bool = False,
        allow_real_arm: bool = False,
    ) -> None:
        self.client = client
        if operator_token is not None:
            self.client.operator_token = operator_token or None
        self.grabber = grabber
        self.detector = detector
        self.client_id = client_id
        self.read_only = bool(read_only)
        self.sim_only = bool(sim_only)
        self.allow_real_arm = bool(allow_real_arm)
        self.auto_lease = bool(auto_lease) and not self.read_only
        self.allow_safety_config = bool(allow_safety_config) and not self.read_only
        self._sandbox_pack_roots: tuple[Path, ...] = tuple(
            Path(r).expanduser().resolve() for r in sandbox_pack_roots if str(r).strip()
        )
        self.session: ArmSession | None = None
        self.released = False  # release_control was called: no automatic re-acquire
        self._lock = threading.RLock()
        self._joint_map: kinematics.JointMap | None = None
        self._schema: ObservationSchema | None = None
        self._schema_is_fallback: bool = False
        self._last_schema_attempt: float | None = None
        self._cached_fallback_schema: ObservationSchema | None = None
        self._last_device_key: tuple[Any, ...] | None = None
        self._describe_joint_map_sig: Any = None
        self._identity_verified: bool = False
        self._last_policy_handle: Any = None  # PolicyHandle of the last run_onboard_policy (warm-up telemetry)

    @property
    def safety_mode(self) -> str:
        """Effective safety mode following precedence: read_only > sim_only > allow_real_arm."""
        if self.read_only:
            return "read_only"
        if self.sim_only:
            return "sim_only"
        if self.allow_real_arm:
            return "allow_real_arm"
        return "sim_default"

    def _requires_sim_follower(self) -> bool:
        return (not self.read_only) and (self.sim_only or not self.allow_real_arm)

    def _invalidate_device_caches(self) -> None:
        self._schema = None
        self._schema_is_fallback = False
        self._last_schema_attempt = None
        self._cached_fallback_schema = None
        self._joint_map = None

    def _reset_device_identity(self, *, clear_device_key: bool = True) -> None:
        self._identity_verified = False
        if clear_device_key:
            self._last_device_key = None
        self._describe_joint_map_sig = None
        self._invalidate_device_caches()

    @staticmethod
    def _consensus_or_invalid(vals: list[Any]) -> Any:
        if not vals:
            return None
        if any(val == ("invalid",) for val in vals) or len(set(vals)) > 1:
            return ("invalid",)
        return vals[0]

    @staticmethod
    def _exact_nonempty_str(raw: Any) -> Any:
        if not isinstance(raw, str) or not raw or raw != raw.strip():
            return ("invalid",)
        return raw

    @staticmethod
    def _extract_describe_tool_signature(describe: dict, dev: dict) -> tuple[Any, Any]:
        ids: list[Any] = []
        digests: list[Any] = []

        for container in (describe, dev):
            if "active_tool" not in container:
                continue
            active = container["active_tool"]
            if not isinstance(active, dict) or not active or ("id" not in active and "config_digest" not in active):
                return ("invalid",), ("invalid",)
            if "id" in active:
                ids.append(Controller._exact_nonempty_str(active["id"]))
            if "config_digest" in active:
                digests.append(Controller._exact_nonempty_str(active["config_digest"]))

        for container in (dev, describe):
            if "tool_id" in container:
                ids.append(Controller._exact_nonempty_str(container["tool_id"]))
            if "tool_config_digest" in container:
                digests.append(Controller._exact_nonempty_str(container["tool_config_digest"]))

        return Controller._consensus_or_invalid(ids), Controller._consensus_or_invalid(digests)

    @staticmethod
    def _joint_map_signature(schema_or_map: Any) -> tuple[tuple[float, float], ...] | None:
        if isinstance(schema_or_map, kinematics.JointMap):
            return schema_or_map._all_slots or tuple(zip(schema_or_map.sign, schema_or_map.offset_rad))
        jm = kinematics.JointMap.from_schema(schema_or_map)
        if jm is None:
            return None
        return jm._all_slots or tuple(zip(jm.sign, jm.offset_rad))

    def _record_device_signature(
        self,
        follower: str | None,
        describe_profile_id: str | None,
        dof: Any,
        tool_id: str | None = None,
        tool_config_digest: str | None = None,
        joint_map_sig: Any = None,
    ) -> None:
        sig = (follower, describe_profile_id, dof, tool_id, tool_config_digest, joint_map_sig)
        if self._last_device_key is not None and self._last_device_key != sig:
            self._invalidate_device_caches()
        elif self._schema is not None and not self._schema_is_fallback:
            if (
                describe_profile_id is not None
                and self._schema.profile_id is not None
                and self._schema.profile_id != describe_profile_id
            ):
                self._invalidate_device_caches()
            elif tool_id is not None or tool_config_digest is not None:
                sch_tool = getattr(self._schema, "active_tool", None)
                sch_tool_id = getattr(sch_tool, "id", None) if sch_tool is not None else None
                sch_tool_digest = getattr(sch_tool, "config_digest", None) if sch_tool is not None else None
                if (tool_id is not None and sch_tool_id != tool_id) or (
                    tool_config_digest is not None and sch_tool_digest != tool_config_digest
                ):
                    self._invalidate_device_caches()
            elif joint_map_sig is not None and self._joint_map_signature(self._schema) != joint_map_sig:
                self._invalidate_device_caches()
        self._last_device_key = sig

    def _probe_follower(self) -> tuple[str | None, str | None, dict | None]:
        """Fetch safety_describe fresh and return (follower, reason_if_unknown, raw_describe)."""
        try:
            describe = self.client.get_safety_describe()
        except (RebotError, OSError, ValueError, RuntimeError) as exc:
            self._reset_device_identity()
            return None, str(exc), None
        if not isinstance(describe, dict):
            self._reset_device_identity()
            return None, "safety_describe returned non-object payload", None
        dev = describe.get("device")
        if not isinstance(dev, dict):
            self._reset_device_identity()
            return None, "safety_describe.device is missing", describe
        follower = _normalize_follower(dev.get("follower"))
        describe_profile_id: Any = (
            (_normalize_follower(dev.get("profile_id")) or ("invalid",)) if "profile_id" in dev else None
        )
        raw_dof = dev.get("dof")
        dof: Any = (
            (raw_dof if isinstance(raw_dof, int) and not isinstance(raw_dof, bool) else ("invalid",))
            if "dof" in dev
            else None
        )
        tool_id, tool_config_digest = self._extract_describe_tool_signature(describe, dev)
        jm_sigs: list[Any] = []
        for container in (dev, describe):
            if "model_joint_map" not in container:
                continue
            raw_jm = container["model_joint_map"]
            sig_item: Any = (
                self._joint_map_signature({"model_joint_map": raw_jm}) if raw_jm is not None else None
            ) or ("invalid",)
            jm_sigs.append(sig_item)
        describe_jm_sig = self._consensus_or_invalid(jm_sigs)
        self._describe_joint_map_sig = describe_jm_sig
        self._record_device_signature(
            follower,
            describe_profile_id,
            dof,
            tool_id,
            tool_config_digest,
            describe_jm_sig,
        )
        if follower is None:
            self._reset_device_identity(clear_device_key=False)
            return None, "safety_describe.device.follower is missing", describe
        self._identity_verified = True
        return follower, None, describe

    def _control_still_allowed(self) -> bool:
        """Re-check whether this server is currently allowed to send control/stop/unload commands."""
        if self.read_only:
            return False
        if not self._requires_sim_follower():
            return True
        follower, _, _ = self._probe_follower()
        return _is_sim_follower(follower)

    def _require_control_allowed(self, action_name: str) -> None:
        """Enforce read_only > sim_only > allow_real_arm before any lease, motion, or write call."""
        if self.read_only:
            raise ToolFail(
                "PERMISSION_DENIED",
                f"{action_name} is disabled in --read-only mode",
                hint="restart rebot-mcp without --read-only to enable control or write tools",
            )
        if not self._requires_sim_follower():
            return
        follower, reason, _ = self._probe_follower()
        if _is_sim_follower(follower):
            return
        with self._lock:
            if self.session is not None:
                self._close_session_silent()
        who = follower or "unknown"
        detail = f" ({reason})" if reason and follower is None else ""
        if self.sim_only:
            raise ToolFail(
                "PERMISSION_DENIED",
                f"{action_name} blocked by --sim-only: armd follower is {who}{detail} (expected 'mock' or 'sim')",
                hint="connect to a mock/sim armd or restart rebot-mcp without --sim-only",
            )
        raise ToolFail(
            "PERMISSION_DENIED",
            f"{action_name} blocked: armd follower is {who}{detail} (not 'mock' or 'sim')",
            hint="restart rebot-mcp with --allow-real-arm after verifying the arm and workspace",
        )

    def _environment_info(self) -> dict[str, Any]:
        """Collect lease-free environment metadata for get_state."""
        follower, _, describe = self._probe_follower()
        sandbox_mode: str | None = None
        try:
            sb = self.client.get_sandbox_state()
            if isinstance(sb, dict) and isinstance(sb.get("mode"), str):
                sandbox_mode = sb["mode"].strip() or None
        except (RebotError, OSError, ValueError):
            sandbox_mode = None

        profile_id: str | None = None
        if isinstance(describe, dict):
            dev = describe.get("device")
            if isinstance(dev, dict):
                profile_id = _normalize_follower(dev.get("profile_id"))
        if profile_id is None and self._identity_verified:
            try:
                sch = self.schema()
                profile_id = _normalize_follower(getattr(sch, "profile_id", None))
            except Exception:
                profile_id = None

        return {
            "follower": follower,
            "is_sim": _is_sim_follower(follower),
            "sandbox_mode": sandbox_mode,
            "profile_id": profile_id,
        }

    def _build_fallback_schema(self) -> ObservationSchema:
        obs = self.observation()
        dof = len(obs.positions) if obs and hasattr(obs, "positions") and obs.positions else 7
        return ObservationSchema(
            dof=dof,
            joint_names=[],
            limits=[],
            fields=[],
            capabilities={},
            arm_dof=6 if dof == 7 else None,
            gripper_joint=6 if dof == 7 else None,
            orientation_dof=3 if dof == 7 else None,
        )

    def schema(self) -> ObservationSchema:
        if self._schema is None:
            now = time.monotonic()
            if self._last_schema_attempt is not None and now - self._last_schema_attempt < _SCHEMA_RETRY_COOLDOWN_S:
                if self._cached_fallback_schema is not None:
                    return self._cached_fallback_schema
                self._cached_fallback_schema = self._build_fallback_schema()
                self._schema_is_fallback = True
                return self._cached_fallback_schema
            try:
                self._schema = self.client.get_schema()
                self._last_schema_attempt = None
                self._cached_fallback_schema = None
                self._schema_is_fallback = False
            except Exception as exc:
                self._last_schema_attempt = time.monotonic()
                log.warning("observation schema unavailable: %s", exc)
                self._cached_fallback_schema = self._build_fallback_schema()
                self._schema_is_fallback = True
                return self._cached_fallback_schema
        return self._schema

    def gripper_joint(self) -> int | None:
        try:
            return self.schema().gripper_joint
        except Exception:
            obs = self.observation()
            return 6 if obs and len(obs.positions) == 7 else None

    def gripper_bounds(self) -> tuple[float, float]:
        sch = None
        try:
            sch = self.schema()
        except Exception:
            pass
        if sch is not None:
            gj = getattr(sch, "gripper_joint", None)
            if gj is None:
                gj = self.gripper_joint()
            return units.resolve_schema_gripper_bounds(
                getattr(sch, "gripper_policy", None),
                getattr(sch, "limits", None),
                gj,
            )
        return GRIP_CLOSED_RAD, GRIP_OPEN_RAD

    def _refresh_schema_for_fk(self) -> ObservationSchema | None:
        """Fetch a fresh observation schema for host FK, respecting failure cooldown."""
        if self._schema is None and self._last_schema_attempt is not None:
            if time.monotonic() - self._last_schema_attempt < _SCHEMA_RETRY_COOLDOWN_S:
                return None
        try:
            sch = self.client.get_schema()
        except Exception as exc:
            self._invalidate_device_caches()
            self._last_schema_attempt = time.monotonic()
            self._schema_is_fallback = True
            log.warning("observation schema unavailable for host FK: %s", exc)
            return None
        if not isinstance(sch, ObservationSchema):
            self._invalidate_device_caches()
            self._last_schema_attempt = time.monotonic()
            self._schema_is_fallback = True
            return None
        jm_sig = self._joint_map_signature(sch)
        if self._describe_joint_map_sig is not None and jm_sig != self._describe_joint_map_sig:
            log.warning("model_joint_map conflict between safety_describe and observation/schema; refusing host FK")
            self._invalidate_device_caches()
            return None
        if self._schema is not None and not self._schema_is_fallback:
            if self._joint_map_signature(self._schema) != jm_sig:
                self._invalidate_device_caches()
        self._schema = sch
        self._schema_is_fallback = False
        self._last_schema_attempt = None
        self._cached_fallback_schema = None
        self._joint_map = kinematics.JointMap.from_schema(sch)
        return sch

    def _host_fk_tcp(self, positions: Sequence[float], *, probe: bool = True) -> dict | None:
        """Synthesize active-tool TCP pose via host FK only when robot, tool, and joint map are verified."""
        if probe:
            self._probe_follower()
        if not self._identity_verified or self._last_device_key is None:
            return None
        sch = self._refresh_schema_for_fk()
        if sch is None or self._schema_is_fallback or getattr(sch, "arm_dof", None) != 6:
            return None
        desc_follower, desc_profile, desc_dof, desc_tool_id, desc_tool_digest, desc_jm_sig = self._last_device_key
        if any(val == ("invalid",) for val in (desc_profile, desc_dof, desc_tool_id, desc_tool_digest, desc_jm_sig)):
            return None
        if desc_follower is not None and desc_follower.lower().replace("_", "-") in (
            "so-arm101",
            "so101",
            "so-arm100",
            "so100",
        ):
            return None
        if desc_dof is not None and getattr(sch, "dof", None) != desc_dof:
            return None
        if desc_profile is not None and sch.profile_id != desc_profile:
            return None
        try:
            calibration.check_b601_compatibility(sch, require_profile=True, require_dof=True)
            if desc_profile is not None:
                calibration.check_b601_compatibility({"profile_id": desc_profile}, require_profile=True)
        except ValueError:
            return None
        sch_dof = getattr(sch, "dof", None)
        if desc_follower is not None:
            sch_profile_norm = str(sch.profile_id).strip().lower().replace("_", "-")
            follower_norm = desc_follower.lower().replace("_", "-")
            for family in (calibration.B601_RS_PROFILES, calibration.B601_DM_PROFILES):
                if follower_norm in family and sch_profile_norm not in family:
                    return None
        active_tool = getattr(sch, "active_tool", None)
        if active_tool is None:
            return None
        if desc_tool_id is not None and active_tool.id != desc_tool_id:
            return None
        if desc_tool_digest is not None and active_tool.config_digest != desc_tool_digest:
            return None
        tcp_offset = getattr(active_tool, "tcp_offset_m", None)
        if not isinstance(tcp_offset, (tuple, list)):
            return None
        try:
            validated_tcp = kinematics.validate_tcp_offset(tcp_offset)
        except ValueError:
            return None
        if len(positions) != sch_dof:
            return None
        jm = self.joint_map()
        if jm is None:
            return None
        return tcp_dict(list(positions), jm, tcp_offset=validated_tcp)

    def format_tcp(self, obs_tcp: Any, positions: list[float], *, probe: bool = True) -> dict | None:
        if obs_tcp is not None:
            raw_xyz = obs_tcp.get("xyz_m") if hasattr(obs_tcp, "get") else getattr(obs_tcp, "xyz_m", [])
            xyz = [_r(v) for v in raw_xyz or []]
            rpy_rad = _tcp_rpy_rad(obs_tcp)
            quat = (
                obs_tcp.get("quat_wxyz") if hasattr(obs_tcp, "get") else getattr(obs_tcp, "quat_wxyz", None)
            ) or (
                obs_tcp.get("quat") if hasattr(obs_tcp, "get") else getattr(obs_tcp, "quat", None)
            )
            rpy_deg = [_r(math.degrees(v), 2) for v in rpy_rad] if rpy_rad is not None else None
            return {
                "xyz_m": xyz,
                "rpy_deg": rpy_deg,
                "quat": [_r(v, 5) for v in quat] if quat is not None else None,
            }
        return self._host_fk_tcp(positions, probe=probe)

    def joint_map(self) -> kinematics.JointMap | None:
        """armd's motor -> URDF map (schema ``model_joint_map``), or ``None`` when unverified."""
        if self._joint_map is None:
            if self._schema is not None and not self._schema_is_fallback:
                candidate = self._schema
            else:
                try:
                    candidate = self.client.get_schema()
                except Exception as exc:
                    log.warning("observation schema unavailable, host joint_map unknown: %s", exc)
                    return None
            if self._describe_joint_map_sig is not None:
                if self._joint_map_signature(candidate) != self._describe_joint_map_sig:
                    return None
            self._joint_map = kinematics.JointMap.from_schema(candidate)
        return self._joint_map

    # ---- lease ---------------------------------------------------------------

    def start(self) -> None:
        if self.read_only:
            log.info("read-only mode enabled; skipping control lease")
            return
        if not self.auto_lease:
            log.info("auto lease disabled; call take_control to acquire")
            return
        try:
            self.acquire(force=False)
            log.info("control lease acquired")
        except ToolFail as exc:
            log.warning("starting without the control lease: %s %s", exc.code, exc.message)

    def acquire(self, force: bool) -> dict:
        with self._lock:
            self._require_control_allowed("take_control")
            s = self.session
            if s is not None and s.has_lease and not s.closed_reason:
                return self.lease_info()
            if s is not None:
                self._close_session(None)
            new = self.client.session(client_id=self.client_id, force=force, safe_exit="error")
            try:
                new.open()
            except (LeaseError, ArmConnectionError) as exc:
                raise map_exception(exc) from exc
            self.session = new
            self.released = False
            return self.lease_info()

    def release(self) -> dict:
        with self._lock:
            self._require_control_allowed("release_control")
            self._close_session(None)
            self.released = True
        return {"released": True}

    def _close_session(self, exc_info: tuple | None) -> None:
        s, self.session = self.session, None
        if s is None:
            return
        try:
            if exc_info is not None:
                s.__exit__(*exc_info)  # safe_exit="error": unload on an exception
            else:
                s.close()
        except Exception as err:  # pragma: no cover - best effort on shutdown
            log.warning("closing session: %s", err)

    def _close_session_silent(self, target: ArmSession | None = None) -> None:
        """Close local WS/threads without sending safe_exit/unload/release commands."""
        if target is None:
            s, self.session = self.session, None
        else:
            s = target
            if self.session is target:
                self.session = None
        if s is None:
            return
        try:
            shutdown_fn = getattr(s, "_shutdown", None)
            if callable(shutdown_fn):
                shutdown_fn()
            else:
                close_fn = getattr(s, "close", None)
                if callable(close_fn):
                    try:
                        close_fn(release=False)
                    except TypeError:
                        close_fn()
        except Exception as err:  # pragma: no cover - best effort on silent shutdown
            log.warning("closing session silently: %s", err)

    def shutdown(self, exc: BaseException | None = None) -> None:
        with self._lock:
            if self.session is None:
                return
            if self._control_still_allowed():
                self._close_session((type(exc), exc, exc.__traceback__) if exc is not None else None)
            else:
                log.warning("skipping safe_exit/release during shutdown: follower check refused control")
                self._close_session_silent()

    def lease_info(self) -> dict:
        s = self.session
        held = s is not None and s.has_lease and not s.closed_reason
        if held:
            status = "held"
        elif s is not None and s.lease_lost is not None:
            status = "lost"
        elif self.released:
            status = "released"
        else:
            status = "not_held"
        return {"held": held, "generation": s.generation if held else None, "status": status}

    def actuator(self) -> ArmSession:
        """The lease-holding session, or ToolFail(LEASE_BUSY | LEASE_LOST | NO_LEASE)."""
        with self._lock:
            self._require_control_allowed("actuator")
            s = self.session
            if s is not None and s.has_lease and not s.closed_reason:
                return s
            if s is not None and s.lease_lost is not None:
                raise ToolFail("LEASE_LOST", f"control lease lost ({s.lease_lost.get('reason', 'lost')})")
            if self.auto_lease and not self.released:
                self.acquire(force=False)  # non-force only; raises LEASE_BUSY if someone holds it
                return self.session  # type: ignore[return-value]
            raise ToolFail("NO_LEASE", "this server does not hold the control lease")

    def observation(self) -> ArmStatus:
        s = self.session
        if s is not None and not s.closed_reason:
            obs = s.latest_observation()
            if obs is not None:
                return obs
        return self.client.get_observation()

    def cached_safety_state(self) -> str | None:
        s = self.session
        if s is None:
            return None
        try:
            obs = s.latest_observation()
        except ArmConnectionError:
            return None
        return obs.safety_state if obs is not None else None

    def safety_state(self) -> str | None:
        try:
            cached = self.cached_safety_state()
            return cached if cached is not None else self.client.get_observation().safety_state
        except Exception:
            return None

    # ---- tools ---------------------------------------------------------------

    def get_state(self) -> dict:
        obs = self.observation()
        # Probe current device/tool identity before synthesizing TCP or reading cached bounds.
        environment = self._environment_info()
        if obs.gripper is not None:
            gripper = {
                "joint": obs.gripper.joint,
                "rad": _r(obs.gripper.rad),
                "fraction": _r(obs.gripper.fraction, 3),
                "opening_m": _r(obs.gripper.opening_m, 4) if obs.gripper.opening_m is not None else None,
                "stalled": obs.gripper.stalled,
            }
        else:
            gj = self.gripper_joint()
            if gj is not None and len(obs.positions) > gj:
                grip = obs.positions[gj]
                closed_rad, open_rad = self.gripper_bounds()
                gripper = {"rad": _r(grip), "fraction": _r(gripper_fraction(grip, closed_rad, open_rad), 3)}
            else:
                gripper = None
        return {
            "safety_state": obs.safety_state,
            "fault_reason": obs.fault_reason,
            "is_torqued": obs.is_torqued,
            "lease": self.lease_info(),
            "joints": {
                "positions": [_r(v) for v in obs.positions],
                "commanded": [_r(v) for v in obs.commanded_positions],
                "velocities": [_r(v) for v in obs.velocities],
                "torques": [_r(v) for v in obs.torques],
                "temperatures": [_r(v, 1) for v in obs.temperatures],
            },
            "fault": obs.fault,
            "tcp": self.format_tcp(obs.tcp, obs.positions, probe=False),  # active-tool TCP pose
            "gripper": gripper,
            "action": obs.action.to_dict() if obs.action else None,
            "feedback_valid": obs.feedback_valid,
            "epoch_id": obs.epoch_id,
            "collision": obs.collision,
            "environment": environment,
        }

    def _action_dict(self, res: ActionResult) -> dict:
        a = res.action
        return {
            "action_id": a.id if a else None,
            "kind": a.kind if a else None,
            "state": a.state if a else "done",
            "settled": a.settled if a else None,
            "tcp_after": self.format_tcp(res.status.tcp, res.status.positions),
            "duration_s": _r(res.duration_s, 3),
            "safety_state": res.status.safety_state,
            "is_torqued": res.status.is_torqued,
        }

    def move_to(
        self,
        x: float,
        y: float,
        z: float,
        roll_deg: float | None,
        pitch_deg: float | None,
        yaw_deg: float | None,
        quat: list[float] | None,
        speed_mps: float | None,
        timeout_s: float | None,
        yaw_outward: bool | None = None,
        path: str | None = None,
        speed_scale: float | None = None,
    ) -> dict:
        s = self.actuator()
        rpy = None
        if quat is not None and any(v is not None for v in (roll_deg, pitch_deg, yaw_deg)):
            raise ToolFail("INVALID_ARGUMENT", "give roll/pitch/yaw or quat, not both")
        if yaw_outward and yaw_deg is not None:
            raise ToolFail("INVALID_ARGUMENT", "give yaw_deg or yaw_outward, not both")
        if path == "joint" and speed_mps is not None:
            raise ToolFail("INVALID_ARGUMENT", 'path="joint" takes speed_scale (0.1..1.0), not speed_mps')
        if speed_scale is not None and path != "joint":
            raise ToolFail("INVALID_ARGUMENT", 'speed_scale applies to path="joint" only')
        sch = self.schema()
        if yaw_outward and (sch.capabilities or {}).get("yaw_outward") is not True:
            raise ToolFail(
                "UNSUPPORTED", "armd does not advertise the yaw_outward capability; update rebot-armd on the device"
            )
        if path == "joint" and (sch.capabilities or {}).get("move_path_joint") is not True:
            raise ToolFail(
                "UNSUPPORTED", "armd does not advertise the move_path_joint capability; update rebot-armd on the device"
            )
        orient_dof = (
            sch.orientation_dof
            if sch.orientation_dof is not None
            else (2 if sch.arm_dof == 5 else (3 if sch.arm_dof == 6 else None))
        )
        auto_yaw = None

        if quat is not None:
            rpy = None
        elif roll_deg is None and pitch_deg is None and yaw_deg is None:
            caps = sch.capabilities or {}
            if orient_dof == 2 and caps.get("auto_yaw") is True:
                obs = s.latest_observation()
                cur_rpy: list[float] | None = None
                if obs is not None and getattr(obs, "tcp", None) is not None:
                    cur_rpy = _tcp_rpy_rad(obs.tcp)
                if cur_rpy is None:
                    raise ToolFail(
                        "INVALID_ARGUMENT",
                        "current TCP orientation unavailable to fill omitted orientation angles",
                    )
                rpy = [cur_rpy[0], cur_rpy[1], 0.0]
                auto_yaw = True
            else:
                rpy = None
        else:
            if orient_dof is None:
                raise ToolFail("CONNECTION", "observation schema unavailable; cannot determine arm orientation DOF")
            obs = s.latest_observation()
            cur_rpy: list[float] | None = None
            if obs is not None and getattr(obs, "tcp", None) is not None:
                cur_rpy = _tcp_rpy_rad(obs.tcp)
            if cur_rpy is None and obs is not None:
                fk = self._host_fk_tcp(obs.commanded_positions or obs.positions, probe=True)
                if fk and fk.get("rpy_deg"):
                    cur_rpy = [math.radians(v) for v in fk["rpy_deg"]]

            if orient_dof == 2:
                # 2-DOF orientation arm: pitch/roll controllable, yaw is coupled
                if yaw_deg is None:
                    caps = sch.capabilities or {}
                    if caps.get("auto_yaw") is not True:
                        raise ToolFail("UNSUPPORTED", "armd does not advertise auto_yaw capability")
                    if roll_deg is None or pitch_deg is None:
                        if cur_rpy is None:
                            raise ToolFail(
                                "INVALID_ARGUMENT",
                                "current TCP orientation unavailable to fill omitted orientation angles",
                            )
                        roll = roll_deg if roll_deg is not None else math.degrees(cur_rpy[0])
                        pitch = pitch_deg if pitch_deg is not None else math.degrees(cur_rpy[1])
                    else:
                        roll = roll_deg
                        pitch = pitch_deg
                    rpy = [math.radians(roll), math.radians(pitch), 0.0]
                    auto_yaw = True
                else:
                    if roll_deg is None or pitch_deg is None:
                        if cur_rpy is None:
                            raise ToolFail(
                                "INVALID_ARGUMENT",
                                "current TCP orientation unavailable to fill omitted orientation angles",
                            )
                        roll = roll_deg if roll_deg is not None else math.degrees(cur_rpy[0])
                        pitch = pitch_deg if pitch_deg is not None else math.degrees(cur_rpy[1])
                    else:
                        roll = roll_deg
                        pitch = pitch_deg
                    rpy = [math.radians(roll), math.radians(pitch), math.radians(yaw_deg)]
                    auto_yaw = None
            else:
                if any(v is None for v in (roll_deg, pitch_deg, yaw_deg)):
                    if cur_rpy is None:
                        raise ToolFail(
                            "INVALID_ARGUMENT",
                            "current TCP orientation unavailable to fill omitted orientation angles",
                        )
                    roll = roll_deg if roll_deg is not None else math.degrees(cur_rpy[0])
                    pitch = pitch_deg if pitch_deg is not None else math.degrees(cur_rpy[1])
                    yaw = yaw_deg if yaw_deg is not None else math.degrees(cur_rpy[2])
                else:
                    roll = roll_deg
                    pitch = pitch_deg
                    yaw = yaw_deg
                rpy = [math.radians(roll), math.radians(pitch), math.radians(yaw)]
                auto_yaw = None
        move_kwargs = {}
        if auto_yaw is not None:
            move_kwargs["auto_yaw"] = auto_yaw
        if yaw_outward:
            move_kwargs["yaw"] = "outward"
        if path is not None:
            move_kwargs["path"] = path
        if speed_scale is not None:
            move_kwargs["speed_scale"] = speed_scale
        res = s.move_pose([x, y, z], rpy=rpy, quat=quat, linear_speed=speed_mps, timeout=timeout_s, **move_kwargs)
        return self._action_dict(res)

    def move_relative(self, frame: str, d: list[float], rot_deg: dict, level: bool | None, speed_mps) -> dict:
        s = self.actuator()
        rad = {k: math.radians(v) for k, v in rot_deg.items() if v is not None}
        res = s.move_relative(frame, d, level=level, linear_speed=speed_mps, **rad)
        return self._action_dict(res)

    def gripper(self, command: str, fraction: float | None, grasp: bool | None) -> dict:
        self._require_control_allowed("gripper")
        gj = self.gripper_joint()
        if gj is None:
            raise ToolFail("UNSUPPORTED", "This arm model does not have a gripper")
        s = self.actuator()
        res = s.gripper(command, fraction=fraction, grasp=grasp)
        obs, a = res.status, res.action
        if obs.gripper is not None:
            grip = obs.gripper.rad
            frac = obs.gripper.fraction
        else:
            grip = obs.positions[gj] if len(obs.positions) > gj else 0.0
            closed_rad, open_rad = self.gripper_bounds()
            frac = gripper_fraction(grip, closed_rad, open_rad)
        torque = _r(obs.torques[gj], 3) if len(obs.torques) > gj else None
        return {
            "state": a.state if a else "done",
            "holding": a.holding if a else None,
            "gap_rad": a.gripper_gap_rad if a else None,
            "torque_nm": torque,
            "fraction": _r(frac, 3),
        }

    def home(self) -> dict:
        return self._action_dict(self.actuator().home_action())

    def park(self) -> dict:
        return self._action_dict(self.actuator().park_action())

    def stop(self) -> dict:
        s = self.actuator()
        s.stop()
        return {"state": s.wait_for_observation(timeout=1.0).safety_state}

    def stop_quiet(self) -> None:
        if self.read_only:
            return
        s = self.session
        if s is not None and getattr(s, "has_lease", False):
            if not self._control_still_allowed():
                log.warning("skipping stop after cancellation: follower check refused control")
                with self._lock:
                    self._close_session_silent(s)
                return
            try:
                s.stop()
            except Exception as exc:
                log.warning("stop after cancellation failed: %s", exc)

    def e_stop(self) -> dict:
        s = self.session
        res = s.e_stop() if s is not None and not s.closed_reason else self.client.e_stop()
        return {"safety_state": res.get("safety_state"), "epoch_id": res.get("epoch_id")}

    def enable(self) -> dict:
        self._require_control_allowed("enable")
        obs = self.observation()
        if obs.e_stopped:
            raise ToolFail("ESTOP_ACTIVE", "E-stop is latched")
        if obs.faulted:
            raise ToolFail(
                "FAULT_ACTIVE", f"arm is faulted ({obs.fault_reason})", "call clear_fault, then enable again"
            )
        s = self.actuator()
        ack = s.torque(True)
        return {"safety_state": ack.get("safety_state"), "is_torqued": ack.get("is_torqued")}

    def clear_fault(self) -> dict:
        ack = self.actuator().clear_fault()
        return {"safety_state": ack.get("safety_state"), "epoch_id": ack.get("epoch_id")}

    # ---- poses, place, keep-out, recovery (armd capabilities version 6) -------

    def list_poses(self) -> dict:
        poses = self.client.get_poses()
        return {
            "count": len(poses),
            "poses": [
                {"name": p["name"], "positions": [_r(v) for v in p["positions"]], "tcp": p.get("tcp")} for p in poses
            ],
        }

    def save_pose(self, name: str) -> dict:
        self._require_control_allowed("save_pose")
        if not POSE_NAME.match(name):
            raise ToolFail("INVALID_ARGUMENT", "name must be 1-64 characters: letters, digits, _ and -")
        self.actuator().save_pose(name)
        return {"saved": name, "positions": [_r(v) for v in self.observation().positions]}

    def move_to_pose(self, name: str, speed_scale: float) -> dict:
        return self._action_dict(self.actuator().move_to_pose(name, speed_scale=speed_scale))

    def place(
        self,
        pose: str | None,
        x: float | None,
        y: float | None,
        z: float | None,
        rpy_deg: list[float] | None,
        approach_height_m: float,
        release: bool,
        retreat: bool,
        speed_scale: float,
        timeout_s: float | None,
    ) -> dict:
        self._require_control_allowed("place")
        xyz = [x, y, z]
        if pose is not None and any(v is not None for v in xyz):
            raise ToolFail("INVALID_ARGUMENT", "give pose or x, y, z, not both")
        if pose is None and any(v is None for v in xyz):
            raise ToolFail("INVALID_ARGUMENT", "give a pose name, or all of x, y, z")
        s = self.actuator()
        res = s.place(
            pose=pose,
            position=None if pose is not None else xyz,
            rpy=None if rpy_deg is None else [math.radians(v) for v in rpy_deg],
            approach_height_m=approach_height_m,
            release=release,
            retreat=retreat,
            speed_scale=speed_scale,
            timeout=timeout_s,
        )
        return self._action_dict(res)

    # ---- teach v1 (capability teach) -----------------------------------------

    def list_sequences(self) -> dict:
        seqs = self.client.get_sequences()
        out = []
        for sq in seqs:
            steps = sq.get("steps") or []
            speeds = [float(st["speed_scale"]) for st in steps if st.get("type") == "pose" and "speed_scale" in st]
            out.append(
                {
                    "id": sq.get("id"),
                    "name": sq.get("name"),
                    "description": sq.get("description", ""),
                    "rev": sq.get("rev"),
                    "steps": steps,
                    "max_speed_scale": max(speeds) if speeds else None,
                }
            )
        return {"count": len(out), "sequences": out}

    def run_sequence(
        self,
        sequence: str,
        repeat: int,
        from_step: int,
        single_step: bool,
        allow_stale: bool,
        record_dataset: str | None,
        record_task: str | None,
        timeout_s: float | None,
    ) -> dict:
        seqs = self.client.get_sequences()
        found = [sq for sq in seqs if sq.get("id") == sequence] or [sq for sq in seqs if sq.get("name") == sequence]
        if not found:
            raise ToolFail("SEQUENCE_NOT_FOUND", f"no sequence named or with id '{sequence}'")
        seq = found[0]
        record = None
        if record_dataset is not None:
            record = {"dataset": record_dataset, "task": record_task}
        elif record_task is not None:
            raise ToolFail("INVALID_ARGUMENT", "record_task needs record_dataset")
        result = SequenceResult(seq, repeat)
        s = self.actuator()
        t0 = time.monotonic()
        try:
            res = s.run_sequence(
                seq["id"],
                repeat=repeat,
                record=record,
                from_step=from_step,
                single_step=single_step,
                allow_stale=allow_stale,
                timeout=timeout_s,
                on_progress=lambda a: result._progress(a, time.monotonic()),
            )
        except ActionFailed as exc:
            if exc.status is not None:
                result._progress(exc.status, time.monotonic())
            fail = map_exception(exc)
            fail.extra.update(sequence_id=result.sequence_id, failed_step=result.failed_step, steps_seen=result.steps)
            raise fail from None
        result.ok = True
        result.duration_s = time.monotonic() - t0
        if res.action is not None:
            result._progress(res.action, time.monotonic())
        out = self._action_dict(res)
        out.update(
            sequence_id=result.sequence_id,
            name=result.name,
            repeats=repeat,
            steps_seen=result.steps,
            expected_duration_s=res.ack.get("expected_duration_s"),
        )
        return out

    def list_episodes(self, dataset: str | None, limit: int) -> dict:
        eps = self.client.get_episodes(dataset=dataset, limit=limit)
        keys = ("id", "dataset", "task", "source", "outcome", "recorded_at", "duration_s", "frames", "stale",
                "sequence_id", "repeat_index")
        return {"count": len(eps), "episodes": [{k: e.get(k) for k in keys if k in e} for e in eps]}

    def get_keepout(self) -> dict:
        return self.client.get_keepout()

    def set_keepout(self, boxes: list[dict], *, _authorized: bool = False) -> dict:
        if self.read_only:
            self._require_control_allowed("set_keepout")
        if not (self.allow_safety_config or _authorized):
            raise ToolFail(
                "PERMISSION_DENIED",
                "set_keepout is disabled unless --allow-safety-config is enabled",
                hint=(
                    "ask the operator to change keep-out boxes in the web cockpit or restart rebot-mcp "
                    "with --allow-safety-config"
                ),
            )
        s = self.actuator()
        current = self.client.get_keepout()
        rev = current.get("revision") if isinstance(current, dict) else None
        if isinstance(rev, int) and not isinstance(rev, bool):
            s.set_keepout(boxes, expected_revision=rev)
        else:
            s.set_keepout(boxes)
        return self.client.get_keepout()

    def recover(self) -> dict:
        """Clear a fault armd marks recoverable and re-enable torque; refuses everything else."""
        s = self.actuator()
        obs = s.wait_for_observation(timeout=2.0)
        if not obs.is_stopped:
            return {"recovered": False, "safety_state": obs.safety_state, "note": "no fault to recover from"}
        human = "ask the user to check the arm and clear the fault in the web cockpit"
        if obs.fault_code == "COLLISION":
            raise ToolFail(
                "NOT_RECOVERABLE",
                "COLLISION: repeated contact stopped the arm and the fault is latched",
                "ask the user to check the workspace for what the arm hit, then clear the fault in the web cockpit",
            )
        if not s.schema().has("fault_codes"):
            raise ToolFail(
                "NOT_RECOVERABLE", f"armd reports no fault codes, so {obs.safety_state} is not cleared here", human
            )
        if not obs.recoverable:
            msg = (obs.fault or {}).get("message") or obs.safety_state
            raise ToolFail("NOT_RECOVERABLE", f"{obs.fault_code or obs.safety_state}: {msg}", human)
        code = obs.fault_code
        try:  # bound to obs.epoch_id: a stop that latches after the checks above is re-checked, not cleared
            s.clear_fault(obs, recheck=lambda o: o.recoverable and o.fault_code != "COLLISION")
        except ArmFaultError as exc:
            raise ToolFail("NOT_RECOVERABLE", str(exc), human) from None
        s._wait_until(
            s._frames, lambda o: not o.is_stopped and o.feedback_valid, 3.0, "fresh feedback", check_stopped=False
        )
        ack = s.torque(True)
        return {"recovered": True, "cleared": code, "safety_state": ack.get("safety_state")}

    def describe_safety(self) -> dict:
        d = self.client.get_safety_describe()
        raw_stops = d.get("stops")
        if isinstance(raw_stops, dict):
            stops = [k for k, v in raw_stops.items() if not isinstance(v, dict) or v.get("available", True)]
            col_stop = raw_stops.get("collision_protective_stop")
        else:
            stops_list = raw_stops or []
            stops = [x.get("id") for x in stops_list if isinstance(x, dict) and x.get("available", True)]
            col_stop = next(
                (x for x in stops_list if isinstance(x, dict) and x.get("id") == "collision_protective_stop"),
                None,
            )
        faults = d.get("faults") or []
        rec = [f["code"] for f in faults if f.get("recoverable")]
        hw = d.get("hardware") or {}
        limits = d.get("limits") or {}
        spd = limits.get("action_speed_max") or {}
        notes: list[str] = []
        if ("workspace" in limits and limits["workspace"] is None) or limits.get("geometry_coverage") == "none":
            notes.append("Workspace geometry: missing.")
        elif isinstance(limits.get("workspace"), dict):
            ws = limits["workspace"]
            gc = ws.get("geometry_coverage") if "geometry_coverage" in ws else limits.get("geometry_coverage")
            ws_issues: list[str] = []
            if gc == "none" or gc is False:
                ws_issues.append("incomplete coverage")
            elif gc == "end_only":
                ws_issues.append("end-effector only (arm links not checked)")
            elif gc in ("end_and_links", "full"):
                pass  # full arm + end-effector geometry coverage
            if (
                ws.get("camera_mount_covered") is False
                or limits.get("camera_mount_covered") is False
                or (isinstance(gc, dict) and gc.get("camera_mount_covered") is False)
            ):
                ws_issues.append("camera mount not covered")
            if ws_issues:
                notes.append(f"Workspace geometry: {'; '.join(ws_issues)}.")
        if isinstance(col_stop, dict):
            col_issues: list[str] = []
            if col_stop.get("enabled") is False:
                col_issues.append("disabled")
            if col_stop.get("calibrated") is False:
                col_issues.append("uncalibrated")
            if col_issues:
                notes.append(f"Collision guard: {', '.join(col_issues)}.")
        summary = (
            f"Stops: {', '.join(stops) or 'none'}. Recoverable faults: {', '.join(rec) or 'none'} "
            f"(the other {len(faults) - len(rec)} need a person). Physical e-stop: "
            f"{'present' if hw.get('physical_estop') else 'ABSENT (software stops only)'}. "
            f"Max action speed: {spd.get('linear_mps')} m/s linear, {spd.get('angular_rps')} rad/s angular."
        )
        if notes:
            summary = f"{summary} {' '.join(notes)}"
        # armd 1.4.1: gripper force cap (limits.gripper + stop gripper_force_limit) and the effective floor
        grip = limits.get("gripper") if isinstance(limits.get("gripper"), dict) else None
        if grip and grip.get("max_close_torque_nm") is not None:
            summary += f" Gripper close torque capped at {grip['max_close_torque_nm']} Nm (stop gripper_force_limit)."
        ws = limits.get("workspace") if isinstance(limits.get("workspace"), dict) else None
        floor = ws.get("effective_floor_z_m", ws.get("floor_z_m")) if ws else None
        if floor is not None:
            src = ws.get("floor_source")
            summary += f" Floor z = {floor} m" + (f" ({src})." if src else ".")
        if "operator_auth_enforced" in hw:
            summary += f" Operator unlock enforced: {'yes' if hw['operator_auth_enforced'] else 'no'}."
        d["summary"] = summary
        return d

    def collision_guard_status(self) -> dict:
        return self.client.get_collision_guard()

    def motor_scan(self) -> dict[str, Any]:
        return self.client.motor_scan()

    def set_collision_guard(self, enabled: bool | None, sensitivity: str | None, *, _authorized: bool = False) -> dict:
        if self.read_only:
            self._require_control_allowed("set_collision_guard")
        if not (self.allow_safety_config or _authorized):
            raise ToolFail(
                "PERMISSION_DENIED",
                "set_collision_guard is disabled unless --allow-safety-config is enabled",
                hint=(
                    "ask the operator to change collision guard settings in the web cockpit or restart "
                    "rebot-mcp with --allow-safety-config"
                ),
            )
        if enabled is None and sensitivity is None:
            raise ToolFail("INVALID_ARGUMENT", "give enabled and/or sensitivity")
        s = self.actuator()
        current = self.client.get_collision_guard()
        rev = current.get("revision") if isinstance(current, dict) else None
        if isinstance(rev, int) and not isinstance(rev, bool):
            s.set_collision_guard(enabled, sensitivity, expected_revision=rev)
        else:
            s.set_collision_guard(enabled, sensitivity)
        return self.client.get_collision_guard()

    def snapshot(self, max_width: int, quality: int) -> list:
        snap = self.grabber.snapshot(jpeg_quality=quality, max_width=max_width)
        meta = {
            "width": snap.width,
            "height": snap.height,
            "device_ts_ms": snap.device_ts_ms,
            "age_ms": int(time.time() * 1000) - snap.host_rx_ms,
        }
        return [Image(data=snap.jpeg, format="jpeg"), json.dumps(meta)]

    def snapshot_annotated(self, min_score: float, max_width: int, quality: int) -> list:
        snap, meta = annotated_snapshot(
            self.grabber, self.detector, min_score=min_score, jpeg_quality=quality, max_width=max_width
        )
        return [Image(data=snap.jpeg, format="jpeg"), json.dumps(meta)]

    def detect(self, wait_ms: int, min_score: float, pipelines: str | None = None) -> dict:
        if pipelines is None:
            wanted = None
        elif pipelines == "both":
            wanted = list(DEFAULT_TRIGGER_PIPELINES)
        else:
            wanted = [pipelines]
        res = self.detector.detect_once(wait_ms=wait_ms, pipelines=wanted)
        dets = [d for d in parse_detections(res["raw"]) if d.score >= min_score]
        out = {
            "frame_id": res["frame_id"],
            "ts_ms": res["ts_ms"],
            "pipelines": res.get("pipelines"),
            "count": len(dets),
            "detections": [
                {k: v for k, v in d.to_dict().items() if k != "corners_norm" or v is not None} for d in dets
            ],
        }
        if res["timeout"]:
            out["timeout"] = True
        return out

    def measure_objects(self, label: str | None, min_score: float) -> dict:
        """Single-view depth-model estimate (REST POST /api/v1/grasp/measure; no lease, no motion)."""
        res = self.client.measure(label=label or None, min_score=min_score)
        out = res.to_dict()
        out["count"] = len(res.objects)
        out["note"] = SINGLE_VIEW_NOTE
        return out

    def measure_objects_multiview(
        self,
        label: str | None,
        box_norm: list[float] | None,
        frame_id: int | None,
        min_score: float,
        views: int | None,
        baseline_m: float,
        speed_scale: float,
        return_to_start: bool,
        timeout_s: float | None,
        motion: str | None = None,
        axes: str | None = None,
        pose_refine: str | None = None,
        settle_min_s: float | None = None,
    ) -> dict:
        self._require_control_allowed("measure_objects_multiview")
        if box_norm is None and frame_id is not None:
            raise ToolFail("INVALID_ARGUMENT", "frame_id needs box_norm")
        target = None if box_norm is None else {"box_norm": box_norm, "frame_id": frame_id}
        if (self.schema().capabilities or {}).get(MULTIVIEW_CAPABILITY) is not True:
            raise ToolFail(
                "UNSUPPORTED",
                "armd does not advertise the measure_multiview capability; update rebot-armd on the device",
            )
        s = self.actuator()
        res = s.measure_multiview(
            label=label or None,
            target=target,
            views=views,
            baseline_m=baseline_m,
            speed_scale=speed_scale,
            return_to_start=return_to_start,
            min_score=min_score,
            timeout=timeout_s,
            motion=motion,
            axes=axes,
            pose_refine=pose_refine,
            settle_min_s=settle_min_s,
        )
        out = self._action_dict(res.action)
        out["measurement"] = res.to_dict()
        return out

    def grasp_dry_run(
        self,
        label: str,
        box_norm: list[float],
        frame_id: int | None = None,
        ts_ms: float | None = None,
        task: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Check grasp reachability over lease-free REST (POST /api/v1/action/grasp dry_run=true)."""
        if not isinstance(label, str) or not label.strip():
            raise ToolFail("INVALID_ARGUMENT", "label must be a non-empty string")
        if (
            not isinstance(box_norm, list)
            or len(box_norm) != 4
            or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in box_norm
            )
        ):
            raise ToolFail("INVALID_ARGUMENT", "box_norm must be 4 finite numbers [x0, y0, x1, y1]")
        reachable, code, message = self.client.grasp_dry_run(
            label,
            [float(v) for v in box_norm],
            frame_id=frame_id,
            ts_ms=ts_ms,
            timeout=timeout_s,
            task=task,
        )
        return {"reachable": bool(reachable), "code": code, "message": message}

    # ---- sandbox tools (lease-free) ----------------------------------------

    def sandbox_catalog(self) -> dict:
        out = dict(self.client.get_sandbox_catalog())
        out["builtin_local"] = list_builtin_packs()
        return out

    def sandbox_status(self) -> dict:
        return self.client.get_sandbox_state()

    def policy_runtime_status(self) -> dict[str, Any]:
        """Read lease-free schema capabilities.policy_runtime and current obs.policy."""
        sch = self.client.get_schema()
        self._schema = sch
        self._schema_is_fallback = False
        self._last_schema_attempt = None
        pr = sch.policy_runtime()
        supported = isinstance(pr, dict) and pr.get("enabled", True) is not False  # rc12: no "enabled" field
        caps = (
            {
                "enabled": supported,
                "backends": list(pr.get("backends") or []),
                "inputs": list(pr.get("inputs") or []),
                "modes": list(pr.get("modes") or []),
            }
            if isinstance(pr, dict)
            else {"enabled": False, "backends": [], "inputs": [], "modes": []}
        )
        obs = self.observation()
        raw_pol = obs.policy if isinstance(getattr(obs, "policy", None), dict) else {}
        policy = {
            "active": bool(raw_pol.get("active", False)) if raw_pol else False,
            "action_id": raw_pol.get("action_id"),
            "policy_id": raw_pol.get("policy_id"),
            "artifact_digest": raw_pol.get("artifact_digest"),
            "backend": raw_pol.get("backend"),
            "mode": raw_pol.get("mode"),
            "steps": raw_pol.get("steps"),
            "last_input_age_ms": raw_pol.get("last_input_age_ms"),
            "last_vision_age_ms": raw_pol.get("last_vision_age_ms"),
            "vision_frame_id": raw_pol.get("vision_frame_id"),
            "stop_reason": raw_pol.get("stop_reason"),
        }
        act = obs.action
        if act is not None and act.kind == "policy" and policy["action_id"] in (None, act.id):
            policy["policy_stats"] = act.policy_stats
        else:
            policy["policy_stats"] = None
        handle = self._last_policy_handle
        same_run = handle is not None and policy["action_id"] == handle.action_id
        policy["warmup_infer_us"] = handle.warmup_infer_us if same_run else None
        policy["too_slow"] = handle.too_slow if same_run else None
        return {
            "supported": supported,
            "capabilities": caps,
            "policy": policy,
        }

    def _require_policy_runtime_cap(self, mode: str | None = None) -> dict[str, Any]:
        sch = self.client.get_schema()
        self._schema = sch
        self._schema_is_fallback = False
        self._last_schema_attempt = None
        pr = sch.policy_runtime()
        if not isinstance(pr, dict) or pr.get("enabled", True) is False:  # rc12: no "enabled" field
            raise UnsupportedError("armd does not have policy-runtime enabled")
        if mode is not None:
            modes = pr.get("modes")
            if isinstance(modes, (list, tuple)) and mode not in modes:
                raise UnsupportedError(f"armd policy-runtime does not support mode {mode!r}")
        return pr

    def run_onboard_policy(
        self,
        policy_id: str,
        mode: str = "shadow",
        max_seconds: float = 10.0,
        fps: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Run an uploaded policy on armd in 'shadow' or 'live_sim' mode."""
        if not isinstance(policy_id, str) or not policy_id.strip():
            raise ToolFail("INVALID_ARGUMENT", "policy_id must be a non-empty string")
        if not isinstance(mode, str) or mode not in ONBOARD_POLICY_MODES:
            raise ToolFail(
                "INVALID_ARGUMENT",
                f"unsupported on-board policy mode {mode!r}; MCP only allows 'shadow' or 'live_sim'",
                hint="real-arm live execution ('live' / 'live_gated') is disabled in rebot-mcp; "
                "use rebot-policy CLI instead",
            )
        if (
            isinstance(max_seconds, bool)
            or not isinstance(max_seconds, (int, float))
            or not math.isfinite(max_seconds)
        ):
            raise ToolFail("INVALID_ARGUMENT", f"max_seconds must be a finite number, got {max_seconds!r}")
        max_s = float(max_seconds)
        if not (0.0 < max_s <= MAX_ONBOARD_POLICY_SECONDS):
            raise ToolFail(
                "INVALID_ARGUMENT",
                f"max_seconds must be in (0, {MAX_ONBOARD_POLICY_SECONDS}], got {max_seconds!r}",
            )
        fps_val: float | None = None
        if fps is not None:
            if (
                isinstance(fps, bool)
                or not isinstance(fps, (int, float))
                or not math.isfinite(fps)
                or float(fps) <= 0.0
            ):
                raise ToolFail("INVALID_ARGUMENT", f"fps must be a positive finite number, got {fps!r}")
            fps_val = float(fps)

        if cancel_event is not None and cancel_event.is_set():
            raise ToolFail("CANCELLED", "policy run cancelled before start")
        self._require_control_allowed("run_onboard_policy")
        self._require_policy_runtime_cap(mode)
        if cancel_event is not None and cancel_event.is_set():
            raise ToolFail("CANCELLED", "policy run cancelled before start")
        s = self.actuator()
        if cancel_event is not None and cancel_event.is_set():
            raise ToolFail("CANCELLED", "policy run cancelled before start")
        handle = s.start_policy(policy_id, mode=mode, max_seconds=max_s, fps=fps_val)
        self._last_policy_handle = handle
        if cancel_event is not None and cancel_event.is_set():
            try:
                s.stop_policy(handle)
            except Exception as exc:
                log.warning("policy stop after start race cancellation failed: %s", exc)
                with self._lock:
                    self._close_session_silent(s)
            raise ToolFail("CANCELLED", "policy run cancelled during start")
        try:
            res = s.wait_policy(handle)
        except ActionFailed as exc:
            obs = exc.obs
            raw_pol = obs.policy if obs is not None and isinstance(obs.policy, dict) else None
            pol = raw_pol if (raw_pol is not None and raw_pol.get("action_id") == handle.action_id) else None
            act = exc.status
            stop_reason = (
                (pol.get("stop_reason") if pol is not None else None)
                or (act.code if act is not None and act.code else None)
                or exc.code
            )
            raise ToolFail(
                exc.code,
                exc.message,
                action_id=act.id if act is not None else handle.action_id,
                status=act.state if act is not None else "failed",
                policy_id=(pol.get("policy_id") if pol is not None else None) or handle.policy_id,
                mode=(pol.get("mode") if pol is not None else None) or handle.mode,
                artifact_digest=(pol.get("artifact_digest") if pol is not None else None) or handle.artifact_digest,
                stop_reason=stop_reason,
                steps=pol.get("steps") if pol is not None else None,
                policy_stats=act.policy_stats if act is not None else None,
                warmup_infer_us=handle.warmup_infer_us,
                too_slow=handle.too_slow,
                completed_by_time_limit=False,
                **exc.violation_details(),
            ) from exc

        raw_pol = res.status.policy if isinstance(res.status.policy, dict) else None
        pol = raw_pol if (raw_pol is not None and raw_pol.get("action_id") == handle.action_id) else None
        act = res.action
        stop_reason = (pol.get("stop_reason") if pol is not None else None) or (act.code if act is not None else None)
        completed_by_time_limit = stop_reason == "MAX_SECONDS"
        note = (
            "Policy reached the max_seconds time limit; this does not indicate semantic task completion."
            if completed_by_time_limit
            else "Policy run finished."
        )
        return {
            "status": act.state if act is not None else "done",
            "action_id": act.id if act is not None else handle.action_id,
            "policy_id": (pol.get("policy_id") if pol is not None else None) or handle.policy_id,
            "mode": (pol.get("mode") if pol is not None else None) or handle.mode,
            "artifact_digest": (pol.get("artifact_digest") if pol is not None else None) or handle.artifact_digest,
            "backend": (pol.get("backend") if pol is not None else None) or handle.backend,
            "stop_reason": stop_reason,
            "steps": pol.get("steps") if pol is not None else None,
            "policy_stats": act.policy_stats if act is not None else None,
            "warmup_infer_us": handle.warmup_infer_us,
            "too_slow": handle.too_slow,
            "duration_s": _r(res.duration_s, 3),
            "completed_by_time_limit": completed_by_time_limit,
            "note": note,
            "safety_state": res.status.safety_state,
            "is_torqued": res.status.is_torqued,
        }

    def stop_onboard_policy(self) -> dict[str, Any]:
        """Stop an active on-board policy run via /api/v1/action/policy/stop.

        Stopping is always allowed: no sim/mock follower check (it never starts motion), only the lease this
        server holds. A run that another client started needs that client, the web cockpit or e_stop."""
        if self.read_only:
            raise ToolFail(
                "PERMISSION_DENIED",
                "stop_onboard_policy is disabled in --read-only mode (this server holds no lease)",
                hint="use e_stop, or stop the policy in the web cockpit",
            )
        self._require_policy_runtime_cap()
        with self._lock:
            s = self.session
            if s is None or not s.has_lease or s.closed_reason:
                raise ToolFail(
                    "NO_LEASE",
                    "this server does not hold the control lease, so no policy run of its own is active",
                    hint="a run started by another client stops from that client or the web cockpit; "
                    "e_stop always works",
                )
        stopped = s.stop_policy()
        try:
            obs = s.wait_for_observation(timeout=0.5)
        except Exception:
            obs = self.observation()
        raw_pol = obs.policy if obs is not None and isinstance(getattr(obs, "policy", None), dict) else None
        return {
            "stopped": bool(stopped),
            "policy": dict(raw_pol) if raw_pol is not None else None,
            "safety_state": obs.safety_state if obs is not None else None,
        }

    def stop_policy_quiet(self) -> None:
        if self.read_only:
            return
        s = self.session
        if s is not None and getattr(s, "has_lease", False):
            try:  # stopping needs no follower check: it never starts motion
                s.stop_policy()
            except Exception as exc:
                log.warning("policy stop after cancellation failed: %s", exc)

    def upload_sandbox_pack(
        self,
        kind: str,
        pack_dir: str | None = None,
        pack_id: str | None = None,
        files: dict[str, str | bytes] | None = None,
    ) -> dict:
        self._require_control_allowed("upload_sandbox_pack")
        if kind not in ("scene", "tool", "policy"):
            raise ToolFail("INVALID_ARGUMENT", f"unsupported pack kind {kind!r}; expected scene, tool, or policy")
        has_dir = pack_dir is not None and bool(str(pack_dir).strip())
        if (pack_dir is not None and files is not None) or (not has_dir and files is None):
            raise ToolFail(
                "INVALID_ARGUMENT",
                "PACK_INPUT_MUTUALLY_EXCLUSIVE: provide exactly one of pack_dir or files",
            )
        resolved_override = _validate_pack_id_opt(pack_id)
        max_total_bytes = SCENE_TOOL_MAX_TOTAL_BYTES if kind in ("scene", "tool") else _SANDBOX_MAX_TOTAL_BYTES
        if has_dir:
            if not self._sandbox_pack_roots:
                raise ToolFail(
                    "PERMISSION_DENIED",
                    "pack_dir uploads require configuring --sandbox-pack-root "
                    "(or REBOT_MCP_PACK_ROOTS); use inline files= instead",
                )
            try:
                root = Path(str(pack_dir)).expanduser().resolve()
            except (OSError, RuntimeError, ValueError) as exc:
                raise ToolFail("INVALID_ARGUMENT", f"invalid pack_dir: {exc}") from None
            matched_root: Path | None = None
            for allowed in self._sandbox_pack_roots:
                if root == allowed or allowed in root.parents:
                    matched_root = allowed
                    break
            if matched_root is None:
                raise ToolFail(
                    "PERMISSION_DENIED",
                    f"pack_dir {root} is outside configured sandbox pack roots",
                )
            rel_parts = root.relative_to(matched_root).parts
            decoded = _read_pack_dir_bounded(matched_root, rel_parts, max_total_bytes=max_total_bytes)
        else:
            decoded = _decode_inline_pack_files(files or {}, max_total_bytes=max_total_bytes)
        wire_files, effective_override = _validate_and_encode_pack(kind, decoded, resolved_override)
        self._require_control_allowed("upload_sandbox_pack")
        return self.client.upload_sandbox_pack(kind, wire_files, pack_id=effective_override)

    def upload_scene_pack(
        self,
        pack_id: str | None = None,
        pack_dir: str | None = None,
        inline_files: dict[str, str | bytes] | None = None,
    ) -> dict:
        return self.upload_sandbox_pack("scene", pack_dir=pack_dir, pack_id=pack_id, files=inline_files)

    def upload_tool_pack(
        self,
        pack_id: str | None = None,
        pack_dir: str | None = None,
        inline_files: dict[str, str | bytes] | None = None,
    ) -> dict:
        return self.upload_sandbox_pack("tool", pack_dir=pack_dir, pack_id=pack_id, files=inline_files)

    def activate_sandbox(
        self,
        mode: str,
        scene: str | None = None,
        tool: str | None = None,
        policy: str | None = None,
        seed: int | None = None,
        auto_start_policy: bool | None = None,
    ) -> dict:
        self._require_control_allowed("activate_sandbox")
        if mode not in ("none", "wasm", "sim"):
            raise ToolFail("INVALID_ARGUMENT", f"unsupported sandbox mode {mode!r}; expected none, wasm, or sim")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > _SANDBOX_MAX_U64:
                raise ToolFail("INVALID_ARGUMENT", f"seed must be an unsigned 64-bit integer, got {seed!r}")
        policy_arg = "" if policy == "" else _validate_pack_id_opt(policy)
        return self.client.activate_sandbox(
            mode,
            scene=_validate_pack_id_opt(scene),
            tool=_validate_pack_id_opt(tool),
            policy=policy_arg,
            seed=seed,
            auto_start_policy=auto_start_policy,
        )

    def _is_within_sandbox_roots(self, resolved: Path) -> bool:
        return any(resolved == allowed or allowed in resolved.parents for allowed in self._sandbox_pack_roots)

    def _snapshot_missing_sandbox_dirs(self, target_dir: Path) -> list[Path]:
        """Return non-existent directories from ``target_dir`` up to ``_sandbox_pack_roots`` (deepest first)."""
        missing: list[Path] = []
        roots = set(self._sandbox_pack_roots)
        for cand in (target_dir, *target_dir.parents):
            if not self._is_within_sandbox_roots(cand):
                break
            if not cand.exists() and not cand.is_symlink():
                missing.append(cand)
            if cand in roots:
                break
        return missing

    @staticmethod
    def _cleanup_empty_dirs(missing_dirs: Sequence[Path]) -> None:
        """Best-effort removal of newly created empty directories, deepest first."""
        for directory in missing_dirs:
            try:
                directory.rmdir()
            except OSError:
                pass

    @staticmethod
    def _map_real2sim_error(exc: Exception) -> ToolFail:
        if isinstance(exc, ToolFail):
            return exc
        msg = str(exc)
        if isinstance(exc, PermissionError):
            return ToolFail("PERMISSION_DENIED", msg)
        if isinstance(exc, FileNotFoundError):
            return ToolFail("INVALID_ARGUMENT", msg)
        lower = msg.lower()
        security_markers = (
            "is outside allowed_roots",
            "outside configured sandbox pack roots",
            "escapes base directory",
            "escapes root directory",
            "escapes container directory",
            "escapes configured sandbox pack roots",
            "refusing symlink ",
            "doctype and entity declarations are forbidden",
            ": forbidden root element <",
            ": forbidden <asset> child <",
            ": forbidden xml element <",
            ": forbidden attribute ",
            ": xml namespace declarations (",
            ": nested <worldbody> is forbidden",
            ": multiple <worldbody> elements are forbidden",
            " is forbidden (must be 'false')",
            " is forbidden on attached robot_xml",
            ": nul bytes are forbidden in xml",
            "must not contain '..'",
            "must be relative without '..'",
            "must be relative to ",
        )
        if any(marker in lower for marker in security_markers):
            return ToolFail("PERMISSION_DENIED", msg)
        return ToolFail("INVALID_ARGUMENT", msg)

    def _resolve_real2sim_path(
        self,
        raw_path: str,
        *,
        must_exist: bool,
        allow_file: bool = False,
    ) -> Path:
        """Resolve a real2sim filesystem path strictly within configured ``_sandbox_pack_roots``."""
        if not self._sandbox_pack_roots:
            raise ToolFail(
                "PERMISSION_DENIED",
                "real2sim path access requires configuring --sandbox-pack-root / REBOT_MCP_PACK_ROOTS",
            )
        if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
            raise ToolFail("INVALID_ARGUMENT", "path must be a non-empty string")
        raw_p = Path(raw_path)
        if ".." in raw_p.parts:
            raise ToolFail("PERMISSION_DENIED", f"path traversal '..' is not allowed: {raw_path!r}")
        try:
            expanded = raw_p.expanduser()
            resolved = expanded.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ToolFail("INVALID_ARGUMENT", f"invalid path {raw_path!r}: {exc}") from None
        if ".." in expanded.parts:
            raise ToolFail("PERMISSION_DENIED", f"path traversal '..' is not allowed: {raw_path!r}")
        if not self._is_within_sandbox_roots(resolved):
            raise ToolFail(
                "PERMISSION_DENIED",
                f"path {resolved} is outside configured sandbox pack roots",
            )
        abs_expanded = expanded if expanded.is_absolute() else Path(os.path.abspath(expanded))
        entered_root = False
        for ancestor in reversed((abs_expanded, *abs_expanded.parents)):
            if entered_root:
                if ancestor.is_symlink():
                    raise ToolFail(
                        "PERMISSION_DENIED",
                        f"refusing symlink path inside sandbox pack roots: {ancestor}",
                    )
                continue
            if ancestor.is_symlink():
                try:
                    target_res = ancestor.resolve()
                except (OSError, RuntimeError, ValueError) as exc:
                    raise ToolFail("INVALID_ARGUMENT", f"invalid symlink {ancestor}: {exc}") from None
                if not (
                    self._is_within_sandbox_roots(target_res)
                    or any(target_res in allowed.parents for allowed in self._sandbox_pack_roots)
                ):
                    raise ToolFail(
                        "PERMISSION_DENIED",
                        f"symlink {ancestor} escapes configured sandbox pack roots",
                    )
                if any(allowed in target_res.parents for allowed in self._sandbox_pack_roots):
                    raise ToolFail(
                        "PERMISSION_DENIED",
                        f"refusing symlink path into sandbox pack roots: {ancestor}",
                    )
                if target_res in self._sandbox_pack_roots:
                    entered_root = True
            else:
                try:
                    anc_res = ancestor.resolve()
                except (OSError, RuntimeError, ValueError) as exc:
                    raise ToolFail("INVALID_ARGUMENT", f"invalid path {ancestor}: {exc}") from None
                if self._is_within_sandbox_roots(anc_res):
                    entered_root = True
        if must_exist:
            if not resolved.exists():
                raise ToolFail("INVALID_ARGUMENT", f"path does not exist: {resolved}")
            if allow_file:
                if not resolved.is_file():
                    raise ToolFail("INVALID_ARGUMENT", f"expected file path, got: {resolved}")
            elif not resolved.is_dir():
                raise ToolFail("INVALID_ARGUMENT", f"expected directory path, got: {resolved}")
        else:
            if expanded.is_symlink():
                raise ToolFail("PERMISSION_DENIED", f"refusing symlink output path: {raw_path!r}")
            if resolved.exists():
                if allow_file:
                    if resolved.is_dir():
                        raise ToolFail("INVALID_ARGUMENT", f"expected file path, got existing directory: {resolved}")
                elif not resolved.is_dir():
                    raise ToolFail("INVALID_ARGUMENT", f"expected directory path, got: {resolved}")
        return resolved

    def _validate_contained_path(
        self,
        raw_path: Path,
        *,
        container_dir: Path,
        label: str,
    ) -> Path:
        """Verify ``raw_path`` and any symlinks stay within both ``container_dir`` and ``_sandbox_pack_roots``."""
        container_res = container_dir.resolve()
        for anc in (raw_path, *raw_path.parents):
            if anc == container_res or container_res not in anc.parents:
                break
            if anc.is_symlink():
                try:
                    anc_res = anc.resolve()
                except (OSError, RuntimeError, ValueError) as exc:
                    raise ToolFail("INVALID_ARGUMENT", f"invalid symlink for {label} ({anc}): {exc}") from None
                if not (
                    (anc_res == container_res or container_res in anc_res.parents)
                    and self._is_within_sandbox_roots(anc_res)
                ):
                    raise ToolFail(
                        "PERMISSION_DENIED",
                        f"{label} symlink {anc} escapes container directory {container_res}",
                    )
        try:
            resolved = raw_path.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ToolFail("INVALID_ARGUMENT", f"invalid {label} ({raw_path}): {exc}") from None
        if not (resolved == container_res or container_res in resolved.parents):
            raise ToolFail(
                "PERMISSION_DENIED",
                f"{label} ({resolved}) escapes container directory {container_res}",
            )
        if not self._is_within_sandbox_roots(resolved):
            raise ToolFail(
                "PERMISSION_DENIED",
                f"{label} ({resolved}) is outside configured sandbox pack roots",
            )
        return resolved

    def _validate_real2sim_transitive_inputs(
        self,
        *,
        bundle: Any | None = None,
        bundle_dir: Path | None = None,
        xml_checks: Sequence[tuple[Path, Path, bool]] = (),
        extra_input_paths: Iterable[Path] = (),
        output_paths: Iterable[Path] = (),
    ) -> None:
        """Validate transitive bundle/XML inputs stay within container dirs and ``_sandbox_pack_roots``."""
        from .real2sim.compile_mujoco import _read_xml_bounded, validate_xml_safe
        from .real2sim.spec import _resolve_within

        input_paths: set[Path] = {Path(p).resolve() for p in extra_input_paths}
        if bundle is not None:
            if bundle_dir is None:
                raise ToolFail("INVALID_ARGUMENT", "bundle_dir is required when validating a CaptureBundle")
            bdir = bundle_dir.resolve()
            if not self._is_within_sandbox_roots(bdir):
                raise ToolFail(
                    "PERMISSION_DENIED",
                    f"bundle_dir ({bdir}) is outside configured sandbox pack roots",
                )
            for frame in bundle.frames:
                if frame.image_path:
                    label = f"frame[{frame.id!r}].image_path"
                    rel_p = Path(frame.image_path)
                    if rel_p.is_absolute():
                        raise ToolFail(
                            "PERMISSION_DENIED",
                            f"{label} ({frame.image_path!r}) must be relative to {bdir}",
                        )
                    if ".." in rel_p.parts:
                        raise ToolFail("PERMISSION_DENIED", f"{label} ({frame.image_path!r}) must not contain '..'")
                    self._validate_contained_path(bdir / rel_p, container_dir=bdir, label=label)
                    img_path = _resolve_within(bdir, frame.image_path)
                    if not self._is_within_sandbox_roots(img_path):
                        raise ToolFail(
                            "PERMISSION_DENIED",
                            f"{label} ({img_path}) is outside configured sandbox pack roots",
                        )
                    input_paths.add(img_path)
            if bundle.snapshot_path:
                try:
                    snap = Path(bundle.snapshot_path).expanduser()
                except (OSError, RuntimeError, ValueError) as exc:
                    raise ToolFail(
                        "INVALID_ARGUMENT",
                        f"invalid snapshot_path {bundle.snapshot_path!r}: {exc}",
                    ) from None
                if ".." in snap.parts:
                    raise ToolFail(
                        "PERMISSION_DENIED",
                        f"snapshot_path ({bundle.snapshot_path!r}) must not contain '..'",
                    )
                snap_raw = snap if snap.is_absolute() else (bdir / snap)
                snap_res = self._validate_contained_path(
                    snap_raw,
                    container_dir=bdir,
                    label="snapshot_path",
                )
                input_paths.add(snap_res)

        for xml_path, base_dir, forbid_settotalmass in xml_checks:
            base_resolved = base_dir.resolve()
            if not self._is_within_sandbox_roots(base_resolved):
                raise ToolFail(
                    "PERMISSION_DENIED",
                    f"{xml_path.name} base directory ({base_resolved}) is outside configured sandbox pack roots",
                )
            xml_resolved = self._validate_contained_path(
                xml_path,
                container_dir=base_resolved,
                label=xml_path.name,
            )
            if not xml_resolved.is_file():
                raise FileNotFoundError(f"{xml_resolved.name} not found: {xml_resolved}")
            input_paths.add(xml_resolved)
            validate_xml_safe(
                _read_xml_bounded(xml_resolved),
                source_name=xml_resolved.name,
                base_dir=base_resolved,
                allowed_roots=self._sandbox_pack_roots,
                forbid_settotalmass=forbid_settotalmass,
            )

        for out_p in output_paths:
            out_res = Path(out_p).resolve()
            if out_res in input_paths:
                raise ValueError(f"output_path {out_res} cannot overwrite an input file")

    def real2sim_scan_asset(
        self,
        input_mesh: str,
        output_root: str,
        asset_id: str | None = None,
        unit: Literal["auto", "mm", "cm", "m"] = "auto",
        up_axis: Literal["z", "y", "x", "-z", "-y", "-x"] = "z",
        mass_kg: float | None = None,
        material: str = "default",
        semantic_label: str = "",
        max_faces: int = 10000,
        max_hulls: int = 8,
        collision: Literal["auto", "coacd", "convex_hull"] = "auto",
        preserve_texture: bool = True,
    ) -> dict[str, Any]:
        """Convert a mesh/point-cloud under ``_sandbox_pack_roots`` into a MuJoCo-ready asset."""
        if self.read_only:
            raise ToolFail(
                "PERMISSION_DENIED",
                "real2sim_scan_asset is disabled in --read-only mode",
                hint="restart rebot-mcp without --read-only to enable control or write tools",
            )
        mesh_path = self._resolve_real2sim_path(input_mesh, must_exist=True, allow_file=True)
        out_root = self._resolve_real2sim_path(output_root, must_exist=False, allow_file=False)
        if up_axis not in ("z", "y", "x", "-z", "-y", "-x"):
            raise ToolFail("INVALID_ARGUMENT", f"unsupported up_axis {up_axis!r}")
        try:
            from .real2sim.scan2sim import scan_to_sim_asset
        except ImportError as exc:
            raise ToolFail("UNSUPPORTED", f"real2sim scan2sim is unavailable: {exc}") from None
        extra_kwargs: dict[str, Any] = {}
        sig_params = inspect.signature(scan_to_sim_asset).parameters
        if "up_axis" in sig_params:
            extra_kwargs["up_axis"] = up_axis
        if "preserve_texture" in sig_params:
            extra_kwargs["preserve_texture"] = bool(preserve_texture)
        try:
            meta = scan_to_sim_asset(
                mesh_path,
                out_root,
                asset_id=asset_id,
                unit=unit,
                mass_kg=mass_kg,
                material=material,
                semantic_label=semantic_label,
                max_visual_faces=max_faces,
                collision_method=collision,
                coacd_max_hulls=max_hulls,
                **extra_kwargs,
            )
        except ImportError as exc:
            raise ToolFail("UNSUPPORTED", str(exc)) from None
        except (ValueError, FileNotFoundError) as exc:
            raise ToolFail("INVALID_ARGUMENT", str(exc)) from None
        return meta.to_dict()

    def real2sim_build_scene(
        self,
        output_dir: str,
        scene_spec: dict | None = None,
        capture_bundle: dict | None = None,
        scene_id: str | None = None,
        asset_library_dir: str | None = None,
    ) -> dict[str, Any]:
        """Compile a SceneSpec or CaptureBundle into a validated MuJoCo scene pack."""
        if self.read_only:
            raise ToolFail(
                "PERMISSION_DENIED",
                "real2sim_build_scene is disabled in --read-only mode",
                hint="restart rebot-mcp without --read-only to enable control or write tools",
            )
        if (scene_spec is None) == (capture_bundle is None):
            raise ToolFail("INVALID_ARGUMENT", "provide exactly one of scene_spec or capture_bundle")
        out_path = self._resolve_real2sim_path(output_dir, must_exist=False, allow_file=False)
        lib_path = (
            self._resolve_real2sim_path(asset_library_dir, must_exist=False, allow_file=False)
            if asset_library_dir is not None
            else None
        )
        try:
            from .real2sim.adapters.rebot_scene import validate_rebot_scene_pack
            from .real2sim.compile_mujoco import compile_mujoco_scene_pack
            from .real2sim.spec import (
                CaptureBundle,
                SceneSpec,
                capture_bundle_to_scene_spec,
                validate_id,
            )
        except ImportError as exc:
            raise ToolFail("UNSUPPORTED", f"real2sim build_scene is unavailable: {exc}") from None
        try:
            if scene_spec is not None:
                spec = SceneSpec.from_dict(scene_spec)
                if scene_id is not None:
                    spec.id = validate_id(scene_id, "scene_id")
                    if not spec.name:
                        spec.name = spec.id
            else:
                assert capture_bundle is not None
                bundle = CaptureBundle.from_dict(capture_bundle)
                resolved_scene_id = scene_id or out_path.name or "captured_scene"
                spec = capture_bundle_to_scene_spec(
                    bundle,
                    scene_id=resolved_scene_id,
                    asset_library_dir=lib_path,
                )
            out_dir = compile_mujoco_scene_pack(spec, out_path, asset_library_dir=lib_path)
            validate_rebot_scene_pack(out_dir)
        except (ValueError, FileNotFoundError) as exc:
            raise ToolFail("INVALID_ARGUMENT", str(exc)) from None
        world_root = ET.fromstring((out_dir / "world.xml").read_text(encoding="utf-8"))
        mesh_count = len(world_root.findall("./asset/mesh"))
        return {
            "output_dir": str(out_dir),
            "scene_id": spec.id,
            "objects": len(spec.objects),
            "mesh_count": mesh_count,
            "valid": True,
        }

    def real2sim_inspect_bundle(
        self,
        bundle_path: str,
        bev_output_path: str | None = None,
        grid_step_m: float = 0.05,
        *,
        effective_read_only: bool = False,
    ) -> dict[str, Any]:
        """Inspect a CaptureBundle JSON and optionally stitch a metric top-down BEV PNG."""
        if bev_output_path is not None and (effective_read_only or self.read_only):
            raise ToolFail(
                "PERMISSION_DENIED",
                "real2sim_inspect_bundle with bev_output_path is disabled in read-only mode",
                hint="restart rebot-mcp without --read-only to enable BEV image generation",
            )
        if (
            isinstance(grid_step_m, bool)
            or not isinstance(grid_step_m, (int, float))
            or not math.isfinite(float(grid_step_m))
            or not (0.0 < float(grid_step_m) <= 1.0)
        ):
            raise ToolFail(
                "INVALID_ARGUMENT",
                f"grid_step_m must be in (0.0, 1.0] and finite, got {grid_step_m!r}",
            )

        bpath = self._resolve_real2sim_path(bundle_path, must_exist=True, allow_file=True)
        bev_path = (
            self._resolve_real2sim_path(bev_output_path, must_exist=False, allow_file=True)
            if bev_output_path is not None
            else None
        )
        try:
            from .real2sim.cli import summarize_capture_bundle
            from .real2sim.spec import CaptureBundle
        except ImportError as exc:
            raise ToolFail("UNSUPPORTED", f"real2sim inspect_bundle is unavailable: {exc}") from None

        try:
            bundle = CaptureBundle.load_json(bpath)
            self._validate_real2sim_transitive_inputs(
                bundle=bundle,
                bundle_dir=bpath.parent,
                extra_input_paths=(bpath,),
                output_paths=(bev_path,) if bev_path is not None else (),
            )
        except (ValueError, FileNotFoundError, OSError, ET.ParseError) as exc:
            raise self._map_real2sim_error(exc) from None

        summary = summarize_capture_bundle(bundle, bundle_path=bpath)

        if bev_path is not None:
            try:
                from .real2sim.bev import build_metric_bev
            except ImportError as exc:
                raise ToolFail("UNSUPPORTED", f"real2sim bev is unavailable: {exc}") from None
            missing_dirs = self._snapshot_missing_sandbox_dirs(bev_path.parent)
            try:
                bev_meta = build_metric_bev(
                    bundle,
                    bpath.parent,
                    bev_path,
                    grid_step_m=grid_step_m,
                    allowed_roots=self._sandbox_pack_roots,
                )
            except BaseException as exc:
                self._cleanup_empty_dirs(missing_dirs)
                if isinstance(exc, ImportError):
                    raise ToolFail("UNSUPPORTED", str(exc)) from None
                if isinstance(exc, (ValueError, FileNotFoundError, OSError, RuntimeError)):
                    raise self._map_real2sim_error(exc) from None
                raise
            summary["bev"] = bev_meta

        return summary

    def real2sim_verify_scene(
        self,
        pack_dir: str,
        duration_s: float = 2.0,
        table_z: float = 0.0,
        render_dir: str | None = None,
        compare_bundle: str | None = None,
        robot_xml: str | None = None,
        overlay_alpha: float = 0.45,
    ) -> dict[str, Any]:
        """Run headless MuJoCo physics verification on a compiled scene pack."""
        if self.read_only:
            raise ToolFail(
                "PERMISSION_DENIED",
                "real2sim_verify_scene is disabled in --read-only mode",
                hint="restart rebot-mcp without --read-only to enable control or write tools",
            )
        pack_path = self._resolve_real2sim_path(pack_dir, must_exist=True, allow_file=False)
        rdir_path = (
            self._resolve_real2sim_path(render_dir, must_exist=False, allow_file=False)
            if render_dir is not None
            else None
        )
        compare_path = (
            self._resolve_real2sim_path(compare_bundle, must_exist=True, allow_file=True)
            if compare_bundle is not None
            else None
        )
        robot_xml_path = (
            self._resolve_real2sim_path(robot_xml, must_exist=True, allow_file=True)
            if robot_xml is not None
            else None
        )
        try:
            from .real2sim.spec import CaptureBundle
            from .real2sim.verify import verify_scene_pack
        except ImportError as exc:
            raise ToolFail("UNSUPPORTED", f"real2sim verify is unavailable: {exc}") from None

        missing_dirs = self._snapshot_missing_sandbox_dirs(rdir_path) if rdir_path is not None else []
        try:
            bundle_obj = CaptureBundle.load_json(compare_path) if compare_path is not None else None
            xml_checks: list[tuple[Path, Path, bool]] = [(pack_path / "world.xml", pack_path, False)]
            if robot_xml_path is not None:
                xml_checks.append((robot_xml_path, robot_xml_path.parent, True))
            self._validate_real2sim_transitive_inputs(
                bundle=bundle_obj,
                bundle_dir=compare_path.parent if compare_path is not None else None,
                xml_checks=xml_checks,
                extra_input_paths=(compare_path,) if compare_path is not None else (),
            )
            report = verify_scene_pack(
                pack_path,
                duration_s=duration_s,
                table_z=table_z,
                render_dir=rdir_path,
                compare_bundle=compare_path,
                robot_xml=robot_xml_path,
                overlay_alpha=overlay_alpha,
                allowed_roots=self._sandbox_pack_roots,
            )
        except BaseException as exc:
            self._cleanup_empty_dirs(missing_dirs)
            if isinstance(exc, ImportError):
                raise ToolFail("UNSUPPORTED", str(exc)) from None
            if isinstance(exc, (ValueError, FileNotFoundError, OSError, ET.ParseError)):
                raise self._map_real2sim_error(exc) from None
            raise
        if rdir_path is not None and not report.ok and not (rdir_path / "verify_manifest.json").exists():
            self._cleanup_empty_dirs(missing_dirs)
        return report.to_dict()


_SANDBOX_MAX_FILES = SANDBOX_MAX_FILES
_SANDBOX_MAX_VISITED_ENTRIES = 512
_SANDBOX_MAX_TOTAL_BYTES = SANDBOX_MAX_TOTAL_BYTES
_SANDBOX_MAX_WIRE_BYTES = SANDBOX_MAX_WIRE_BYTES
_SANDBOX_MAX_U64 = (1 << 64) - 1
_ARMD_PACK_ID_RE = SANDBOX_PACK_ID_RE


def _validate_rel_path(rel_raw: Any) -> str:
    try:
        return validate_sandbox_rel_path(rel_raw)
    except ValueError as exc:
        raise ToolFail("INVALID_ARGUMENT", str(exc)) from None


def _check_path_tree_conflicts(paths: Iterable[str]) -> None:
    try:
        check_sandbox_path_tree_conflicts(paths)
    except ValueError as exc:
        raise ToolFail("INVALID_ARGUMENT", str(exc)) from None


def _read_pack_dir_bounded(
    allowed_root: Path,
    rel_parts: tuple[str, ...],
    *,
    max_total_bytes: int = _SANDBOX_MAX_TOTAL_BYTES,
) -> dict[str, bytes]:
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    out: dict[str, bytes] = {}
    total_bytes = 0
    visited_entries = 0

    def walk_fd(dir_fd: int, prefix: str) -> None:
        nonlocal total_bytes, visited_entries
        entries: list[str] = []
        try:
            with os.scandir(dir_fd) as it:
                for de in it:
                    visited_entries += 1
                    if visited_entries > _SANDBOX_MAX_VISITED_ENTRIES:
                        raise ToolFail(
                            "INVALID_ARGUMENT",
                            f"pack_dir exceeds {_SANDBOX_MAX_VISITED_ENTRIES} scanned entries",
                        )
                    if de.name.startswith(".") or de.name == "__pycache__":
                        continue
                    entries.append(de.name)
        except OSError as exc:
            raise ToolFail("INVALID_ARGUMENT", f"cannot list pack directory: {exc}") from None

        for entry in sorted(entries):
            rel = f"{prefix}/{entry}" if prefix else entry
            _validate_rel_path(rel)
            try:
                st = os.lstat(entry, dir_fd=dir_fd)
            except OSError as exc:
                raise ToolFail("INVALID_ARGUMENT", f"cannot stat {rel!r}: {exc}") from None
            if stat.S_ISLNK(st.st_mode):
                raise ToolFail("INVALID_ARGUMENT", f"pack_dir contains disallowed symlink {rel!r}")
            if stat.S_ISDIR(st.st_mode):
                try:
                    sub_fd = os.open(entry, dir_flags, dir_fd=dir_fd)
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        raise ToolFail("INVALID_ARGUMENT", f"pack_dir contains disallowed symlink {rel!r}") from None
                    raise ToolFail("INVALID_ARGUMENT", f"cannot open directory {rel!r}: {exc}") from None
                try:
                    walk_fd(sub_fd, rel)
                finally:
                    os.close(sub_fd)
            elif stat.S_ISREG(st.st_mode):
                if len(out) >= _SANDBOX_MAX_FILES:
                    raise ToolFail("INVALID_ARGUMENT", f"pack_dir exceeds {_SANDBOX_MAX_FILES} file limit")
                remaining = max_total_bytes - total_bytes
                try:
                    ffd = os.open(entry, file_flags, dir_fd=dir_fd)
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        raise ToolFail("INVALID_ARGUMENT", f"pack_dir contains disallowed symlink {rel!r}") from None
                    raise ToolFail("INVALID_ARGUMENT", f"cannot open file {rel!r}: {exc}") from None
                try:
                    fst = os.fstat(ffd)
                    if not stat.S_ISREG(fst.st_mode):
                        raise ToolFail("INVALID_ARGUMENT", f"non-regular file {rel!r}")
                    if fst.st_size > remaining:
                        raise ToolFail(
                            "INVALID_ARGUMENT",
                            f"pack_dir exceeds {max_total_bytes} byte limit",
                        )
                    chunks: list[bytes] = []
                    read_total = 0
                    while True:
                        chunk = os.read(ffd, min(65536, remaining - read_total + 1))
                        if not chunk:
                            break
                        read_total += len(chunk)
                        if read_total > remaining:
                            raise ToolFail(
                                "INVALID_ARGUMENT",
                                f"pack_dir exceeds {max_total_bytes} byte limit",
                            )
                        chunks.append(chunk)
                    data = b"".join(chunks)
                finally:
                    os.close(ffd)
                total_bytes += len(data)
                out[rel] = data
            else:
                raise ToolFail("INVALID_ARGUMENT", f"pack_dir contains disallowed special file {rel!r}")

    try:
        cur_fd = os.open(allowed_root, dir_flags)
    except OSError as exc:
        raise ToolFail("INVALID_ARGUMENT", f"cannot open allowed root {allowed_root}: {exc}") from None
    try:
        for idx, part in enumerate(rel_parts):
            try:
                next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            except OSError as exc:
                traversed = "/".join(rel_parts[: idx + 1])
                if exc.errno == errno.ELOOP:
                    raise ToolFail(
                        "INVALID_ARGUMENT", f"pack_dir traverses disallowed symlink {traversed!r}"
                    ) from None
                raise ToolFail("INVALID_ARGUMENT", f"cannot open pack_dir {traversed!r}: {exc}") from None
            os.close(cur_fd)
            cur_fd = next_fd
        walk_fd(cur_fd, "")
    finally:
        os.close(cur_fd)

    if not out:
        raise ToolFail("INVALID_ARGUMENT", f"pack_dir contains no eligible files: {allowed_root.joinpath(*rel_parts)}")
    return out


def _validate_pack_id_opt(raw_id: str | None) -> str | None:
    if raw_id is None:
        return None
    if not isinstance(raw_id, str) or not raw_id or not _ARMD_PACK_ID_RE.fullmatch(raw_id):
        raise ToolFail("INVALID_ARGUMENT", f"invalid pack id {raw_id!r}; expected {_ARMD_PACK_ID_RE.pattern}")
    return raw_id


def _validate_sandbox_dir(kind: str, root: Path) -> str:
    if kind == "scene":
        return validate_scene_dir(root).id
    if kind == "tool":
        return validate_tool_dir(root).id
    if kind == "policy":
        return validate_policy_dir(root, check_runtime=False).name
    raise ValueError(f"Unsupported pack kind {kind!r}")


def _decode_inline_pack_files(
    files: dict[str, Any],
    *,
    max_total_bytes: int = _SANDBOX_MAX_TOTAL_BYTES,
) -> dict[str, bytes]:
    try:
        return decode_inline_pack_files(
            files,
            max_total_bytes=max_total_bytes,
            max_files=_SANDBOX_MAX_FILES,
            field_name="files",
            size_label="inline pack",
            non_str_msg="files[{rel!r}] must be a string",
        )
    except ValueError as exc:
        raise ToolFail("INVALID_ARGUMENT", str(exc)) from None


def _validate_and_encode_pack(
    kind: str, decoded: dict[str, bytes], pack_id: str | None
) -> tuple[dict[str, dict[str, str]], str | None]:
    _check_path_tree_conflicts(decoded.keys())
    for rel in decoded:
        if rel.lower().endswith(".urdf"):
            raise ToolFail("UNSUPPORTED_FORMAT", "URDF is not supported; use MJCF + STL/OBJ")

    if kind in ("scene", "tool"):
        try:
            normalized_files, _ = validate_scene_tool_pack_files(
                kind,
                decoded,
                pack_id=pack_id,
                allow_id_override=False,
            )
        except ValueError as exc:
            msg = str(exc)
            if msg.startswith("UNSUPPORTED_FORMAT:"):
                raise ToolFail("UNSUPPORTED_FORMAT", msg.removeprefix("UNSUPPORTED_FORMAT:").strip()) from None
            raise ToolFail("INVALID_ARGUMENT", msg) from None
        except (
            FileNotFoundError,
            TypeError,
            KeyError,
            AttributeError,
            UnicodeDecodeError,
            ET.ParseError,
            RecursionError,
            OverflowError,
            MemoryError,
        ) as exc:
            raise ToolFail("INVALID_ARGUMENT", str(exc)) from None
        outer_pack_id = pack_id
        try:
            wire_files = encode_sandbox_wire_files(
                normalized_files,
                pack_id=outer_pack_id,
                max_wire_bytes=_SANDBOX_MAX_WIRE_BYTES,
                size_msg=f"serialized pack exceeds {_SANDBOX_MAX_WIRE_BYTES} byte limit",
            )
        except ValueError as exc:
            raise ToolFail("INVALID_ARGUMENT", str(exc)) from None
        return wire_files, outer_pack_id

    manifest_name = "policy.json"
    if manifest_name not in decoded:
        raise ToolFail("INVALID_ARGUMENT", f"Missing {manifest_name}")
    try:
        meta = json.loads(decoded[manifest_name].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, OverflowError, MemoryError) as exc:
        raise ToolFail("INVALID_ARGUMENT", f"invalid {manifest_name}: {exc}") from None
    if not isinstance(meta, dict):
        raise ToolFail("INVALID_ARGUMENT", f"{manifest_name} must be a JSON object")

    raw_manifest_id = meta.get("id")
    if raw_manifest_id is not None:
        if not isinstance(raw_manifest_id, str) or (
            raw_manifest_id != "" and not _ARMD_PACK_ID_RE.fullmatch(raw_manifest_id)
        ):
            raise ToolFail(
                "INVALID_ARGUMENT",
                f"invalid {kind} pack id {raw_manifest_id!r}; expected {_ARMD_PACK_ID_RE.pattern}",
            )
        manifest_id = raw_manifest_id
    else:
        manifest_id = ""

    outer_pack_id = pack_id
    if pack_id is not None:
        if manifest_id and manifest_id != pack_id:
            raise ToolFail(
                "INVALID_ARGUMENT",
                f"pack_id {pack_id!r} conflicts with {manifest_name} id {manifest_id!r}",
            )
        outer_pack_id = pack_id
    elif not manifest_id:
        raw_name = meta.get("name")
        if not isinstance(raw_name, str) or not _ARMD_PACK_ID_RE.fullmatch(raw_name):
            raise ToolFail(
                "INVALID_ARGUMENT",
                f"invalid policy pack id {raw_name!r}; expected {_ARMD_PACK_ID_RE.pattern}",
            )
        outer_pack_id = raw_name

    model_key = meta.get("model_file", "model.onnx")
    if not isinstance(model_key, str):
        raise ToolFail("INVALID_ARGUMENT", f"missing referenced model_file {model_key!r}")
    model_rel = _validate_rel_path(model_key)
    if model_rel not in decoded:
        raise ToolFail("INVALID_ARGUMENT", f"missing referenced model_file {model_key!r}")
    model_bytes = decoded[model_rel]
    if model_rel.lower().endswith(".rmlp"):
        try:
            validate_rmlp_against_manifest(model_bytes, meta)
        except (RmlpExportError, ValueError) as exc:
            raise ToolFail("INVALID_ARGUMENT", str(exc)) from None
    elif model_rel.lower().endswith(".mlp.json"):
        try:
            mlp_obj = json.loads(model_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ToolFail("INVALID_ARGUMENT", f"invalid {model_rel}: {exc}") from None
        if not isinstance(mlp_obj, dict):
            raise ToolFail("INVALID_ARGUMENT", f"{model_rel} must be a JSON object")
    if "release_gate.json" in decoded:
        try:
            gate_data = json.loads(decoded["release_gate.json"].decode("utf-8"))
            gate = ReleaseGate.from_dict(gate_data)
            actual_digest = compute_policy_bundle_digest_bytes(
                decoded["policy.json"], model_bytes, model_rel
            )
        except (UnicodeDecodeError, json.JSONDecodeError, ReleaseGateError) as exc:
            raise ToolFail("INVALID_ARGUMENT", f"invalid release_gate.json: {exc}") from None
        if gate.policy_sha256 != actual_digest:
            raise ToolFail(
                "INVALID_ARGUMENT",
                f"release_gate.json policy_sha256 ({gate.policy_sha256}) does not match "
                f"policy bundle digest ({actual_digest})",
            )

    est_wire_bytes = 24 + (len(outer_pack_id) + 12 if outer_pack_id else 0)
    for rel_path, content_bytes in decoded.items():
        est_wire_bytes += len(rel_path) + 48 + ((len(content_bytes) + 2) // 3) * 4
    if est_wire_bytes > _SANDBOX_MAX_WIRE_BYTES:
        raise ToolFail("INVALID_ARGUMENT", f"serialized pack exceeds {_SANDBOX_MAX_WIRE_BYTES} byte limit")

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir).resolve()
        for rel_path, content_bytes in decoded.items():
            dest = (root / rel_path).resolve()
            if root not in dest.parents:
                raise ToolFail("INVALID_ARGUMENT", f"path {rel_path!r} escapes pack root")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content_bytes)
        try:
            _validate_sandbox_dir(kind, root)
        except (
            FileNotFoundError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            UnicodeDecodeError,
            ET.ParseError,
            RecursionError,
            OverflowError,
            MemoryError,
        ) as exc:
            raise ToolFail("INVALID_ARGUMENT", str(exc)) from None

    try:
        wire_files = encode_sandbox_wire_files(
            decoded,
            pack_id=outer_pack_id,
            max_wire_bytes=_SANDBOX_MAX_WIRE_BYTES,
            size_msg=f"serialized pack exceeds {_SANDBOX_MAX_WIRE_BYTES} byte limit",
        )
    except ValueError as exc:
        raise ToolFail("INVALID_ARGUMENT", str(exc)) from None
    return wire_files, outer_pack_id


# --------------------------------------------------------------------------- MCP wiring


def build_server(
    ctrl: Controller,
    allow_clear_fault: bool = False,
    allow_preempt: bool = False,
    allow_safety_config: bool | None = None,
    read_only: bool | None = None,
) -> MCPServer:
    is_read_only = ctrl.read_only if read_only is None else bool(read_only)
    effective_clear_fault = bool(allow_clear_fault) and not is_read_only
    effective_preempt = bool(allow_preempt) and not is_read_only
    safety_config = (
        (ctrl.allow_safety_config if allow_safety_config is None else bool(allow_safety_config))
        and not is_read_only
    )
    server = MCPServer(
        "rebot",
        instructions=build_instructions(
            effective_clear_fault,
            effective_preempt,
            safety_config,
            read_only=is_read_only,
            sim_only=ctrl.sim_only,
            allow_real_arm=ctrl.allow_real_arm,
        ),
    )
    motion_lock = anyio.Lock()
    activate_lock = threading.Lock()
    stop_limiter = anyio.CapacityLimiter(4)
    estop_limiter = anyio.CapacityLimiter(2)
    upload_slots = threading.Semaphore(2)

    async def run(fn: Callable[..., Any], *args: Any) -> Any:
        return await anyio.to_thread.run_sync(fn, *args, abandon_on_cancel=True)

    async def motion(fn: Callable[..., Any], *args: Any) -> Any:
        if motion_lock.locked():
            raise ToolFail("BUSY", "another motion tool call is running")
        async with motion_lock:
            try:
                return await run(fn, *args)
            except anyio.get_cancelled_exc_class():
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(ctrl.stop_quiet, limiter=stop_limiter)
                raise

    run_motion = motion  # for tools with a parameter named `motion`

    async def policy_motion(fn: Callable[..., Any], *args: Any) -> Any:
        if motion_lock.locked():
            raise ToolFail("BUSY", "another motion or policy tool call is running")
        async with motion_lock:
            cancel_event = threading.Event()
            try:
                return await anyio.to_thread.run_sync(
                    lambda: fn(*args, cancel_event=cancel_event),
                    abandon_on_cancel=True,
                )
            except anyio.get_cancelled_exc_class():
                cancel_event.set()
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(ctrl.stop_policy_quiet, limiter=stop_limiter)
                raise
            except BaseException:
                cancel_event.set()
                raise

    def tool(description: str, **kw: Any):
        def deco(fn):
            @functools.wraps(fn)
            async def wrapper(*args: Any, **kwargs: Any) -> Any:
                try:
                    return await fn(*args, **kwargs)
                except Exception as exc:
                    fail = map_exception(exc)
                    if fail is None:
                        raise
                    apply_policy(fail, effective_clear_fault, effective_preempt)
                    if fail.code in ("BUSY", "INVALID_ARGUMENT", "PERMISSION_DENIED"):
                        state = ctrl.cached_safety_state()
                    else:
                        state = await anyio.to_thread.run_sync(ctrl.safety_state)
                    text = json.dumps(fail.payload(state))
                    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)

            return server.tool(description=description, structured_output=False, **kw)(wrapper)

        return deco

    @tool(
        "Arm state: safety_state, fault, torque, lease, joints, active tool TCP pose "
        "(daemon obs.tcp or host FK with active_tool.tcp_offset_m, null when unknown), "
        "gripper, latest action, environment. No lease needed."
    )
    async def get_state() -> dict:
        return await run(ctrl.get_state)

    @tool("JPEG snapshot from the camera stream, plus JSON {width, height, device_ts_ms, age_ms}.")
    async def snapshot(
        max_width: Annotated[int, Field(ge=64, le=1920)] = 800,
        quality: Annotated[int, Field(ge=10, le=95)] = 80,
    ) -> list:
        return await run(ctrl.snapshot, max_width, quality)

    @tool(
        "JPEG snapshot with the detector's latest boxes drawn, plus JSON {detections, det_frame_id, "
        "det_age_vs_frame_ms, note?}. Boxes come from the latest result and may lag the frame."
    )
    async def snapshot_annotated(
        min_score: Annotated[float, Field(ge=0, le=1)] = 0.3,
        max_width: Annotated[int, Field(ge=64, le=1920)] = 800,
        quality: Annotated[int, Field(ge=10, le=95)] = 80,
    ) -> list:
        return await run(ctrl.snapshot_annotated, min_score, max_width, quality)

    @tool(
        "Run one detector inference on a fresh frame. Boxes are normalised [x0, y0, x1, y1] in the "
        "image (0..1). Rotated / OBB detections include angle_deg (wrapped to [-90, 90) deg), angle_conf, "
        "grasp_width_px, obb_corners_norm (4 un-clamped corners), and mask_focus when reported. "
        "pipelines: yolo (objects), aruco (markers) or both (default); honoured by "
        "rebot-vision >= 1.3, older detectors run their current mode. The result's pipelines lists "
        "what ran (null when the detector does not report it)."
    )
    async def detect(
        wait_ms: Annotated[int, Field(ge=0, le=5000)] = 2500,
        min_score: Annotated[float, Field(ge=0, le=1)] = 0.3,
        pipelines: Literal["yolo", "aruco", "both"] | None = None,
    ) -> dict:
        return await run(ctrl.detect, wait_ms, min_score, pipelines)

    @tool(GRASP_DRY_RUN_TOOL_DESC)
    async def grasp_dry_run(
        label: str,
        box_norm: Annotated[list[float], Field(min_length=4, max_length=4)],
        frame_id: int | None = None,
        ts_ms: float | None = None,
        task: str | None = None,
        timeout_s: Annotated[float | None, Field(gt=0, le=60)] = None,
    ) -> dict:
        return await run(ctrl.grasp_dry_run, label, box_norm, frame_id, ts_ms, task, timeout_s)

    @tool(
        "Estimate object sizes from ONE camera view with the depth model (no motion, no lease; operator "
        "session like detect). Returns {frame_id, table_fit{ok, why, source, residual_median_abs_mm}, "
        "objects[{label, score, box_norm, height_m, width_m, length_m, depth_m, source, why}], reasons, note}. "
        "An estimate that relies on the frame's table calibration: on the real arm the table residual was "
        "4-19 mm and a toy banana's height read 32-54 mm across views. Verify against an object of known size "
        "before relying on it; prefer measure_objects_multiview for accurate sizes. ARM_MOVING while the arm "
        "moves."
    )
    async def measure_objects(
        label: Annotated[str | None, Field(min_length=1, max_length=128)] = None,
        min_score: Annotated[float, Field(ge=0, le=1)] = 0.3,
    ) -> dict:
        return await run(ctrl.measure_objects, label, min_score)

    @tool(
        "Emergency stop. Needs no lease; latches EStop until "
        + ("clear_fault." if effective_clear_fault else "a person clears it in the web cockpit.")
    )
    async def e_stop() -> dict:
        return await anyio.to_thread.run_sync(ctrl.e_stop, abandon_on_cancel=True, limiter=estop_limiter)

    @tool("Saved poses: {count, poses[{name, positions, tcp}]}. No lease needed. Needs armd capability 'poses'.")
    async def list_poses() -> dict:
        return await run(ctrl.list_poses)

    @tool(
        "Saved sequences: {count, sequences[{id, name, steps, max_speed_scale, rev}]}. Steps: pose (pose_id, "
        "speed_scale, gripper keep|pose), gripper (open|close|move), wait (s), replay (episode_id). No lease needed. "
        "Needs armd capability 'teach'."
    )
    async def list_sequences() -> dict:
        return await run(ctrl.list_sequences)

    @tool(
        "Recorded episodes on the device, newest first: {count, episodes[{id, dataset, task, source, outcome, "
        "duration_s, frames, stale}]}. No lease needed. Needs armd capability 'teach'."
    )
    async def list_episodes(
        dataset: Annotated[str | None, Field(min_length=1, max_length=64)] = None,
        limit: Annotated[int, Field(ge=1, le=500)] = 50,
    ) -> dict:
        return await run(ctrl.list_episodes, dataset, limit)

    @tool(
        "Keep-out boxes the arm must not enter: {boxes[{name, min_m, max_m}], source}. "
        "No lease needed. Needs capability 'keepout'."
    )
    async def get_keepout() -> dict:
        return await run(ctrl.get_keepout)

    @tool(
        "What the arm's safety system does and does not do: stops, faults (with recoverable flags), speed and "
        "joint limits, timing, and hardware facts such as whether a physical e-stop exists. Plus a one-line "
        "'summary'. Read it before planning motions. No lease needed. Needs capability 'safety_describe'."
    )
    async def describe_safety() -> dict:
        return await run(ctrl.describe_safety)

    @tool(
        "Collision guard configuration: {enabled, sensitivity, thresholds_nm}. get_state.collision shows a "
        "trip in progress (active, joint, residual_nm, resume_in_s). The guard is off by default and its "
        "thresholds are uncalibrated placeholders. No lease needed. Needs capability 'collision_guard'."
    )
    async def collision_guard_status() -> dict:
        return await run(ctrl.collision_guard_status)

    @tool(
        "List available simulation scenes, tools, ONNX policies, and current active mode on armd "
        "(plus built-in local packs). No lease needed."
    )
    async def sandbox_catalog() -> dict:
        return await run(ctrl.sandbox_catalog)

    @tool(
        "Read current sandbox mode, active scene/tool/policy IDs, task stages, I/O, and policy status from armd. "
        "No lease needed."
    )
    async def sandbox_status() -> dict:
        return await run(ctrl.sandbox_status)

    @tool(
        "Read armd on-board policy runtime capabilities (backends, inputs, modes) and live policy execution "
        "status from observation. No lease needed."
    )
    async def policy_runtime_status() -> dict:
        return await run(ctrl.policy_runtime_status)

    @tool(
        "Read-only commissioning motor identity and telemetry scan (no lease, no torque; refused while torqued "
        "or moving with MOTOR_SCAN_ARMED or MOTION_BUSY; UNSUPPORTED on drivers without scan support such as "
        "FashionStar or older armd)."
    )
    async def motor_scan() -> dict:
        return await run(ctrl.motor_scan)

    @tool(
        "Inspect a CaptureBundle JSON file under --sandbox-pack-root and return structured metadata "
        "(objects, calibrated frames, table_check, robot_mount, intrinsics). Optionally pass "
        "bev_output_path (disabled in --read-only mode) to stitch a metric top-down BEV PNG."
    )
    async def real2sim_inspect_bundle(
        bundle_path: str,
        bev_output_path: str | None = None,
        grid_step_m: Annotated[float, Field(gt=0.0, le=1.0)] = 0.05,
    ) -> dict:
        return await run(
            functools.partial(ctrl.real2sim_inspect_bundle, effective_read_only=is_read_only),
            bundle_path,
            bev_output_path,
            grid_step_m,
        )

    if not is_read_only:

        @tool(
            "Straight-line move of end_link to (x, y, z) m in the base frame. Orientation: roll/pitch/yaw "
            "in degrees (URDF fixed-axis; missing angles keep the current value) or quat [w, x, y, z]; "
            "omit both to keep the current orientation (on 5-DOF arms with orient_dof=2, yaw is coupled: "
            "omitted yaw or omitted orientation uses auto_yaw to solve yaw while maintaining pitch/roll). "
            "yaw_outward=true sets the yaw to atan2(y, x) of the target (gripper pointing away from the base; "
            "roll/pitch kept, the yaw stays outward along the line); use it instead of yaw_deg when an "
            "off-axis target fails with IK_BRANCH_FLIP or IK_UNREACHABLE and the message says "
            "'try yaw: \"outward\"'. "
            'path="joint" moves all joints together to the IK solution of the target '
            "(as move_to_pose; the gripper does not travel in a straight line, armd still checks the swept "
            "workspace and keep-out boxes) with speed_scale 0.1..1.0 instead of speed_mps; use it when the "
            "message says 'try path: \"joint\"'. Blocks until done."
        )
        async def move_to(
            x: float,
            y: float,
            z: float,
            roll_deg: float | None = None,
            pitch_deg: float | None = None,
            yaw_deg: float | None = None,
            quat: Annotated[list[float] | None, Field(min_length=4, max_length=4)] = None,
            speed_mps: Speed = None,
            timeout_s: Annotated[float | None, Field(gt=0, le=60)] = None,
            yaw_outward: bool | None = None,
            path: Literal["linear", "joint"] | None = None,
            speed_scale: Annotated[float | None, Field(ge=0.1, le=1.0)] = None,
        ) -> dict:
            return await motion(
                ctrl.move_to,
                x,
                y,
                z,
                roll_deg,
                pitch_deg,
                yaw_deg,
                quat,
                speed_mps,
                timeout_s,
                yaw_outward,
                path,
                speed_scale,
            )

        @tool(
            "Relative move of end_link. frame: base (base axes), tool (end_link axes) or camera (x right, "
            "y down, z forward along the view; dpitch > 0 looks down, dyaw > 0 looks right; level keeps "
            "the image level, default true). Translations in m (each <= 0.30), rotations in degrees "
            "(each <= 90), centred on end_link. Blocks until done."
        )
        async def move_relative(
            frame: Literal["base", "tool", "camera"],
            dx: Step = None,
            dy: Step = None,
            dz: Step = None,
            dyaw_deg: Rot = None,
            dpitch_deg: Rot = None,
            droll_deg: Rot = None,
            level: bool | None = None,
            speed_mps: Speed = None,
        ) -> dict:
            d = [dx or 0.0, dy or 0.0, dz or 0.0]
            rot = {"dyaw": dyaw_deg, "dpitch": dpitch_deg, "droll": droll_deg}
            return await motion(ctrl.move_relative, frame, d, rot, level, speed_mps)

        @tool(
            "Gripper: open, close (grasp=true by default: stops on contact and reports holding) or move "
            "to fraction (0 closed .. 1 open). Returns {holding, gap_rad, torque_nm, fraction, state}."
        )
        async def gripper(
            command: Literal["open", "close", "move"],
            fraction: Annotated[float | None, Field(ge=0, le=1)] = None,
            grasp: bool | None = None,
        ) -> dict:
            return await motion(ctrl.gripper, command, fraction, grasp)

        @tool("Move to the home pose. Blocks until done.")
        async def home() -> dict:
            return await motion(ctrl.home)

        @tool("Park at the resting pose and turn torque off (ends Idle). Blocks until done.")
        async def park() -> dict:
            return await motion(ctrl.park)

        @tool("Stop the current motion and hold position (torque stays on). Works while another tool runs.")
        async def stop() -> dict:
            return await anyio.to_thread.run_sync(ctrl.stop, abandon_on_cancel=True, limiter=stop_limiter)

        @tool(
            "Stop an active on-board policy run of this server on armd (/api/v1/action/policy/stop). Works while "
            "run_onboard_policy is running and on any follower; it never starts motion."
        )
        async def stop_onboard_policy() -> dict:
            return await anyio.to_thread.run_sync(
                ctrl.stop_onboard_policy, abandon_on_cancel=True, limiter=stop_limiter
            )

        @tool("Turn torque on (arm holds its pose). Rejected while E-stopped or faulted.")
        async def enable() -> dict:
            return await motion(ctrl.enable)

        if effective_clear_fault:

            @tool("Clear EStop / Fault back to Idle; call enable before moving.")
            async def clear_fault() -> dict:
                return await motion(ctrl.clear_fault)

        if effective_preempt:

            @tool(
                "Acquire the control lease. force=true takes control from the web cockpit; only call after "
                "the user explicitly confirms."
            )
            async def take_control(force: bool = False) -> dict:
                return await run(ctrl.acquire, force)

        else:

            @tool(
                "Acquire the control lease when no other client holds it. "
                "Cannot take control from the web cockpit."
            )
            async def take_control() -> dict:
                return await run(ctrl.acquire, False)

        # -- named poses, place, keep-out, recovery. Each needs an armd with the matching capability and
        # returns UNSUPPORTED (with an update hint) otherwise.

        @tool(
            "CONFIGURATION CHANGE: save the arm's current joint positions under a name (letters, digits, _ and -, "
            "max 64), replacing a pose with that name. Move the arm there first (the user can hand-guide it "
            "or use the cockpit). Persisted on the device. Needs capability 'poses'."
        )
        async def save_pose(name: str) -> dict:
            return await run(ctrl.save_pose, name)

        @tool("Joint-space move to a saved pose; speed_scale 0.1..1.0 of the planned speed. Blocks until done.")
        async def move_to_pose(name: str, speed_scale: Annotated[float, Field(ge=0.1, le=1.0)] = 0.5) -> dict:
            return await motion(ctrl.move_to_pose, name, speed_scale)

        @tool(
            "Run a saved sequence (by name or id) as one action; blocks until it ends. Any failing step, stop, "
            "collision, fault or lease loss ends the whole run (the error names failed_step). Check the steps and "
            "max_speed_scale with list_sequences first; the first run of a sequence needs max_speed_scale <= 0.5 "
            "and the user at the arm. repeat 1..100; from_step / single_step run part of it. record_dataset records "
            "one device episode per repeat. allow_stale=true runs poses/episodes taught before a joint zero change: "
            "only after the user checked them."
        )
        async def run_sequence(
            sequence: str,
            repeat: Annotated[int, Field(ge=1, le=100)] = 1,
            from_step: Annotated[int, Field(ge=0, le=199)] = 0,
            single_step: bool = False,
            allow_stale: bool = False,
            record_dataset: Annotated[str | None, Field(min_length=1, max_length=64)] = None,
            record_task: Annotated[str | None, Field(max_length=200)] = None,
            timeout_s: Annotated[float | None, Field(gt=0, le=7200)] = None,
        ) -> dict:
            return await motion(
                ctrl.run_sequence,
                sequence,
                repeat,
                from_step,
                single_step,
                allow_stale,
                record_dataset,
                record_task,
                timeout_s,
            )

        @tool(
            "MOVES THE ARM. Measure an object by moving the camera around it and triangulating: from the current "
            "pose (the camera must see the object) the arm moves slowly (speed_scale 0.1..0.5) to views (2..5) "
            "view poses up to baseline_m (0.03..0.12) sideways, then back to the start (return_to_start). motion "
            "'orbit' (default, turn about the object) or 'translate' (keep the orientation, shift the camera); axes "
            "'x' (default for orbit) or 'xy' (default for translate, 3..5 views, default 5; better for plain "
            "objects). pose_refine 'auto' (default: correct each view's camera rotation from the table texture "
            "and visible ArUco markers), 'aruco' (markers only, MARKERS_UNAVAILABLE without them) or 'off'. "
            "settle_min_s (0.5..3.0, armd default 1.0): wait at each view pose before the stillness check; shorter "
            "saves time and can end in more retries or MOVED. Uses "
            "only the camera, hand-eye and arm calibration: no depth model, no depth calibration. Object: "
            "box_norm [x0, y0, x1, y1] (+ frame_id) from detect, else the best detection matching label. Returns "
            "the action plus measurement{method, objects[{label, score, centroid_m, top_z_m, height_m, width_m, "
            "length_m, yaw_deg, n_points, reproj_rms_px, views_used}], table_check{n_points, median_abs_mm, "
            "p90_abs_mm}, views, why, timing, settle_min_s, camera_hold, frame_source, pose_refine} (base frame, "
            "metres; the last five null on an older armd). The user must be at the arm for the first runs. "
            "Fails with TARGET_LOST, TOO_FEW_POINTS, NOT_SETTLED / MOVED (the arm did not hold still at a view), "
            "IK_UNREACHABLE / WORKSPACE_VIOLATION (a view pose). Needs "
            "capability 'measure_multiview'. Blocks until done."
        )
        async def measure_objects_multiview(
            label: Annotated[str | None, Field(min_length=1, max_length=128)] = None,
            box_norm: Annotated[list[float] | None, Field(min_length=4, max_length=4)] = None,
            frame_id: int | None = None,
            min_score: Annotated[float, Field(ge=0, le=1)] = 0.3,
            views: Annotated[int | None, Field(ge=2, le=5)] = None,
            baseline_m: Annotated[float, Field(ge=0.03, le=0.12)] = 0.08,
            speed_scale: Annotated[float, Field(ge=0.1, le=0.5)] = 0.3,
            return_to_start: bool = True,
            timeout_s: Annotated[float | None, Field(gt=0, le=600)] = None,
            motion: Literal["orbit", "translate"] | None = None,
            axes: Literal["x", "xy"] | None = None,
            pose_refine: Literal["auto", "aruco", "off"] | None = None,
            settle_min_s: Annotated[float | None, Field(ge=0.5, le=3.0, allow_inf_nan=False)] = None,
        ) -> dict:
            return await run_motion(
                ctrl.measure_objects_multiview,
                label,
                box_norm,
                frame_id,
                min_score,
                views,
                baseline_m,
                speed_scale,
                return_to_start,
                timeout_s,
                motion,
                axes,
                pose_refine,
                settle_min_s,
            )

        @tool(
            "Put the held object down: lift, move above the target, descend, open the gripper, retreat. Target: "
            "a saved pose name (its gripper position is the place point) or x, y, z in m (base frame). "
            "rpy_deg optionally sets the orientation [roll, pitch, yaw]. release=false keeps the object, "
            "retreat=false stays at the target. Fails with IK_UNREACHABLE / WORKSPACE_VIOLATION (also for "
            "keep-out boxes) / TRACKING_STALL / PLACE_TIMEOUT. Needs capability 'place'. Blocks until done."
        )
        async def place(
            pose: str | None = None,
            x: float | None = None,
            y: float | None = None,
            z: float | None = None,
            rpy_deg: Annotated[list[float] | None, Field(min_length=3, max_length=3)] = None,
            approach_height_m: Annotated[float, Field(ge=0.02, le=0.30)] = 0.08,
            release: bool = True,
            retreat: bool = True,
            speed_scale: Annotated[float, Field(ge=0.1, le=1.0)] = 0.5,
            timeout_s: Annotated[float | None, Field(gt=0, le=120)] = None,
        ) -> dict:
            return await motion(
                ctrl.place, pose, x, y, z, rpy_deg, approach_height_m, release, retreat, speed_scale, timeout_s
            )

        if safety_config:

            @tool(
                "CONFIGURATION CHANGE: replace the runtime keep-out boxes (max 16; min_m < max_m per axis, "
                "metres, base frame). Motions into a box fail with WORKSPACE_VIOLATION. Pass [] to remove all. "
                "Persisted on the device. Show the user the boxes before setting them. Needs capability 'keepout'."
            )
            async def set_keepout(boxes: Annotated[list[KeepoutBox], Field(max_length=16)]) -> dict:
                return await motion(
                    functools.partial(ctrl.set_keepout, _authorized=True),
                    [b.model_dump() for b in boxes],
                )

        @tool(
            "Clear a fault that armd marks recoverable (WATCHDOG_TIMEOUT, CONTROL_DEADLINE, HANDOVER_UNSETTLED) "
            "and turn torque on again. Any other fault or an E-stop returns NOT_RECOVERABLE and stays latched "
            "for a person to clear in the web cockpit. Needs capability 'fault_codes'."
        )
        async def recover() -> dict:
            return await motion(ctrl.recover)

        if safety_config:

            @tool(
                "CONFIGURATION CHANGE: switch the collision guard on or off and/or set its sensitivity "
                "(low, medium, high). Persisted on the device. With the guard on, contact stops the arm; it "
                "resumes by itself when the contact is gone and latches a COLLISION fault after repeated trips. "
                "Thresholds are uncalibrated placeholders. Use only when the user asks. "
                "Needs capability 'collision_guard'."
            )
            async def set_collision_guard(
                enabled: bool | None = None, sensitivity: Literal["low", "medium", "high"] | None = None
            ) -> dict:
                return await motion(
                    functools.partial(ctrl.set_collision_guard, _authorized=True),
                    enabled,
                    sensitivity,
                )

        @tool("Release the control lease (the web cockpit will acquire it automatically).")
        async def release_control() -> dict:
            return await run(ctrl.release)

        async def _run_bounded_upload(fn: Callable[[], dict]) -> dict:
            if not upload_slots.acquire(blocking=False):
                raise ToolFail("BUSY", "too many concurrent sandbox uploads")
            state_lock = threading.Lock()
            started = False
            aborted_before_start = False

            def _run_upload_sync() -> dict:
                nonlocal started
                with state_lock:
                    if aborted_before_start:
                        raise RuntimeError("upload cancelled before worker start")
                    started = True
                try:
                    return fn()
                finally:
                    upload_slots.release()

            try:
                return await anyio.to_thread.run_sync(_run_upload_sync, abandon_on_cancel=True)
            except BaseException:
                with state_lock:
                    if not started:
                        aborted_before_start = True
                        upload_slots.release()
                raise

        @tool(
            "Validate and upload a simulation scene, tool, or ONNX policy pack to armd's sandbox store. "
            "Provide either pack_dir (under an operator-configured --sandbox-pack-root) OR files "
            "(map of relative path to UTF-8 text or 'base64:...' string). Validates manifest and XML/model "
            "file presence. No lease needed."
        )
        async def upload_sandbox_pack(
            kind: Literal["scene", "tool", "policy"],
            pack_dir: str | None = None,
            pack_id: str | None = None,
            files: dict[str, str] | None = None,
        ) -> dict:
            return await _run_bounded_upload(
                lambda: ctrl.upload_sandbox_pack(kind, pack_dir, pack_id, files)
            )

        @tool(
            "Validate and upload a custom 3D simulation scene pack (MJCF + STL/OBJ) to armd's sandbox store. "
            "Provide either pack_dir (under an operator-configured --sandbox-pack-root) OR inline_files "
            "(map of relative path to UTF-8 text or 'base64:...' string), mutually exclusive. "
            "URDF is not supported. Budgets: <= 10 MiB total, <= 4 MiB per mesh, <= 16 meshes, <= 512 KiB XML. "
            "No lease needed."
        )
        async def upload_scene_pack(
            pack_id: str | None = None,
            pack_dir: str | None = None,
            inline_files: dict[str, str] | None = None,
        ) -> dict:
            return await _run_bounded_upload(
                lambda: ctrl.upload_scene_pack(pack_id=pack_id, pack_dir=pack_dir, inline_files=inline_files)
            )

        @tool(
            "Validate and upload a custom 3D tool/gripper pack (MJCF + STL/OBJ) to armd's sandbox store. "
            "Provide either pack_dir (under an operator-configured --sandbox-pack-root) OR inline_files "
            "(map of relative path to UTF-8 text or 'base64:...' string), mutually exclusive. "
            "URDF is not supported. Budgets: <= 10 MiB total, <= 4 MiB per mesh, <= 16 meshes, <= 512 KiB XML. "
            "No lease needed."
        )
        async def upload_tool_pack(
            pack_id: str | None = None,
            pack_dir: str | None = None,
            inline_files: dict[str, str] | None = None,
        ) -> dict:
            return await _run_bounded_upload(
                lambda: ctrl.upload_tool_pack(pack_id=pack_id, pack_dir=pack_dir, inline_files=inline_files)
            )

        @tool(
            "Activate a sandbox simulation pack on armd (mode: 'wasm' for browser sandbox, 'sim' for rebot-sim, "
            "'none' to disable) with scene, tool, and optional policy IDs. Does not move the physical arm."
        )
        async def activate_sandbox(
            mode: Literal["none", "wasm", "sim"],
            scene: str | None = None,
            tool: str | None = None,
            policy: str | None = None,
            seed: Annotated[StrictInt, Field(ge=0, le=_SANDBOX_MAX_U64)] | None = None,
            auto_start_policy: bool | None = None,
        ) -> dict:
            cancelled = threading.Event()

            def _run_activate_sync() -> dict:
                with activate_lock:
                    if cancelled.is_set():
                        raise RuntimeError("activation cancelled before worker start")
                    return ctrl.activate_sandbox(mode, scene, tool, policy, seed, auto_start_policy)

            try:
                return await anyio.to_thread.run_sync(_run_activate_sync, abandon_on_cancel=True)
            except BaseException:
                cancelled.set()
                raise

        @tool(
            "Run an uploaded policy on armd in 'shadow' (no actuation) or 'live_sim' (simulator only) mode, "
            "bounded by max_seconds (<= 300s). Real-arm live modes ('live', 'live_gated') are disabled in MCP."
        )
        async def run_onboard_policy(
            policy_id: str,
            mode: str = "shadow",
            max_seconds: Annotated[float, Field(gt=0, le=MAX_ONBOARD_POLICY_SECONDS)] = 10.0,
            fps: Annotated[float | None, Field(gt=0, le=120.0)] = None,
        ) -> dict:
            return await policy_motion(ctrl.run_onboard_policy, policy_id, mode, max_seconds, fps)

        @tool(
            "Convert a 3D mesh or point cloud file (under --sandbox-pack-root) into a MuJoCo-ready asset "
            "directory (<output_root>/<asset_id>/) with visual.obj, convex collision hulls, and asset.json."
        )
        async def real2sim_scan_asset(
            input_mesh: str,
            output_root: str,
            asset_id: str | None = None,
            unit: Literal["auto", "mm", "cm", "m"] = "auto",
            up_axis: Literal["z", "y", "x", "-z", "-y", "-x"] = "z",
            mass_kg: float | None = None,
            material: str = "default",
            semantic_label: str = "",
            max_faces: int = 10000,
            max_hulls: int = 8,
            collision: Literal["auto", "coacd", "convex_hull"] = "auto",
            preserve_texture: bool = True,
        ) -> dict:
            return await run(
                ctrl.real2sim_scan_asset,
                input_mesh,
                output_root,
                asset_id,
                unit,
                up_axis,
                mass_kg,
                material,
                semantic_label,
                max_faces,
                max_hulls,
                collision,
                preserve_texture,
            )

        @tool(
            "Compile a SceneSpec or CaptureBundle (mutually exclusive) into a MuJoCo scene pack "
            "directory under --sandbox-pack-root and validate it for rebot_companion.scenes."
        )
        async def real2sim_build_scene(
            output_dir: str,
            scene_spec: dict | None = None,
            capture_bundle: dict | None = None,
            scene_id: str | None = None,
            asset_library_dir: str | None = None,
        ) -> dict:
            return await run(
                ctrl.real2sim_build_scene,
                output_dir,
                scene_spec,
                capture_bundle,
                scene_id,
                asset_library_dir,
            )

        @tool(
            "Run headless MuJoCo physics stability verification on a compiled scene pack directory "
            "under --sandbox-pack-root, checking NaN/Inf, displacement, speed, table penetration, "
            "optional camera-matched render comparison (compare_bundle), and optional robot attachment "
            "collision checking (robot_xml)."
        )
        async def real2sim_verify_scene(
            pack_dir: str,
            duration_s: float = 2.0,
            table_z: float = 0.0,
            render_dir: str | None = None,
            compare_bundle: str | None = None,
            robot_xml: str | None = None,
            overlay_alpha: Annotated[float, Field(ge=0.0, le=1.0)] = 0.45,
        ) -> dict:
            return await run(
                ctrl.real2sim_verify_scene,
                pack_dir,
                duration_s,
                table_z,
                render_dir,
                compare_bundle,
                robot_xml,
                overlay_alpha,
            )

    return server


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rebot-mcp", description=__doc__.split("\n\n")[0])
    p.add_argument("--armd", default="http://192.168.42.1:8765", help="rebot-armd base URL")
    p.add_argument("--camera-ws", default="ws://192.168.42.1:8001/", help="camera debug stream WebSocket")
    p.add_argument("--client-id", default="rebot-mcp", help="lease label shown to other clients")
    p.add_argument("--no-auto-lease", action="store_true", help="do not acquire the lease until take_control")
    p.add_argument(
        "--read-only",
        action="store_true",
        help=(
            "expose only read-only observation, perception, grasp_dry_run, and e_stop tools; "
            "never acquire a lease (highest precedence)"
        ),
    )
    p.add_argument(
        "--sim-only",
        action="store_true",
        help=(
            "refuse motion, torque, lease, configuration writes, and sandbox upload/activate unless "
            "safety_describe.device.follower is mock/sim (overrides --allow-real-arm)"
        ),
    )
    p.add_argument(
        "--allow-real-arm",
        action="store_true",
        help=(
            "allow motion, lease, and write tools when connected to a real or unknown follower "
            "(overridden by --read-only and --sim-only)"
        ),
    )
    p.add_argument("--decoder", default="auto", choices=("auto", "pyav", "ffmpeg"))
    p.add_argument(
        "--sandbox-pack-root",
        action="append",
        default=[],
        help="allowed host root directory for pack_dir uploads; repeatable (also reads REBOT_MCP_PACK_ROOTS)",
    )
    p.add_argument(
        "--allow-clear-fault",
        action="store_true",
        help="expose clear_fault to the agent (default: a person clears faults in the web cockpit)",
    )
    p.add_argument(
        "--allow-preempt",
        action="store_true",
        help="let take_control(force=true) take control from the web cockpit (default: not exposed)",
    )
    p.add_argument(
        "--allow-safety-config",
        action="store_true",
        help=(
            "expose set_keepout and set_collision_guard to the agent "
            "(default: read-only; operator changes them in the web cockpit)"
        ),
    )
    p.add_argument(
        "--operator-token",
        default=None,
        help="operator bearer token for protected maintenance/safety commands (or set REBOT_OPERATOR_TOKEN)",
    )
    p.add_argument(
        "--operator-pin",
        default=None,
        help=f"armd operator PIN: operator-only calls unlock on demand (default ${PIN_ENV}; prefer the environment "
        "variable, a command-line value shows in the process list). Not exposed to the agent.",
    )
    p.add_argument(
        "--allow-insecure-auth",
        action="store_true",
        default=None,
        help="allow sending operator credentials over plaintext non-loopback http:// / ws://",
    )
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)
    pin = args.operator_pin or pin_from_env()
    logging.basicConfig(stream=sys.stderr, level=args.log_level.upper(), format="%(asctime)s %(name)s %(message)s")

    cli_roots = []
    for raw_root in args.sandbox_pack_root:
        if not str(raw_root).strip():
            p.error("--sandbox-pack-root cannot be empty or whitespace")
        cli_roots.append(str(raw_root))
    env_roots = [r for r in os.environ.get("REBOT_MCP_PACK_ROOTS", "").split(os.pathsep) if r.strip()]
    pack_roots = tuple(Path(r).expanduser().resolve() for r in (*cli_roots, *env_roots))
    operator_token = (
        args.operator_token if args.operator_token is not None else (os.environ.get("REBOT_OPERATOR_TOKEN") or None)
    )

    effective_auto_lease = (not args.no_auto_lease) and (not args.read_only)
    effective_allow_clear_fault = args.allow_clear_fault and (not args.read_only)
    effective_allow_preempt = args.allow_preempt and (not args.read_only)
    effective_allow_safety_config = args.allow_safety_config and (not args.read_only)

    client = ArmdClient(
        args.armd,
        operator_token=operator_token,
        allow_insecure_operator_auth=args.allow_insecure_auth,
        operator_pin=pin,
    )
    ctrl = Controller(
        client,
        VideoGrabber(args.camera_ws, backend=args.decoder),
        DetectionClient(args.armd, auth=client.auth),
        client_id=args.client_id,
        auto_lease=effective_auto_lease,
        sandbox_pack_roots=pack_roots,
        allow_safety_config=effective_allow_safety_config,
        operator_token=operator_token,
        read_only=args.read_only,
        sim_only=args.sim_only,
        allow_real_arm=args.allow_real_arm,
    )
    ctrl.start()
    server = build_server(
        ctrl,
        allow_clear_fault=effective_allow_clear_fault,
        allow_preempt=effective_allow_preempt,
        allow_safety_config=effective_allow_safety_config,
    )
    try:
        server.run("stdio")
    except BaseException as exc:
        ctrl.shutdown(exc)
        raise
    ctrl.shutdown()


if __name__ == "__main__":
    main()
