"""rebot-armd client.

rebot-armd binds actuator authority to the WebSocket connection that holds the
control lease. REST is used only for lease-free calls (observation, schema,
e-stop); every actuator command (torque, motion, stop, clear_fault) goes over
``/api/v1/ws`` inside an :class:`ArmSession`.

Standard library only (Python >= 3.8). Most programs use the :class:`rebot.Arm` facade;
this module is the protocol layer underneath it.

Typical use::

    arm = ArmdClient("http://127.0.0.1:8765")
    print(arm.get_observation().safety_state)
    with arm.session() as s:          # opens WS, acquires lease, starts heartbeat
        s.torque(True)
        s.home()
        s.move_to([0.2, 0.1, 0.0, 0.0, 0.0, 0.0], duration=2.0)
        s.move_pose([0.25, 0.0, 0.25])   # Cartesian action (armd with /api/v1/action/*)
        s.gripper("close")
        s.unload()                    # park + torque off (if armd supports it)
    arm.e_stop()                      # REST, never needs the lease

Protocol summary (armd ``src/api/ws.rs``):

* Server pushes one observation JSON (no ``type`` field) per control tick.
* ``acquire_lease`` -> ``lease_granted{generation}`` / ``lease_rejected{error}``.
* ``heartbeat`` must arrive well inside ``lease_timeout_ms`` (default 2500 ms),
  carrying the current ``generation`` and ``epoch_id``. A heartbeat with a stale
  epoch is answered with ``epoch_sync`` and does not renew the lease.
* ``command{request_id, path, body, generation, epoch_id}`` ->
  ``command_ack`` / ``command_reject{code}``; ``request_id`` must strictly increase.
* ``servo{sequence_id, positions, generation, epoch_id}`` streams targets; armd
  stops following the stream 200 ms after the last frame.
* ``estop`` needs no lease and advances the epoch.
* ``/api/v1/action/{move_to,move_relative,gripper}`` (and jog/home/unload) acks carry
  ``action_id`` + ``expected_duration_s``; the observation's ``action`` field reports
  ``running -> done | failed | cancelled`` for the latest action, ``previous_action`` the one
  before it for 2 s.
* ``/api/v1/ws?obs_hz=N`` (capability ``obs_rate``) limits observations to N per second.
"""

from __future__ import annotations

import itertools
import json
import math
import numbers
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Optional, Sequence

from . import _http, _ws
from ._auth import TOKEN_ENV, OperatorAuth, auth_reply, insecure_from_env, is_loopback_url, is_operator_required
from ._log import _log
from .errors import (
    ActionFailed,
    ArmCommandRejected,
    ArmConnectionError,
    ArmdError,
    ArmdRestarted,
    ArmFaultError,
    LeaseError,
    MotionTimeout,
    ObservationUnavailable,
    RebotError,
    ServoJumpError,
    ServoRejected,
    UnloadFailed,
    UnsupportedError,
)
from ._grasp_wire import TASK_UNSUPPORTED, _dry_run_tuple, build_grasp_body, require_grasp_multiview_evidence
from .measure import (
    MEASURE_PATH,
    MULTIVIEW_CAPABILITY,
    MULTIVIEW_PATH,
    MeasureResult,
    MultiViewResult,
    check_min_score,
    multiview_body,
)
from .session_evidence import SessionControlSnapshot, SessionEvidenceStore

log = _log

SERVO_MAX_STEP = 0.35  # rad; armd drops frames jumping further from its commanded position
SERVO_MIN_RATE_HZ = 10.0  # armd motion_frame_timeout is 200 ms
GRIPPER_INDEX = 6  # 7-DOF B601-DM: joints 0..5 arm, 6 gripper
SAFE_EXIT_POLICIES = ("off", "error", "always")
ACTION_MAX_TIMEOUT_S = 60.0
CAPABILITIES_DEVPLAT = 6  # capabilities.version with obs_rate / fault_codes / poses / keepout / ...
TEACH_VERSION = 1  # capabilities.teach.version with episodes / sequences / recording (teach contract v1)
SEQUENCE_MAX_REPEAT = 100
_GRIPPER_UNSET = object()
_SCHEMA_RETRY_COOLDOWN_S = 5.0

SANDBOX_MAX_FILES = 64
SANDBOX_MAX_TOTAL_BYTES = 16 * 1024 * 1024
SANDBOX_MAX_WIRE_BYTES = 16 * 1024 * 1024
SANDBOX_MAX_REL_PATH_CHARS = 1024
SANDBOX_MAX_PATH_DEPTH = 8
SANDBOX_PACK_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
SANDBOX_PATH_SEG_RE = re.compile(r"\A[A-Za-z0-9._-]{1,128}\Z")


def validate_sandbox_rel_path(rel_raw: Any) -> str:
    """Validate a relative path inside a sandbox pack archive."""
    if not isinstance(rel_raw, str) or not rel_raw:
        raise ValueError("invalid empty relative file path")
    if len(rel_raw) > SANDBOX_MAX_REL_PATH_CHARS:
        raise ValueError(f"relative path exceeds {SANDBOX_MAX_REL_PATH_CHARS} chars")
    excerpt = rel_raw[:80]
    if rel_raw.startswith("/") or "\\" in rel_raw or "\x00" in rel_raw:
        raise ValueError(f"invalid relative file path {excerpt!r}")
    parts = rel_raw.split("/")
    if len(parts) > SANDBOX_MAX_PATH_DEPTH:
        raise ValueError(f"relative path exceeds max depth {SANDBOX_MAX_PATH_DEPTH}: {excerpt!r}")
    for seg in parts:
        if (
            not seg
            or seg in (".", "..")
            or seg.startswith(".")
            or seg == "__pycache__"
            or not SANDBOX_PATH_SEG_RE.fullmatch(seg)
        ):
            raise ValueError(f"disallowed path component {seg[:40]!r} in {excerpt!r}")
    return rel_raw


def check_sandbox_path_tree_conflicts(paths: Iterable[str]) -> None:
    """Reject pack maps where a path appears as both a file and a parent directory."""
    path_set = set(paths)
    dir_prefixes: set[str] = set()
    for rel in path_set:
        parts = rel.split("/")
        for idx in range(1, len(parts)):
            dir_prefixes.add("/".join(parts[:idx]))
    conflicts = sorted(path_set & dir_prefixes)
    if conflicts:
        raise ValueError(f"conflicting file and directory path {conflicts[0]!r}")


def _encode_utf8_bounded(text: str, rel: str, remaining_bytes: int) -> bytes:
    if len(text) > remaining_bytes:
        raise ValueError(f"sandbox pack exceeds {SANDBOX_MAX_TOTAL_BYTES} byte limit")
    if text.isascii():
        return text.encode("ascii")
    buf = bytearray()
    chunk_chars = 65536
    for start in range(0, len(text), chunk_chars):
        encoded_chunk = text[start : start + chunk_chars].encode("utf-8")
        if len(buf) + len(encoded_chunk) > remaining_bytes:
            raise ValueError(f"sandbox pack exceeds {SANDBOX_MAX_TOTAL_BYTES} byte limit")
        buf.extend(encoded_chunk)
    return bytes(buf)


@dataclass
class SafeExitOutcome:
    """Result of :meth:`ArmSession.safe_exit`.

    ``action``: ``not_needed`` (torque already off), ``unloaded``, ``unsupported`` (armd has no
    resting-pose profile; arm left torqued), ``estop`` (E-stop latched; not cleared automatically),
    ``fault`` (non-recoverable fault; not cleared automatically),
    ``no_lease`` (lease lost; nothing can be commanded) or ``failed``.
    """

    action: str
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.action in ("not_needed", "unloaded")


# --------------------------------------------------------------------------- data


def _parse_safety_state(value: Any) -> tuple[str, str | None, Any]:
    """armd serialises ``SafetyState`` with serde's external tagging.

    Unit variants are plain strings (``"Armed"``); ``Fault(reason)`` is
    ``{"Fault": "WatchdogTimeout"}`` or ``{"Fault": {"Other": "..."}}``.
    Returns ``(name, fault_reason, raw_detail)``.
    """
    if isinstance(value, str):
        return value, None, None
    if isinstance(value, dict) and len(value) == 1:
        name, detail = next(iter(value.items()))
        if isinstance(detail, str):
            return name, detail, detail
        if isinstance(detail, dict) and len(detail) == 1:
            kind, inner = next(iter(detail.items()))
            return name, f"{kind}: {inner}" if isinstance(inner, str) else kind, detail
        return name, json.dumps(detail), detail
    return "Unknown", None, value


ACTION_TERMINAL_STATES = ("done", "failed", "cancelled")


def _is_bool(val: Any) -> bool:
    return isinstance(val, bool) or (
        type(val).__name__ in ("bool", "bool_")
        and type(val).__module__.split(".")[0] == "numpy"
    )


def _checked_finite_float(
    val: Any,
    name: str,
    *,
    positive: bool = False,
    exc_type: type[Exception] = ValueError,
    type_desc: str = "numeric",
) -> float:
    if _is_bool(val):
        raise exc_type(f"{name} must be {type_desc}, got {val!r}")
    try:
        vf = float(val)
    except (ValueError, TypeError, OverflowError) as exc:
        raise exc_type(f"{name} must be {type_desc}, got {val!r}") from exc
    if not math.isfinite(vf):
        raise exc_type(f"{name} must be finite, got {val!r}")
    if positive and vf <= 0:
        raise exc_type(f"{name} must be positive (> 0), got {val!r}")
    return vf


def _validate_wait_timeout(timeout_s: Optional[float]) -> Optional[float]:
    if timeout_s is None:
        return None
    return _checked_finite_float(timeout_s, "timeout_s", positive=True)


def _checked_float_seq(raw: Any, name: str) -> list[float]:
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple, got {type(raw).__name__}")
    return [_checked_finite_float(x, f"{name}[{idx}]") for idx, x in enumerate(raw)]


def _loads_seq(raw: Any) -> list[float] | None:
    if not isinstance(raw, list):
        return None
    res: list[float] = []
    for idx, x in enumerate(raw):
        if _is_bool(x):
            raise ValueError(f"loads[{idx}] must be numeric, got {x!r}")
        try:
            res.append(float(x))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"loads[{idx}] must be numeric, got {x!r}") from exc
    return res


def _opt_float(v: Any) -> float | None:
    if v is None or _is_bool(v):
        return None
    try:
        return _checked_finite_float(v, "value")
    except (ValueError, TypeError, OverflowError):
        return None


def _opt_str(v: Any) -> str | None:
    if not isinstance(v, str):
        return None
    return v if v else None


def _opt_int(v: Any) -> int | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _opt_num_map(raw: Any, float_keys: tuple, int_keys: tuple = ()) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out: dict = {k: _opt_float(raw.get(k)) for k in float_keys}
    out.update({k: _opt_int(raw.get(k)) for k in int_keys})
    return out


def parse_policy_stats(raw: Any) -> dict | None:
    """armd's ``policy_stats`` of a ``policy`` action: ``{steps, overruns, skipped, infer_us: {p50, p99, max},
    period_us}`` with numbers checked (a missing or malformed value is None); None when absent (older armd).
    ``overruns`` counts ticks whose inference took longer than ``period_us``."""
    if not isinstance(raw, dict):
        return None
    return {
        "steps": _opt_int(raw.get("steps")),
        "overruns": _opt_int(raw.get("overruns")),
        "skipped": _opt_int(raw.get("skipped")),
        "infer_us": _opt_num_map(raw.get("infer_us"), ("p50", "p99", "max")),
        "period_us": _opt_float(raw.get("period_us")),
    }


def parse_warmup_infer_us(raw: Any) -> dict | None:
    """``warmup_infer_us`` of a policy start ACK: ``{p50, max, n}`` (µs, n = warm-up inferences) or None."""
    return _opt_num_map(raw, ("p50", "max"), ("n",))


def _req_int(v: Any, name: str = "value") -> int:
    if v is None or _is_bool(v):
        raise ValueError(f"{name} must be an integer, got {v!r}")
    try:
        if isinstance(v, float):
            if not (math.isfinite(v) and v.is_integer()):
                raise ValueError(f"{name} must be an integer, got {v!r}")
            return int(v)
        return int(v)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer, got {v!r}") from exc


def _strict_int(v: Any, name: str = "value") -> int:
    if _is_bool(v) or not isinstance(v, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {v!r}")
    return int(v)


def _req_float(v: Any, name: str = "value") -> float:
    return _checked_finite_float(v, name, type_desc="a float")


@dataclass
class ActionStatus:
    """``ArmObservation.action``: the latest high-level action (rebot-armd agent action API).

    ``kind``: move_to | move_relative | gripper | joint_move | home | park | sequence | ...
    ``state``: running | done | failed | cancelled; ``code`` is set for failed / cancelled.
    Sequence runs (kind ``sequence``, capability ``teach``) also report ``step_index``, ``step_type``,
    ``repeat_index`` and ``repeats``; ``phase`` names the step's phase; ``sequence_id`` the sequence (``id``
    stays the numeric action id), ``failed_step`` the step index a failed run ended at and ``episodes`` the
    ids of the episodes the run recorded so far. Policy runs (kind ``policy``) report ``policy_stats``
    (:func:`parse_policy_stats`; None from an armd without policy telemetry). A ``measure_multiview`` run
    reports ``measurement`` (parsed by :class:`rebot.measure.MultiViewResult`).
    """

    id: int
    kind: str
    state: str
    tag: str | None = None
    code: str | None = None
    message: str | None = None
    progress: float = 0.0
    started_at: float = 0.0
    finished_at: float | None = None
    holding: bool | None = None
    gripper_gap_rad: float | None = None
    settled: bool | None = None
    phase: str | None = None  # grasp only
    stop_rad: float | None = None
    offset_rad: float | None = None
    pass_: bool | None = None
    constraint_id: str | None = None
    geometry_id: str | None = None
    violation_phase: str | None = None
    reason: str | None = None
    step_index: int | None = None  # sequence only
    step_type: str | None = None
    repeat_index: int | None = None
    repeats: int | None = None
    sequence_id: str | None = None
    failed_step: int | None = None
    episodes: tuple[str, ...] = ()
    policy_stats: dict | None = None  # policy only, see parse_policy_stats
    measurement: dict | None = None  # measure_multiview only (rebot.measure.MultiViewResult)

    @classmethod
    def from_dict(cls, d: dict) -> ActionStatus:
        holding, settled = d.get("holding"), d.get("settled")
        pass_val = d.get("pass") if "pass" in d else d.get("pass_")
        return cls(
            id=int(d.get("id", 0)),
            kind=str(d.get("kind", "")),
            state=str(d.get("state", "")),
            tag=d.get("tag"),
            code=d.get("code"),
            message=d.get("message"),
            progress=float(d.get("progress") or 0.0),
            started_at=float(d.get("started_at") or 0.0),
            finished_at=_opt_float(d.get("finished_at")),
            holding=None if holding is None else bool(holding),
            gripper_gap_rad=_opt_float(d.get("gripper_gap_rad")),
            settled=None if settled is None else bool(settled),
            phase=d.get("phase"),
            stop_rad=_opt_float(d.get("stop_rad")),
            offset_rad=_opt_float(d.get("offset_rad")),
            pass_=None if pass_val is None else bool(pass_val),
            constraint_id=_opt_str(d.get("constraint_id")),
            geometry_id=_opt_str(d.get("geometry_id")),
            violation_phase=_opt_str(d.get("violation_phase")),
            reason=_opt_str(d.get("reason")),
            step_index=_opt_int(d.get("step_index")),
            step_type=None if d.get("step_type") is None else str(d.get("step_type")),
            repeat_index=_opt_int(d.get("repeat_index")),
            repeats=_opt_int(d.get("repeats")),
            sequence_id=None if d.get("sequence_id") is None else str(d.get("sequence_id")),
            failed_step=_opt_int(d.get("failed_step")),
            episodes=tuple(str(x) for x in d.get("episodes") or () if isinstance(x, str)),
            policy_stats=parse_policy_stats(d.get("policy_stats")),
            measurement=dict(d["measurement"]) if isinstance(d.get("measurement"), dict) else None,
        )

    @property
    def passed(self) -> bool | None:
        return self.pass_

    @property
    def terminal(self) -> bool:
        return self.state in ACTION_TERMINAL_STATES

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["pass"] = self.pass_
        return d


@dataclass
class ActionResult:
    """Outcome of :meth:`ArmSession.action`: the terminal action record and the observation that carried it.

    ``action`` is None only for :meth:`ArmSession.home_action` / :meth:`ArmSession.park_action`
    against an armd that does not report action records.
    """

    action: ActionStatus | None
    status: ArmStatus
    ack: dict
    duration_s: float

    @property
    def holding(self) -> bool | None:
        """Gripper/grasp verdict: True when an object is held, None when the action does not report it."""
        return self.action.holding if self.action is not None else None

    @property
    def stop_rad(self) -> float | None:
        return self.action.stop_rad if self.action is not None else None

    @property
    def offset_rad(self) -> float | None:
        return self.action.offset_rad if self.action is not None else None

    @property
    def pass_(self) -> bool | None:
        return self.action.pass_ if self.action is not None else None

    @property
    def passed(self) -> bool | None:
        return self.action.pass_ if self.action is not None else None

    @property
    def ok(self) -> bool:
        return self.action is None or self.action.state == "done"


@dataclass
class PolicyHandle:
    """Handle for an on-board policy run started via :meth:`ArmSession.start_policy`.

    ``warmup_infer_us`` is the start ACK's warm-up inference timing ``{p50, max, n}`` (µs) and ``too_slow``
    (shadow mode) says armd measured inference slower than the requested fps; both are None from an armd
    without policy telemetry. A live start that is too slow is refused with ``POLICY_TOO_SLOW``."""

    action_id: int
    policy_id: str
    artifact_digest: str
    backend: str
    mode: str
    max_seconds: Optional[float] = None
    fps: Optional[float] = None
    warmup_infer_us: Optional[dict] = None
    too_slow: Optional[bool] = None
    _session: Optional[ArmSession] = field(default=None, repr=False, compare=False)
    _arm: Any = field(default=None, repr=False, compare=False)
    _ack: dict = field(default_factory=dict, repr=False, compare=False)
    _started_at: float = field(default_factory=time.monotonic, repr=False, compare=False)
    _frames_at_ack: int = field(default=0, repr=False, compare=False)

    def wait(self, timeout_s: Optional[float] = None) -> ActionResult:
        """Block until this policy run reaches a terminal state."""
        if self._arm is not None:
            return self._arm.wait_policy(self, timeout_s=timeout_s)
        if self._session is None:
            raise ArmConnectionError("PolicyHandle is not bound to an active session")
        return self._session.wait_policy(self, timeout_s=timeout_s)

    def stop(self) -> bool:
        """Request a clean stop of this policy run."""
        if self._arm is not None:
            return self._arm.stop_policy(self)
        if self._session is None:
            raise ArmConnectionError("PolicyHandle is not bound to an active session")
        return self._session.stop_policy(self)


def _checked_float_vec(raw: Any, expected_len: int) -> list[float] | None:
    if raw is None or not isinstance(raw, (list, tuple)):
        return None
    if len(raw) != expected_len:
        return None
    res: list[float] = []
    for x in raw:
        if x is None or isinstance(x, bool):
            return None
        try:
            xf = float(x)
            if not math.isfinite(xf):
                return None
            res.append(xf)
        except (ValueError, TypeError, OverflowError):
            return None
    return res


@dataclass
class TcpPose:
    """End-effector pose in arm base frame (metres and radians / quaternion [w, x, y, z])."""

    xyz_m: list[float]
    rpy_rad: list[float] | None = None
    quat_wxyz: list[float] | None = None

    @classmethod
    def from_dict(cls, d: dict) -> TcpPose:
        if not isinstance(d, dict):
            raise ValueError(f"tcp pose must be a dict, got {d!r}")
        xyz = _checked_float_vec(d.get("xyz_m"), 3)
        if xyz is None:
            raise ValueError("invalid xyz_m vector")
        return cls(
            xyz_m=xyz,
            rpy_rad=_checked_float_vec(d.get("rpy_rad"), 3),
            quat_wxyz=_checked_float_vec(d.get("quat_wxyz"), 4),
        )

    def to_dict(self) -> dict:
        return {
            "xyz_m": self.xyz_m,
            "rpy_rad": self.rpy_rad,
            "quat_wxyz": self.quat_wxyz,
        }

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)

    def get(self, item: str, default: Any = None) -> Any:
        return getattr(self, item, default)

    def __contains__(self, item: str) -> bool:
        return hasattr(self, item) and getattr(self, item) is not None


@dataclass
class GripperStatus:
    """Gripper state reported by armd."""

    joint: int
    rad: float
    fraction: float
    opening_m: float | None = None
    stalled: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> GripperStatus:
        if not isinstance(d, dict):
            raise ValueError(f"gripper status must be a dict, got {d!r}")
        joint = _req_int(d.get("joint"), "joint")
        rad = _req_float(d.get("rad"), "rad")
        fraction = _req_float(d.get("fraction"), "fraction")
        return cls(
            joint=joint,
            rad=rad,
            fraction=fraction,
            opening_m=_opt_float(d.get("opening_m")),
            stalled=bool(d.get("stalled", False)),
        )

    def to_dict(self) -> dict:
        return {
            "joint": self.joint,
            "rad": self.rad,
            "fraction": self.fraction,
            "opening_m": self.opening_m,
            "stalled": self.stalled,
        }

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)

    def get(self, item: str, default: Any = None) -> Any:
        return getattr(self, item, default)

    def __contains__(self, item: str) -> bool:
        return hasattr(self, item)


@dataclass
class ArmStatus:
    """One ``ArmObservation`` as emitted by armd (REST ``GET /api/v1/observation`` or WS telemetry)."""

    timestamp: float  # seconds since armd start
    positions: list[float]
    velocities: list[float]
    torques: list[float]
    temperatures: list[float]
    is_torqued: bool
    safety_state: str  # Booting | Idle | Armed | Moving | EStop | Fault
    epoch_id: int
    fault_reason: str | None = None
    fault_detail: Any = None
    gravity_compensated: bool = False
    gravity_torques: list[float] = field(default_factory=list)
    driver_capabilities: dict = field(default_factory=dict)
    enable_state: str = "Unknown"
    feedback_age_ms: list[int | None] = field(default_factory=list)
    disable_pending: bool = False
    feedback_valid: bool = False
    commanded_positions: list[float] = field(default_factory=list)  # empty on armd without the field
    action: ActionStatus | None = None
    previous_action: ActionStatus | None = None
    fault: dict | None = None  # {"code", "message", "recoverable"} (capability fault_codes)
    residual_torques: list[float] | None = None  # capability residual_torques
    loads: list[float] | None = None
    collision: dict | None = None  # capability collision_guard; None while the guard is off or unavailable
    motion_limit: dict | None = None  # capability servo_guard: {"reason", "joint", "since_ms"} or None
    gripper_zero: dict | None = None  # capability gripper_zero: {"state", "j7", "offset_rad"}
    tcp: TcpPose | None = None
    gripper: GripperStatus | None = None
    policy: Optional[dict] = None
    boot_id: str | None = None

    @classmethod
    def from_dict(cls, d: dict) -> ArmStatus:
        name, reason, detail = _parse_safety_state(d.get("safety_state"))
        timestamp = _checked_finite_float(
            d.get("timestamp") if d.get("timestamp") is not None else 0.0,
            "timestamp",
        )
        tcp = None
        if isinstance(d.get("tcp"), dict):
            try:
                tcp = TcpPose.from_dict(d["tcp"])
            except (TypeError, ValueError) as exc:
                log.debug("ignoring malformed tcp payload: %s", exc)
                tcp = None

        gripper = None
        if isinstance(d.get("gripper"), dict):
            try:
                gripper = GripperStatus.from_dict(d["gripper"])
            except (TypeError, ValueError) as exc:
                log.debug("ignoring malformed gripper payload: %s", exc)
                gripper = None

        return cls(
            timestamp=timestamp,
            positions=_checked_float_seq(d.get("positions"), "positions"),
            velocities=_checked_float_seq(d.get("velocities"), "velocities"),
            torques=_checked_float_seq(d.get("torques"), "torques"),
            temperatures=_checked_float_seq(d.get("temperatures"), "temperatures"),
            is_torqued=bool(d.get("is_torqued", False)),
            safety_state=name,
            epoch_id=int(d.get("epoch_id", 0)),
            fault_reason=reason,
            fault_detail=detail,
            gravity_compensated=bool(d.get("gravity_compensated", False)),
            gravity_torques=_checked_float_seq(d.get("gravity_torques"), "gravity_torques"),
            driver_capabilities=dict(d.get("driver_capabilities") or {}),
            enable_state=str(d.get("enable_state", "Unknown")),
            feedback_age_ms=list(d.get("feedback_age_ms") or []),
            disable_pending=bool(d.get("disable_pending", False)),
            feedback_valid=bool(d.get("feedback_valid", False)),
            commanded_positions=_checked_float_seq(d.get("commanded_positions"), "commanded_positions"),
            action=ActionStatus.from_dict(d["action"]) if isinstance(d.get("action"), dict) else None,
            previous_action=(
                ActionStatus.from_dict(d["previous_action"]) if isinstance(d.get("previous_action"), dict) else None
            ),
            fault=dict(d["fault"]) if isinstance(d.get("fault"), dict) else None,
            residual_torques=(
                _checked_float_seq(d["residual_torques"], "residual_torques")
                if isinstance(d.get("residual_torques"), list)
                else None
            ),
            loads=_loads_seq(d.get("loads")),
            collision=dict(d["collision"]) if isinstance(d.get("collision"), dict) else None,
            motion_limit=dict(d["motion_limit"]) if isinstance(d.get("motion_limit"), dict) else None,
            gripper_zero=dict(d["gripper_zero"]) if isinstance(d.get("gripper_zero"), dict) else None,
            tcp=tcp,
            gripper=gripper,
            policy=dict(d["policy"]) if isinstance(d.get("policy"), dict) else None,
            boot_id=(
                d["boot_id"] if isinstance(d.get("boot_id"), str) and d["boot_id"] else None
            ),
        )

    @property
    def e_stopped(self) -> bool:
        return self.safety_state == "EStop"

    @property
    def faulted(self) -> bool:
        return self.safety_state == "Fault"

    @property
    def is_stopped(self) -> bool:
        """EStop or Fault: motion is rejected until ``clear_fault``."""
        return self.safety_state in ("EStop", "Fault")

    @property
    def is_operational(self) -> bool:
        """Armed or Moving: motion commands can be accepted."""
        return self.safety_state in ("Armed", "Moving")

    @property
    def joint_positions(self) -> list[float]:
        return self.positions

    @property
    def fault_code(self) -> str | None:
        """armd's fault code (``fault.code``), or None (no fault, or armd without fault codes)."""
        return self.fault.get("code") if self.fault else None

    @property
    def recoverable(self) -> bool:
        """armd marks the fault as safe to clear automatically (``fault.recoverable``)."""
        return bool(self.fault and self.fault.get("recoverable") is True)


ArmObservation = ArmStatus


@dataclass
class JointLimit:
    name: str
    min_position: float
    max_position: float
    max_velocity: float
    max_acceleration: float


_ACTIVE_TOOL_ID_RE = re.compile(r"\A[a-zA-Z0-9_.-]{1,64}\Z")
_ACTIVE_TOOL_KINDS = frozenset(("gripper", "suction", "screwdriver"))
_ACTIVE_TOOL_DIGEST_RE = re.compile(r"\Av1:[0-9a-f]{64}\Z")
_ACTIVE_TOOL_PACK_DIGEST_RE = re.compile(r"\Asha256:[0-9a-f]{64}\Z")
_MAX_TCP_OFFSET_NORM_M = 0.30


def _parse_model_joint_map(raw: Any) -> list[dict]:
    """Parse ``model_joint_map`` fail-closed without dropping null or malformed slots."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        log.warning("ignoring invalid model_joint_map in observation schema: expected list")
        return []
    out: list[dict] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            log.warning(
                "ignoring invalid model_joint_map in observation schema: slot %d is %s",
                idx,
                type(item).__name__,
            )
            return []
        raw_s = item.get("sign")
        raw_o = item.get("offset_rad")
        if (
            _is_bool(raw_s)
            or _is_bool(raw_o)
            or not isinstance(raw_s, numbers.Real)
            or not isinstance(raw_o, numbers.Real)
        ):
            log.warning("ignoring invalid model_joint_map in observation schema: slot %d has non-numeric field", idx)
            return []
        try:
            s = float(raw_s)
            o = float(raw_o)
        except (TypeError, ValueError, OverflowError):
            log.warning("ignoring invalid model_joint_map in observation schema: slot %d has non-numeric field", idx)
            return []
        if s not in (1.0, -1.0) or not math.isfinite(o):
            log.warning("ignoring invalid model_joint_map in observation schema: slot %d out of range", idx)
            return []
        out.append(dict(item))
    return out


@dataclass
class ActiveTool:
    """Active end-effector identity and TCP metadata from ``GET /api/v1/observation/schema``."""

    schema_version: int
    id: str
    is_stock: bool
    kind: str
    tcp_offset_m: tuple[float, float, float]
    config_digest: str
    pack_digest: str | None = None
    commissioning_required: bool = False

    def to_dict(self) -> dict:
        offset = list(self.tcp_offset_m) if isinstance(self.tcp_offset_m, tuple) else self.tcp_offset_m
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "is_stock": self.is_stock,
            "kind": self.kind,
            "tcp_offset_m": offset,
            "config_digest": self.config_digest,
            "pack_digest": self.pack_digest,
            "commissioning_required": self.commissioning_required,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ActiveTool:
        if not isinstance(d, dict):
            raise ValueError(f"active_tool must be a dict, got {type(d).__name__}")
        if "schema_version" not in d:
            raise ValueError("active_tool.schema_version is required")
        raw_sv = d.get("schema_version")
        if _is_bool(raw_sv) or not isinstance(raw_sv, numbers.Integral):
            raise ValueError(f"active_tool.schema_version must be an integer, got {raw_sv!r}")
        schema_version = int(raw_sv)
        if schema_version != 1:
            raise ValueError(f"unsupported active_tool.schema_version: {schema_version!r} (expected 1)")

        raw_id = d.get("id")
        if not isinstance(raw_id, str) or raw_id in (".", "..") or not _ACTIVE_TOOL_ID_RE.fullmatch(raw_id):
            raise ValueError(
                f"active_tool.id must be 1..64 chars of [a-zA-Z0-9_.-] and not '.' or '..', got {raw_id!r}"
            )
        tool_id = raw_id

        raw_kind = d.get("kind")
        if not isinstance(raw_kind, str) or raw_kind not in _ACTIVE_TOOL_KINDS:
            raise ValueError(
                f"active_tool.kind must be one of {sorted(_ACTIVE_TOOL_KINDS)}, got {raw_kind!r}"
            )
        kind = raw_kind

        raw_is_stock = d.get("is_stock")
        if not isinstance(raw_is_stock, bool):
            raise ValueError(f"active_tool.is_stock must be a bool, got {raw_is_stock!r}")
        is_stock = raw_is_stock

        raw_commissioning = d.get("commissioning_required")
        if not isinstance(raw_commissioning, bool):
            raise ValueError(
                f"active_tool.commissioning_required must be a bool, got {raw_commissioning!r}"
            )
        commissioning_required = raw_commissioning

        raw_offset = d.get("tcp_offset_m")
        if not isinstance(raw_offset, (list, tuple)) or len(raw_offset) != 3:
            raise ValueError(f"active_tool.tcp_offset_m must have 3 floats, got {raw_offset!r}")
        parsed_offset: list[float] = []
        for idx, comp in enumerate(raw_offset):
            if _is_bool(comp) or not isinstance(comp, numbers.Real):
                raise ValueError(f"active_tool.tcp_offset_m[{idx}] must be numeric, got {comp!r}")
            parsed_offset.append(_req_float(comp, f"active_tool.tcp_offset_m[{idx}]"))
        tcp_offset_m = (parsed_offset[0], parsed_offset[1], parsed_offset[2])
        norm = math.sqrt(
            tcp_offset_m[0] * tcp_offset_m[0]
            + tcp_offset_m[1] * tcp_offset_m[1]
            + tcp_offset_m[2] * tcp_offset_m[2]
        )
        if norm > _MAX_TCP_OFFSET_NORM_M:
            raise ValueError(
                f"|active_tool.tcp_offset_m|={norm:.4f} m exceeds maximum {_MAX_TCP_OFFSET_NORM_M:.2f} m"
            )

        raw_digest = d.get("config_digest")
        if not isinstance(raw_digest, str) or not _ACTIVE_TOOL_DIGEST_RE.fullmatch(raw_digest):
            raise ValueError(
                f"active_tool.config_digest must match ^v1:[0-9a-f]{{64}}$, got {raw_digest!r}"
            )
        config_digest = raw_digest

        raw_pack_digest = d.get("pack_digest")
        if raw_pack_digest is None:
            pack_digest = None
        elif isinstance(raw_pack_digest, str) and _ACTIVE_TOOL_PACK_DIGEST_RE.fullmatch(raw_pack_digest):
            pack_digest = raw_pack_digest
        else:
            raise ValueError(
                f"active_tool.pack_digest must be null or match ^sha256:[0-9a-f]{{64}}$, got {raw_pack_digest!r}"
            )

        if is_stock and (tool_id != "default" or kind != "gripper" or any(c != 0.0 for c in tcp_offset_m)):
            raise ValueError(
                f"active_tool with is_stock=True must have id=='default', kind=='gripper', "
                f"and tcp_offset_m==(0, 0, 0), got id={tool_id!r}, kind={kind!r}, tcp_offset_m={tcp_offset_m!r}"
            )
        if not is_stock and tool_id == "default":
            raise ValueError("active_tool with is_stock=False cannot use reserved id 'default'")

        return cls(
            schema_version=schema_version,
            id=tool_id,
            is_stock=is_stock,
            kind=kind,
            tcp_offset_m=tcp_offset_m,
            config_digest=config_digest,
            pack_digest=pack_digest,
            commissioning_required=commissioning_required,
        )


@dataclass
class ObservationSchema:
    """``GET /api/v1/observation/schema``."""

    dof: int
    joint_names: list[str]
    limits: list[JointLimit]
    fields: list[dict]
    capabilities: dict = field(default_factory=dict)  # empty on armd without capabilities
    speed_cap: dict | None = None
    # armd joint -> URDF angle per arm joint, [{sign, offset_rad}] (model = sign * motor + offset_rad);
    # empty when omitted on armd before 2026-11-12 or malformed (JointMap.from_schema returns None)
    model_joint_map: list[dict] = field(default_factory=list)
    profile_id: str | None = None
    arm_dof: int | None = None
    gripper_joint: int | None = None
    orientation_dof: int | None = None
    gripper_policy: dict | None = None
    feetech_joints: list[dict] | None = None
    servo_max_lead_rad: float | None = None
    active_tool: ActiveTool | None = None
    _has_model_joint_map: bool = field(default=False, repr=False, compare=False)
    _has_active_tool: bool = field(default=False, repr=False, compare=False)
    _active_tool_invalid: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.model_joint_map:
            self._has_model_joint_map = True
        if self.active_tool is not None:
            self._has_active_tool = True

    @property
    def capabilities_version(self) -> int:
        return int(self.capabilities.get("version") or 0)

    def require_grasp_tasks(self) -> None:
        """Raise :class:`UnsupportedError` unless armd reports the top-level ``grasp_tasks: true``."""
        if self.capabilities.get("grasp_tasks") is not True:
            raise UnsupportedError(
                "Grasp tasks need an armd that reports capability 'grasp_tasks'. Update rebot-armd."
            )

    def has(self, capability: str, min_version: int = CAPABILITIES_DEVPLAT) -> bool:
        """``capabilities[capability]`` is true and ``capabilities.version >= min_version``."""
        return self.capabilities_version >= min_version and self.capabilities.get(capability) is True

    @property
    def teach(self) -> dict:
        """``capabilities.teach`` (``{"version", "episodes", "sequences"}``), empty on armd without it."""
        t = self.capabilities.get("teach")
        return dict(t) if isinstance(t, dict) else {}

    def has_teach(self, feature: str) -> bool:
        """``capabilities.teach.version >= 1`` and ``capabilities.teach[feature]`` is true."""
        t = self.teach
        try:
            version = int(t.get("version") or 0)
        except (TypeError, ValueError):
            version = 0
        return version >= TEACH_VERSION and t.get(feature) is True

    def policy_runtime(self) -> Optional[dict]:
        """Return ``capabilities.policy_runtime`` dict when present, else None."""
        pr = self.capabilities.get("policy_runtime")
        return dict(pr) if isinstance(pr, dict) else None

    def has_policy_runtime(self) -> bool:
        """armd reports ``capabilities.policy_runtime``. armd rc12 sends ``{backends, inputs, modes}`` when the
        runtime is compiled in (and no object otherwise); an explicit ``"enabled": false`` also counts as absent."""
        pr = self.policy_runtime()
        return pr is not None and pr.get("enabled", True) is not False

    @classmethod
    def from_dict(cls, d: dict) -> ObservationSchema:
        dof = _strict_int(d["dof"], "observation_schema.dof")
        raw_arm_dof = d.get("arm_dof")
        if raw_arm_dof is not None:
            arm_dof = _strict_int(raw_arm_dof, "observation_schema.arm_dof")
        else:
            arm_dof = 6 if dof == 7 else (dof if dof < 6 else None)

        if "gripper_joint" in d:
            raw_gripper_joint = d["gripper_joint"]
            gripper_joint = (
                _strict_int(raw_gripper_joint, "observation_schema.gripper_joint")
                if raw_gripper_joint is not None
                else None
            )
        else:
            gripper_joint = 6 if dof == 7 and arm_dof != 7 else None

        if gripper_joint is not None and not (0 <= gripper_joint < dof):
            raise ValueError(f"gripper_joint {gripper_joint} out of range for dof={dof}")

        raw_orientation_dof = d.get("orientation_dof")
        if raw_orientation_dof is not None:
            orientation_dof = _strict_int(raw_orientation_dof, "observation_schema.orientation_dof")
        else:
            orientation_dof = 3 if arm_dof == 6 else (2 if arm_dof == 5 else None)

        gripper_policy = dict(d["gripper_policy"]) if isinstance(d.get("gripper_policy"), dict) else None
        profile_id = str(d["profile_id"]) if d.get("profile_id") is not None else None
        feetech_joints = list(d["feetech_joints"]) if isinstance(d.get("feetech_joints"), list) else None
        raw_lead = d.get("servo_max_lead_rad")
        servo_max_lead_rad = float(raw_lead) if raw_lead is not None else None
        has_active_tool = "active_tool" in d
        raw_active_tool = d.get("active_tool")
        active_tool = None
        active_tool_invalid = False
        if has_active_tool:
            if raw_active_tool is None:
                active_tool_invalid = True
            else:
                try:
                    active_tool = ActiveTool.from_dict(raw_active_tool)
                except ValueError as exc:
                    log.warning("ignoring invalid active_tool in observation schema: %s", exc)
                    active_tool = None
                    active_tool_invalid = True

        return cls(
            dof=dof,
            joint_names=list(d.get("joint_names") or []),
            limits=[
                JointLimit(**{k: lim[k] for k in JointLimit.__dataclass_fields__}) for lim in d.get("limits") or []
            ],
            fields=list(d.get("fields") or []),
            capabilities=dict(d.get("capabilities") or {}),
            speed_cap=d.get("speed_cap") if isinstance(d.get("speed_cap"), dict) else None,
            model_joint_map=_parse_model_joint_map(d.get("model_joint_map")),
            profile_id=profile_id,
            arm_dof=arm_dof,
            gripper_joint=gripper_joint,
            orientation_dof=orientation_dof,
            gripper_policy=gripper_policy,
            feetech_joints=feetech_joints,
            servo_max_lead_rad=servo_max_lead_rad,
            active_tool=active_tool,
            _has_model_joint_map="model_joint_map" in d,
            _has_active_tool=has_active_tool,
            _active_tool_invalid=active_tool_invalid,
        )


class PoseList(list):
    """List of saved pose dicts returned by ``GET /api/v1/poses`` with optional ``revision``."""

    def __init__(self, items: Iterable[dict] = (), *, revision: int | None = None) -> None:
        super().__init__(items)
        self.revision = revision


# --------------------------------------------------------------------------- REST client


_is_loopback_url = is_loopback_url  # kept for callers of the old private name


class ArmdClient:
    """Entry point for rebot-armd. Lease-free REST calls plus :meth:`session` for control.

    ``transport`` replaces the HTTP layer (see :mod:`rebot._http`), e.g. an in-process fake in tests.
    Operator auth (rebot-armd >= 1.4.1 started with an operator PIN): ``operator_token`` (default
    ``$REBOT_OPERATOR_TOKEN``) is sent as ``Authorization: Bearer``; :meth:`unlock_operator` obtains one from
    the PIN. ``operator_pin`` additionally unlocks on demand: an ``OPERATOR_REQUIRED`` refusal or an expired
    token unlocks once and the call is sent again; without a token or PIN such calls raise
    :class:`~rebot.errors.OperatorRequired`. Credentials are refused over plaintext ``http://`` to a
    non-loopback host (``INSECURE_TRANSPORT``) unless ``allow_insecure_operator_auth`` (default
    ``$REBOT_ALLOW_INSECURE_OPERATOR_AUTH``). ``auth`` shares an existing :class:`~rebot._auth.OperatorAuth`
    (the one token store; ``operator_pin`` and ``allow_insecure_operator_auth`` are then its own).
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        timeout_sec: float = 5.0,
        transport: _http.Transport | None = None,
        operator_token: str | None = None,
        allow_insecure_operator_auth: bool | None = None,
        operator_pin: str | None = None,
        auth: OperatorAuth | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self._transport = transport
        if operator_token is None:
            operator_token = os.environ.get(TOKEN_ENV) or None
        if allow_insecure_operator_auth is None:
            allow_insecure_operator_auth = insecure_from_env()
        # One token store for REST, the WS sessions and the detector (``auth`` shares an existing one).
        self.auth = auth or OperatorAuth(
            self.base_url,
            pin=operator_pin,
            transport=transport,
            timeout=timeout_sec,
            allow_insecure=bool(allow_insecure_operator_auth),
        )
        if operator_token:
            self.auth.token = operator_token
        self._boot_id: str | None = None

    @property
    def operator_token(self) -> str | None:
        """The operator token sent as ``Authorization: Bearer`` (from ``operator_token``, the environment or
        an unlock); None when not unlocked or expired. Assigning adopts a token obtained elsewhere."""
        return self.auth.token

    @operator_token.setter
    def operator_token(self, value: str | None) -> None:
        self.auth.token = value or None

    @property
    def allow_insecure_operator_auth(self) -> bool:
        return self.auth.allow_insecure

    @allow_insecure_operator_auth.setter
    def allow_insecure_operator_auth(self, value: bool) -> None:
        self.auth.allow_insecure = bool(value)

    def _require_secure_operator_auth(self, url: str | None = None) -> None:
        self.auth.require_secure(url)

    def request(
        self,
        method: str,
        path: str,
        json: Any = None,
        params: dict | None = None,
        timeout: float | None = None,
        headers: dict[str, str] | None = None,
    ):
        """One HTTP call to armd; returns :class:`rebot._http.HttpResponse` (any status but an
        ``OPERATOR_REQUIRED`` 403, which unlocks once with the known PIN or raises
        :class:`~rebot.errors.OperatorRequired`). The operator token rides as ``Authorization: Bearer``."""
        full_url = f"{self.base_url}{path}"
        has_explicit_auth = bool(headers and any(k.lower() == "authorization" for k in headers))
        body = None if json is None else _http.encode_json(json)

        def send(auth_headers: dict) -> _http.HttpResponse:
            req_headers: dict[str, str] = dict(auth_headers)
            if headers:
                req_headers.update(headers)
            return _http.request(
                method,
                full_url,
                json_bytes=body,
                params=params,
                timeout=self.timeout_sec if timeout is None else timeout,
                transport=self._transport,
                headers=req_headers or None,
            )

        return self.auth.call(
            send, f"{method} {path}", url=full_url, extra_auth=has_explicit_auth, body_size=len(body or b"")
        )

    def _auth_request(
        self, method: str, path: str, json_body: dict | None = None, timeout: float | None = None
    ) -> dict:
        res = self.request(method, path, json=json_body, timeout=timeout)
        return auth_reply(res, path)

    # ---- operator unlock (armd operator auth) ---------------------------------

    def auth_status(self) -> dict:
        """``GET /api/v1/auth/status`` (no lease required): ``{auth_enforced, role, expires_in_s}``."""
        return self._auth_request("GET", "/api/v1/auth/status")

    def unlock_operator(self, pin: str | None = None) -> dict:
        """``POST /api/v1/auth/unlock`` with ``{"pin": pin}``; stores returned ``token`` on ``self.operator_token``.

        ``pin`` defaults to ``operator_pin`` given to the client (and replaces it when given)."""
        return self.auth.unlock(pin)

    def lock_operator(self) -> dict:
        """``POST /api/v1/auth/lock`` and clear ``self.operator_token``."""
        return self.auth.lock()

    unlock = unlock_operator  # short aliases
    lock = lock_operator

    def _get(self, path: str, timeout: float | None = None) -> Any:
        res = self.request("GET", path, timeout=timeout)
        _check_observation_unavailable(res)
        res.raise_for_status()
        return res.json()

    def _post(self, path: str, json: Any = None, timeout: float | None = None) -> Any:
        res = self.request("POST", path, json=json, timeout=timeout)
        _check_observation_unavailable(res)
        res.raise_for_status()
        return res.json()

    def get_gripper_calibration(self) -> dict:
        """``GET /api/v1/gripper/calibration`` (no lease required)."""
        return dict(self._get("/api/v1/gripper/calibration") or {})

    def grasp_dry_run(
        self,
        label: str,
        box_norm: Sequence[float],
        frame_id: int | None = None,
        ts_ms: float | None = None,
        overrides: dict | None = None,
        tag: str | None = None,
        timeout: float | None = None,
        task: str | None = None,
        evidence: dict | None = None,
        measurement_ref: str | None = None,
    ) -> tuple[bool, str | None, str | None]:
        """Check grasp reachability over REST (no lease required).

        Predicts refusals from stored task, setup, arm, target geometry, and provider capability;
        does not predict transient outages, ``VISION_BUSY``, or undeclared catalogue properties.
        ``task`` needs ``grasp_tasks``; ``measurement_ref`` needs ``grasp_multiview_evidence``.
        """
        schema = self.get_schema() if (task is not None or measurement_ref is not None) else None
        if task is not None:
            schema.require_grasp_tasks()  # type: ignore[union-attr]
        if measurement_ref is not None:
            require_grasp_multiview_evidence(schema)
        body = build_grasp_body(
            label, box_norm, frame_id=frame_id, ts_ms=ts_ms, overrides=overrides,
            tag=tag, task=task, evidence=evidence, measurement_ref=measurement_ref,
            dry_run=True, include_empty_overrides=True,
        )
        try:
            data = self._post("/api/v1/action/grasp", json=body, timeout=timeout)
        except _http.HttpStatusError as exc:
            data = _json_dict(exc.response)
            if data.get("code") != TASK_UNSUPPORTED:
                raise
        return _dry_run_tuple(data)

    def measure(
        self,
        label: str | None = None,
        min_score: float = 0.3,
        pipelines: Sequence[str] | None = None,
        timeout: float | None = 15.0,
    ) -> MeasureResult:
        """``POST /api/v1/grasp/measure`` (no lease, no motion): a single-view depth-model ESTIMATE.

        armd triggers the detector and the depth model once at the current pose, fits the table in that
        frame (per-frame table calibration) and measures each detection (``label`` case-insensitive,
        ``score >= min_score``). ``pipelines``: None (armd default ``["yolo", "depth"]``) or ``["depth"]``.
        Needs the operator session when armd enforces the PIN (unlocks on demand with a known PIN).

        Accuracy: on the real B601-DM the per-frame table residual was 4-19 mm (median) and a toy
        banana's height read 32-54 mm across 6 views. Verify against an object of known size before
        relying on it; for accurate sizes use :meth:`ArmSession.measure_multiview`.

        Refusals raise :class:`ArmCommandRejected` (``ARM_MOVING`` while the arm moves,
        ``DETECTION_UNAVAILABLE``, ``OPERATOR_REQUIRED``); an armd without the route or with a vision
        provider that cannot run per-request pipelines raises :class:`UnsupportedError`.
        """
        body: dict = {"min_score": check_min_score(min_score)}
        if label is not None:
            if not isinstance(label, str) or not label or len(label) > 128:
                raise ValueError("label must be a non-empty string (at most 128 characters)")
            body["label"] = label
        if pipelines is not None:
            names = sorted(str(p) for p in pipelines)
            if names not in (["depth", "yolo"], ["depth"]):
                raise ValueError('pipelines must be ["yolo", "depth"] or ["depth"]')
            body["pipelines"] = list(pipelines)
        res = self.request("POST", MEASURE_PATH, json=body, timeout=timeout)
        if not res.ok:
            data = _json_dict(res)
            code = data.get("code") or data.get("error")
            if res.status in (404, 405, 501) and not code:
                raise UnsupportedError(f"armd has no {MEASURE_PATH} (HTTP {res.status}); update rebot-armd")
            if code == "UNSUPPORTED":
                raise UnsupportedError(str(data.get("message") or "depth measurement is not supported"))
        _raise_coded(res)
        return MeasureResult.from_dict(_json_dict(res))

    def get_observation(self) -> ArmStatus:
        """``GET /api/v1/observation`` (no lease required)."""
        return ArmStatus.from_dict(self._get("/api/v1/observation"))

    def get_schema(self, timeout: float | None = None) -> ObservationSchema:
        """``GET /api/v1/observation/schema`` (no lease required): DOF, joint names, limits, capabilities."""
        return ObservationSchema.from_dict(self._get("/api/v1/observation/schema", timeout=timeout))

    def require(
        self,
        capability: str,
        what: str,
        schema: ObservationSchema | None = None,
        *,
        min_version: int = CAPABILITIES_DEVPLAT,
    ) -> ObservationSchema:
        """Raise :class:`UnsupportedError` unless armd reports ``capability``."""
        schema = schema or self.get_schema()
        if not schema.has(capability, min_version=min_version):
            ver_hint = (
                f"capabilities version >= {min_version}; " if min_version > 0 else ""
            )
            raise UnsupportedError(
                f"{what} needs an armd that reports capability '{capability}' ({ver_hint}"
                f"this armd reports version {schema.capabilities_version}). "
                "Update rebot-armd."
            )
        return schema

    def require_teach(self, feature: str, what: str, schema: ObservationSchema | None = None) -> ObservationSchema:
        """Raise :class:`UnsupportedError` unless armd reports ``capabilities.teach`` v1 with ``feature``."""
        schema = schema or self.get_schema()
        if not schema.has_teach(feature):
            raise UnsupportedError(
                f"{what} needs an armd that reports capability 'teach' (version >= {TEACH_VERSION}, "
                f"'{feature}': true); this armd reports {schema.teach or 'no teach capability'}. Update rebot-armd."
            )
        return schema

    def _teach_get(self, path: str, params: dict | None = None, timeout: float | None = None) -> Any:
        """GET a teach route; an error reply with a ``code`` raises :class:`ArmCommandRejected`."""
        res = self.request("GET", path, params=params, timeout=timeout)
        _raise_coded(res)
        return res

    # ---- teach v1: sequences, episodes, datasets (REST, no lease) -------------

    def get_sequences(self, schema: ObservationSchema | None = None) -> list[dict]:
        """``GET /api/v1/sequences``: ``[{id, name, description, steps, created_at, updated_at, rev}]``."""
        self.require_teach("sequences", "Sequences", schema)
        data = self._teach_get("/api/v1/sequences").json() or {}
        return list(data.get("sequences") or []) if isinstance(data, dict) else list(data)

    def get_sequence(self, sequence_id: str, schema: ObservationSchema | None = None) -> dict:
        """``GET /api/v1/sequences/<id>`` (``SEQUENCE_NOT_FOUND`` when unknown)."""
        self.require_teach("sequences", "Sequences", schema)
        data = self._teach_get(f"/api/v1/sequences/{_path_id(sequence_id)}").json() or {}
        return dict(data.get("sequence") or data) if isinstance(data, dict) else {}

    def get_episodes(
        self,
        dataset: str | None = None,
        limit: int | None = None,
        before: str | None = None,
        schema: ObservationSchema | None = None,
    ) -> list[dict]:
        """``GET /api/v1/episodes``: sidecars (id, dataset, task, source, outcome, duration_s, ...) + ``stale``."""
        self.require_teach("episodes", "Episodes", schema)
        params: dict = {}
        if dataset is not None:
            params["dataset"] = str(dataset)
        if limit is not None:
            params["limit"] = int(limit)
        if before is not None:
            params["before"] = str(before)
        data = self._teach_get("/api/v1/episodes", params=params or None).json() or {}
        return list(data.get("episodes") or []) if isinstance(data, dict) else list(data)

    def get_episode(self, episode_id: str, schema: ObservationSchema | None = None) -> dict:
        """``GET /api/v1/episodes/<id>``: the episode's sidecar."""
        self.require_teach("episodes", "Episodes", schema)
        data = self._teach_get(f"/api/v1/episodes/{_path_id(episode_id)}").json() or {}
        return dict(data.get("episode") or data) if isinstance(data, dict) else {}

    def get_episode_data(
        self, episode_id: str, timeout: float = 60.0, schema: ObservationSchema | None = None
    ) -> bytes:
        """``GET /api/v1/episodes/<id>/data``: the episode's parquet file (bytes)."""
        self.require_teach("episodes", "Episodes", schema)
        return self._teach_get(f"/api/v1/episodes/{_path_id(episode_id)}/data", timeout=timeout).body

    def get_datasets(self, schema: ObservationSchema | None = None) -> list[dict]:
        """``GET /api/v1/datasets``: ``[{name, episodes, duration_s, bytes}]``."""
        self.require_teach("episodes", "Datasets", schema)
        data = self._teach_get("/api/v1/datasets").json() or {}
        return list(data.get("datasets") or []) if isinstance(data, dict) else list(data)

    def import_episode(self, parquet: bytes, sidecar: dict, timeout: float = 60.0) -> dict:
        """``POST /api/v1/episodes/import`` (multipart: ``parquet`` + ``sidecar``): ``{id}``.

        armd validates joint names/order, units (rad), finite values, soft limits, length and the capture-time
        joint zero; a refusal raises :class:`ArmCommandRejected` with code ``IMPORT_INVALID`` (``raw["reason"]``).
        """
        self.require_teach("episodes", "Importing episodes")
        boundary = "rebot-" + os.urandom(12).hex()
        name = str(sidecar.get("id") or "episode")
        parts = [
            ("parquet", f"{name}.parquet", "application/octet-stream", bytes(parquet)),
            ("sidecar", f"{name}.json", "application/json", json.dumps(sidecar, allow_nan=False).encode("utf-8")),
        ]
        body = bytearray()
        for field_name, filename, ctype, content in parts:
            body += (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\n"
                f"Content-Type: {ctype}\r\n\r\n"
            ).encode("utf-8")
            body += content + b"\r\n"
        body += f"--{boundary}--\r\n".encode("utf-8")
        headers = {"Accept": "application/json", "Content-Type": f"multipart/form-data; boundary={boundary}"}
        res = self.auth.call(
            lambda auth_headers: (self._transport or _http.default_transport)(
                "POST", f"{self.base_url}/api/v1/episodes/import", bytes(body), {**headers, **auth_headers}, timeout
            ),
            "POST /api/v1/episodes/import",
            url=f"{self.base_url}/api/v1/episodes/import",
            body_size=len(body),
        )
        _raise_coded(res)
        return _json_dict(res)

    def get_poses_state(self) -> dict:
        """``GET /api/v1/poses`` (capability ``poses``): full payload (``{poses, revision?}``)."""
        self.require("poses", "Named poses")
        return dict(self._get("/api/v1/poses") or {})

    def get_poses(self) -> PoseList:
        """``GET /api/v1/poses`` (capability ``poses``): ``[{name, positions, tcp, saved_at_ms}]`` (with ``.revision``)."""
        data = self.get_poses_state()
        rev = data.get("revision")
        poses_rev = rev if isinstance(rev, int) and not isinstance(rev, bool) else None
        return PoseList(data.get("poses") or [], revision=poses_rev)

    def get_keepout(self) -> dict:
        """``GET /api/v1/workspace/keepout`` (capability ``keepout``): ``{boxes, source}``."""
        self.require("keepout", "Keep-out boxes")
        return dict(self._get("/api/v1/workspace/keepout") or {})

    def get_collision_guard(self) -> dict:
        """``GET /api/v1/safety/collision`` (capability ``collision_guard``): effective guard configuration."""
        self.require("collision_guard", "The collision guard")
        return dict(self._get("/api/v1/safety/collision") or {})

    def get_safety_describe(self) -> dict:
        """``GET /api/v1/safety/describe`` (capability ``safety_describe``): stops, faults, limits, timing, hardware."""
        self.require("safety_describe", "The safety description")
        return dict(self._get("/api/v1/safety/describe") or {})

    def get_tick_stats(self) -> dict:
        """``GET /api/v1/diagnostics/tick`` (capability ``tick_stats``): control-loop timing."""
        self.require("tick_stats", "Tick statistics")
        return dict(self._get("/api/v1/diagnostics/tick") or {})

    def motor_scan(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """``GET /api/v1/commissioning/motor_scan`` (no lease): read-only motor identity scan."""
        res = self.request("GET", "/api/v1/commissioning/motor_scan", timeout=timeout)
        if not res.ok:
            data = _json_dict(res)
            code = str(data.get("code") or data.get("error") or "").upper()
            if res.status in (404, 405, 501) or code == "UNSUPPORTED":
                msg = str(
                    data.get("message")
                    or data.get("error")
                    or res.text[:200].strip()
                    or f"armd does not support /api/v1/commissioning/motor_scan (HTTP {res.status}); update rebot-armd"
                )
                raise UnsupportedError(msg)
            _raise_coded(res)
        data = res.json()
        return dict(data) if isinstance(data, dict) else {}

    # ---- sandbox management (lease-free HTTP endpoints on armd) ------------

    def _sandbox_request(
        self,
        method: str,
        path: str,
        json_body: dict | None = None,
        timeout: float | None = None,
        *,
        allow_not_found: bool = False,
        bad_request_code: str = "INVALID_SANDBOX_PACK",
    ) -> dict:
        res = self.request(method, path, json=json_body, timeout=timeout)
        if res.status_code >= 400:
            _check_observation_unavailable(res)
            msg = res.text[:200].strip() or f"HTTP {res.status_code}"
            body: Any = None
            try:
                body = res.json()
                if isinstance(body, dict):
                    msg = str(body.get("message") or body.get("error") or msg)
            except ValueError:
                pass
            raw_code = body.get("code") if isinstance(body, dict) else None
            explicit_code = raw_code.strip() if isinstance(raw_code, str) and raw_code.strip() else None
            if isinstance(body, dict) and "sim_url" in body:
                upstream_code = explicit_code or ("SIM_TIMEOUT" if res.status_code == 504 else "SIM_UPSTREAM_ERROR")
                raise ArmCommandRejected({"code": upstream_code, "message": msg, "status": res.status_code})
            if res.status_code in (405, 501):
                raise UnsupportedError(f"armd does not support {path} (HTTP {res.status_code}); update rebot-armd")
            if res.status_code == 404:
                if allow_not_found and isinstance(body, dict):
                    if explicit_code:
                        raise ArmCommandRejected({"code": explicit_code, "message": msg, "status": res.status_code})
                    err_str = str(body.get("message") or body.get("error") or "").strip()
                    if err_str and err_str.lower() not in (
                        "not found",
                        "404 not found",
                        "page not found",
                        "route not found",
                    ):
                        raise ArmCommandRejected(
                            {"code": "SANDBOX_NOT_FOUND", "message": msg, "status": res.status_code}
                        )
                raise UnsupportedError(f"armd does not support {path} (HTTP {res.status_code}); update rebot-armd")
            code_map = {
                400: bad_request_code,
                413: "SANDBOX_TOO_LARGE",
                422: bad_request_code,
                429: "SANDBOX_BUSY",
                504: "SIM_TIMEOUT",
            }
            code = explicit_code or code_map.get(res.status_code, "SANDBOX_ERROR")
            raise ArmCommandRejected({"code": code, "message": msg, "status": res.status_code})
        if not (200 <= res.status_code < 300):
            raise ArmCommandRejected(
                {
                    "code": "INVALID_RESPONSE",
                    "message": f"unexpected HTTP {res.status_code} from {path}",
                    "status": res.status_code,
                }
            )
        try:
            data = res.json()
        except ValueError:
            raise ArmCommandRejected(
                {
                    "code": "INVALID_RESPONSE",
                    "message": f"invalid JSON response from {path}",
                    "status": res.status_code,
                }
            ) from None
        if not isinstance(data, dict):
            raise ArmCommandRejected(
                {
                    "code": "INVALID_RESPONSE",
                    "message": f"expected JSON object from {path}",
                    "status": res.status_code,
                }
            )
        return dict(data)

    def get_sandbox_catalog(self) -> dict:
        """``GET /api/v1/sandbox/catalog`` (no lease required)."""
        return self._sandbox_request("GET", "/api/v1/sandbox/catalog", allow_not_found=False)

    def get_sandbox_state(self, *, timeout: float = 15.0) -> dict:
        """``GET /api/v1/sandbox/state`` (no lease required)."""
        return self._sandbox_request("GET", "/api/v1/sandbox/state", timeout=timeout, allow_not_found=False)

    def get_sandbox_bundle(self) -> dict:
        """``GET /api/v1/sandbox/bundle`` (no lease required)."""
        return self._sandbox_request("GET", "/api/v1/sandbox/bundle", allow_not_found=False)

    def upload_sandbox_pack(
        self,
        kind: str,
        files: dict[str, Any],
        pack_id: str | None = None,
        timeout: float = 30.0,
    ) -> dict:
        """Upload a scene, tool, or ONNX policy pack to armd's sandbox store."""
        import base64
        import binascii

        paths = {
            "scene": "/api/v1/sandbox/scenes",
            "tool": "/api/v1/sandbox/tools",
            "policy": "/api/v1/sandbox/policies",
        }
        if kind not in paths:
            raise ValueError(f"Unsupported sandbox pack kind {kind!r}; expected scene, tool, or policy")
        if pack_id is not None:
            if not isinstance(pack_id, str) or not SANDBOX_PACK_ID_RE.fullmatch(pack_id):
                raise ValueError(f"Invalid pack_id {pack_id!r}; expected {SANDBOX_PACK_ID_RE.pattern}")
        if not isinstance(files, dict) or not (1 <= len(files) <= SANDBOX_MAX_FILES):
            raise ValueError(f"files must be a non-empty mapping with at most {SANDBOX_MAX_FILES} entries")

        validated_keys: list[str] = []
        for rel in files:
            validated_keys.append(validate_sandbox_rel_path(rel))
        check_sandbox_path_tree_conflicts(validated_keys)

        remaining = SANDBOX_MAX_TOTAL_BYTES
        est_wire_bytes = 24 + (len(pack_id) + 12 if pack_id else 0)
        encoded_files: dict[str, dict[str, str]] = {}
        for rel, val in files.items():
            if isinstance(val, (bytes, bytearray)):
                if len(val) > remaining:
                    raise ValueError(f"sandbox pack exceeds {SANDBOX_MAX_TOTAL_BYTES} byte limit")
                raw_bytes = bytes(val)
                b64 = base64.b64encode(raw_bytes).decode("ascii")
            elif isinstance(val, str):
                raw_bytes = _encode_utf8_bounded(val, rel, remaining)
                b64 = base64.b64encode(raw_bytes).decode("ascii")
            elif isinstance(val, dict):
                enc = str(val.get("encoding") or "").lower()
                data = val.get("data")
                if enc == "base64" and isinstance(data, str):
                    max_b64_compact = ((remaining + 2) // 3) * 4 if remaining > 0 else 0
                    compact = data.strip()
                    if len(compact) > max_b64_compact:
                        raise ValueError(f"sandbox pack exceeds {SANDBOX_MAX_TOTAL_BYTES} byte limit")
                    try:
                        raw_bytes = base64.b64decode(compact, validate=True)
                    except (binascii.Error, ValueError) as exc:
                        raise ValueError(f"files[{rel!r}] has invalid base64 payload: {exc}") from None
                    if len(raw_bytes) > remaining:
                        raise ValueError(f"sandbox pack exceeds {SANDBOX_MAX_TOTAL_BYTES} byte limit")
                    b64 = compact
                elif enc in ("utf8", "utf-8") and isinstance(data, str):
                    raw_bytes = _encode_utf8_bounded(data, rel, remaining)
                    b64 = base64.b64encode(raw_bytes).decode("ascii")
                else:
                    raise ValueError(f"Invalid wire file descriptor for {rel!r}")
            else:
                raise ValueError(f"Unsupported file content type for {rel!r}: {type(val).__name__}")
            remaining -= len(raw_bytes)
            est_wire_bytes += len(rel) + 48 + len(b64)
            if est_wire_bytes > SANDBOX_MAX_WIRE_BYTES:
                raise ValueError(f"serialized sandbox pack exceeds {SANDBOX_MAX_WIRE_BYTES} byte limit")
            encoded_files[rel] = {"encoding": "base64", "data": b64}

        payload: dict[str, Any] = {"files": encoded_files}
        if pack_id:
            payload["id"] = pack_id
        if len(json.dumps(payload).encode("utf-8")) > SANDBOX_MAX_WIRE_BYTES:
            raise ValueError(f"serialized sandbox pack exceeds {SANDBOX_MAX_WIRE_BYTES} byte limit")
        return self._sandbox_request(
            "POST",
            paths[kind],
            payload,
            timeout=timeout,
            allow_not_found=False,
            bad_request_code="INVALID_SANDBOX_PACK",
        )

    def activate_sandbox(
        self,
        mode: str,
        *,
        scene: str | None = None,
        tool: str | None = None,
        policy: str | None = None,
        seed: int | None = None,
        auto_start_policy: bool | None = None,
        timeout: float = 15.0,
    ) -> dict:
        """``POST /api/v1/sandbox/activate``: switch mode (``none`` | ``wasm`` | ``sim``) and active packs."""
        if mode not in ("none", "wasm", "sim"):
            raise ValueError(f"Unsupported sandbox mode {mode!r}; expected none, wasm, or sim")
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > (1 << 64) - 1:
                raise ValueError(f"seed must be an unsigned 64-bit integer, got {seed!r}")
        if policy == "":
            schema = self.get_schema(timeout=timeout)
            self.require("sandbox_policy_clear", "Clearing active_policy", schema=schema, min_version=0)
        payload: dict[str, Any] = {"mode": mode}
        if auto_start_policy is not None:
            payload["auto_start_policy"] = bool(auto_start_policy)
        if scene is not None:
            payload["scene"] = str(scene)
        if tool is not None:
            payload["tool"] = str(tool)
        if policy is not None:
            payload["policy"] = None if policy == "" else str(policy)
        if seed is not None:
            payload["seed"] = seed
        resp = self._sandbox_request(
            "POST",
            "/api/v1/sandbox/activate",
            payload,
            timeout=timeout,
            allow_not_found=True,
            bad_request_code="INVALID_ARGUMENT",
        )
        if policy == "":
            if "active_policy" not in resp or resp["active_policy"] is not None:
                raise UnsupportedError(
                    f"armd did not clear active_policy (returned {resp.get('active_policy')!r}); update rebot-armd"
                )
        return resp

    def e_stop(self, retries: int = 2) -> dict:
        """``POST /api/v1/safety/e_stop``. Needs no lease; latches EStop and advances the epoch.

        Returns ``{"safety_state": ..., "epoch_id": ...}``.
        """
        last: Exception | None = None
        for _ in range(retries + 1):
            try:
                res = self.request("POST", "/api/v1/safety/e_stop", timeout=min(self.timeout_sec, 1.0))
                res.raise_for_status()
                return res.json()
            except _http.HttpError as exc:
                last = exc
                time.sleep(0.1)
        raise ArmConnectionError(f"E-stop request failed: {last}")

    def session(self, client_id: str | None = None, **kwargs: Any) -> ArmSession:
        """Create (not yet opened) control session. Use as a context manager."""
        return ArmSession(self, client_id=client_id, **kwargs)


def _path_id(value: str) -> str:
    """An id for a URL path segment (ULIDs are 26 Crockford base32 characters)."""
    text = str(value)
    if not text or any(not (c.isalnum() or c in "-_") for c in text):
        raise ValueError(f"invalid id {value!r}")
    return text


def _check_observation_unavailable(res: Any) -> None:
    """Map HTTP 503 ``OBSERVATION_UNAVAILABLE`` to :class:`ObservationUnavailable`."""
    if res.status == 503:
        data = _json_dict(res)
        code = data.get("code") or data.get("error")
        if code == ObservationUnavailable.code:
            raise ObservationUnavailable(str(data.get("message") or ""), raw={**data, "status": res.status})


def _raise_coded(res: Any) -> None:
    """Raise :class:`ArmCommandRejected` for an error reply with a ``code``; other errors as HTTP errors."""
    if res.ok:
        return
    _check_observation_unavailable(res)
    data = _json_dict(res)
    code = data.get("code") or data.get("error")
    if code:
        raise ArmCommandRejected({**data, "code": code, "status": res.status})
    res.raise_for_status()


def _json_dict(response: Any) -> dict:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


YAW_MODES = ("outward",)


def check_yaw_mode(yaw: Optional[str]) -> None:
    """``yaw`` of a Cartesian move: None or ``"outward"``; anything else is a ValueError."""
    if yaw is not None and (not isinstance(yaw, str) or yaw not in YAW_MODES):
        raise ValueError(f'yaw must be "outward" or None, got {type(yaw).__name__}: {yaw!r}')


PATH_MODES = ("linear", "joint")


def check_path_mode(
    path: Optional[str],
    speed_scale: Optional[float] = None,
    linear_speed: Optional[float] = None,
    angular_speed: Optional[float] = None,
) -> Optional[float]:
    """``path`` of a Cartesian move: None, ``"linear"`` or ``"joint"``; returns ``speed_scale`` as float.

    ``speed_scale`` (0.1..1.0) belongs to ``path="joint"``, the m/s and rad/s speeds to the straight line;
    any other combination is a ValueError.
    """
    if path is not None and (not isinstance(path, str) or path not in PATH_MODES):
        raise ValueError(f'path must be "linear", "joint" or None, got {type(path).__name__}: {path!r}')
    if path == "joint":
        if linear_speed is not None or angular_speed is not None:
            raise ValueError('path="joint" takes speed_scale (0.1..1.0), not a speed in m/s or rad/s')
        if speed_scale is None:
            return None
        scale = _checked_finite_float(speed_scale, "speed_scale")
        if not 0.1 <= scale <= 1.0:
            raise ValueError("speed_scale must be within 0.1..1.0")
        return scale
    if speed_scale is not None:
        raise ValueError('speed_scale applies to path="joint" only')
    return None


def _vec(v: Sequence[float] | None, n: int, name: str) -> list[float]:
    if v is None:
        raise ValueError(f"{name} cannot be None; needs {n} values")
    try:
        items = list(v)
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable, got {type(v).__name__}") from exc
    out = [_checked_finite_float(x, f"{name}[{idx}]") for idx, x in enumerate(items)]
    if len(out) != n:
        raise ValueError(f"{name} needs {n} values, got {len(out)}")
    return out


def _put_path(body: dict, path: Optional[str], speed_scale: Optional[float]) -> None:
    if path is not None:
        body["path"] = path
    if speed_scale is not None:
        body["speed_scale"] = speed_scale


def _put_speed(body: dict, linear: float | None, angular: float | None) -> None:
    speed = {}
    for k, v in (("linear", linear), ("angular", angular)):
        if v is not None:
            speed[k] = _checked_finite_float(v, f"speed {k}", positive=True)
    if speed:
        body["speed"] = speed


# --------------------------------------------------------------------------- WS session


def _action_outcome(o: ArmStatus, action_id: int, on_progress: Callable[[ActionStatus], None] | None = None) -> bool:
    """True once armd reports action ``action_id`` ``done``; raises :class:`ActionFailed` when it ended
    ``failed`` / ``cancelled`` or a newer action replaced it. False while it runs."""
    a = o.action
    prev = o.previous_action
    if a is not None and a.id > action_id and prev is not None and prev.id == action_id and prev.terminal:
        a = prev  # replaced (or observations decimated by obs_hz): armd keeps it for 2 s
    if on_progress is not None and a is not None and a.id == action_id:
        on_progress(a)
    if a is not None and a.id == action_id and a.terminal:
        if a.state != "done":
            raise ActionFailed(a.code or a.state.upper(), a.message or "", a, o)
        return True
    if a is not None and a.id > action_id:
        # The observation carries only the latest record: a newer action replaced this one.
        raise ActionFailed("SUPERSEDED", f"replaced by {a.kind} action {a.id}", None, o)
    return False


class _MotionWatch:
    """The armd action a jog / home / unload command created (kinds ``joint_move`` / ``home`` / ``park``).

    The id comes from the command ACK (:meth:`ack`); an ACK without one matches the first action of ``kind`` newer than
    ``baseline`` (the newest action id seen before the command). An armd without action records leaves
    the id unknown and the state-based wait unchanged.
    """

    __slots__ = ("kind", "id", "baseline")

    def __init__(self, kind: str, baseline: int | None) -> None:
        self.kind = kind
        self.id: int | None = None
        self.baseline = baseline

    def ack(self, reply: dict) -> dict:
        aid = reply.get("action_id")
        if isinstance(aid, int) and not isinstance(aid, bool):
            self.id = aid
        return reply

    def known(self, o: ArmStatus) -> bool:
        if self.id is None and self.baseline is not None:
            for a in (o.previous_action, o.action):
                if a is not None and a.id > self.baseline and a.kind == self.kind:
                    self.id = a.id
                    break
        return self.id is not None

    def failed(self, o: ArmStatus) -> None:
        """Raise :class:`ActionFailed` when the action ended ``failed`` / ``cancelled``."""
        if self.known(o):
            _action_outcome(o, self.id)  # type: ignore[arg-type]


class _Pending:
    __slots__ = ("event", "reply", "generation")

    def __init__(self, generation: int | None = None) -> None:
        self.event = threading.Event()
        self.reply: dict | None = None
        self.generation = generation


class ArmSession:
    """One WebSocket connection holding the armd control lease.

    A background thread reads telemetry and replies; another sends heartbeats
    every ``heartbeat_interval`` seconds (armd's own UI uses 150 ms against the
    2500 ms lease timeout). Closing the session releases the lease, and armd
    stops any motion in progress.

    Note: armd's watchdog latches ``Fault(WatchdogTimeout)`` (position held,
    torque on) once no lease owner has renewed it for ``lease_timeout_ms`` while
    the arm is torqued. Call :meth:`unload` before closing if the arm should end
    parked with torque off; otherwise the next session has to ``clear_fault()``
    and ``torque(True)`` before moving.

    ``safe_exit`` controls what leaving the ``with`` block does while the arm is
    torqued (see :meth:`safe_exit`):

    * ``"error"`` (default): on an exception (including ``KeyboardInterrupt``)
      clear a Fault, unload (park at the resting pose, then torque off) with a
      bounded ``safe_exit_timeout``, then release the lease.
    * ``"always"``: do the same on a normal exit too.
    * ``"off"``: only release the lease.

    The outcome is stored in :attr:`safe_exit_outcome`. A latched EStop is never
    cleared automatically, and torque is never disabled away from the resting
    pose (armd refuses that).
    """

    def __init__(
        self,
        client: ArmdClient,
        client_id: str | None = None,
        force: bool = False,
        heartbeat_interval: float = 0.15,
        command_timeout: float = 4.0,
        connect_timeout: float = 5.0,
        safe_exit: str = "error",
        safe_exit_timeout: float = 30.0,
        obs_hz: int | None = None,
        send_timeout: float = 10.0,
    ) -> None:
        if safe_exit not in SAFE_EXIT_POLICIES:
            raise ValueError(f"safe_exit must be one of {SAFE_EXIT_POLICIES}")
        self.client = client
        self.client_id = client_id or f"rebot-companion-{os.getpid()}-{os.urandom(4).hex()}"
        if not 0 < len(self.client_id) <= 128:
            raise ValueError("client_id must be 1..128 characters")
        self.force = force
        self.heartbeat_interval = heartbeat_interval
        self.command_timeout = command_timeout
        self.connect_timeout = connect_timeout
        self.safe_exit_policy = safe_exit
        self.safe_exit_timeout = safe_exit_timeout
        self.safe_exit_outcome: SafeExitOutcome | None = None
        self.obs_hz = None if obs_hz is None else max(1, int(obs_hz))
        self.send_timeout = float(send_timeout)  # bounds one blocking socket send

        self._ws = None
        # Reentrant: _request() holds it while it allocates a request_id, registers the reply and sends,
        # so ids reach armd in increasing order (armd rejects a request_id lower than the last one).
        self._send_lock = threading.RLock()
        self._state = threading.Condition()
        self._pending: dict[tuple[str, int], _Pending] = {}
        self._request_ids = itertools.count(1)
        self._lease_seqs = itertools.count(1)
        self._servo_seq = 0
        self._generation: int | None = None
        self._last_generation = 0  # highest generation granted on this session
        self._epoch: int | None = None
        self._obs: ArmStatus | None = None
        self._obs_rx: float | None = None  # time.monotonic() when self._obs arrived
        self._frames = 0
        self._lease_lost: dict | None = None
        self._servo_error: dict | None = None
        self._closed_reason: str | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._schema: ObservationSchema | None = None
        self._gripper_joint: int | None | object = _GRIPPER_UNSET
        self._last_schema_attempt: float | None = None
        self._unload_pending = False
        self._last_servo: tuple[float, list[float]] | None = None  # (monotonic time, positions)
        self._auth_token: str | None = None  # operator token this socket last adopted (memory only)
        self._auth_seqs = itertools.count(1)
        self._policy_lock = threading.RLock()
        self._active_policy_handle: Optional[PolicyHandle] = None
        self._policy_start_in_flight: bool = False
        self._policy_stop_seq: int = 0
        self._evidence = SessionEvidenceStore()

    # ---- lifecycle -----------------------------------------------------------

    @property
    def ws_url(self) -> str:
        base = self.client.base_url
        if base.startswith("https://"):
            base = "wss://" + base[len("https://") :]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://") :]
        query = f"?obs_hz={self.obs_hz}" if self.obs_hz else ""
        return f"{base}/api/v1/ws{query}"

    def open(self) -> ArmSession:
        if self._ws is not None:
            return self
        ws_url = self.ws_url
        token = getattr(self.client, "operator_token", None)
        if token and hasattr(self.client, "_require_secure_operator_auth"):
            self.client._require_secure_operator_auth(ws_url)
        try:
            # Origin http(s)://<host>:<port> equals Host, which armd's same-origin guard accepts.
            connect_kw: dict[str, Any] = {"timeout": self.connect_timeout, "send_timeout": self.send_timeout}
            if token:
                connect_kw["headers"] = {"Authorization": f"Bearer {token}"}
            self._ws = _ws.connect(ws_url, **connect_kw)
            self._auth_token = token
        except RebotError:
            raise
        except Exception as exc:
            raise ArmConnectionError(f"Cannot open {ws_url}: {exc}") from exc
        with self._state:
            self._closed_reason = None
            self._obs = None
            self._obs_rx = None
            self._lease_lost = None
            self._servo_error = None
            self._evidence.mark_reopened()
        self._stop.clear()
        reader = threading.Thread(target=self._reader, name="armd-ws-reader", daemon=True)
        reader.start()
        self._threads = [reader]
        try:
            obs = self.wait_for_observation(timeout=self.connect_timeout)
            self._check_boot_id(getattr(obs, "boot_id", None))
            if self._schema is None and self._gripper_joint is _GRIPPER_UNSET:
                try:
                    self.schema(timeout=min(self.connect_timeout, 1.5))
                except Exception:
                    pass
            self._acquire_lease()
            heartbeat = threading.Thread(target=self._heartbeat_loop, name="armd-heartbeat", daemon=True)
            heartbeat.start()
            self._threads.append(heartbeat)
        except BaseException:
            self._shutdown()
            raise
        return self

    def _check_boot_id(self, boot_id: str | None) -> None:
        if boot_id is None:
            return
        prev = getattr(self.client, "_boot_id", None)
        if prev is None:
            self.client._boot_id = boot_id
            return
        if boot_id != prev:
            self._evidence.record_restart(prev, boot_id, generation=self._generation, epoch_id=self._epoch)
            raise ArmdRestarted()

    def close(self, release: bool = True) -> None:
        """Release the lease (armd stops motion) and close the socket.

        Releasing the lease cancels a pending unload in armd, so an unload started
        with ``unload(wait=False)`` is waited for first (up to ``safe_exit_timeout``).
        """
        if self._ws is None:
            return
        self._evidence.mark_intentional_close(already_closed=self._closed_reason is not None)
        try:
            if self._unload_pending and self.has_lease:
                try:
                    self._wait_unload(self._frames, self.safe_exit_timeout)
                except ArmdError as exc:
                    _log.warning("Unload started with wait=False did not finish before close: %s", exc)
            if release and self._generation is not None and self._closed_reason is None:
                try:
                    self._request(
                        "lease_released",
                        0,
                        {"type": "release_lease", "client_id": self.client_id, "generation": self._generation},
                        timeout=1.0,
                    )
                except ArmdError:
                    pass  # closing the socket releases the lease on the server side as well
                self._generation = None
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        self._stop.set()
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout=2.0)
        self._threads = []
        self._fail_pending()

    def __enter__(self) -> ArmSession:
        return self.open()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self.safe_exit_policy == "always" or (self.safe_exit_policy == "error" and exc_type is not None):
                self.safe_exit()
        except BaseException as err:  # never mask the original exception
            _log.warning("safe exit failed: %s", err)
        finally:
            self.close()

    def safe_exit(self, timeout: float | None = None) -> SafeExitOutcome:
        """Bring a torqued arm to rest with torque off before the lease is released.

        Steps: if torque is off, nothing to do. A latched EStop is reported and left
        alone. Only recoverable faults are cleared and re-armed (torque on, no motion)
        before running :meth:`unload` with ``timeout`` (default ``safe_exit_timeout``);
        unrecoverable faults and E-stop remain latched and automatic unloading is skipped.
        If armd has no resting-pose profile (``UNSUPPORTED``) the arm stays torqued and
        armd latches ``Fault(WatchdogTimeout)`` once the lease is released; this is
        reported, because torque cannot be disabled away from the resting pose.
        """
        outcome = self._safe_exit(self.safe_exit_timeout if timeout is None else timeout)
        self.safe_exit_outcome = outcome
        (_log.info if outcome.ok else _log.warning)("safe exit: %s %s", outcome.action, outcome.message)
        return outcome

    def _safe_exit(self, timeout: float) -> SafeExitOutcome:
        if self._ws is None or self._closed_reason:
            return SafeExitOutcome("failed", self._closed_reason or "session is not open")
        if not self.has_lease:
            return SafeExitOutcome("no_lease", "control lease not held; cannot unload")
        try:
            obs = self.wait_for_observation(timeout=1.0)
            if not obs.is_torqued:
                return SafeExitOutcome("not_needed", f"torque off ({obs.safety_state})")
            if obs.e_stopped:
                return SafeExitOutcome("estop", "EStop is latched; not cleared automatically, arm left holding")
            if obs.faulted:
                def _is_rec(o: ArmStatus) -> bool:
                    if o.fault is not None:
                        return bool(o.recoverable)
                    if self._schema is not None and self._schema.has("fault_codes"):
                        return False
                    return o.fault_reason in ("WatchdogTimeout", "ControlDeadline", "HandoverUnsettled")

                if not _is_rec(obs):
                    return SafeExitOutcome(
                        "fault",
                        f"Fault ({obs.fault_code or obs.fault_reason or obs.safety_state}) is not recoverable; not cleared automatically, arm left holding",
                    )
                self.clear_fault(
                    obs,
                    recheck=lambda o: o.faulted and not o.e_stopped and _is_rec(o),
                )
                obs = self.wait_for_observation(timeout=1.0)
            if not obs.is_operational:
                self.torque(True)  # re-arm after clear_fault; plans no motion
            self.unload(wait=True, timeout=timeout)
            return SafeExitOutcome("unloaded", "parked at the resting pose, torque off")
        except ArmdError as exc:
            if isinstance(exc, ArmCommandRejected) and exc.code == "UNSUPPORTED":
                return SafeExitOutcome(
                    "unsupported",
                    "armd has no resting-pose profile for automatic unload; arm left torqued and armd "
                    "will latch Fault(WatchdogTimeout) after the lease is released",
                )
            return SafeExitOutcome("failed", str(exc))

    # ---- state ---------------------------------------------------------------

    @property
    def generation(self) -> int | None:
        return self._generation

    @property
    def epoch_id(self) -> int | None:
        return self._epoch

    @property
    def has_lease(self) -> bool:
        return self._generation is not None and self._lease_lost is None

    @property
    def lease_lost(self) -> dict | None:
        """The ``lease_lost`` message (or reject) that ended the lease, if it was lost."""
        return self._lease_lost

    @property
    def closed_reason(self) -> str | None:
        """Why the WebSocket closed, or None while it is open."""
        return self._closed_reason

    def control_snapshot(self, *, baseline_epoch: int | None = None) -> SessionControlSnapshot:
        """Return an immutable snapshot of control state and sticky first-event evidence."""
        with self._state:
            return self._evidence.snapshot_session(self, baseline_epoch=baseline_epoch)

    def consume_servo_error(self) -> dict | None:
        """Atomically return a copy of the pending ``servo_reject`` payload and clear the slot."""
        with self._state:
            err, self._servo_error = self._servo_error, None
        return dict(err) if err is not None else None

    def latest_observation(self) -> ArmStatus | None:
        """Newest observation (None before the first). Raises :class:`ArmConnectionError` once the
        connection has closed: the last frame no longer describes the arm."""
        with self._state:
            if self._closed_reason is not None:
                raise ArmConnectionError(self._closed_reason)
            return self._obs

    def latest_observation_timed(self) -> tuple[float, ArmStatus] | None:
        """``(time.monotonic() at receipt, observation)`` of the newest observation, or None before the
        first. Raises :class:`ArmConnectionError` once the connection has closed."""
        with self._state:
            if self._closed_reason is not None:
                raise ArmConnectionError(self._closed_reason)
            return None if self._obs is None else (self._obs_rx, self._obs)

    def wait_for_observation(self, timeout: float = 2.0) -> ArmStatus:
        """Block until the next telemetry frame arrives; :class:`ArmConnectionError` when closed."""
        with self._state:
            start = self._frames
            if not self._state.wait_for(lambda: self._frames > start or self._closed_reason, timeout):
                raise ArmConnectionError("No telemetry from armd")
            if self._closed_reason is not None:
                raise ArmConnectionError(self._closed_reason)
            return self._obs

    def schema(self, timeout: float | None = None) -> ObservationSchema:
        if self._schema is None:
            try:
                self._schema = self.client.get_schema(timeout=timeout)
                self._last_schema_attempt = None
            except Exception:
                self._last_schema_attempt = time.monotonic()
                raise
        return self._schema

    def set_schema(self, schema: ObservationSchema) -> None:
        self._schema = schema
        self._gripper_joint = schema.gripper_joint
        self._last_schema_attempt = None

    def _cached_gripper_joint(self, pos_len: int | None = None) -> int | None:
        if self._schema is not None:
            return self._schema.gripper_joint
        if self._gripper_joint is not _GRIPPER_UNSET:
            return self._gripper_joint  # type: ignore[return-value]
        obs = None
        try:
            obs = self.latest_observation()
        except ArmConnectionError:
            pass
        if obs is not None:
            if len(obs.positions) == 7:
                return 6
            return None
        if pos_len is not None:
            if pos_len == 7:
                return 6
            return None
        return None

    @property
    def gripper_joint(self) -> int | None:
        if self._schema is not None:
            return self._schema.gripper_joint
        if self._gripper_joint is not _GRIPPER_UNSET:
            return self._gripper_joint  # type: ignore[return-value]
        now = time.monotonic()
        if self._last_schema_attempt is None or (now - self._last_schema_attempt >= _SCHEMA_RETRY_COOLDOWN_S):
            try:
                self._gripper_joint = self.schema(timeout=0.5).gripper_joint
                return self._gripper_joint  # type: ignore[return-value]
            except Exception:
                pass
        return self._cached_gripper_joint()

    # ---- background threads --------------------------------------------------

    def _send(self, message: dict) -> None:
        ws = self._ws
        if ws is None:
            raise ArmConnectionError(self._closed_reason or "session is not open")
        try:
            with self._send_lock:
                ws.send(json.dumps(message, allow_nan=False))
        except _ws.WebSocketClosed as exc:
            raise ArmConnectionError(f"WebSocket closed: {exc}") from exc

    def _reader(self) -> None:
        ws = self._ws
        try:
            while not self._stop.is_set():
                text = ws.recv()
                try:
                    msg = json.loads(text)
                except (TypeError, ValueError):
                    continue
                if isinstance(msg, dict):
                    self._dispatch(msg)
        except _ws.WebSocketClosed as exc:
            reason = f"WebSocket closed ({exc})"
        except Exception as exc:  # protocol error, bad UTF-8, malformed observation, ...
            reason = f"reader failed: {type(exc).__name__}: {exc}"
        else:
            reason = "session closed"
        with self._state:
            self._closed_reason = reason
            self._evidence.record_closed(
                reason, generation=self._generation, epoch_id=self._epoch, expected=self._stop.is_set()
            )
            self._state.notify_all()
        # The session is dead: stop heartbeats and close the socket so armd's lease watchdog takes over
        # instead of a heartbeat thread renewing a lease nobody reads replies for.
        self._stop.set()
        try:
            ws.close()
        except Exception:
            pass
        self._fail_pending()

    def _dispatch(self, msg: dict) -> None:
        kind = msg.get("type")
        with self._state:
            if kind is None:
                if "positions" in msg and "safety_state" in msg:
                    self._obs = ArmStatus.from_dict(msg)
                    self._obs_rx = time.monotonic()
                    self._advance_epoch(self._obs.epoch_id)
                    self._evidence.observe_status(self._obs, generation=self._generation, now=self._obs_rx)
                    self._frames += 1
                    self._state.notify_all()
                return
            if isinstance(msg.get("epoch_id"), int):
                # armd acks persisted commands (poses, keep-out, collision, grasp setup) after the
                # disk write, so an ack can carry an epoch older than telemetry already received.
                self._advance_epoch(msg["epoch_id"])
                self._evidence.observe_epoch(msg["epoch_id"])
            pending: _Pending | None = None
            if kind in ("command_ack", "command_reject"):
                pending = self._pending.pop(("command", msg.get("request_id")), None)
                if kind == "command_reject" and msg.get("code") == "LEASE_LOST":
                    req_gen = pending.generation if pending is not None else None
                    if req_gen is None:
                        req_gen = self._generation
                    self._evidence.record_lease_lost(
                        msg, generation=req_gen, epoch_id=self._epoch, source="ws.command_reject"
                    )
                    self._lease_lost = self._lease_lost or msg
                    if req_gen is None or self._generation == req_gen:
                        self._generation = None
            elif kind in ("lease_granted", "lease_rejected"):
                pending = self._pending.pop(("lease", msg.get("seq")), None)
                gen = msg.get("generation")
                if kind == "lease_granted" and pending is not None and isinstance(gen, int) and gen >= self._last_generation:
                    # Install the generation here, under _state, before the acquire caller wakes:
                    # a lease_lost for this generation can arrive right after the grant, and the
                    # reader must already hold it to apply the loss.
                    self._generation = self._last_generation = gen
                    self._lease_lost = None
                    self._servo_seq = 0
            elif kind == "lease_released":
                pending = self._pending.pop(("lease_released", 0), None)
            elif kind == "auth_ack":
                pending = self._pending.pop(("auth", msg.get("seq")), None)
            elif kind == "lease_lost":
                gen = msg.get("generation")
                if self._generation is not None and (gen is None or gen == self._generation):
                    self._evidence.record_lease_lost(msg, generation=self._generation, epoch_id=self._epoch)
                    self._lease_lost = msg
                    self._generation = None
                    for key in [k for k in self._pending if k[0] == "command"]:
                        p = self._pending.pop(key)
                        p.reply = {"type": "command_reject", "code": "LEASE_LOST", "message": "lease lost", **msg}
                        p.event.set()
            elif kind == "servo_reject":
                self._servo_error = msg
                self._evidence.record_servo_reject(msg, generation=self._generation, epoch_id=self._epoch)
            self._state.notify_all()
        if pending is not None:
            pending.reply = msg
            pending.event.set()

    def _advance_epoch(self, epoch: int) -> None:
        """Epochs only move forward: a delayed message never lowers the epoch (caller holds _state)."""
        if self._epoch is None or epoch > self._epoch:
            self._epoch = epoch

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_interval):
            if self._closed_reason is not None:
                return
            gen, epoch = self._generation, self._epoch
            if gen is None or epoch is None:
                continue
            try:
                self._send(
                    {
                        "type": "heartbeat",
                        "client_id": self.client_id,
                        "generation": gen,
                        "epoch_id": epoch,
                        "timestamp_ms": int(time.time() * 1000),
                    }
                )
            except ArmdError:
                return

    def _fail_pending(self) -> None:
        with self._state:
            pending, self._pending = list(self._pending.values()), {}
        for p in pending:
            p.reply = None
            p.event.set()

    # ---- request/response ----------------------------------------------------

    def _request(self, kind: str, key: Any, message: dict, timeout: float, id_field: str | None = None) -> dict:
        """Send ``message`` and wait for its reply. With ``id_field``, ``key`` is ignored and the next
        request id is allocated under the send lock and written to ``message[id_field]``."""
        raw_gen = message.get("generation")
        req_gen = raw_gen if isinstance(raw_gen, int) and not isinstance(raw_gen, bool) else None
        p = _Pending(generation=req_gen)
        with self._send_lock:
            if id_field is not None:
                key = message[id_field] = next(self._request_ids)
            with self._state:
                if self._closed_reason:
                    raise ArmConnectionError(self._closed_reason)
                self._pending[(kind, key)] = p
            try:
                self._send(message)
            except BaseException:
                with self._state:
                    self._pending.pop((kind, key), None)
                raise
        if not p.event.wait(timeout):
            with self._state:
                self._pending.pop((kind, key), None)
            raise ArmConnectionError(f"No reply to {message.get('type')} within {timeout:.1f}s")
        if p.reply is None:
            raise ArmConnectionError(self._closed_reason or "session closed")
        return p.reply

    def _acquire_lease(self) -> None:
        seq = next(self._lease_seqs)
        reply = self._request(
            "lease",
            seq,
            {"type": "acquire_lease", "seq": seq, "client_id": self.client_id, "force": self.force},
            timeout=self.command_timeout,
        )
        if reply.get("type") != "lease_granted" or not isinstance(reply.get("generation"), int):
            reason = str(reply.get("error", "rejected"))
            extra = f" (retry in {reply['remaining_ms']} ms)" if "remaining_ms" in reply else ""
            raise LeaseError(f"armd rejected the lease: {reason}{extra}", reason=reason, raw=reply)
        with self._state:
            gen = reply["generation"]
            if gen < self._last_generation:  # armd's lease generations only increase
                raise LeaseError("armd answered with an older lease generation", reason="stale", raw=reply)
            if gen == self._last_generation and self._generation != gen:
                # The reader installed this generation and a lease_lost for it arrived since: keep the loss.
                raise LeaseError("Control lease was lost right after it was granted", reason="lost", raw=self._lease_lost or reply)
            if gen > self._last_generation:  # not installed by the reader (older armd reply shape)
                self._generation = self._last_generation = gen
                self._lease_lost = None
                self._servo_seq = 0

    def _check_lease(self) -> int:
        if self._lease_lost is not None:
            raise LeaseError(
                "Control lease was lost"
                + (f" ({self._lease_lost.get('reason')})" if self._lease_lost.get("reason") else ""),
                reason=str(self._lease_lost.get("reason", "lost")),
                raw=self._lease_lost,
            )
        if self._generation is None:
            raise LeaseError("Session does not hold the control lease", reason="not_held")
        if self._epoch is None:
            raise ArmConnectionError("Epoch unknown: no telemetry yet")
        return self._generation

    def command(
        self, path: str, body: dict | None = None, timeout: float | None = None, epoch_id: int | None = None
    ) -> dict:
        """Send one actuator command over the lease-holding socket; returns the ``command_ack``.

        Raises :class:`ArmCommandRejected` on ``command_reject``. A rejected
        ``EPOCH_MISMATCH`` is not retried: the epoch advanced because of an
        e-stop or fault, and the command was issued before it. ``epoch_id`` binds
        the command to that epoch instead of the latest one seen.
        """
        generation = self._check_lease()
        auth = self._operator_auth()
        reply = self._command_once(path, body, timeout, epoch_id, generation)
        if auth is not None and reply.get("type") == "command_reject" and is_operator_required(403, reply):
            # armd refused before doing anything: unlock (PIN known) and send the command once more
            if not auth.has_pin:
                raise auth.required(path, reply)
            auth.unlock()
            reply = self._command_once(path, body, timeout, epoch_id, self._check_lease())
            if reply.get("type") == "command_reject" and is_operator_required(403, reply):
                raise auth.required(path, reply, after_unlock=True)
        if reply.get("type") != "command_ack":
            if reply.get("code") == "LEASE_LOST":
                with self._state:
                    self._evidence.record_lease_lost(
                        reply, generation=generation, epoch_id=self._epoch, source="ws.command_reject"
                    )
                    self._lease_lost = self._lease_lost or reply
                    self._generation = None
                raise LeaseError(reply.get("message", "lease lost"), reason="LEASE_LOST", raw=reply)
            raise ArmCommandRejected(reply)
        return reply

    def _command_once(
        self, path: str, body: dict | None, timeout: float | None, epoch_id: int | None, generation: int
    ) -> dict:
        self.sync_auth()
        return self._request(
            "command",
            None,
            {
                "type": "command",
                "request_id": None,  # allocated under the send lock
                "path": path,
                "body": body or {},
                "generation": generation,
                "epoch_id": self._epoch if epoch_id is None else epoch_id,
                "client_id": self.client_id,
            },
            timeout=timeout or self.command_timeout,
            id_field="request_id",
        )

    def _store_revision(self, get_path: str) -> int | None:
        """``revision`` of the store behind ``get_path`` (armd's GET reply), or None when armd reports none."""
        res = self.client.request("GET", get_path)
        if not res.ok:
            return None
        rev = _json_dict(res).get("revision")
        return rev if isinstance(rev, int) and not isinstance(rev, bool) and rev >= 0 else None

    def config_write(self, path: str, body: dict, get_path: str) -> dict:
        """A persisted configuration write with optimistic concurrency.

        armd with operator auth requires ``expected_revision`` on config writes (poses, keep-out, collision
        guard, gripper calibration; optional for sequences). The current revision is read from ``get_path``
        and sent; on ``POLICY_REVISION_MISMATCH`` (someone else wrote meanwhile) it is read again and the write
        sent once more. When the GET reply has no ``revision`` (older armd) the field is omitted. A caller's own
        ``expected_revision`` in ``body`` is sent unchanged and not retried.
        """
        if "expected_revision" in body:
            return self.command(path, body)
        rev = self._store_revision(get_path)
        if rev is None:
            return self.command(path, body)
        try:
            return self.command(path, {**body, "expected_revision": rev})
        except ArmCommandRejected as exc:
            if exc.code != "POLICY_REVISION_MISMATCH":
                raise
        rev = self._store_revision(get_path)
        return self.command(path, body if rev is None else {**body, "expected_revision": rev})

    def _operator_auth(self) -> OperatorAuth | None:
        auth = getattr(self.client, "auth", None)  # None for stand-in clients without operator auth
        return auth if isinstance(auth, OperatorAuth) else None

    def sync_auth(self, timeout: float | None = None) -> dict | None:
        """Hand the client's current operator token to this socket (``{"type": "auth"}``) when it changed
        since the socket last adopted one (unlock, re-unlock after expiry, lock). Returns the ``auth_ack``
        or None when nothing changed."""
        auth = self._operator_auth()
        if auth is None:
            return None
        auth.ensure_fresh()
        token = auth.token
        if token == self._auth_token:
            return None
        if token:
            auth.require_secure(self.ws_url)
        seq = next(self._auth_seqs)
        reply = self._request(
            "auth", seq, {"type": "auth", "seq": seq, "token": token}, timeout=timeout or self.command_timeout
        )
        self._auth_token = token
        return reply

    # ---- actuator API --------------------------------------------------------

    def torque(self, enable: bool) -> dict:
        """Enable/disable torque.

        armd refuses ``enable=False`` (``ARM_NOT_AT_RESTING_POSE``) unless the arm is
        settled at its resting pose, and in EStop/Fault; use :meth:`unload` to park
        and cut torque in one step.
        """
        return self.command("/api/v1/torque", {"enable": bool(enable)})

    def stop(self) -> dict:
        """Stop the active trajectory/servo stream (decelerate and hold; torque stays on).

        Also cancels a pending unload.
        """
        self._unload_pending = False
        try:
            return self.command("/api/v1/motion/stop")
        except BaseException as exc:
            self._evidence.record_unconfirmed_stop(exc, generation=self._generation, epoch_id=self._epoch)
            raise

    def clear_fault(
        self,
        observation: ArmStatus | None = None,
        recheck: Callable[[ArmStatus], bool] | None = None,
        attempts: int = 3,
    ) -> dict:
        """Clear the EStop/Fault seen in ``observation`` back to Idle (advances the epoch).

        The command carries ``observation.epoch_id`` (default: the latest observation), so armd
        rejects it with ``EPOCH_MISMATCH`` when a newer stop latched after that observation; a
        newer E-stop is never cleared by a stale decision. On ``EPOCH_MISMATCH`` a fresh
        observation is fetched and ``recheck(obs)`` decides whether that new stop may be cleared
        too; without ``recheck`` (or when it says no) the rejection or :class:`ArmFaultError` is
        raised. Call :meth:`torque` (True) before moving again.
        """
        obs = observation or self.latest_observation() or self.wait_for_observation()
        for attempt in range(max(1, int(attempts))):
            try:
                return self.command("/api/v1/safety/clear_fault", epoch_id=obs.epoch_id)
            except ArmCommandRejected as exc:
                if exc.code != "EPOCH_MISMATCH" or recheck is None or attempt == attempts - 1:
                    raise
            obs = self.wait_for_observation(timeout=2.0)
            if not obs.is_stopped:
                return {"type": "command_ack", "safety_state": obs.safety_state, "epoch_id": obs.epoch_id}
            if not recheck(obs):
                raise ArmFaultError(obs, f"a newer {obs.safety_state} latched before clear_fault; not cleared")
        raise AssertionError("unreachable")  # pragma: no cover

    def e_stop(self) -> dict:
        """Emergency stop: sent on this socket and via REST. Neither path requires the lease."""
        try:
            self._send({"type": "estop"})
        except ArmdError:
            pass
        return self.client.e_stop()

    def move_to(
        self,
        target_positions: Sequence[float],
        duration: float | None = None,
        wait: bool = True,
        timeout: float | None = None,
        tolerance: float | Sequence[float | None] | None = None,
    ) -> ArmStatus | None:
        """Plan a quintic trajectory to joint targets (``/api/v1/motion/jog``) and wait for arrival.

        ``duration`` is a request; armd stretches it to respect velocity and
        acceleration limits. Arrival means armd reports the ``joint_move`` action
        ``done``; a ``failed`` / ``cancelled`` action raises :class:`ActionFailed`
        with armd's code (``TORQUE_LIMIT``, ...). An armd without action records:
        state left ``Moving`` and measured positions within ``tolerance``.
        """
        if target_positions is None:
            raise ValueError("target_positions cannot be None")
        try:
            raw_target = list(target_positions)
        except TypeError as exc:
            raise ValueError(f"target_positions must be an iterable, got {type(target_positions).__name__}") from exc
        if not raw_target:
            raise ValueError("target_positions cannot be empty")
        target = []
        for idx, x in enumerate(raw_target):
            target.append(_checked_finite_float(x, f"target_positions[{idx}]"))

        if self._schema is not None and getattr(self._schema, "dof", None) is not None:
            expected_dof = int(self._schema.dof)
            if len(target) != expected_dof:
                raise ValueError(f"target_positions length ({len(target)}) does not match schema DOF ({expected_dof})")
        body: dict = {"target_positions": target}
        if duration is not None:
            body["duration_secs"] = _checked_finite_float(duration, "duration", positive=True)
        watch = self._motion_watch("joint_move")
        frames_at_ack = self._frames_after(lambda: watch.ack(self.command("/api/v1/motion/jog", body)))
        if not wait:
            return None
        return self._wait_motion(frames_at_ack, target, self._timeout_for(duration, timeout), tolerance, watch)

    jog = move_to

    def home(self, duration: float | None = None, wait: bool = True, timeout: float | None = None) -> ArmStatus | None:
        """Move to armd's configured home positions."""
        body = {}
        if duration is not None:
            body["duration_secs"] = _checked_finite_float(duration, "duration", positive=True)
        watch = self._motion_watch("home")
        frames_at_ack = self._frames_after(lambda: watch.ack(self.command("/api/v1/motion/home", body)))
        if not wait:
            return None
        return self._wait_motion(frames_at_ack, None, self._timeout_for(duration, timeout), None, watch)

    def unload(self, wait: bool = True, timeout: float = 30.0) -> ArmStatus | None:
        """Normal unload: return to the resting pose, settle, then cut torque (state ends ``Idle``).

        armd answers ``UNSUPPORTED`` when the follower lacks a resting-pose
        profile or the required feedback. Raises :class:`UnloadFailed` as soon as
        armd reports the motion finished with torque still on (failed torque cut).

        With ``wait=False``, :meth:`close` waits for the unload before releasing
        the lease, because a lease release cancels a pending unload in armd.
        """
        watch = self._motion_watch("park")
        frames_at_ack = self._frames_after(lambda: watch.ack(self.command("/api/v1/motion/unload")))
        self._unload_pending = True
        if not wait:
            return None
        return self._wait_unload(frames_at_ack, timeout, watch)

    def _wait_unload(self, frames_at_ack: int, timeout: float, watch: _MotionWatch | None = None) -> ArmStatus:
        def done(o: ArmStatus) -> bool:
            if not o.is_torqued and o.safety_state == "Idle":
                return True
            if o.is_torqued and o.safety_state == "Armed":
                # armd keeps Moving through the unload and settle phase; Armed with torque
                # on means set_torque(false) failed after the settle (supervisor.rs:1430).
                raise UnloadFailed(o)
            if watch is not None:
                watch.failed(o)  # stopped / superseded park
            return False

        try:
            return self._wait_until(frames_at_ack, done, timeout, "unload to finish")
        finally:
            self._unload_pending = False

    # ---- high-level actions (armd /api/v1/action/*) --------------------------

    def action(self, path: str, body: dict | None = None, timeout: float | None = None) -> ActionResult:
        """Send an action command and block until its record in the observation is terminal.

        armd answers with ``command_ack{action_id, expected_duration_s}`` and reports progress in
        ``observation.action``. Default ``timeout`` is ``2 * expected_duration_s + 5`` capped at
        60 s; on timeout ``stop`` is sent and :class:`MotionTimeout` raised. A ``failed`` or
        ``cancelled`` action raises :class:`ActionFailed` with armd's code. Rejections before
        the action starts (``IK_UNREACHABLE``, ``WORKSPACE_VIOLATION``, ``MOTION_BUSY``, ...)
        raise :class:`ArmCommandRejected`.
        """
        return self._action(path, body, timeout, legacy_wait=None)

    def move_pose(
        self,
        position: Sequence[float],
        rpy: Sequence[float] | None = None,
        quat: Sequence[float] | None = None,
        linear_speed: float | None = None,
        angular_speed: float | None = None,
        tag: str | None = None,
        timeout: float | None = None,
        auto_yaw: Optional[bool] = None,
        yaw: Optional[str] = None,
        path: Optional[str] = None,
        speed_scale: Optional[float] = None,
    ) -> ActionResult:
        """Straight-line Cartesian move of ``end_link`` to ``position`` (m, base frame).

        Orientation: ``rpy`` (rad, URDF fixed-axis ``Rz @ Ry @ Rx``) or ``quat`` ``[w, x, y, z]``;
        neither keeps the current orientation. armd defaults: 0.05 m/s, 0.5 rad/s.
        (:meth:`move_to` is the joint-space jog.)
        ``auto_yaw``: when True on 5-DOF arms (orient_dof=2), armd solves yaw from position.
        ``yaw="outward"``: armd replaces the yaw of the orientation with atan2(y, x) of ``position``
        (roll and pitch kept) and keeps the yaw outward along the path (capability ``yaw_outward``).
        ``path="joint"``: armd solves the IK of the goal and moves in joint space like a named pose; the
        TCP path is not a straight line; ``speed_scale`` 0.1..1.0 (armd default 1.0) instead of m/s
        (capability ``move_path_joint``).
        """
        if auto_yaw is not None and not isinstance(auto_yaw, bool):
            raise ValueError(f"auto_yaw must be bool or None, got {type(auto_yaw).__name__}: {auto_yaw!r}")
        check_yaw_mode(yaw)
        speed_scale = check_path_mode(path, speed_scale, linear_speed, angular_speed)
        if yaw is not None:
            self._require_yaw_outward()
        if path == "joint":
            self._require_move_path_joint()
        if auto_yaw is False:
            auto_yaw = None
        if auto_yaw is not None and getattr(self, "_schema", None) is None:
            now = time.monotonic()
            last_att = getattr(self, "_last_schema_attempt", None)
            if last_att is None or (now - last_att >= _SCHEMA_RETRY_COOLDOWN_S):
                if hasattr(self, "schema") and callable(self.schema):
                    try:
                        self.schema(timeout=1.0)
                    except Exception as exc:
                        log.debug("schema fetch failed: %s", exc)
        caps = getattr(getattr(self, "_schema", None), "capabilities", None) or {}
        has_auto_yaw_cap = bool(isinstance(caps, dict) and caps.get("auto_yaw") is True)
        if not has_auto_yaw_cap:
            if auto_yaw is True:
                raise UnsupportedError("armd does not advertise auto_yaw capability", code="UNSUPPORTED")
        if rpy is not None and quat is not None:
            raise ValueError("give rpy or quat, not both")
        body: dict = {"position": _vec(position, 3, "position")}
        body["orientation"] = (
            {"rpy": _vec(rpy, 3, "rpy")} if rpy is not None else {"quat": _vec(quat, 4, "quat")} if quat else None
        )
        _put_speed(body, linear_speed, angular_speed)
        if tag is not None:
            body["tag"] = str(tag)
        if auto_yaw is not None:
            body["auto_yaw"] = bool(auto_yaw)
        if yaw is not None:
            body["yaw"] = yaw
        _put_path(body, path, speed_scale)
        return self._action("/api/v1/action/move_to", body, timeout, legacy_wait=None)

    def _require_yaw_outward(self) -> None:
        """Raise :class:`UnsupportedError` unless armd advertises capability ``yaw_outward``."""
        if getattr(self, "_schema", None) is None and callable(getattr(self, "schema", None)):
            try:
                self.schema(timeout=1.0)
            except Exception as exc:
                log.debug("schema fetch failed: %s", exc)
        caps = getattr(getattr(self, "_schema", None), "capabilities", None) or {}
        if not (isinstance(caps, dict) and caps.get("yaw_outward") is True):
            raise UnsupportedError(
                'armd does not advertise the yaw_outward capability; update rebot-armd to use yaw="outward"',
                code="UNSUPPORTED",
            )

    def _require_move_path_joint(self) -> None:
        """Raise :class:`UnsupportedError` unless armd advertises capability ``move_path_joint``."""
        if getattr(self, "_schema", None) is None and callable(getattr(self, "schema", None)):
            try:
                self.schema(timeout=1.0)
            except Exception as exc:
                log.debug("schema fetch failed: %s", exc)
        caps = getattr(getattr(self, "_schema", None), "capabilities", None) or {}
        if not (isinstance(caps, dict) and caps.get("move_path_joint") is True):
            raise UnsupportedError(
                'armd does not advertise the move_path_joint capability; update rebot-armd to use path="joint"',
                code="UNSUPPORTED",
            )

    def move_relative(
        self,
        frame: str = "base",
        d: Sequence[float] = (0.0, 0.0, 0.0),
        dyaw: float | None = None,
        dpitch: float | None = None,
        droll: float | None = None,
        level: bool | None = None,
        linear_speed: float | None = None,
        angular_speed: float | None = None,
        tag: str | None = None,
        timeout: float | None = None,
        yaw: Optional[str] = None,
        path: Optional[str] = None,
        speed_scale: Optional[float] = None,
    ) -> ActionResult:
        """Relative Cartesian move in ``frame`` (``base`` | ``tool`` | ``camera``); rotations in rad.

        Rotations are centred on the ``end_link`` origin. In the ``camera`` frame translation uses
        OpenCV axes (x right, y down, z optical); ``dpitch > 0`` looks down, ``dyaw > 0`` looks
        right, and ``level`` (armd default true) keeps the image level.
        ``yaw="outward"``: as in :meth:`move_pose`; armd refuses it together with a non-zero ``dyaw``.
        ``path="joint"`` / ``speed_scale``: as in :meth:`move_pose`.
        """
        if frame not in ("base", "tool", "camera"):
            raise ValueError("frame must be base, tool or camera")
        check_yaw_mode(yaw)
        if yaw is not None and dyaw:
            raise ValueError('dyaw cannot be combined with yaw="outward"')
        speed_scale = check_path_mode(path, speed_scale, linear_speed, angular_speed)
        if yaw is not None:
            self._require_yaw_outward()
        if path == "joint":
            self._require_move_path_joint()
        body: dict = {"frame": frame, "d": _vec(d, 3, "d")}
        for key, val in (("dyaw", dyaw), ("dpitch", dpitch), ("droll", droll)):
            if val is not None:
                body[key] = float(val)
        if level is not None:
            body["level"] = bool(level)
        _put_speed(body, linear_speed, angular_speed)
        if tag is not None:
            body["tag"] = str(tag)
        if yaw is not None:
            body["yaw"] = yaw
        _put_path(body, path, speed_scale)
        return self._action("/api/v1/action/move_relative", body, timeout, legacy_wait=None)

    def gripper(
        self,
        command: str,
        fraction: float | None = None,
        grasp: bool | None = None,
        speed: float | None = None,
        timeout_s: float | None = None,
        tag: str | None = None,
        timeout: float | None = None,
    ) -> ActionResult:
        """Gripper action: ``open``, ``close`` (``grasp`` default true) or ``move`` to ``fraction``.

        ``fraction``: 0 closed .. 1 open (``move`` only). ``speed`` rad/s (armd default 1.0, max 2.0);
        ``timeout_s`` is armd's own grasp timeout (default 6). The result's ``action.holding`` and
        ``action.gripper_gap_rad`` report the grasp verdict.
        """
        if command not in ("open", "close", "move"):
            raise ValueError("command must be open, close or move")
        body: dict = {"command": command}
        if command == "move":
            if fraction is None or not 0.0 <= float(fraction) <= 1.0:
                raise ValueError("move needs fraction in [0, 1]")
            body["fraction"] = float(fraction)
        if grasp is not None:
            body["grasp"] = bool(grasp)
        if speed is not None:
            body["speed"] = float(speed)
        if timeout_s is not None:
            body["timeout_s"] = float(timeout_s)
        if tag is not None:
            body["tag"] = str(tag)
        if timeout is None and timeout_s is not None:
            timeout = float(timeout_s) + 5.0
        return self._action("/api/v1/action/gripper", body, timeout, legacy_wait=None)

    def gripper_zero_check(
        self,
        store_offset: bool = False,
        threshold_rad: float = 0.10,
        tag: str | None = None,
        timeout: float | None = None,
    ) -> ActionResult:
        """Run mechanical zero check of the gripper."""
        body: dict = {
            "store_offset": bool(store_offset),
            "threshold_rad": float(threshold_rad),
        }
        if tag is not None:
            body["tag"] = str(tag)
        return self._action("/api/v1/action/gripper_zero_check", body, timeout, legacy_wait=None)

    def home_action(self, timeout: float | None = None) -> ActionResult:
        """:meth:`home` as an action (armd reports kind ``home``); falls back to the state-based wait."""
        watch = self._motion_watch("home")  # ACK without action_id: match the new home record
        return self._action(
            "/api/v1/motion/home",
            {},
            timeout,
            legacy_wait=lambda frames, t: self._wait_motion(frames, None, t, None, watch),
        )

    def park_action(self, timeout: float | None = None) -> ActionResult:
        """:meth:`unload` as an action (kind ``park``): rest pose, then torque off."""
        self._unload_pending = True
        watch = self._motion_watch("park")
        try:
            return self._action(
                "/api/v1/motion/unload",
                {},
                timeout or 30.0,
                legacy_wait=lambda frames, t: self._wait_unload(frames, t, watch),
            )
        finally:
            self._unload_pending = False

    def grasp(
        self,
        label: str,
        box_norm: Sequence[float],
        frame_id: int | None = None,
        ts_ms: float | None = None,
        overrides: dict | None = None,
        tag: str | None = None,
        timeout: float | None = None,
        task: str | None = None,
        evidence: dict | None = None,
        measurement_ref: str | None = None,
    ) -> ActionResult:
        """``/api/v1/action/grasp``: armd plans and executes the grasp (``top_down`` or ``adaptive``).

        ``box_norm`` is ``[x0, y0, x1, y1]`` normalised to the detector image. Default timeout 120 s.
        ``task`` needs ``grasp_tasks``; ``measurement_ref`` needs ``grasp_multiview_evidence``.
        ``evidence`` forwards optional detection fields (``contour``, ``obb_corners_norm``, ...).
        """
        if task is not None:
            self.schema().require_grasp_tasks()
        if measurement_ref is not None:
            require_grasp_multiview_evidence(self.schema())
        body = build_grasp_body(
            label, box_norm, frame_id=frame_id, ts_ms=ts_ms, overrides=overrides,
            tag=tag, task=task, evidence=evidence, measurement_ref=measurement_ref, vec_fn=_vec,
        )
        return self._action("/api/v1/action/grasp", body, 120.0 if timeout is None else timeout, legacy_wait=None)

    def grasp_dry_run(
        self,
        label: str,
        box_norm: Sequence[float],
        frame_id: int | None = None,
        ts_ms: float | None = None,
        overrides: dict | None = None,
        tag: str | None = None,
        timeout: float | None = None,
        task: str | None = None,
        evidence: dict | None = None,
        measurement_ref: str | None = None,
    ) -> tuple[bool, str | None, str | None]:
        """Check grasp reachability over WebSocket (returns (reachable, code, message)).

        ``task`` needs ``grasp_tasks``; ``measurement_ref`` needs ``grasp_multiview_evidence``.
        """
        if task is not None:
            self.schema().require_grasp_tasks()
        if measurement_ref is not None:
            require_grasp_multiview_evidence(self.schema())
        body = build_grasp_body(
            label, box_norm, frame_id=frame_id, ts_ms=ts_ms, overrides=overrides,
            tag=tag, task=task, evidence=evidence, measurement_ref=measurement_ref, dry_run=True, vec_fn=_vec,
        )
        try:
            ack = self.command("/api/v1/action/grasp", body, timeout=timeout)
        except ArmCommandRejected as exc:
            if exc.code != TASK_UNSUPPORTED:
                raise
            return False, TASK_UNSUPPORTED, str(exc.raw.get("message") or "grasp task not supported")
        return _dry_run_tuple(ack)

    def measure(
        self, label: str | None = None, min_score: float = 0.3, pipelines: Sequence[str] | None = None
    ) -> MeasureResult:
        """Single-view depth-model estimate: :meth:`ArmdClient.measure` over REST (no lease needed)."""
        return self.client.measure(label=label, min_score=min_score, pipelines=pipelines)

    def measure_multiview(
        self,
        label: str | None = None,
        target: Any = None,
        views: int | None = None,
        baseline_m: float = 0.08,
        speed_scale: float = 0.3,
        return_to_start: bool = True,
        min_score: float = 0.3,
        timeout: float | None = None,
        on_ack: Callable[[dict, float], None] | None = None,
        motion: str | None = None,
        axes: str | None = None,
        debug: bool = False,
        max_height_m: float | None = None,
        pose_refine: str | None = None,
        settle_min_s: float | None = None,
    ) -> MultiViewResult:
        """``/api/v1/action/measure_multiview`` (lease, operator session, capability ``measure_multiview``).

        The arm moves slowly (``speed_scale`` 0.1..0.5) from the current pose to ``views`` (2..5) view
        poses displaced up to ``baseline_m`` (0.03..0.12) sideways around the object, keeping it in view,
        and triangulates it from the camera intrinsics, the hand-eye mount and the kinematics (no depth
        model, no depth calibration). ``target``: see :func:`rebot.measure.multiview_body`.
        ``motion`` / ``axes`` / ``max_height_m`` (0.05..0.60) / ``pose_refine`` / ``settle_min_s``: see
        :func:`rebot.measure.multiview_body` (an armd without them refuses the body; None leaves them out).
        ``return_to_start`` moves back to the start pose and publishes ``measurement_ref``. The default
        timeout is ``2 * expected_duration_s + 5`` without the 60 s cap of single actions.

        A failed run raises :class:`ActionFailed` (``TARGET_LOST``, ``TOO_FEW_POINTS``, ``NOT_SETTLED``, ``MOVED``,
        ``IK_UNREACHABLE``, ``WORKSPACE_VIOLATION``, motion and fault codes); without the capability
        :class:`UnsupportedError`.
        """
        body = multiview_body(
            label,
            target,
            views,
            baseline_m,
            speed_scale,
            return_to_start,
            min_score,
            motion,
            axes,
            debug,
            max_height_m=max_height_m,
            pose_refine=pose_refine,
            settle_min_s=settle_min_s,
        )
        self._require_measure_multiview()
        res = self._action(MULTIVIEW_PATH, body, timeout, legacy_wait=None, timeout_cap=None, on_ack=on_ack)
        return MultiViewResult.from_dict(res.action.measurement if res.action is not None else None, action=res)

    def _require_measure_multiview(self) -> None:
        """Raise :class:`UnsupportedError` unless armd advertises capability ``measure_multiview``."""
        if getattr(self, "_schema", None) is None and callable(getattr(self, "schema", None)):
            try:
                self.schema(timeout=1.0)
            except Exception as exc:
                log.debug("schema fetch failed: %s", exc)
        caps = getattr(getattr(self, "_schema", None), "capabilities", None) or {}
        if not (isinstance(caps, dict) and caps.get(MULTIVIEW_CAPABILITY) is True):
            raise UnsupportedError(
                "armd does not advertise the measure_multiview capability; update rebot-armd to measure "
                "objects from several views",
                code="UNSUPPORTED",
            )

    # ---- developer platform (capabilities version 6) -------------------------

    def require(self, capability: str, what: str) -> None:
        """Raise :class:`UnsupportedError` unless armd reports ``capability``."""
        self.client.require(capability, what, self.schema())

    def save_pose(
        self,
        name: str,
        positions: Sequence[float] | None = None,
        expected_revision: int | None = None,
    ) -> dict:
        """Store a named pose (default: the measured joint positions). Capability ``poses``."""
        self.require("poses", "Saving poses")
        body: dict = {"name": str(name)}
        if positions is not None:
            body["positions"] = [float(x) for x in positions]
        if expected_revision is not None:
            body["expected_revision"] = _req_int(expected_revision, "expected_revision")
        return self.config_write("/api/v1/poses/save", body, "/api/v1/poses")

    def delete_pose(self, name: str, expected_revision: int | None = None) -> dict:
        """Delete a named pose (``POSE_NOT_FOUND`` when unknown). Capability ``poses``."""
        self.require("poses", "Deleting poses")
        body: dict = {"name": str(name)}
        if expected_revision is not None:
            body["expected_revision"] = _req_int(expected_revision, "expected_revision")
        return self.config_write("/api/v1/poses/delete", body, "/api/v1/poses")

    def move_to_pose(
        self,
        name: str,
        speed_scale: float | None = None,
        include_gripper: bool | None = None,
        tag: str | None = None,
        timeout: float | None = None,
    ) -> ActionResult:
        """Joint-space move to a named pose (action kind ``move_to_pose``). Capability ``poses``."""
        self.require("poses", "Moving to a named pose")
        body: dict = {"name": str(name)}
        if speed_scale is not None:
            if not 0.1 <= float(speed_scale) <= 1.0:
                raise ValueError("speed_scale must be within 0.1..1.0")
            body["speed_scale"] = float(speed_scale)
        if include_gripper is not None:
            body["include_gripper"] = bool(include_gripper)
        if tag is not None:
            body["tag"] = str(tag)
        return self._action("/api/v1/action/move_to_pose", body, timeout, legacy_wait=None)

    def place(
        self,
        pose: str | None = None,
        position: Sequence[float] | None = None,
        rpy: Sequence[float] | None = None,
        approach_height_m: float = 0.08,
        release: bool = True,
        retreat: bool = True,
        speed_scale: float = 1.0,
        tag: str | None = None,
        timeout: float | None = None,
    ) -> ActionResult:
        """``/api/v1/action/place``: lift, approach above the target, descend, open, retreat. Capability ``place``.

        Exactly one of ``pose`` (a named pose; its stored TCP is the place point) or ``position``
        (x, y, z in metres). ``rpy``: orientation in radians, default the pose's / the current one.
        """
        if (pose is None) == (position is None):
            raise ValueError("place() needs exactly one of pose= or position=")
        if not 0.02 <= float(approach_height_m) <= 0.30:
            raise ValueError("approach_height_m must be within 0.02..0.30")
        if not 0.1 <= float(speed_scale) <= 1.0:
            raise ValueError("speed_scale must be within 0.1..1.0")
        self.require("place", "Placing")
        body: dict = {
            "approach_height_m": float(approach_height_m),
            "release": bool(release),
            "retreat": bool(retreat),
            "speed_scale": float(speed_scale),
        }
        if pose is not None:
            body["pose"] = str(pose)
        else:
            body["position"] = _vec(position, 3, "position")
        if rpy is not None:
            body["orientation"] = {"rpy": _vec(rpy, 3, "rpy")}
        if tag is not None:
            body["tag"] = str(tag)
        return self._action("/api/v1/action/place", body, timeout, legacy_wait=None)

    def set_collision_guard(
        self,
        enabled: bool | None = None,
        sensitivity: str | None = None,
        expected_revision: int | None = None,
    ) -> dict:
        """``/api/v1/safety/collision`` (capability ``collision_guard``): switch the guard or change its sensitivity."""
        self.require("collision_guard", "The collision guard")
        body: dict = {}
        if enabled is not None:
            body["enabled"] = bool(enabled)
        if sensitivity is not None:
            body["sensitivity"] = sensitivity
        if expected_revision is not None:
            body["expected_revision"] = _req_int(expected_revision, "expected_revision")
        return self.config_write("/api/v1/safety/collision", body, "/api/v1/safety/collision")

    def set_keepout(self, boxes: Sequence[dict], expected_revision: int | None = None) -> dict:
        """Replace the runtime keep-out boxes (``[{name, min_m, max_m}]``, at most 16). Capability ``keepout``."""
        self.require("keepout", "Keep-out boxes")
        body: dict = {"boxes": [dict(b) for b in boxes]}
        if expected_revision is not None:
            body["expected_revision"] = _req_int(expected_revision, "expected_revision")
        return self.config_write("/api/v1/workspace/keepout", body, "/api/v1/workspace/keepout")

    def set_gripper_calibration(
        self,
        points: Sequence[Sequence[float]] | dict | None = None,
        offset_rad: float | None = None,
        expected_revision: int | None = None,
    ) -> dict:
        """Write gripper calibration over WS (requires lease)."""
        exp_rev = _req_int(expected_revision, "expected_revision") if expected_revision is not None else None
        body: dict = {}
        if offset_rad is not None:
            body["offset_rad"] = float(offset_rad)
        if points is not None:
            if isinstance(points, dict):
                body["jaw_opening"] = points
            else:
                body["jaw_opening"] = {
                    "points": [[float(p[0]), float(p[1])] for p in points],
                    "calibrated": True,
                }
        else:
            cur = self.client.get_gripper_calibration()
            if exp_rev is not None and isinstance(cur, dict):
                cur_rev = cur.get("revision")
                if isinstance(cur_rev, int) and not isinstance(cur_rev, bool) and cur_rev != exp_rev:
                    raise ArmCommandRejected(
                        {
                            "code": "POLICY_REVISION_MISMATCH",
                            "message": (
                                f"gripper calibration revision changed on device "
                                f"(expected {exp_rev}, got {cur_rev}) before offset-only write"
                            ),
                        }
                    )
            jo = (
                (cur.get("jaw_opening") or (cur.get("policy") or {}).get("jaw_opening"))
                if isinstance(cur, dict)
                else None
            )
            pts = jo.get("points") if isinstance(jo, dict) else None
            if not isinstance(jo, dict) or not isinstance(pts, list) or len(pts) == 0:
                raise RebotError(
                    "Cannot write offset-only gripper calibration: existing jaw_opening points are missing or empty",
                    code="MISSING_JAW_OPENING",
                )
            body["jaw_opening"] = jo
        if exp_rev is not None:
            body["expected_revision"] = exp_rev
        return self.config_write("/api/v1/gripper/calibration", body, "/api/v1/gripper/calibration")

    # ---- teach v1 (capability ``teach``) ------------------------------------

    def require_teach(self, feature: str, what: str) -> None:
        """Raise :class:`UnsupportedError` unless armd reports ``capabilities.teach`` v1 with ``feature``."""
        self.client.require_teach(feature, what, self.schema())

    def save_sequence(
        self,
        name: str,
        steps: Sequence[dict],
        description: str | None = None,
        sequence_id: str | None = None,
        rev: int | None = None,
    ) -> dict:
        """``/api/v1/sequences/save``: create (no ``sequence_id``) or replace a sequence; returns it.

        ``rev`` (the stored revision) makes armd refuse with ``SEQUENCE_CONFLICT`` when the sequence changed
        meanwhile. Unknown pose / episode ids are refused with ``SEQUENCE_REF_MISSING``.
        """
        self.require_teach("sequences", "Saving sequences")
        body: dict = {"name": str(name), "steps": [dict(st) for st in steps]}
        if description is not None:
            body["description"] = str(description)
        if sequence_id is not None:
            body["id"] = str(sequence_id)
        if rev is not None:
            body["rev"] = int(rev)
        ack = self.config_write("/api/v1/sequences/save", body, "/api/v1/sequences")
        seq = ack.get("sequence")
        return dict(seq) if isinstance(seq, dict) else ack

    def delete_sequence(self, sequence_id: str) -> dict:
        """``/api/v1/sequences/delete``."""
        self.require_teach("sequences", "Deleting sequences")
        return self.config_write("/api/v1/sequences/delete", {"id": str(sequence_id)}, "/api/v1/sequences")

    def run_sequence(
        self,
        sequence_id: str,
        repeat: int = 1,
        record: dict | None = None,
        from_step: int = 0,
        single_step: bool = False,
        allow_stale: bool = False,
        tag: str | None = None,
        timeout: float | None = None,
        on_progress: Callable[[ActionStatus], None] | None = None,
        on_ack: Callable[[dict, float], None] | None = None,
    ) -> ActionResult:
        """``/api/v1/action/run_sequence``: one parent action (kind ``sequence``) for the whole run.

        The default timeout is ``2 * expected_duration_s + 5`` (armd's upper bound) without the 60 s cap of
        single actions. ``on_progress`` is called with each new action record of this run; ``on_ack`` with
        the ack and the timeout in use.
        """
        self.require_teach("sequences", "Running sequences")
        repeat = int(repeat)
        if not 1 <= repeat <= SEQUENCE_MAX_REPEAT:
            raise ValueError(f"repeat must be within 1..{SEQUENCE_MAX_REPEAT}")
        if int(from_step) < 0:
            raise ValueError("from_step must be >= 0")
        body: dict = {"id": str(sequence_id), "repeat": repeat}
        if from_step:
            body["from_step"] = int(from_step)
        if single_step:
            body["single_step"] = True
        if allow_stale:
            body["allow_stale"] = True
        if record is not None:
            rec = {k: v for k, v in dict(record).items() if v is not None}
            if not rec.get("dataset"):
                raise ValueError("record needs a dataset, e.g. record={'dataset': 'default', 'task': 'pick'}")
            body["record"] = rec
        if tag is not None:
            body["tag"] = str(tag)
        return self._action(
            "/api/v1/action/run_sequence",
            body,
            timeout,
            legacy_wait=None,
            timeout_cap=None,
            on_progress=on_progress,
            on_ack=on_ack,
        )

    def record_start(self, dataset: str | None = None, task: str | None = None, source: str | None = None) -> dict:
        """``/api/v1/record/start``: this connection owns the recording (``RECORDER_BUSY`` while another runs).

        Returns ``{recording_id, owner}``. The recording is discarded 5 s after this connection closes.
        """
        self.require_teach("episodes", "Recording")
        body: dict = {}
        if dataset is not None:
            body["dataset"] = str(dataset)
        if task is not None:
            body["task"] = str(task)
        if source is not None:
            body["source"] = str(source)
        return self.command("/api/v1/record/start", body)

    def record_stop(self, save: bool = True, outcome: str | None = None) -> dict:
        """``/api/v1/record/stop``: ``{episode}`` when saved, ``{discarded: true}`` otherwise (owner only)."""
        self.require_teach("episodes", "Recording")
        body: dict = {"save": bool(save)}
        if outcome is not None:
            body["outcome"] = str(outcome)
        return self.command("/api/v1/record/stop", body)

    def create_dataset(self, name: str, description: str | None = None) -> dict:
        """``/api/v1/datasets/create`` (``DATASET_EXISTS`` when the name is taken). Recording and sequence runs
        with ``record`` need an existing dataset (``DATASET_NOT_FOUND``); an import creates its dataset."""
        self.require_teach("episodes", "Creating datasets")
        body: dict = {"name": str(name)}
        if description is not None:
            body["description"] = str(description)
        return self.command("/api/v1/datasets/create", body)

    def update_episode(self, episode_id: str, task: str | None = None, dataset: str | None = None) -> dict:
        """``/api/v1/episodes/update``: change an episode's task or dataset."""
        self.require_teach("episodes", "Editing episodes")
        body: dict = {"id": str(episode_id)}
        if task is not None:
            body["task"] = str(task)
        if dataset is not None:
            body["dataset"] = str(dataset)
        return self.command("/api/v1/episodes/update", body)

    def delete_episode(self, episode_id: str) -> dict:
        """``/api/v1/episodes/delete`` (``IN_USE`` while a sequence references it)."""
        self.require_teach("episodes", "Deleting episodes")
        return self.command("/api/v1/episodes/delete", {"id": str(episode_id)})

    def _action(
        self,
        path: str,
        body: dict | None,
        timeout: float | None,
        legacy_wait: Any,
        timeout_cap: float | None = ACTION_MAX_TIMEOUT_S,
        on_progress: Callable[[ActionStatus], None] | None = None,
        on_ack: Callable[[dict, float], None] | None = None,
    ) -> ActionResult:
        t0 = time.monotonic()
        ack: dict = {}

        def send() -> None:
            ack.update(self.command(path, body or {}))

        frames_at_ack = self._frames_after(send)
        action_id = ack.get("action_id")
        expected = ack.get("expected_duration_s")
        if timeout is None:
            cap = math.inf if timeout_cap is None else timeout_cap
            timeout = min(2.0 * float(expected) + 5.0, cap) if expected else ACTION_MAX_TIMEOUT_S
        if on_ack is not None:
            on_ack(dict(ack), float(timeout))
        if not isinstance(action_id, int):
            if legacy_wait is None:
                try:
                    self.stop()
                except ArmdError:
                    pass
                raise ArmdError(f"armd accepted {path} but returned no action_id (armd too old?); stop sent")
            obs = legacy_wait(frames_at_ack, timeout)
            return ActionResult(None, obs, ack, time.monotonic() - t0)

        def finished(o: ArmStatus) -> bool:
            if _action_outcome(o, action_id, on_progress):
                return True
            if o.is_stopped:  # armd reconciles the action in the same tick; this is a fallback
                a = o.action
                code = "ESTOP_ACTIVE" if o.e_stopped else "FAULT"
                raise ActionFailed(code, o.fault_reason or "", a if a is not None and a.id == action_id else None, o)
            return False

        obs = self._wait_until(frames_at_ack, finished, timeout, f"action {action_id} to finish", check_stopped=False)
        record = obs.action
        if (record is None or record.id != action_id) and obs.previous_action and obs.previous_action.id == action_id:
            record = obs.previous_action
        return ActionResult(record, obs, ack, time.monotonic() - t0)

    # ---- on-board policy runtime (/api/v1/action/policy/*) ------------------

    def start_policy(
        self,
        policy_id: str,
        *,
        mode: str = "shadow",
        fps: Optional[float] = None,
        max_seconds: Optional[float] = None,
        i_am_at_the_arm: bool = False,
        release_gate: Optional[dict] = None,
        load_timeout_s: float = 15.0,
        tag: Optional[str] = None,
    ) -> PolicyHandle:
        """Start an uploaded on-board policy on armd and return a :class:`PolicyHandle`.

        ``mode`` is forwarded literally (never rewritten). If waiting for the ``start``
        ACK times out or is interrupted before ACK receipt, sends ``/api/v1/action/policy/stop``
        with a bounded timeout to cancel any pending load; if cancel cannot be confirmed,
        closes the session to drop the lease and raises :class:`ArmConnectionError`.
        """
        if not isinstance(policy_id, str) or not policy_id.strip():
            raise ValueError("policy_id must be a non-empty string")
        if not isinstance(mode, str) or not mode.strip():
            raise ValueError("mode must be a non-empty string")
        if not isinstance(i_am_at_the_arm, bool):
            raise ValueError(f"i_am_at_the_arm must be a bool, got {type(i_am_at_the_arm).__name__}")
        if release_gate is not None and not isinstance(release_gate, dict):
            raise ValueError(f"release_gate must be a dict or None, got {type(release_gate).__name__}")
        load_timeout = _checked_finite_float(load_timeout_s, "load_timeout_s", positive=True)

        body: dict[str, Any] = {
            "policy_id": policy_id,
            "mode": mode,
        }
        if fps is not None:
            body["fps"] = _checked_finite_float(fps, "fps", positive=True)
        if max_seconds is not None:
            body["max_seconds"] = _checked_finite_float(max_seconds, "max_seconds", positive=True)
        if i_am_at_the_arm:
            body["i_am_at_the_arm"] = True
        if release_gate is not None:
            body["release_gate"] = dict(release_gate)
        if tag is not None:
            body["tag"] = str(tag)

        with self._policy_lock:
            self._check_lease()
            with self._state:
                if self._closed_reason is not None:
                    raise ArmConnectionError(self._closed_reason)
            if self._policy_start_in_flight:
                raise ArmCommandRejected(
                    {"code": "MOTION_BUSY", "message": "policy start is already in flight on this session"}
                )
            self._policy_start_in_flight = True
            start_stop_seq = self._policy_stop_seq
            t0 = time.monotonic()

        try:
            ack = self.command("/api/v1/action/policy/start", body, timeout=load_timeout)
        except BaseException as exc:
            with self._policy_lock:
                self._policy_start_in_flight = False
            if isinstance(exc, (ArmCommandRejected, LeaseError)):
                raise
            cancel_confirmed = False
            try:
                self.command("/api/v1/action/policy/stop", {}, timeout=2.0)
                cancel_confirmed = True
            except BaseException as cancel_exc:
                _log.warning("policy start cancel failed: %s", cancel_exc)
            if cancel_confirmed:
                with self._policy_lock:
                    self._active_policy_handle = None
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                raise ArmConnectionError(
                    f"policy start outcome was unknown ({exc}); cancel stop sent and confirmed"
                ) from exc
            try:
                self.close()
            except BaseException:
                self._shutdown()
            raise ArmConnectionError(
                f"policy start outcome was unknown ({exc}); cancel failed and session was closed"
            ) from exc

        cancelled_by_stop = False
        action_id = ack.get("action_id")
        with self._policy_lock:
            self._policy_start_in_flight = False
            if self._policy_stop_seq != start_stop_seq:
                cancelled_by_stop = True
                self._active_policy_handle = None
            elif isinstance(action_id, int) and not isinstance(action_id, bool):
                with self._state:
                    frames_at_ack = self._frames
                ack_max_seconds = (
                    _opt_float(ack.get("max_seconds")) if "max_seconds" in ack else body.get("max_seconds")
                )
                ack_fps = _opt_float(ack.get("fps")) if "fps" in ack else body.get("fps")
                handle = PolicyHandle(
                    action_id=action_id,
                    policy_id=str(ack.get("policy_id") or policy_id),
                    artifact_digest=str(ack.get("artifact_digest") or ""),
                    backend=str(ack.get("backend") or ""),
                    mode=str(ack.get("mode") or mode),
                    max_seconds=ack_max_seconds,
                    fps=ack_fps,
                    warmup_infer_us=parse_warmup_infer_us(ack.get("warmup_infer_us")),
                    too_slow=ack["too_slow"] if isinstance(ack.get("too_slow"), bool) else None,
                    _session=self,
                    _ack=dict(ack),
                    _started_at=t0,
                    _frames_at_ack=frames_at_ack,
                )
                self._active_policy_handle = handle
                return handle

        if cancelled_by_stop:
            try:
                self.command("/api/v1/action/policy/stop", {}, timeout=2.0)
            except BaseException as cancel_exc:
                _log.warning("policy start cancel after concurrent stop_policy failed: %s", cancel_exc)
                try:
                    self.close()
                except BaseException:
                    self._shutdown()
                if isinstance(cancel_exc, (KeyboardInterrupt, SystemExit)):
                    raise
                raise ArmConnectionError(
                    f"policy start was cancelled by stop_policy(), but cancel stop failed ({cancel_exc}); "
                    "session was closed"
                ) from cancel_exc
            raise ActionFailed("STOPPED", "Policy start was cancelled by stop_policy()")

        try:
            self.command("/api/v1/action/policy/stop", {}, timeout=2.0)
        except BaseException as cancel_exc:
            _log.warning("policy start cancel after malformed ACK failed: %s", cancel_exc)
            with self._policy_lock:
                self._active_policy_handle = None
            try:
                self.close()
            except BaseException:
                self._shutdown()
            raise ArmConnectionError(
                "armd returned a malformed /api/v1/action/policy/start ACK (missing valid action_id); "
                f"cancellation could not be confirmed ({cancel_exc}) and the session was closed"
            ) from cancel_exc
        with self._policy_lock:
            self._active_policy_handle = None
        raise ArmdError("armd accepted /api/v1/action/policy/start but returned no action_id; stop sent")

    def stop_policy(self, handle: Optional[PolicyHandle] = None, *, timeout_s: float = 4.0) -> bool:
        """Stop the active on-board policy via ``/api/v1/action/policy/stop``.

        When ``handle`` is given and a newer policy run is active, returns ``False`` without
        stopping the newer run.
        """
        stop_timeout = _checked_finite_float(timeout_s, "timeout_s", positive=True)
        with self._policy_lock:
            if handle is not None:
                if handle._session is not None and handle._session is not self:
                    return False
                if (
                    self._active_policy_handle is not None
                    and handle.action_id != self._active_policy_handle.action_id
                ):
                    return False
            self._policy_stop_seq += 1

        ack = self.command("/api/v1/action/policy/stop", {}, timeout=stop_timeout)
        stopped = bool(ack.get("stopped", False))
        if stopped:
            with self._policy_lock:
                if (
                    handle is None
                    or self._active_policy_handle is None
                    or handle.action_id == self._active_policy_handle.action_id
                ):
                    self._active_policy_handle = None
        return stopped

    def wait_policy(self, handle: PolicyHandle, *, timeout_s: Optional[float] = None) -> ActionResult:
        """Wait for a policy run identified by ``handle.action_id`` to reach a terminal state."""
        if not isinstance(handle, PolicyHandle):
            raise TypeError(f"handle must be a PolicyHandle, got {type(handle).__name__}")
        if getattr(handle, "_session", None) is not self:
            raise ValueError("PolicyHandle belongs to a different ArmSession")
        validated_timeout = _validate_wait_timeout(timeout_s)
        if validated_timeout is not None:
            budget = validated_timeout
        elif handle.max_seconds is not None:
            budget = float(handle.max_seconds) + 10.0
        else:
            budget = ACTION_MAX_TIMEOUT_S

        action_id = handle.action_id
        t0 = handle._started_at
        deadline = time.monotonic() + budget
        terminal_obs: Optional[ArmStatus] = None
        terminal_record: Optional[ActionStatus] = None
        timed_out = False
        lease_lost_info: Optional[dict] = None
        last_obs: Optional[ArmStatus] = None

        def _check_obs(o: ArmStatus, frames: int) -> Optional[tuple[ActionStatus, ArmStatus]]:
            a = o.action
            prev = o.previous_action
            if a is not None and a.id > action_id and prev is not None and prev.id == action_id and prev.terminal:
                a = prev
            if a is not None and a.id == action_id and a.terminal:
                if a.state != "done":
                    raise ActionFailed(a.code or a.state.upper(), a.message or "", a, o)
                return a, o
            if a is not None and a.id > action_id:
                raise ActionFailed("SUPERSEDED", f"replaced by {a.kind} action {a.id}", None, o)
            if o.is_stopped and (frames > handle._frames_at_ack or (a is not None and a.id == action_id)):
                code = "ESTOP_ACTIVE" if o.e_stopped else (o.fault_code or "FAULT")
                raise ActionFailed(code, o.fault_reason or "", a if a is not None and a.id == action_id else None, o)
            return None

        try:
            with self._state:
                while True:
                    obs = self._obs
                    last_obs = obs
                    if obs is not None:
                        matched = _check_obs(obs, self._frames)
                        if matched is not None:
                            terminal_record, terminal_obs = matched
                            break
                    if self._closed_reason:
                        raise ArmConnectionError(self._closed_reason)
                    if self._lease_lost is not None:
                        lease_lost_info = dict(self._lease_lost)
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    self._state.wait(min(remaining, 0.1))
        except ActionFailed:
            with self._policy_lock:
                if self._active_policy_handle is not None and self._active_policy_handle.action_id == action_id:
                    self._active_policy_handle = None
            raise
        except ArmConnectionError:
            with self._policy_lock:
                if self._active_policy_handle is not None and self._active_policy_handle.action_id == action_id:
                    self._active_policy_handle = None
            raise
        except BaseException as exc:
            try:
                self.stop_policy(handle, timeout_s=2.0)
            except BaseException as stop_exc:
                _log.warning("policy stop on wait interruption (%s) failed: %s", type(exc).__name__, stop_exc)
                try:
                    self.close()
                except BaseException:
                    self._shutdown()
            with self._policy_lock:
                if self._active_policy_handle is not None and self._active_policy_handle.action_id == action_id:
                    self._active_policy_handle = None
            raise

        if lease_lost_info is not None:
            with self._policy_lock:
                if self._active_policy_handle is not None and self._active_policy_handle.action_id == action_id:
                    self._active_policy_handle = None
            msg = str(lease_lost_info.get("message") or lease_lost_info.get("reason") or "control lease lost")
            raise ActionFailed("LEASE_LOST", msg, None, last_obs)

        if timed_out:
            try:
                self.stop_policy(handle, timeout_s=2.0)
            except BaseException as exc:
                _log.warning("policy stop on wait timeout failed: %s", exc)
                with self._policy_lock:
                    if self._active_policy_handle is not None and self._active_policy_handle.action_id == action_id:
                        self._active_policy_handle = None
                try:
                    self.close()
                except BaseException:
                    self._shutdown()
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                raise ArmConnectionError(
                    f"Timed out after {budget:.1f}s waiting for policy action {action_id} to finish; "
                    f"stop could not be confirmed ({exc}) and the session was closed"
                ) from exc
            with self._policy_lock:
                if self._active_policy_handle is not None and self._active_policy_handle.action_id == action_id:
                    self._active_policy_handle = None
            rec = (
                last_obs.action
                if last_obs is not None and last_obs.action is not None and last_obs.action.id == action_id
                else None
            )
            raise ActionFailed(
                "POLICY_WAIT_TIMEOUT",
                f"Timed out after {budget:.1f}s waiting for policy action {action_id} to finish",
                rec,
                last_obs,
            )

        with self._policy_lock:
            if self._active_policy_handle is not None and self._active_policy_handle.action_id == action_id:
                self._active_policy_handle = None
        assert terminal_obs is not None
        return ActionResult(terminal_record, terminal_obs, dict(handle._ack), time.monotonic() - t0)

    def run_policy(
        self,
        policy_id: str,
        *,
        mode: str = "shadow",
        fps: Optional[float] = None,
        max_seconds: Optional[float] = None,
        i_am_at_the_arm: bool = False,
        release_gate: Optional[dict] = None,
        load_timeout_s: float = 15.0,
        timeout_s: Optional[float] = None,
        tag: Optional[str] = None,
    ) -> ActionResult:
        """Start an on-board policy and block until it reaches a terminal state."""
        _validate_wait_timeout(timeout_s)
        handle = self.start_policy(
            policy_id,
            mode=mode,
            fps=fps,
            max_seconds=max_seconds,
            i_am_at_the_arm=i_am_at_the_arm,
            release_gate=release_gate,
            load_timeout_s=load_timeout_s,
            tag=tag,
        )
        return self.wait_policy(handle, timeout_s=timeout_s)

    def servo(self, positions: Sequence[float]) -> None:
        """Send one streaming servo frame (no reply on success).

        armd follows the latest frame with per-joint velocity limits and drops
        the stream 200 ms after the last frame, so send at >= 10 Hz (armd's UI
        uses 50 Hz). armd discards, without a reply, frames more than 0.35 rad
        from its commanded position (gripper exempt). This method raises
        :class:`ServoJumpError` instead of sending such a frame, measured from
        the previous frame (if sent within 200 ms) or from the observed
        positions. armd's commanded position trails the stream under velocity
        limits, so keep steps well below 0.35 rad. A ``servo_reject`` received
        since the previous call is raised here as :class:`ServoRejected`.
        """
        self._raise_servo_error()
        if positions is None:
            raise ValueError("servo positions cannot be None")
        try:
            raw_positions = list(positions)
        except TypeError as exc:
            raise ValueError(f"servo positions must be an iterable, got {type(positions).__name__}") from exc
        if not raw_positions:
            raise ValueError("servo positions cannot be empty")
        target = []
        for idx, x in enumerate(raw_positions):
            if isinstance(x, bool):
                raise ValueError(f"servo position[{idx}] must be numeric, got {x!r}")
            try:
                xf = float(x)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"servo position[{idx}] must be numeric, got {x!r}") from exc
            if not math.isfinite(xf):
                raise ValueError(f"servo position[{idx}] must be finite, got {x!r}")
            target.append(xf)

        if self._schema is not None and getattr(self._schema, "dof", None) is not None:
            expected_dof = int(self._schema.dof)
            if len(target) != expected_dof:
                raise ValueError(f"servo target length ({len(target)}) does not match schema DOF ({expected_dof})")

        now = time.monotonic()
        last = self._last_servo
        if last is not None and now - last[0] <= 0.2:
            ref = last[1]
        else:
            obs = self.latest_observation()
            ref = obs.positions if obs is not None else None
        gj = self._cached_gripper_joint(len(target))
        if ref is not None and len(ref) == len(target):
            for i, (t, r) in enumerate(zip(target, ref)):
                if gj is not None and i == gj:
                    continue
                if not math.isfinite(r):
                    raise ServoJumpError(
                        f"servo reference position joint {i + 1} is not finite ({r!r}); cannot verify jump safety"
                    )
                if abs(t - r) > SERVO_MAX_STEP:
                    raise ServoJumpError(
                        f"servo frame joint {i + 1} steps {abs(t - r):.3f} rad (> {SERVO_MAX_STEP} rad) from the "
                        "last commanded target; armd would drop it without a reply"
                    )
        generation = self._check_lease()
        self._servo_seq += 1
        self._send(
            {
                "type": "servo",
                "client_id": self.client_id,
                "generation": generation,
                "sequence_id": self._servo_seq,
                "epoch_id": self._epoch,
                "positions": target,
            }
        )
        self._last_servo = (now, target)

    def servo_stream(self, frames: Iterable[Sequence[float]], rate_hz: float = 50.0) -> None:
        """Stream frames at ``rate_hz`` (>= 10 Hz; armd drops the stream 200 ms after the last frame).

        Each frame is checked like :meth:`servo` (0.35 rad step limit).
        """
        if rate_hz < SERVO_MIN_RATE_HZ:
            raise ValueError(f"rate_hz must be >= {SERVO_MIN_RATE_HZ:g} Hz (armd motion_frame_timeout is 200 ms)")
        period = 1.0 / rate_hz
        next_t = time.monotonic()
        for frame in frames:
            self.servo(frame)
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()
        time.sleep(min(0.05, period))
        self._raise_servo_error()

    # ---- helpers -------------------------------------------------------------

    def _raise_servo_error(self) -> None:
        err = self.consume_servo_error()
        if err is not None:
            raise ServoRejected(err)

    def _frames_after(self, fn: Any) -> int:
        fn()
        with self._state:
            return self._frames

    @staticmethod
    def _timeout_for(duration: float | None, timeout: float | None) -> float:
        if timeout is not None:
            return timeout
        return 30.0 if duration is None else 2.0 * float(duration) + 5.0

    def _tolerances(self, target: Sequence[float], tolerance: Any) -> list[float | None]:
        if tolerance is None:
            tol: list[float | None] = [0.03] * len(target)
            gj = self.gripper_joint
            if gj is not None and len(target) > gj:
                tol[gj] = None
            elif self._schema is None and gj is None and len(target) >= 7:
                tol[6] = None
            return tol
        if isinstance(tolerance, (int, float)):
            return [float(tolerance)] * len(target)
        tol = list(tolerance)
        if len(tol) != len(target):
            raise ValueError("tolerance length must match target length")
        return tol

    def _motion_watch(self, kind: str) -> _MotionWatch:
        """A :class:`_MotionWatch` for the next jog / home / unload; call before sending the command."""
        with self._state:
            o = self._obs
        if o is None:
            return _MotionWatch(kind, None)
        return _MotionWatch(kind, max((a.id for a in (o.action, o.previous_action) if a is not None), default=0))

    def _wait_motion(
        self,
        frames_at_ack: int,
        target: list[float] | None,
        timeout: float,
        tolerance: Any,
        watch: _MotionWatch | None = None,
    ) -> ArmStatus:
        """Wait for a jog / home: state left ``Moving`` and positions within ``tolerance``.

        With ``watch``, the armd action ending ``failed`` / ``cancelled`` raises :class:`ActionFailed`
        at once (``TORQUE_LIMIT``, ``COLLISION``, ``FOLLOWING_ERROR``, ...). Once the action is known,
        only its ``done`` counts as arrival: positions inside ``tolerance`` do not.
        """
        tol = self._tolerances(target, tolerance) if target is not None else None

        def arrived(o: ArmStatus) -> bool:
            if watch is not None and watch.known(o):
                return _action_outcome(o, watch.id)  # type: ignore[arg-type]
            if o.safety_state == "Moving":
                return False
            if target is None or tol is None:
                return o.safety_state == "Armed"
            return len(o.positions) == len(target) and all(
                t is None or abs(p - q) <= t for p, q, t in zip(o.positions, target, tol)
            )

        return self._wait_until(frames_at_ack, arrived, timeout, "motion to finish")

    def _wait_until(
        self, frames_at_ack: int, predicate: Any, timeout: float, what: str, check_stopped: bool = True
    ) -> ArmStatus:
        # Skip frames that may have been computed before the command took effect.
        min_frame = frames_at_ack + 2
        deadline = time.monotonic() + timeout
        with self._state:
            while True:
                obs = self._obs
                if self._closed_reason:
                    raise ArmConnectionError(self._closed_reason)
                if self._lease_lost is not None:
                    break
                if obs is not None and self._frames >= min_frame:
                    if check_stopped and obs.is_stopped:
                        raise ArmFaultError(obs)
                    if predicate(obs):
                        return obs
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._state.wait(min(remaining, 0.1))
        self._check_lease()
        try:
            self.stop()
        except ArmdError:
            pass
        raise MotionTimeout(f"Timed out after {timeout:.1f}s waiting for {what}")


__all__ = [
    "RebotError",
    "UnsupportedError",
    "ArmdClient",
    "ArmSession",
    "ArmStatus",
    "ArmObservation",
    "TcpPose",
    "GripperStatus",
    "ActionStatus",
    "ActionResult",
    "PolicyHandle",
    "ActionFailed",
    "ObservationSchema",
    "ActiveTool",
    "JointLimit",
    "ArmdError",
    "ArmConnectionError",
    "LeaseError",
    "ArmCommandRejected",
    "ServoRejected",
    "ArmFaultError",
    "MotionTimeout",
    "ObservationUnavailable",
    "ServoJumpError",
    "UnloadFailed",
    "SafeExitOutcome",
    "SessionControlSnapshot",
    "GRIPPER_INDEX",
]
