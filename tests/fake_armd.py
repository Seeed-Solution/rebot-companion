"""In-process fake rebot-armd enforcing armd's WS control protocol (shared by the SDK and MCP tests).

The fake mirrors rebot-armd ``src/api/ws.rs`` and ``src/supervisor.rs``:
lease required for every actuator command, generation + epoch checks,
strictly increasing request_id / sequence_id, heartbeat-driven lease expiry,
watchdog Fault(WatchdogTimeout) while torqued without heartbeats, 200 ms servo
frame timeout, and lease-free e-stop over WS and REST.

Safety rules modelled because the SDK depends on them (armd source in brackets):

* 7-DOF B601-DM layout: home J6 = pi/2, gripper J7 limit -5.75..0.10 [model.rs:215-218];
  any target of another length is rejected [safety.rs:232].
* Servo frames jumping > 0.35 rad from the commanded position (gripper exempt) are dropped
  silently, without a reply [supervisor.rs:1450-1471].
* torque(False) away from the resting pose is refused (ARM_NOT_AT_RESTING_POSE)
  [supervisor.rs:462, model.rs RestingPosePolicy::rebot_dm].
* unload without a resting-pose profile answers UNSUPPORTED [api/ws.rs:68]; releasing the
  lease or stop cancels a pending unload [supervisor.rs:229 stop_motion].
* A failed post-unload torque cut leaves the arm Armed and torqued [supervisor.rs:1430].

High-level actions follow the contract in rebot-armd
``docs/dev_flow_spec_agent_api_foundation.md`` §2.1 / §2.3 (not yet checked against armd):

* ``/api/v1/action/{move_to,move_relative,gripper}`` acks carry ``action_id`` and
  ``expected_duration_s``; jog / home / unload also create records (``joint_move`` / ``home`` /
  ``park``). The observation carries ``action`` (latest record) and ``commanded_positions``.
* Preconditions: operational, no trajectory or servo stream -> else ``MOTION_BUSY`` 409.
  ``gripper`` with ``width_m`` -> ``UNSUPPORTED`` 422.
* Reconciliation per tick: EStop -> failed ESTOP_ACTIVE, Fault -> failed FAULT (WATCHDOG for the
  watchdog), lease released / preempted -> cancelled LEASE_LOST, stop -> cancelled STOPPED, a new
  jog / preset / action -> cancelled SUPERSEDED. Park: done when Idle with torque off, else failed
  UNLOAD_FAILED.
* Developer platform (armd capabilities version 6, ``devplat = True``): ``?obs_hz=`` decimation,
  ``fault{code,message,recoverable}``, ``previous_action``, named poses + ``move_to_pose``.
  ``/api/v1/action/grasp`` closes the gripper on ``gripper_contact`` and reports ``holding``.
  The detector proxy answers ``trigger`` with ``detections`` (perception API 2).
* Scripted knobs: ``action_duration``, ``action_failure = (code, message)`` (fails at half the
  path), ``action_reject = (status, code)`` (rejects the command), ``gripper_contact`` (jaw angle
  where an object stops a close, None = empty), ``actions_supported = False`` (pre-action armd),
  ``motion_ack_action_id = False`` (jog / home / unload ACKs without ``action_id``).
* Teach v1 (``teach = True``, ``_scratch/teach/CONTRACT.md``): pose ids, sequences (save / delete /
  ``run_sequence`` as one parent action with step progress), recorder ownership (``record/start|stop``),
  episodes (REST list / sidecar / parquet data, import, update, delete, ``IN_USE``), datasets.
  Knobs: ``sequence_fail = (step_index, code)``, ``stale_ids`` (pose / episode ids that are stale),
  ``wait_scale`` (wait steps take ``s * wait_scale``).
* Operator auth (``operator_pin = "<pin>"``, rebot-armd rc11 ``src/auth.rs``, ``src/api/mod.rs``
  ``require_operator``, ``src/api/ws.rs`` ``check_operator_privilege`` / ``auth``): ``/api/v1/auth/{unlock,lock,
  status}``; ``Authorization: Bearer`` on REST and the WS upgrade; ``{"type":"auth","token"}`` -> ``auth_ack``.
  ``OP_REST`` / ``OP_WS`` paths answer 403 / ``command_reject`` ``OPERATOR_REQUIRED`` without a live session.
  ``auth_routes = False``: an armd without the auth routes (404). Clearing ``op_sessions`` expires every token.
* Config-store revisions (armd-rc11 ``src/persist.rs`` ``parse_expected_revision``, ``poses.rs``, ``keepout.rs``,
  ``collision.rs``, ``gripper_calib.rs``, ``sequences.rs``): GET replies carry ``revision``; writes with a
  stale ``expected_revision`` answer 409 ``POLICY_REVISION_MISMATCH`` (``current_revision``); with operator auth
  enforced a missing one answers 400 ``INVALID_COMMAND`` (sequences: optional). A successful write bumps the
  revision. Knobs: ``revisions = False`` (pre-revision armd, no field), ``rev_bump_next = N`` (another client
  writes right before each of the next N writes), ``serve_gripper_calibration`` (GET route).
* Object measurement (``_scratch/measure/CONTRACT.md``): ``POST /api/v1/grasp/measure`` (operator-only, no lease,
  reply shape of rebot-armd ``src/depth_measure.rs``; ``measure_reply`` overrides it, ``measure_error = (status,
  code)`` refuses, ``measure_route = False`` answers 404) and the action ``/api/v1/action/measure_multiview``
  (capability ``measure_multiview_cap``; operator-only; the done record carries ``measurement``, default
  ``MULTIVIEW_MEASUREMENT``; ``action_failure`` fails it halfway; body ranges of the contract -> INVALID_COMMAND).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import itertools
import json
import math
import os
import pathlib
import threading
import time

import pytest
from http_mock import MockTransport, Request, Response
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from rebot import Arm
from rebot._http import HttpResponse
from rebot.client import ArmdClient

DOF = 7
HOME = [0.0, 0.0, 0.0, 0.0, 0.0, 1.5707963, 0.0]
LIMITS = [(-3.14, 3.14)] * 6 + [(-5.75, 0.10)]
REST_TOL = [0.15, 0.08, 0.08, 0.08, 0.08, 0.08]  # RestingPosePolicy::rebot_dm (gripper excluded)
SERVO_JUMP = 0.35
TICK = 0.02  # 50 Hz like armd's default control_frequency_hz
GRIP_OPEN = -5.7  # GripperPolicy::rebot_dm open_rad
GRIP_CLOSED = 0.0


OP_REST = {
    "/api/v1/detection/trigger",
    "/api/v1/episodes/import",
    "/api/v1/vision/subscribe",
    "/api/v1/grasp/measure",
}
OP_WS = {
    "/api/v1/action/measure_multiview",
    "/api/v1/poses/save",
    "/api/v1/poses/delete",
    "/api/v1/sequences/save",
    "/api/v1/sequences/delete",
    "/api/v1/workspace/keepout",
    "/api/v1/safety/collision",
    "/api/v1/gripper/calibration",
}


REV_WRITES = {  # write path -> (store, expected_revision required when operator auth is enforced)
    "/api/v1/poses/save": ("poses", True),
    "/api/v1/poses/delete": ("poses", True),
    "/api/v1/workspace/keepout": ("keepout", True),
    "/api/v1/safety/collision": ("collision", True),
    "/api/v1/gripper/calibration": ("gripper", True),
    "/api/v1/sequences/save": ("sequences", False),
    "/api/v1/sequences/delete": ("sequences", False),
}
REV_GETS = {
    "/api/v1/poses": "poses",
    "/api/v1/workspace/keepout": "keepout",
    "/api/v1/safety/collision": "collision",
    "/api/v1/gripper/calibration": "gripper",
    "/api/v1/sequences": "sequences",
}


MEASURE_REPLY = {
    "frame_id": 11,
    "age_ms": 40.0,
    "image_size_px": [640, 480],
    "pipelines": ["yolo", "depth"],
    "camera": {"pose_source": "commanded", "lens_known": True},
    "calibration": {"calibrated": True, "table_z_m": 0.0},
    "table_fit": {
        "ok": True,
        "source": "table_fk",
        "a": 2.0,
        "b": 0.5,
        "metric_model": False,
        "n_samples": 64,
        "n_valid": 60,
        "residual": {"n": 60, "inliers": 58, "rms_mm": 9.0, "median_abs_mm": 6.5, "max_abs_mm": 21.0},
        "least_squares": None,
    },
    "detections": [
        {
            "label": "banana",
            "score": 0.62,
            "box_norm": [0.30, 0.40, 0.55, 0.60],
            "measurement": {
                "height_m": 0.041,
                "depth_m": 0.27,
                "width_m": 0.035,
                "length_m": 0.16,
                "source": "depth",
                "jaw_clear": True,
            },
            "why": None,
        },
        {"label": "cup", "score": 0.91, "box_norm": [0.6, 0.2, 0.8, 0.5], "measurement": None, "why": "no_lens_centre"},
    ],
}

MULTIVIEW_MEASUREMENT = {
    "method": "motion_stereo",
    "objects": [
        {
            "label": "banana",
            "score": 0.62,
            "centroid_m": [0.25, 0.02, 0.018],
            "top_z_m": 0.037,
            "height_m": 0.037,
            "width_m": 0.036,
            "length_m": 0.171,
            "yaw_deg": 12.5,
            "n_points": 143,
            "reproj_rms_px": 0.8,
            "views_used": 3,
        }
    ],
    "table_check": {"n_points": 210, "median_abs_mm": 1.4, "p90_abs_mm": 3.9},
    "views": [
        {"tcp": {"xyz_m": [0.25, 0.0, 0.3], "quat_wxyz": [0.0, 1.0, 0.0, 0.0]}, "frame_id": 21},
        {"tcp": {"xyz_m": [0.25, 0.04, 0.3], "quat_wxyz": [0.0, 1.0, 0.0, 0.0]}, "frame_id": 22},
        {"tcp": {"xyz_m": [0.25, -0.04, 0.3], "quat_wxyz": [0.0, 1.0, 0.0, 0.0]}, "frame_id": 23},
    ],
    "why": None,
}


def q(*first: float) -> list[float]:
    """HOME with the leading joints replaced, e.g. ``q(0.1)`` nudges only J1."""
    out = list(HOME)
    out[: len(first)] = [float(x) for x in first]
    return out


class FakeArmd:
    def __init__(self, lease_timeout: float = 0.6, operator_pin: str | None = None) -> None:
        self.lose_after_grant = False
        self.lock = threading.RLock()
        self.lease_timeout = lease_timeout
        self.operator_pin = operator_pin
        self.operator_tokens: dict[str, float] = {}
        self.token_ttl_s = 1800
        self._token_seq = 0
        self.conn_tokens: dict[int, str | None] = {}
        self.revisions_enabled = False
        # one revision store per config (see the poses_revision / ... properties)
        self.revs = {"poses": 1, "keepout": 1, "collision": 1, "gripper": 1, "sequences": 0}
        self.gripper_zero_cap = False
        self.gripper_calib: dict = {
            "offset_rad": 0.0,
            "calibrated": False,
            "jaw_opening": {"points": [[0.0, 0.0], [-5.7, 0.085]], "calibrated": False},
        }
        self.frame_timeout = 0.2
        self.state = "Idle"
        self.fault: str | None = None
        self.epoch = 1
        self.is_torqued = False
        self.pending_rearm = False
        self.positions = list(HOME)
        self.home = list(HOME)
        self.resting_pose = True  # False: no resting-pose profile -> unload UNSUPPORTED
        self.fail_torque_cut = False  # True: post-unload torque cut fails (arm stays Armed, torqued)
        self.dropped_servo_frames = 0
        self.traj: tuple[list[float], list[float], float, float] | None = None
        self.servo_target: list[float] | None = None
        self.servo_log: list[tuple[int, list[float], list[float]]] = []  # accepted (sequence_id, target, positions)
        self.servo_max_lead_rad: float | None = None  # published in the schema when set
        self.motion_limit: dict | None = None  # observation.motion_limit (devplat)
        self.obs_hz_cap: int | None = None  # observation rate limit per connection
        self.last_motion_frame = time.monotonic()
        self.last_heartbeat = time.monotonic()
        self.lease: dict | None = None  # {conn, generation, acquired_at}
        self.gen_counter = 0
        self.freeze_motion = False
        self.commands: list[str] = []
        self.heartbeats = 0
        self.conns: dict[int, tuple] = {}
        # high-level actions
        self.actions_supported = True
        self.motion_ack_action_id = True  # False: jog / home / unload ACKs omit action_id (records still made)
        self.action_duration = 0.3
        self.action_failure: tuple[str, str] | None = None
        self.action_reject: tuple[int, str] | None = None
        self.grasp_tasks_cap = False  # capabilities.grasp_tasks
        self.grasp_backends_cap: list[dict] | None = None  # capabilities.grasp_backends
        self.yaw_outward_cap = False  # capabilities.yaw_outward (move_to / move_relative yaw: "outward")
        self.move_path_joint_cap = False  # capabilities.move_path_joint (move_to / move_relative path: "joint")
        self.measure_multiview_cap = False  # capabilities.measure_multiview
        self.multiview_measurement: dict | None = json.loads(json.dumps(MULTIVIEW_MEASUREMENT))
        self.measure_route = True  # POST /api/v1/grasp/measure exists
        self.measure_reply: dict = json.loads(json.dumps(MEASURE_REPLY))
        self.measure_error: tuple[int, str] | None = None
        self.observation_error: tuple[int, str] | tuple[int, str, str] | None = None
        self.measure_bodies: list = []
        self.dry_run_reply: dict = {"reachable": True}  # ack fields of a grasp dry run
        self.unsupported_tasks: set[str] = set()  # tasks armd rejects with TASK_UNSUPPORTED
        self.gripper_contact: float | None = -2.0
        self.action: dict | None = None
        self.action_gen: int | None = None
        self.traj_action_id: int | None = None
        self.next_action_id = 1
        self.action_bodies: list[tuple[str, dict]] = []
        self.ack_extra: dict = {}
        self.cancel_reason = "STOPPED"
        self.acquires: list[tuple[str, bool]] = []  # (client_id, force) per acquire_lease
        # developer platform (capabilities version 6)
        self.devplat = False
        self.place_cap = True
        self.keepout: list[dict] = []
        self.profile_keepout: list[dict] = []
        self.poses: dict[str, dict] = {}
        self.prev_action: dict | None = None
        self.prev_action_at = 0.0
        self.conn_hz: dict[int, tuple[int, float]] = {}  # conn -> (obs_hz, last sent)
        self.ws_paths: list[str] = []
        self.detections: list = []
        # collision guard (capability collision_guard, armd contract §11)
        self.collision_cap = True
        self.describe_cap = True  # capability safety_describe (armd contract §12)
        self.collision_cfg = {"enabled": False, "sensitivity": "medium"}
        self.collision_state: dict | None = None  # active trip: joint, residual_nm, since, resume_at
        self.collision_trips: list[float] = []
        self.collision_max_auto_resumes = 3
        self.collision_bodies: list[dict] = []
        self.collision_next_actions = 0  # trip halfway through each of the next N actions (resume after 0.2 s)
        self.trigger_bodies: list = []
        self.ack_delays: dict[str, float] = {}  # command path -> seconds the ack is held (persisted commands)
        # sandbox (/api/v1/sandbox/*)
        self.sandbox_supported = True
        self.sandbox_mode = "none"
        self.sandbox_active_scene = "default"
        self.sandbox_active_tool = "default"
        self.sandbox_active_policy: str | None = None
        self.sandbox_auto_start_policy = False
        self.sandbox_honors_policy_null_clear = True
        self.sandbox_seed = 42
        self.sandbox_reset_seq = 0
        self.sandbox_io_seq = 0
        self.sandbox_scenes: dict[str, dict] = {}
        self.sandbox_tools: dict[str, dict] = {}
        self.sandbox_policies: dict[str, dict] = {}
        self.sandbox_stored_files: dict[str, dict[str, dict[str, bytes]]] = {
            "scenes": {},
            "tools": {},
            "policies": {},
        }
        # teach v1
        self.teach = False
        self.sequences: dict[str, dict] = {}
        self.episodes: dict[str, dict] = {}  # id -> sidecar
        self.episode_data: dict[str, bytes] = {}  # id -> parquet bytes
        self.recorder: dict | None = None  # {recording_id, owner, dataset, task, source, started}
        self.seq_run: dict | None = None
        self.sequence_fail: tuple[int, str] | None = None
        self.stale_ids: set[str] = set()
        self.datasets: set[str] = {"default"}  # like armd: record / run_sequence(record) need an existing one
        self.wait_scale = 0.05
        self.sequence_expected: float | None = None  # overrides the ack's expected_duration_s
        self.imports: list[tuple[bytes, dict]] = []
        self.import_reason: str | None = None  # refuse every import with IMPORT_INVALID {reason}
        self.joint_zero = {"offsets_rad": [0.0] * DOF, "rev": 3}
        self._ids = itertools.count(1)
        self._cur_client: str | None = None
        self._cur_conn: int | None = None
        self._stop = threading.Event()
        self._next_conn = 1
        # operator auth (off while operator_pin is None); op_sessions / op_ttl_s alias operator_tokens / token_ttl_s
        self.auth_routes = True
        self.unlocks: list[str] = []  # PINs tried
        self.auth_msgs: list[dict] = []  # WS auth messages (token replaced by "<set>" / None)
        self.rest_auth: list[tuple[str, str, str | None]] = []  # (method, path, Authorization header)
        self.op_rejects: list[str] = []  # paths refused with OPERATOR_REQUIRED
        # config-store revisions
        self.revisions = True
        self.rev_bump_next = 0
        self.rev_writes: list[tuple[str, int | None]] = []  # (path, expected_revision sent)
        self.serve_gripper_calibration = False
        self.calibration_doc: dict | None = None  # GET /api/v1/calibration body when set

    # one token store and one revision store for both auth / revision test styles
    @property
    def op_sessions(self) -> dict[str, float]:
        return self.operator_tokens

    @op_sessions.setter
    def op_sessions(self, value: dict[str, float]) -> None:
        self.operator_tokens = value

    @property
    def op_ttl_s(self) -> float:
        return self.token_ttl_s

    @op_ttl_s.setter
    def op_ttl_s(self, value: float) -> None:
        self.token_ttl_s = value

    def _rev_prop(store: str):  # noqa: N805 - class-body helper
        return property(lambda self: self.revs[store], lambda self, v: self.revs.__setitem__(store, v))

    poses_revision = _rev_prop("poses")
    keepout_revision = _rev_prop("keepout")
    collision_revision = _rev_prop("collision")
    gripper_calib_revision = _rev_prop("gripper")
    del _rev_prop

    def check_revision(self, path: str, body: dict):
        """None when the write may proceed, else ``(status, code, extra)``."""
        store, required = REV_WRITES[path]
        exp = body.get("expected_revision")
        self.rev_writes.append((path, exp))
        if self.rev_bump_next > 0:
            self.rev_bump_next -= 1
            self.revs[store] += 1
        if exp is None:
            if required and self.operator_pin is not None:
                msg = "expected_revision is required when operator auth is enforced"
                return 400, "INVALID_COMMAND", {"message": msg}
            return None
        if exp != self.revs[store]:
            cur = self.revs[store]
            return 409, "POLICY_REVISION_MISMATCH", {
                "message": f"Policy revision mismatch: expected {exp}, current {cur}",
                "current_revision": cur,
            }
        return None

    # ---- operator auth -----------------------------------------------------
    def is_operator(self, token: str | None) -> bool:
        if self.operator_pin is None:
            return True
        return self._token_remaining_s(token) is not None

    @staticmethod
    def bearer(value: str | None) -> str | None:
        if value and value[:7].lower() == "bearer " and value[7:].strip():
            return value[7:].strip()
        return None

    def op_status(self, token: str | None) -> dict:
        if self.operator_pin is None:
            return {"auth_enforced": False, "role": "operator", "expires_in_s": None}
        if self.is_operator(token):
            left = max(1, int(self.op_sessions[token] - time.monotonic() + 0.999))
            return {"auth_enforced": True, "role": "operator", "expires_in_s": left}
        return {"auth_enforced": True, "role": "program", "expires_in_s": None}

    def op_required(self, path: str) -> dict:
        self.op_rejects.append(path)
        return {
            "error": "operator_required",
            "code": "OPERATOR_REQUIRED",
            "message": f"Operator unlock is required for {path}",
        }

    def rest_auth_routes(self, request: Request, token: str | None) -> Response | None:
        path, method = request.url.path, request.method
        if not path.startswith("/api/v1/auth/"):
            return None
        if not self.auth_routes:
            return Response(404)
        if method == "POST" and path == "/api/v1/auth/unlock":
            pin = (json.loads(request.content) if request.content else {}).get("pin")
            self.unlocks.append(pin)
            if self.operator_pin is None:
                return Response(200, json={"role": "operator", "token": None, "expires_in_s": None})
            if pin != self.operator_pin:
                err = {"error": "invalid_pin", "code": "INVALID_PIN", "message": "Invalid operator PIN"}
                return Response(403, json=err)
            tok = os.urandom(32).hex()
            self.op_sessions[tok] = time.monotonic() + self.op_ttl_s
            return Response(200, json={"role": "operator", "token": tok, "expires_in_s": self.op_ttl_s})
        if method == "POST" and path == "/api/v1/auth/lock":
            self.op_sessions.pop(token or "", None)
            return Response(200, json={"role": "program"})
        if method == "GET" and path == "/api/v1/auth/status":
            return Response(200, json=self.op_status(token))
        return Response(404)

    # ---- simulation --------------------------------------------------------
    def observation(self) -> dict:
        state = {"Fault": self.fault} if self.state == "Fault" else self.state
        return {
            "timestamp": time.monotonic(),
            "positions": list(self.positions),
            "velocities": [0.0] * DOF,
            "torques": [0.0] * DOF,
            "temperatures": [25.0] * DOF,
            "is_torqued": self.is_torqued,
            "safety_state": state,
            "epoch_id": self.epoch,
            "gravity_compensated": False,
            "gravity_torques": [],
            "driver_capabilities": {},
            "enable_state": "Enabled" if self.is_torqued else "Disabled",
            "feedback_age_ms": [0] * DOF,
            "disable_pending": False,
            "feedback_valid": True,
            "commanded_positions": list(self.positions),
            "action": self._public(self.action),
            **(self.devplat_fields() if self.devplat else {}),
        }

    @staticmethod
    def _public(action: dict | None) -> dict | None:
        return {k: v for k, v in action.items() if not k.startswith("_")} if action else None

    def devplat_fields(self) -> dict:
        fault = None
        if self.state == "EStop":
            fault = {"code": "ESTOP", "message": "E-stop latched", "recoverable": False}
        elif self.state == "Fault":
            code = {
                "WatchdogTimeout": "WATCHDOG_TIMEOUT",
                "FollowingError": "FOLLOWING_ERROR",
                "Collision": "COLLISION",
            }.get(self.fault, "OTHER")
            fault = {"code": code, "message": str(self.fault), "recoverable": code == "WATCHDOG_TIMEOUT"}
        prev = self.prev_action if time.monotonic() - self.prev_action_at <= 2.0 else None
        return {
            "fault": fault,
            "previous_action": self._public(prev),
            "residual_torques": [0.0] * 6,
            "collision": self.collision_field(),
            "motion_limit": self.motion_limit,
        }

    def collision_field(self) -> dict | None:
        if not (self.collision_cap and self.collision_cfg["enabled"]):
            return None
        trip = self.collision_state
        now = time.monotonic()
        return {
            "active": trip is not None,
            "joint": trip["joint"] if trip else None,
            "residual_nm": trip["residual_nm"] if trip else None,
            "threshold_nm": 6.0 if trip else None,
            "since_s": round(now - trip["since"], 2) if trip else None,
            "resume_in_s": round(max(0.0, trip["resume_at"] - now), 2) if trip else None,
            "trips_in_window": len(self.collision_trips),
            "enabled": True,
            "sensitivity": self.collision_cfg["sensitivity"],
        }

    def trip_collision(self, joint: int = 2, residual_nm: float = 7.1, resume_after_s: float = 0.3) -> None:
        """Test hook: a protective stop. Cancels the running action (code COLLISION), holds, resumes by itself
        after ``resume_after_s``; the (max_auto_resumes+1)-th trip escalates to a Fault with code COLLISION."""
        with self.lock:
            now = time.monotonic()
            self.collision_trips = [t for t in self.collision_trips if now - t < 60.0] + [now]
            if self.action_running():
                self.finish_action("failed", "COLLISION", f"joint J{joint} blocked ({residual_nm:.1f} N·m)")
            self.stop_motion()
            if len(self.collision_trips) > self.collision_max_auto_resumes:
                self.collision_state = None
                self.trigger_fault("Collision")
                return
            if self.state == "Moving":
                self.state = "Armed"
            self.collision_state = {
                "joint": joint,
                "residual_nm": residual_nm,
                "since": now,
                "resume_at": now + resume_after_s,
            }

    def capabilities(self) -> dict:
        caps = {"version": 5, "cartesian": True, "gripper": True, "grasp": True}
        if self.devplat:
            caps.update(version=6, obs_rate=True, fault_codes=True, poses=True, keepout=True)
            caps.update(place=self.place_cap, collision_guard=self.collision_cap)
            caps.update(safety_describe=self.describe_cap)
            caps.update(speed_cap=False, residual_torques=True, tick_stats=False)
        if self.grasp_tasks_cap:
            caps["grasp_tasks"] = True
        if self.grasp_backends_cap is not None:
            caps["grasp_backends"] = list(self.grasp_backends_cap)
        if self.yaw_outward_cap:
            caps["yaw_outward"] = True
        if self.move_path_joint_cap:
            caps["move_path_joint"] = True
        if self.measure_multiview_cap:
            caps["measure_multiview"] = True
        if self.gripper_zero_cap:
            caps["gripper_zero"] = True
        if self.sandbox_supported and self.sandbox_honors_policy_null_clear:
            caps["sandbox_policy_clear"] = True
        if self.teach:
            caps["teach"] = {"version": 1, "episodes": True, "sequences": True}
        return caps

    def trigger_fault(self, reason: str) -> None:
        self.state, self.fault = "Fault", reason
        self.epoch += 1
        self.stop_motion()

    def tick(self) -> None:
        with self.lock:
            now = time.monotonic()
            if (
                self.is_torqued
                and self.state in ("Armed", "Moving")
                and not self.pending_unload
                and now - self.last_heartbeat > self.lease_timeout
            ):
                self.trigger_fault("WatchdogTimeout")
            if self.collision_state and now >= self.collision_state["resume_at"]:
                self.collision_state = None
            if self.traj and not self.freeze_motion:
                start, end, t0, dur = self.traj
                a = min(1.0, (now - t0) / dur)
                self.positions = [s + (e - s) * a for s, e in zip(start, end)]
                running = self.action_running() and self.traj_action_id == self.action["id"]
                if running and self.action_failure and a >= 0.5 and self.action["kind"] != "park":
                    code, message = self.action_failure
                    self.finish_action("failed", code, message)
                    self.stop_motion()
                    self.state = "Armed"
                elif running and self.collision_next_actions > 0 and a >= 0.5 and self.action["kind"] != "park":
                    self.collision_next_actions -= 1
                    self.trip_collision(resume_after_s=0.2)
                elif a >= 1.0:
                    self.traj = None
                    if self.state == "Moving":
                        self.state = "Armed"
                    if self.pending_unload:
                        self.pending_unload = False
                        if self.fail_torque_cut or self.resting_violation():
                            self.state = "Armed"  # set_torque(false) failed -> mark_motion_finished
                        else:
                            self.is_torqued = False
                            self.state = "Idle"
                    if running:
                        self.complete_action()
                elif running:
                    self.action["progress"] = round(a, 3)
            elif self.servo_target is not None:
                if now - self.last_motion_frame > self.frame_timeout:
                    self.servo_target = None
                else:
                    step = 2.0 * TICK
                    self.positions = [
                        p + max(-step, min(step, t - p)) for p, t in zip(self.positions, self.servo_target)
                    ]
            self.tick_sequence(now)
            self.reconcile_action()
            text = json.dumps(self.observation())
        for conn_id in list(self.conns):
            hz, last = self.conn_hz.get(conn_id, (0, 0.0))
            if hz:
                if now - last < 1.0 / hz:
                    continue
                self.conn_hz[conn_id] = (hz, now)
            self.send(conn_id, text)

    def resting_violation(self) -> bool:
        return any(abs(p - h) > t for p, h, t in zip(self.positions, self.home, REST_TOL))

    # ---- actions -------------------------------------------------------------
    def action_running(self) -> bool:
        return self.action is not None and self.action["state"] == "running"

    def finish_action(self, state: str, code: str | None = None, message: str | None = None, **extra) -> None:
        if self.action.get("kind") == "sequence" and state != "done":
            extra.setdefault("failed_step", self.action.get("step_index"))
        self.action.update(state=state, code=code, message=message, finished_at=time.monotonic(), **extra)
        if state == "done":
            self.action["progress"] = 1.0
        self.traj_action_id = None

    def complete_action(self) -> None:
        kind = self.action["kind"]
        if kind == "park":
            if self.state == "Idle" and not self.is_torqued:
                self.finish_action("done")
            else:
                self.finish_action("failed", "UNLOAD_FAILED", "torque cut failed after unload")
        elif kind in ("gripper", "grasp") and self.action.get("_grasp"):
            contact = self.gripper_contact
            gap = GRIP_CLOSED - self.positions[6]
            holding = contact is not None and gap >= 0.30
            self.finish_action("done", holding=holding, gripper_gap_rad=round(gap, 4), settled=True)
        elif kind == "gripper_zero_check":
            self.finish_action("done", stop_rad=0.02, offset_rad=0.02, settled=True, **{"pass": True})
        elif kind == "measure_multiview":
            self.finish_action("done", settled=True, measurement=self.multiview_measurement)
        else:
            self.finish_action("done", settled=True)
        self.action.pop("_grasp", None)

    def reconcile_action(self) -> None:
        """armd §2.3: one place that ends a running action whose trajectory is gone."""
        if not self.action_running() or self.traj_action_id == self.action["id"] and self.traj is not None:
            return
        if self.seq_run is not None and self.seq_run["aid"] == self.action["id"]:
            return
        if self.state == "EStop":
            self.finish_action("failed", "ESTOP_ACTIVE", "EStop")
        elif self.state == "Fault":
            if self.fault == "WatchdogTimeout":
                self.finish_action("failed", "WATCHDOG", "watchdog park")
            else:
                self.finish_action("failed", "FAULT", str(self.fault))
        elif self.lease is None or self.lease["generation"] != self.action_gen:
            self.finish_action("cancelled", "LEASE_LOST", "lease released or taken over")
        else:
            self.finish_action("cancelled", self.cancel_reason, "")
        self.action.pop("_grasp", None)

    def start_action(self, kind: str, target: list[float], duration: float, tag=None, grasp=False) -> None:
        if self.action_running():
            self.finish_action("cancelled", "SUPERSEDED", "replaced by a new motion")
        if self.action is not None:
            self.prev_action, self.prev_action_at = dict(self.action), time.monotonic()
        aid = self.next_action_id
        self.next_action_id += 1
        self.action = {
            "id": aid,
            "kind": kind,
            "tag": tag,
            "state": "running",
            "code": None,
            "message": None,
            "progress": 0.0,
            "started_at": time.monotonic(),
            "finished_at": None,
            "holding": None,
            "gripper_gap_rad": None,
            "settled": None,
            "_grasp": grasp,
        }
        self.action_gen = self.lease["generation"] if self.lease else None
        self.start_traj(target, duration)
        self.traj_action_id = aid
        self.ack_extra = {"action_id": aid, "expected_duration_s": float(duration)}

    def execute_action(self, path: str, body: dict):
        if not self.actions_supported:
            return 400, "INVALID_COMMAND"
        err = self.motion_gate(self.positions)
        if err is not None:
            return err
        if self.traj is not None or self.servo_target is not None:
            return 409, "MOTION_BUSY"
        self.action_bodies.append((path, body))
        tag = body.get("tag")
        kind = path.rsplit("/", 1)[-1]
        if kind == "move_to":
            pos = body.get("position")
            if not isinstance(pos, list) or len(pos) != 3:
                return 400, "INVALID_COMMAND"
        elif kind == "move_relative":
            if body.get("frame") not in ("base", "tool", "camera") or len(body.get("d") or []) != 3:
                return 400, "INVALID_COMMAND"
        elif kind == "move_to_pose":
            if not self.devplat:
                return 400, "INVALID_COMMAND"
            pose = self.poses.get(body.get("name"))
            if pose is None:
                return 404, "POSE_NOT_FOUND"
        elif kind == "place":
            if not (self.devplat and self.place_cap):
                return 400, "INVALID_COMMAND"
            if (body.get("pose") is None) == (body.get("position") is None):
                return 400, "INVALID_COMMAND"
            if body.get("pose") is not None and body["pose"] not in self.poses:
                return 404, "POSE_NOT_FOUND"
        elif kind == "run_sequence":
            if not self.teach:
                return 400, "INVALID_COMMAND"
            return self.start_sequence(body)
        elif kind == "grasp":
            if not isinstance(body.get("label"), str) or len(body.get("box_norm") or []) != 4:
                return 400, "INVALID_COMMAND"
            if body.get("task") in self.unsupported_tasks:
                return 422, "TASK_UNSUPPORTED"
            if body.get("dry_run"):
                self.ack_extra = dict(self.dry_run_reply)
                return None
        elif kind == "gripper":
            if "width_m" in body:
                return 422, "UNSUPPORTED"
            cmd = body.get("command")
            if cmd not in ("open", "close", "move"):
                return 400, "INVALID_COMMAND"
        elif kind == "gripper_zero_check":
            pass
        elif kind == "measure_multiview":
            if not self.measure_multiview_cap:
                return 400, "INVALID_COMMAND"
            if not self.multiview_body_ok(body):
                return 400, "INVALID_COMMAND"
        else:
            return 400, "INVALID_COMMAND"
        if self.action_reject is not None:
            return self.action_reject
        target = list(self.positions)
        grasp = False
        if kind == "move_to_pose":
            target = list(pose["positions"])
            if not body.get("include_gripper"):
                target[6] = self.positions[6]
        elif kind == "place":
            target[6] = GRIP_OPEN if body.get("release", True) else self.positions[6]
        elif kind == "grasp":
            grasp = True
            contact = self.gripper_contact
            target[6] = contact + 0.15 if contact is not None else -0.05
        elif kind == "gripper_zero_check":
            target[6] = 0.02
        elif kind == "gripper":
            if cmd == "open":
                target[6] = GRIP_OPEN
            elif cmd == "move":
                target[6] = GRIP_CLOSED + float(body.get("fraction", 0.0)) * (GRIP_OPEN - GRIP_CLOSED)
            else:
                grasp = body.get("grasp", True)
                contact = self.gripper_contact if grasp else None
                target[6] = contact + 0.15 if contact is not None else -0.05  # squeeze past contact
        self.start_action(kind, target, self.action_duration, tag, grasp=grasp)
        return None

    @staticmethod
    def multiview_body_ok(body: dict) -> bool:
        """Contract §2 body: known keys and ranges."""
        known = {"label", "min_score", "target", "motion", "axes", "views"}
        known |= {"baseline_m", "speed_scale", "return_to_start", "debug"}
        if set(body) - known:
            return False
        if body.get("motion", "orbit") not in ("orbit", "translate") or body.get("axes", "x") not in ("x", "xy"):
            return False
        tgt = body.get("target")
        if tgt is not None and (not isinstance(tgt, dict) or len(tgt.get("box_norm") or []) != 4):
            return False
        ranges = {"min_score": (0.0, 1.0), "views": (2, 5), "baseline_m": (0.03, 0.12), "speed_scale": (0.1, 0.5)}
        return all(lo <= body[k] <= hi for k, (lo, hi) in ranges.items() if k in body)

    def stop_motion(self) -> None:
        self.traj = None
        self.servo_target = None
        self.pending_unload = False
        if self.seq_run is not None:  # a stop, fault, e-stop or lease change ends the whole run
            if self.seq_run.get("record") and self.recorder and self.recorder["owner"] == "sequence":
                self.recorder = None  # the aborted repeat's episode is discarded
            self.seq_run = None

    def run_ticker(self) -> None:
        while not self._stop.wait(TICK):
            self.tick()

    pending_unload = False

    # ---- transport ---------------------------------------------------------
    def send(self, conn_id: int, text: str) -> None:
        entry = self.conns.get(conn_id)
        if entry is None:
            return
        ws, lock = entry
        try:
            with lock:
                ws.send(text)
        except Exception:
            self.conns.pop(conn_id, None)

    def lease_valid(self, conn: int, generation: int) -> bool:
        lease = self.lease
        return (
            lease is not None
            and lease["conn"] == conn
            and lease["generation"] == generation
            and time.monotonic() - lease["acquired_at"] < self.lease_timeout
        )

    @staticmethod
    def _extract_bearer(headers) -> str | None:
        if not headers:
            return None
        auth = None
        for k, v in headers.items():
            if str(k).lower() == "authorization":
                auth = v
                break
        if not isinstance(auth, str):
            return None
        parts = auth.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
        return None

    def _token_remaining_s(self, token: str | None) -> int | None:
        if not token:
            return None
        exp = self.operator_tokens.get(token)
        if exp is None:
            return None
        rem = exp - time.monotonic()
        if rem <= 0:
            self.operator_tokens.pop(token, None)
            return None
        return max(1, int(rem))

    def _conn_is_operator(self, conn: int | None) -> bool:
        if self.operator_pin is None:
            return True
        if conn is None:
            return False
        return self._token_remaining_s(self.conn_tokens.get(conn)) is not None

    def handler(self, ws) -> None:
        with self.lock:
            conn = self._next_conn
            self._next_conn += 1
            self.conns[conn] = (ws, threading.Lock())
            self.conn_tokens[conn] = self._extract_bearer(getattr(ws.request, "headers", None))
            path = ws.request.path
            self.ws_paths.append(path)
            if "obs_hz=" in path:
                self.conn_hz[conn] = (int(path.split("obs_hz=")[1].split("&")[0]), 0.0)
            if self.obs_hz_cap:  # an armd that sends observations at a lower rate than requested
                hz = self.conn_hz.get(conn, (0, 0.0))[0] or self.obs_hz_cap
                self.conn_hz[conn] = (min(hz, self.obs_hz_cap), 0.0)
        local_gen = 0
        label: str | None = None
        last_seq: int | None = None
        last_req: int | None = None
        try:
            for text in ws:
                msg = json.loads(text)
                kind = msg.get("type", "")
                with self.lock:
                    reply, local_gen, label, last_seq, last_req = self.handle(
                        conn, msg, kind, local_gen, label, last_seq, last_req
                    )
                delay = self.ack_delays.get(msg.get("path", "")) if kind == "command" else None
                if reply is not None and delay:
                    # armd acks persisted commands after the disk write: the ack (with the epoch at
                    # processing time) can arrive after newer telemetry and after later requests' acks
                    threading.Timer(delay, self.send, (conn, json.dumps(reply))).start()
                elif reply is not None:
                    self.send(conn, json.dumps(reply))
                    if reply.get("type") == "lease_granted" and self.lose_after_grant:
                        # armd may revoke a lease right after granting it (preempt, expiry): the
                        # loss for the same generation then follows the grant on the wire.
                        self.lose_after_grant = False
                        self.send(conn, json.dumps({"type": "lease_lost", "generation": reply["generation"], "reason": "preempted"}))
        except ConnectionClosed:
            pass
        finally:
            with self.lock:
                self.conns.pop(conn, None)
                self.conn_tokens.pop(conn, None)
                if self.recorder is not None and self.recorder.get("conn") == conn:
                    self.recorder = None  # armd discards it 5 s after the owner disconnects
                if local_gen and self.lease and self.lease["conn"] == conn and self.lease["generation"] == local_gen:
                    self.lease = None
                    self.stop_motion()

    def handle(self, conn, msg, kind, local_gen, label, last_seq, last_req):
        if kind == "auth":
            tok = msg.get("token") if isinstance(msg.get("token"), str) and msg.get("token") else None
            self.conn_tokens[conn] = tok
            self.auth_msgs.append({**msg, "token": "<set>" if tok else None})
            st = self.op_status(tok)
            return {"type": "auth_ack", "seq": msg.get("seq"), **st}, local_gen, label, last_seq, last_req
        if kind in ("estop", "e_stop"):
            self.do_estop()
            return (
                {"type": "epoch_sync", "epoch_id": self.epoch, "safety_state": self.state},
                local_gen,
                label,
                last_seq,
                last_req,
            )
        if kind == "acquire_lease":
            client_id = msg.get("client_id") or ""
            self.acquires.append((client_id, bool(msg.get("force"))))
            seq = msg.get("seq")
            if not client_id or len(client_id) > 128:
                return (
                    {"type": "lease_rejected", "error": "invalid_client_id", "seq": seq},
                    local_gen,
                    label,
                    last_seq,
                    last_req,
                )
            if msg.get("force") and not self._conn_is_operator(conn):
                return (
                    {
                        "type": "lease_rejected",
                        "error": "OPERATOR_REQUIRED",
                        "code": "OPERATOR_REQUIRED",
                        "message": "operator authentication required for force lease takeover",
                        "seq": seq,
                    },
                    local_gen,
                    label,
                    last_seq,
                    last_req,
                )
            lease = self.lease
            active = lease is not None and time.monotonic() - lease["acquired_at"] < self.lease_timeout
            if active and lease["conn"] != conn and not msg.get("force"):
                return (
                    {"type": "lease_rejected", "error": "controller_busy", "seq": seq},
                    local_gen,
                    label,
                    last_seq,
                    last_req,
                )
            evicted = lease["conn"] if active and lease["conn"] != conn else None
            if not (active and lease["conn"] == conn):
                self.gen_counter += 1
                self.lease = {"conn": conn, "generation": self.gen_counter, "acquired_at": time.monotonic()}
                self.stop_motion()
            if evicted is not None:
                self.send(
                    evicted,
                    json.dumps({"type": "lease_lost", "generation": lease["generation"], "reason": "preempted"}),
                )
            gen = self.lease["generation"]
            return (
                {"type": "lease_granted", "client_id": client_id, "generation": gen, "seq": seq},
                gen,
                client_id,
                None,
                last_req,
            )

        generation = msg.get("generation") or 0
        label_ok = "client_id" not in msg or msg["client_id"] == label
        authorized = (
            local_gen != 0
            and (generation == local_gen or (kind == "heartbeat" and generation == 0))
            and label_ok
            and self.lease_valid(conn, local_gen)
        )
        if kind == "servo" and msg.get("generation") is None:
            return {"type": "servo_reject", "reason": "missing_generation"}, local_gen, label, last_seq, last_req
        if not authorized:
            if kind == "command":
                return (
                    {
                        "type": "command_reject",
                        "request_id": msg.get("request_id"),
                        "status": 409,
                        "code": "LEASE_LOST",
                        "error": "LEASE_LOST",
                        "message": "This connection does not own an active lease",
                        "epoch_id": self.epoch,
                    },
                    local_gen,
                    label,
                    last_seq,
                    last_req,
                )
            if kind == "release_lease":
                return {"type": "lease_released", "success": False}, local_gen, label, last_seq, last_req
            return {"type": "lease_lost", "generation": local_gen}, local_gen, label, last_seq, last_req
        if kind == "release_lease":
            self.lease = None
            self.stop_motion()
            return {"type": "lease_released", "success": True}, 0, None, last_seq, last_req
        if msg.get("epoch_id") != self.epoch:
            if kind == "command":
                return (
                    {
                        "type": "command_reject",
                        "request_id": msg.get("request_id"),
                        "status": 409,
                        "code": "EPOCH_MISMATCH",
                        "error": "EPOCH_MISMATCH",
                        "message": "Command epoch is no longer current",
                        "epoch_id": self.epoch,
                    },
                    local_gen,
                    label,
                    last_seq,
                    last_req,
                )
            return (
                {"type": "epoch_sync", "epoch_id": self.epoch, "safety_state": self.state},
                local_gen,
                label,
                last_seq,
                last_req,
            )
        if kind == "heartbeat":
            self.heartbeats += 1
            self.lease["acquired_at"] = time.monotonic()
            self.last_heartbeat = time.monotonic()
            return None, local_gen, label, last_seq, last_req
        if kind == "command":
            rid = msg.get("request_id")
            if not isinstance(rid, int) or (last_req is not None and rid <= last_req):
                return (
                    {
                        "type": "command_reject",
                        "request_id": rid,
                        "status": 400,
                        "code": "INVALID_COMMAND",
                        "error": "INVALID_COMMAND",
                        "message": "request_id must be present and strictly increase",
                    },
                    local_gen,
                    label,
                    last_seq,
                    last_req,
                )
            last_req = rid
            path = msg.get("path", "")
            if path in OP_WS and not self.is_operator(self.conn_tokens.get(conn)):
                return (
                    {"type": "command_reject", "request_id": rid, "status": 403, **self.op_required(path),
                     "epoch_id": self.epoch},
                    local_gen,
                    label,
                    last_seq,
                    last_req,
                )
            self.commands.append(path)
            self.ack_extra = {}
            self._cur_client, self._cur_conn = label, conn
            rev_err = self.check_revision(path, msg.get("body") or {}) if path in REV_WRITES else None
            if rev_err is not None:
                return (
                    {"type": "command_reject", "request_id": rid, "status": rev_err[0], "code": rev_err[1],
                     "error": rev_err[1], "epoch_id": self.epoch, **rev_err[2]},
                    local_gen,
                    label,
                    last_seq,
                    last_req,
                )
            body = msg.get("body") or {}
            err = self.execute(path, body, conn=conn)
            # poses / keep-out / collision / gripper bump their revision in execute(); sequences here
            if err is None and path in REV_WRITES and REV_WRITES[path][0] == "sequences":
                self.revs["sequences"] += 1
            if err is None:
                return (
                    {
                        "type": "command_ack",
                        "request_id": rid,
                        "status": "accepted",
                        "epoch_id": self.epoch,
                        "safety_state": self.state,
                        "is_torqued": self.is_torqued,
                        **self.ack_extra,
                    },
                    local_gen,
                    label,
                    last_seq,
                    last_req,
                )
            return (
                {
                    "type": "command_reject",
                    "request_id": rid,
                    "status": err[0],
                    "code": err[1],
                    "error": err[1],
                    "message": err[1],
                    "epoch_id": self.epoch,
                    **(err[2] if len(err) > 2 else {}),
                    **{k: v for k, v in self.ack_extra.items() if k in ("sequences", "step", "owner")},
                },
                local_gen,
                label,
                last_seq,
                last_req,
            )
        if kind == "servo":
            seq = msg.get("sequence_id")
            if seq is None:
                return {"type": "servo_reject", "reason": "missing_sequence_id"}, local_gen, label, last_seq, last_req
            if last_seq is not None and not 0 < seq - last_seq <= 1000:
                return {"type": "servo_reject", "reason": "invalid_sequence_id"}, local_gen, label, last_seq, last_req
            last_seq = seq
            err = self.motion_gate(msg.get("positions") or [], servo=True)
            if err is not None:
                return (
                    {
                        "type": "servo_reject",
                        "status": err[0],
                        "code": err[1],
                        "error": err[1],
                        "message": err[1],
                        "epoch_id": self.epoch,
                    },
                    local_gen,
                    label,
                    last_seq,
                    last_req,
                )
            target = list(msg["positions"])
            if any(abs(t - p) > SERVO_JUMP for i, (t, p) in enumerate(zip(target, self.positions)) if i != 6):
                self.dropped_servo_frames += 1  # armd discards the frame without a reply
                self.servo_target = None
                return None, local_gen, label, last_seq, last_req
            self.servo_target = target
            self.servo_log.append((seq, target, list(self.positions)))
            self.last_motion_frame = self.last_heartbeat = time.monotonic()
            self.state = "Moving"
            return None, local_gen, label, last_seq, last_req
        return None, local_gen, label, last_seq, last_req

    def motion_gate(self, targets, servo=False):
        if self.collision_state and self.state in ("Armed", "Moving"):
            return 409, "COLLISION_HOLD"
        if self.state == "EStop":
            return 409, "ESTOP_ACTIVE"
        if self.state == "Fault":
            return 409, "FAULT_ACTIVE"
        if self.state not in ("Armed", "Moving") or self.pending_rearm or (servo and self.traj is not None):
            return 412, "NOT_ARMED"
        if len(targets) != DOF:
            return 400, "SAFETY_ERROR"
        if any(not lo <= t <= hi for t, (lo, hi) in zip(targets, LIMITS)):
            return 400, "SOFT_LIMIT_EXCEEDED"
        return None

    def start_motion(self, kind, target, duration):
        if self.actions_supported:
            self.start_action(kind, list(target), max(float(duration or 0.3), 0.05))
            if not self.motion_ack_action_id:
                self.ack_extra = {}
        else:
            self.start_traj(target, duration)

    def start_traj(self, target, duration):
        self.traj = (list(self.positions), list(target), time.monotonic(), max(float(duration or 0.3), 0.05))
        self.servo_target = None
        self.state = "Moving"
        self.last_heartbeat = time.monotonic()

    def execute(self, path, body, conn: int | None = None):
        if path == "/api/v1/torque":
            enable = body.get("enable")
            if not isinstance(enable, bool):
                return 400, "INVALID_COMMAND"
            if self.state == "EStop":
                return 409, "ESTOP_ACTIVE"
            if self.state == "Fault":
                return 409, "FAULT_ACTIVE"
            if not enable and (not self.resting_pose or self.resting_violation()):
                return 409, "ARM_NOT_AT_RESTING_POSE"
            self.stop_motion()
            self.is_torqued = enable
            self.state = "Armed" if enable else "Idle"
            self.pending_rearm = False
            self.last_heartbeat = time.monotonic()
            return None
        if path == "/api/v1/safety/clear_fault":
            if not self._conn_is_operator(conn):
                return 403, "OPERATOR_REQUIRED"
            if self.state in ("EStop", "Fault"):
                self.state, self.fault = "Idle", None
                self.collision_state, self.collision_trips = None, []
                self.epoch += 1
                self.pending_rearm = True
            return None
        if path == "/api/v1/safety/collision":
            if not (self.devplat and self.collision_cap):
                return 400, "INVALID_COMMAND"
            if not self._conn_is_operator(conn):
                return 403, "OPERATOR_REQUIRED"
            if "expected_revision" in body and body["expected_revision"] != self.collision_revision:
                return 409, "POLICY_REVISION_MISMATCH"
            self.collision_bodies.append(dict(body))
            if "enabled" in body:
                self.collision_cfg["enabled"] = bool(body["enabled"])
            if body.get("sensitivity") in ("low", "medium", "high"):
                self.collision_cfg["sensitivity"] = body["sensitivity"]
            self.collision_revision += 1
            if self.revisions_enabled or self.operator_pin is not None or "expected_revision" in body:
                self.ack_extra["revision"] = self.collision_revision
            return None
        if path == "/api/v1/gripper/calibration":
            if not self._conn_is_operator(conn):
                return 403, "OPERATOR_REQUIRED"
            if "expected_revision" in body and body["expected_revision"] != self.gripper_calib_revision:
                return 409, "POLICY_REVISION_MISMATCH"
            if "offset_rad" in body:
                self.gripper_calib["offset_rad"] = float(body["offset_rad"])
            if "jaw_opening" in body and isinstance(body["jaw_opening"], dict):
                self.gripper_calib["jaw_opening"] = dict(body["jaw_opening"])
            self.gripper_calib["calibrated"] = True
            self.gripper_calib_revision += 1
            if self.revisions_enabled or self.operator_pin is not None or "expected_revision" in body:
                self.ack_extra["revision"] = self.gripper_calib_revision
            self.ack_extra["persisted"] = True
            return None
        if path.startswith("/api/v1/action/"):
            return self.execute_action(path, body)
        if path == "/api/v1/motion/jog":
            err = self.motion_gate(body.get("target_positions") or [])
            if err is None:
                self.start_motion("joint_move", body["target_positions"], body.get("duration_secs"))
            return err
        if path == "/api/v1/motion/home":
            err = self.motion_gate(self.home)
            if err is None:
                self.start_motion("home", self.home, body.get("duration_secs"))
            return err
        if path == "/api/v1/motion/unload":
            if not self.resting_pose:
                return 422, "UNSUPPORTED"
            if self.state not in ("Armed", "Moving"):
                return 412, "NOT_ARMED"
            self.start_motion("park", self.home, 0.3)
            self.pending_unload = True
            return None
        if path in ("/api/v1/poses/save", "/api/v1/poses/delete"):
            if not self.devplat:
                return 400, "INVALID_COMMAND"
            if not self._conn_is_operator(conn):
                return 403, "OPERATOR_REQUIRED"
            if "expected_revision" in body and body["expected_revision"] != self.poses_revision:
                return 409, "POLICY_REVISION_MISMATCH", {"current_revision": self.poses_revision}
            name = body.get("name")
            if not isinstance(name, str) or not name:
                return 400, "INVALID_COMMAND"
            if path.endswith("delete"):
                pose = self.poses.get(name)
                if pose is None:
                    return 404, "POSE_NOT_FOUND"
                users = self.users_of("pose_id", pose.get("id"))
                if users:
                    self.ack_extra = {"sequences": users}
                    return 409, "IN_USE"
                del self.poses[name]
            else:
                positions = list(body.get("positions") or self.positions)
                if len(positions) != DOF:
                    return 400, "INVALID_COMMAND"
                pose = {"name": name, "positions": positions, "tcp": None, "saved_at_ms": 1}
                if self.teach:
                    pose["id"] = (self.poses.get(name) or {}).get("id") or self.new_id()
                    pose["stale"] = None  # armd: null or {reason, at}; a re-save clears it
                    self.stale_ids.discard(pose["id"])
                self.poses[name] = pose
            self.poses_revision += 1
            if self.revisions_enabled or self.operator_pin is not None or "expected_revision" in body:
                self.ack_extra["revision"] = self.poses_revision
            return None
        if self.teach and path.startswith(("/api/v1/sequences/", "/api/v1/record/", "/api/v1/episodes/", "/api/v1/datasets/")):
            return self.execute_teach(path, body)
        if path == "/api/v1/workspace/keepout":
            if not self._conn_is_operator(conn):
                return 403, "OPERATOR_REQUIRED"
            boxes = body.get("boxes")
            if not self.devplat or not isinstance(boxes, list) or len(boxes) > 16:
                return 400, "INVALID_COMMAND"
            if "expected_revision" in body and body["expected_revision"] != self.keepout_revision:
                return 409, "POLICY_REVISION_MISMATCH"
            self.keepout = [dict(b) for b in boxes]
            self.keepout_revision += 1
            if self.revisions_enabled or self.operator_pin is not None or "expected_revision" in body:
                self.ack_extra["revision"] = self.keepout_revision
            return None
        if path == "/api/v1/gripper/calibration" and self.serve_gripper_calibration:
            self.gripper_calibration = dict(body)
            return None
        if path == "/api/v1/motion/stop":
            self.cancel_reason = "STOPPED"
            self.stop_motion()
            if self.state == "Moving":
                self.state = "Armed"
            return None
        return 400, "INVALID_COMMAND"

    # ---- teach v1 ------------------------------------------------------------
    def new_id(self) -> str:
        return f"01J{next(self._ids):023d}"  # 26 Crockford base32 characters, like a ULID

    def users_of(self, field: str, ref: str | None) -> list[str]:
        return [sid for sid, sq in self.sequences.items() if any(st.get(field) == ref for st in sq["steps"])]

    def add_episode(self, frames: int = 50, dataset: str = "default", task: str = "", source: str = "sdk",
                    dt: float = 0.02, **extra) -> dict:
        """Store an episode: ``frames`` samples ``dt`` apart, J1 ramping 0 -> 0.2 rad."""
        eid = self.new_id()
        ts = [100.0 + i * dt for i in range(frames)]
        states = [q(0.2 * i / max(1, frames - 1)) for i in range(frames)]
        side = {
            "id": eid,
            "dataset": dataset,
            "task": task,
            "source": source,
            "outcome": "ok",
            "recorded_at": "2026-11-19T10:00:00Z",
            "duration_s": round(ts[-1] - ts[0], 6),
            "frames": frames,
            "joint_names": [f"joint_{i + 1}" for i in range(DOF)],
            "units": "rad",
            "joint_zero": dict(self.joint_zero),
            "profile_id": "b601dm",
            "armd_version": "1.5.0-test",
            "fps_nominal": round(1.0 / dt),
            **extra,
        }
        self.episodes[eid] = side
        self.datasets.add(dataset)
        self.episode_data[eid] = episode_parquet(ts, states, states)
        return side

    def public_episode(self, eid: str) -> dict:
        return {**self.episodes[eid], "stale": eid in self.stale_ids}

    def execute_teach(self, path: str, body: dict):
        if path == "/api/v1/sequences/save":
            name = body.get("name")
            steps = body.get("steps")
            if not isinstance(name, str) or not name or not isinstance(steps, list) or not 0 < len(steps) <= 200:
                return 400, "INVALID_COMMAND"
            pose_ids = {p.get("id") for p in self.poses.values()}
            for i, st in enumerate(steps):
                missing = (st.get("type") == "pose" and st.get("pose_id") not in pose_ids) or (
                    st.get("type") == "replay" and st.get("episode_id") not in self.episodes
                )
                if missing:
                    self.ack_extra = {"step": i}
                    return 422, "SEQUENCE_REF_MISSING"
                if st.get("type") == "pose" and not 0.1 <= float(st.get("speed_scale", 1.0)) <= 1.0:
                    return 400, "INVALID_COMMAND"
            sid = body.get("id")
            if sid is not None and sid not in self.sequences:
                return 404, "SEQUENCE_NOT_FOUND"
            if any(sq["name"] == name and k != sid for k, sq in self.sequences.items()):
                return 409, "NAME_TAKEN"
            old = self.sequences.get(sid) if sid else None
            if old is not None and body.get("rev") is not None and body["rev"] != old["rev"]:
                return 409, "SEQUENCE_CONFLICT"
            sid = sid or self.new_id()
            seq = {
                "id": sid,
                "name": name,
                "description": body.get("description", ""),
                "steps": [dict(st) for st in steps],
                "created_at": (old or {}).get("created_at", "2026-11-19T10:00:00Z"),
                "updated_at": "2026-11-19T10:00:01Z",
                "rev": (old["rev"] + 1) if old else 1,
            }
            self.sequences[sid] = seq
            self.ack_extra = {"sequence": json.loads(json.dumps(seq))}
            return None
        if path == "/api/v1/sequences/delete":
            return None if self.sequences.pop(body.get("id"), None) else (404, "SEQUENCE_NOT_FOUND")
        if path == "/api/v1/datasets/create":
            name = body.get("name")
            if not isinstance(name, str) or not name:
                return 400, "INVALID_COMMAND"
            if name in self.datasets:
                return 409, "DATASET_EXISTS"
            self.datasets.add(name)
            return None
        if path == "/api/v1/record/start":
            if (body.get("dataset") or "default") not in self.datasets:
                return 404, "DATASET_NOT_FOUND"
            if self.recorder is not None:
                self.ack_extra = {"owner": self.recorder["owner"]}
                return 409, "RECORDER_BUSY"
            self.recorder = {
                "recording_id": self.new_id(),
                "owner": self._cur_client,
                "dataset": body.get("dataset") or "default",
                "task": body.get("task") or "",
                "source": body.get("source") or "sdk",
                "conn": self._cur_conn,
            }
            self.ack_extra = {"recording_id": self.recorder["recording_id"], "owner": self._cur_client}
            return None
        if path == "/api/v1/record/stop":
            rec = self.recorder
            if rec is None:
                return 409, "NOT_RECORDING"
            if rec["owner"] != self._cur_client:
                return 403, "RECORDER_NOT_OWNER"
            self.recorder = None
            if body.get("save"):
                side = self.add_episode(dataset=rec["dataset"], task=rec["task"], source=rec["source"])
                if body.get("outcome"):
                    side["outcome"] = body["outcome"]
                self.ack_extra = {"episode": dict(side)}
            else:
                self.ack_extra = {"discarded": True}
            return None
        if path == "/api/v1/episodes/update":
            side = self.episodes.get(body.get("id"))
            if side is None:
                return 404, "EPISODE_NOT_FOUND"
            for k in ("task", "dataset"):
                if body.get(k) is not None:
                    side[k] = body[k]
            return None
        if path == "/api/v1/episodes/delete":
            eid = body.get("id")
            if eid not in self.episodes:
                return 404, "EPISODE_NOT_FOUND"
            users = self.users_of("episode_id", eid)
            if users:
                self.ack_extra = {"sequences": users}
                return 409, "IN_USE"
            del self.episodes[eid]
            self.episode_data.pop(eid, None)
            return None
        return 400, "INVALID_COMMAND"

    def step_duration(self, st: dict) -> float:
        if st["type"] == "wait":
            return float(st["s"]) * self.wait_scale
        if st["type"] == "replay":
            return 0.1
        return self.action_duration

    def start_sequence(self, body: dict):
        seq = self.sequences.get(body.get("id"))
        if seq is None:
            return 404, "SEQUENCE_NOT_FOUND"
        repeat = body.get("repeat", 1)
        if not isinstance(repeat, int) or not 1 <= repeat <= 100:
            return 400, "INVALID_COMMAND"
        steps = seq["steps"]
        first = int(body.get("from_step") or 0)
        if not 0 <= first < len(steps):
            return 400, "INVALID_COMMAND"
        idx = [first] if body.get("single_step") else list(range(first, len(steps)))
        if not body.get("allow_stale"):
            for i in idx:
                ref = steps[i].get("pose_id") or steps[i].get("episode_id")
                if ref in self.stale_ids:
                    self.ack_extra = {"step": i}
                    return 409, "DATA_STALE"
        record = body.get("record")
        if record and record.get("dataset") not in self.datasets:
            return 404, "DATASET_NOT_FOUND"
        if record and self.recorder is not None:
            return 409, "RECORDER_BUSY"
        if self.action_running():
            self.finish_action("cancelled", "SUPERSEDED", "replaced by a new motion")
        if self.action is not None:
            self.prev_action, self.prev_action_at = dict(self.action), time.monotonic()
        aid = self.next_action_id
        self.next_action_id += 1
        plan = [(r, i, steps[i]) for r in range(repeat) for i in idx]
        # pin pose targets at start: an edit during the run does not change it
        pinned = {p["id"]: list(p["positions"]) for p in self.poses.values() if p.get("id")}
        self.action = {
            "id": aid,
            "kind": "sequence",
            "tag": body.get("tag"),
            "state": "running",
            "code": None,
            "message": None,
            "progress": 0.0,
            "started_at": time.monotonic(),
            "finished_at": None,
            "holding": None,
            "gripper_gap_rad": None,
            "settled": None,
            "phase": None,
            "step_index": None,
            "step_type": None,
            "repeat_index": 0,
            "repeats": repeat,
            "sequence_id": seq["id"],  # armd: id stays the numeric action id
            "episodes": [],
        }
        self.action_gen = self.lease["generation"] if self.lease else None
        self.traj_action_id = None
        self.seq_run = {"aid": aid, "plan": plan, "k": -1, "until": 0.0, "record": record, "pinned": pinned,
                        "sequence_id": seq["id"]}
        self.state = "Moving"
        self.last_heartbeat = time.monotonic()
        expected = sum(self.step_duration(st) for _, _, st in plan) + 0.5
        if self.sequence_expected is not None:
            expected = self.sequence_expected / 2
        self.ack_extra = {"action_id": aid, "expected_duration_s": round(expected * 2, 3)}
        return None

    def tick_sequence(self, now: float) -> None:
        run = self.seq_run
        if run is None or not self.action_running() or self.action["id"] != run["aid"]:
            return
        if run["k"] >= 0 and (self.traj is not None or now < run["until"]):
            return
        prev_rep = run["plan"][run["k"]][0] if run["k"] >= 0 else None
        run["k"] += 1
        k = run["k"]
        done = k >= len(run["plan"])
        rep_now = None if done else run["plan"][k][0]
        if run["record"] and prev_rep is not None and prev_rep != rep_now and self.recorder:
            self.recorder = None  # repeat finished: save its episode
            rec = run["record"]
            side = self.add_episode(dataset=rec.get("dataset", "default"), task=rec.get("task") or "", source="sequence",
                                    sequence_id=run["sequence_id"], repeat_index=prev_rep)
            self.action["episodes"] = self.action.get("episodes", []) + [side["id"]]
        if done:
            self.seq_run = None
            if self.state == "Moving":
                self.state = "Armed"
            self.finish_action("done", settled=True)
            return
        r, i, st = run["plan"][k]
        if run["record"] and self.recorder is None:
            self.recorder = {"recording_id": self.new_id(), "owner": "sequence"}
        self.action.update(step_index=i, step_type=st["type"], repeat_index=r, phase="run",
                           progress=round(k / len(run["plan"]), 3))
        if self.sequence_fail is not None and self.sequence_fail[0] == i:
            self.seq_run = None
            if run["record"] and self.recorder and self.recorder["owner"] == "sequence":
                self.recorder = None
            self.state = "Armed"
            self.finish_action("failed", self.sequence_fail[1], f"step {i} failed", failed_step=i)
            return
        target = list(self.positions)
        if st["type"] == "pose":
            pos = run["pinned"][st["pose_id"]]
            target[:6] = pos[:6]
            if st.get("gripper") == "pose":
                target[6] = pos[6]
        elif st["type"] == "gripper":
            target[6] = {"open": GRIP_OPEN, "close": GRIP_CLOSED}.get(
                st["action"], GRIP_CLOSED + float(st.get("fraction", 0.0)) * (GRIP_OPEN - GRIP_CLOSED)
            )
        if st["type"] in ("pose", "gripper"):
            self.start_traj(target, self.step_duration(st))
            self.state = "Moving"
        else:
            run["until"] = now + self.step_duration(st)

    def rest_teach(self, request: Request) -> Response:
        path, method = request.url.path, request.method
        parts = path.strip("/").split("/")  # api v1 <kind> [id] [data]
        if method == "GET" and path == "/api/v1/sequences":
            return Response(200, json={"sequences": list(self.sequences.values())})
        if method == "GET" and len(parts) == 4 and parts[2] == "sequences":
            seq = self.sequences.get(parts[3])
            if seq is None:
                return Response(404, json={"code": "SEQUENCE_NOT_FOUND", "message": "no such sequence"})
            return Response(200, json=seq)
        if method == "GET" and path == "/api/v1/episodes":
            ds = request.url.params.get("dataset")
            out = [self.public_episode(e) for e in sorted(self.episodes, reverse=True)]
            out = [e for e in out if ds is None or e["dataset"] == ds]
            if request.url.params.get("limit"):
                out = out[: int(request.url.params["limit"])]
            return Response(200, json={"episodes": out})
        if method == "GET" and len(parts) in (4, 5) and parts[2] == "episodes":
            eid = parts[3]
            if eid not in self.episodes:
                return Response(404, json={"code": "EPISODE_NOT_FOUND", "message": "no such episode"})
            if len(parts) == 5 and parts[4] == "data":
                return HttpResponse(200, self.episode_data[eid], {"Content-Type": "application/vnd.apache.parquet"})
            return Response(200, json=self.public_episode(eid))
        if method == "GET" and path == "/api/v1/datasets":
            names = self.datasets | {e["dataset"] for e in self.episodes.values()}
            out = []
            for n in sorted(names):
                eps = [e for e in self.episodes.values() if e["dataset"] == n]
                out.append({"name": n, "episodes": len(eps), "duration_s": sum(e["duration_s"] for e in eps),
                            "bytes": sum(len(self.episode_data.get(e["id"], b"")) for e in eps)})
            return Response(200, json={"datasets": out})
        if method == "POST" and path == "/api/v1/episodes/import":
            files = parse_multipart(request.headers.get("content-type", ""), request.content)
            try:
                side = json.loads(files["sidecar"])
                data = files["parquet"]
            except (KeyError, ValueError):
                return Response(400, json={"code": "IMPORT_INVALID", "reason": "parquet and sidecar parts required"})
            names = [f"joint_{i + 1}" for i in range(DOF)]
            reason = self.import_reason
            if reason is not None:
                pass
            elif side.get("units") != "rad":
                reason = f"units must be rad, got {side.get('units')!r}"
            elif side.get("joint_names") != names:
                reason = "joint_names do not match the profile"
            else:
                import pyarrow.parquet as pq

                table = pq.read_table(io.BytesIO(data))
                for row in table.column("observation.state").to_pylist():
                    if any(not lo <= v <= hi for v, (lo, hi) in zip(row, LIMITS)):
                        reason = "state outside the soft limits"
                        break
            if reason is not None:
                return Response(422, json={"code": "IMPORT_INVALID", "reason": reason, "message": reason})
            eid = self.new_id()
            self.imports.append((data, side))
            self.episodes[eid] = {**side, "id": eid, "source": "import"}
            self.episode_data[eid] = data
            return Response(200, json={"id": eid})
        return Response(404)

    def do_estop(self) -> None:
        self.state, self.fault = "EStop", None
        self.epoch += 1
        self.stop_motion()

    # ---- REST (served through MockTransport) -------------------------
    def rest(self, request: Request) -> Response:
        res = self._rest(request)
        store = REV_GETS.get(request.url.path)
        if store and request.method == "GET" and res.status == 200:
            # GET replies carry ``revision`` once revisions are visible (``revisions_enabled`` or operator auth
            # on, like armd-rc11); ``revisions = False`` models a pre-revision armd (never the field)
            data = res.json()
            if isinstance(data, dict):
                if self.revisions and (self.revisions_enabled or self.operator_pin is not None):
                    data["revision"] = self.revs[store]
                else:
                    data.pop("revision", None)
                return Response(200, json=data)
        return res

    def _rest(self, request: Request) -> Response:
        path, method = request.url.path, request.method
        with self.lock:
            token = self.bearer(request.headers.get("authorization"))
            self.rest_auth.append((method, path, request.headers.get("authorization")))
            auth_reply = self.rest_auth_routes(request, token)
            if auth_reply is not None:
                return auth_reply
            if path in OP_REST and method == "POST" and not self.is_operator(token):
                return Response(403, json=self.op_required(path))
            if method == "GET" and path == "/api/v1/gripper/calibration" and self.serve_gripper_calibration:
                return Response(200, json={"offset_rad": None, "jaw_opening": None, "calibrated": False})
            if method == "GET" and path == "/api/v1/observation":
                if self.observation_error is not None:
                    status = self.observation_error[0]
                    code = self.observation_error[1]
                    msg = (
                        self.observation_error[2]
                        if len(self.observation_error) > 2
                        else f"observation error ({code})"
                    )
                    return Response(status, json={"error": code, "code": code, "message": msg})
                return Response(200, json=self.observation())
            if method == "GET" and path == "/api/v1/calibration" and self.calibration_doc is not None:
                return Response(200, json=self.calibration_doc)
            if method == "GET" and path == "/api/v1/observation/schema":
                return Response(
                    200,
                    json={
                        "dof": DOF,
                        "joint_names": [f"joint_{i + 1}" for i in range(DOF)],
                        "fields": [],
                        "capabilities": self.capabilities(),
                        **(
                            {
                                "profile_id": "b601dm",
                                "model_joint_map": [
                                    {"sign": 1.0, "offset_rad": o}
                                    for o in (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                                ],
                                "active_tool": {
                                    "schema_version": 1,
                                    "id": "default",
                                    "is_stock": True,
                                    "kind": "gripper",
                                    "tcp_offset_m": [0.0, 0.0, 0.0],
                                    "config_digest": "v1:4d9ba4f81085d7ee9cbf2b17ce608f0b6b420d6014789ae22cd109163dac993d",
                                    "pack_digest": None,
                                    "commissioning_required": False,
                                },
                            }
                            if self.devplat
                            else {}
                        ),
                        **({"servo_max_lead_rad": self.servo_max_lead_rad} if self.servo_max_lead_rad else {}),
                        "limits": [
                            {
                                "name": f"joint_{i + 1}",
                                "min_position": lo,
                                "max_position": hi,
                                "max_velocity": 2.0,
                                "max_acceleration": 5.0,
                            }
                            for i, (lo, hi) in enumerate(LIMITS)
                        ],
                    },
                )
            if method == "GET" and path == "/api/v1/gripper/calibration":
                data = dict(self.gripper_calib)
                if self.revisions_enabled or self.operator_pin is not None:
                    data["revision"] = self.gripper_calib_revision
                return Response(200, json=data)
            teach_path = path.startswith(("/api/v1/sequences", "/api/v1/episodes")) or path == "/api/v1/datasets"
            if self.teach and teach_path:
                return self.rest_teach(request)
            if method == "GET" and path == "/api/v1/poses" and self.devplat:
                stale = {
                    "reason": "software zero of joints [1]; taught with the old zero",
                    "at": "2026-11-19T10:00:00Z",
                }
                data: dict = {
                    "poses": [
                        {**p, "stale": stale} if p.get("id") in self.stale_ids else p for p in self.poses.values()
                    ]
                }
                if self.revisions_enabled or self.operator_pin is not None:
                    data["revision"] = self.poses_revision
                return Response(200, json=data)
            if method == "GET" and path == "/api/v1/safety/collision" and self.devplat and self.collision_cap:
                scale = {"low": 1.5, "medium": 1.0, "high": 0.7}[self.collision_cfg["sensitivity"]]
                data = {
                    **self.collision_cfg,
                    "thresholds_nm": [round(x * scale, 2) for x in [6, 6, 6, 2.5, 2.5, 2.5]],
                }
                if self.revisions_enabled or self.operator_pin is not None:
                    data["revision"] = self.collision_revision
                return Response(200, json=data)
            if method == "GET" and path == "/api/v1/safety/describe" and self.devplat and self.describe_cap:
                return Response(
                    200,
                    json=json.loads((pathlib.Path(__file__).parent / "fixtures" / "safety_describe.json").read_text()),
                )
            if method == "GET" and path == "/api/v1/workspace/keepout" and self.devplat:
                if self.profile_keepout:
                    boxes = [
                        {**b, "source": "profile"} for b in self.profile_keepout
                    ] + [
                        {**b, "source": "runtime"} for b in self.keepout
                    ]
                    source = "mixed" if self.keepout else "profile"
                else:
                    boxes = list(self.keepout)
                    source = "runtime" if self.keepout else "profile"
                data = {"boxes": boxes, "source": source}
                if self.revisions_enabled or self.operator_pin is not None:
                    data["revision"] = self.keepout_revision
                return Response(200, json=data)
            if method == "GET" and path == "/api/v1/vision/mode":
                return Response(200, json={"api_version": 2, "mode": "off", "per_request_pipelines": True})
            if method == "POST" and path == "/api/v1/detection/trigger":
                self.trigger_bodies.append(json.loads(request.content) if request.content else None)
                return Response(
                    200,
                    json={
                        "api_version": 2,
                        "success": True,
                        "frame_id": 7,
                        "ts_ms": 1000,
                        "detections": self.detections,
                    },
                )
            if method == "POST" and path == "/api/v1/grasp/measure" and self.measure_route:
                self.measure_bodies.append(json.loads(request.content) if request.content else None)
                if self.measure_error is not None:
                    status, code = self.measure_error
                    return Response(status, json={"error": code.lower(), "code": code, "message": code})
                req = self.measure_bodies[-1] or {}
                label, min_score = req.get("label"), req.get("min_score", 0.3)
                reply = dict(self.measure_reply)
                reply["detections"] = [  # armd filters by score and label (case-insensitive)
                    d
                    for d in self.measure_reply.get("detections") or []
                    if d["score"] >= min_score and (label is None or d["label"].lower() == label.lower())
                ]
                return Response(200, json=reply)
            if method == "POST" and path == "/api/v1/action/grasp":
                body = json.loads(request.content or b"{}")
                if body.get("dry_run"):
                    reply = dict(self.dry_run_reply) if self.dry_run_reply is not None else {"reachable": True, "code": None, "message": None}
                    return Response(200, json=reply)
            if method == "POST" and path == "/api/v1/safety/e_stop":
                self.do_estop()
                return Response(200, json={"safety_state": self.state, "epoch_id": self.epoch})
            if path.startswith("/api/v1/sandbox/"):
                return self._handle_sandbox_rest(method, path, request.content)
            if path == "/api/v1/grasp/measure":
                return Response(404)
            if method == "POST":
                code = "LEASE_ACTIVE" if self.lease else "LEASE_REQUIRED"
                return Response(409, json={"error": code, "code": code, "message": "Use the WebSocket lease"})
        return Response(404)

    def _handle_sandbox_rest(self, method: str, path: str, content: bytes) -> Response:
        if not self.sandbox_supported:
            return Response(404)
        if method == "GET" and path == "/api/v1/sandbox/catalog":
            return Response(
                200,
                json={
                    "mode": self.sandbox_mode,
                    "active_scene": self.sandbox_active_scene,
                    "active_tool": self.sandbox_active_tool,
                    "active_policy": self.sandbox_active_policy,
                    "wasm_runtime_ready": True,
                    "builtin_scenes": ["default", "coffee_kiosk", "pcb_suction"],
                    "builtin_tools": ["default", "wide_cup_gripper", "suction", "screwdriver"],
                    "scenes": list(self.sandbox_scenes.values()),
                    "tools": list(self.sandbox_tools.values()),
                    "policies": list(self.sandbox_policies.values()),
                },
            )
        if method == "GET" and path == "/api/v1/sandbox/state":
            return Response(
                200,
                json={
                    "mode": self.sandbox_mode,
                    "active_scene": self.sandbox_active_scene,
                    "active_tool": self.sandbox_active_tool,
                    "active_policy": self.sandbox_active_policy,
                    "seed": self.sandbox_seed,
                    "reset_seq": self.sandbox_reset_seq,
                    "io_seq": self.sandbox_io_seq,
                    "desired_io": {},
                    "telemetry": None,
                    "updated_at_ms": 1,
                },
            )
        if method == "GET" and path == "/api/v1/sandbox/bundle":
            pol_meta = (
                self.sandbox_policies.get(self.sandbox_active_policy)
                if self.sandbox_active_policy
                else None
            )
            pol_url = (
                f"/api/v1/sandbox/policies/{pol_meta['id']}/files/{pol_meta.get('model_file', 'model.onnx')}"
                if pol_meta
                else None
            )
            return Response(
                200,
                json={
                    "mode": self.sandbox_mode,
                    "active_scene": self.sandbox_active_scene,
                    "active_tool": self.sandbox_active_tool,
                    "active_policy": self.sandbox_active_policy,
                    "auto_start_policy": self.sandbox_auto_start_policy,
                    "seed": self.sandbox_seed,
                    "reset_seq": self.sandbox_reset_seq,
                    "io_seq": self.sandbox_io_seq,
                    "composed_xml": "<mujoco/>",
                    "scene_manifest": self.sandbox_scenes.get(self.sandbox_active_scene),
                    "tool_manifest": self.sandbox_tools.get(self.sandbox_active_tool),
                    "policy_manifest": pol_meta,
                    "policy_model_url": pol_url,
                    "desired_io": {},
                },
            )
        if method == "GET":
            parts = path.removeprefix("/api/v1/sandbox/").split("/", 3)
            if len(parts) == 4 and parts[0] in ("scenes", "tools", "policies") and parts[2] == "files":
                kind_key, pack_key, rel_key = parts[0], parts[1], parts[3]
                fmap = self.sandbox_stored_files[kind_key].get(pack_key)
                if fmap is not None and rel_key in fmap:
                    return HttpResponse(200, fmap[rel_key])
                return Response(404, json={"error": f"File {rel_key!r} not found in {kind_key}/{pack_key}"})
        if method == "POST" and path in ("/api/v1/sandbox/scenes", "/api/v1/sandbox/tools", "/api/v1/sandbox/policies"):
            body = json.loads(content) if content else {}
            files = body.get("files") if isinstance(body, dict) else None
            if not isinstance(files, dict) or not files:
                return Response(400, json={"error": "files map is required"})
            kind = path.rsplit("/", 1)[-1]
            manifest_file = {"scenes": "scene.json", "tools": "tool.json", "policies": "policy.json"}[kind]
            marked_base64_only = kind != "policies"
            decoded_map: dict[str, bytes] = {}
            for rel, val in files.items():
                if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel or ".." in rel.split("/"):
                    return Response(400, json={"error": f"Invalid path {rel}"})
                if isinstance(val, dict):
                    enc = str(val.get("encoding") or "utf8").lower()
                    data_str = str(val.get("data") or "")
                    if enc == "base64":
                        try:
                            decoded_map[rel] = base64.b64decode(data_str.strip(), validate=True)
                        except (binascii.Error, ValueError) as exc:
                            return Response(400, json={"error": f"Invalid base64 on {rel}: {exc}"})
                    else:
                        decoded_map[rel] = data_str.encode("utf-8")
                elif isinstance(val, str):
                    if marked_base64_only:
                        if val.startswith("base64:") or ";base64," in val:
                            b64 = val[len("base64:") :] if val.startswith("base64:") else val.split(";base64,", 1)[1]
                            try:
                                decoded_map[rel] = base64.b64decode(b64.strip(), validate=True)
                            except (binascii.Error, ValueError) as exc:
                                return Response(400, json={"error": f"Invalid base64 on {rel}: {exc}"})
                        else:
                            decoded_map[rel] = val.encode("utf-8")
                    else:
                        try:
                            decoded_map[rel] = base64.b64decode(val.strip(), validate=True)
                        except (binascii.Error, ValueError):
                            decoded_map[rel] = val.encode("utf-8")
                else:
                    return Response(400, json={"error": f"Unsupported file format on {rel}"})

            if manifest_file not in decoded_map:
                return Response(400, json={"error": f"Missing {manifest_file}"})
            try:
                meta = json.loads(decoded_map[manifest_file].decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return Response(400, json={"error": f"invalid {manifest_file}"})
            if not isinstance(meta, dict):
                return Response(400, json={"error": f"invalid {manifest_file}"})
            if kind == "policies":
                pid = str(body.get("id") or meta.get("id") or meta.get("name") or "").strip()
            else:
                pid = str(body.get("id") or meta.get("id") or "").strip()
            if not pid:
                return Response(400, json={"error": "missing pack id"})
            reserved = {
                "scenes": {"default", "coffee_kiosk", "pcb_suction"},
                "tools": {"default", "wide_cup_gripper", "suction", "screwdriver"},
                "policies": set(),
            }[kind]
            if pid in reserved:
                return Response(400, json={"error": f"Cannot overwrite reserved builtin {kind[:-1]} '{pid}'"})
            disk_id = pid
            entry = {
                **meta,
                "id": disk_id,
                "name": meta.get("name") or pid,
                "builtin": False,
                "files": sorted(decoded_map),
            }
            store = {
                "scenes": self.sandbox_scenes,
                "tools": self.sandbox_tools,
                "policies": self.sandbox_policies,
            }[kind]
            store[pid] = entry
            self.sandbox_stored_files[kind][pid] = decoded_map
            digest = hashlib.sha256(
                b"".join(k.encode("utf-8") + b"\x00" + decoded_map[k] for k in sorted(decoded_map))
            ).hexdigest()
            return Response(
                200,
                json={"id": pid, "sha256": digest, "manifest": {**meta, "id": pid}, "files": sorted(decoded_map)},
            )
        if method == "POST" and path == "/api/v1/sandbox/activate":
            body = json.loads(content) if content else {}
            mode = body.get("mode")
            if mode not in ("none", "wasm", "sim"):
                return Response(400, json={"error": f"invalid mode {mode!r}"})
            scene_id = str(body["scene"]) if body.get("scene") is not None else self.sandbox_active_scene
            if (
                scene_id not in ("default", "coffee_kiosk", "pcb_suction")
                and scene_id not in self.sandbox_scenes
            ):
                return Response(404, json={"error": f"Scene pack '{scene_id}' not found"})
            tool_id = str(body["tool"]) if body.get("tool") is not None else self.sandbox_active_tool
            if (
                tool_id not in ("default", "wide_cup_gripper", "suction", "screwdriver")
                and tool_id not in self.sandbox_tools
            ):
                return Response(404, json={"error": f"Tool pack '{tool_id}' not found"})

            if "policy" in body:
                raw_pol = body["policy"]
                if raw_pol is None:
                    next_policy = None if self.sandbox_honors_policy_null_clear else self.sandbox_active_policy
                else:
                    pol_id = str(raw_pol)
                    if pol_id not in self.sandbox_policies:
                        return Response(404, json={"error": f"Policy pack '{pol_id}' not found"})
                    next_policy = pol_id
            else:
                next_policy = self.sandbox_active_policy

            self.sandbox_mode = mode
            self.sandbox_active_scene = scene_id
            self.sandbox_active_tool = tool_id
            self.sandbox_active_policy = next_policy
            if body.get("seed") is not None:
                self.sandbox_seed = int(body["seed"])
            if body.get("auto_start_policy") is not None:
                self.sandbox_auto_start_policy = bool(body["auto_start_policy"])
            return Response(
                200,
                json={
                    "ok": True,
                    "mode": self.sandbox_mode,
                    "active_scene": self.sandbox_active_scene,
                    "active_tool": self.sandbox_active_tool,
                    "active_policy": self.sandbox_active_policy,
                    "auto_start_policy": self.sandbox_auto_start_policy,
                },
            )
        return Response(404)

    def stop(self) -> None:
        self._stop.set()


def episode_parquet(timestamps, states, actions) -> bytes:
    """armd's episode file: ``timestamp`` float64, ``observation.state`` / ``action`` list<float32>."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table(
        {
            "timestamp": pa.array(timestamps, pa.float64()),
            "observation.state": pa.array(states, pa.list_(pa.float32())),
            "action": pa.array(actions, pa.list_(pa.float32())),
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def parse_multipart(content_type: str, body: bytes) -> dict[str, bytes]:
    boundary = content_type.split("boundary=", 1)[1].strip().encode()
    out: dict[str, bytes] = {}
    for part in body.split(b"--" + boundary):
        if b"\r\n\r\n" not in part:
            continue
        head, content = part.split(b"\r\n\r\n", 1)
        name = head.split(b'name="', 1)[1].split(b'"', 1)[0].decode()
        out[name] = content[:-2] if content.endswith(b"\r\n") else content
    return out


def open_arm(armd, **kw) -> Arm:
    return Arm(armd.url, transport=armd.transport, **kw)


@pytest.fixture
def armd():
    fake = FakeArmd()
    server = serve(fake.handler, "127.0.0.1", 0)
    port = server.socket.getsockname()[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=fake.run_ticker, daemon=True).start()
    fake.url = f"http://127.0.0.1:{port}"
    fake.transport = MockTransport(fake.rest)
    fake.client = ArmdClient(fake.url, transport=fake.transport)
    yield fake
    fake.stop()
    server.shutdown()
