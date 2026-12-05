"""``rebot.Arm``: the synchronous facade most programs use.

::

    from rebot import Arm

    with Arm() as arm:                 # REBOT_HOST or 127.0.0.1; takes control, enables torque
        arm.home()
        for obj in arm.detect("cup"):
            if arm.grasp(obj).holding:
                arm.move_to_pose("bin_a")
                arm.gripper_open()
    # leaving the block parks the arm (torque off where armd allows it) and releases control,
    # also after an exception or Ctrl+C

Every method blocks until armd reports the result and raises a :class:`rebot.RebotError`
(``.code``, ``.message``) when something goes wrong. Units: metres, radians, seconds.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import re
import signal
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from ._auth import pin_from_env
from ._http import host_url
from ._log import _log
from .client import (
    ACTION_MAX_TIMEOUT_S,
    ActionResult,
    ArmdClient,
    ArmSession,
    ArmStatus,
    ObservationSchema,
    PolicyHandle,
    _checked_finite_float,
    check_path_mode,
    check_yaw_mode,
)
from .detection import PIPELINES, Detection, DetectionClient, detection_evidence, parse_detections
from .errors import (
    ActionFailed,
    ArmCommandRejected,
    ArmConnectionError,
    ArmFaultError,
    GuardTimeout,
    RebotError,
    UnsupportedError,
)
from .grasp_search import (
    GraspSearchDryRunResult,
    GraspSearchResult,
    run_grasp_search,
    run_grasp_search_dry_run,
)
from .measure import MeasureResult, MultiViewResult
from .teach import Recording, SequenceResult, check_steps

DEFAULT_PORT = 8765
DEFAULT_OBS_HZ = 10

_HINTS = {
    "IK_UNREACHABLE": "is out of reach; choose a closer or higher target",
    "IK_BRANCH_FLIP": "needs the arm to flip its elbow; choose a closer or higher target",
    "WORKSPACE_VIOLATION": "is outside the allowed workspace",
    "NOT_ARMED": "cannot be reached because torque is off; call arm.enable()",
    "MOTION_BUSY": "cannot start while another motion runs; call arm.stop() first",
    "ESTOP_ACTIVE": "cannot be reached while the E-stop is latched",
    "COLLISION_HOLD": "is refused while the arm holds after a collision; call arm.wait_until_clear() first",
    "OBJECT_HELD": "cannot run while an object is held; open the gripper first",
    "TORQUE_LIMIT": (
        "stopped because a joint pushed against an obstacle or a stop; the arm holds slightly backed off; "
        "check the workspace, then park() or move away"
    ),
    "OPERATOR_REQUIRED": (
        "requires operator authentication; set REBOT_OPERATOR_PIN (or REBOT_OPERATOR_TOKEN) or unlock first"
    ),
    "POLICY_REVISION_MISMATCH": "had a stale config revision; re-read the current configuration and retry",
    "PERSIST_FAILED": "could not be saved to disk on armd; check device storage",
    "SAFETY_PROFILE_INCOMPLETE": "cannot run because the safety profile is incomplete",
    "OPERATOR_CONFIRMATION_REQUIRED": (
        "requires explicit operator confirmation (i_am_at_the_arm=True) for live hardware execution"
    ),
    "RELEASE_GATE_REQUIRED": "requires a valid release_gate artifact for live policy execution",
    "RELEASE_GATE_INVALID": (
        "had an invalid or mismatched release_gate artifact; "
        "regenerate and verify it against the current policy and calibration"
    ),
    "POLICY_SIM_ONLY": "cannot run on live hardware because this policy is restricted to simulation",
    "FEEDBACK_UNCONFIRMED": "cannot run because actuator feedback is missing or unconfirmed",
    "VISION_STALE": "stopped because the camera frame is stale; check that the camera/detector stream is active",
    "VISION_GENERATION_CHANGED": "stopped because the camera stream generation changed (restarted or switched)",
    "VISION_GENERATION_MISSING": "stopped because the vision observation is missing a stream generation",
    "VISION_TIMESTAMP_MISSING": "stopped because the vision observation is missing a timestamp",
    "VISION_SYNC_SKEW": "stopped because camera and joint state timestamps are out of sync",
    "VISION_UNAVAILABLE": "cannot run because the required vision stream is unavailable",
    "TARGET_LOST": "stopped because the tracked target was lost",
    "JUMP_LIMIT": "stopped because the policy output exceeded the joint jump safety limit",
    "STEP_LIMIT": "stopped because the policy output exceeded the per-step joint delta limit",
    "UNSUPPORTED_BACKEND": "requires a policy backend that this armd build does not support",
    "INVALID_POLICY": "failed validation because the policy package or configuration is invalid",
    "POLICY_LOAD_FAILED": "failed to load the policy artifact on armd",
    "TOO_FEW_POINTS": (
        "found too few points on the object to triangulate; light the object evenly, "
        "use more views or a larger baseline_m"
    ),
    "POLICY_TOO_SLOW": (
        "was refused because inference is slower than the requested fps; "
        "use a smaller model or a lower fps (the message gives the highest fps the model holds)"
    ),
    "OBSERVATION_UNAVAILABLE": "observation not ready yet; wait and retry once",
}

SENSITIVITIES = ("low", "medium", "high")

# armd (capability yaw_outward) ends IK_UNREACHABLE / IK_BRANCH_FLIP messages with this when the
# planned yaw is more than 15 degrees off atan2(y, x)
_ARMD_YAW_HINT = 'try yaw: "outward"'
_YAW_HINT = 'is planned with the gripper yaw away from the base direction; try yaw="outward"'
# armd (capability move_path_joint) ends a straight-line IK_BRANCH_FLIP message with this when the
# joint-space move to the same goal passes its checks
_ARMD_PATH_HINT = 'try path: "joint"'
_PATH_HINT = (
    'cannot be reached along a straight line; path="joint" reaches it (the gripper does not move in a straight line)'
)


def _hint(code: str, message: Optional[str], hints: Optional[dict] = None) -> Optional[str]:
    if hints and code in hints:
        return hints[code]
    yaw = code in ("IK_UNREACHABLE", "IK_BRANCH_FLIP") and _ARMD_YAW_HINT in (message or "")
    path = code == "IK_BRANCH_FLIP" and _ARMD_PATH_HINT in (message or "")
    if yaw and path:
        # the outward yaw keeps the straight line: named first
        return f'{_YAW_HINT}, or path="joint" (the gripper then does not move in a straight line)'
    if yaw:
        return _YAW_HINT
    if path:
        return _PATH_HINT
    return _HINTS.get(code)


# measure_multiview: failure codes refer to the object or to a view pose, not to a commanded target
_MEASURE_HINTS = {
    "TARGET_LOST": (
        "lost the object in a view pose; start where the whole object is in view, or use a smaller baseline_m"
    ),
    "TOO_FEW_POINTS": _HINTS["TOO_FEW_POINTS"],
    "IK_UNREACHABLE": "needs a view pose out of reach; start closer to the object or use a smaller baseline_m",
    "IK_BRANCH_FLIP": "needs a view pose out of reach; start closer to the object or use a smaller baseline_m",
    "WORKSPACE_VIOLATION": (
        "needs a view pose outside the workspace or inside a keep-out box; start elsewhere or use a smaller "
        "baseline_m"
    ),
}


def _path_kw(path: Optional[str], speed_scale: Optional[float]) -> dict:
    kw: dict = {}
    if path is not None:
        kw["path"] = path
    if speed_scale is not None:
        kw["speed_scale"] = speed_scale
    return kw


def _call_with_hints(fn: Callable[[], Any], what: str, hints: Optional[dict] = None) -> Any:
    try:
        return fn()
    except ArmCommandRejected as exc:
        hint = _hint(exc.code, exc.message, hints)
        if hint:
            msg = f"{what} {hint} ({exc.message})" if exc.message else f"{what} {hint}"
            raw = dict(exc.raw, message=msg)
            raise type(exc)(raw) from None
        raise
    except ActionFailed as exc:
        if exc.code == "COLLISION":
            raise ActionFailed("COLLISION", _collision_message(exc), exc.status, exc.obs) from None
        hint = _hint(exc.code, exc.message, hints)
        if hint:
            msg = f"{what} {hint} ({exc.message})" if exc.message else f"{what} {hint}"
            raise ActionFailed(exc.code, msg, exc.status, exc.obs) from None
        raise


def _tag_kw(tag: Optional[str]) -> dict:
    """Forward ``tag`` only when provided so mocks asserting exact kwargs stay compatible."""
    return {"tag": tag} if tag is not None else {}

# Loop guard: time inside an Arm method counts as fed only up to the call's own budget plus this
# margin (enable, command round trips). A call stuck past that trips the guard like a hung loop.
GUARD_BUSY_MARGIN_S = 15.0
GUARD_CALL_BUDGET_S = 30.0  # calls without their own timeout (state, enable, poses, detect, ...)
_GUARD_TRIPPED = "control was released because the program stopped calling arm.feed()"


def _collision_message(exc: ActionFailed) -> str:
    c = getattr(exc.obs, "collision", None) or {}
    joint, nm = c.get("joint"), c.get("residual_nm")
    what = f"joint J{joint} blocked" if joint else "the arm met resistance"
    if isinstance(nm, (int, float)):
        what += f" ({nm:.1f} N·m)"
    return f"{what}; the arm stopped and resumes by itself when the contact is gone"


def default_client_id() -> str:
    """Lease client id of a program: ``rebot-app-<name>`` under the device app runner (``$REBOT_APP_NAME``),
    else ``rebot-<pid>``. The cockpit shows lease holders by this id."""
    name = re.sub(r"[^A-Za-z0-9._-]", "_", os.environ.get("REBOT_APP_NAME", "").strip())[:100]
    return f"rebot-app-{name}" if name else f"rebot-{os.getpid()}"


_ULID = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")


def _base_url(host: Optional[str], port: Optional[int]) -> str:
    return host_url("http", host or os.environ.get("REBOT_HOST") or "127.0.0.1", DEFAULT_PORT, port)


def _fmt(xyz: Sequence[float]) -> str:
    return "(" + ", ".join(f"{float(v):g}" for v in xyz) + ")"


class Arm:
    """One program's control of the arm.

    ``host``: armd address (``"192.168.42.1"``, ``"host:port"`` or a URL); default ``$REBOT_HOST``
    or ``127.0.0.1`` (on the reCamera itself). ``enable``: turn torque on after connecting.
    ``park_on_exit``: on :meth:`close` (end of the ``with`` block) park the arm with torque off.
    ``force``: take control even if the web cockpit holds it (armd still applies its cooldown).
    ``obs_hz``: observations per second from armd (used only when armd supports ``obs_rate``).
    ``handle_sigterm``: in the main thread, turn SIGTERM into ``SystemExit`` so the ``with`` block
    parks and releases control (the device app runner stops apps with SIGTERM); the previous
    handler is restored on :meth:`close` (after a close on another thread it takes over SIGTERM
    until a main-thread close reinstalls it).
    ``operator_token`` (default ``$REBOT_OPERATOR_TOKEN``) / ``operator_pin`` (default ``$REBOT_OPERATOR_PIN``):
    armd operator auth. With a PIN, operator-only calls (``detect``, ``save_pose``, ...) unlock on demand;
    without a token or PIN they raise :class:`~rebot.errors.OperatorRequired`. Read them from the
    environment; never write them into the script. ``allow_insecure_operator_auth`` (default
    ``$REBOT_ALLOW_INSECURE_OPERATOR_AUTH``) allows sending them over plain ``http://`` to a non-loopback host
    (a PC driving the arm at ``192.168.42.1``); on the device (``127.0.0.1``) it is not needed.
    """

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        enable: bool = True,
        park_on_exit: bool = True,
        force: bool = False,
        obs_hz: Optional[int] = DEFAULT_OBS_HZ,
        client_id: Optional[str] = None,
        timeout: float = 5.0,
        transport: Any = None,
        handle_sigterm: bool = True,
        operator_token: Optional[str] = None,
        allow_insecure_operator_auth: Optional[bool] = None,
        operator_pin: Optional[str] = None,
    ) -> None:
        self.url = _base_url(host, port)
        self.park_on_exit = park_on_exit
        pin = operator_pin if operator_pin is not None else pin_from_env()
        self.client = ArmdClient(
            self.url,
            timeout_sec=timeout,
            transport=transport,
            operator_token=operator_token,
            allow_insecure_operator_auth=allow_insecure_operator_auth,
            operator_pin=pin,
        )
        # the detector shares the client's operator session (one token store)
        self.detector = DetectionClient(self.url, transport=transport, auth=self.client.auth)
        self.exit_outcome: Optional[str] = None
        self._busy_until: dict = {}  # call token -> monotonic deadline of its guard exemption
        self._busy_ids = iter(range(1, 1 << 62))
        self._busy_lock = threading.Lock()
        self._busy_tls = threading.local()  # token of the call running on this thread
        self._guard_timeout: Optional[float] = None
        self._last_feed = time.monotonic()
        self._guard_tripped = False
        self._guard_stop = threading.Event()
        self._guard_thread: Optional[threading.Thread] = None
        self._sigterm_handler: Any = None
        self._sigterm_closed = False
        self._prev_sigterm: Any = None
        try:
            self.schema: ObservationSchema = self.client.get_schema()
        except RebotError as exc:
            if exc.code == "INSECURE_TRANSPORT":
                raise
            raise ArmConnectionError(
                f"cannot reach armd at {self.url} ({exc.message}); check the address and that rebot-armd is running"
            ) from exc
        hz = obs_hz if obs_hz and self.schema.has("obs_rate") else None
        self.session: ArmSession = self.client.session(
            client_id=client_id or default_client_id(), force=force, safe_exit="off", obs_hz=hz
        )
        self.session._schema = self.schema  # already fetched
        self.session.open()
        atexit.register(self.close)
        if handle_sigterm:
            self._install_sigterm()
        try:
            if enable:
                self.enable()
        except BaseException:
            self.close()
            raise

    # ---- lifecycle -----------------------------------------------------------

    def __enter__(self) -> Arm:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _install_sigterm(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return

        def on_sigterm(signum: int, frame: Any) -> None:
            if self._sigterm_closed:  # closed from another thread: behave like the previous handler
                prev = self._prev_sigterm
                if callable(prev):
                    prev(signum, frame)
                    return
                if prev == signal.SIG_IGN:
                    return
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                os.kill(os.getpid(), signum)
                return
            raise SystemExit(128 + signum)

        try:
            self._prev_sigterm = signal.signal(signal.SIGTERM, on_sigterm)
            self._sigterm_handler = on_sigterm
        except (ValueError, OSError):  # pragma: no cover - no signal support here
            self._sigterm_handler = None

    def _restore_sigterm(self) -> None:
        handler = self._sigterm_handler
        if handler is None:
            return
        self._sigterm_closed = True
        if threading.current_thread() is not threading.main_thread():
            # signal.signal() works only on the main thread: keep the reference so a later close() on
            # the main thread restores it; until then the handler delegates to the previous one.
            return
        self._sigterm_handler = None
        try:
            if signal.getsignal(signal.SIGTERM) is handler:  # someone else's handler stays
                signal.signal(signal.SIGTERM, self._prev_sigterm if self._prev_sigterm is not None else signal.SIG_DFL)
        except (ValueError, OSError):  # pragma: no cover
            pass

    def close(self) -> None:
        """Park (when ``park_on_exit``) and release control. Safe to call more than once."""
        atexit.unregister(self.close)
        self._restore_sigterm()
        self._guard_stop.set()
        s = self.session
        if s._ws is None:
            return
        try:
            if self.park_on_exit and not self._guard_tripped and s.has_lease:
                self.exit_outcome = self._park_for_exit()
                (_log.info if self.exit_outcome.startswith("parked") else _log.warning)("exit: %s", self.exit_outcome)
        except BaseException as exc:  # never mask the program's own exception
            self.exit_outcome = f"failed: {exc}"
            _log.warning("exit: park failed: %s", exc)
        finally:
            s.close()

    def _park_for_exit(self) -> str:
        obs = self.session.wait_for_observation(timeout=2.0)
        if not obs.is_torqued:
            return "parked (torque already off)"
        if obs.is_stopped:
            if not (self.schema.has("fault_codes") and obs.recoverable):
                return f"left holding: {obs.fault_code or obs.safety_state} is not cleared automatically"
            self.recover()
        try:
            self.session.park_action(timeout=30.0)
        except ArmCommandRejected as exc:
            if exc.code == "UNSUPPORTED":
                return "left torqued: this armd has no resting pose to park at"
            raise
        return "parked (torque off)"

    # ---- loop guard ----------------------------------------------------------

    def guard(self, timeout_s: Optional[float]) -> None:
        """Release control if the program stops calling :meth:`feed` for ``timeout_s`` seconds.

        Protects against a hung main loop: the SDK's heartbeat thread would otherwise keep the
        lease alive. Time spent inside an ``Arm`` method counts as fed, but only up to that call's
        own timeout (motions: ``timeout`` or 60 s; other calls: 30 s) plus a 15 s margin; a call
        stuck longer trips the guard too. After a trip every call raises :class:`GuardTimeout`;
        armd's lease watchdog handles the arm. ``None`` disables it.
        """
        self._guard_timeout = None if timeout_s is None else float(timeout_s)
        self.feed()
        if self._guard_timeout is not None and self._guard_thread is None:
            self._guard_thread = threading.Thread(target=self._guard_loop, name="rebot-guard", daemon=True)
            self._guard_thread.start()

    def feed(self) -> None:
        """Tell the guard the program is alive."""
        if self._guard_tripped:
            raise GuardTimeout(_GUARD_TRIPPED)
        self._last_feed = time.monotonic()

    def _guard_loop(self) -> None:
        while not self._guard_stop.wait(0.05):
            limit = self._guard_timeout
            if limit is None:
                continue
            with self._busy_lock:
                # each running call has its own deadline: the earliest one ends the exemption, so a
                # newer overlapping call never keeps an expired one exempt
                busy_until = min(self._busy_until.values()) if self._busy_until else None
            now = time.monotonic()
            if busy_until is not None:
                if now < busy_until:
                    continue
                why = "an arm call ran past its timeout"
            elif now - self._last_feed > limit:
                why = f"no arm.feed() for {limit:.1f} s"
            else:
                continue
            self._guard_tripped = True
            _log.error("guard: %s; releasing control", why)
            try:
                self.session.close()
            except Exception as exc:  # pragma: no cover - defensive
                _log.warning("guard: close failed: %s", exc)
            return

    def _run(self, fn: Callable[[], Any], budget: Optional[float] = None) -> Any:
        if self._guard_tripped:
            raise GuardTimeout(_GUARD_TRIPPED)
        exempt = (GUARD_CALL_BUDGET_S if budget is None else budget) + GUARD_BUSY_MARGIN_S
        with self._busy_lock:
            token = next(self._busy_ids)
            self._busy_until[token] = time.monotonic() + exempt
        outer = getattr(self._busy_tls, "token", None)
        self._busy_tls.token = token
        try:
            return fn()
        except RebotError:
            if self._guard_tripped:
                raise GuardTimeout(_GUARD_TRIPPED) from None
            raise
        finally:
            self._busy_tls.token = outer
            with self._busy_lock:
                self._busy_until.pop(token, None)
            self._last_feed = time.monotonic()

    def _extend_busy(self, budget: float) -> None:
        """Give the call running on this thread ``budget`` seconds (plus the margin) from now."""
        token = getattr(self._busy_tls, "token", None)
        if token is None:
            return
        with self._busy_lock:
            if token in self._busy_until:
                self._busy_until[token] = time.monotonic() + float(budget) + GUARD_BUSY_MARGIN_S

    # ---- state ---------------------------------------------------------------

    def state(self) -> ArmStatus:
        """Latest observation: ``positions``, ``safety_state``, ``is_torqued``, ``fault``, ``action``..."""
        return self._run(lambda: self.session.latest_observation() or self.session.wait_for_observation())

    @property
    def capabilities(self) -> dict:
        return dict(self.schema.capabilities)

    def _ready(self) -> None:
        """Before a motion: re-enable after a park; refuse in EStop/Fault with a hint."""
        obs = self.session.latest_observation() or self.session.wait_for_observation()
        if obs.is_stopped:
            hint = "call arm.recover()" if obs.recoverable else "check the arm, then clear it in the web cockpit"
            reason = f" ({obs.fault_reason})" if obs.fault_reason else ""
            raise ArmFaultError(obs, f"arm is in {obs.safety_state}{reason}; {hint}")
        if not obs.is_operational:
            self._enable()

    # ---- torque --------------------------------------------------------------

    def enable(self) -> None:
        """Torque on (holds the current position)."""
        self._run(self._enable)

    def _enable(self) -> None:
        obs = self.session.latest_observation() or self.session.wait_for_observation()
        if obs.is_operational:
            return
        if obs.is_stopped:
            raise ArmFaultError(
                obs, f"cannot enable in {obs.safety_state}; call arm.recover() or clear it in the web cockpit"
            )
        self.session.torque(True)
        self.session._wait_until(self.session._frames, lambda o: o.is_operational, 5.0, "torque on")

    # ---- motion --------------------------------------------------------------

    def _motion(
        self,
        fn: Callable[[], Any],
        what: str,
        timeout: Optional[float] = None,
        hints: Optional[dict] = None,
    ) -> ActionResult:
        def go() -> ActionResult:
            self._ready()
            return _call_with_hints(fn, what, hints)

        return self._run(go, ACTION_MAX_TIMEOUT_S if timeout is None else timeout)

    def home(self, timeout: Optional[float] = None) -> ActionResult:
        """Move to armd's home position."""
        return self._motion(lambda: self.session.home_action(timeout=timeout), "home", timeout)

    def park(self, timeout: float = 30.0) -> ActionResult:
        """Move to the resting pose and turn torque off. The next motion turns torque on again."""
        return self._motion(lambda: self.session.park_action(timeout=timeout), "park", timeout)

    def move_to(
        self,
        xyz: Sequence[float],
        rpy: Optional[Sequence[float]] = None,
        speed: Optional[float] = None,
        timeout: Optional[float] = None,
        auto_yaw: Optional[bool] = None,
        tag: Optional[str] = None,
        yaw: Optional[str] = None,
        path: Optional[str] = None,
        speed_scale: Optional[float] = None,
    ) -> ActionResult:
        """Straight-line move of the gripper to ``xyz`` (metres, arm base frame: x forward, y left, z up).

        ``rpy``: orientation in radians (roll, pitch, yaw); None keeps the current one.
        ``speed``: m/s (armd default 0.05).
        ``auto_yaw``: when True on 5-DOF arms (orient_dof=2), armd solves yaw from position.
        ``yaw="outward"``: the gripper points away from the base: armd replaces the yaw of ``rpy``
        (or of the current orientation) with atan2(y, x) of ``xyz``, keeps roll and pitch, and keeps
        the yaw outward along the straight line (capability ``yaw_outward``, else ``UnsupportedError``).
        ``path="joint"``: armd solves the joint angles for the target and moves all joints together, as
        :meth:`move_to_pose` does; the gripper reaches the target but does not travel in a straight line.
        Use it for large moves between poses that the straight line refuses with ``IK_BRANCH_FLIP``.
        Speed is ``speed_scale`` 0.1..1.0 (armd default 1.0), not ``speed`` (capability ``move_path_joint``,
        else ``UnsupportedError``).
        """
        if auto_yaw is not None and not isinstance(auto_yaw, bool):
            raise ValueError(f"auto_yaw must be bool or None, got {type(auto_yaw).__name__}: {auto_yaw!r}")
        check_yaw_mode(yaw)
        check_path_mode(path, speed_scale, speed)
        yaw_kw = {} if yaw is None else {"yaw": yaw}
        yaw_kw.update(_path_kw(path, speed_scale))
        schema_obj = getattr(self, "schema", None) or getattr(getattr(self, "session", None), "_schema", None)
        caps = getattr(schema_obj, "capabilities", None) or {}
        has_auto_yaw_cap = bool(isinstance(caps, dict) and caps.get("auto_yaw") is True)
        if not has_auto_yaw_cap:
            if auto_yaw is True:
                raise UnsupportedError(
                    "armd does not advertise auto_yaw capability",
                    code="UNSUPPORTED",
                )
            if auto_yaw is False:
                auto_yaw = None
        return self._motion(
            lambda: self.session.move_pose(
                xyz, rpy=rpy, linear_speed=speed, timeout=timeout, auto_yaw=auto_yaw, **_tag_kw(tag), **yaw_kw
            ),
            f"target {_fmt(xyz)}",
            timeout,
        )

    def move_relative(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        frame: str = "base",
        droll: Optional[float] = None,
        dpitch: Optional[float] = None,
        dyaw: Optional[float] = None,
        speed: Optional[float] = None,
        timeout: Optional[float] = None,
        tag: Optional[str] = None,
        yaw: Optional[str] = None,
        path: Optional[str] = None,
        speed_scale: Optional[float] = None,
    ) -> ActionResult:
        """Move by ``(dx, dy, dz)`` metres in ``frame`` (``base``, ``tool`` or ``camera``); rotations in radians.

        ``yaw="outward"``: as in :meth:`move_to` (not with ``dyaw``).
        ``path="joint"`` / ``speed_scale``: as in :meth:`move_to`.
        """
        check_yaw_mode(yaw)
        if yaw is not None and dyaw:
            raise ValueError('dyaw cannot be combined with yaw="outward"')
        check_path_mode(path, speed_scale, speed)
        yaw_kw = {} if yaw is None else {"yaw": yaw}
        yaw_kw.update(_path_kw(path, speed_scale))
        return self._motion(
            lambda: self.session.move_relative(
                frame,
                (dx, dy, dz),
                dyaw=dyaw,
                dpitch=dpitch,
                droll=droll,
                linear_speed=speed,
                timeout=timeout,
                **_tag_kw(tag),
                **yaw_kw,
            ),
            f"offset {_fmt((dx, dy, dz))} ({frame} frame)",
            timeout,
        )

    def move_joints(
        self,
        positions: Sequence[float],
        duration: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> ArmStatus:
        """Joint-space move to ``positions`` (radians, one per joint including the gripper)."""

        def go() -> ArmStatus:
            self._ready()
            return _call_with_hints(
                lambda: self.session.move_to(positions, duration=duration, timeout=timeout), "joint move"
            )

        return self._run(go, ArmSession._timeout_for(duration, timeout))

    def gripper_open(self, tag: Optional[str] = None) -> ActionResult:
        return self._motion(lambda: self.session.gripper("open", **_tag_kw(tag)), "gripper open")

    def gripper_close(self, grasp: bool = True, tag: Optional[str] = None) -> ActionResult:
        """Close the gripper; the result's ``holding`` tells whether something is held."""
        return self._motion(lambda: self.session.gripper("close", grasp=grasp, **_tag_kw(tag)), "gripper close")

    def gripper_move(self, fraction: float, tag: Optional[str] = None) -> ActionResult:
        """Open the gripper to ``fraction`` (0 closed .. 1 open)."""
        return self._motion(lambda: self.session.gripper("move", fraction=fraction, **_tag_kw(tag)), "gripper move")

    def gripper_zero_check(
        self,
        store_offset: bool = False,
        threshold_rad: float = 0.10,
        timeout: Optional[float] = None,
    ) -> ActionResult:
        """Check mechanical zero of the gripper.

        Closes the jaws until stall to measure the zero offset.
        Returns an ActionResult with stop_rad, offset_rad, and pass_ (or .passed).
        """
        schema = getattr(self.session, "_schema", None)
        if schema is None and hasattr(self.session, "schema"):
            try:
                schema = self.session.schema()
            except Exception:
                schema = None
        if schema is not None:
            caps = getattr(schema, "capabilities", None) or {}
            policy = getattr(schema, "gripper_policy", None) or {}
            if caps.get("gripper_zero") is False or policy.get("zero_check_supported") is False:
                raise UnsupportedError(
                    "gripper mechanical zero check is not supported on this arm",
                    code="UNSUPPORTED",
                )
        return self._motion(
            lambda: self.session.gripper_zero_check(
                store_offset=store_offset,
                threshold_rad=threshold_rad,
                timeout=timeout,
            ),
            "gripper zero check",
            # 0.3 rad/s from fully open to the stall takes about 20 s
            timeout=timeout or 30.0,
        )

    def gripper_calibration(self) -> dict:
        """Read the current gripper calibration (GET /api/v1/gripper/calibration)."""
        return self._run(self.client.get_gripper_calibration)

    def set_gripper_calibration(
        self,
        points: Optional[Union[Sequence[Sequence[float]], dict]] = None,
        offset_rad: Optional[float] = None,
        expected_revision: Optional[int] = None,
    ) -> dict:
        """Write gripper calibration over WebSocket under the lease.

        points: sequence of (j7_rad, opening_m) pairs or dict.
        offset_rad: optional zero offset in radians.
        expected_revision: optional config revision guard for optimistic concurrency.
        """
        rev_kw = {"expected_revision": expected_revision} if expected_revision is not None else {}
        return self._run(
            lambda: self.session.set_gripper_calibration(points=points, offset_rad=offset_rad, **rev_kw)
        )

    def grasp(
        self,
        target: Union[Detection, str],
        box: Optional[Sequence[float]] = None,
        timeout: Optional[float] = None,
        task: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> ActionResult:
        """Pick up a detected object: ``arm.grasp(detection)`` or ``arm.grasp("cup", box=(x0, y0, x1, y1))``.

        armd plans and executes the grasp using the selected planner (``top_down`` default, or ``adaptive``
        when chosen by ``task`` on a 6-DOF arm; see ``capabilities["grasp_backends"]``). ``result.holding``
        is True when the object is in the gripper. A lost target raises :class:`ActionFailed`
        (``TARGET_LOST``, ``NOT_HOLDING``, ...).

        ``task`` names a grasp task stored in armd and selects its planner and vision requirements.
        Without the ``grasp_tasks`` capability this raises :class:`UnsupportedError`; when the arm cannot
        serve the task's planner or the loaded vision model/depth cannot serve the task, armd rejects the
        command with ``TASK_UNSUPPORTED`` (:class:`ArmCommandRejected`) before the arm moves. When armd
        reports ``grasp_backends`` and ``target`` is a :class:`Detection`, its evidence fields
        (``contour``, ``obb_corners_norm``, ``angle_deg``, ``angle_conf``, ``height_m``) are forwarded.
        """
        if isinstance(target, Detection):
            label, box_norm, frame_id, ts_ms = target.label, target.box_norm, target.frame_id, target.ts_ms
        else:
            if box is None:
                raise ValueError("grasp(label) needs box=(x0, y0, x1, y1); or pass a detection from arm.detect()")
            label, box_norm, frame_id, ts_ms = str(target), tuple(box), None, None
        caps = self.schema.capabilities
        if caps and caps.get("grasp") is False:
            raise UnsupportedError(
                "this armd has no grasp action (needs a profile with kinematics, gripper and grasp setup)"
            )
        if task is not None:
            self.schema.require_grasp_tasks()
        ev = (
            detection_evidence(target)
            if (isinstance(target, Detection) and caps and caps.get("grasp_backends"))
            else None
        )
        ev_kw = {"evidence": ev} if ev else {}
        return self._motion(
            lambda: self.session.grasp(
                label, box_norm, frame_id=frame_id, ts_ms=ts_ms, timeout=timeout, task=task, **ev_kw, **_tag_kw(tag)
            ),
            f"grasp of '{label}'",
            timeout,
        )

    def grasp_dry_run(
        self,
        target: Union[Detection, str],
        box: Optional[Sequence[float]] = None,
        timeout: Optional[float] = None,
        task: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """Check reachability of a detection without moving the arm.

        Returns (reachable, code, message). Dry-run predicts refusals following from the stored
        task, setup, arm, target geometry, and provider capability reported by ``mode_info()``
        and the provider catalogue at the time of the call; it does not predict transient
        conditions (provider outages after the call, live model-swap admission ``VISION_BUSY``,
        or model properties not declared in the provider catalogue).

        With ``task`` (capability ``grasp_tasks``, else :class:`UnsupportedError`) the task
        selects the planner (``top_down`` default, or ``adaptive`` on 6-DOF arms; see
        ``capabilities["grasp_backends"]``); a task whose planner or vision model/depth cannot
        be served returns ``(False, "TASK_UNSUPPORTED", reason)``. When armd reports
        ``grasp_backends`` and ``target`` is a :class:`Detection`, its evidence fields are
        forwarded.
        """
        if isinstance(target, Detection):
            label, box_norm, frame_id, ts_ms = target.label, target.box_norm, target.frame_id, target.ts_ms
        else:
            if box is None:
                raise ValueError(
                    "grasp_dry_run(label) needs box=(x0, y0, x1, y1); or pass a detection from arm.detect()"
                )
            label, box_norm, frame_id, ts_ms = str(target), tuple(box), None, None
        if task is not None:
            self.schema.require_grasp_tasks()
        caps = self.schema.capabilities
        ev = (
            detection_evidence(target)
            if (isinstance(target, Detection) and caps and caps.get("grasp_backends"))
            else None
        )
        ev_kw = {"evidence": ev} if ev else {}
        return self._run(
            lambda: self.session.grasp_dry_run(
                label=label, box_norm=box_norm, frame_id=frame_id, ts_ms=ts_ms, timeout=timeout, task=task, **ev_kw
            )
        )

    def grasp_any(
        self,
        label: Optional[str] = None,
        min_score: float = 0.3,
        max_candidates: int = 5,
        timeout: Optional[float] = None,
        task: Optional[str] = None,
    ) -> ActionResult:
        """Detect objects, dry-run in score order, and grasp the first reachable one.

        detect(), keep matching label and score, sort by score, dry-run each in order,
        grasp the first reachable one; raise ActionFailed with code IK_UNREACHABLE (or
        the last dry-run code) when none is reachable. Bounded loop.

        With ``task`` (which selects the planner ``top_down`` or ``adaptive`` and vision requirements),
        task compatibility is global, so the first candidate's dry-run decides: if armd answers
        ``TASK_UNSUPPORTED``, :class:`ActionFailed` with that code is raised at once without trying
        further candidates. Without the ``grasp_tasks`` capability :class:`UnsupportedError` is raised
        before anything is sent.
        """
        if task is not None:
            self.schema.require_grasp_tasks()
        candidates = self.detect(label=label, min_score=min_score)
        bounded_candidates = candidates[:max(0, int(max_candidates))]
        last_code: Optional[str] = None
        last_message: Optional[str] = None
        for d in bounded_candidates:
            self.feed()
            reachable, code, message = self.grasp_dry_run(d, timeout=timeout, task=task)
            if code == "TASK_UNSUPPORTED" and not reachable:
                raise ActionFailed(code, message or "grasp task not supported by this arm or loaded vision model")
            if reachable:
                return self.grasp(d, timeout=timeout, task=task)
            last_code = code
            last_message = message
        raise ActionFailed(
            last_code or "IK_UNREACHABLE",
            last_message or ("no reachable target found" if bounded_candidates else "no detections found"),
        )

    def grasp_search(
        self,
        label: str,
        poses: Optional[Sequence[str]] = None,
        speed_scale: float = 0.3,
        min_score: float = 0.3,
        task: Optional[str] = None,
        max_poses: int = 4,
        timeout_s: float = 120.0,
    ) -> GraspSearchResult:
        """Search bounded views for ``label`` and grasp from the best view."""
        return run_grasp_search(
            self, label, poses=poses, speed_scale=speed_scale, min_score=min_score,
            task=task, max_poses=max_poses, timeout_s=timeout_s,
        )

    def grasp_search_dry_run(
        self,
        label: str,
        poses: Optional[Sequence[str]] = None,
        speed_scale: float = 0.3,
        min_score: float = 0.3,
        task: Optional[str] = None,
        max_poses: int = 4,
    ) -> GraspSearchDryRunResult:
        """No-motion dry-run of :meth:`grasp_search` on the current view."""
        return run_grasp_search_dry_run(
            self, label, poses=poses, speed_scale=speed_scale, min_score=min_score,
            task=task, max_poses=max_poses,
        )

    def place(
        self,
        pose: Optional[str] = None,
        position: Optional[Sequence[float]] = None,
        rpy: Optional[Sequence[float]] = None,
        approach_height_m: float = 0.08,
        release: bool = True,
        retreat: bool = True,
        speed_scale: float = 1.0,
        timeout: Optional[float] = None,
        tag: Optional[str] = None,
    ) -> ActionResult:
        """Put the held object down: lift, move above the target, descend, open the gripper, retreat.

        Target: a saved pose name (``pose="bin_a"``; its gripper position is the place point) or
        ``position=(x, y, z)`` metres. ``rpy`` sets the orientation (radians). ``release=False``
        keeps the object, ``retreat=False`` stays at the place point. Needs an armd with the
        ``place`` capability (:class:`UnsupportedError` otherwise).
        """
        what = f"place at pose '{pose}'" if pose is not None else f"place at {_fmt(position or ())}"
        return self._motion(
            lambda: self.session.place(
                pose=pose,
                position=position,
                rpy=rpy,
                approach_height_m=approach_height_m,
                release=release,
                retreat=retreat,
                speed_scale=speed_scale,
                timeout=timeout,
                **_tag_kw(tag),
            ),
            what,
            timeout,
        )

    def stop(self) -> None:
        """Stop the current motion and hold position (torque stays on)."""
        self._run(self.session.stop)

    def e_stop(self) -> None:
        """Emergency stop (latched). Clear it in the web cockpit after checking the arm."""
        try:
            self.session.e_stop()
        except RebotError:
            self.client.e_stop()

    # ---- named poses (armd capability ``poses``) -----------------------------

    def poses(self) -> List[dict]:
        """Saved poses: ``[{"name", "positions", "tcp", "saved_at_ms"}]`` (also ``.revision`` when reported)."""
        return self._run(self.client.get_poses)

    def save_pose(
        self,
        name: str,
        positions: Optional[Sequence[float]] = None,
        expected_revision: Optional[int] = None,
    ) -> None:
        """Save the current joint positions (or ``positions``) under ``name`` (letters, digits, _ and -)."""
        rev_kw = {"expected_revision": expected_revision} if expected_revision is not None else {}
        self._run(lambda: self.session.save_pose(name, positions, **rev_kw))

    def delete_pose(self, name: str, expected_revision: Optional[int] = None) -> None:
        """Delete a saved pose; pass ``expected_revision`` for optimistic concurrency when supported."""
        rev_kw = {"expected_revision": expected_revision} if expected_revision is not None else {}
        self._run(lambda: self.session.delete_pose(name, **rev_kw))

    def move_to_pose(
        self,
        name: str,
        speed_scale: float = 1.0,
        timeout: Optional[float] = None,
        tag: Optional[str] = None,
    ) -> ActionResult:
        """Joint-space move to a saved pose; ``speed_scale`` 0.1..1.0."""
        return self._motion(
            lambda: self.session.move_to_pose(name, speed_scale=speed_scale, timeout=timeout, **_tag_kw(tag)),
            f"pose '{name}'",
            timeout,
        )

    # ---- teach v1: sequences, recording, episodes (capability ``teach``) -----

    def sequences(self) -> List[dict]:
        """Saved sequences: ``[{"id", "name", "description", "steps", "rev", ...}]``."""
        return self._run(lambda: self.client.get_sequences(self.schema))

    def sequence(self, name_or_id: str) -> dict:
        """One sequence by id or name (``SEQUENCE_NOT_FOUND`` when neither matches)."""
        return self._run(lambda: self._find_sequence(name_or_id))

    def _find_sequence(self, name_or_id: str) -> dict:
        key = str(name_or_id)
        if _ULID.match(key):
            try:
                return self.client.get_sequence(key, self.schema)
            except ArmCommandRejected as exc:
                if exc.status != 404 and exc.code not in ("SEQUENCE_NOT_FOUND", "NOT_FOUND"):
                    raise
        found = [s for s in self.client.get_sequences(self.schema) if s.get("id") == key or s.get("name") == key]
        if not found:
            raise ArmCommandRejected(
                {"code": "SEQUENCE_NOT_FOUND", "status": 404, "message": f"no sequence named or with id '{key}'"}
            )
        return dict(found[0])

    def save_sequence(
        self,
        name: str,
        steps: Sequence[dict],
        description: Optional[str] = None,
        overwrite: bool = False,
    ) -> dict:
        """Store a sequence under ``name`` and return it (with its ``id`` and ``rev``).

        ``steps``: see :mod:`rebot.teach` (``pose_step``, ``gripper_step``, ``wait_step``, ``replay_step``).
        Pose steps given by pose name are sent with the pose's ``pose_id``. ``overwrite=True`` replaces an
        existing sequence with that name (its revision is checked: ``SEQUENCE_CONFLICT`` if it changed
        meanwhile); without it an existing name raises ``ValueError``. This changes what is stored on the device.
        """
        out = [dict(st) for st in steps]
        check_steps(out)

        def go() -> dict:
            self.client.require_teach("sequences", "Saving sequences", self.schema)
            if any(st.get("type") == "pose" and "pose_id" not in st for st in out):
                ids = {p.get("name"): p.get("id") for p in self.client.get_poses()}
                for i, st in enumerate(out):
                    if st.get("type") == "pose" and "pose_id" not in st:
                        name_ = st.pop("pose", None)
                        if not ids.get(name_):
                            raise ArmCommandRejected(
                                {"code": "POSE_NOT_FOUND", "status": 404, "message": f"step {i}: no pose '{name_}'"}
                            )
                        st["pose_id"] = ids[name_]
            existing = [s for s in self.client.get_sequences(self.schema) if s.get("name") == name]
            sid = rev = None
            if existing:
                if not overwrite:
                    raise ValueError(f"a sequence named '{name}' exists; pass overwrite=True to replace it")
                sid, rev = existing[0].get("id"), existing[0].get("rev")
            return self.session.save_sequence(name, out, description=description, sequence_id=sid, rev=rev)

        return self._run(go)

    def delete_sequence(self, name_or_id: str) -> None:
        """Delete a sequence (by id or name). This changes what is stored on the device."""
        self._run(lambda: self.session.delete_sequence(self._find_sequence(name_or_id)["id"]))

    def run_sequence(
        self,
        name_or_id: str,
        repeat: int = 1,
        record: Optional[dict] = None,
        from_step: int = 0,
        single_step: bool = False,
        allow_stale: bool = False,
        timeout: Optional[float] = None,
        tag: Optional[str] = None,
    ) -> SequenceResult:
        """Run a saved sequence as one armd action and return a :class:`rebot.teach.SequenceResult`.

        ``repeat``: 1..100 runs. ``record={"dataset": "default", "task": "..."}`` records one episode per
        repeat (an aborted repeat's episode is discarded). ``from_step`` starts at that step index;
        ``single_step`` runs only that step. ``allow_stale=True`` runs poses / episodes taught before a joint
        zero change (armd refuses them with ``DATA_STALE`` otherwise; only after the user checked them).
        Blocks until the run ends; the default timeout follows armd's ``expected_duration_s``. Any failing
        step ends the run: :class:`ActionFailed` (``.result`` holds the progress) or
        :class:`ArmCommandRejected` before it starts (``IN_USE``, ``DATA_STALE``, ``RECORDER_BUSY``, ...).
        """
        if not 1 <= int(repeat) <= 100:
            raise ValueError("repeat must be within 1..100")
        seq = self._run(lambda: self._find_sequence(name_or_id))
        result = SequenceResult(seq, int(repeat))
        t0 = time.monotonic()

        def on_ack(ack: dict, wait_s: float) -> None:
            result.expected_duration_s = ack.get("expected_duration_s")
            self._extend_busy(wait_s)

        def go() -> Any:
            return self.session.run_sequence(
                seq["id"],
                repeat=repeat,
                record=record,
                from_step=from_step,
                single_step=single_step,
                allow_stale=allow_stale,
                tag=tag,
                timeout=timeout,
                on_progress=lambda a: result._progress(a, time.monotonic()),
                on_ack=on_ack,
            )

        try:
            res = self._motion(go, f"sequence '{seq.get('name')}'", timeout)
        except ActionFailed as exc:
            result.code, result.message = exc.code, exc.message
            result.duration_s = time.monotonic() - t0
            if exc.status is not None:
                result._progress(exc.status, time.monotonic())
            exc.result = result  # type: ignore[attr-defined]
            raise
        result.ok = True
        result.duration_s = time.monotonic() - t0
        if res.action is not None:
            result._progress(res.action, time.monotonic())
        return result

    @contextlib.contextmanager
    def record(self, dataset: Optional[str] = None, task: Optional[str] = None) -> Iterator[Recording]:
        """Record an episode on the device while the block runs: saved on a normal exit, discarded on an exception.

        ::

            with arm.record(dataset="default", task="wave") as rec:
                arm.move_to_pose("wave_1", speed_scale=0.3)
            print(rec.episode_id)

        This program owns the recording (``RECORDER_BUSY`` while another one runs). armd discards it 5 s after
        this program disconnects. ``dataset`` must exist on the device (``DATASET_NOT_FOUND``; see
        :meth:`create_dataset`); without it the episode goes to ``"default"``.
        """
        ack = self._run(lambda: self.session.record_start(dataset=dataset, task=task, source="sdk"))
        rec = Recording(ack, dataset, task)
        try:
            yield rec
        except BaseException:
            try:
                self._run(lambda: self.session.record_stop(save=False))
            except Exception as exc:  # never mask the program's own exception
                _log.warning("record: discard failed: %s", exc)
            rec.discarded = True
            raise
        reply = self._run(lambda: self.session.record_stop(save=True))
        episode = reply.get("episode")
        if isinstance(episode, dict):
            rec.episode = episode
        else:
            rec.discarded = bool(reply.get("discarded"))

    def episodes(self, dataset: Optional[str] = None, limit: Optional[int] = None) -> List[dict]:
        """Recorded episodes (newest first): ``[{"id", "dataset", "task", "source", "duration_s", "stale", ...}]``."""
        return self._run(lambda: self.client.get_episodes(dataset=dataset, limit=limit, schema=self.schema))

    def datasets(self) -> List[dict]:
        """Datasets on the device: ``[{"name", "episodes", "duration_s", "bytes"}]``."""
        return self._run(lambda: self.client.get_datasets(self.schema))

    def create_dataset(self, name: str, description: Optional[str] = None, exist_ok: bool = True) -> dict:
        """Create a dataset on the device for :meth:`record` and ``run_sequence(record=...)`` and return its
        summary. An existing name is returned as it is (``exist_ok=False`` raises ``DATASET_EXISTS`` instead).
        Names: letters (incl. Chinese), digits, spaces, ``_`` and ``-``, up to 64. This changes what is stored on
        the device."""

        def go() -> dict:
            try:
                self.session.create_dataset(name, description=description)
            except ArmCommandRejected as exc:
                if not (exist_ok and exc.code == "DATASET_EXISTS"):
                    raise
            found = [d for d in self.client.get_datasets(self.schema) if d.get("name") == name]
            return dict(found[0]) if found else {"name": name}

        return self._run(go)

    # ---- vision --------------------------------------------------------------

    def detect(
        self,
        label: Optional[str] = None,
        pipelines: Sequence[str] = ("yolo",),
        min_score: float = 0.3,
        wait_ms: int = 2500,
    ) -> List[Detection]:
        """Run the camera detector once; detections best first, filtered by ``label`` (case-insensitive).

        Each has ``label``, ``score`` and ``box_norm`` (x0, y0, x1, y1 in 0..1). Returns ``[]``
        when nothing matches or no fresh frame arrived within ``wait_ms``.
        """
        for p in pipelines:
            if p not in PIPELINES:
                raise ValueError(f"pipelines must be from {list(PIPELINES)}")

        def go() -> List[Detection]:
            res = self.detector.detect_once(wait_ms=wait_ms, pipelines=list(pipelines))
            out = []
            for d in parse_detections(res["raw"]):
                if d.score < min_score or (label is not None and d.label.lower() != label.lower()):
                    continue
                d.frame_id, d.ts_ms = res.get("frame_id"), res.get("ts_ms")
                out.append(d)
            return sorted(out, key=lambda d: -d.score)

        return self._run(go)

    def measure(self, label: Optional[str] = None, min_score: float = 0.3) -> MeasureResult:
        """Estimate object sizes from ONE camera view with the depth model (no motion, no lease).

        armd triggers the detector and the depth model once at the current pose, fits the table in that
        frame and returns :class:`rebot.measure.MeasureResult`: ``objects`` (``label``, ``score``,
        ``box_norm``, ``height_m``, ``width_m``, ``length_m``, ``depth_m``, ``why`` when an object could
        not be measured), ``table_fit`` and ``why`` (the table fit's failure reason). Hold the arm still:
        armd refuses with ``ARM_MOVING`` while it moves. Needs the operator session when armd enforces
        the PIN, like :meth:`detect`.

        This is an ESTIMATE that relies on a per-frame table calibration of a depth model. On the real
        arm the table residual was 4-19 mm and a toy banana's height read 32-54 mm across views. Check it
        against an object of known size before relying on it; prefer :meth:`measure_multiview` for
        accurate sizes.
        """
        return self._run(lambda: self.client.measure(label=label, min_score=min_score))

    def measure_multiview(
        self,
        label: Optional[str] = None,
        target: Any = None,
        views: Optional[int] = None,
        baseline_m: float = 0.08,
        speed_scale: float = 0.3,
        return_to_start: bool = True,
        min_score: float = 0.3,
        timeout: Optional[float] = None,
        motion: Optional[str] = None,
        axes: Optional[str] = None,
        debug: bool = False,
    ) -> MultiViewResult:
        """Measure an object by moving the camera around it and triangulating (capability ``measure_multiview``).

        THE ARM MOVES. Start at a pose where the camera sees the object. armd moves slowly
        (``speed_scale`` 0.1..0.5, default 0.3) to ``views`` (2..5) view poses up to ``baseline_m``
        (0.03..0.12 m) sideways around the object, keeping it in view, captures each with settled joints and
        triangulates the object's points. With ``return_to_start`` (default) it moves back to the start pose.
        The user must be at the arm (stop button / power) for the first runs.

        It uses only the camera intrinsics, the hand-eye mount and the arm calibration: no depth model and
        no depth calibration. ``target`` picks the object (a :class:`Detection` from :meth:`detect`, a
        ``(x0, y0, x1, y1)`` box or ``{"box_norm", "frame_id"}``); default: the best detection matching
        ``label`` (``score >= min_score``) at the start pose.

        ``motion``: ``"orbit"`` (default; the camera turns about the object) or ``"translate"`` (the camera keeps
        its orientation and shifts parallel to the image). ``axes``: ``"x"`` (default for orbit; offsets along the
        image x axis) or ``"xy"`` (default for translate; offsets on a circle, so edges of every direction are
        measured: better for plain objects). ``views`` default: 3 with ``"x"``, 5 with ``"xy"`` (3..5).

        Returns :class:`rebot.measure.MultiViewResult`: ``objects`` (``centroid_m``, ``top_z_m``,
        ``height_m``, ``width_m``, ``length_m``, ``yaw_deg``, ``n_points``, ``reproj_rms_px``,
        ``views_used``; base frame, metres), ``table_check`` (table points vs the calibrated table plane,
        a self-check of the calibration), ``views`` and ``why``. A failed run raises :class:`ActionFailed`
        (``TARGET_LOST``, ``TOO_FEW_POINTS``, ``IK_UNREACHABLE``, ``WORKSPACE_VIOLATION``, motion and fault
        codes); without the capability :class:`UnsupportedError`.
        """
        what = f"multi-view measurement of '{label}'" if label else "multi-view measurement"

        def go() -> MultiViewResult:
            return self.session.measure_multiview(
                label=label,
                target=target,
                views=views,
                baseline_m=baseline_m,
                speed_scale=speed_scale,
                return_to_start=return_to_start,
                min_score=min_score,
                timeout=timeout,
                on_ack=lambda ack, wait_s: self._extend_busy(wait_s),
                motion=motion,
                axes=axes,
                debug=debug,
            )

        return self._motion(go, what, timeout, hints=_MEASURE_HINTS)  # type: ignore[return-value]

    # ---- operator unlock -------------------------------------------------------

    def unlock(self, pin: Optional[str] = None) -> dict:
        """Start an operator session on armd (``pin`` defaults to ``operator_pin`` / ``$REBOT_OPERATOR_PIN``).

        Returns ``{"role", "expires_in_s", "auth_enforced"}``; the token stays in memory. A wrong PIN raises
        ``ArmCommandRejected`` with code ``INVALID_PIN``. Calling it is optional when a PIN is configured:
        operator-only calls unlock on demand.
        """
        reply = self.client.unlock_operator(pin)
        out = {k: v for k, v in reply.items() if k != "token"}
        out.setdefault("role", "operator")
        out.setdefault("auth_enforced", bool(reply.get("token")))  # armd without enforcement returns no token
        if self.session._ws is not None:
            self.session.sync_auth()
        return out

    def lock(self) -> dict:
        """End the operator session; operator-only calls then need :meth:`unlock` again."""
        out = self.client.lock_operator()
        if self.session._ws is not None:
            self.session.sync_auth()
        return out

    unlock_operator = unlock  # same names as ArmdClient
    lock_operator = lock

    def auth_status(self) -> dict:
        """``{"auth_enforced", "role", "expires_in_s"}``: ``role`` is ``"operator"`` while unlocked."""
        return self.client.auth_status()

    def safety(self) -> dict:
        """What armd can and cannot do for safety (capability ``safety_describe``).

        Keys: ``stops``, ``faults`` (each with ``recoverable``), ``limits`` (``action_speed_max`` and joint
        limits), ``timing``, ``hardware`` (``physical_estop``, ``notes``), ``device``.
        """
        return self._run(self.client.get_safety_describe)

    def motor_scan(self, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Bounded, read-only commissioning identity scan (no torque; refused while torqued or moving)."""
        return self._run(lambda: self.client.motor_scan(timeout=timeout))

    # ---- on-board policy runtime ---------------------------------------------

    def policy_runtime_capabilities(self) -> Optional[dict]:
        """Return ``capabilities.policy_runtime`` from armd's schema, or None."""
        schema = getattr(self, "schema", None) or getattr(self, "_schema", None)
        if schema is None and hasattr(self, "session"):
            schema = getattr(self.session, "_schema", None)
        if schema is None:
            return None
        return schema.policy_runtime()

    def _require_policy_runtime(self, mode: str) -> dict:
        pr = self.policy_runtime_capabilities()
        if not isinstance(pr, dict) or pr.get("enabled", True) is False:  # rc12 sends no "enabled" field
            raise UnsupportedError("armd does not have policy-runtime enabled")
        modes = pr.get("modes")
        if isinstance(modes, (list, tuple)) and mode in ("shadow", "live_sim") and mode not in modes:
            raise UnsupportedError(f"armd policy-runtime does not support mode {mode!r}")
        return pr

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

        ``shadow`` mode does not enable torque or move the arm.
        """
        self._require_policy_runtime(mode)
        load_budget = _checked_finite_float(load_timeout_s, "load_timeout_s", positive=True)
        handle = self._run(
            lambda: _call_with_hints(
                lambda: self.session.start_policy(
                    policy_id,
                    mode=mode,
                    fps=fps,
                    max_seconds=max_seconds,
                    i_am_at_the_arm=i_am_at_the_arm,
                    release_gate=release_gate,
                    load_timeout_s=load_budget,
                    tag=tag,
                ),
                f"policy '{policy_id}'",
            ),
            budget=load_budget,
        )
        handle._arm = self
        return handle

    def wait_policy(
        self,
        handle: PolicyHandle,
        *,
        timeout_s: Optional[float] = None,
    ) -> ActionResult:
        """Wait for a started on-board policy run to reach a terminal state."""
        if timeout_s is not None:
            wait_budget = _checked_finite_float(timeout_s, "timeout_s", positive=True)
        elif handle.max_seconds is not None:
            wait_budget = float(handle.max_seconds) + 10.0
        else:
            wait_budget = ACTION_MAX_TIMEOUT_S
        return self._run(
            lambda: _call_with_hints(
                lambda: self.session.wait_policy(handle, timeout_s=timeout_s),
                f"policy '{handle.policy_id}'",
            ),
            budget=wait_budget,
        )

    def stop_policy(
        self,
        handle: Optional[PolicyHandle] = None,
        *,
        timeout_s: float = 4.0,
    ) -> bool:
        """Stop the active on-board policy run without auto-enabling torque."""
        stop_budget = _checked_finite_float(timeout_s, "timeout_s", positive=True)
        return self._run(
            lambda: _call_with_hints(
                lambda: self.session.stop_policy(handle, timeout_s=stop_budget),
                "stop policy",
            ),
            budget=stop_budget,
        )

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
        """Start an on-board policy and block until it finishes.

        ``shadow`` mode does not enable torque or move the arm.
        """
        self._require_policy_runtime(mode)
        load_budget = _checked_finite_float(load_timeout_s, "load_timeout_s", positive=True)
        if timeout_s is not None:
            wait_budget = _checked_finite_float(timeout_s, "timeout_s", positive=True)
        elif max_seconds is not None:
            wait_budget = _checked_finite_float(max_seconds, "max_seconds", positive=True) + 10.0
        else:
            wait_budget = ACTION_MAX_TIMEOUT_S
        return self._run(
            lambda: _call_with_hints(
                lambda: self.session.run_policy(
                    policy_id,
                    mode=mode,
                    fps=fps,
                    max_seconds=max_seconds,
                    i_am_at_the_arm=i_am_at_the_arm,
                    release_gate=release_gate,
                    load_timeout_s=load_budget,
                    timeout_s=timeout_s,
                    tag=tag,
                ),
                f"policy '{policy_id}'",
            ),
            budget=load_budget + wait_budget,
        )

    # ---- collision guard (capability collision_guard) ------------------------

    def collision_guard(self) -> dict:
        """Effective guard configuration: enabled, sensitivity and the scaled thresholds (N·m)."""
        return self._run(self.client.get_collision_guard)

    def set_collision_guard(
        self,
        enabled: Optional[bool] = None,
        sensitivity: Optional[str] = None,
        expected_revision: Optional[int] = None,
    ) -> dict:
        """Switch the collision guard on/off and/or set ``sensitivity`` ("low", "medium", "high").

        The guard is off by default and its thresholds are uncalibrated placeholders.
        Returns the effective configuration.
        """
        if sensitivity is not None and sensitivity not in SENSITIVITIES:
            raise ValueError(f"sensitivity must be one of {', '.join(SENSITIVITIES)}")

        rev_kw = {"expected_revision": expected_revision} if expected_revision is not None else {}

        def go() -> dict:
            self.session.set_collision_guard(enabled, sensitivity, **rev_kw)
            return self.client.get_collision_guard()

        return self._run(go)

    def wait_until_clear(self, timeout_s: float = 10.0) -> ArmStatus:
        """After a COLLISION: block until the arm has resumed (``collision.active`` is false).

        Raises :class:`ArmFaultError` (code ``COLLISION``) when repeated collisions escalated to a fault
        that needs a person, and :class:`MotionTimeout` after ``timeout_s``. Returns at once when the
        guard is off.
        """

        def clear(o: ArmStatus) -> bool:
            if o.is_stopped:
                raise ArmFaultError(o)
            return not (o.collision or {}).get("active")

        return self._run(
            lambda: self.session._wait_until(
                self.session._frames, clear, timeout_s, "the collision to clear", check_stopped=False
            ),
            timeout_s,
        )

    # ---- faults --------------------------------------------------------------

    def recover(self, max_attempts: int = 1) -> ArmStatus:
        """Clear a fault that armd marks recoverable, then turn torque on again.

        Clears only when the observation's ``fault.recoverable`` is true (armd with fault codes).
        E-stops, faults armd marks not recoverable, and faults on an armd without fault codes
        raise :class:`ArmFaultError`: check the arm and clear them in the web cockpit.
        """
        return self._run(lambda: self._recover(max_attempts), 20.0 * max(1, int(max_attempts)))

    def _recover(self, max_attempts: int) -> ArmStatus:
        obs = self.session.wait_for_observation(timeout=2.0)
        if not obs.is_stopped:
            return obs
        where = "; check the arm, then clear it in the web cockpit"
        if not self.schema.has("fault_codes"):
            raise ArmFaultError(
                obs,
                f"arm is in {obs.safety_state}; this armd reports no fault codes, "
                f"so faults are not cleared automatically{where}",
            )
        if not obs.recoverable:
            msg = (obs.fault or {}).get("message") or obs.safety_state
            raise ArmFaultError(obs, f"{msg} (not recoverable automatically){where}")
        last: Optional[RebotError] = None
        for _ in range(max(1, int(max_attempts))):
            try:
                # bound to obs.epoch_id: a stop that latches after this check is re-checked, not cleared blindly
                self.session.clear_fault(obs, recheck=lambda o: o.recoverable)
                self.session._wait_until(
                    self.session._frames,
                    lambda o: not o.is_stopped and o.feedback_valid,
                    3.0,
                    "fresh feedback after clear_fault",
                    check_stopped=False,
                )
                self.session.torque(True)
                return self.session._wait_until(self.session._frames, lambda o: o.is_operational, 5.0, "torque on")
            except ArmCommandRejected as exc:
                if exc.code in ("OPERATOR_REQUIRED", "POLICY_REVISION_MISMATCH"):
                    raise
                last = exc
                obs = self.session.latest_observation() or obs
                if obs.is_stopped and not obs.recoverable:
                    break
            except (ActionFailed, ArmFaultError, ArmConnectionError) as exc:
                last = exc
                obs = self.session.latest_observation() or obs
                if obs.is_stopped and not obs.recoverable:
                    break
            except RebotError as exc:
                last = exc
        raise ArmFaultError(obs, f"recovery failed after {max_attempts} attempt(s): {last}{where}")


__all__ = ["Arm", "default_client_id"]
