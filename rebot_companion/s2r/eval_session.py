"""Single-owner arm session state machine for ``rebot-s2r eval-real``.

``ArmOwnership`` is the ONLY module allowed to open an ``ArmSession`` / acquire a lease,
issue motion (scan pose, policy handoff via ``owned_session=``, park), or gate on safety
telemetry during an evaluation run.

State machine: ``IDLE -> OWNED -> (LOST | FAULTED | RELEASED)``

Each normal trial opens at most ONE session at ``prepare_scan_pose()``, lends it to
``PolicyRunner(..., owned_session=...)``, retains it across hold/rubric, and closes it in
``finish()``. ``LOST`` and ``FAULTED`` are terminal latches for the entire process run:
once latched from structured SDK errors or the sticky session evidence snapshot, every
motion or session method raises :class:`ControlLost` or :class:`ArmFaulted` without
touching the arm or reacquiring a lease, and ``finish()`` only releases local resources.
No path ever issues a fault-clear command.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from rebot.client import ArmdClient, ArmSession, ArmStatus
from rebot.errors import (
    ActionFailed,
    ArmCommandRejected,
    ArmdRestarted,
    ArmFaultError,
    GuardTimeout,
    LeaseError,
    RebotError,
    ServoRejected,
)
from rebot.session_evidence import (
    EVIDENCE_COLLISION,
    EVIDENCE_DISCONNECT,
    EVIDENCE_ESTOP,
    EVIDENCE_FAULT,
    EVIDENCE_LEASE_LOST,
    EVIDENCE_SERVO_REJECT,
    EVIDENCE_UNCONFIRMED_STOP,
    SessionControlSnapshot,
)

from ..policy_runner import Policy, PolicyRunner, RunResult

log = logging.getLogger("rebot_companion.s2r.eval_session")

SAFETY_FAULT_REASONS = frozenset({"fault", "estop", "collision_hold", "blocked"})
_LEASE_ERROR_CODES = frozenset(
    {
        "LEASE_LOST",
        "NO_LEASE",
        "LEASE_BUSY",
        "CONTROLLER_BUSY",
        "PREEMPT_COOLDOWN",
        "GUARD_TIMEOUT",
        "ARMD_RESTARTED",
    }
)
_ESTOP_ERROR_CODES = frozenset({"ESTOP", "ESTOP_ACTIVE", "E_STOP"})
_COLLISION_ERROR_CODES = frozenset({"COLLISION", "COLLISION_HOLD"})
_FAULT_ERROR_CODES = frozenset(
    {
        "FAULT",
        "FAULT_ACTIVE",
        "WATCHDOG",
        "EPOCH_MISMATCH",
        "SAFETY_FAULT",
        "SAFETY_STOP",
        "FOLLOWING_ERROR",
        "OVERCURRENT",
    }
)
_PRIMARY_FAULT_MAP: dict[str, tuple[str, str]] = {
    EVIDENCE_ESTOP: ("estop", "E-stop latched"),
    EVIDENCE_FAULT: ("fault", "arm fault"),
    EVIDENCE_COLLISION: ("collision_hold", "collision hold"),
}
_PRIMARY_EVIDENCE_KINDS = frozenset(
    {
        EVIDENCE_ESTOP,
        EVIDENCE_FAULT,
        EVIDENCE_COLLISION,
        EVIDENCE_LEASE_LOST,
        EVIDENCE_DISCONNECT,
    }
)


class OwnershipState(str, Enum):
    IDLE = "IDLE"
    OWNED = "OWNED"
    RELEASED = "RELEASED"
    LOST = "LOST"
    FAULTED = "FAULTED"


class OwnershipError(RuntimeError):
    """Base error for terminal ownership transitions."""

    def __init__(self, reason: str, detail: str = "", *, safety_fault: bool = False) -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail
        self.safety_fault = safety_fault


class ControlLost(OwnershipError):
    """Raised once control lease ownership is terminally latched as ``LOST``."""

    def __init__(self, detail: str = "control lease lost") -> None:
        super().__init__("lease_lost", detail, safety_fault=False)


class ArmFaulted(OwnershipError):
    """Raised once arm safety/control state is terminally latched as ``FAULTED``."""

    def __init__(self, reason: str, detail: str = "", *, safety_fault: bool | None = None) -> None:
        sf = (reason in SAFETY_FAULT_REASONS) if safety_fault is None else bool(safety_fault)
        super().__init__(reason, detail, safety_fault=sf)


class ScanPoseError(OwnershipError):
    """Raised when moving to or verifying the scan pose fails without a latch."""

    def __init__(self, reason: str, detail: str = "", *, scan_check: dict[str, Any] | None = None) -> None:
        super().__init__(reason, detail, safety_fault=False)
        self.scan_check = scan_check


@dataclass
class FinishOutcome:
    """Result of ``ArmOwnership.finish()``."""

    requested: bool
    parked: bool
    detail: str
    terminal_reason: str | None = None
    terminal_detail: str | None = None
    safety_fault: bool = False

    def to_park_dict(self) -> dict[str, Any]:
        return {"requested": self.requested, "parked": self.parked, "detail": self.detail}


def _park_failed(detail: str, *, terminal_detail: str | None = None) -> FinishOutcome:
    return FinishOutcome(
        requested=True,
        parked=False,
        detail=detail,
        terminal_reason="park_failed",
        terminal_detail=detail if terminal_detail is None else terminal_detail,
    )


class SignalGuard:
    """Single ``try/finally`` manager for SIGINT/SIGTERM across camera start, trials, runner, and cleanup."""

    def __init__(self) -> None:
        self.stop_requested = threading.Event()
        self.signals_received: list[int] = []
        self._stop_flag = False
        self._shield_depth = 0
        self._shield_on_first = False
        self._cancel_hook: Callable[[], None] | None = None
        self._saved: dict[int, Any] = {}
        self._installed = False

    @property
    def is_shielded(self) -> bool:
        return self._shield_depth > 0 or self._cancel_hook is not None

    def _handle(self, signum: int, _frame: Any) -> None:
        self.signals_received.append(signum)
        self._stop_flag = True
        hook = self._cancel_hook
        if hook is not None:
            hook()
            return
        self.stop_requested.set()
        if self._shield_depth > 0:
            return
        if self._shield_on_first:
            self._shield_depth += 1
        raise KeyboardInterrupt

    def __enter__(self) -> SignalGuard:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                self._saved[sig] = signal.signal(sig, self._handle)
                self._installed = True
            except ValueError:
                pass
        return self

    def __exit__(self, *_exc: Any) -> None:
        for sig, prev in self._saved.items():
            try:
                signal.signal(sig, prev)
            except ValueError:
                pass
        self._saved.clear()
        self._installed = False

    @contextlib.contextmanager
    def shield(self) -> Iterator[None]:
        """Defer further SIGINT/SIGTERM interrupts while cleanup or report persistence executes."""
        self._shield_depth += 1
        try:
            yield
        finally:
            self._shield_depth -= 1

    @contextlib.contextmanager
    def delegate_cancel(self, cancel_fn: Callable[[], None] | None) -> Iterator[None]:
        """Route signals to an async-signal-safe cancel hook (or shield after the first signal)."""
        if callable(cancel_fn):
            prev_hook = self._cancel_hook
            self._cancel_hook = cancel_fn
            try:
                if self._stop_flag or self.stop_requested.is_set():
                    cancel_fn()
                yield
            finally:
                self._cancel_hook = prev_hook
                if self._stop_flag:
                    self.stop_requested.set()
            return
        prev_depth, prev_first = self._shield_depth, self._shield_on_first
        self._shield_on_first = True
        try:
            yield
        finally:
            self._shield_on_first = prev_first
            self._shield_depth = prev_depth


def _is_obs_faulted(obs: ArmStatus | None) -> tuple[bool, str | None, str | None]:
    if obs is None:
        return False, None, None
    if obs.safety_state == "EStop":
        return True, "estop", "E-stop latched"
    if obs.safety_state == "Fault":
        return True, "fault", obs.fault_code or str(obs.fault_reason or "arm fault")
    if obs.collision and obs.collision.get("active"):
        return True, "collision_hold", f"collision hold on joint {obs.collision.get('joint')}"
    return False, None, None


def _classify_error_code(code: Any) -> tuple[str, str] | None:
    """Classify a structured SDK/armd error code into ``('lost'|'fault', reason)`` or ``None``."""
    tok = str(code or "").strip().upper()
    if not tok:
        return None
    if tok in _LEASE_ERROR_CODES:
        return ("lost", "lease_lost")
    if tok in _ESTOP_ERROR_CODES or tok.startswith("ESTOP"):
        return ("fault", "estop")
    if tok in _COLLISION_ERROR_CODES or tok.startswith("COLLISION"):
        return ("fault", "collision_hold")
    if tok in _FAULT_ERROR_CODES or tok.startswith("FAULT"):
        return ("fault", "fault")
    return None


def _extract_other_lease_holder(raw_obs: Any, own_prefix: str) -> str | None:
    if not isinstance(raw_obs, Mapping):
        return None
    holder = raw_obs.get("lease_holder")
    if holder in (None, "", {}):
        return None
    if isinstance(holder, Mapping):
        cid = holder.get("client_id") or holder.get("owner") or holder.get("id")
        if not isinstance(cid, str) or not cid.strip():
            return None
        holder_str = cid.strip()
    elif isinstance(holder, str):
        holder_str = holder.strip()
        if not holder_str:
            return None
    else:
        return str(holder)
    return None if holder_str.startswith(own_prefix) else holder_str


class ArmOwnership:
    """Per-run arm session and lease owner with terminal ``LOST`` / ``FAULTED`` latches."""

    def __init__(
        self,
        client: ArmdClient,
        *,
        scan_pose: str,
        scan_positions: Sequence[float],
        speed_scale: float,
        scan_pose_tol_rad: float,
        connect_timeout: float = 5.0,
        scan_move_timeout_s: float = 30.0,
        park_timeout_s: float = 30.0,
        obs_hz: int = 50,
        send_timeout: float = 1.0,
        client_id_prefix: str | None = None,
        session_factory: Callable[..., Any] = ArmSession,
        runner_factory: Callable[..., Any] = PolicyRunner,
    ) -> None:
        self.client = client
        self.scan_pose = scan_pose
        self.scan_positions = tuple(float(v) for v in scan_positions)
        self.speed_scale = float(speed_scale)
        self.scan_pose_tol_rad = float(scan_pose_tol_rad)
        self.connect_timeout = float(connect_timeout)
        self.scan_move_timeout_s = float(scan_move_timeout_s)
        self.park_timeout_s = float(park_timeout_s)
        self.obs_hz = max(50, int(obs_hz))
        self.send_timeout = min(1.0, float(send_timeout))
        self.client_id_prefix = client_id_prefix or f"rebot-s2r-eval-{os.getpid()}"
        self._session_factory = session_factory
        self._runner_factory = runner_factory
        self.state: OwnershipState = OwnershipState.IDLE
        self.latch_reason: str | None = None
        self.latch_detail: str | None = None
        self.last_run_result: RunResult | None = None
        self.last_evidence_snapshot: SessionControlSnapshot | None = None
        self._session: Any = None
        self._seq = 0

    @property
    def is_latched(self) -> bool:
        return self.state in (OwnershipState.LOST, OwnershipState.FAULTED)

    @property
    def has_active_session(self) -> bool:
        return self._session is not None

    @property
    def _is_safety_fault_latch(self) -> bool:
        return self.state == OwnershipState.FAULTED and self.latch_reason in SAFETY_FAULT_REASONS

    def _latch_lost(self, detail: str) -> None:
        if not self.is_latched:
            self.state = OwnershipState.LOST
            self.latch_reason = "lease_lost"
            self.latch_detail = detail or "control lease lost"

    def _latch_fault(self, reason: str, detail: str) -> None:
        if not self.is_latched:
            self.state = OwnershipState.FAULTED
            self.latch_reason = reason
            self.latch_detail = detail

    def _apply_code_latch(self, code: Any, detail: str) -> bool:
        classified = _classify_error_code(code)
        if classified is None:
            return False
        kind, reason = classified
        if kind == "lost":
            self._latch_lost(detail or str(code))
        else:
            self._latch_fault(reason, detail or str(code))
        return True

    def _raise_if_latched(self) -> None:
        if self.state == OwnershipState.FAULTED:
            raise ArmFaulted(
                self.latch_reason or "fault",
                self.latch_detail or "",
                safety_fault=self._is_safety_fault_latch,
            )
        if self.state == OwnershipState.LOST:
            raise ControlLost(self.latch_detail or "control lease lost")

    def _ensure_session(self) -> Any:
        self._raise_if_latched()
        self.sync_session_evidence()
        self._raise_if_latched()
        if self._session is None:
            raise ControlLost("no active ownership session")
        return self._session

    def _apply_evidence_snapshot(self, snap: SessionControlSnapshot) -> None:
        self.last_evidence_snapshot = snap
        if self.is_latched:
            return
        primary = sorted(
            (ev for ev in snap.events if ev.kind in _PRIMARY_EVIDENCE_KINDS),
            key=lambda ev: ev.monotonic_s,
        )
        for ev in primary:
            if ev.kind in _PRIMARY_FAULT_MAP:
                reason, fallback = _PRIMARY_FAULT_MAP[ev.kind]
                self._latch_fault(reason, ev.detail or ev.code or fallback)
            else:
                self._latch_lost(ev.detail or ev.code or "control lease lost")
            return

        servo_ev = snap.first_of(EVIDENCE_SERVO_REJECT)
        if servo_ev is not None:
            detail = servo_ev.detail or servo_ev.code or "servo rejected"
            if not self._apply_code_latch(servo_ev.code, detail):
                self._latch_fault("servo_rejected", detail)
            return
        if snap.pending_servo_error is not None:
            raw = snap.pending_servo_error
            code = raw.get("code") or raw.get("error") or raw.get("reason")
            detail = str(raw.get("message") or raw.get("reason") or code or "servo rejected")
            if not self._apply_code_latch(code, detail):
                self._latch_fault("servo_rejected", detail)
            return
        if snap.epoch_changed:
            self._latch_fault("fault", f"armd safety epoch changed ({snap.initial_epoch_id} -> {snap.epoch_id})")
            return
        unconf = snap.first_of(EVIDENCE_UNCONFIRMED_STOP)
        if unconf is not None:
            self._latch_fault("unconfirmed_stop", unconf.detail or "stop not confirmed")
            return
        if snap.lease_lost is not None:
            msg = snap.lease_lost.get("reason") or snap.lease_lost.get("message") or "control lease lost"
            self._latch_lost(str(msg))
        elif snap.closed_reason is not None and not snap.intentional_close:
            self._latch_lost(snap.closed_reason)
        elif not snap.has_lease and not snap.intentional_close:
            self._latch_lost("control lease lost")

    def _sync_evidence_from(self, sess: Any, *, after_close: bool = False) -> SessionControlSnapshot | None:
        if sess is None:
            return self.last_evidence_snapshot
        snap_fn = getattr(sess, "control_snapshot", None)
        if callable(snap_fn):
            snap = snap_fn()
            if isinstance(snap, SessionControlSnapshot):
                self._apply_evidence_snapshot(snap)
                return snap
        if not self.is_latched:
            raw_lost = getattr(sess, "lease_lost", None)
            closed_reason = getattr(sess, "closed_reason", None)
            if raw_lost is not None or (not after_close and not getattr(sess, "has_lease", True)):
                msg = (raw_lost or {}).get("reason") if isinstance(raw_lost, Mapping) else raw_lost
                self._latch_lost(str(msg or "control lease lost"))
            elif not after_close and closed_reason is not None:
                self._latch_lost(str(closed_reason))
        return self.last_evidence_snapshot

    def sync_session_evidence(self) -> SessionControlSnapshot | None:
        """Consult the active session's sticky evidence snapshot and latch ``LOST``/``FAULTED``."""
        return self._sync_evidence_from(self._session)

    sync_session_latch = sync_session_evidence

    def _classify_action_result(self, res: Any) -> bool:
        """Classify a non-ok ``ActionResult`` (observation + action code) before any follow-on call."""
        faulted, f_reason, f_detail = _is_obs_faulted(getattr(res, "status", None))
        if faulted:
            self._latch_fault(str(f_reason), str(f_detail))
            return True
        act = getattr(res, "action", None)
        if act is not None:
            code = getattr(act, "code", None)
            detail = str(getattr(act, "message", None) or code or getattr(act, "state", "") or "")
            if self._apply_code_latch(code, detail):
                return True
        self.sync_session_evidence()
        return self.is_latched

    def _classify_sdk_error(self, exc: BaseException) -> bool:
        """Classify structured SDK errors BEFORE probing REST state or issuing another command."""
        if isinstance(exc, (LeaseError, GuardTimeout, ArmdRestarted)):
            self._latch_lost(str(exc))
            return True
        if isinstance(exc, ArmFaultError):
            faulted, f_reason, f_detail = _is_obs_faulted(getattr(exc, "status", None))
            if faulted:
                self._latch_fault(str(f_reason), str(f_detail))
            elif not self._apply_code_latch(getattr(exc, "code", None), str(exc)):
                self._latch_fault("fault", str(exc))
            return True
        if isinstance(exc, ActionFailed):
            faulted, f_reason, f_detail = _is_obs_faulted(getattr(exc, "obs", None))
            if faulted:
                self._latch_fault(str(f_reason), str(f_detail))
                return True
            act = getattr(exc, "status", None)
            if self._apply_code_latch(getattr(exc, "code", None), str(exc)) or (
                act is not None and self._apply_code_latch(getattr(act, "code", None), str(exc))
            ):
                return True
        elif isinstance(exc, ArmCommandRejected):
            if self._apply_code_latch(getattr(exc, "code", None), str(exc)):
                return True
            state = getattr(exc, "safety_state", None)
            if state in ("EStop", "Fault"):
                self._latch_fault("estop" if state == "EStop" else "fault", str(exc))
                return True
            if isinstance(exc, ServoRejected):
                self._latch_fault("servo_rejected", str(exc))
                return True
        elif isinstance(exc, RebotError):
            if self._apply_code_latch(getattr(exc, "code", None), str(exc)):
                return True
        self.sync_session_evidence()
        return self.is_latched

    def _close_session_local(self) -> None:
        sess, self._session = self._session, None
        if sess is None:
            return
        self._sync_evidence_from(sess)
        try:
            sess.close()
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("closing eval session failed: %s", exc)
        finally:
            self._sync_evidence_from(sess, after_close=True)

    def _next_client_id(self, role: str) -> str:
        self._seq += 1
        return f"{self.client_id_prefix}-{role}-{self._seq}"

    def _open_session(self, role: str) -> Any:
        self._raise_if_latched()
        if self._session is not None:
            return self._session
        sess = self._session_factory(
            self.client,
            client_id=self._next_client_id(role),
            safe_exit="off",
            connect_timeout=self.connect_timeout,
            obs_hz=self.obs_hz,
            send_timeout=self.send_timeout,
        )
        try:
            sess.open()
        except BaseException as exc:
            self._session = sess
            self._classify_sdk_error(exc)
            self._close_session_local()
            self._raise_if_latched()
            raise
        self._session = sess
        self.state = OwnershipState.OWNED
        return sess

    def _read_http_observation(self) -> tuple[ArmStatus, dict[str, Any] | None]:
        req = getattr(self.client, "request", None)
        if callable(req):
            res = req("GET", "/api/v1/observation")
            res.raise_for_status()
            raw = res.json()
            if isinstance(raw, dict):
                return ArmStatus.from_dict(raw), raw
        return self.client.get_observation(), None

    def read_safety_observation(self) -> ArmStatus:
        """Read-only observation gate; latches ``FAULTED`` or ``LOST`` if faulted or held by another client."""
        self._raise_if_latched()
        obs, raw = self._read_http_observation()
        faulted, f_reason, f_detail = _is_obs_faulted(obs)
        if faulted:
            self._latch_fault(str(f_reason), str(f_detail))
            raise ArmFaulted(str(f_reason), str(f_detail))
        other = _extract_other_lease_holder(raw, self.client_id_prefix)
        if other is not None:
            detail = f"another client holds control lease: {other!r}"
            self._latch_lost(detail)
            raise ControlLost(detail)
        return obs

    def _probe_client_fault_no_lease(self) -> None:
        if self.is_latched:
            return
        try:
            obs, raw = self._read_http_observation()
        except Exception:
            return
        faulted, f_reason, f_detail = _is_obs_faulted(obs)
        if faulted:
            self._latch_fault(str(f_reason), str(f_detail))
            return
        other = _extract_other_lease_holder(raw, self.client_id_prefix)
        if other is not None:
            self._latch_lost(f"another client holds control lease: {other!r}")

    def _classify_or_probe_and_raise(self, exc: BaseException) -> None:
        self._classify_sdk_error(exc)
        self._raise_if_latched()
        self._probe_client_fault_no_lease()
        self._raise_if_latched()

    def check_session_observation(self, timeout_s: float | None = None) -> ArmStatus:
        """Wait for a fresh observation on the active session and enforce lease + safety latches."""
        sess = self._ensure_session()
        wait_s = min(self.connect_timeout, 2.0) if timeout_s is None else float(timeout_s)
        try:
            obs = sess.wait_for_observation(wait_s)
        except BaseException as exc:
            self._classify_or_probe_and_raise(exc)
            raise
        faulted, f_reason, f_detail = _is_obs_faulted(obs)
        if faulted:
            self._latch_fault(str(f_reason), str(f_detail))
            raise ArmFaulted(str(f_reason), str(f_detail))
        self.sync_session_evidence()
        self._raise_if_latched()
        return obs

    def prepare_scan_pose(self) -> dict[str, Any]:
        """Open the trial's single session, arm if needed, move to ``scan_pose`` at capped speed, and keep it."""
        self._raise_if_latched()
        fail_check = {
            "verified": False,
            "pose_name": self.scan_pose,
            "max_err_rad": None,
            "tol_rad": self.scan_pose_tol_rad,
        }
        sess = self._open_session("scan")
        try:
            obs = self.check_session_observation(self.connect_timeout)
            if not (obs.is_torqued and obs.is_operational):
                sess.torque(True)
                deadline = time.monotonic() + self.connect_timeout
                while not (obs.is_torqued and obs.is_operational):
                    if time.monotonic() > deadline:
                        raise ScanPoseError(
                            "not_armed", f"torque on timed out (state {obs.safety_state})", scan_check=fail_check
                        )
                    obs = self.check_session_observation(self.connect_timeout)

            res = sess.move_to_pose(
                self.scan_pose, speed_scale=self.speed_scale, include_gripper=True, timeout=self.scan_move_timeout_s
            )
            if not res.ok:
                self._classify_action_result(res)
                self._raise_if_latched()
                act = getattr(res, "action", None)
                detail = str((act.message or act.code or act.state) if act else "move_to_pose failed")
                raise ScanPoseError("scan_pose_failed", detail, scan_check=fail_check)

            obs = self.check_session_observation(self.connect_timeout)
            max_err = max(abs(float(a) - float(b)) for a, b in zip(obs.positions, self.scan_positions))
            check = {
                "verified": max_err <= self.scan_pose_tol_rad,
                "pose_name": self.scan_pose,
                "max_err_rad": round(max_err, 6),
                "tol_rad": self.scan_pose_tol_rad,
            }
            if max_err > self.scan_pose_tol_rad:
                raise ScanPoseError(
                    "scan_pose_mismatch",
                    f"settled error {max_err:.4f} rad > {self.scan_pose_tol_rad:.4f} rad",
                    scan_check=check,
                )
            return check
        except (ControlLost, ArmFaulted, ScanPoseError):
            raise
        except KeyboardInterrupt:
            self.sync_session_evidence()
            if not self.is_latched:
                try:
                    sess.stop()
                except RebotError as stop_exc:
                    self._classify_sdk_error(stop_exc)
                    if not self.is_latched:
                        self._probe_client_fault_no_lease()
                except Exception:
                    self.sync_session_evidence()
            raise
        except RebotError as exc:
            self._classify_or_probe_and_raise(exc)
            raise ScanPoseError("scan_pose_failed", str(exc), scan_check=fail_check) from exc

    def run_policy(
        self,
        policy_obj: Policy,
        runner_kwargs: Mapping[str, Any],
        *,
        signal_guard: SignalGuard | None = None,
    ) -> RunResult:
        """Lend the trial's single owned session to ``PolicyRunner(..., owned_session=...)`` and check evidence."""
        sess = self._ensure_session()
        self.last_run_result = None
        runner = self._runner_factory(
            self.client,
            policy_obj,
            client_id=self._next_client_id("policy"),
            owned_session=sess,
            **dict(runner_kwargs),
        )
        sig_ctx = (
            signal_guard.delegate_cancel(getattr(runner, "request_cancel", None))
            if signal_guard is not None
            else contextlib.nullcontext()
        )
        try:
            with sig_ctx:
                run_res = runner.run()
        except KeyboardInterrupt:
            self.sync_session_evidence()
            if not self.is_latched:
                self._probe_client_fault_no_lease()
            raise
        except BaseException as exc:
            self._classify_or_probe_and_raise(exc)
            raise

        self.last_run_result = run_res
        self.sync_session_evidence()
        self._raise_if_latched()
        if not run_res.ok:
            self._probe_client_fault_no_lease()
            self._raise_if_latched()
        return run_res

    def acquire_hold(self) -> ArmStatus:
        """Verify the existing held session (zero new lease acquisitions) and return a fresh observation."""
        self._ensure_session()
        return self.check_session_observation(self.connect_timeout)

    def _finish_outcome_for_exc(self, exc: OwnershipError) -> FinishOutcome:
        return FinishOutcome(
            requested=False,
            parked=False,
            detail=f"not parked: {exc.reason}",
            terminal_reason=exc.reason,
            terminal_detail=exc.detail,
            safety_fault=exc.safety_fault,
        )

    def _latched_finish_outcome(self) -> FinishOutcome:
        return FinishOutcome(
            requested=False,
            parked=False,
            detail=f"not parked: {self.latch_reason}",
            terminal_reason=self.latch_reason,
            terminal_detail=self.latch_detail,
            safety_fault=self._is_safety_fault_latch,
        )

    def finish(self, reason: str, *, park: bool = True) -> FinishOutcome:
        """Single cleanup path for end-of-trial, early stop, rubric timeout, and interrupts (no reacquisition)."""
        self.sync_session_evidence()
        if self.is_latched:
            self._close_session_local()
            return self._latched_finish_outcome()
        if self.state != OwnershipState.OWNED:
            self._close_session_local()
            return self._latched_finish_outcome() if self.is_latched else FinishOutcome(False, False, "not owned")
        sess = self._session
        if sess is None:
            self.state = OwnershipState.RELEASED
            return FinishOutcome(requested=False, parked=False, detail="no active session")

        outcome: FinishOutcome | None = None
        try:
            obs = self.check_session_observation(min(self.connect_timeout, 2.0))
            if not park:
                outcome = FinishOutcome(False, False, "holding (--no-park)")
            elif not obs.is_torqued:
                outcome = (
                    FinishOutcome(True, True, "already torque off")
                    if (obs.safety_state == "Idle" or obs.is_operational)
                    else _park_failed(f"unexpected state {obs.safety_state} with torque off")
                )
            elif not obs.is_operational:
                outcome = _park_failed(f"not parked: state {obs.safety_state}")
            else:
                if reason == "interrupted":
                    try:
                        sess.stop()
                    except RebotError as stop_exc:
                        self._classify_or_probe_and_raise(stop_exc)
                        outcome = _park_failed(f"stop failed: {stop_exc}", terminal_detail=str(stop_exc))
                if outcome is None:
                    move_res = sess.move_to_pose(
                        self.scan_pose,
                        speed_scale=self.speed_scale,
                        include_gripper=True,
                        timeout=self.scan_move_timeout_s,
                    )
                    if not move_res.ok:
                        self._classify_action_result(move_res)
                        self._raise_if_latched()
                        act = getattr(move_res, "action", None)
                        detail = str((act.message or act.code or act.state) if act else "return to scan_pose failed")
                        outcome = _park_failed(f"park failed: {detail}", terminal_detail=detail)
                    else:
                        self.check_session_observation(min(self.connect_timeout, 2.0))
                        unload_res = sess.unload(wait=True, timeout=self.park_timeout_s)
                        if unload_res is not None and hasattr(unload_res, "ok") and not unload_res.ok:
                            self._classify_action_result(unload_res)
                            self._raise_if_latched()
                            act = getattr(unload_res, "action", None)
                            msg = str((act.message or act.code or act.state) if act else "unload failed")
                            outcome = _park_failed(msg)
                        else:
                            after_obs = self.check_session_observation(min(self.connect_timeout, 2.0))
                            if after_obs.is_torqued or (
                                after_obs.safety_state != "Idle" and not after_obs.is_operational
                            ):
                                outcome = _park_failed(
                                    f"unload completed without resting torque-off Idle "
                                    f"(state={after_obs.safety_state}, torqued={after_obs.is_torqued})"
                                )
                            else:
                                outcome = FinishOutcome(True, True, "parked")
        except (ControlLost, ArmFaulted) as exc:
            outcome = self._finish_outcome_for_exc(exc)
        except RebotError as exc:
            self._classify_sdk_error(exc)
            if not self.is_latched:
                self._probe_client_fault_no_lease()
            outcome = (
                self._latched_finish_outcome()
                if self.is_latched
                else _park_failed(f"park failed: {exc}", terminal_detail=str(exc))
            )
        finally:
            self._close_session_local()
            if not self.is_latched:
                self.state = OwnershipState.RELEASED

        if self.is_latched:
            return self._latched_finish_outcome()
        assert outcome is not None
        return outcome
