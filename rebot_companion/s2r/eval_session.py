"""Single-owner arm session state machine for ``rebot-s2r eval-real``.

``ArmOwnership`` is the ONLY module allowed to open an ``ArmSession`` / acquire a lease,
issue motion (scan pose, policy handoff, park), or gate on safety telemetry during an
evaluation run.

State machine:
    ``IDLE -> OWNED -> (LOST | FAULTED | RELEASED)``

``LOST`` and ``FAULTED`` are terminal latches for the entire process run: once latched,
every motion or session method raises :class:`ControlLost` or :class:`ArmFaulted`
without touching the arm or reacquiring a lease, and ``finish()`` only releases local
resources. No path ever issues a fault-clear command.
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
from rebot.errors import LeaseError, RebotError

from ..policy_runner import Policy, PolicyRunner, RunResult

log = logging.getLogger("rebot_companion.s2r.eval_session")

SAFETY_FAULT_REASONS = frozenset({"fault", "estop", "collision_hold", "blocked"})
_LEASE_ERROR_CODES = frozenset({"LEASE_LOST", "NO_LEASE", "LEASE_BUSY", "CONTROLLER_BUSY"})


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
    """Raised once arm safety state is terminally latched as ``FAULTED``."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason, detail, safety_fault=True)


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


class SignalGuard:
    """Single ``try/finally`` manager for SIGINT and SIGTERM across camera start, trials, and cleanup.

    * First signal sets ``stop_requested`` and raises ``KeyboardInterrupt`` when not shielded.
    * During shielded sections (``finish()`` and atomic report writes), further SIGINT/SIGTERM
      signals are recorded in ``signals_received`` and ignored so cleanup and persistence finish.
    * Always restores original handlers on exit, even if camera startup fails.
    """

    def __init__(self) -> None:
        self.stop_requested = threading.Event()
        self.signals_received: list[int] = []
        self._shield_depth = 0
        self._saved: dict[int, Any] = {}
        self._installed = False

    @property
    def is_shielded(self) -> bool:
        return self._shield_depth > 0

    def _handle(self, signum: int, _frame: Any) -> None:
        self.signals_received.append(signum)
        self.stop_requested.set()
        if self._shield_depth > 0:
            return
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


def _is_lease_exception(exc: BaseException) -> bool:
    if isinstance(exc, LeaseError):
        return True
    code = str(getattr(exc, "code", "") or "").upper()
    if code in _LEASE_ERROR_CODES:
        return True
    msg = str(exc)
    msg_upper = msg.upper()
    return any(tok in msg_upper for tok in _LEASE_ERROR_CODES)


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
    if holder_str.startswith(own_prefix):
        return None
    return holder_str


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
        self.client_id_prefix = client_id_prefix or f"rebot-s2r-eval-{os.getpid()}"
        self._session_factory = session_factory
        self._runner_factory = runner_factory

        self.state: OwnershipState = OwnershipState.IDLE
        self.latch_reason: str | None = None
        self.latch_detail: str | None = None
        self._session: Any = None
        self._seq = 0

    @property
    def is_latched(self) -> bool:
        return self.state in (OwnershipState.LOST, OwnershipState.FAULTED)

    @property
    def has_active_session(self) -> bool:
        return self._session is not None

    def _latch_lost(self, detail: str) -> None:
        if self.is_latched:
            return
        self.state = OwnershipState.LOST
        self.latch_reason = "lease_lost"
        self.latch_detail = detail or "control lease lost"

    def _latch_fault(self, reason: str, detail: str) -> None:
        if self.is_latched:
            return
        self.state = OwnershipState.FAULTED
        self.latch_reason = reason
        self.latch_detail = detail

    def _raise_if_latched(self) -> None:
        if self.state == OwnershipState.FAULTED:
            raise ArmFaulted(self.latch_reason or "fault", self.latch_detail or "")
        if self.state == OwnershipState.LOST:
            raise ControlLost(self.latch_detail or "control lease lost")

    def _close_session_local(self) -> None:
        sess, self._session = self._session, None
        if sess is None:
            return
        if getattr(sess, "lease_lost", None) is not None:
            reason = (sess.lease_lost or {}).get("reason") if isinstance(sess.lease_lost, Mapping) else sess.lease_lost
            self._latch_lost(str(reason or "control lease lost"))
        try:
            sess.close()
        except Exception as exc:  # pragma: no cover - defensive
            log.warning("closing eval session failed: %s", exc)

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
        )
        try:
            sess.open()
        except BaseException as exc:
            if _is_lease_exception(exc) or getattr(sess, "lease_lost", None) is not None:
                self._latch_lost(str(exc))
                try:
                    sess.close()
                except Exception:
                    pass
                raise ControlLost(str(exc)) from exc
            try:
                sess.close()
            except Exception:
                pass
            raise
        self._session = sess
        self.state = OwnershipState.OWNED
        return sess

    def _read_http_observation(self) -> tuple[ArmStatus, dict[str, Any] | None]:
        """Read observation over REST (no lease) and return ``(ArmStatus, raw_dict_or_None)``."""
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

    def sync_session_latch(self) -> None:
        """Check current session for lease loss (without opening any session or moving the arm)."""
        sess = self._session
        if sess is None or self.is_latched:
            return
        if getattr(sess, "lease_lost", None) is not None or not getattr(sess, "has_lease", True):
            raw = getattr(sess, "lease_lost", None)
            detail = str((raw or {}).get("reason") if isinstance(raw, Mapping) else (raw or "control lease lost"))
            self._latch_lost(detail)

    def check_session_observation(self, timeout_s: float | None = None) -> ArmStatus:
        """Wait for a fresh observation on the active session and enforce lease + safety latches."""
        self._raise_if_latched()
        self.sync_session_latch()
        self._raise_if_latched()
        sess = self._session
        if sess is None:
            raise ControlLost("no active ownership session")
        wait_s = min(self.connect_timeout, 2.0) if timeout_s is None else float(timeout_s)
        try:
            obs = sess.wait_for_observation(wait_s)
        except BaseException as exc:
            self.sync_session_latch()
            if _is_lease_exception(exc) or self.state == OwnershipState.LOST:
                self._latch_lost(str(exc))
                raise ControlLost(str(exc)) from exc
            self._probe_client_fault_no_lease()
            self._raise_if_latched()
            raise
        faulted, f_reason, f_detail = _is_obs_faulted(obs)
        if faulted:
            self._latch_fault(str(f_reason), str(f_detail))
            raise ArmFaulted(str(f_reason), str(f_detail))
        self.sync_session_latch()
        self._raise_if_latched()
        return obs

    def prepare_scan_pose(self) -> dict[str, Any]:
        """Acquire session, arm if needed, move to ``scan_pose`` at capped speed, and keep session owned."""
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
                            "not_armed",
                            f"torque on timed out (state {obs.safety_state})",
                            scan_check=fail_check,
                        )
                    obs = self.check_session_observation(self.connect_timeout)

            res = sess.move_to_pose(
                self.scan_pose,
                speed_scale=self.speed_scale,
                include_gripper=True,
                timeout=self.scan_move_timeout_s,
            )
            obs = self.check_session_observation(self.connect_timeout)
            if not res.ok:
                act = getattr(res, "action", None)
                code = str(getattr(act, "code", "") or "").upper()
                if code in _LEASE_ERROR_CODES:
                    detail = str(getattr(act, "message", None) or code)
                    self._latch_lost(detail)
                    raise ControlLost(detail)
                detail = str((act.message or act.code or act.state) if act else "move_to_pose failed")
                raise ScanPoseError("scan_pose_failed", detail, scan_check=fail_check)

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
            self.sync_session_latch()
            if not self.is_latched:
                try:
                    sess.stop()
                except Exception:
                    self.sync_session_latch()
            raise
        except RebotError as exc:
            self.sync_session_latch()
            if _is_lease_exception(exc) or self.state == OwnershipState.LOST:
                self._latch_lost(str(exc))
                raise ControlLost(str(exc)) from exc
            self._probe_client_fault_no_lease()
            self._raise_if_latched()
            raise ScanPoseError("scan_pose_failed", str(exc), scan_check=fail_check) from exc

    def _inspect_runner_result_latches(self, run_res: RunResult) -> None:
        if run_res.reason == "lease_lost":
            self._latch_lost(run_res.detail or "policy runner lost control lease")
            return
        if run_res.reason in SAFETY_FAULT_REASONS:
            self._latch_fault(run_res.reason, run_res.detail)
            return
        pd = str(getattr(run_res, "park_detail", "") or "")
        pd_low = pd.lower()
        if "lease" in pd_low:
            self._latch_lost(f"late lease loss after policy run: {pd}")
            return
        if "collision" in pd_low:
            self._latch_fault("collision_hold", pd)
            return
        if "estop" in pd_low or "e-stop" in pd_low:
            self._latch_fault("estop", pd)
            return
        if "fault" in pd_low:
            self._latch_fault("fault", pd)

    def run_policy(self, policy_obj: Policy, runner_kwargs: Mapping[str, Any]) -> RunResult:
        """Hand off ownership to ``PolicyRunner(..., park=False)``, then inspect result for latches."""
        self._raise_if_latched()
        self.sync_session_latch()
        self._raise_if_latched()
        # Release our setup session cleanly right before PolicyRunner acquires its own lease.
        self._close_session_local()
        self._raise_if_latched()

        runner = self._runner_factory(
            self.client,
            policy_obj,
            client_id=self._next_client_id("policy"),
            **dict(runner_kwargs),
        )
        try:
            run_res = runner.run()
        except KeyboardInterrupt:
            self._probe_client_fault_no_lease()
            raise
        except BaseException as exc:
            if _is_lease_exception(exc):
                self._latch_lost(str(exc))
                raise ControlLost(str(exc)) from exc
            self._probe_client_fault_no_lease()
            self._raise_if_latched()
            raise

        self._inspect_runner_result_latches(run_res)
        self._raise_if_latched()
        if not run_res.ok:
            self._probe_client_fault_no_lease()
            self._raise_if_latched()
        return run_res

    def acquire_hold(self) -> ArmStatus:
        """Open the post-policy hold session (active heartbeats) and return the held observation."""
        self._raise_if_latched()
        # Read-only check first so another lease holder or fault latches before any acquire_lease.
        self.read_safety_observation()
        self._open_session("hold")
        return self.check_session_observation(self.connect_timeout)

    def finish(self, reason: str, *, park: bool = True) -> FinishOutcome:
        """Single cleanup path for normal end-of-trial, early stop, rubric timeout, and interrupts.

        * If terminally latched (``LOST`` / ``FAULTED``): never touch the arm; close local session only.
        * If ``OWNED`` with an active session (or clean post-policy handoff) and ``park=True``:
          recheck safety & lease, move to ``scan_pose`` at capped ``speed_scale``, then ``unload()``.
        * Never reacquires after ``LOST`` / ``FAULTED`` and never calls fault clear.
        """
        self.sync_session_latch()
        if self.is_latched:
            self._close_session_local()
            return FinishOutcome(
                requested=False,
                parked=False,
                detail=f"not parked: {self.latch_reason}",
                terminal_reason=self.latch_reason,
                terminal_detail=self.latch_detail,
                safety_fault=(self.state == OwnershipState.FAULTED),
            )

        if self.state != OwnershipState.OWNED:
            self._close_session_local()
            return FinishOutcome(requested=False, parked=False, detail="not owned")

        # If no active session (e.g. PolicyRunner stopped cleanly or via non-latch error/interrupt),
        # check read-only safety/lease before deciding; never reacquire if latched or another holder exists.
        if self._session is None:
            try:
                obs_http = self.read_safety_observation()
            except (ControlLost, ArmFaulted) as exc:
                return FinishOutcome(
                    requested=False,
                    parked=False,
                    detail=f"not parked: {exc.reason}",
                    terminal_reason=exc.reason,
                    terminal_detail=exc.detail,
                    safety_fault=exc.safety_fault,
                )
            except RebotError as exc:
                self.state = OwnershipState.RELEASED
                return FinishOutcome(
                    requested=park,
                    parked=False,
                    detail=f"observation unavailable: {exc}",
                    terminal_reason="park_failed" if park else None,
                    terminal_detail=str(exc) if park else None,
                )
            if not park:
                self.state = OwnershipState.RELEASED
                return FinishOutcome(requested=False, parked=False, detail="holding (--no-park)")
            if not obs_http.is_torqued:
                self.state = OwnershipState.RELEASED
                return FinishOutcome(requested=True, parked=True, detail="already torque off")
            try:
                self._open_session("finish")
            except ControlLost as exc:
                return FinishOutcome(
                    requested=False,
                    parked=False,
                    detail=f"not parked: {exc.reason}",
                    terminal_reason="lease_lost",
                    terminal_detail=exc.detail,
                )
            except RebotError as exc:
                self._probe_client_fault_no_lease()
                if self.is_latched:
                    return FinishOutcome(
                        requested=False,
                        parked=False,
                        detail=f"not parked: {self.latch_reason}",
                        terminal_reason=self.latch_reason,
                        terminal_detail=self.latch_detail,
                        safety_fault=(self.state == OwnershipState.FAULTED),
                    )
                self.state = OwnershipState.RELEASED
                return FinishOutcome(
                    requested=True,
                    parked=False,
                    detail=f"park failed: {exc}",
                    terminal_reason="park_failed",
                    terminal_detail=str(exc),
                )

        sess = self._session
        try:
            obs = self.check_session_observation(min(self.connect_timeout, 2.0))
            if not park:
                return FinishOutcome(requested=False, parked=False, detail="holding (--no-park)")
            if not obs.is_torqued:
                if not obs.is_operational:
                    detail = f"unexpected state {obs.safety_state} with torque off"
                    return FinishOutcome(
                        requested=True, parked=False, detail=detail,
                        terminal_reason="park_failed", terminal_detail=detail,
                    )
                return FinishOutcome(requested=True, parked=True, detail="already torque off")
            if not obs.is_operational:
                detail = f"not parked: state {obs.safety_state}"
                return FinishOutcome(
                    requested=True, parked=False, detail=detail,
                    terminal_reason="park_failed", terminal_detail=detail,
                )

            # Stop any residual motion on interrupt, then return to scan_pose at capped speed before park.
            if reason == "interrupted":
                try:
                    sess.stop()
                except RebotError:
                    self.sync_session_latch()
                    self._raise_if_latched()

            move_res = sess.move_to_pose(
                self.scan_pose,
                speed_scale=self.speed_scale,
                include_gripper=True,
                timeout=self.scan_move_timeout_s,
            )
            self.check_session_observation(min(self.connect_timeout, 2.0))
            if not move_res.ok:
                act = getattr(move_res, "action", None)
                code = str(getattr(act, "code", "") or "").upper()
                if code in _LEASE_ERROR_CODES:
                    detail = str(getattr(act, "message", None) or code)
                    self._latch_lost(detail)
                    raise ControlLost(detail)
                detail = str((act.message or act.code or act.state) if act else "return to scan_pose failed")
                return FinishOutcome(
                    requested=True, parked=False, detail=f"park failed: {detail}",
                    terminal_reason="park_failed", terminal_detail=detail,
                )

            unload_res = sess.unload(wait=True, timeout=self.park_timeout_s)
            after_obs = self.check_session_observation(min(self.connect_timeout, 2.0))
            if (unload_res is not None and hasattr(unload_res, "ok") and not unload_res.ok) or after_obs.is_torqued:
                detail = "unload completed without releasing torque"
                act = getattr(unload_res, "action", None)
                if act is not None:
                    detail = str(act.message or act.code or act.state or detail)
                return FinishOutcome(
                    requested=True, parked=False, detail=detail,
                    terminal_reason="park_failed", terminal_detail=detail,
                )
            return FinishOutcome(requested=True, parked=True, detail="parked")
        except (ControlLost, ArmFaulted) as exc:
            return FinishOutcome(
                requested=False,
                parked=False,
                detail=f"not parked: {exc.reason}",
                terminal_reason=exc.reason,
                terminal_detail=exc.detail,
                safety_fault=exc.safety_fault,
            )
        except RebotError as exc:
            self.sync_session_latch()
            if _is_lease_exception(exc) or self.state == OwnershipState.LOST:
                self._latch_lost(str(exc))
                return FinishOutcome(
                    requested=False, parked=False, detail="not parked: lease_lost",
                    terminal_reason="lease_lost", terminal_detail=str(exc),
                )
            self._probe_client_fault_no_lease()
            if self.is_latched:
                return FinishOutcome(
                    requested=False, parked=False, detail=f"not parked: {self.latch_reason}",
                    terminal_reason=self.latch_reason, terminal_detail=self.latch_detail,
                    safety_fault=(self.state == OwnershipState.FAULTED),
                )
            return FinishOutcome(
                requested=True, parked=False, detail=f"park failed: {exc}",
                terminal_reason="park_failed", terminal_detail=str(exc),
            )
        finally:
            self._close_session_local()
            if not self.is_latched:
                self.state = OwnershipState.RELEASED
