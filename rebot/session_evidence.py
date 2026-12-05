"""Sticky first-event control evidence store for :class:`rebot.client.ArmSession`.

Standard library only, Python >= 3.8 syntax. Captures the first occurrence of
each control/safety failure kind for the lifetime of an ``ArmSession`` so that
later healthy telemetry, consumed servo rejections, or internal state resets do
not hide an earlier loss, fault, E-stop, collision, rejection, or unconfirmed stop.
"""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

EVIDENCE_LEASE_LOST = "lease_lost"
EVIDENCE_DISCONNECT = "disconnect"
EVIDENCE_ESTOP = "estop"
EVIDENCE_FAULT = "fault"
EVIDENCE_COLLISION = "collision"
EVIDENCE_SERVO_REJECT = "servo_reject"
EVIDENCE_UNCONFIRMED_STOP = "unconfirmed_stop"

EVIDENCE_KINDS = (
    EVIDENCE_LEASE_LOST,
    EVIDENCE_DISCONNECT,
    EVIDENCE_ESTOP,
    EVIDENCE_FAULT,
    EVIDENCE_COLLISION,
    EVIDENCE_SERVO_REJECT,
    EVIDENCE_UNCONFIRMED_STOP,
)


def _copy_dict(value: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    return copy.deepcopy(dict(value))


def _obs_payload(obs: Any) -> Dict[str, Any]:
    """Copy triggering observation fields into a plain, mutation-isolated dict."""
    positions = getattr(obs, "positions", None)
    return {
        "timestamp": getattr(obs, "timestamp", None),
        "safety_state": getattr(obs, "safety_state", None),
        "epoch_id": getattr(obs, "epoch_id", None),
        "is_torqued": getattr(obs, "is_torqued", None),
        "fault_reason": getattr(obs, "fault_reason", None),
        "fault_code": getattr(obs, "fault_code", None),
        "fault": _copy_dict(getattr(obs, "fault", None))
        if isinstance(getattr(obs, "fault", None), dict)
        else None,
        "collision": _copy_dict(getattr(obs, "collision", None))
        if isinstance(getattr(obs, "collision", None), dict)
        else None,
        "positions": list(positions) if isinstance(positions, (list, tuple)) else None,
    }


def _opt_int(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


@dataclass(frozen=True)
class EvidenceEvent:
    """Immutable record of the first control/safety event of a given ``kind``."""

    kind: str
    source: str
    monotonic_s: float
    generation: Optional[int] = None
    epoch_id: Optional[int] = None
    code: Optional[str] = None
    detail: str = ""
    payload: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "source": self.source,
            "monotonic_s": self.monotonic_s,
            "generation": self.generation,
            "epoch_id": self.epoch_id,
            "code": self.code,
            "detail": self.detail,
            "payload": _copy_dict(self.payload),
        }


@dataclass(frozen=True)
class SessionControlSnapshot:
    """Immutable point-in-time view of an ``ArmSession`` control state and sticky evidence."""

    has_lease: bool
    generation: Optional[int]
    epoch_id: Optional[int]
    initial_epoch_id: Optional[int]
    baseline_epoch_id: Optional[int]
    epoch_changed: bool
    closed_reason: Optional[str]
    intentional_close: bool
    lease_lost: Optional[Dict[str, Any]]
    pending_servo_error: Optional[Dict[str, Any]]
    safety_state: Optional[str]
    is_torqued: Optional[bool]
    events: Tuple[EvidenceEvent, ...]

    def first_of(self, kind: str) -> Optional[EvidenceEvent]:
        for event in self.events:
            if event.kind == kind:
                return event
        return None

    def has_event(self, *kinds: str) -> bool:
        wanted = set(kinds)
        return any(event.kind in wanted for event in self.events)

    @property
    def has_loss(self) -> bool:
        return (
            self.has_event(EVIDENCE_LEASE_LOST, EVIDENCE_DISCONNECT)
            or self.lease_lost is not None
            or (self.closed_reason is not None and not self.intentional_close)
        )

    @property
    def has_fault(self) -> bool:
        return (
            self.has_event(EVIDENCE_ESTOP, EVIDENCE_FAULT, EVIDENCE_COLLISION)
            or self.epoch_changed
        )

    @property
    def has_servo_reject(self) -> bool:
        return self.has_event(EVIDENCE_SERVO_REJECT) or self.pending_servo_error is not None

    @property
    def has_unconfirmed_stop(self) -> bool:
        return self.has_event(EVIDENCE_UNCONFIRMED_STOP)

    @property
    def has_failure_evidence(self) -> bool:
        return (
            self.has_loss
            or self.has_fault
            or self.has_servo_reject
            or self.has_unconfirmed_stop
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_lease": self.has_lease,
            "generation": self.generation,
            "epoch_id": self.epoch_id,
            "initial_epoch_id": self.initial_epoch_id,
            "baseline_epoch_id": self.baseline_epoch_id,
            "epoch_changed": self.epoch_changed,
            "closed_reason": self.closed_reason,
            "intentional_close": self.intentional_close,
            "lease_lost": _copy_dict(self.lease_lost),
            "pending_servo_error": _copy_dict(self.pending_servo_error),
            "safety_state": self.safety_state,
            "is_torqued": self.is_torqued,
            "events": [ev.to_dict() for ev in self.events],
        }


class SessionEvidenceStore:
    """Thread-safe sticky first-event store owned by one :class:`rebot.client.ArmSession`.

    Survives internal ``_lease_lost`` / ``_servo_error`` resets in ``open()`` and
    ``lease_granted`` so late or transient evidence cannot be silently erased.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._events: Dict[str, EvidenceEvent] = {}
        self._initial_epoch: Optional[int] = None
        self._latest_epoch: Optional[int] = None
        self._intentional_close = False

    def _record_first(
        self,
        kind: str,
        source: str,
        *,
        now: Optional[float] = None,
        generation: Optional[int] = None,
        epoch_id: Optional[int] = None,
        code: Optional[str] = None,
        detail: str = "",
        payload: Optional[Dict[str, Any]] = None,
    ) -> bool:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if kind in self._events:
                return False
            self._events[kind] = EvidenceEvent(
                kind=kind,
                source=source,
                monotonic_s=ts,
                generation=_opt_int(generation),
                epoch_id=_opt_int(epoch_id),
                code=str(code) if code is not None and str(code) else None,
                detail=str(detail) if detail else "",
                payload=_copy_dict(payload),
            )
            return True

    def observe_epoch(self, epoch_id: Any) -> None:
        ep = _opt_int(epoch_id)
        if ep is None:
            return
        with self._lock:
            if self._initial_epoch is None:
                self._initial_epoch = ep
            if self._latest_epoch is None or ep > self._latest_epoch:
                self._latest_epoch = ep

    def observe_status(
        self,
        obs: Any,
        *,
        generation: Optional[int] = None,
        now: Optional[float] = None,
        source: str = "ws.observation",
    ) -> None:
        if obs is None:
            return
        ep = _opt_int(getattr(obs, "epoch_id", None))
        self.observe_epoch(ep)
        payload: Optional[Dict[str, Any]] = None
        if getattr(obs, "e_stopped", False):
            payload = _obs_payload(obs)
            code = getattr(obs, "fault_code", None) or "ESTOP"
            fault = getattr(obs, "fault", None)
            detail = (
                str(fault.get("message"))
                if isinstance(fault, dict) and fault.get("message")
                else "EStop"
            )
            self._record_first(
                EVIDENCE_ESTOP,
                source,
                now=now,
                generation=generation,
                epoch_id=ep,
                code=code,
                detail=detail,
                payload=payload,
            )
        elif getattr(obs, "faulted", False):
            payload = _obs_payload(obs)
            code = (
                getattr(obs, "fault_code", None)
                or getattr(obs, "fault_reason", None)
                or "FAULT"
            )
            fault = getattr(obs, "fault", None)
            detail = (
                str(fault.get("message"))
                if isinstance(fault, dict) and fault.get("message")
                else str(getattr(obs, "fault_reason", None) or code)
            )
            self._record_first(
                EVIDENCE_FAULT,
                source,
                now=now,
                generation=generation,
                epoch_id=ep,
                code=code,
                detail=detail,
                payload=payload,
            )
        collision = getattr(obs, "collision", None)
        if isinstance(collision, dict) and collision.get("active"):
            if payload is None:
                payload = _obs_payload(obs)
            joint = collision.get("joint")
            detail = f"collision hold on joint {joint}" if joint is not None else "collision hold"
            self._record_first(
                EVIDENCE_COLLISION,
                source,
                now=now,
                generation=generation,
                epoch_id=ep,
                code="COLLISION",
                detail=detail,
                payload=payload,
            )

    def record_lease_lost(
        self,
        msg: Dict[str, Any],
        *,
        generation: Optional[int] = None,
        epoch_id: Optional[int] = None,
        now: Optional[float] = None,
        source: str = "ws.lease_lost",
    ) -> bool:
        raw = dict(msg) if isinstance(msg, dict) else {"message": str(msg)}
        gen = _opt_int(raw.get("generation"))
        if gen is None:
            gen = _opt_int(generation)
        ep = _opt_int(raw.get("epoch_id"))
        if ep is None:
            ep = _opt_int(epoch_id)
        self.observe_epoch(ep)
        code = str(raw.get("code") or "LEASE_LOST")
        detail = str(raw.get("reason") or raw.get("message") or code)
        return self._record_first(
            EVIDENCE_LEASE_LOST,
            source,
            now=now,
            generation=gen,
            epoch_id=ep,
            code=code,
            detail=detail,
            payload=raw,
        )

    def record_servo_reject(
        self,
        msg: Dict[str, Any],
        *,
        generation: Optional[int] = None,
        epoch_id: Optional[int] = None,
        now: Optional[float] = None,
        source: str = "ws.servo_reject",
    ) -> bool:
        raw = dict(msg) if isinstance(msg, dict) else {"message": str(msg)}
        ep = _opt_int(raw.get("epoch_id"))
        if ep is None:
            ep = _opt_int(epoch_id)
        self.observe_epoch(ep)
        code = str(raw.get("code") or raw.get("error") or raw.get("reason") or "SERVO_REJECTED")
        detail = str(raw.get("message") or raw.get("reason") or code)
        return self._record_first(
            EVIDENCE_SERVO_REJECT,
            source,
            now=now,
            generation=generation,
            epoch_id=ep,
            code=code,
            detail=detail,
            payload=raw,
        )

    def record_closed(
        self,
        reason: str,
        *,
        generation: Optional[int] = None,
        epoch_id: Optional[int] = None,
        expected: bool = False,
        now: Optional[float] = None,
        source: str = "ws.reader",
    ) -> bool:
        with self._lock:
            if expected or self._intentional_close:
                return False
        return self._record_first(
            EVIDENCE_DISCONNECT,
            source,
            now=now,
            generation=generation,
            epoch_id=epoch_id,
            code="CONNECTION",
            detail=reason,
            payload={"closed_reason": reason},
        )

    def record_restart(
        self,
        previous_boot_id: Optional[str],
        boot_id: str,
        *,
        generation: Optional[int] = None,
        epoch_id: Optional[int] = None,
        now: Optional[float] = None,
        source: str = "ws.boot_id",
    ) -> bool:
        return self._record_first(
            EVIDENCE_DISCONNECT,
            source,
            now=now,
            generation=generation,
            epoch_id=epoch_id,
            code="ARMD_RESTARTED",
            detail=f"armd restarted ({previous_boot_id} -> {boot_id})",
            payload={"previous_boot_id": previous_boot_id, "boot_id": boot_id},
        )

    def record_unconfirmed_stop(
        self,
        exc_or_detail: Any,
        *,
        generation: Optional[int] = None,
        epoch_id: Optional[int] = None,
        now: Optional[float] = None,
        source: str = "ws.stop",
        payload: Optional[Dict[str, Any]] = None,
    ) -> bool:
        merged: Dict[str, Any] = _copy_dict(payload) or {}
        if isinstance(exc_or_detail, BaseException):
            code = getattr(exc_or_detail, "code", None) or type(exc_or_detail).__name__
            detail = str(exc_or_detail)
            merged.setdefault("error_type", type(exc_or_detail).__name__)
            merged.setdefault("code", str(code))
            merged.setdefault("message", detail)
            raw = getattr(exc_or_detail, "raw", None)
            if isinstance(raw, dict):
                merged.setdefault("raw", _copy_dict(raw))
        else:
            code = "UNCONFIRMED_STOP"
            detail = str(exc_or_detail)
            merged.setdefault("message", detail)
        return self._record_first(
            EVIDENCE_UNCONFIRMED_STOP,
            source,
            now=now,
            generation=generation,
            epoch_id=epoch_id,
            code=str(code),
            detail=detail,
            payload=merged,
        )

    def mark_intentional_close(self, *, already_closed: bool = False) -> None:
        with self._lock:
            if not already_closed and EVIDENCE_DISCONNECT not in self._events:
                self._intentional_close = True

    def mark_reopened(self) -> None:
        """Clear only the intentional-close flag on reopen; sticky events survive."""
        with self._lock:
            self._intentional_close = False

    def snapshot_session(
        self,
        session: Any,
        *,
        baseline_epoch: Optional[int] = None,
    ) -> SessionControlSnapshot:
        """Build a snapshot from an ``ArmSession`` (caller holds ``session._state``)."""
        return self.snapshot(
            generation=getattr(session, "_generation", None),
            epoch_id=getattr(session, "_epoch", None),
            lease_lost=getattr(session, "_lease_lost", None),
            servo_error=getattr(session, "_servo_error", None),
            closed_reason=getattr(session, "_closed_reason", None),
            obs=getattr(session, "_obs", None),
            baseline_epoch=baseline_epoch,
        )

    def snapshot(
        self,
        *,
        generation: Optional[int],
        epoch_id: Optional[int],
        lease_lost: Optional[Dict[str, Any]],
        servo_error: Optional[Dict[str, Any]],
        closed_reason: Optional[str],
        obs: Any,
        baseline_epoch: Optional[int] = None,
    ) -> SessionControlSnapshot:
        with self._lock:
            cur_epoch = _opt_int(epoch_id)
            if cur_epoch is None:
                cur_epoch = self._latest_epoch
            base = _opt_int(baseline_epoch)
            ref_epoch = base if base is not None else self._initial_epoch
            epoch_changed = (
                ref_epoch is not None
                and cur_epoch is not None
                and cur_epoch != ref_epoch
            )
            copied_events = tuple(
                EvidenceEvent(
                    kind=ev.kind,
                    source=ev.source,
                    monotonic_s=ev.monotonic_s,
                    generation=ev.generation,
                    epoch_id=ev.epoch_id,
                    code=ev.code,
                    detail=ev.detail,
                    payload=_copy_dict(ev.payload),
                )
                for ev in self._events.values()
            )
            intentional = self._intentional_close
            initial_epoch = self._initial_epoch

        has_lease = (
            generation is not None
            and lease_lost is None
            and closed_reason is None
        )
        return SessionControlSnapshot(
            has_lease=has_lease,
            generation=_opt_int(generation),
            epoch_id=cur_epoch,
            initial_epoch_id=initial_epoch,
            baseline_epoch_id=base,
            epoch_changed=epoch_changed,
            closed_reason=closed_reason,
            intentional_close=intentional,
            lease_lost=_copy_dict(lease_lost),
            pending_servo_error=_copy_dict(servo_error),
            safety_state=getattr(obs, "safety_state", None) if obs is not None else None,
            is_torqued=getattr(obs, "is_torqued", None) if obs is not None else None,
            events=copied_events,
        )


def dispatch_session_message(session: Any, msg: Dict[str, Any], status_cls: Any) -> None:
    """Handle one inbound armd WebSocket JSON message for an ``ArmSession``.

    Captures sticky first-event evidence under ``session._state`` before
    telemetry replacement or reply delivery while preserving all SDK state
    transitions and pending-request wakeups.
    """
    kind = msg.get("type")
    with session._state:
        if kind is None:
            if "positions" in msg and "safety_state" in msg:
                session._obs = status_cls.from_dict(msg)
                session._obs_rx = time.monotonic()
                session._advance_epoch(session._obs.epoch_id)
                session._evidence.observe_status(
                    session._obs, generation=session._generation, now=session._obs_rx
                )
                session._frames += 1
                session._state.notify_all()
            return
        if isinstance(msg.get("epoch_id"), int):
            # armd acks persisted commands (poses, keep-out, collision, grasp setup) after the
            # disk write, so an ack can carry an epoch older than telemetry already received.
            session._advance_epoch(msg["epoch_id"])
            session._evidence.observe_epoch(msg["epoch_id"])
        pending: Any = None
        if kind in ("command_ack", "command_reject"):
            pending = session._pending.pop(("command", msg.get("request_id")), None)
            if kind == "command_reject" and msg.get("code") == "LEASE_LOST":
                req_gen = pending.generation if pending is not None else None
                if req_gen is None:
                    req_gen = session._generation
                session._evidence.record_lease_lost(
                    msg, generation=req_gen, epoch_id=session._epoch, source="ws.command_reject"
                )
                session._lease_lost = session._lease_lost or msg
                if req_gen is None or session._generation == req_gen:
                    session._generation = None
        elif kind in ("lease_granted", "lease_rejected"):
            pending = session._pending.pop(("lease", msg.get("seq")), None)
            gen = msg.get("generation")
            if (
                kind == "lease_granted"
                and pending is not None
                and isinstance(gen, int)
                and gen >= session._last_generation
            ):
                # Install the generation here, under _state, before the acquire caller wakes:
                # a lease_lost for this generation can arrive right after the grant, and the
                # reader must already hold it to apply the loss.
                session._generation = session._last_generation = gen
                session._lease_lost = None
                session._servo_seq = 0
        elif kind == "lease_released":
            pending = session._pending.pop(("lease_released", 0), None)
        elif kind == "auth_ack":
            pending = session._pending.pop(("auth", msg.get("seq")), None)
        elif kind == "lease_lost":
            gen = msg.get("generation")
            if session._generation is not None and (gen is None or gen == session._generation):
                session._evidence.record_lease_lost(
                    msg, generation=session._generation, epoch_id=session._epoch
                )
                session._lease_lost = msg
                session._generation = None
                for key in [k for k in session._pending if k[0] == "command"]:
                    p = session._pending.pop(key)
                    p.reply = {"type": "command_reject", "code": "LEASE_LOST", "message": "lease lost", **msg}
                    p.event.set()
        elif kind == "servo_reject":
            session._servo_error = msg
            session._evidence.record_servo_reject(
                msg, generation=session._generation, epoch_id=session._epoch
            )
        session._state.notify_all()
    if pending is not None:
        pending.reply = msg
        pending.event.set()


def record_session_closed(session: Any, reason: str) -> None:
    """Record reader-exit closed reason and unexpected disconnect under ``session._state``."""
    session._evidence.record_closed(
        reason,
        generation=session._generation,
        epoch_id=session._epoch,
        expected=session._stop.is_set(),
    )


def record_command_lease_lost(session: Any, reply: Dict[str, Any], generation: int) -> None:
    """Record a caller-observed ``LEASE_LOST`` command rejection (idempotent if reader recorded it)."""
    with session._state:
        session._evidence.record_lease_lost(
            reply, generation=generation, epoch_id=session._epoch, source="ws.command_reject"
        )
        session._lease_lost = session._lease_lost or reply
        session._generation = None


__all__ = [
    "EVIDENCE_COLLISION",
    "EVIDENCE_DISCONNECT",
    "EVIDENCE_ESTOP",
    "EVIDENCE_FAULT",
    "EVIDENCE_KINDS",
    "EVIDENCE_LEASE_LOST",
    "EVIDENCE_SERVO_REJECT",
    "EVIDENCE_UNCONFIRMED_STOP",
    "EvidenceEvent",
    "SessionControlSnapshot",
    "SessionEvidenceStore",
    "dispatch_session_message",
    "record_command_lease_lost",
    "record_session_closed",
]
