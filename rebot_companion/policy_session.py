"""Live ArmSession lifecycle management for :class:`rebot_companion.policy_runner.PolicyRunner`.

Provides both standalone lifecycle management (opens, arms, stops/parks, and
closes its own ``ArmSession``) and borrowed-session lifecycle management
(borrows an owner-held ``ArmSession`` without ever opening, enabling torque,
unloading, or closing it).
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rebot.client import ArmdClient, ArmSession, ArmStatus, ObservationSchema
from rebot.errors import RebotError
from rebot.session_evidence import SessionControlSnapshot

from .release_gate import RunnerError

log = logging.getLogger("rebot_companion.policy_runner")

MAX_BORROWED_SEND_TIMEOUT_S = 1.0
MIN_BORROWED_OBS_HZ = 50


@dataclass(frozen=True)
class StopOutcome:
    """Result of ending a policy stream on a session."""

    parked: bool = False
    park_detail: str = ""
    stop_acked: bool = False
    servo_error: dict[str, Any] | None = None
    snapshot: SessionControlSnapshot | None = None


def join_sender_or_estop(
    sender: threading.Thread | None,
    *,
    sender_join_s: float,
    client: Any,
    session: ArmSession | None = None,
) -> tuple[bool, str]:
    """Wait for ``sender`` to exit; escalate to lease-free REST E-stop if stuck.

    Returns ``(sender_done, park_detail)``. ``park_detail`` is empty when the
    sender exited cleanly within ``sender_join_s``.
    """
    if sender is None:
        return True, ""
    sender.join(sender_join_s)
    if not sender.is_alive():
        return True, ""
    log.error("servo sender did not stop within %.1f s; sending e-stop", sender_join_s)
    evidence = getattr(session, "_evidence", None) if session is not None else None
    try:
        client.e_stop()
        detail = "not parked: the servo sender did not stop; e-stop sent"
        if evidence is not None:
            evidence.record_unconfirmed_stop(
                detail,
                generation=getattr(session, "generation", None),
                epoch_id=getattr(session, "epoch_id", None),
                source="policy_session.sender_stuck",
                payload={"rest_estop_sent": True},
            )
        return False, detail
    except Exception as exc:
        detail = f"not parked: the servo sender did not stop; e-stop failed: {exc}"
        if evidence is not None:
            evidence.record_unconfirmed_stop(
                exc,
                generation=getattr(session, "generation", None),
                epoch_id=getattr(session, "epoch_id", None),
                source="policy_session.sender_stuck",
                payload={"rest_estop_sent": False},
            )
        return False, detail


def _drain_servo_error(session: Any) -> dict[str, Any] | None:
    drain = getattr(session, "consume_servo_error", None)
    if callable(drain):
        return drain()
    return None


def _take_snapshot(session: Any, *, baseline_epoch: int | None = None) -> SessionControlSnapshot | None:
    snap_fn = getattr(session, "control_snapshot", None)
    if callable(snap_fn):
        return snap_fn(baseline_epoch=baseline_epoch)
    return None


def finish_standalone_session(session: ArmSession, *, park: bool) -> StopOutcome:
    """Stop the active servo stream and optionally unload/park a standalone session."""
    try:
        # a fresh observation: after an interrupt during torque-on the latest one predates the ack
        obs = session.wait_for_observation(1.0)
    except RebotError as exc:
        return StopOutcome(
            parked=False,
            park_detail=f"not parked: {exc}",
            servo_error=_drain_servo_error(session),
            snapshot=_take_snapshot(session),
        )
    if obs is None or session.lease_lost is not None or not session.has_lease:
        return StopOutcome(
            parked=False,
            park_detail="not parked: the control lease is gone",
            servo_error=_drain_servo_error(session),
            snapshot=_take_snapshot(session),
        )
    if obs.is_stopped:
        return StopOutcome(
            parked=False,
            park_detail=f"not parked: arm in {obs.safety_state}; clear it in the cockpit",
            servo_error=_drain_servo_error(session),
            snapshot=_take_snapshot(session),
        )
    if obs.collision and obs.collision.get("active"):
        return StopOutcome(
            parked=False,
            park_detail="not parked: collision hold",
            servo_error=_drain_servo_error(session),
            snapshot=_take_snapshot(session),
        )
    stop_acked = False
    servo_err: dict[str, Any] | None = None
    try:
        if obs.is_operational:
            session.stop()
            stop_acked = True
        servo_err = _drain_servo_error(session)
        if not park:
            return StopOutcome(
                parked=False,
                park_detail="holding (--no-park)",
                stop_acked=stop_acked,
                servo_error=servo_err,
                snapshot=_take_snapshot(session),
            )
        if not obs.is_torqued:
            return StopOutcome(
                parked=False,
                park_detail="not parked: torque is off",
                stop_acked=stop_acked,
                servo_error=servo_err,
                snapshot=_take_snapshot(session),
            )
        session.unload(wait=True, timeout=30.0)
        return StopOutcome(
            parked=True,
            park_detail="parked",
            stop_acked=stop_acked,
            servo_error=servo_err,
            snapshot=_take_snapshot(session),
        )
    except RebotError as exc:
        if servo_err is None:
            servo_err = _drain_servo_error(session)
        return StopOutcome(
            parked=False,
            park_detail=f"park failed: {exc}",
            stop_acked=stop_acked,
            servo_error=servo_err,
            snapshot=_take_snapshot(session),
        )


class StandalonePolicySession:
    """Standalone session lifecycle: opens, arms, stops/parks, and closes its own ``ArmSession``."""

    borrowed = False

    def __init__(
        self,
        client: ArmdClient,
        *,
        client_id: str | None,
        connect_timeout: float,
        obs_hz: int,
        send_timeout_s: float,
        sender_join_s: float,
        park: bool,
        session_cls: type[ArmSession] = ArmSession,
    ) -> None:
        self.client = client
        self.client_id = client_id
        self.connect_timeout = connect_timeout
        self.obs_hz = obs_hz
        self.send_timeout_s = send_timeout_s
        self.sender_join_s = sender_join_s
        self.park = park
        self._session_cls = session_cls
        self.session: ArmSession | None = None

    def open(self, schema: ObservationSchema | None) -> ArmSession:
        session = self._session_cls(
            self.client,
            client_id=self.client_id or f"rebot-policy-{os.getpid()}",
            safe_exit="off",
            connect_timeout=self.connect_timeout,
            obs_hz=self.obs_hz,
            send_timeout=self.send_timeout_s,
        ).open()
        if session._schema is None:
            session.set_schema(schema)
        self.session = session
        return session

    def begin_stream(self, *, on_torque_send: Callable[[], None] | None = None) -> ArmStatus:
        s = self.session
        assert s is not None
        obs = s.wait_for_observation(self.connect_timeout)
        if obs.is_stopped:
            raise RunnerError(
                f"arm is in {obs.safety_state} ({obs.fault_code or obs.fault_reason}); "
                "check it and clear the fault in the cockpit"
            )
        if obs.collision and obs.collision.get("active"):
            raise RunnerError("arm is holding after a collision; wait until it resumes")
        if not obs.is_torqued or not obs.is_operational:
            if on_torque_send is not None:
                on_torque_send()  # before the call: an interrupt can arrive after armd applied it
            s.torque(True)
            deadline = time.monotonic() + self.connect_timeout
            while not (obs.is_torqued and obs.is_operational):
                if time.monotonic() > deadline:
                    raise RunnerError(f"torque on did not arm the arm (state {obs.safety_state})")
                obs = s.wait_for_observation(self.connect_timeout)
        return obs

    def join_sender(self, sender: threading.Thread | None) -> tuple[bool, str]:
        return join_sender_or_estop(
            sender, sender_join_s=self.sender_join_s, client=self.client, session=self.session
        )

    def can_reset_io(self, *, sender_done: bool, stop_reason: str) -> bool:
        s = self.session
        return (
            sender_done
            and s is not None
            and s.has_lease
            and not getattr(s, "lease_lost", None)
            and stop_reason != "lease_lost"
        )

    def end_stream(self) -> StopOutcome:
        s = self.session
        assert s is not None
        return finish_standalone_session(s, park=self.park)

    def close(self, fallback_session: ArmSession | None = None) -> None:
        s = self.session if self.session is not None else fallback_session
        if s is not None:
            try:
                s.close()
            except Exception as exc:  # pragma: no cover - defensive
                log.warning("closing the session failed: %s", exc)


class BorrowedPolicySession:
    """Borrowed session lifecycle for an owner-held ``ArmSession``.

    Never calls ``open()``, ``torque()``, ``unload()``, or ``close()`` on the
    borrowed session. Validates session parameters and arm readiness in
    ``begin_stream()``, waits for the ``motion/stop`` ACK barrier in
    ``end_stream()``, and then reads and clears ``_servo_error``.
    """

    borrowed = True

    def __init__(
        self,
        session: ArmSession,
        *,
        client: ArmdClient,
        connect_timeout: float,
        obs_hz: int,
        send_timeout_s: float,
        sender_join_s: float,
    ) -> None:
        self.session: ArmSession = session
        self.client = client
        self.connect_timeout = connect_timeout
        self.obs_hz = obs_hz
        self.send_timeout_s = send_timeout_s
        self.sender_join_s = sender_join_s
        self._baseline_epoch: int | None = None
        self._schema: ObservationSchema | None = None

    def _validate_session_params(self) -> None:
        s = self.session
        if getattr(s, "client", None) is not self.client:
            raise RunnerError("owned_session must belong to the same ArmdClient as PolicyRunner")
        if getattr(s, "_ws", None) is None or getattr(s, "closed_reason", None) is not None:
            raise RunnerError(
                f"owned_session is not open (closed_reason={getattr(s, 'closed_reason', None)!r}); "
                "owner must open the session before running PolicyRunner"
            )
        if not s.has_lease or getattr(s, "lease_lost", None) is not None or s.generation is None:
            raise RunnerError("owned_session does not hold an active control lease")

        raw_send = getattr(s, "send_timeout", None)
        if (
            isinstance(raw_send, bool)
            or not isinstance(raw_send, (int, float))
            or not math.isfinite(float(raw_send))
            or float(raw_send) <= 0.0
        ):
            raise RunnerError(f"owned_session send_timeout must be a finite positive number, got {raw_send!r}")
        send_t = float(raw_send)
        max_send = min(MAX_BORROWED_SEND_TIMEOUT_S, float(self.send_timeout_s))
        if send_t > max_send:
            raise RunnerError(
                f"owned_session send_timeout ({send_t:g} s) exceeds runner limit ({max_send:g} s); "
                "open the session with send_timeout <= 1.0 s"
            )
        if self.sender_join_s < 1.5 * send_t:
            raise RunnerError(
                f"owned_session send_timeout ({send_t:g} s) is incompatible "
                f"with sender_join_s ({self.sender_join_s:g} s)"
            )

        raw_obs_hz = getattr(s, "obs_hz", None)
        min_obs_hz = max(MIN_BORROWED_OBS_HZ, int(self.obs_hz))
        if isinstance(raw_obs_hz, bool) or not isinstance(raw_obs_hz, int) or raw_obs_hz < min_obs_hz:
            raise RunnerError(
                f"owned_session obs_hz ({raw_obs_hz!r}) must be >= {min_obs_hz}; "
                f"open the session with obs_hz >= {min_obs_hz}"
            )

        if self._schema is not None:
            existing_schema = getattr(s, "_schema", None)
            if existing_schema is not None and getattr(existing_schema, "dof", None) != self._schema.dof:
                raise RunnerError(
                    f"owned_session schema DOF ({getattr(existing_schema, 'dof', None)}) "
                    f"does not match runner schema DOF ({self._schema.dof})"
                )

    def open(self, schema: ObservationSchema | None) -> ArmSession:
        """Record runner schema without opening, mutating, or re-acquiring the owner's session."""
        self._schema = schema
        return self.session

    def begin_stream(self, *, on_torque_send: Callable[[], None] | None = None) -> ArmStatus:
        """Validate session parameters, lease, and armed safety state without enabling torque."""
        del on_torque_send  # borrowed mode never enables torque
        self._validate_session_params()
        s = self.session
        obs = s.wait_for_observation(self.connect_timeout)
        if getattr(s, "closed_reason", None) is not None or not s.has_lease or s.lease_lost is not None:
            raise RunnerError("owned_session lost control authority before stream start")
        if obs.is_stopped:
            raise RunnerError(
                f"arm is in {obs.safety_state} ({obs.fault_code or obs.fault_reason}); "
                "owner must resolve safety state before running PolicyRunner"
            )
        if obs.collision and obs.collision.get("active"):
            raise RunnerError("arm is holding after a collision; cannot begin borrowed stream")
        if not obs.is_torqued or not obs.is_operational:
            raise RunnerError(
                f"owned_session arm is not armed/torqued (state={obs.safety_state}, "
                f"is_torqued={obs.is_torqued}); owner must enable torque before running PolicyRunner"
            )
        if self._schema is not None and getattr(s, "_schema", None) is None:
            s.set_schema(self._schema)
        self._baseline_epoch = obs.epoch_id
        return obs

    def join_sender(self, sender: threading.Thread | None) -> tuple[bool, str]:
        return join_sender_or_estop(
            sender, sender_join_s=self.sender_join_s, client=self.client, session=self.session
        )

    def can_reset_io(self, *, sender_done: bool, stop_reason: str) -> bool:
        s = self.session
        return (
            sender_done
            and s.has_lease
            and getattr(s, "lease_lost", None) is None
            and getattr(s, "closed_reason", None) is None
            and stop_reason != "lease_lost"
        )

    def end_stream(self) -> StopOutcome:
        """Send ``motion/stop``, wait for its ACK barrier, then read and clear ``_servo_error``.

        Never unloads or closes the owner's session.
        """
        s = self.session
        stop_acked = False
        park_detail = "borrowed: owner holds session"
        try:
            obs = s.wait_for_observation(1.0)
        except RebotError as exc:
            obs = None
            park_detail = f"borrowed: observation unavailable on stop ({exc})"

        if obs is not None:
            if getattr(s, "closed_reason", None) is not None or s.lease_lost is not None or not s.has_lease:
                park_detail = "borrowed: control lease lost or session closed"
            elif obs.is_stopped:
                park_detail = f"borrowed: arm in {obs.safety_state}"
            elif obs.collision and obs.collision.get("active"):
                park_detail = "borrowed: collision hold"
            elif obs.is_operational:
                try:
                    s.stop()
                    stop_acked = True
                    park_detail = "borrowed: stopped (owner holds session)"
                except RebotError as exc:
                    park_detail = f"borrowed: stop failed: {exc}"
            else:
                park_detail = f"borrowed: not operational ({obs.safety_state})"

        servo_err = _drain_servo_error(s)
        snap = _take_snapshot(s, baseline_epoch=self._baseline_epoch)
        return StopOutcome(
            parked=False,
            park_detail=park_detail,
            stop_acked=stop_acked,
            servo_error=servo_err,
            snapshot=snap,
        )

    def close(self, fallback_session: ArmSession | None = None) -> None:
        """No-op: the owner retains responsibility for closing the session."""
        del fallback_session


__all__ = [
    "BorrowedPolicySession",
    "MAX_BORROWED_SEND_TIMEOUT_S",
    "MIN_BORROWED_OBS_HZ",
    "StandalonePolicySession",
    "StopOutcome",
    "finish_standalone_session",
    "join_sender_or_estop",
]
