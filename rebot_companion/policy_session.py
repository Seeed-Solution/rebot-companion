"""Live ArmSession lifecycle management for :class:`rebot_companion.policy_runner.PolicyRunner`.

Encapsulates opening/closing an owned standalone session, verifying torque
readiness before streaming, joining the servo sender with REST E-stop
escalation on a stuck send, and stopping/parking at teardown.
"""

from __future__ import annotations

import logging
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
    try:
        client.e_stop()
        return False, "not parked: the servo sender did not stop; e-stop sent"
    except Exception as exc:
        return False, f"not parked: the servo sender did not stop; e-stop failed: {exc}"


def finish_standalone_session(session: ArmSession, *, park: bool) -> StopOutcome:
    """Stop the active servo stream and optionally unload/park a standalone session."""
    try:
        # a fresh observation: after an interrupt during torque-on the latest one predates the ack
        obs = session.wait_for_observation(1.0)
    except RebotError as exc:
        return StopOutcome(parked=False, park_detail=f"not parked: {exc}")
    if obs is None or session.lease_lost is not None or not session.has_lease:
        return StopOutcome(parked=False, park_detail="not parked: the control lease is gone")
    if obs.is_stopped:
        return StopOutcome(
            parked=False,
            park_detail=f"not parked: arm in {obs.safety_state}; clear it in the cockpit",
        )
    if obs.collision and obs.collision.get("active"):
        return StopOutcome(parked=False, park_detail="not parked: collision hold")
    stop_acked = False
    try:
        if obs.is_operational:
            session.stop()
            stop_acked = True
        if not park:
            return StopOutcome(parked=False, park_detail="holding (--no-park)", stop_acked=stop_acked)
        if not obs.is_torqued:
            return StopOutcome(parked=False, park_detail="not parked: torque is off", stop_acked=stop_acked)
        session.unload(wait=True, timeout=30.0)
        return StopOutcome(parked=True, park_detail="parked", stop_acked=stop_acked)
    except RebotError as exc:
        return StopOutcome(parked=False, park_detail=f"park failed: {exc}", stop_acked=stop_acked)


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
        return join_sender_or_estop(sender, sender_join_s=self.sender_join_s, client=self.client)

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


__all__ = [
    "StandalonePolicySession",
    "StopOutcome",
    "finish_standalone_session",
    "join_sender_or_estop",
]
