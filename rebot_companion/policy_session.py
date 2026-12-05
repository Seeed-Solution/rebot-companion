"""Live ArmSession lifecycle management for :class:`rebot_companion.policy_runner.PolicyRunner`.

Provides both standalone lifecycle management (opens, arms, stops/parks, and
closes its own ``ArmSession``) and borrowed-session lifecycle management
(borrows an owner-held ``ArmSession`` without ever opening, enabling torque,
unloading, or closing it).
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rebot import _ws
from rebot.client import _GRIPPER_UNSET, ArmdClient, ArmSession, ArmStatus, ObservationSchema
from rebot.errors import ArmConnectionError, RebotError, ServoRejected, format_command_rejection
from rebot.session_evidence import SessionControlSnapshot

from .release_gate import RunnerError

log = logging.getLogger("rebot_companion.policy_runner")

MAX_BORROWED_SEND_TIMEOUT_S = 1.0
MIN_BORROWED_OBS_HZ = 50
SETTLED_VEL_RAD_S = 0.05
SETTLED_WAIT_S = 1.0


@dataclass(frozen=True)
class StopOutcome:
    """Result of ending a policy stream on a session."""

    parked: bool = False
    park_detail: str = ""
    stop_acked: bool = False
    confirmed: bool = True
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
    def _record_stuck_unconfirmed(detail: str, sent: bool) -> None:
        if evidence is not None:
            evidence.record_unconfirmed_stop(
                detail,
                generation=getattr(session, "generation", None),
                epoch_id=getattr(session, "epoch_id", None),
                source="policy_session.sender_stuck",
                payload={"rest_estop_sent": sent},
            )

    try:
        client.e_stop()
        detail = "not parked: the servo sender did not stop; e-stop sent"
        _record_stuck_unconfirmed(detail, True)
        return False, detail
    except Exception as exc:
        detail = f"not parked: the servo sender did not stop; e-stop failed: {exc}"
        _record_stuck_unconfirmed(detail, False)
        return False, detail


def _drain_servo_error(session: Any) -> dict[str, Any] | None:
    drain = getattr(session, "consume_servo_error", None)
    return drain() if callable(drain) else None


def _take_snapshot(session: Any, *, baseline_epoch: int | None = None) -> SessionControlSnapshot | None:
    snap_fn = getattr(session, "control_snapshot", None)
    return snap_fn(baseline_epoch=baseline_epoch) if callable(snap_fn) else None


def _record_unconfirmed(
    session: Any,
    detail: str,
    *,
    source: str,
    payload: dict[str, Any] | None = None,
) -> None:
    evidence = getattr(session, "_evidence", None)
    if evidence is not None:
        evidence.record_unconfirmed_stop(
            detail,
            generation=getattr(session, "generation", None),
            epoch_id=getattr(session, "epoch_id", None),
            source=source,
            payload=payload,
        )


def _is_finite_real(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _is_settled_armed(obs: ArmStatus, *, expected_dof: int | None = None) -> tuple[bool, str]:
    if obs.safety_state != "Armed" or not obs.is_torqued:
        return False, f"state={obs.safety_state}, is_torqued={obs.is_torqued}"
    if obs.collision and obs.collision.get("active"):
        return False, "collision hold active"
    if obs.action is not None and obs.action.state == "running":
        return False, "action still running"
    if getattr(obs, "feedback_valid", None) is not True:
        return False, f"feedback_valid={getattr(obs, 'feedback_valid', None)!r}"
    pos = getattr(obs, "positions", None)
    if not isinstance(pos, (list, tuple)) or not pos:
        return False, "positions missing"
    if expected_dof is not None and len(pos) != expected_dof:
        return False, f"positions length {len(pos)} != expected DOF {expected_dof}"
    if any(not _is_finite_real(p) for p in pos):
        return False, "non-finite position feedback"
    vel = getattr(obs, "velocities", None)
    if not isinstance(vel, (list, tuple)) or not vel:
        return False, "velocity feedback missing"
    if len(vel) != len(pos):
        return False, f"velocity feedback truncated ({len(vel)} != {len(pos)})"
    if any(not _is_finite_real(v) for v in vel):
        return False, "non-finite velocity feedback"
    if any(abs(float(v)) > SETTLED_VEL_RAD_S for v in vel):
        return False, "joint velocities exceed settled threshold"
    return True, ""


def _wait_settled_after_stop(
    session: ArmSession,
    *,
    expected_dof: int | None = None,
    timeout_s: float = SETTLED_WAIT_S,
) -> tuple[bool, str]:
    """Wait for at least one fresh observation after stop ACK showing a settled Armed state."""
    deadline = time.monotonic() + max(0.05, float(timeout_s))
    last_why = "no post-stop observation"
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            return False, f"fresh settled feedback timed out ({last_why})"
        try:
            obs = session.wait_for_observation(min(rem, 0.2))
        except RebotError as exc:
            return False, f"post-stop observation failed: {exc}"
        if (
            getattr(session, "closed_reason", None) is not None
            or session.lease_lost is not None
            or not session.has_lease
        ):
            return False, "control authority lost before post-stop feedback settled"
        if obs.is_stopped:
            return False, f"arm entered {obs.safety_state} after stop ACK"
        if obs.collision and obs.collision.get("active"):
            return False, "collision hold active after stop ACK"
        ok, why = _is_settled_armed(obs, expected_dof=expected_dof)
        if ok:
            return True, ""
        last_why = why


def _validate_control_schema(session: ArmSession, runner_schema: ObservationSchema | None) -> None:
    """Validate all control-relevant schema fields between an owner session and PolicyRunner."""
    if runner_schema is None:
        return
    cached_gj = getattr(session, "_gripper_joint", _GRIPPER_UNSET)
    if cached_gj is not _GRIPPER_UNSET and cached_gj != runner_schema.gripper_joint:
        raise RunnerError(
            f"owned_session cached gripper_joint ({cached_gj!r}) does not match "
            f"runner schema gripper_joint ({runner_schema.gripper_joint!r})"
        )
    existing = getattr(session, "_schema", None)
    if existing is None:
        return
    if getattr(existing, "dof", None) != runner_schema.dof:
        raise RunnerError(
            f"owned_session schema DOF ({getattr(existing, 'dof', None)}) "
            f"does not match runner schema DOF ({runner_schema.dof})"
        )
    if getattr(existing, "gripper_joint", None) != runner_schema.gripper_joint:
        raise RunnerError(
            f"owned_session schema gripper_joint ({getattr(existing, 'gripper_joint', None)!r}) "
            f"does not match runner schema gripper_joint ({runner_schema.gripper_joint!r})"
        )
    ex_arm_dof = getattr(existing, "arm_dof", None)
    if ex_arm_dof is not None and runner_schema.arm_dof is not None and ex_arm_dof != runner_schema.arm_dof:
        raise RunnerError(
            f"owned_session schema arm_dof ({ex_arm_dof!r}) does not match runner schema ({runner_schema.arm_dof!r})"
        )
    ex_prof = getattr(existing, "profile_id", None)
    if ex_prof is not None and runner_schema.profile_id is not None and ex_prof != runner_schema.profile_id:
        raise RunnerError(
            f"owned_session schema profile_id ({ex_prof!r}) does not match runner schema ({runner_schema.profile_id!r})"
        )
    ex_names = getattr(existing, "joint_names", None)
    if ex_names and runner_schema.joint_names and list(ex_names) != list(runner_schema.joint_names):
        raise RunnerError("owned_session schema joint_names do not match runner schema")
    ex_lead = getattr(existing, "servo_max_lead_rad", None)
    rn_lead = runner_schema.servo_max_lead_rad
    if ex_lead != rn_lead and not (
        isinstance(ex_lead, (int, float))
        and isinstance(rn_lead, (int, float))
        and math.isclose(float(ex_lead), float(rn_lead), rel_tol=0.0, abs_tol=1e-9)
    ):
        raise RunnerError(
            f"owned_session schema servo_max_lead_rad ({ex_lead!r}) "
            f"does not match runner schema ({rn_lead!r})"
        )
    ex_limits = getattr(existing, "limits", None)
    rn_limits = runner_schema.limits
    if ex_limits and rn_limits:
        if len(ex_limits) != len(rn_limits):
            raise RunnerError("owned_session schema limits length does not match runner schema")
        for idx, (el, rl) in enumerate(zip(ex_limits, rn_limits)):
            for attr in ("min_position", "max_position", "max_velocity"):
                ev = getattr(el, attr, None)
                rv = getattr(rl, attr, None)
                if ev is None or rv is None or not math.isclose(float(ev), float(rv), rel_tol=0.0, abs_tol=1e-9):
                    raise RunnerError(
                        f"owned_session schema limits[{idx}].{attr} ({ev!r}) "
                        f"does not match runner schema ({rv!r})"
                    )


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
        # Publish immediately so cleanup closes the open session even if set_schema raises.
        self.session = session
        if session._schema is None:
            session.set_schema(schema)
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

    def needs_end_stream(self, *, begun: bool, streaming: bool, torque_sent: bool) -> bool:
        del begun
        return streaming or torque_sent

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

    def stuck_sender_outcome(self, detail: str) -> StopOutcome:
        snap = _take_snapshot(self.session)
        return StopOutcome(parked=False, park_detail=detail, stop_acked=False, confirmed=False, snapshot=snap)

    def apply_stop_outcome(self, result: Any, outcome: StopOutcome) -> None:
        result.parked = outcome.parked
        result.park_detail = outcome.park_detail
        if not outcome.confirmed and (result.ok or result.reason in ("", "stopped")):
            result.reason = "unconfirmed_stop"
            result.detail = outcome.park_detail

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
    borrowed session. Validates session parameters, control-relevant schema
    fields, sticky evidence, and arm readiness in ``begin_stream()``. In
    ``end_stream()``, waits for the ``motion/stop`` ACK barrier before reading
    and clearing ``_servo_error``, then requires fresh settled Armed feedback
    and records any unconfirmed handoff in the sticky evidence store.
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
        _validate_control_schema(s, self._schema)

    def _reject_if_sticky_evidence(self, snap: SessionControlSnapshot | None) -> None:
        if snap is None or not snap.has_failure_evidence:
            return
        kinds = [ev.kind for ev in snap.events]
        if snap.epoch_changed and "epoch_changed" not in kinds:
            kinds.append("epoch_changed")
        raise RunnerError(
            f"owned_session already carries sticky control/safety failure evidence ({', '.join(kinds) or 'failure'}); "
            "owner must open a fresh session before running PolicyRunner"
        )

    def open(self, schema: ObservationSchema | None) -> ArmSession:
        """Record runner schema without opening, mutating, or re-acquiring the owner's session."""
        self._schema = schema
        return self.session

    def begin_stream(self, *, on_torque_send: Callable[[], None] | None = None) -> ArmStatus:
        """Validate session parameters, schema, sticky evidence, and armed state without enabling torque."""
        del on_torque_send  # borrowed mode never enables torque
        self._validate_session_params()
        s = self.session
        self._reject_if_sticky_evidence(_take_snapshot(s))
        obs = s.wait_for_observation(self.connect_timeout)
        if getattr(s, "closed_reason", None) is not None or not s.has_lease or s.lease_lost is not None:
            raise RunnerError("owned_session lost control authority before stream start")
        self._reject_if_sticky_evidence(_take_snapshot(s))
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

    def needs_end_stream(self, *, begun: bool, streaming: bool, torque_sent: bool) -> bool:
        del torque_sent
        return begun or streaming

    def join_sender(self, sender: threading.Thread | None) -> tuple[bool, str]:
        return join_sender_or_estop(
            sender, sender_join_s=self.sender_join_s, client=self.client, session=self.session
        )

    def can_reset_io(self, *, sender_done: bool, stop_reason: str) -> bool:
        s = self.session
        ok = (
            sender_done
            and s.has_lease
            and getattr(s, "lease_lost", None) is None
            and getattr(s, "closed_reason", None) is None
            and stop_reason != "lease_lost"
        )
        if not ok:
            return False
        snap = _take_snapshot(s, baseline_epoch=self._baseline_epoch)
        return snap is None or (snap.has_lease and not snap.has_loss and not snap.has_fault)

    def end_stream(self) -> StopOutcome:
        """Stop, wait for ACK barrier, drain ``_servo_error``, and require fresh settled feedback.

        Never unloads or closes the owner's session. Never drains ``_servo_error``
        unless ``motion/stop`` returned an ACK. Records ``unconfirmed_stop`` into
        sticky evidence whenever handoff cannot be confirmed.
        """
        s = self.session
        stop_acked = False
        settled = False
        confirmed = False
        servo_err: dict[str, Any] | None = None
        park_detail = "borrowed: stop not confirmed"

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
                except RebotError as exc:
                    park_detail = f"borrowed: stop failed: {exc}"
            else:
                park_detail = f"borrowed: not operational ({obs.safety_state})"

        if stop_acked:
            # Drain _servo_error ONLY after the stop ACK barrier has passed.
            servo_err = _drain_servo_error(s)
            schema_ref = self._schema if self._schema is not None else getattr(s, "_schema", None)
            expected_dof = getattr(schema_ref, "dof", None)
            settled, settle_why = _wait_settled_after_stop(s, expected_dof=expected_dof, timeout_s=SETTLED_WAIT_S)
            if settled:
                # Inspect the final sticky evidence snapshot BEFORE confirming handoff so
                # healthy telemetry cannot mask a recorded collision, fault, or epoch change.
                pre_snap = _take_snapshot(s, baseline_epoch=self._baseline_epoch)
                snap_problem = ""
                if pre_snap is not None:
                    if not pre_snap.has_lease or pre_snap.has_loss:
                        snap_problem = "control authority lost in final evidence snapshot"
                    elif pre_snap.has_fault:
                        reasons = [ev.kind for ev in pre_snap.events if ev.kind in ("estop", "fault", "collision")]
                        if pre_snap.epoch_changed:
                            reasons.append("epoch_changed")
                        snap_problem = f"sticky safety/epoch evidence present ({', '.join(reasons) or 'fault'})"
                    elif pre_snap.has_unconfirmed_stop:
                        snap_problem = "prior unconfirmed_stop evidence present"
                if snap_problem:
                    confirmed = False
                    park_detail = f"borrowed: stop ACKed and settled, but {snap_problem}"
                else:
                    confirmed = True
                    park_detail = "borrowed: stopped and settled (owner holds session)"
            else:
                park_detail = f"borrowed: stop ACKed but {settle_why}"

        if not confirmed:
            _record_unconfirmed(
                s,
                park_detail,
                source="policy_session.end_stream",
                payload={"stop_acked": stop_acked, "settled": settled},
            )

        snap = _take_snapshot(s, baseline_epoch=self._baseline_epoch)
        return StopOutcome(
            parked=False,
            park_detail=park_detail,
            stop_acked=stop_acked,
            confirmed=confirmed,
            servo_error=servo_err,
            snapshot=snap,
        )

    def stuck_sender_outcome(self, detail: str) -> StopOutcome:
        snap = _take_snapshot(self.session, baseline_epoch=self._baseline_epoch)
        return StopOutcome(parked=False, park_detail=detail, stop_acked=False, confirmed=False, snapshot=snap)

    def apply_stop_outcome(self, result: Any, outcome: StopOutcome) -> None:
        result.parked = False
        result.park_detail = outcome.park_detail
        if result.ok or result.reason in ("", "stopped"):
            if outcome.servo_error is not None:
                result.reason = "servo_rejected"
                result.detail = format_command_rejection(ServoRejected(outcome.servo_error))
            elif not outcome.confirmed:
                result.reason = "unconfirmed_stop"
                result.detail = outcome.park_detail

    def close(self, fallback_session: ArmSession | None = None) -> None:
        """No-op: the owner retains responsibility for closing the session."""
        del fallback_session


def create_policy_session(
    *,
    owned_session: ArmSession | None,
    client: ArmdClient,
    client_id: str | None,
    connect_timeout: float,
    obs_hz: int,
    send_timeout_s: float,
    sender_join_s: float,
    park: bool,
    session_cls: type[ArmSession] = ArmSession,
) -> StandalonePolicySession | BorrowedPolicySession:
    if owned_session is not None:
        return BorrowedPolicySession(
            owned_session,
            client=client,
            connect_timeout=connect_timeout,
            obs_hz=obs_hz,
            send_timeout_s=send_timeout_s,
            sender_join_s=sender_join_s,
        )
    return StandalonePolicySession(
        client,
        client_id=client_id,
        connect_timeout=connect_timeout,
        obs_hz=obs_hz,
        send_timeout_s=send_timeout_s,
        sender_join_s=sender_join_s,
        park=park,
        session_cls=session_cls,
    )


class _ObservationStream:
    """Read-only WebSocket telemetry subscriber for shadow mode (``--dry-run``).

    Connects to ``/api/v1/ws`` and receives pushed :class:`ArmStatus` observations without
    acquiring a control lease, sending heartbeats, or issuing any actuator commands.
    """

    def __init__(self, client: ArmdClient, *, obs_hz: int | None = None, connect_timeout: float = 5.0) -> None:
        self.client = client
        self.obs_hz = None if obs_hz is None else max(1, int(obs_hz))
        self.connect_timeout = connect_timeout
        self._ws = None
        self._state = threading.Condition()
        self._obs: ArmStatus | None = None
        self._obs_rx: float | None = None
        self._frames = 0
        self._closed_reason: str | None = None
        self._stop = threading.Event()
        self._reader_thread: threading.Thread | None = None

    @property
    def ws_url(self) -> str:
        base = self.client.base_url
        if base.startswith("https://"):
            base = "wss://" + base[len("https://") :]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://") :]
        query = f"?obs_hz={self.obs_hz}" if self.obs_hz else ""
        return f"{base}/api/v1/ws{query}"

    def open(self) -> _ObservationStream:
        if self._ws is not None:
            return self
        ws_url = self.ws_url
        token = getattr(self.client, "operator_token", None)
        if token and hasattr(self.client, "_require_secure_operator_auth"):
            self.client._require_secure_operator_auth(ws_url)
        connect_kw: dict[str, Any] = {"timeout": self.connect_timeout}
        if token:
            connect_kw["headers"] = {"Authorization": f"Bearer {token}"}
        try:
            self._ws = _ws.connect(ws_url, **connect_kw)
        except RebotError:
            raise
        except Exception as exc:
            raise ArmConnectionError(f"Cannot open read-only observation stream {ws_url}: {exc}") from exc
        self._stop.clear()
        self._reader_thread = threading.Thread(target=self._reader, name="shadow-obs-reader", daemon=True)
        self._reader_thread.start()
        try:
            self.wait_for_observation(timeout=self.connect_timeout)
        except BaseException:
            self.close()
            raise
        return self

    def _reader(self) -> None:
        ws = self._ws
        try:
            while not self._stop.is_set():
                text = ws.recv()
                try:
                    msg = json.loads(text)
                except (TypeError, ValueError):
                    continue
                if isinstance(msg, dict) and msg.get("type") is None and "positions" in msg and "safety_state" in msg:
                    obs = ArmStatus.from_dict(msg)
                    rx = time.monotonic()
                    with self._state:
                        self._obs = obs
                        self._obs_rx = rx
                        self._frames += 1
                        self._state.notify_all()
        except _ws.WebSocketClosed as exc:
            reason = f"WebSocket closed ({exc})"
        except Exception as exc:  # pragma: no cover - defensive
            reason = f"reader failed: {type(exc).__name__}: {exc}"
        else:
            reason = "stream closed"
        with self._state:
            self._closed_reason = reason
            self._state.notify_all()

    def wait_for_observation(self, timeout: float = 2.0) -> ArmStatus:
        with self._state:
            start = self._frames
            if not self._state.wait_for(lambda: self._frames > start or self._closed_reason, timeout):
                raise ArmConnectionError("No telemetry from armd")
            if self._closed_reason is not None:
                raise ArmConnectionError(self._closed_reason)
            assert self._obs is not None
            return self._obs

    def latest_observation(self) -> ArmStatus | None:
        with self._state:
            if self._closed_reason is not None:
                raise ArmConnectionError(self._closed_reason)
            return self._obs

    def latest_observation_timed(self) -> tuple[float, ArmStatus] | None:
        with self._state:
            if self._closed_reason is not None:
                raise ArmConnectionError(self._closed_reason)
            return None if self._obs is None or self._obs_rx is None else (self._obs_rx, self._obs)

    def close(self) -> None:
        self._stop.set()
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        t, self._reader_thread = self._reader_thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)


__all__ = [
    "BorrowedPolicySession",
    "MAX_BORROWED_SEND_TIMEOUT_S",
    "MIN_BORROWED_OBS_HZ",
    "SETTLED_VEL_RAD_S",
    "SETTLED_WAIT_S",
    "StandalonePolicySession",
    "StopOutcome",
    "_ObservationStream",
    "create_policy_session",
    "finish_standalone_session",
    "join_sender_or_estop",
]
