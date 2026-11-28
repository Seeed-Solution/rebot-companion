"""Exceptions. Every SDK error is a :class:`RebotError` with ``code`` and ``message``."""

from __future__ import annotations

from typing import Any, Dict, Optional

_VIOLATION_FIELDS = ("constraint_id", "geometry_id", "violation_phase", "reason")


def _read_violation_field(source: Any, name: str) -> Optional[str]:
    if source is None:
        return None
    val = source.get(name) if isinstance(source, dict) else getattr(source, name, None)
    if not isinstance(val, str):
        return None
    return val if val else None


def _extract_violation_details(source: Any) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for key in _VIOLATION_FIELDS:
        val = _read_violation_field(source, key)
        if val is not None:
            out[key] = val
    return out


def format_violation_details(
    details: Dict[str, str],
    *,
    message: str = "",
    code: str = "",
) -> str:
    """Format non-empty structured violation fields concisely for logs and exception text."""
    parts = []
    for key in _VIOLATION_FIELDS:
        val = details.get(key)
        if not val:
            continue
        if key == "reason" and val in (message, code):
            continue
        parts.append(f"{key}={val}")
    return ", ".join(parts)


def format_command_rejection(exc: BaseException) -> str:
    """Return ``str(exc)``, ensuring structured violation details are present when available."""
    text = str(exc)
    details = exc.violation_details() if hasattr(exc, "violation_details") else {}
    if not isinstance(details, dict) or not details:
        return text
    msg = getattr(exc, "message", "")
    code = getattr(exc, "code", "")
    missing = {k: v for k, v in details.items() if f"{k}={v}" not in text}
    extra = format_violation_details(missing, message=msg, code=code)
    return f"{text} [{extra}]" if extra else text


class _ViolationDetailsMixin:
    """Expose optional structured workspace violation fields on rejection/failure errors."""

    _violation_source_attr: str
    message: str
    code: str
    args: tuple

    @property
    def constraint_id(self) -> Optional[str]:
        return _read_violation_field(getattr(self, self._violation_source_attr, None), "constraint_id")

    @property
    def geometry_id(self) -> Optional[str]:
        return _read_violation_field(getattr(self, self._violation_source_attr, None), "geometry_id")

    @property
    def violation_phase(self) -> Optional[str]:
        return _read_violation_field(getattr(self, self._violation_source_attr, None), "violation_phase")

    @property
    def reason(self) -> Optional[str]:
        return _read_violation_field(getattr(self, self._violation_source_attr, None), "reason")

    def violation_details(self) -> Dict[str, str]:
        """Return present structured violation fields as a ``dict[str, str]``."""
        return _extract_violation_details(getattr(self, self._violation_source_attr, None))

    def _append_violation_context(self) -> None:
        detail = format_violation_details(self.violation_details(), message=self.message, code=self.code)
        if detail:
            self.args = (f"{self.args[0]} [{detail}]",)


class RebotError(Exception):
    """Base class: ``code`` is a stable upper-case identifier, ``message`` says what to do."""

    code = "ERROR"

    def __init__(self, message: str = "", code: Optional[str] = None) -> None:
        if code:
            self.code = code
        self.message = message
        super().__init__(f"{self.code}: {message}" if message else self.code)


ArmdError = RebotError  # name used by rebot_companion before the stdlib core existed


class ArmConnectionError(RebotError):
    """armd could not be reached, or the WebSocket closed."""

    code = "CONNECTION"


class UnsupportedError(RebotError):
    """The connected armd does not offer this feature (check ``capabilities``)."""

    code = "UNSUPPORTED"


class LeaseError(RebotError):
    """Lease could not be acquired, or was lost while in use (``reason`` is armd's reason)."""

    code = "LEASE"

    def __init__(self, message: str, reason: str = "", raw: Optional[dict] = None) -> None:
        self.reason = reason
        self.raw = raw or {}
        code = {
            "controller_busy": "LEASE_BUSY",
            "preemption_cooldown": "PREEMPT_COOLDOWN",
            "OPERATOR_REQUIRED": "OPERATOR_REQUIRED",
            "operator_required": "OPERATOR_REQUIRED",
        }.get(reason, "LEASE_LOST")
        if reason == "not_held":
            code = "NO_LEASE"
        super().__init__(message, code)


class ArmCommandRejected(_ViolationDetailsMixin, RebotError):
    """armd rejected a command (``command_reject`` / ``servo_reject``)."""

    _violation_source_attr = "raw"

    def __init__(self, raw: dict) -> None:
        self.raw = raw
        self.status = raw.get("status")
        self.safety_state = raw.get("safety_state")
        self.epoch_id = raw.get("epoch_id")
        raw_repair = raw.get("repair")
        self.repair: Optional[str] = raw_repair.strip() if isinstance(raw_repair, str) and raw_repair.strip() else None
        code = str(raw.get("code") or raw.get("error") or raw.get("reason") or "REJECTED")
        message = str(raw.get("message") or raw.get("reason") or code)
        if self.repair and self.repair not in message:
            message = f"{message} Repair: {self.repair}"
        super().__init__(message, code)
        self._append_violation_context()


class ServoRejected(ArmCommandRejected):
    """armd rejected a streamed servo frame."""


class ArmFaultError(RebotError):
    """The arm is in EStop/Fault (``status`` is the observation; ``code`` the fault code when known)."""

    def __init__(self, status: Any, message: Optional[str] = None, code: Optional[str] = None) -> None:
        self.status = status
        fault = getattr(status, "fault", None) or {}
        if code is None:
            code = fault.get("code") or ("ESTOP" if getattr(status, "e_stopped", False) else "FAULT")
        if message is None:
            reason = fault.get("message") or getattr(status, "fault_reason", None)
            message = f"arm entered {getattr(status, 'safety_state', '?')}" + (f" ({reason})" if reason else "")
        super().__init__(message, code)


class MotionTimeout(RebotError):
    """Motion did not finish within the timeout. A stop command has been sent."""

    code = "MOTION_TIMEOUT"


class ActionFailed(_ViolationDetailsMixin, RebotError):
    """A high-level action ended ``failed`` or ``cancelled`` (``code`` is armd's ``action.code``)."""

    _violation_source_attr = "status"

    def __init__(self, code: str, message: str = "", status: Any = None, obs: Any = None) -> None:
        self.status = status
        self.obs = obs
        super().__init__(message, code)
        self._append_violation_context()


class ServoJumpError(RebotError, ValueError):
    """A servo frame steps more than 0.35 rad from the last commanded target; armd would drop it silently."""

    code = "SERVO_JUMP"


class UnloadFailed(RebotError):
    """armd finished the unload motion but did not cut torque (arm left Armed and torqued)."""

    code = "UNLOAD_FAILED"

    def __init__(self, status: Any) -> None:
        self.status = status
        super().__init__(
            "unload motion finished but armd did not cut torque (arm is Armed and torqued); "
            "the post-unload torque cut failed or the arm did not settle at the resting pose"
        )


class DetectorUnavailable(RebotError):
    """armd's detector proxy answered 502 or could not be reached."""

    code = "DETECTION_UNAVAILABLE"


class ObservationUnavailable(RebotError):
    """armd answered 503 ``OBSERVATION_UNAVAILABLE`` (observation not ready yet)."""

    code = "OBSERVATION_UNAVAILABLE"
    hint = "observation not ready yet; wait and retry once"

    def __init__(self, message: str = "", raw: Optional[dict] = None) -> None:
        self.raw = raw or {}
        detail = str(message).strip()
        if not detail:
            full = self.hint
        elif self.hint in detail:
            full = detail
        else:
            full = f"{detail}; {self.hint}"
        super().__init__(full, self.code)


class OperatorRequired(ArmCommandRejected):
    """armd enforces operator unlock and refused an operator-only call (no operator token or PIN known,
    or the session could not be renewed). The message names the action and how to unlock.

    A subclass of :class:`ArmCommandRejected` with code ``OPERATOR_REQUIRED``, so handlers written for
    armd's ``OPERATOR_REQUIRED`` rejection keep working."""

    code = "OPERATOR_REQUIRED"

    def __init__(self, message: Any = "", raw: Optional[dict] = None) -> None:
        if isinstance(message, dict):  # constructed like ArmCommandRejected(raw)
            raw, message = message, str(message.get("message") or "")
        payload = dict(raw or {})
        payload["code"] = "OPERATOR_REQUIRED"
        payload.setdefault("status", 403)
        payload["message"] = str(message or payload.get("message") or "operator unlock is required")
        super().__init__(payload)


class GuardTimeout(RebotError):
    """The program did not call ``Arm.feed()`` within the guard timeout; the lease was released."""

    code = "GUARD_TIMEOUT"


class ArmdRestarted(RebotError):
    """armd restarted since this client last connected; control was released."""

    code = "ARMD_RESTARTED"

    def __init__(
        self,
        message: str = (
            "armd restarted since this client last connected; control was released. "
            "Check the arm, then open a new control session."
        ),
    ) -> None:
        super().__init__(message, self.code)


__all__ = [
    "RebotError",
    "ArmdError",
    "ArmConnectionError",
    "ArmdRestarted",
    "UnsupportedError",
    "LeaseError",
    "ArmCommandRejected",
    "ServoRejected",
    "ArmFaultError",
    "MotionTimeout",
    "ActionFailed",
    "ServoJumpError",
    "UnloadFailed",
    "DetectorUnavailable",
    "ObservationUnavailable",
    "GuardTimeout",
    "OperatorRequired",
    "format_violation_details",
    "format_command_rejection",
]
