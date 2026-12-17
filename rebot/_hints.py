"""Error/fault hint tables and message formatting shared by :mod:`rebot.arm`."""

from __future__ import annotations

from typing import Any, Callable, Optional

from .errors import ActionFailed, ArmCommandRejected, ArmFaultError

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
    "CAMERA_GENERATION_REQUIRED": (
        "was refused because armd needs the camera generation (instance_id and frame_seq) of the detection that "
        "supplied the box; use a Detection from arm.detect() (update rebot if it does not carry them)"
    ),
    "CAMERA_GENERATION_CHANGED": (
        "was refused because the camera restarted or turned since the detection; call arm.detect() again"
    ),
    "CALIBRATION_ORIENTATION_MISMATCH": (
        "was refused because the stored calibration was made with a different camera image orientation "
        "(0 or 180 degrees) than the camera now delivers; set the camera orientation back or recalibrate in the cockpit"
    ),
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
    "POLICY_TOO_LARGE": (
        "was refused because the policy (or combined base + residual pair) exceeds the device parameter/MAC budget; "
        "use a smaller model"
    ),
    "NON_FINITE": (
        "stopped because policy inference produced a non-finite (NaN/Inf) value; "
        "check normalization stats, residual scale, and model weights"
    ),
    "OBSERVATION_UNAVAILABLE": "observation not ready yet; wait and retry once",
    "TORQUE_OFF_WOULD_DROP": (
        "was refused because in Fault/E-stop/stopped states torque off is allowed only at the rest pose "
        "(fresh position evidence, K=3 samples); the arm stays torqued and held; "
        "move it to rest (or have the user do it in the web cockpit), then disable again; never retry in a loop"
    ),
    "ENABLE_FAILED": (
        "failed part-way; armd does not roll back by cutting torque and holds every joint at its measured position; "
        "not recoverable by arm.recover(): stop and have the user inspect the arm and clear it in the web cockpit"
    ),
    "J7_FEEDBACK_STALE": (
        "was refused because the position-force gripper (J7) feedback went stale; "
        "armd freezes J7 at its last fresh position and refuses new gripper targets meanwhile; "
        "call arm.recover() once J7 feedback is fresh again (<=100 ms), then retry the gripper step once"
    ),
    "CAN_TX_STALLED": (
        "stopped because holds or commands could not reach the CAN bus for several ticks "
        "(TX backlog or errors); not recoverable: stop and check CAN wiring/power"
    ),
    "EXECUTOR_UNSUPPORTED": (
        "is unavailable on the RT executor in this armd version (set_joint_zero_offsets / set_motor_zero); "
        "do not retry — check the armd API documentation or use the web cockpit"
    ),
    "CONFIG_BUSY": (
        "was refused because another configuration write or reconciliation is in progress; "
        "read the state again and retry later; do not loop"
    ),
    "PLAN_STALE": (
        "was refused because the start of a prepared motion changed before install (re-issue the command), "
        "or aborted because arm state or workspace/grasp configuration changed after planning"
    ),
    "LIFT_TORQUE": "exceeds derated joint holding torque along separation or lift",
    "INSUFFICIENT_EVIDENCE": "lacks enough geometry or payload evidence to clear adaptive safety checks",
    "BUDGET_EXHAUSTED": "exhausted the adaptive search wall-time budget before finishing checks",
    "TARGET_DISPLACED": "stopped because the target moved, rotated, or became ambiguous before insertion",
    "NOT_HOLDING": "closed without holding the object and withdrew with jaws closed (no automatic retry)",
    "DROPPED": "lost grip after lifting the object (no automatic retry)",
    "CALIBRATION_CHANGED": "aborted because camera or arm calibration changed mid-grasp",
}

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
        "needs a view pose outside the workspace or inside a keep-out box; start elsewhere or use a smaller baseline_m"
    ),
}


def _collision_message(exc: ActionFailed) -> str:
    c = getattr(exc.obs, "collision", None) or {}
    joint, nm = c.get("joint"), c.get("residual_nm")
    what = f"joint J{joint} blocked" if joint else "the arm met resistance"
    if isinstance(nm, (int, float)):
        what += f" ({nm:.1f} N·m)"
    return f"{what}; the arm stopped and resumes by itself when the contact is gone"


def _fault_error(obs: Any, what: str) -> ArmFaultError:
    """Build an :class:`ArmFaultError` carrying any matching fault-code guidance."""
    code = getattr(obs, "fault_code", None)
    code_hint = _HINTS.get(code) if isinstance(code, str) else None
    reason = f" ({obs.fault_reason})" if getattr(obs, "fault_reason", None) else ""
    if code_hint:
        return ArmFaultError(obs, f"{what} in {obs.safety_state}{reason}: {code_hint}")
    hint = (
        "call arm.recover()"
        if getattr(obs, "recoverable", False)
        else "check the arm, then clear it in the web cockpit"
    )
    return ArmFaultError(obs, f"{what} in {obs.safety_state}{reason}; {hint}")


def _call_with_hints(fn: Callable[[], Any], what: str, hints: Optional[dict] = None) -> Any:
    try:
        return fn()
    except ArmCommandRejected as exc:
        server_hint = exc.raw.get("hint") if isinstance(exc.raw, dict) else None
        hint = server_hint if isinstance(server_hint, str) and server_hint else _hint(exc.code, exc.message, hints)
        if hint:
            msg = f"{what} {hint} ({exc.message})" if exc.message else f"{what} {hint}"
            raw = dict(exc.raw, message=msg)
            raise type(exc)(raw) from None
        raise
    except ArmFaultError as exc:
        hint = _hint(exc.code, exc.message, hints)
        if hint and hint not in exc.message:
            msg = f"{what} {hint} ({exc.message})" if exc.message else f"{what} {hint}"
            raise ArmFaultError(exc.status, msg, exc.code) from None
        raise
    except ActionFailed as exc:
        if exc.code == "COLLISION":
            raise ActionFailed("COLLISION", _collision_message(exc), exc.status, exc.obs) from None
        hint = _hint(exc.code, exc.message, hints)
        if hint:
            msg = f"{what} {hint} ({exc.message})" if exc.message else f"{what} {hint}"
            raise ActionFailed(exc.code, msg, exc.status, exc.obs) from None
        raise
