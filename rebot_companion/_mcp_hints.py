"""Error code hint table for :mod:`rebot_companion.mcp_server`."""

from __future__ import annotations

from typing import Any

HINTS = {
    "CAMERA_GENERATION_REQUIRED": "pass instance_id and frame_seq from the same detect result as box_norm; "
    "if detect shows none, update rebot-mcp",
    "CAMERA_GENERATION_CHANGED": "the camera restarted or turned since that detection; call detect again",
    "CALIBRATION_ORIENTATION_MISMATCH": "the calibration was made with another camera image orientation (0/180); "
    "set the orientation back or recalibrate in the cockpit",
    "LEASE_BUSY": "the web cockpit or another client holds control; ask the user to release it, "
    "or call take_control(force=true) after the user confirms",
    "LEASE_LOST": "control was taken by another client",
    "NO_LEASE": "this server does not hold control; call take_control",
    "PREEMPT_COOLDOWN": "armd refuses another takeover this soon; retry after remaining_ms",
    "ESTOP_ACTIVE": "check the scene with the user, then clear_fault and enable",
    "NOT_ARMED": "call enable",
    "WORKSPACE_VIOLATION": "choose a closer or higher target",
    "IK_UNREACHABLE": 'choose a closer or higher target; if the message says try yaw: "outward", '
    "call move_to with yaw_outward=true",
    "IK_BRANCH_FLIP": 'choose a closer or higher target; if the message says try yaw: "outward", '
    'call move_to with yaw_outward=true; if it says try path: "joint", call move_to with path="joint"',
    "MOTION_TIMEOUT": "stop was sent",
    "TRACKING_STALL": "arm may be blocked; check with snapshot",
    "EPOCH_MISMATCH": "the arm was e-stopped or faulted meanwhile; check get_state",
    "BUSY": "another motion tool call is still running",
    "POSE_NOT_FOUND": "call list_poses; teach the pose with save_pose or in the web cockpit",
    "PLACE_TIMEOUT": "the place did not finish; stop was sent; check the scene with snapshot",
    "UNSUPPORTED": "update rebot-armd on the device",
    "COLLISION": "the arm stopped on contact and resumes by itself; check the workspace, call get_state until "
    "collision.active is false, then retry once",
    "COLLISION_HOLD": "the arm is holding after a collision; wait until get_state shows collision.active false, "
    "then retry",
    "OPERATOR_REQUIRED": "this operation requires operator authentication; restart rebot-mcp with --operator-token "
    "(or set REBOT_OPERATOR_TOKEN) after obtaining an operator token, or with --operator-pin / REBOT_OPERATOR_PIN "
    "set (it unlocks on demand); otherwise ask the user to do the step in the web cockpit. Do not ask the user "
    "for the PIN",
    "POLICY_REVISION_MISMATCH": (
        "configuration changed concurrently on armd; re-read the current configuration and retry"
    ),
    "PERSIST_FAILED": "armd failed to persist configuration to disk; check device storage",
    "POLICY_TOO_SLOW": "inference is slower than the requested fps; use a smaller model or a lower fps "
    "(the message gives the highest fps the model holds); a shadow run reports too_slow and policy_stats",
    "POLICY_TOO_LARGE": (
        "the policy (or combined base + residual pair) exceeds the device parameter/MAC budget; use a smaller model"
    ),
    "NON_FINITE": (
        "policy inference produced a non-finite (NaN/Inf) value; check normalization stats, residual scale, and weights"
    ),
    "SAFETY_PROFILE_INCOMPLETE": (
        "safety profile on armd is incomplete; check robot safety configuration before retrying"
    ),
    "SEQUENCE_NOT_FOUND": "call list_sequences; sequences are created in the web cockpit or with the SDK",
    "SEQUENCE_REF_MISSING": "a step references a pose or episode that no longer exists; "
    "fix the sequence in the cockpit",
    "DATA_STALE": "a pose or episode was taught before the joint zero changed; ask the user to check it in the "
    "cockpit. Pass allow_stale=true only after the user confirmed it",
    "CALIBRATION_CHANGED": "the calibration changed during the run; check get_state and start again",
    "PLAN_STALE": (
        "the start of a prepared motion changed before install (re-issue the command), "
        "or the workspace or arm state changed during a sequence run (check get_state and start again)"
    ),
    "IN_USE": "a sequence references it; remove the reference first",
    "RECORDER_BUSY": "another client is recording; ask the user to stop that recording first",
    "RECORDER_NOT_OWNER": "only the client that started the recording can stop it",
    "IMPORT_INVALID": "armd refused the episode; see reason",
    "ARM_MOVING": "measure with the arm at rest; wait until the motion has finished",
    "DETECTION_UNAVAILABLE": "the vision provider did not answer; check the camera and detector, then retry",
    "TOO_FEW_POINTS": "too few points on the object to triangulate; light it evenly, use more views or a larger "
    "baseline_m",
    "TARGET_LOST": "the object left the view; start where the whole object is in view or use a smaller baseline_m",
    "MOTOR_SCAN_ARMED": "park or disable torque before running motor_scan (refused while torqued or moving)",
    "TORQUE_OFF_WOULD_DROP": (
        "in Fault/E-stop/stopped states, torque off is allowed only at the rest pose "
        "(fresh position evidence, K=3 samples); the arm stays torqued and held; "
        "move it to rest (or ask the user to do it in the web cockpit), then disable again; never retry in a loop"
    ),
    "ENABLE_FAILED": (
        "an enable failed part-way; armd does not roll back by cutting torque and holds every joint at its measured "
        "position; not recoverable by recover: stop and ask the user to inspect the arm and clear it in the web cockpit"
    ),
    "J7_FEEDBACK_STALE": (
        "the position-force gripper (J7) feedback went stale; armd freezes J7 at its last fresh position and refuses "
        "new gripper targets meanwhile; recoverable: call recover once J7 feedback is fresh again (<=100 ms), "
        "then retry the gripper step once"
    ),
    "CAN_TX_STALLED": (
        "holds or commands could not reach the CAN bus for several ticks (TX backlog or errors); "
        "not recoverable: stop and check CAN wiring/power"
    ),
    "EXECUTOR_UNSUPPORTED": (
        "this maintenance operation (set_joint_zero_offsets / set_motor_zero) is unavailable on the RT executor "
        "in this armd version; do not retry — check the armd API documentation or use the web cockpit"
    ),
    "CONFIG_BUSY": (
        "another configuration write or reconciliation is in progress; call get_state and retry later; do not loop"
    ),
    "LIFT_TORQUE": "exceeds derated joint holding torque along separation or lift",
    "INSUFFICIENT_EVIDENCE": "lacks enough geometry or payload evidence to clear adaptive safety checks",
    "BUDGET_EXHAUSTED": "exhausted the adaptive search wall-time budget before finishing checks",
    "TARGET_DISPLACED": "target moved, rotated, or became ambiguous before insertion",
    "NOT_HOLDING": "gripper closed without holding the object and withdrew with jaws closed (no automatic retry)",
    "DROPPED": "object dropped after lift (no automatic retry)",
    "GRASP_TIMEOUT": "grasp exceeded its time budget; stop was sent; check the scene with snapshot",
}


def fault_hint(reason: Any, recoverable: bool) -> str:
    """Return an MCP hint for an unlisted fault based on its recoverability."""
    detail = f" ({reason})" if reason else ""
    if recoverable:
        return f"recoverable armd fault{detail}; call recover"
    return (
        f"armd fault{detail}; not recoverable: stop and ask the user to inspect the arm and clear it in the web cockpit"
    )


def fault_active_hint(obs: Any) -> str:
    """Return an MCP hint for an active fault observation."""
    code = getattr(obs, "fault_code", None)
    if code == "COLLISION":
        return (
            "repeated collisions latched a fault; ask the user to check the workspace and clear it in the web cockpit"
        )
    if isinstance(code, str) and code in HINTS:
        return HINTS[code]
    return fault_hint(getattr(obs, "fault_reason", None), bool(getattr(obs, "recoverable", False)))


def apply_policy_hints(
    fail: Any,
    allow_clear_fault: bool,
    allow_preempt: bool,
    human_clear_hint: str,
    human_release_hint: str,
) -> Any:
    """Rewrite hints that point at tools this server does not expose."""
    if (
        not allow_clear_fault
        and fail.code in ("ESTOP_ACTIVE", "FAULT", "FAULT_ACTIVE")
        and (fail.hint is None or "clear_fault" in fail.hint)
    ):
        fail.hint = human_clear_hint
    if not allow_preempt and fail.code == "LEASE_BUSY":
        fail.hint = human_release_hint
    return fail


def refine_fault_active_hint(ctrl: Any, fail: Any) -> None:
    """Replace generic ``FAULT_ACTIVE`` hint using the live observation when available."""
    try:
        s = getattr(ctrl, "session", None)
        obs = s.latest_observation() if s is not None else None
        if obs is None or not obs.faulted:
            obs = ctrl.client.get_observation()
        if obs is not None and obs.faulted:
            fail.hint = fault_active_hint(obs)
    except Exception:
        pass
