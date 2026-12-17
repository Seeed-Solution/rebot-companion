"""Shared tool descriptions and reply formatting for grasp MCP tools."""

from __future__ import annotations

from typing import Any

GRASP_DRY_RUN_TOOL_DESC = (
    "Check grasp reachability for a labelled box [x0, y0, x1, y1] or a point_norm [u, v] "
    "(normalised 0..1) without moving "
    "or acquiring a control lease (REST POST /api/v1/action/grasp with dry_run=true). "
    "For a box target, when strategy is omitted, armd uses the stored task's explicit planner if present "
    "(else 'top_down'); "
    "when both task and strategy are explicit, armd accepts agreement and returns INVALID_COMMAND on conflict. "
    "Use 'ibvs_mask' (alias 'ibvs') for a FastSAM point pick, or select an available plugin by name "
    "from capabilities.grasp_backends. A point alone selects 'ibvs_mask' and requires an available 'ibvs_mask' backend "
    "(label is optional for class-agnostic click selection). "
    "Legacy/top_down replies return {reachable, code, message}. strategy='adaptive' (needs capability "
    "'grasp_select') accepts optional evidence ({contour, obb_corners_norm, angle_deg, angle_conf, "
    "height_m, payload_kg}), pose_preferences ({vertical_weight, approach_side, preferred_max_tilt_deg, "
    "hard: {max_tilt_deg}}), and budget_ms, returning outcome, failing_phase, pregrasp_mode, "
    "expected_duration_s, selected_candidate, margins, search (with search.budget_ms), grasp_selection, "
    "legacy, and optional checked hint. "
    "Optional task (capability 'grasp_tasks') selects the stored grasp task (see capabilities.grasp_backends) "
    "and returns TASK_UNSUPPORTED when the arm or loaded vision model cannot serve it. "
    "Pass instance_id and frame_seq from the same detect result as box_norm: armd with camera orientation "
    "support refuses a box without them (CAMERA_GENERATION_REQUIRED) and a box from an earlier camera "
    "generation (CAMERA_GENERATION_CHANGED: detect again)."
)


def format_adaptive_dry_run(data: dict[str, Any]) -> dict[str, Any]:
    """Format an adaptive ``grasp_dry_run`` REST reply for MCP output."""
    out: dict[str, Any] = {
        "reachable": bool(data.get("reachable", False)),
        "code": data.get("code"),
        "message": data.get("message"),
        "strategy": "adaptive",
        "outcome": data.get("outcome"),
        "failing_phase": data.get("failing_phase"),
        "legacy": data.get("legacy"),
    }
    if isinstance(data.get("hint"), str) and data["hint"]:
        out["hint"] = data["hint"]
    if data.get("search") is not None:
        out["search"] = data["search"]
    if "grasp_selection" in data:
        out["grasp_selection"] = data["grasp_selection"]
    if data.get("selected_candidate") is not None:
        out["selected_candidate"] = data["selected_candidate"]
        out["pregrasp_mode"] = data.get("pregrasp_mode")
        out["expected_duration_s"] = data.get("expected_duration_s")
        out["margins"] = data.get("margins")
    return out
