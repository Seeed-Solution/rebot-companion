"""Shared tool descriptions and reply formatting for grasp MCP tools."""

from __future__ import annotations

from typing import Any

GRASP_DRY_RUN_TOOL_DESC = (
    "Check grasp reachability for a detected box [x0, y0, x1, y1] (normalised 0..1) without moving "
    "or acquiring a control lease (REST POST /api/v1/action/grasp with dry_run=true). "
    "Default strategy='legacy' returns {reachable, code, message}. strategy='adaptive' (needs capability "
    "'grasp_select') accepts optional evidence ({contour, obb_corners_norm, angle_deg, angle_conf, "
    "height_m, payload_kg}), pose_preferences ({vertical_weight, approach_side, preferred_max_tilt_deg, "
    "hard: {max_tilt_deg}}), and budget_ms, returning outcome, failing_phase, pregrasp_mode, "
    "expected_duration_s, selected_candidate, margins, budget, legacy, and optional checked hint. "
    "Optional task (capability 'grasp_tasks') selects the stored task's grasp planner ('top_down' default, "
    "or 'adaptive' on 6-DOF arms; see capabilities.grasp_backends) and returns TASK_UNSUPPORTED when the "
    "arm or loaded vision model cannot serve it."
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
    if "grasp_selection" in data:
        out["grasp_selection"] = data["grasp_selection"]
    if data.get("selected_candidate") is not None:
        out["selected_candidate"] = data["selected_candidate"]
        out["pregrasp_mode"] = data.get("pregrasp_mode")
        out["expected_duration_s"] = data.get("expected_duration_s")
        out["margins"] = data.get("margins")
        out["budget"] = data.get("budget")
    return out
