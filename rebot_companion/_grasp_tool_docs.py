"""Shared tool descriptions for grasp MCP tools."""

GRASP_DRY_RUN_TOOL_DESC = (
    "Check grasp reachability for a detected box [x0, y0, x1, y1] (normalised 0..1) without moving "
    "or acquiring a control lease (REST POST /api/v1/action/grasp with dry_run=true). "
    "Returns {reachable, code, message}. Optional task (capability 'grasp_tasks') selects the "
    "stored task's grasp planner ('top_down' default, or 'adaptive' on 6-DOF arms; see "
    "capabilities.grasp_backends) and returns TASK_UNSUPPORTED when the arm or loaded vision model "
    "cannot serve it."
)
