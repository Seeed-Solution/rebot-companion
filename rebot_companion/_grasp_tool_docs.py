"""Shared tool descriptions for grasp MCP tools."""

GRASP_DRY_RUN_TOOL_DESC = (
    "Check grasp reachability for a detected box [x0, y0, x1, y1] (normalised 0..1) without moving "
    "or acquiring a control lease (REST POST /api/v1/action/grasp with dry_run=true). "
    "Returns {reachable, code, message}. Optional task (capability 'grasp_tasks') selects the "
    "stored task's grasp planner ('top_down' default, or 'adaptive' on 6-DOF arms; see "
    "capabilities.grasp_backends) and returns TASK_UNSUPPORTED when the arm or loaded vision model "
    "cannot serve it."
)

GRASP_SEARCH_TOOL_DESC = (
    "MOVES THE ARM. Search bounded views (current view if still, saved pose 'inspect' if present, "
    "then saved 'scan*' poses or explicit poses, deduplicated, <= max_poses; speed_scale 0.1..0.5) "
    "for label with fresh post-motion detections, rank by full visibility (>2% border margin) then "
    "score then visit order, revisit and reacquire by IoU >= 0.5 when needed, and run armd's grasp. "
    "Returns {holding, visited, winner, grasp, code}. Code is null on grasp completion, "
    "TARGET_NOT_FOUND when no view matched, or TARGET_AMBIGUOUS when reacquisition did not yield "
    "exactly one matching box. Blocks until done."
)
