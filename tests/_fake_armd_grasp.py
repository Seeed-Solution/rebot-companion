"""Grasp capability and REST helpers for :mod:`fake_armd`."""

from __future__ import annotations

import json
from typing import Any


def init_grasp_state(armd: Any) -> None:
    """Initialise grasp capability flags and dry-run state on ``armd``."""
    armd.grasp_tasks_cap = False
    armd.grasp_backends_cap = None
    armd.grasp_select_cap = False
    armd.grasp_select_exec_cap = False
    armd.rest_grasp_bodies = []
    armd.dry_run_reply = {"reachable": True}
    armd.unsupported_tasks = set()


def apply_grasp_caps(caps: dict[str, Any], armd: Any) -> None:
    """Populate grasp capability fields on ``caps``."""
    if armd.grasp_tasks_cap:
        caps["grasp_tasks"] = True
    if armd.grasp_backends_cap is not None:
        caps["grasp_backends"] = list(armd.grasp_backends_cap)
    if armd.grasp_select_cap:
        caps["grasp_select"] = True
    if armd.grasp_select_exec_cap:
        caps["grasp_select_exec"] = True


def grasp_body_ok(body: dict[str, Any]) -> bool:
    """Validate REST/WS ``/api/v1/action/grasp`` body (labelled box or point-only click)."""
    label = body.get("label")
    if label is not None and not isinstance(label, str):
        return False
    box = body.get("box_norm")
    if box is not None:
        return isinstance(label, str) and isinstance(box, list) and len(box) == 4
    point = body.get("point_norm")
    return isinstance(point, list) and len(point) == 2 and body.get("strategy") in ("ibvs_mask", "ibvs")


def maybe_grasp_rest_reply(armd: Any, method: str, path: str, content: bytes) -> tuple[int, dict[str, Any]] | None:
    """Handle lease-free REST grasp routes (``/api/v1/grasp/measure`` and ``dry_run`` grasp)."""
    if method == "POST" and path == "/api/v1/grasp/measure" and armd.measure_route:
        armd.measure_bodies.append(json.loads(content) if content else None)
        if armd.measure_error is not None:
            status, code = armd.measure_error
            return status, {"error": code.lower(), "code": code, "message": code}
        req = armd.measure_bodies[-1] or {}
        label, min_score = req.get("label"), req.get("min_score", 0.3)
        reply = dict(armd.measure_reply)
        reply["detections"] = [  # armd filters by score and label (case-insensitive)
            d
            for d in armd.measure_reply.get("detections") or []
            if d["score"] >= min_score and (label is None or d["label"].lower() == label.lower())
        ]
        return 200, reply
    if method == "POST" and path == "/api/v1/action/grasp":
        body = json.loads(content or b"{}")
        if body.get("dry_run") is True:
            armd.rest_grasp_bodies.append(body)
            if not grasp_body_ok(body):
                return 400, {"code": "INVALID_COMMAND", "message": "invalid grasp request"}
            if body.get("task") in armd.unsupported_tasks:
                return 422, {"code": "TASK_UNSUPPORTED", "message": "TASK_UNSUPPORTED"}
            reply = (
                dict(armd.dry_run_reply)
                if armd.dry_run_reply is not None
                else {"reachable": True, "code": None, "message": None}
            )
            return 200, reply
    return None
