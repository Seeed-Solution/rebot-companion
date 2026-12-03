"""Grasp capability and REST helpers for :mod:`fake_armd`."""

from __future__ import annotations

import json
from typing import Any


def apply_grasp_caps(caps: dict[str, Any], armd: Any) -> None:
    """Populate ``grasp_tasks`` and ``grasp_backends`` capability fields on ``caps``."""
    if armd.grasp_tasks_cap:
        caps["grasp_tasks"] = True
    if armd.grasp_backends_cap is not None:
        caps["grasp_backends"] = list(armd.grasp_backends_cap)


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
        if body.get("dry_run"):
            reply = dict(armd.dry_run_reply) if armd.dry_run_reply is not None else {"reachable": True, "code": None, "message": None}
            return 200, reply
    return None
