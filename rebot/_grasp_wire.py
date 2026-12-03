"""Grasp request body and dry-run reply helpers shared by :mod:`rebot.client`."""

from __future__ import annotations

from typing import Callable, Sequence

TASK_UNSUPPORTED = "TASK_UNSUPPORTED"  # armd: arm planner or vision model/depth cannot serve task


def build_grasp_body(
    label: str,
    box_norm: Sequence[float],
    *,
    frame_id: int | None = None,
    ts_ms: float | None = None,
    overrides: dict | None = None,
    tag: str | None = None,
    task: str | None = None,
    evidence: dict | None = None,
    dry_run: bool = False,
    include_empty_overrides: bool = False,
    vec_fn: Callable[[Sequence[float], int, str], list[float]] | None = None,
) -> dict:
    """Build the ``/api/v1/action/grasp`` JSON payload for REST and WS calls."""
    body: dict = {
        "label": str(label),
        "box_norm": vec_fn(box_norm, 4, "box_norm") if vec_fn is not None else [float(v) for v in box_norm],
    }
    if dry_run:
        body["dry_run"] = True
    if frame_id is not None:
        body["frame_id"] = int(frame_id)
    if ts_ms is not None:
        body["ts_ms"] = float(ts_ms)
    if overrides is not None if include_empty_overrides else bool(overrides):
        body["overrides"] = dict(overrides)  # type: ignore[arg-type]
    if tag is not None:
        body["tag"] = str(tag)
    if task is not None:
        body["task"] = str(task)
    if evidence:
        body["evidence"] = dict(evidence)
    return body


def _dry_run_tuple(data: dict) -> tuple[bool, str | None, str | None]:
    """``(reachable, code, message)`` from a dry-run reply.

    Preserves an explicit server refusal ``code`` when ``reachable`` is false
    (e.g. ``DETECTION_UNAVAILABLE``, ``WORKSPACE_VIOLATION``); maps ``task_supported: false``
    to ``TASK_UNSUPPORTED`` only when the server reported no other refusal code (pinned
    1.6.3 top-down dry-run contract).
    """
    if data.get("reachable") is False and data.get("code"):
        return False, data["code"], data.get("message") or data.get("task_reason")
    if data.get("task_supported") is False:
        return False, TASK_UNSUPPORTED, data.get("task_reason") or data.get("message")
    return bool(data.get("reachable", False)), data.get("code"), data.get("message")
