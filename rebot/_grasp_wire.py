"""Grasp request body and dry-run reply helpers shared by :mod:`rebot.client`."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from .detection import Detection, detection_evidence
from .errors import UnsupportedError
from .measure import GRASP_MULTIVIEW_CAPABILITY, resolve_measure_ref

TASK_UNSUPPORTED = "TASK_UNSUPPORTED"  # armd: arm planner or vision model/depth cannot serve task


def require_grasp_multiview_evidence(schema: Any) -> None:
    """Raise :class:`UnsupportedError` unless armd reports capability ``grasp_multiview_evidence``."""
    caps = getattr(schema, "capabilities", None)
    if not (isinstance(caps, dict) and caps.get(GRASP_MULTIVIEW_CAPABILITY) is True):
        raise UnsupportedError(
            f"Grasp multiview evidence needs an armd that reports capability '{GRASP_MULTIVIEW_CAPABILITY}'. "
            "Update rebot-armd.",
            code="UNSUPPORTED",
        )


def unpack_grasp_call(
    method_name: str,
    target: Any,
    box: Sequence[float] | None,
    schema: Any,
    task: str | None,
    measure: Any,
    *,
    check_grasp_capability: bool = False,
) -> tuple[str, tuple[float, ...], int | None, float | None, dict[str, Any]]:
    """Unpack ``Arm.grasp`` / ``Arm.grasp_dry_run`` arguments and check capabilities in legacy order."""
    if isinstance(target, Detection):
        label, box_norm, frame_id, ts_ms = target.label, target.box_norm, target.frame_id, target.ts_ms
    else:
        if box is None:
            raise ValueError(
                f"{method_name}(label) needs box=(x0, y0, x1, y1); or pass a detection from arm.detect()"
            )
        label, box_norm, frame_id, ts_ms = str(target), tuple(box), None, None
    caps = getattr(schema, "capabilities", None)
    if check_grasp_capability and caps and caps.get("grasp") is False:
        raise UnsupportedError(
            "this armd has no grasp action (needs a profile with kinematics, gripper and grasp setup)"
        )
    if task is not None:
        schema.require_grasp_tasks()
    extra: dict[str, Any] = {}
    if isinstance(target, Detection) and caps and caps.get("grasp_backends"):
        ev = detection_evidence(target)
        if ev:
            extra["evidence"] = ev
    if measure is not None:
        require_grasp_multiview_evidence(schema)
        extra["measurement_ref"] = resolve_measure_ref(measure)
    return label, box_norm, frame_id, ts_ms, extra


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
    measurement_ref: str | None = None,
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
    if measurement_ref is not None:
        ref = resolve_measure_ref(measurement_ref)
        if ref is not None:
            body["measurement_ref"] = ref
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
