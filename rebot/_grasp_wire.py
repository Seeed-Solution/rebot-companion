"""Grasp request body, capability, and dry-run reply helpers shared by :mod:`rebot.client` and :mod:`rebot.arm`."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from . import _http
from .detection import Detection, detection_evidence
from .errors import ArmCommandRejected, UnsupportedError
from .measure import GRASP_MULTIVIEW_CAPABILITY, resolve_measure_ref

TASK_UNSUPPORTED = "TASK_UNSUPPORTED"  # armd: arm planner or vision model/depth cannot serve task
_GRASP_STRATEGIES = ("legacy", "adaptive")


def validate_grasp_strategy(strategy: Any) -> str | None:
    """Validate optional grasp ``strategy`` (``None``, ``'legacy'``, or ``'adaptive'``)."""
    if strategy is None:
        return None
    if not isinstance(strategy, str) or strategy not in _GRASP_STRATEGIES:
        raise ValueError(f"strategy must be one of {_GRASP_STRATEGIES}, got {strategy!r}")
    return strategy


def validate_budget_ms(budget_ms: Any) -> int | None:
    """Validate optional ``budget_ms`` (``None`` or non-bool ``int``)."""
    if budget_ms is None:
        return None
    if isinstance(budget_ms, bool) or not isinstance(budget_ms, int):
        raise ValueError(f"budget_ms must be an int, got {type(budget_ms).__name__}")
    return budget_ms


def require_grasp_multiview_evidence(schema: Any) -> None:
    """Raise :class:`UnsupportedError` unless armd reports capability ``grasp_multiview_evidence``."""
    caps = getattr(schema, "capabilities", None)
    if not (isinstance(caps, dict) and caps.get(GRASP_MULTIVIEW_CAPABILITY) is True):
        raise UnsupportedError(
            f"Grasp multiview evidence needs an armd that reports capability '{GRASP_MULTIVIEW_CAPABILITY}'. "
            "Update rebot-armd.",
            code="UNSUPPORTED",
        )


def require_grasp_select(schema: Any) -> None:
    """Raise :class:`UnsupportedError` unless armd reports capability ``grasp_select: true``."""
    caps = getattr(schema, "capabilities", None)
    if not (isinstance(caps, dict) and caps.get("grasp_select") is True):
        raise UnsupportedError(
            "Adaptive grasp selection needs a 6-DOF armd that reports capability 'grasp_select'.",
            code="UNSUPPORTED",
        )


def require_grasp_select_exec(schema: Any) -> None:
    """Raise :class:`UnsupportedError` unless armd reports capability ``grasp_select_exec: true``."""
    caps = getattr(schema, "capabilities", None)
    if not (isinstance(caps, dict) and caps.get("grasp_select_exec") is True):
        raise UnsupportedError(
            "Live adaptive grasp execution needs a 6-DOF armd that reports capability 'grasp_select_exec'.",
            code="UNSUPPORTED",
        )


def adaptive_grasp_kw(
    strategy: str | None = None,
    evidence: dict | None = None,
    pose_preferences: dict | None = None,
    budget_ms: int | None = None,
) -> dict[str, Any]:
    """Forward Phase B adaptive fields only when set so legacy mock tests stay compatible."""
    kw: dict[str, Any] = {}
    if strategy is not None:
        kw["strategy"] = strategy
    if evidence is not None:
        kw["evidence"] = evidence
    if pose_preferences is not None:
        kw["pose_preferences"] = pose_preferences
    if budget_ms is not None:
        kw["budget_ms"] = budget_ms
    return kw


def unpack_grasp_call(
    method_name: str,
    target: Any,
    box: Sequence[float] | None,
    schema: Any,
    task: str | None,
    measure: Any,
    *,
    check_grasp_capability: bool = False,
    strategy: str | None = None,
    evidence: dict | None = None,
    pose_preferences: dict | None = None,
    budget_ms: int | None = None,
    require_exec: bool = False,
) -> tuple[str, tuple[float, ...], int | None, float | None, dict[str, Any]]:
    """Unpack ``Arm.grasp*`` arguments, validate adaptive args, check capabilities, and merge evidence."""
    strat = validate_grasp_strategy(strategy)
    budget = validate_budget_ms(budget_ms)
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
    if strat == "adaptive":
        (require_grasp_select_exec if require_exec else require_grasp_select)(schema)
    extra: dict[str, Any] = {}
    if measure is not None:
        require_grasp_multiview_evidence(schema)
        extra["measurement_ref"] = resolve_measure_ref(measure)
    merged: dict[str, Any] = {}
    if isinstance(target, Detection) and ((caps and caps.get("grasp_backends")) or strat == "adaptive"):
        ev = detection_evidence(target)
        if ev:
            merged.update(ev)
    if evidence is not None:
        merged.update(evidence)
    if merged:
        extra["evidence"] = merged
    if strat is not None:
        extra["strategy"] = strat
    if pose_preferences is not None:
        extra["pose_preferences"] = pose_preferences
    if budget is not None:
        extra["budget_ms"] = budget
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
    strategy: str | None = None,
    evidence: dict | None = None,
    measurement_ref: str | None = None,
    pose_preferences: dict | None = None,
    budget_ms: int | None = None,
    dry_run: bool = False,
    include_empty_overrides: bool = False,
    vec_fn: Callable[[Sequence[float], int, str], list[float]] | None = None,
) -> dict:
    """Build the ``/api/v1/action/grasp`` JSON payload for REST and WS calls."""
    strat = validate_grasp_strategy(strategy)
    budget = validate_budget_ms(budget_ms)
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
    if strat is not None:
        body["strategy"] = strat
    if evidence:
        body["evidence"] = dict(evidence)
    if measurement_ref is not None:
        ref = resolve_measure_ref(measurement_ref)
        if ref is not None:
            body["measurement_ref"] = ref
    if pose_preferences is not None:
        body["pose_preferences"] = dict(pose_preferences)
    if budget is not None:
        body["budget_ms"] = budget
    return body


def rest_grasp_dry_run_detail(
    client: Any,
    label: str,
    box_norm: Sequence[float],
    *,
    frame_id: int | None = None,
    ts_ms: float | None = None,
    overrides: dict | None = None,
    tag: str | None = None,
    timeout: float | None = None,
    task: str | None = None,
    strategy: str | None = None,
    evidence: dict | None = None,
    measurement_ref: str | None = None,
    pose_preferences: dict | None = None,
    budget_ms: int | None = None,
    json_dict_fn: Callable[[Any], dict],
) -> dict:
    """Execute REST grasp dry-run and return the full reply dict."""
    strat = validate_grasp_strategy(strategy)
    budget = validate_budget_ms(budget_ms)
    if task is not None or measurement_ref is not None or strat == "adaptive":
        schema = client.get_schema()
        if task is not None:
            schema.require_grasp_tasks()
        if strat == "adaptive":
            require_grasp_select(schema)
        if measurement_ref is not None:
            require_grasp_multiview_evidence(schema)
    body = build_grasp_body(
        label,
        box_norm,
        frame_id=frame_id,
        ts_ms=ts_ms,
        overrides=overrides,
        tag=tag,
        task=task,
        strategy=strat,
        evidence=evidence,
        measurement_ref=measurement_ref,
        pose_preferences=pose_preferences,
        budget_ms=budget,
        dry_run=True,
        include_empty_overrides=True,
    )
    try:
        data = client._post("/api/v1/action/grasp", json=body, timeout=timeout)
    except _http.HttpStatusError as exc:
        data = json_dict_fn(exc.response)
        if data.get("code") != TASK_UNSUPPORTED:
            raise
        msg = str(data.get("message") or data.get("task_reason") or "grasp task not supported")
        return {
            **data,
            "reachable": False,
            "code": TASK_UNSUPPORTED,
            "message": msg,
            "task_supported": False,
            "task_reason": data.get("task_reason") or data.get("message"),
        }
    return dict(data)


def _prepare_ws_grasp_body(
    session: Any,
    label: str,
    box_norm: Sequence[float],
    *,
    dry_run: bool,
    require_exec: bool,
    frame_id: int | None = None,
    ts_ms: float | None = None,
    overrides: dict | None = None,
    tag: str | None = None,
    task: str | None = None,
    strategy: str | None = None,
    evidence: dict | None = None,
    measurement_ref: str | None = None,
    pose_preferences: dict | None = None,
    budget_ms: int | None = None,
    vec_fn: Callable[[Sequence[float], int, str], list[float]],
) -> dict:
    strat = validate_grasp_strategy(strategy)
    budget = validate_budget_ms(budget_ms)
    if task is not None or strat == "adaptive" or measurement_ref is not None:
        schema = session.schema()
        if task is not None:
            schema.require_grasp_tasks()
        if strat == "adaptive":
            (require_grasp_select_exec if require_exec else require_grasp_select)(schema)
        if measurement_ref is not None:
            require_grasp_multiview_evidence(schema)
    return build_grasp_body(
        label,
        box_norm,
        frame_id=frame_id,
        ts_ms=ts_ms,
        overrides=overrides,
        tag=tag,
        task=task,
        strategy=strat,
        evidence=evidence,
        measurement_ref=measurement_ref,
        pose_preferences=pose_preferences,
        budget_ms=budget,
        dry_run=dry_run,
        vec_fn=vec_fn,
    )


def ws_grasp(
    session: Any,
    label: str,
    box_norm: Sequence[float],
    *,
    frame_id: int | None = None,
    ts_ms: float | None = None,
    overrides: dict | None = None,
    tag: str | None = None,
    timeout: float | None = None,
    task: str | None = None,
    strategy: str | None = None,
    evidence: dict | None = None,
    measurement_ref: str | None = None,
    pose_preferences: dict | None = None,
    budget_ms: int | None = None,
    vec_fn: Callable[[Sequence[float], int, str], list[float]],
) -> Any:
    """Execute ``/api/v1/action/grasp`` over WebSocket."""
    body = _prepare_ws_grasp_body(
        session,
        label,
        box_norm,
        dry_run=False,
        require_exec=True,
        frame_id=frame_id,
        ts_ms=ts_ms,
        overrides=overrides,
        tag=tag,
        task=task,
        strategy=strategy,
        evidence=evidence,
        measurement_ref=measurement_ref,
        pose_preferences=pose_preferences,
        budget_ms=budget_ms,
        vec_fn=vec_fn,
    )
    return session._action("/api/v1/action/grasp", body, 120.0 if timeout is None else timeout, legacy_wait=None)


def ws_grasp_dry_run_detail(
    session: Any,
    label: str,
    box_norm: Sequence[float],
    *,
    frame_id: int | None = None,
    ts_ms: float | None = None,
    overrides: dict | None = None,
    tag: str | None = None,
    timeout: float | None = None,
    task: str | None = None,
    strategy: str | None = None,
    evidence: dict | None = None,
    measurement_ref: str | None = None,
    pose_preferences: dict | None = None,
    budget_ms: int | None = None,
    vec_fn: Callable[[Sequence[float], int, str], list[float]],
) -> dict:
    """Check grasp reachability over WebSocket and return the full ack dict."""
    body = _prepare_ws_grasp_body(
        session,
        label,
        box_norm,
        dry_run=True,
        require_exec=False,
        frame_id=frame_id,
        ts_ms=ts_ms,
        overrides=overrides,
        tag=tag,
        task=task,
        strategy=strategy,
        evidence=evidence,
        measurement_ref=measurement_ref,
        pose_preferences=pose_preferences,
        budget_ms=budget_ms,
        vec_fn=vec_fn,
    )
    try:
        ack = session.command("/api/v1/action/grasp", body, timeout=timeout)
    except ArmCommandRejected as exc:
        if exc.code != TASK_UNSUPPORTED:
            raise
        return {
            "reachable": False,
            "code": TASK_UNSUPPORTED,
            "message": str(exc.raw.get("message") or "grasp task not supported"),
            "task_supported": False,
            "task_reason": exc.raw.get("message"),
        }
    return dict(ack)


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
