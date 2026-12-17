"""Grasp request body, capability, and dry-run reply helpers shared by :mod:`rebot.client` and :mod:`rebot.arm`."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Callable, Sequence

from . import _http
from .detection import Detection, detection_evidence, detection_generation, make_generation
from .errors import ArmCommandRejected, UnsupportedError
from .measure import GRASP_MULTIVIEW_CAPABILITY, resolve_measure_ref

TASK_UNSUPPORTED = "TASK_UNSUPPORTED"  # armd: arm planner or vision model/depth cannot serve task
MAX_BUDGET_MS = 10000
_GRASP_STRATEGIES = ("legacy", "adaptive", "ibvs_mask", "ibvs")
_APPROACH_SIDES = ("any", "outward", "inward", "lateral")
_PREF_KEYS = frozenset({"vertical_weight", "approach_side", "preferred_max_tilt_deg", "hard"})
_IBVS_STRATEGIES = ("ibvs_mask", "ibvs")
_POINT_ONLY_UNSUPPORTED_MSG = (
    "point_norm needs the ibvs_mask grasp backend, which this armd does not advertise as available; "
    "pass box=... or a detection"
)


def _grasp_backends(schema: Any) -> list:
    caps = getattr(schema, "capabilities", None)
    backends = caps.get("grasp_backends") if isinstance(caps, dict) else None
    return backends if isinstance(backends, list) else []


def _find_grasp_backend(backends: list, strategy: str) -> dict | None:
    name = {"legacy": "top_down", "ibvs": "ibvs_mask"}.get(strategy, strategy)
    return next((entry for entry in backends if isinstance(entry, dict) and entry.get("name") == name), None)


def _wire_grasp_strategy(strategy: str) -> str:
    """Map advertised backend names/aliases to the wire strategy spelling armd accepts."""
    return {"top_down": "legacy", "ibvs": "ibvs_mask"}.get(strategy, strategy)


def validate_grasp_strategy(strategy: Any, schema: Any = None) -> str | None:
    """Accept built-in strategies and exact backend names advertised by armd."""
    if strategy is None:
        return None
    if (
        isinstance(strategy, str)
        and strategy
        and (strategy in _GRASP_STRATEGIES or _find_grasp_backend(_grasp_backends(schema), strategy) is not None)
    ):
        return strategy
    raise ValueError(
        f"strategy must be one of {_GRASP_STRATEGIES} or an advertised grasp_backends plugin, got {strategy!r}"
    )


def require_grasp_backend(schema: Any, strategy: str) -> None:
    """Check backend availability in ``capabilities.grasp_backends``."""
    caps = getattr(schema, "capabilities", None)
    has_backends_cap = isinstance(caps, dict) and "grasp_backends" in caps
    if strategy in ("legacy", "adaptive") and not has_backends_cap:
        return  # Older armd without grasp_backends retains its existing capability checks.
    backends = _grasp_backends(schema)
    if not backends:
        raise UnsupportedError(
            f"grasp strategy '{strategy}' requires armd capabilities.grasp_backends to advertise it as available"
        )
    entry = _find_grasp_backend(backends, strategy)
    if entry is None:
        raise UnsupportedError(f"grasp strategy '{strategy}' is not advertised in armd capabilities.grasp_backends")
    if entry.get("available") is not True:
        raise UnsupportedError(entry.get("reason") or f"grasp strategy '{strategy}' is unavailable")


def _resolve_point_only_strategy(strat: Any, schema: Any) -> str:
    """Validate and resolve the strategy for point-only grasps (no box_norm/detection)."""
    if strat is not None and strat not in _IBVS_STRATEGIES:
        raise ValueError(
            f"point_norm without box_norm/detection requires strategy 'ibvs_mask' (or None), got {strat!r}"
        )
    try:
        require_grasp_backend(schema, "ibvs_mask" if strat is None else strat)
    except UnsupportedError as exc:
        if strat is None:
            raise UnsupportedError(_POINT_ONLY_UNSUPPORTED_MSG) from exc
        raise UnsupportedError(f"{_POINT_ONLY_UNSUPPORTED_MSG} ({exc.message})") from exc
    return "ibvs_mask"


def validate_generation(generation: Any) -> dict[str, Any] | None:
    """Validate optional ``generation`` (``{"instance_id": str, "frame_seq": int}``)."""
    if generation is None:
        return None
    gen = (
        make_generation(generation.get("instance_id"), generation.get("frame_seq"))
        if isinstance(generation, dict)
        else None
    )
    if gen is None:
        raise ValueError('generation must be {"instance_id": str, "frame_seq": int} (from arm.detect())')
    return gen


def validate_point_norm(point_norm: Any) -> list[float] | None:
    """Return a normalized image point as two JSON numbers."""
    if point_norm is None:
        return None
    if (
        not isinstance(point_norm, Sequence)
        or isinstance(point_norm, (str, bytes, bytearray))
        or len(point_norm) != 2
        or not all(isinstance(v, Real) and not isinstance(v, bool) and 0 <= v <= 1 for v in point_norm)
    ):
        raise ValueError("point_norm must contain two finite numbers in [0, 1]")
    return [float(v) for v in point_norm]


def _grasp_target(
    label: Any,
    box: Sequence[float] | None,
    point: list[float] | None,
    method_name: str = "grasp",
) -> tuple[str | None, Sequence[float] | None]:
    if box is None:
        if point is None:
            raise ValueError(
                f"{method_name}(label) needs box=(x0, y0, x1, y1), point_norm=(u, v), or a detection from arm.detect()"
            )
        return (None if label is None else str(label)), None
    if label is None:
        if point is None:
            raise ValueError(f"{method_name} needs a label when only a box is supplied")
        label = "object"
    return str(label), box


def validate_budget_ms(budget_ms: Any) -> int | None:
    """Validate optional ``budget_ms`` (``None`` or non-bool ``int`` in ``[1, 10000]``)."""
    if budget_ms is None:
        return None
    if isinstance(budget_ms, bool) or not isinstance(budget_ms, int) or not (1 <= budget_ms <= MAX_BUDGET_MS):
        raise ValueError(f"budget_ms must be an int in [1, {MAX_BUDGET_MS}], got {budget_ms!r}")
    return budget_ms


def _check_finite_range(val: Any, name: str, lo: float, hi: float) -> Any:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number in [{lo}, {hi}], got {val!r}")
    if not (lo <= float(val) <= hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {val!r}")
    return val


def validate_pose_preferences(pose_preferences: Any) -> dict | None:
    """Validate optional ``pose_preferences`` against armd's ``grasp_select`` schema."""
    if pose_preferences is None:
        return None
    if not isinstance(pose_preferences, dict):
        raise ValueError(f"pose_preferences must be a dict, got {type(pose_preferences).__name__}")
    unknown = sorted(str(k) for k in pose_preferences if k not in _PREF_KEYS)
    if unknown:
        raise ValueError(f"pose_preferences has unknown key(s): {', '.join(unknown)}")
    out = dict(pose_preferences)
    if out.get("vertical_weight") is not None:
        _check_finite_range(out["vertical_weight"], "pose_preferences.vertical_weight", 0.0, 2.0)
    if out.get("approach_side") is not None:
        side = out["approach_side"]
        if not isinstance(side, str) or side not in _APPROACH_SIDES:
            raise ValueError(f"pose_preferences.approach_side must be one of {_APPROACH_SIDES}, got {side!r}")
    if out.get("preferred_max_tilt_deg") is not None:
        _check_finite_range(out["preferred_max_tilt_deg"], "pose_preferences.preferred_max_tilt_deg", 0.0, 90.0)
    if out.get("hard") is not None:
        hard = out["hard"]
        if not isinstance(hard, dict):
            raise ValueError(f"pose_preferences.hard must be a dict, got {type(hard).__name__}")
        unknown_hard = sorted(str(k) for k in hard if k != "max_tilt_deg")
        if unknown_hard:
            raise ValueError(f"pose_preferences.hard has unknown key(s): {', '.join(unknown_hard)}")
        hard_copy = dict(hard)
        if hard_copy.get("max_tilt_deg") is not None:
            _check_finite_range(hard_copy["max_tilt_deg"], "pose_preferences.hard.max_tilt_deg", 0.0, 90.0)
        out["hard"] = hard_copy
    return out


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


def _adaptive_backend_available(caps: Any) -> bool:
    backends = caps.get("grasp_backends") if isinstance(caps, dict) else None
    if not isinstance(backends, list):
        return False
    return any(
        isinstance(entry, dict) and entry.get("name") == "adaptive" and entry.get("available") is True
        for entry in backends
    )


def require_grasp_select_controls(schema: Any, *, require_exec: bool) -> None:
    """Raise :class:`UnsupportedError` unless armd advertises adaptive ``pose_preferences`` / ``budget_ms``."""
    caps = getattr(schema, "capabilities", None)
    if isinstance(caps, dict):
        if require_exec:
            if caps.get("grasp_select_exec") is True or (
                caps.get("grasp_select") is not True
                and "grasp_select_exec" not in caps
                and _adaptive_backend_available(caps)
            ):
                return
        elif caps.get("grasp_select") is True or ("grasp_select" not in caps and _adaptive_backend_available(caps)):
            return
    if require_exec:
        raise UnsupportedError(
            "Live pose_preferences and budget_ms require a 6-DOF armd that reports 'grasp_select_exec' "
            "or an available 'adaptive' grasp backend.",
            code="UNSUPPORTED",
        )
    raise UnsupportedError(
        "pose_preferences and budget_ms require an armd that reports 'grasp_select' "
        "or an available 'adaptive' grasp backend.",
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
    generation: dict | None = None,
    point_norm: Sequence[float] | None = None,
) -> tuple[str | None, tuple[float, ...] | None, int | None, float | None, dict[str, Any]]:
    """Unpack ``Arm.grasp*`` arguments, validate adaptive args, check capabilities, and merge evidence."""
    prefs = validate_pose_preferences(pose_preferences)
    budget = validate_budget_ms(budget_ms)
    point = validate_point_norm(point_norm)
    point_only = not isinstance(target, Detection) and box is None and point is not None
    if point_only:
        strat = _resolve_point_only_strategy(strategy, schema)
    else:
        strat = validate_grasp_strategy(strategy, schema=schema)
        if strat is not None:
            require_grasp_backend(schema, strat)
    if isinstance(target, Detection):
        label, box_norm, frame_id, ts_ms = target.label, target.box_norm, target.frame_id, target.ts_ms
    else:
        label, raw_box = _grasp_target(target, box, point, method_name)
        box_norm = tuple(raw_box) if raw_box is not None else None
        frame_id, ts_ms = None, None
    caps = getattr(schema, "capabilities", None)
    if check_grasp_capability and caps and caps.get("grasp") is False:
        raise UnsupportedError(
            "this armd has no grasp action (needs a profile with kinematics, gripper and grasp setup)"
        )
    if task is not None:
        schema.require_grasp_tasks()
    if strat == "adaptive":
        (require_grasp_select_exec if require_exec else require_grasp_select)(schema)
    elif prefs is not None or budget is not None:
        require_grasp_select_controls(schema, require_exec=require_exec)
    extra: dict[str, Any] = {}
    if point is not None:
        extra["point_norm"] = point
    if measure is not None:
        require_grasp_multiview_evidence(schema)
        extra["measurement_ref"] = resolve_measure_ref(measure)
    if generation is not None:
        gen = validate_generation(generation)
        own = detection_generation(target) if isinstance(target, Detection) else None
        if own is not None and own != gen:
            raise ValueError(
                f"generation={gen!r} conflicts with the detection's own camera generation {own!r}; "
                "pass one of them (equal values are fine)"
            )
        extra["generation"] = gen
    elif isinstance(target, Detection):
        gen = detection_generation(target)
        if gen is not None:
            extra["generation"] = gen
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
        extra["strategy"] = _wire_grasp_strategy(strat)
    if prefs is not None:
        extra["pose_preferences"] = prefs
    if budget is not None:
        extra["budget_ms"] = budget
    return label, box_norm, frame_id, ts_ms, extra


def build_grasp_body(
    label: str | None = None,
    box_norm: Sequence[float] | None = None,
    *,
    frame_id: int | None = None,
    ts_ms: float | None = None,
    generation: dict | None = None,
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
    point_norm: Sequence[float] | None = None,
    schema: Any = None,
) -> dict:
    """Build the ``/api/v1/action/grasp`` JSON payload for REST and WS calls."""
    prefs = validate_pose_preferences(pose_preferences)
    budget = validate_budget_ms(budget_ms)
    point = validate_point_norm(point_norm)
    gen = validate_generation(generation)
    point_only = box_norm is None and point is not None
    if point_only:
        strat = _resolve_point_only_strategy(strategy, schema)
    else:
        strat = validate_grasp_strategy(strategy, schema=schema)
        if strat is not None:
            require_grasp_backend(schema, strat)
    label, box_norm = _grasp_target(label, box_norm, point)
    body: dict = {}
    if label is not None:
        body["label"] = label
    if box_norm is not None:
        body["box_norm"] = vec_fn(box_norm, 4, "box_norm") if vec_fn is not None else [float(v) for v in box_norm]
    if point is not None:
        body["point_norm"] = point
    if dry_run:
        body["dry_run"] = True
    if frame_id is not None:
        body["frame_id"] = int(frame_id)
    if ts_ms is not None:
        body["ts_ms"] = float(ts_ms)
    if gen is not None:
        body["generation"] = gen
    if overrides is not None if include_empty_overrides else bool(overrides):
        body["overrides"] = dict(overrides)  # type: ignore[arg-type]
    if tag is not None:
        body["tag"] = str(tag)
    if task is not None:
        body["task"] = str(task)
    if strat is not None:
        body["strategy"] = _wire_grasp_strategy(strat)
    if evidence:
        body["evidence"] = dict(evidence)
    if measurement_ref is not None:
        ref = resolve_measure_ref(measurement_ref)
        if ref is not None:
            body["measurement_ref"] = ref
    if prefs is not None:
        body["pose_preferences"] = prefs
    if budget is not None:
        body["budget_ms"] = budget
    return body


def rest_grasp_dry_run_detail(
    client: Any,
    label: str | None,
    box_norm: Sequence[float] | None,
    *,
    frame_id: int | None = None,
    ts_ms: float | None = None,
    generation: dict | None = None,
    overrides: dict | None = None,
    tag: str | None = None,
    timeout: float | None = None,
    task: str | None = None,
    strategy: str | None = None,
    evidence: dict | None = None,
    measurement_ref: str | None = None,
    pose_preferences: dict | None = None,
    budget_ms: int | None = None,
    point_norm: Sequence[float] | None = None,
    json_dict_fn: Callable[[Any], dict],
) -> dict:
    """Execute REST grasp dry-run and return the full reply dict."""
    body = _prepare_grasp_body(
        client.get_schema,
        label,
        box_norm,
        frame_id=frame_id,
        ts_ms=ts_ms,
        generation=generation,
        overrides=overrides,
        tag=tag,
        task=task,
        strategy=strategy,
        evidence=evidence,
        measurement_ref=measurement_ref,
        pose_preferences=pose_preferences,
        budget_ms=budget_ms,
        point_norm=point_norm,
        dry_run=True,
        include_empty_overrides=True,
    )
    try:
        data = client._post("/api/v1/action/grasp", json=body, timeout=timeout)
    except _http.HttpStatusError as exc:
        data = json_dict_fn(exc.response)
        if data.get("code") != TASK_UNSUPPORTED:
            raise
        raw_msg = data.get("message")
        raw_reason = data.get("task_reason")
        return {
            **data,
            "reachable": False,
            "code": TASK_UNSUPPORTED,
            "message": raw_msg if raw_msg is not None else raw_reason,
            "task_supported": False,
            "task_reason": raw_reason if raw_reason is not None else raw_msg,
        }
    return dict(data)


def _prepare_grasp_body(
    get_schema: Callable[[], Any],
    label: str | None,
    box_norm: Sequence[float] | None,
    *,
    dry_run: bool,
    frame_id: int | None = None,
    ts_ms: float | None = None,
    generation: dict | None = None,
    overrides: dict | None = None,
    tag: str | None = None,
    task: str | None = None,
    strategy: str | None = None,
    evidence: dict | None = None,
    measurement_ref: str | None = None,
    pose_preferences: dict | None = None,
    budget_ms: int | None = None,
    point_norm: Sequence[float] | None = None,
    include_empty_overrides: bool = False,
    vec_fn: Callable[[Sequence[float], int, str], list[float]] | None = None,
) -> dict:
    # Only an unfamiliar name needs discovery before local argument validation.
    gen = validate_generation(generation)
    point = validate_point_norm(point_norm)
    prefs = validate_pose_preferences(pose_preferences)
    budget = validate_budget_ms(budget_ms)
    point_only = box_norm is None and point is not None
    if point_only:
        if strategy is not None and strategy not in _IBVS_STRATEGIES:
            raise ValueError(
                f"point_norm without box_norm/detection requires strategy 'ibvs_mask' (or None), got {strategy!r}"
            )
        schema = get_schema()
        strat = _resolve_point_only_strategy(strategy, schema)
    else:
        schema = None
        if isinstance(strategy, str) and strategy and strategy not in _GRASP_STRATEGIES:
            schema = get_schema()
        strat = validate_grasp_strategy(strategy, schema=schema)
    has_select_controls = prefs is not None or budget is not None
    if task is not None or strat is not None or point_only or measurement_ref is not None or has_select_controls:
        if schema is None:
            schema = get_schema()
        if task is not None:
            schema.require_grasp_tasks()
        if strat == "adaptive":
            (require_grasp_select if dry_run else require_grasp_select_exec)(schema)
        elif has_select_controls:
            require_grasp_select_controls(schema, require_exec=not dry_run)
        if measurement_ref is not None:
            require_grasp_multiview_evidence(schema)
    return build_grasp_body(
        label,
        box_norm,
        frame_id=frame_id,
        ts_ms=ts_ms,
        generation=gen,
        overrides=overrides,
        tag=tag,
        task=task,
        strategy=strat,
        evidence=evidence,
        measurement_ref=measurement_ref,
        pose_preferences=prefs,
        budget_ms=budget,
        point_norm=point,
        schema=schema,
        dry_run=dry_run,
        include_empty_overrides=include_empty_overrides,
        vec_fn=vec_fn,
    )


def ws_grasp(
    session: Any,
    label: str | None,
    box_norm: Sequence[float] | None,
    *,
    frame_id: int | None = None,
    ts_ms: float | None = None,
    generation: dict | None = None,
    overrides: dict | None = None,
    tag: str | None = None,
    timeout: float | None = None,
    task: str | None = None,
    strategy: str | None = None,
    evidence: dict | None = None,
    measurement_ref: str | None = None,
    pose_preferences: dict | None = None,
    budget_ms: int | None = None,
    point_norm: Sequence[float] | None = None,
    vec_fn: Callable[[Sequence[float], int, str], list[float]],
) -> Any:
    """Execute ``/api/v1/action/grasp`` over WebSocket."""
    body = _prepare_grasp_body(
        session.schema,
        label,
        box_norm,
        dry_run=False,
        frame_id=frame_id,
        ts_ms=ts_ms,
        generation=generation,
        overrides=overrides,
        tag=tag,
        task=task,
        strategy=strategy,
        evidence=evidence,
        measurement_ref=measurement_ref,
        pose_preferences=pose_preferences,
        budget_ms=budget_ms,
        point_norm=point_norm,
        vec_fn=vec_fn,
    )
    return session._action("/api/v1/action/grasp", body, 120.0 if timeout is None else timeout, legacy_wait=None)


def ws_grasp_dry_run_detail(
    session: Any,
    label: str | None,
    box_norm: Sequence[float] | None,
    *,
    frame_id: int | None = None,
    ts_ms: float | None = None,
    generation: dict | None = None,
    overrides: dict | None = None,
    tag: str | None = None,
    timeout: float | None = None,
    task: str | None = None,
    strategy: str | None = None,
    evidence: dict | None = None,
    measurement_ref: str | None = None,
    pose_preferences: dict | None = None,
    budget_ms: int | None = None,
    point_norm: Sequence[float] | None = None,
    vec_fn: Callable[[Sequence[float], int, str], list[float]],
) -> dict:
    """Check grasp reachability over WebSocket and return the full ack dict."""
    body = _prepare_grasp_body(
        session.schema,
        label,
        box_norm,
        dry_run=True,
        frame_id=frame_id,
        ts_ms=ts_ms,
        generation=generation,
        overrides=overrides,
        tag=tag,
        task=task,
        strategy=strategy,
        evidence=evidence,
        measurement_ref=measurement_ref,
        pose_preferences=pose_preferences,
        budget_ms=budget_ms,
        point_norm=point_norm,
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
