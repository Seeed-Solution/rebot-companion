"""SDK-side grasp search over existing, already-fenced armd actions.

Standard library only (Python >= 3.8). Visits a bounded sequence of views (the current view
when still, ``inspect`` if saved, then ``scan*`` or user-supplied saved poses), verifies
post-motion frame freshness against ``frame_id``, ``instance_id`` and ``age_ms``, ranks all
views globally by full visibility (>2% border margin) then score then visit order, revisits
the winning pose (verifying joint-pose identity before comparing boxes) and reacquires by
IoU >= 0.5 when needed, then runs :meth:`Arm.grasp`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .client import ActionResult, _checked_finite_float, _strict_int
from .detection import Detection, parse_detections
from .errors import ArmFaultError, MotionTimeout, UnsupportedError

CURRENT_VIEW = "<current>"
INSPECT_POSE = "inspect"
SCAN_POSE_PREFIX = "scan"
MIN_SPEED_SCALE = 0.1
MAX_SPEED_SCALE = 0.5
BORDER_MARGIN = 0.02
_BORDER_EPS = 1e-9
REACQUIRE_IOU_THRESHOLD = 0.5
_IOU_EPS = 1e-9
REACQUIRE_POSE_TOL_RAD = 0.02
DEFAULT_DETECT_WAIT_MS = 2500
_AGE_ROUNDING_MS = 1.0

# Module-level clock hook so tests can drive deadlines and frame age deterministically.
_monotonic: Callable[[], float] = time.monotonic


@dataclass
class GraspSearchResult:
    """Outcome of :meth:`rebot.Arm.grasp_search`.

    ``visited`` records each inspected view as ``{pose, n_matches, best_score, full_view}``.
    ``code`` is ``None`` when grasp completed, ``"TARGET_NOT_FOUND"`` when no view matched,
    or ``"TARGET_AMBIGUOUS"`` when the winning object could not be uniquely reacquired.
    """

    holding: bool
    visited: List[Dict[str, Any]] = field(default_factory=list)
    winner: Optional[str] = None
    grasp: Optional[ActionResult] = None
    code: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        grasp_action = (
            self.grasp.action.to_dict() if (self.grasp is not None and self.grasp.action is not None) else None
        )
        return {
            "holding": self.holding,
            "visited": [dict(v) for v in self.visited],
            "winner": self.winner,
            "grasp": grasp_action,
            "code": self.code,
        }


@dataclass
class GraspSearchDryRunResult:
    """Outcome of :meth:`rebot.Arm.grasp_search_dry_run` (no motion)."""

    reachable: bool
    code: Optional[str] = None
    message: Optional[str] = None
    views: List[str] = field(default_factory=list)
    visited: List[Dict[str, Any]] = field(default_factory=list)
    winner: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reachable": self.reachable,
            "code": self.code,
            "message": self.message,
            "views": list(self.views),
            "visited": [dict(v) for v in self.visited],
            "winner": self.winner,
        }


@dataclass(frozen=True)
class _PlannedView:
    name: str
    is_current: bool


@dataclass
class _FreshState:
    frame_id: Optional[int] = None
    instance_id: Optional[str] = None


def _opt_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    return None


def _opt_nonneg_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) and f >= 0.0 else None


def is_full_view(box_norm: Sequence[float], margin: float = BORDER_MARGIN) -> bool:
    """True when ``box_norm`` stays strictly more than ``margin`` (default 2%) inside all borders."""
    x0, y0, x1, y1 = box_norm
    lo = margin + _BORDER_EPS
    hi = (1.0 - margin) - _BORDER_EPS
    return x0 > lo and y0 > lo and x1 < hi and y1 < hi


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Axis-aligned Intersection over Union of two ``(x0, y0, x1, y1)`` boxes."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _is_still(status: Any) -> bool:
    if getattr(status, "safety_state", None) == "Moving":
        return False
    action = getattr(status, "action", None)
    if action is not None and getattr(action, "state", None) == "running":
        return False
    return True


def _validate_args(
    label: str,
    poses: Optional[Sequence[str]],
    speed_scale: float,
    min_score: float,
    max_poses: int,
    timeout_s: Optional[float],
) -> Tuple[str, Optional[List[str]], float, float, int, Optional[float]]:
    if not isinstance(label, str) or not label.strip():
        raise ValueError("label must be a non-empty string")
    clean_label = label.strip()

    clean_poses: Optional[List[str]] = None
    if poses is not None:
        if isinstance(poses, (str, bytes)):
            raise ValueError("poses must be a sequence of pose names, not a string")
        clean_poses = []
        for idx, p in enumerate(poses):
            if not isinstance(p, str) or not p.strip():
                raise ValueError(f"poses[{idx}] must be a non-empty string")
            clean_poses.append(p)

    sp = _checked_finite_float(speed_scale, "speed_scale")
    if sp < MIN_SPEED_SCALE or sp > MAX_SPEED_SCALE:
        raise ValueError(
            f"speed_scale must be within {MIN_SPEED_SCALE}..{MAX_SPEED_SCALE} for grasp_search, got {speed_scale!r}"
        )

    ms = _checked_finite_float(min_score, "min_score")
    if not (0.0 <= ms <= 1.0):
        raise ValueError(f"min_score must be within 0.0..1.0, got {min_score!r}")

    mp = _strict_int(max_poses, "max_poses")
    if mp < 1:
        raise ValueError(f"max_poses must be >= 1, got {max_poses!r}")

    ts = _checked_finite_float(timeout_s, "timeout_s", positive=True) if timeout_s is not None else None
    return clean_label, clean_poses, sp, ms, mp, ts


def _check_capabilities(arm: Any, task: Optional[str]) -> None:
    schema = getattr(arm, "schema", None)
    caps = getattr(schema, "capabilities", None) if schema is not None else None
    if isinstance(caps, dict) and caps.get("grasp") is False:
        raise UnsupportedError(
            "this armd has no grasp action (needs a profile with kinematics, gripper and grasp setup)"
        )
    if task is not None and schema is not None:
        schema.require_grasp_tasks()


def plan_search_views(
    status: Any,
    saved_poses: Sequence[Dict[str, Any]],
    poses: Optional[Sequence[str]],
    max_poses: int,
) -> List[_PlannedView]:
    """Build the ordered, deduplicated view list capped at ``max_poses``."""
    saved_names = [
        p["name"]
        for p in saved_poses
        if isinstance(p, dict) and isinstance(p.get("name"), str) and p["name"]
    ]
    saved_set = set(saved_names)

    views: List[_PlannedView] = []
    if _is_still(status):
        views.append(_PlannedView(name=CURRENT_VIEW, is_current=True))

    seen_saved: set[str] = set()
    if INSPECT_POSE in saved_set:
        views.append(_PlannedView(name=INSPECT_POSE, is_current=False))
        seen_saved.add(INSPECT_POSE)

    tail = sorted(n for n in saved_names if n.startswith(SCAN_POSE_PREFIX)) if poses is None else list(poses)
    for name in tail:
        if name not in seen_saved:
            seen_saved.add(name)
            views.append(_PlannedView(name=name, is_current=False))

    return views[:max_poses]


def _feed(arm: Any) -> None:
    feed_fn = getattr(arm, "feed", None)
    if callable(feed_fn):
        feed_fn()


def _check_deadline(deadline: Optional[float], timeout_s: Optional[float]) -> Optional[float]:
    if deadline is None:
        return None
    remaining = deadline - _monotonic()
    if remaining <= 0.0:
        raise MotionTimeout(f"grasp_search exceeded timeout_s ({timeout_s:g} s)")
    return remaining


def _check_cancel(cancel_check: Optional[Callable[[], None]]) -> None:
    if cancel_check is not None:
        cancel_check()


def _run_guarded(arm: Any, fn: Callable[[], Any]) -> Any:
    runner = getattr(arm, "_run", None)
    return runner(fn) if callable(runner) else fn()


def _arm_positions(arm: Any, status: Any = None) -> List[float]:
    st = status if status is not None else arm.state()
    return [float(v) for v in (getattr(st, "positions", None) or [])]


def _same_camera_pose(expected: Sequence[float], actual: Sequence[float], schema: Any) -> bool:
    """Verify arm joints (excluding gripper) match within ``REACQUIRE_POSE_TOL_RAD`` (fail-closed if empty)."""
    if not expected or not actual or len(expected) != len(actual):
        return False
    gripper_idx = getattr(schema, "gripper_joint", None)
    for i, (e, a) in enumerate(zip(expected, actual)):
        if isinstance(gripper_idx, int) and i == gripper_idx:
            continue
        if abs(e - a) > REACQUIRE_POSE_TOL_RAD:
            return False
    return True


def _detect_fresh(
    arm: Any,
    label: str,
    min_score: float,
    fresh: _FreshState,
    deadline: Optional[float],
    timeout_s: Optional[float],
    *,
    after_motion: bool,
    cancel_check: Optional[Callable[[], None]] = None,
) -> List[Detection]:
    """Run one fresh detection; discard stale/unproven frames and retry once.

    Freshness rules (verified against ``DetectionClient.detect_once`` and armd's
    ``/api/v1/detection/trigger`` + ``/api/v1/detection/latest`` proxy):
    - ``timeout`` / ``success is False`` is stale (fallback ``latest`` can echo cached boxes).
    - On native trigger (``trigger_supported is not False``): upstream ``POST /api/trigger``
      captures after the call; also check ``frame_id > floor_fid`` within the same
      ``instance_id`` (resetting on detector restart) and per-attempt ``age_ms``.
    - On legacy fallback (``trigger_supported is False``) after motion: ``latest`` cannot prove
      post-motion capture on attempt 0 even with ``age_ms`` (response delay can hide a pre-move
      capture), so attempt 0 establishes a baseline ``(instance_id, frame_id)`` and attempt 1
      must return a strictly newer ``frame_id`` on the same ``instance_id`` (and valid ``age_ms``
      if present); missing baseline or instance change fails closed (returns ``[]``).
    """
    floor_fid = fresh.frame_id
    floor_inst = fresh.instance_id
    legacy_baseline_fid: Optional[int] = None
    legacy_baseline_inst: Optional[str] = None
    label_low = label.lower()

    for attempt in range(2):
        _check_cancel(cancel_check)
        remaining = _check_deadline(deadline, timeout_s)
        wait_ms = DEFAULT_DETECT_WAIT_MS
        if remaining is not None:
            wait_ms = min(DEFAULT_DETECT_WAIT_MS, max(1, int(remaining * 1000.0)))

        attempt_start = _monotonic()
        res = _run_guarded(arm, lambda w=wait_ms: arm.detector.detect_once(wait_ms=w, pipelines=["yolo"]))
        t_recv = _monotonic()
        _check_cancel(cancel_check)
        _check_deadline(deadline, timeout_s)

        raw = res.get("raw") if isinstance(res, dict) and isinstance(res.get("raw"), dict) else {}
        timed_out = bool(res.get("timeout")) or raw.get("success") is False
        frame_id = _opt_int(res.get("frame_id"))
        if frame_id is None:
            frame_id = _opt_int(raw.get("frame_id"))
        inst_raw = raw.get("instance_id")
        inst_id = inst_raw if isinstance(inst_raw, str) and inst_raw else None
        age_ms = _opt_nonneg_float(raw.get("age_ms"))

        instance_changed = inst_id is not None and floor_inst is not None and inst_id != floor_inst
        if instance_changed:
            floor_fid = None
            fresh.frame_id = None
            fresh.instance_id = inst_id
        elif inst_id is not None and fresh.instance_id is None:
            fresh.instance_id = inst_id

        if frame_id is not None:
            fresh.frame_id = frame_id if fresh.frame_id is None else max(fresh.frame_id, frame_id)

        elapsed_ms = max(0.0, (t_recv - attempt_start) * 1000.0)
        legacy_fallback = getattr(arm.detector, "trigger_supported", None) is False
        age_stale = age_ms is not None and age_ms > elapsed_ms + _AGE_ROUNDING_MS

        if legacy_fallback and after_motion:
            if attempt == 0:
                if not timed_out and frame_id is not None:
                    legacy_baseline_fid = frame_id
                    legacy_baseline_inst = inst_id
                floor_inst = fresh.instance_id
                continue
            same_base_inst = legacy_baseline_inst is not None and inst_id == legacy_baseline_inst
            if (
                timed_out
                or age_stale
                or legacy_baseline_fid is None
                or frame_id is None
                or not same_base_inst
                or frame_id <= legacy_baseline_fid
            ):
                return []
        else:
            fid_stale = floor_fid is not None and frame_id is not None and frame_id <= floor_fid
            if timed_out or fid_stale or age_stale:
                if attempt == 0:
                    if frame_id is not None:
                        floor_fid = frame_id if floor_fid is None else max(floor_fid, frame_id)
                    floor_inst = fresh.instance_id
                    continue
                return []

        out: List[Detection] = []
        for det in parse_detections(res.get("raw")):
            if det.score < min_score or det.label.lower() != label_low:
                continue
            det.frame_id = frame_id
            det.ts_ms = res.get("ts_ms")
            out.append(det)
        out.sort(key=lambda d: -d.score)
        return out

    return []  # pragma: no cover


def _best_in_view(dets: Sequence[Detection]) -> Tuple[Detection, bool]:
    best = max(dets, key=lambda d: (1 if is_full_view(d.box_norm) else 0, d.score))
    return best, is_full_view(best.box_norm)


def _visit_record(pose_name: str, dets: Sequence[Detection]) -> Tuple[Dict[str, Any], Optional[Detection], bool]:
    if not dets:
        return {"pose": pose_name, "n_matches": 0, "best_score": None, "full_view": False}, None, False
    best, full = _best_in_view(dets)
    return (
        {"pose": pose_name, "n_matches": len(dets), "best_score": float(best.score), "full_view": full},
        best,
        full,
    )


def _revisit_start_pose(
    arm: Any,
    start_positions: Sequence[float],
    speed_scale: float,
    deadline: Optional[float],
    timeout_s: Optional[float],
    cancel_check: Optional[Callable[[], None]] = None,
) -> bool:
    """Return to the unnamed start joint pose through armd's fenced quintic joint move.

    Returns False (without commanding motion) when current joint feedback is missing or incomplete.
    """
    target = [float(v) for v in start_positions]
    cur_pos = _arm_positions(arm)
    _check_cancel(cancel_check)
    remaining = _check_deadline(deadline, timeout_s)
    if not cur_pos or len(cur_pos) != len(target):
        return False

    schema = getattr(arm, "schema", None)
    gripper_idx = getattr(schema, "gripper_joint", None)
    if isinstance(gripper_idx, int) and 0 <= gripper_idx < len(target):
        target[gripper_idx] = float(cur_pos[gripper_idx])

    limits = getattr(schema, "limits", None) or []
    duration = 0.5
    for i, tgt in enumerate(target):
        delta = abs(tgt - float(cur_pos[i]))
        if delta <= 1e-6:
            continue
        vmax = getattr(limits[i], "max_velocity", None) if i < len(limits) else None
        eff_v = (float(vmax) if (isinstance(vmax, (int, float)) and vmax > 0) else 1.0) * speed_scale
        duration = max(duration, 1.875 * delta / eff_v)

    if remaining is not None and duration > remaining:
        raise MotionTimeout(f"grasp_search revisit needs {duration:.2f} s but only {remaining:.2f} s remain")
    arm.move_joints(target, duration=duration, timeout=remaining)
    return True


def run_grasp_search(
    arm: Any,
    label: str,
    poses: Optional[Sequence[str]] = None,
    speed_scale: float = 0.3,
    min_score: float = 0.3,
    task: Optional[str] = None,
    max_poses: int = 4,
    timeout_s: float = 120.0,
    *,
    cancel_check: Optional[Callable[[], None]] = None,
) -> GraspSearchResult:
    """Search bounded views for ``label``, rank all views globally, revisit if needed, and grasp."""
    clean_label, clean_poses, sp, ms, mp, ts = _validate_args(
        label, poses, speed_scale, min_score, max_poses, timeout_s
    )
    assert ts is not None
    _check_capabilities(arm, task)

    deadline = _monotonic() + ts
    _feed(arm)
    _check_cancel(cancel_check)
    _check_deadline(deadline, ts)

    status = arm.state()
    if getattr(status, "is_stopped", False):
        raise ArmFaultError(status)
    start_positions = _arm_positions(arm, status)

    _check_cancel(cancel_check)
    _check_deadline(deadline, ts)
    saved_poses = arm.poses()
    views = plan_search_views(status, saved_poses, clean_poses, mp)

    visited: List[Dict[str, Any]] = []
    # (visit_idx, view, best_det, full_view, view_positions)
    candidates: List[Tuple[int, _PlannedView, Detection, bool, List[float]]] = []
    fresh = _FreshState()
    current_physical_view: Optional[_PlannedView] = views[0] if (views and views[0].is_current) else None

    for idx, view in enumerate(views):
        _feed(arm)
        _check_cancel(cancel_check)
        remaining = _check_deadline(deadline, ts)
        moved = False
        if not view.is_current:
            arm.move_to_pose(view.name, speed_scale=sp, timeout=remaining)
            current_physical_view = view
            moved = True

        _feed(arm)
        view_pos = start_positions if view.is_current else _arm_positions(arm)
        dets = _detect_fresh(
            arm, clean_label, ms, fresh, deadline, ts, after_motion=moved, cancel_check=cancel_check
        )
        rec, best_det, best_full = _visit_record(view.name, dets)
        visited.append(rec)
        if best_det is not None:
            candidates.append((idx, view, best_det, best_full, view_pos))

    _check_cancel(cancel_check)
    _check_deadline(deadline, ts)
    if not candidates:
        return GraspSearchResult(
            holding=False, visited=visited, winner=None, grasp=None, code="TARGET_NOT_FOUND"
        )

    _, winning_view, winning_det, _, winning_positions = max(
        candidates, key=lambda c: (1 if c[3] else 0, c[2].score, -c[0])
    )
    winner_name = winning_view.name

    if winning_view != current_physical_view:
        _feed(arm)
        _check_cancel(cancel_check)
        remaining = _check_deadline(deadline, ts)
        if winning_view.is_current:
            if not start_positions or not _revisit_start_pose(
                arm, start_positions, sp, deadline, ts, cancel_check=cancel_check
            ):
                return GraspSearchResult(
                    holding=False, visited=visited, winner=winner_name, grasp=None, code="TARGET_AMBIGUOUS"
                )
        else:
            arm.move_to_pose(winner_name, speed_scale=sp, timeout=remaining)
        current_physical_view = winning_view

        _feed(arm)
        _check_cancel(cancel_check)
        _check_deadline(deadline, ts)
        revisit_pos = _arm_positions(arm)
        if not _same_camera_pose(winning_positions, revisit_pos, getattr(arm, "schema", None)):
            return GraspSearchResult(
                holding=False, visited=visited, winner=winner_name, grasp=None, code="TARGET_AMBIGUOUS"
            )

        re_dets = _detect_fresh(
            arm, clean_label, ms, fresh, deadline, ts, after_motion=True, cancel_check=cancel_check
        )
        iou_min = REACQUIRE_IOU_THRESHOLD - _IOU_EPS
        matched = [d for d in re_dets if box_iou(d.box_norm, winning_det.box_norm) >= iou_min]
        if len(matched) != 1:
            return GraspSearchResult(
                holding=False, visited=visited, winner=winner_name, grasp=None, code="TARGET_AMBIGUOUS"
            )
        target_det = matched[0]
    else:
        target_det = winning_det

    _feed(arm)
    _check_cancel(cancel_check)
    remaining = _check_deadline(deadline, ts)
    grasp_res = arm.grasp(target_det, timeout=remaining, task=task)
    action_code = grasp_res.action.code if (grasp_res is not None and grasp_res.action is not None) else None
    return GraspSearchResult(
        holding=bool(grasp_res.holding),
        visited=visited,
        winner=winner_name,
        grasp=grasp_res,
        code=action_code,
    )


def run_grasp_search_dry_run(
    arm: Any,
    label: str,
    poses: Optional[Sequence[str]] = None,
    speed_scale: float = 0.3,
    min_score: float = 0.3,
    task: Optional[str] = None,
    max_poses: int = 4,
) -> GraspSearchDryRunResult:
    """Evaluate grasp search without moving: check current view via ``detect`` + ``grasp_dry_run``."""
    clean_label, clean_poses, _, ms, mp, _ = _validate_args(
        label, poses, speed_scale, min_score, max_poses, None
    )
    _check_capabilities(arm, task)

    status = arm.state()
    saved_poses = arm.poses()
    views = plan_search_views(status, saved_poses, clean_poses, mp)
    view_names = [v.name for v in views]

    if not _is_still(status):
        return GraspSearchDryRunResult(
            reachable=False,
            code="SEARCH_REQUIRED",
            message="arm is currently moving; search across planned views is required",
            views=view_names,
            visited=[],
            winner=None,
        )

    dets = _detect_fresh(arm, clean_label, ms, _FreshState(), None, None, after_motion=False)
    rec, best_det, _ = _visit_record(CURRENT_VIEW, dets)
    visited = [rec]

    if best_det is None:
        return GraspSearchDryRunResult(
            reachable=False,
            code="SEARCH_REQUIRED",
            message=f"no '{clean_label}' detected in current view; search required",
            views=view_names,
            visited=visited,
            winner=None,
        )

    reachable, dry_code, dry_msg = arm.grasp_dry_run(best_det, task=task)
    if reachable:
        return GraspSearchDryRunResult(
            reachable=True,
            code=None,
            message=None,
            views=view_names,
            visited=visited,
            winner=CURRENT_VIEW,
        )
    detail = f"{dry_code}: {dry_msg}" if (dry_code and dry_msg) else (dry_msg or dry_code or "unreachable")
    return GraspSearchDryRunResult(
        reachable=False,
        code="SEARCH_REQUIRED",
        message=f"current view target is not reachable ({detail}); search required",
        views=view_names,
        visited=visited,
        winner=None,
    )


__all__ = [
    "BORDER_MARGIN",
    "CURRENT_VIEW",
    "GraspSearchDryRunResult",
    "GraspSearchResult",
    "INSPECT_POSE",
    "MAX_SPEED_SCALE",
    "MIN_SPEED_SCALE",
    "REACQUIRE_IOU_THRESHOLD",
    "REACQUIRE_POSE_TOL_RAD",
    "SCAN_POSE_PREFIX",
    "box_iou",
    "is_full_view",
    "plan_search_views",
    "run_grasp_search",
    "run_grasp_search_dry_run",
]
