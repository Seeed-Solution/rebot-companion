"""Object measurement results: single-view depth estimate and multi-view triangulation.

* :class:`MeasureResult` parses armd's ``POST /api/v1/grasp/measure`` reply (one camera frame, the
  depth model and the frame's table calibration; no motion, no lease).
* :class:`MultiViewResult` parses the ``measurement`` field of the ``measure_multiview`` action
  (the arm moves to 2..5 view poses; points are triangulated from the camera intrinsics, the
  hand-eye mount and the kinematics; no depth model).

Both parsers accept missing or malformed fields: a value armd did not send is None.
Units: metres, degrees for ``yaw_deg``, millimetres where the name says ``_mm``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

MEASURE_PATH = "/api/v1/grasp/measure"
MULTIVIEW_PATH = "/api/v1/action/measure_multiview"
MULTIVIEW_CAPABILITY = "measure_multiview"
GRASP_MULTIVIEW_CAPABILITY = "grasp_multiview_evidence"
MULTIVIEW_VIEWS = (2, 5)  # armd: 3..5 with axes "xy"
MULTIVIEW_MOTIONS = ("orbit", "translate")
MULTIVIEW_AXES = ("x", "xy")
MULTIVIEW_POSE_REFINE = ("auto", "aruco", "off")
MULTIVIEW_BASELINE_M = (0.03, 0.12)
MULTIVIEW_SPEED_SCALE = (0.1, 0.5)
MULTIVIEW_MAX_HEIGHT_M = (0.05, 0.60)
MULTIVIEW_SETTLE_MIN_S = (0.5, 3.0)  # armd default 1.0


def _num(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _int(v: Any) -> Optional[int]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return int(v) if math.isfinite(float(v)) else None


def _str(v: Any) -> Optional[str]:
    return v if isinstance(v, str) and v else None


def _vec(v: Any, n: int) -> Optional[Tuple[float, ...]]:
    if not isinstance(v, (list, tuple)) or len(v) != n:
        return None
    out = tuple(_num(x) for x in v)
    return None if any(x is None for x in out) else out  # type: ignore[return-value]


def _dict(v: Any) -> dict:
    return dict(v) if isinstance(v, dict) else {}


# ---- single view -------------------------------------------------------------


@dataclass
class MeasuredObject:
    """One detection of a single-view measurement. Sizes are None when armd could not measure it
    (``why`` says why, e.g. ``no_lens_centre`` or the table fit's reason)."""

    label: str
    score: float
    box_norm: Optional[Tuple[float, float, float, float]]
    height_m: Optional[float] = None
    width_m: Optional[float] = None
    length_m: Optional[float] = None
    depth_m: Optional[float] = None
    source: Optional[str] = None
    why: Optional[str] = None
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def measured(self) -> bool:
        return self.height_m is not None

    @classmethod
    def from_dict(cls, d: dict) -> MeasuredObject:
        m = _dict(d.get("measurement"))
        why = _str(d.get("why"))
        if not m and why is None:
            why = "no_measurement"
        return cls(
            label=str(d.get("label") or ""),
            score=_num(d.get("score")) or 0.0,
            box_norm=_vec(d.get("box_norm"), 4),  # type: ignore[arg-type]
            height_m=_num(m.get("height_m")),
            width_m=_num(m.get("width_m")),
            length_m=_num(m.get("length_m")),
            depth_m=_num(m.get("depth_m")),
            source=_str(m.get("source")),
            why=why,
            raw=dict(d),
        )

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "score": self.score,
            "box_norm": list(self.box_norm) if self.box_norm else None,
            "height_m": self.height_m,
            "width_m": self.width_m,
            "length_m": self.length_m,
            "depth_m": self.depth_m,
            "source": self.source,
            "why": self.why,
        }


@dataclass
class MeasureResult:
    """Reply of ``POST /api/v1/grasp/measure``: a single-view depth-model estimate.

    ``table_fit`` is armd's per-frame table calibration (``ok``, ``why``, ``source``, ``a``, ``b``,
    ``residual{median_abs_mm, ...}``, ``least_squares``); ``why`` is its failure reason (None when it
    fitted). ``objects`` are the detections (best score first) with their sizes or ``why``.
    ``raw`` keeps the whole reply (``camera``, ``calibration``, ...).
    """

    table_fit: dict
    objects: List[MeasuredObject]
    frame_id: Optional[int] = None
    why: Optional[str] = None
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def table_ok(self) -> bool:
        return self.table_fit.get("ok") is True

    @property
    def table_residual_mm(self) -> Optional[float]:
        """Median absolute depth residual of the frame's table fit (mm), None without a fit."""
        return _num(_dict(self.table_fit.get("residual")).get("median_abs_mm"))

    @property
    def reasons(self) -> List[str]:
        """Distinct reasons something was not measured: the table fit's, then the objects'."""
        out: List[str] = []
        for w in [self.why] + [o.why for o in self.objects]:
            if w and w not in out:
                out.append(w)
        return out

    @classmethod
    def from_dict(cls, d: Any) -> MeasureResult:
        d = _dict(d)
        fit = _dict(d.get("table_fit"))
        why = None if fit.get("ok") is True else (_str(fit.get("why")) or "no_table_fit")
        objs = [MeasuredObject.from_dict(x) for x in d.get("detections") or () if isinstance(x, dict)]
        objs.sort(key=lambda o: -o.score)
        return cls(table_fit=fit, objects=objs, frame_id=_int(d.get("frame_id")), why=why, raw=d)

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "table_fit": {
                "ok": self.table_ok,
                "why": self.why,
                "source": self.table_fit.get("source"),
                "residual_median_abs_mm": self.table_residual_mm,
            },
            "objects": [o.to_dict() for o in self.objects],
            "reasons": self.reasons,
        }


# ---- multi view ----------------------------------------------------------------


@dataclass
class MultiViewObject:
    """One object triangulated from several views (base frame, metres).

    ``height_m`` is the stereo height. Footprint fields of a newer armd (None when armd did not send
    them): ``footprint_source`` says where ``length_m``, ``width_m``, ``yaw_deg`` and ``centroid_m`` come
    from: ``"seg_mask"`` (segmentation contours of the views), ``"classical_mask"`` (colour masks),
    ``"mixed_mask"`` or ``"stereo_points"`` (the triangulated points; the silhouettes were missing or did
    not agree). ``length_m`` / ``width_m`` are straight spans (minimum-area rectangle): a curved object's
    length along its curve is longer. ``footprint_views``: views whose silhouettes were fused (0 for
    ``stereo_points``). ``length_confidence`` / ``width_confidence``: ``"medium"`` or ``"low"``, quality
    grades from the agreement of the views and the height sensitivity, not calibrated probabilities;
    check a new object against a measured one before relying on its size.
    """

    label: str
    score: Optional[float] = None
    centroid_m: Optional[Tuple[float, float, float]] = None
    top_z_m: Optional[float] = None
    height_m: Optional[float] = None
    width_m: Optional[float] = None
    length_m: Optional[float] = None
    yaw_deg: Optional[float] = None
    n_points: Optional[int] = None
    reproj_rms_px: Optional[float] = None
    views_used: Optional[int] = None
    raw: dict = field(default_factory=dict, repr=False)
    footprint_source: Optional[str] = None
    footprint_views: Optional[int] = None
    length_confidence: Optional[str] = None
    width_confidence: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict) -> MultiViewObject:
        return cls(
            label=str(d.get("label") or ""),
            score=_num(d.get("score")),
            centroid_m=_vec(d.get("centroid_m"), 3),  # type: ignore[arg-type]
            top_z_m=_num(d.get("top_z_m")),
            height_m=_num(d.get("height_m")),
            width_m=_num(d.get("width_m")),
            length_m=_num(d.get("length_m")),
            yaw_deg=_num(d.get("yaw_deg")),
            n_points=_int(d.get("n_points")),
            reproj_rms_px=_num(d.get("reproj_rms_px")),
            views_used=_int(d.get("views_used")),
            raw=dict(d),
            footprint_source=_str(d.get("footprint_source")),
            footprint_views=_int(d.get("footprint_views")),
            length_confidence=_str(d.get("length_confidence")),
            width_confidence=_str(d.get("width_confidence")),
        )

    def to_dict(self) -> dict:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "raw"}
        out["centroid_m"] = list(self.centroid_m) if self.centroid_m else None
        return out


@dataclass
class MultiViewResult:
    """``measurement`` of the ``measure_multiview`` action (``method`` ``motion_stereo``).

    ``table_check``: triangulated table points against the calibrated table plane (``n_points``,
    ``median_abs_mm``, ``p90_abs_mm``), a self-check of the camera and arm calibration. ``views``: the
    view poses (``tcp{xyz_m, quat_wxyz}``, ``frame_id``). ``why``: armd's reason when it could not
    measure (None otherwise). ``action`` is the :class:`rebot.ActionResult` of the run.

    Fields of a newer armd (None when armd did not send them): ``timing``, the wall-clock phases of the
    run in ms (``negotiate_ms``, ``detect_ms``, ``views_ms``, ``motion_ms``, ``settle_ms``, ``trigger_ms``,
    ``fetch_ms``, ``capture_ms``, ``return_ms``, ``compute_ms``, ``compute_return_overlap_ms``, ``total_ms``);
    ``settle_min_s``, the wait at the view poses that armd used; ``camera_hold`` (``"held"``, ``"unsupported"``,
    ``"failed"``, ``"off"``); ``frame_source`` (``"gray"`` or ``"snapshot"``); ``pose_refine`` (``mode``,
    ``applied``, ...). Per view, :attr:`view_timings` and :attr:`view_settle_s` read ``views[k]["timing"]``
    and ``views[k]["settle_s"]``.
    """

    objects: List[MultiViewObject]
    table_check: dict
    views: List[dict]
    method: Optional[str] = None
    why: Optional[str] = None
    raw: dict = field(default_factory=dict, repr=False)
    action: Any = field(default=None, repr=False)
    measurement_ref: Optional[str] = None
    timing: Optional[dict] = None
    settle_min_s: Optional[float] = None
    camera_hold: Optional[str] = None
    frame_source: Optional[str] = None
    pose_refine: Optional[dict] = None

    @property
    def table_check_mm(self) -> Optional[float]:
        """Median absolute distance of the triangulated table points from the table plane (mm)."""
        return _num(self.table_check.get("median_abs_mm"))

    @property
    def view_timings(self) -> List[Optional[dict]]:
        """Per view ``timing`` (``motion_ms``, ``settle_ms``, ``trigger_ms``, ``fetch_ms``, ``capture_ms``) or None."""
        return [dict(v["timing"]) if isinstance(v.get("timing"), dict) else None for v in self.views]

    @property
    def view_settle_s(self) -> List[Optional[float]]:
        """Per view settle time (s) armd waited before the capture, or None."""
        return [_num(v.get("settle_s")) for v in self.views]

    @classmethod
    def from_dict(cls, d: Any, action: Any = None) -> MultiViewResult:
        d = _dict(d)
        objs = [MultiViewObject.from_dict(x) for x in d.get("objects") or () if isinstance(x, dict)]
        views = [dict(v) for v in d.get("views") or () if isinstance(v, dict)]
        why = _str(d.get("why"))
        if not d:
            why = "no_measurement"
        return cls(
            objects=objs,
            table_check=_dict(d.get("table_check")),
            views=views,
            method=_str(d.get("method")),
            why=why,
            measurement_ref=_str(d.get("measurement_ref")),
            timing=_dict(d["timing"]) if isinstance(d.get("timing"), dict) else None,
            settle_min_s=_num(d.get("settle_min_s")),
            camera_hold=_str(d.get("camera_hold")),
            frame_source=_str(d.get("frame_source")),
            pose_refine=_dict(d["pose_refine"]) if isinstance(d.get("pose_refine"), dict) else None,
            raw=d,
            action=action,
        )

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "objects": [o.to_dict() for o in self.objects],
            "table_check": dict(self.table_check),
            "views": [dict(v) for v in self.views],
            "why": self.why,
            "measurement_ref": self.measurement_ref,
            "timing": dict(self.timing) if self.timing is not None else None,
            "settle_min_s": self.settle_min_s,
            "camera_hold": self.camera_hold,
            "frame_source": self.frame_source,
            "pose_refine": dict(self.pose_refine) if self.pose_refine is not None else None,
        }


def check_min_score(min_score: float) -> float:
    s = _num(min_score)
    if s is None or not 0.0 <= s <= 1.0:
        raise ValueError(f"min_score must be a number within 0..1, got {min_score!r}")
    return s


def resolve_measure_ref(measure: Any) -> Optional[str]:
    """Extract and validate a server-issued ``measurement_ref`` from a :class:`MultiViewResult` or string."""
    if measure is None:
        return None
    if isinstance(measure, MultiViewResult) or hasattr(measure, "measurement_ref"):
        ref = getattr(measure, "measurement_ref", None)
        if not isinstance(ref, str) or not ref or len(ref) > 128:
            raise ValueError(
                "measure has no valid measurement_ref (measure_multiview must run with return_to_start=True "
                "and return a unique target measurement)"
            )
        return ref
    if isinstance(measure, str):
        if not measure or len(measure) > 128:
            raise ValueError("measurement_ref must be a non-empty string of at most 128 characters")
        return measure
    raise TypeError(f"measure must be a MultiViewResult, str, or None, got {type(measure).__name__}")


def _generation_of(gen: Any, instance_id: Any, frame_seq: Any) -> Optional[dict]:
    """Camera generation ``{instance_id, frame_seq}`` from a dict (``generation`` or flat keys), else None."""
    if isinstance(gen, dict):
        instance_id, frame_seq = gen.get("instance_id"), gen.get("frame_seq")
    if isinstance(instance_id, str) and instance_id and isinstance(frame_seq, int) and not isinstance(frame_seq, bool):
        return {"instance_id": instance_id, "frame_seq": frame_seq}
    return None


def multiview_body(
    label: Optional[str] = None,
    target: Any = None,
    views: Optional[int] = None,
    baseline_m: float = 0.08,
    speed_scale: float = 0.3,
    return_to_start: bool = True,
    min_score: float = 0.3,
    motion: Optional[str] = None,
    axes: Optional[str] = None,
    debug: bool = False,
    max_height_m: Optional[float] = None,
    pose_refine: Optional[str] = None,
    settle_min_s: Optional[float] = None,
) -> dict:
    """Validated request body of ``/api/v1/action/measure_multiview``.

    ``target``: a :class:`rebot.Detection` (its ``box_norm``, ``frame_id`` and, when it has
    both ``instance_id`` and ``frame_seq``, the camera ``generation``), a dict
    ``{"box_norm": [...], "frame_id": n}`` or a 4-sequence ``(x0, y0, x1, y1)``; None measures the best
    detection (matching ``label``) at the start pose. A Detection also supplies ``label`` when none is given.
    ``motion``: ``"orbit"`` (turn about the object) or ``"translate"`` (keep the orientation, shift the camera);
    ``axes``: ``"x"`` (offsets along the image x axis) or ``"xy"`` (on a circle, both image axes). None leaves
    them, and ``views``, to armd (orbit / x / 3 views; translate defaults to xy / 5 views). ``debug`` makes armd
    write the views and points to its debug directory (newer armd). ``pose_refine``: ``"auto"`` (armd default:
    correct each view's camera rotation from the table texture, plus ArUco marker corners when the camera sees
    markers), ``"aruco"`` (from marker corners only; fails ``MARKERS_UNAVAILABLE`` without enough markers) or
    ``"off"`` (the kinematic poses); None leaves it to armd (newer armd). ``settle_min_s``: the wait (s) at
    each view pose after the motion, before armd checks that the joints are still (0.5..3.0; armd default 1.0;
    a shorter wait can make more captures retry or end ``MOVED``); None leaves it out of the body, so an armd
    without the field keeps working.
    """
    body: dict = {}
    if target is not None:
        gen: Optional[dict] = None
        if isinstance(target, dict):
            box, frame_id = target.get("box_norm"), target.get("frame_id")
            gen = _generation_of(target.get("generation"), target.get("instance_id"), target.get("frame_seq"))
        elif hasattr(target, "box_norm"):
            box, frame_id = target.box_norm, getattr(target, "frame_id", None)
            gen = _generation_of(None, getattr(target, "instance_id", None), getattr(target, "frame_seq", None))
            if label is None and getattr(target, "label", None):
                label = str(target.label)
        else:
            box, frame_id = target, None
        b = _vec(list(box) if isinstance(box, (list, tuple)) else box, 4)
        if b is None or not all(0.0 <= v <= 1.0 for v in b) or b[0] >= b[2] or b[1] >= b[3]:
            raise ValueError(f"target box_norm must be [x0, y0, x1, y1] within 0..1 with x0 < x1, y0 < y1, got {box!r}")
        tgt: dict = {"box_norm": list(b)}
        if frame_id is not None:
            tgt["frame_id"] = int(frame_id)
        body["target"] = tgt
        if gen is not None:
            body["generation"] = gen  # body root: armd refuses unknown fields inside target
    if label is not None:
        if not isinstance(label, str) or not label or len(label) > 128:
            raise ValueError("label must be a non-empty string (at most 128 characters)")
        body["label"] = label
    body["min_score"] = check_min_score(min_score)
    if motion is not None:
        if motion not in MULTIVIEW_MOTIONS:
            raise ValueError(f"motion must be one of {MULTIVIEW_MOTIONS}, got {motion!r}")
        body["motion"] = motion
    if axes is not None:
        if axes not in MULTIVIEW_AXES:
            raise ValueError(f"axes must be one of {MULTIVIEW_AXES}, got {axes!r}")
        body["axes"] = axes
    if views is not None:
        lo, hi = MULTIVIEW_VIEWS
        if isinstance(views, bool) or not isinstance(views, int) or not lo <= views <= hi:
            raise ValueError(f"views must be an integer within {lo}..{hi}, got {views!r}")
        body["views"] = views
    for name, val, (lo, hi) in (
        ("baseline_m", baseline_m, MULTIVIEW_BASELINE_M),
        ("speed_scale", speed_scale, MULTIVIEW_SPEED_SCALE),
    ):
        f = _num(val)
        if f is None or not lo <= f <= hi:
            raise ValueError(f"{name} must be within {lo}..{hi}, got {val!r}")
        body[name] = f
    if max_height_m is not None:
        lo, hi = MULTIVIEW_MAX_HEIGHT_M
        f = _num(max_height_m)
        if f is None or not lo <= f <= hi:
            raise ValueError(f"max_height_m must be within {lo}..{hi}, got {max_height_m!r}")
        body["max_height_m"] = f
    body["return_to_start"] = bool(return_to_start)
    if debug:
        body["debug"] = True
    if pose_refine is not None:
        if pose_refine not in MULTIVIEW_POSE_REFINE:
            raise ValueError(f"pose_refine must be one of {MULTIVIEW_POSE_REFINE}, got {pose_refine!r}")
        body["pose_refine"] = pose_refine
    if settle_min_s is not None:
        lo, hi = MULTIVIEW_SETTLE_MIN_S
        f = _num(settle_min_s)
        if f is None or not lo <= f <= hi:
            raise ValueError(f"settle_min_s must be a finite number within {lo}..{hi}, got {settle_min_s!r}")
        body["settle_min_s"] = f
    return body


__all__ = [
    "GRASP_MULTIVIEW_CAPABILITY",
    "MULTIVIEW_MAX_HEIGHT_M",
    "MeasureResult",
    "MeasuredObject",
    "MultiViewObject",
    "MultiViewResult",
    "multiview_body",
    "resolve_measure_ref",
]
