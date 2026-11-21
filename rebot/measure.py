"""Object measurement results: single-view depth estimate.

* :class:`MeasureResult` parses armd's ``POST /api/v1/grasp/measure`` reply (one camera frame, the
  depth model and the frame's table calibration; no motion, no lease).

Both parsers accept missing or malformed fields: a value armd did not send is None.
Units: metres, millimetres where the name says ``_mm``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

MEASURE_PATH = "/api/v1/grasp/measure"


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


def check_min_score(min_score: float) -> float:
    s = _num(min_score)
    if s is None or not 0.0 <= s <= 1.0:
        raise ValueError(f"min_score must be a number within 0..1, got {min_score!r}")
    return s


__all__ = [
    "MeasureResult",
    "MeasuredObject",
]
