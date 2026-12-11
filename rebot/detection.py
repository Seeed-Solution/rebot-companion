"""Detections through armd's detector proxy (``/api/v1/detection/*``, rebot-armd ``docs/detection_api.md``).

Standard library only. :func:`parse_detections` reads the same payload formats as the cockpit's
``parseDetections``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from . import _http
from ._auth import OperatorAuth
from ._log import _log
from .errors import DetectorUnavailable, RebotError

PIXEL_UNIT_THRESHOLD = 1.05  # cx|cy|w|h above this means pixels (cockpit parseDetections)
PIPELINES = ("yolo", "aruco", "depth")
DEFAULT_TRIGGER_PIPELINES = ("yolo", "aruco")


def make_generation(instance_id: Any, frame_seq: Any) -> dict | None:
    """``{"instance_id", "frame_seq"}`` for armd's ``generation`` request field; None unless both are present."""
    if isinstance(instance_id, str) and instance_id and isinstance(frame_seq, int) and not isinstance(frame_seq, bool):
        return {"instance_id": instance_id, "frame_seq": frame_seq}
    return None


def detection_generation(det: Any) -> dict | None:
    """The camera generation of a detection (``instance_id`` + ``frame_seq``), or None (older armd)."""
    return make_generation(getattr(det, "instance_id", None), getattr(det, "frame_seq", None))


def frame_generation(body: Any) -> tuple[str | None, int | None]:
    """``(instance_id, frame_seq)`` of a detection frame / trigger reply (None for a missing or invalid field)."""
    if not isinstance(body, dict):
        return None, None
    g = make_generation(body.get("instance_id"), body.get("frame_seq"))
    return (g["instance_id"], g["frame_seq"]) if g else (None, None)


def _generation_keys(body: Any) -> dict:
    """``{"instance_id", "frame_seq"}`` of a frame when both are present, else ``{}`` (no null keys)."""
    inst, seq = frame_generation(body)
    return {} if inst is None else {"instance_id": inst, "frame_seq": seq}


@dataclass
class Detection:
    label: str
    score: float
    box_norm: tuple[float, float, float, float]  # x0, y0, x1, y1 in [0, 1], clamped to the frame
    track_id: Any = None
    center_norm: tuple[float, float] = (0.0, 0.0)  # detector centre, clamped to [0, 1]
    corners_norm: list[tuple[float, float]] | None = None  # marker corners (not clamped)
    frame_id: int | None = None  # detector frame the box comes from (set by Arm.detect)
    ts_ms: float | None = None
    length_px: float | None = None  # major-axis length in pixels (> 0)
    disp_fg: float | None = None  # foreground disparity
    disp_bg: float | None = None  # background disparity
    depth_conf: float | None = None  # depth confidence in [0, 1]
    jaw_clear: bool | None = None  # gripper jaw clearance flag
    depth_m: float | None = None  # object distance/depth in metres (> 0)
    height_m: float | None = None  # 3D bounding height in metres (> 0)
    width_m: float | None = None  # 3D bounding width in metres (> 0)
    length_m: float | None = None  # 3D bounding length in metres (> 0)
    angle_deg: float | None = None  # oriented box angle in [-90.0, 90.0) deg
    angle_conf: float | None = None  # angle confidence in [0, 1]
    grasp_width_px: float | None = None  # gripper grasp width in pixels (> 0)
    mask_focus: bool | None = None  # segmentation mask focus flag
    obb_corners_norm: list[tuple[float, float]] | None = None  # 4 oriented box corners (not clamped)
    contour_norm: list[tuple[float, float]] | None = None  # segmentation exterior contour (normalised)
    instance_id: str | None = None  # camera generation: rebot-vision process instance of the frame (older armd: None)
    frame_seq: int | None = None  # camera generation: monotonic frame number of the frame (older armd: None)

    def to_dict(self) -> dict:
        d = {
            "label": self.label,
            "score": round(self.score, 4),
            "box_norm": [round(v, 4) for v in self.box_norm],
            "center_norm": [round(v, 4) for v in self.center_norm],
            "track_id": self.track_id,
        }
        if self.instance_id is not None:
            d["instance_id"] = self.instance_id
        if self.frame_seq is not None:
            d["frame_seq"] = self.frame_seq
        if self.corners_norm is not None:
            d["corners_norm"] = [[round(u, 4), round(v, 4)] for u, v in self.corners_norm]
        if self.obb_corners_norm is not None:
            d["obb_corners_norm"] = [[round(u, 4), round(v, 4)] for u, v in self.obb_corners_norm]
        if self.contour_norm is not None:
            d["contour"] = [[round(u, 4), round(v, 4)] for u, v in self.contour_norm]
        for k in (
            "length_px",
            "disp_fg",
            "disp_bg",
            "depth_conf",
            "jaw_clear",
            "depth_m",
            "height_m",
            "width_m",
            "length_m",
            "angle_deg",
            "angle_conf",
            "grasp_width_px",
            "mask_focus",
        ):
            v = getattr(self, k)
            if v is not None:
                d[k] = round(v, 4) if isinstance(v, float) and not isinstance(v, bool) else v
        return d


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if f == f and abs(f) != float("inf") else None


def _opt_float(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    return _num(v)


def _opt_pos_float(v: Any) -> float | None:
    f = _opt_float(v)
    return f if f is not None and f > 0.0 else None


def _opt_unit_float(v: Any) -> float | None:
    f = _opt_float(v)
    return max(0.0, min(1.0, f)) if f is not None else None


def _opt_bool(v: Any) -> bool | None:
    return v if isinstance(v, bool) else None


def _opt_angle_deg(v: Any) -> float | None:
    f = _opt_float(v)
    if f is None:
        return None
    w = (f + 90.0) % 180.0 - 90.0
    if w >= 90.0 or abs(w - 90.0) < 1e-12:
        w = -90.0
    elif w < -90.0:
        w = -90.0
    if w == 0.0:
        w = 0.0
    return w


def _find_field(item: Any, key: str, parse: Callable[[Any], Any] | None = None) -> Any:
    if not isinstance(item, dict):
        return None
    if parse is not None:
        try:
            val = parse(item.get(key))
        except (TypeError, ValueError, OverflowError):
            val = None
        if val is not None:
            return val
        for sub in ("detail", "depth", "metrics"):
            nested = item.get(sub)
            if isinstance(nested, dict):
                try:
                    nval = parse(nested.get(key))
                except (TypeError, ValueError, OverflowError):
                    nval = None
                if nval is not None:
                    return nval
        return None
    val = item.get(key)
    if val is not None:
        return val
    for sub in ("detail", "depth", "metrics"):
        nested = item.get(sub)
        if isinstance(nested, dict):
            nval = nested.get(key)
            if nval is not None:
                return nval
    return None


def _flatten_xy(v: Any) -> list[Any]:
    if isinstance(v, dict):
        return [v.get("x"), v.get("y")]
    if isinstance(v, (list, tuple)):
        return [x for e in v for x in _flatten_xy(e)]
    return [v]


def _corners(item: dict) -> list[tuple[float, float]] | None:
    """Four marker corners from ``corners`` / ``corner`` / ``polygon`` (also under ``pose`` / ``detail``)."""
    sources = [item.get(k) for k in ("pose", "pose3d", "pose_3d") if isinstance(item.get(k), dict)]
    det = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    if isinstance(det.get("pose"), dict):
        sources.append(det["pose"])
    for src in [*sources[:1], item, det]:
        for k in ("corners", "corner", "polygon"):
            raw = src.get(k)
            if not isinstance(raw, list):
                continue
            flat = _flatten_xy(raw)
            nums = [_num(v) for v in flat[:8]]
            if len(nums) == 8 and all(n is not None for n in nums):
                return [(nums[i], nums[i + 1]) for i in range(0, 8, 2)]  # type: ignore[misc]
    return None


def _obb_corners(item: dict) -> list[tuple[float, float]] | None:
    """Four OBB corners from ``obb_corners`` / ``rbox_corners`` (also under ``detail``)."""
    det = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    for src in (item, det):
        for k in ("obb_corners", "rbox_corners"):
            raw = src.get(k)
            if not isinstance(raw, list):
                continue
            flat = _flatten_xy(raw)
            if len(flat) != 8:
                continue
            nums = [_opt_float(v) for v in flat]
            if all(n is not None for n in nums):
                return [(nums[i], nums[i + 1]) for i in range(0, 8, 2)]  # type: ignore[misc]
    return None


def _contour(item: dict) -> tuple[list[tuple[float, float]], bool] | None:
    """Exterior segmentation contour ``(points, declared_norm)`` from ``contour_norm`` / ``contour``."""
    det = item.get("detail") if isinstance(item.get("detail"), dict) else {}
    for src in (item, det):
        for k in ("contour_norm", "contour"):
            raw = src.get(k)
            if not isinstance(raw, list) or len(raw) < 3:
                continue
            pts: list[tuple[float, float]] = []
            ok = True
            for p in raw:
                if isinstance(p, (list, tuple)) and len(p) == 2:
                    u, v = _opt_float(p[0]), _opt_float(p[1])
                elif isinstance(p, dict):
                    u, v = _opt_float(p.get("x")), _opt_float(p.get("y"))
                else:
                    u, v = None, None
                if u is None or v is None:
                    ok = False
                    break
                pts.append((u, v))
            if ok and len(pts) >= 3:
                return pts, (k == "contour_norm")
    return None


MAX_CONTOUR_VERTICES = 128  # armd src/grasp/perception/frames.rs


def _clamped_polygon_area2(pts: Sequence[tuple[float, float]]) -> float:
    """Twice the signed area of ``pts`` after clamping each coordinate to ``[0, 1]``."""
    clamped = [(max(0.0, min(1.0, u)), max(0.0, min(1.0, v))) for u, v in pts]
    n = len(clamped)
    area2 = 0.0
    for i in range(n):
        x0, y0 = clamped[i]
        x1, y1 = clamped[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    return area2


def detection_evidence(det: Detection) -> dict[str, Any] | None:
    """Build armd grasp ``evidence`` from a :class:`Detection` (only valid, in-range fields)."""
    ev: dict[str, Any] = {}
    if det.contour_norm and 3 <= len(det.contour_norm) <= MAX_CONTOUR_VERTICES:
        if (
            all(
                math.isfinite(u) and math.isfinite(v) and -0.01 <= u <= 1.01 and -0.01 <= v <= 1.01
                for u, v in det.contour_norm
            )
            and abs(_clamped_polygon_area2(det.contour_norm)) >= 1e-9
        ):
            ev["contour"] = [[float(u), float(v)] for u, v in det.contour_norm]
    if det.obb_corners_norm and len(det.obb_corners_norm) == 4:
        if (
            all(
                math.isfinite(u) and math.isfinite(v) and -0.01 <= u <= 1.01 and -0.01 <= v <= 1.01
                for u, v in det.obb_corners_norm
            )
            and abs(_clamped_polygon_area2(det.obb_corners_norm)) >= 2e-8
        ):
            ev["obb_corners_norm"] = [[float(u), float(v)] for u, v in det.obb_corners_norm]
    if det.angle_deg is not None and math.isfinite(det.angle_deg):
        ev["angle_deg"] = float(det.angle_deg)
    if det.angle_conf is not None and math.isfinite(det.angle_conf):
        ev["angle_conf"] = float(det.angle_conf)
    if det.height_m is not None and math.isfinite(det.height_m) and 0.0 < det.height_m <= 0.5:
        ev["height_m"] = float(det.height_m)
    return ev or None


def _obb_geometry(item: Any, raw_fmt: str | None = None) -> tuple[list[tuple[float, float]], float] | None:
    """(4 rotated corners, wrapped long-side angle_deg) for obb/rbox items."""
    cx, cy, w, h, angle = None, None, None, None, None
    explicit_deg: float | None = None
    if isinstance(item, (list, tuple)) and raw_fmt in ("obb", "rbox") and len(item) >= 5:
        vals = [_opt_float(v) for v in item[:5]]
        if any(v is None for v in vals):
            return None
        cx, cy, w, h, angle = vals  # type: ignore[misc]
    elif isinstance(item, dict):
        fmt = item.get("format") or raw_fmt
        if fmt not in ("obb", "rbox"):
            return None
        bbox = (
            item.get("rbox")
            if isinstance(item.get("rbox"), list)
            else item.get("bbox")
            if isinstance(item.get("bbox"), list)
            else item.get("box")
        )
        bbox = bbox if isinstance(bbox, list) and len(bbox) >= 5 else None
        if bbox:
            vals = [_opt_float(v) for v in bbox[:5]]
            if any(v is None for v in vals):
                return None
            cx, cy, w, h, angle = vals  # type: ignore[misc]
        else:
            cx = _opt_float(item.get("cx", item.get("x")))
            cy = _opt_float(item.get("cy", item.get("y")))
            w = _opt_float(item.get("w", item.get("width")))
            h = _opt_float(item.get("h", item.get("height")))
            if item.get("angle_deg") is not None:
                explicit_deg = _opt_angle_deg(item.get("angle_deg"))
                if explicit_deg is not None:
                    angle = math.radians(explicit_deg)
            if angle is None:
                angle = _opt_float(item.get("angle", item.get("angle_rad", item.get("theta"))))
    else:
        return None

    if None in (cx, cy, w, h, angle) or w <= 0 or h <= 0:
        return None

    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    dx1 = (w / 2.0) * cos_a
    dy1 = (w / 2.0) * sin_a
    dx2 = -(h / 2.0) * sin_a
    dy2 = (h / 2.0) * cos_a
    corners = [
        (cx - dx1 - dx2, cy - dy1 - dy2),
        (cx + dx1 - dx2, cy + dy1 - dy2),
        (cx + dx1 + dx2, cy + dy1 + dy2),
        (cx - dx1 + dx2, cy - dy1 + dy2),
    ]
    input_deg = explicit_deg if explicit_deg is not None else math.degrees(angle)
    long_side_deg = input_deg + (90.0 if w < h else 0.0)
    angle_deg = _opt_angle_deg(long_side_deg)
    return corners, angle_deg if angle_deg is not None else 0.0


def _items(raw: Any) -> tuple[list, float | None, float | None]:
    if isinstance(raw, list):
        if len(raw) >= 5 and isinstance(raw[0], (int, float)):
            return [raw], None, None
        return list(raw), None, None
    if not isinstance(raw, dict):
        return [], None, None
    data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
    items: list = []
    if raw.get("format") and not isinstance(raw.get("boxes"), list) and not isinstance(raw.get("detections"), list):
        items = [raw]
    elif isinstance(raw.get("boxes"), list):
        items = raw["boxes"]
    elif isinstance(raw.get("detections"), list):
        items = raw["detections"]
    elif isinstance(data.get("boxes"), list):
        items = data["boxes"]
    elif isinstance(data.get("detections"), list):
        items = data["detections"]
    elif isinstance(raw.get("data"), list):
        items = raw["data"]
    elif isinstance(raw.get("results"), list):
        items = raw["results"]
    items = list(items)
    for k in ("markers", "aruco"):
        m = raw.get(k) if isinstance(raw.get(k), list) else data.get(k) if isinstance(data.get(k), list) else None
        if m:
            items += [{"label": "aruco", **x} if isinstance(x, dict) else x for x in m]
    ref_w = raw.get("width") or raw.get("w") or data.get("width") or data.get("w")
    ref_h = raw.get("height") or raw.get("h") or data.get("height") or data.get("h")
    for src in (raw, data):
        res = src.get("resolution")
        if not ref_w and isinstance(res, list) and len(res) >= 2:
            ref_w, ref_h = res[0], res[1]
    return items, _num(ref_w), _num(ref_h)


def _raw_box(item: Any, corners: list[tuple[float, float]] | None, raw_fmt: str | None = None):
    """``(cx, cy, w, h, score, label, track_id)`` in the payload's units, or None to drop."""
    if isinstance(item, (list, tuple)) and len(item) >= 5:
        if raw_fmt in ("obb", "rbox"):
            geom = _obb_geometry(item, raw_fmt)
            if geom is None:
                return None
            corners_4, _ = geom
            xs = [c[0] for c in corners_4]
            ys = [c[1] for c in corners_4]
            w_aabb = max(xs) - min(xs)
            h_aabb = max(ys) - min(ys)
            cx, cy = sum(xs) / 4.0, sum(ys) / 4.0
            score = _opt_unit_float(item[5]) if len(item) > 5 else 1.0
            label = str(item[6]) if len(item) > 6 else "obj"
            track = item[7] if len(item) > 7 else None
            return cx, cy, w_aabb, h_aabb, score, label, track
        # SSCMA array [cx, cy, w, h, score, target(, track)], centre per the cockpit (index.html:2471);
        # needs verification against real yolo-detector output.
        vals = [_num(v) for v in item[:4]]
        if any(v is None for v in vals):
            return None
        cx, cy, w, h = vals  # type: ignore[misc]
        if w <= 0 or h <= 0:
            return None
        label = str(item[5]) if len(item) > 5 else "obj"
        return cx, cy, w, h, _num(item[4]), label, item[6] if len(item) > 6 else None
    if not isinstance(item, dict):
        return None
    fmt = item.get("format") or raw_fmt or ("corners" if corners else None)
    if fmt == "corners":
        if not corners:
            return None
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if w <= 0 or h <= 0:
            return None
        cx, cy = sum(xs) / 4, sum(ys) / 4
    elif fmt == "xywh_center":
        cx = _num(item.get("cx", item.get("x")))
        cy = _num(item.get("cy", item.get("y")))
        w = _num(item.get("w", item.get("width")))
        h = _num(item.get("h", item.get("height")))
        if None in (cx, cy, w, h) or w <= 0 or h <= 0:
            return None
    elif fmt in ("obb", "rbox"):
        geom = _obb_geometry(item, raw_fmt)
        if geom is None:
            return None
        corners_4, _ = geom
        xs = [c[0] for c in corners_4]
        ys = [c[1] for c in corners_4]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        if w <= 0 or h <= 0:
            return None
        cx, cy = sum(xs) / 4.0, sum(ys) / 4.0
    elif fmt == "xyxy":
        bbox = item.get("bbox") if isinstance(item.get("bbox"), list) else item.get("box")
        bbox = bbox if isinstance(bbox, list) and len(bbox) >= 4 else None
        if "x1" in item and "x2" in item:
            x0, x1 = _num(item["x1"]), _num(item["x2"])
        elif "x0" in item and "x1" in item:
            x0, x1 = _num(item["x0"]), _num(item["x1"])
        elif bbox:
            x0, x1 = _num(bbox[0]), _num(bbox[2])
        else:
            return None
        if "y1" in item and "y2" in item:
            y0, y1 = _num(item["y1"]), _num(item["y2"])
        elif "y0" in item and "y1" in item:
            y0, y1 = _num(item["y0"]), _num(item["y1"])
        elif bbox:
            y0, y1 = _num(bbox[1]), _num(bbox[3])
        else:
            return None
        if None in (x0, y0, x1, y1) or x1 <= x0 or y1 <= y0:
            return None
        w, h, cx, cy = x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2
    elif fmt == "xywh_top_left":
        bbox = item.get("bbox")
        if isinstance(bbox, list) and len(bbox) >= 4:
            x0, y0, w, h = (_num(v) for v in bbox[:4])
        else:
            x0 = _num(item.get("x", item.get("x0")))
            y0 = _num(item.get("y", item.get("y0")))
            w = _num(item.get("w", item.get("width")))
            h = _num(item.get("h", item.get("height")))
        if None in (x0, y0, w, h) or w <= 0 or h <= 0:
            return None
        cx, cy = x0 + w / 2, y0 + h / 2
    else:
        return None
    score = item.get("score", item.get("confidence"))
    score = _num(score) if score is not None else (1.0 if corners else 0.0)  # marker decoders send no score
    label = next(
        (item[k] for k in ("label", "name", "target", "class_name") if item.get(k) is not None),
        "aruco" if corners else "obj",
    )
    track = item.get("track_id", item.get("id"))
    return cx, cy, w, h, score, str(label), track


def parse_detections(
    raw: Any, ref_res: tuple[int, int] | None = None, _generation: tuple[str | None, int | None] = (None, None)
) -> list[Detection]:
    """Detector payload -> normalised boxes (port of the cockpit's ``parseDetections``).

    Accepts the envelopes ``result`` / ``results`` / ``boxes`` / ``detections`` / ``data.*`` plus
    ``markers`` / ``aruco`` lists; items as SSCMA arrays ``[cx, cy, w, h, score, target(, track)]``
    or dicts with ``format`` ``xywh_center`` / ``xyxy`` / ``xywh_top_left`` / ``corners`` / ``obb`` / ``rbox``.
    Values with ``cx|cy|w|h > 1.05`` are pixels and are divided by the payload ``width/height/resolution``,
    else by ``ref_res`` (usually the snapshot size); pixel items without a resolution are dropped.
    Scores are clamped to [0, 1]; boxes are clamped to the frame. A payload (or its outer envelope) carrying
    ``instance_id`` and ``frame_seq`` (the camera generation of the frame) tags every detection with them.
    """
    if not raw:
        return []
    own = frame_generation(raw)
    if isinstance(raw, dict) and isinstance(raw.get("data"), dict):
        data = raw["data"]
        if not isinstance(raw.get("boxes"), list) and not isinstance(raw.get("detections"), list):
            if isinstance(data.get("boxes"), list) or isinstance(data.get("detections"), list):
                own = (
                    frame_generation(data) if frame_generation(data) != (None, None) else own
                )  # data supplies the boxes
    gen_inst, gen_seq = own if own != (None, None) else _generation
    if isinstance(raw, dict):
        inner = raw.get("result") or (raw.get("results") if isinstance(raw.get("results"), dict) else None)
        if isinstance(inner, dict) and not raw.get("boxes") and not raw.get("detections"):
            ref = ref_res or ((raw["width"], raw["height"]) if raw.get("width") and raw.get("height") else None)
            return parse_detections(inner, ref, (gen_inst, gen_seq))
    items, ref_w, ref_h = _items(raw)
    if ref_res and len(ref_res) >= 2:
        ref_w = ref_w or _num(ref_res[0])
        ref_h = ref_h or _num(ref_res[1])
    has_ref = bool(ref_w and ref_h and ref_w > 0 and ref_h > 0)

    raw_fmt = raw.get("format") if isinstance(raw, dict) else None
    out: list[Detection] = []
    for item in items:
        corners = _corners(item) if isinstance(item, dict) else None
        obb_corners = _obb_corners(item) if isinstance(item, dict) else None
        contour = _contour(item) if isinstance(item, dict) else None
        derived_obb = _obb_geometry(item, raw_fmt)
        if obb_corners is None and derived_obb is not None:
            obb_corners = derived_obb[0]

        box = _raw_box(item, corners, raw_fmt=raw_fmt)
        if box is None:
            continue
        cx, cy, w, h, score, label, track = box
        if score is None:
            continue
        score = max(0.0, min(1.0, score))
        pixel = max(cx, cy, w, h) > PIXEL_UNIT_THRESHOLD
        sx, sy = (ref_w, ref_h) if pixel else (1.0, 1.0)
        if pixel and not has_ref:
            continue
        clamp = lambda v: max(0.0, min(1.0, v))  # noqa: E731
        x0, y0 = clamp((cx - w / 2) / sx), clamp((cy - h / 2) / sy)
        x1, y1 = clamp((cx + w / 2) / sx), clamp((cy + h / 2) / sy)
        if x1 - x0 <= 0.001 or y1 - y0 <= 0.001:
            continue

        item_fmt = item.get("format") if isinstance(item, dict) else raw_fmt
        angle_deg = _find_field(item, "angle_deg", _opt_angle_deg) if isinstance(item, dict) else None
        if (angle_deg is None or item_fmt in ("obb", "rbox")) and derived_obb is not None:
            angle_deg = derived_obb[1]

        contour_norm = None
        if contour:
            c_pts, c_declared_norm = contour
            if c_declared_norm or not pixel:
                contour_norm = [(clamp(u), clamp(v)) for u, v in c_pts]
            elif has_ref:
                contour_norm = [(clamp(u / ref_w), clamp(v / ref_h)) for u, v in c_pts]  # type: ignore[operator]

        out.append(
            Detection(
                label=label,
                score=score,
                box_norm=(x0, y0, x1, y1),
                track_id=track,
                center_norm=(clamp(cx / sx), clamp(cy / sy)),
                corners_norm=[(u / sx, v / sy) for u, v in corners] if corners else None,
                obb_corners_norm=[(u / sx, v / sy) for u, v in obb_corners] if obb_corners else None,
                contour_norm=contour_norm,
                instance_id=gen_inst,
                frame_seq=gen_seq,
                angle_deg=angle_deg,
                angle_conf=_find_field(item, "angle_conf", _opt_unit_float) if isinstance(item, dict) else None,
                grasp_width_px=_find_field(item, "grasp_width_px", _opt_pos_float) if isinstance(item, dict) else None,
                mask_focus=_find_field(item, "mask_focus", _opt_bool) if isinstance(item, dict) else None,
                length_px=_find_field(item, "length_px", _opt_pos_float) if isinstance(item, dict) else None,
                disp_fg=_find_field(item, "disp_fg", _opt_float) if isinstance(item, dict) else None,
                disp_bg=_find_field(item, "disp_bg", _opt_float) if isinstance(item, dict) else None,
                depth_conf=_find_field(item, "depth_conf", _opt_unit_float) if isinstance(item, dict) else None,
                jaw_clear=_find_field(item, "jaw_clear", _opt_bool) if isinstance(item, dict) else None,
                depth_m=_find_field(item, "depth_m", _opt_pos_float) if isinstance(item, dict) else None,
                height_m=_find_field(item, "height_m", _opt_pos_float) if isinstance(item, dict) else None,
                width_m=_find_field(item, "width_m", _opt_pos_float) if isinstance(item, dict) else None,
                length_m=_find_field(item, "length_m", _opt_pos_float) if isinstance(item, dict) else None,
            )
        )
    return out


class DetectionClient:
    """armd's detector proxy (``/api/v1/detection/*``, rebot-armd ``docs/detection_api.md``)."""

    def __init__(
        self,
        armd_url: str = "http://192.168.42.1:8765",
        timeout: float = 3.0,
        transport: _http.Transport | None = None,
        auth: OperatorAuth | None = None,
        operator_pin: str | None = None,
    ) -> None:
        self.base_url = armd_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport
        # The trigger (and writes to inference / mask focus / vision mode) are operator-only on armd with
        # an operator PIN; share the ArmdClient's session (``auth=client.auth``) to unlock once for both.
        self.auth = auth or OperatorAuth(self.base_url, pin=operator_pin, transport=transport, timeout=timeout)
        self.trigger_supported: bool | None = None  # None until the first trigger call
        # perception API 2 (rebot-vision >= 1.3): triggers run the pipelines they name
        self.pipelines_supported: bool | None = None  # None until probed

    def _call(self, method: str, path: str, wait_ms: int = 0, **kw: Any) -> _http.HttpResponse:
        # armd waits wait_ms (capped at 5000) + 2 s for the upstream.
        timeout = self.timeout + min(max(wait_ms, 0), 5000) / 1000.0 + 2.0
        try:
            res = self.auth.call(
                lambda headers: _http.request(
                    method, f"{self.base_url}{path}", timeout=timeout, transport=self._transport, headers=headers, **kw
                ),
                f"{method} {path}",
                url=f"{self.base_url}{path}",
            )
        except _http.HttpError as exc:
            raise DetectorUnavailable(f"armd detection proxy unreachable: {exc}") from exc
        if res.status_code == 502:
            raise DetectorUnavailable("detector unreachable (502 from armd)")
        return res

    def latest(self, after: int | None = None, wait_ms: int = 0) -> dict:
        params: dict = {"wait_ms": int(wait_ms)}
        if after is not None:
            params["after"] = int(after)
        res = self._call("GET", "/api/v1/detection/latest", wait_ms, params=params)
        res.raise_for_status()
        return res.json()

    def inference(self) -> dict:
        res = self._call("GET", "/api/v1/detection/inference")
        res.raise_for_status()
        return res.json()

    def set_inference(self, enabled: bool) -> dict:
        res = self._call("POST", "/api/v1/detection/inference", json={"enabled": bool(enabled)})
        res.raise_for_status()
        return res.json()

    def supports_pipelines(self) -> bool:
        """Whether the provider runs the pipelines a trigger names (perception API 2).

        Read once from ``GET /api/v1/vision/mode`` (``per_request_pipelines``); a provider
        without the route (404) or any other error counts as no.
        """
        if self.pipelines_supported is None:
            try:
                res = self._call("GET", "/api/v1/vision/mode")
                ok = res.status_code == 200 and res.json().get("per_request_pipelines") is True
            except (DetectorUnavailable, ValueError):
                return False  # not cached: the provider may come up later
            self.pipelines_supported = ok
        return self.pipelines_supported

    def detect_once(self, wait_ms: int = 2500, pipelines: Sequence[str] | None = None) -> dict:
        """One fresh inference result, normalised to
        ``{frame_id, ts_ms, instance_id, frame_seq, raw, timeout, pipelines}``.

        Uses ``POST /api/v1/detection/trigger``. ``pipelines`` (``"yolo"`` / ``"aruco"`` / ``"depth"``) is sent
        when the provider supports per-request pipelines (perception API 2); ``None`` defaults to
        ``DEFAULT_TRIGGER_PIPELINES`` (``"yolo"`` and ``"aruco"``). Older providers run their current mode and
        ``pipelines`` is ignored. ``pipelines`` in the result lists what ran on the frame when the provider
        reports it, else ``None``.
        Detector builds without the trigger answer 404; then inference is enabled, ``latest`` is
        long-polled for a newer frame, and inference is disabled again only if this call
        enabled it.
        """
        wait_ms = max(0, min(int(wait_ms), 5000))
        if pipelines is not None:
            pipelines = list(dict.fromkeys(pipelines))
            if not pipelines or any(p not in PIPELINES for p in pipelines):
                raise ValueError(f"pipelines must be a non-empty subset of {list(PIPELINES)}")
        if self.trigger_supported is not False:
            kw: dict = {"params": {"wait_ms": wait_ms}}
            if self.supports_pipelines():
                req_pipelines = list(pipelines) if pipelines is not None else list(DEFAULT_TRIGGER_PIPELINES)
                kw["json"] = {"pipelines": req_pipelines}
            res = self._call("POST", "/api/v1/detection/trigger", wait_ms, **kw)
            if res.status_code != 404:
                self.trigger_supported = True
                res.raise_for_status()
                body = res.json()
                return {
                    "frame_id": body.get("frame_id"),
                    "ts_ms": body.get("ts_ms"),
                    **_generation_keys(body),
                    "timeout": bool(body.get("timeout")) or body.get("success") is False,
                    "pipelines": _ran(body),
                    "raw": body,
                }
            self.trigger_supported = False
        before = self.latest(wait_ms=0)
        enabled_here = False
        if not self.inference().get("enabled"):
            self.set_inference(True)
            enabled_here = True
        try:
            body = self.latest(after=before.get("frame_id") or 0, wait_ms=wait_ms)
        finally:
            if enabled_here:
                try:
                    self.set_inference(False)
                except RebotError as exc:
                    _log.warning("could not disable inference again: %s", exc)
        return {
            "frame_id": body.get("frame_id"),
            "ts_ms": body.get("ts_ms"),
            **_generation_keys(body),
            "timeout": bool(body.get("timeout")),
            "pipelines": _ran(body),
            "raw": body,
        }


def _ran(body: dict) -> list[str] | None:
    """Pipelines that ran on a result frame (rebot-vision ``pipelines.*.ran``), else ``None``."""
    p = body.get("pipelines")
    if not isinstance(p, dict):
        return None
    return [k for k in PIPELINES if isinstance(p.get(k), dict) and p[k].get("ran") is True]


__all__ = [
    "DEFAULT_TRIGGER_PIPELINES",
    "Detection",
    "DetectionClient",
    "DetectorUnavailable",
    "parse_detections",
    "PIPELINES",
]
