"""Metric Bird's-Eye-View (BEV) orthographic map stitching for real2sim capture bundles."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .images import DecodeBudget, probe_image_size
from .spec import CameraIntrinsics, CaptureBundle, CaptureFrame, _resolve_within, validate_se3_matrix

_MIN_DEPTH_M = 0.05


def _is_within_root(candidate: Path, root: Path) -> bool:
    root_resolved = root.expanduser().resolve()
    cand_resolved = candidate.resolve()
    return cand_resolved == root_resolved or root_resolved in cand_resolved.parents


def _check_allowed_roots(path: Path, allowed_roots: Sequence[Path] | None, label: str) -> Path:
    resolved = path.resolve()
    if allowed_roots is not None:
        roots = [Path(r).expanduser().resolve() for r in allowed_roots]
        if not roots or not any(_is_within_root(resolved, r) for r in roots):
            raise ValueError(f"{label} ({resolved}) is outside allowed_roots")
    return resolved


def _positive_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be > 0 and finite, got {val!r}")
    return f


def _positive_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive int, got {val!r}")
    return val


def _bilinear_sample_rgb(img: np.ndarray, ui: np.ndarray, vi: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pure-NumPy bilinear sampler fallback when OpenCV is absent (dist must be empty)."""
    h, w, _ = img.shape
    out = np.zeros((*valid.shape, 3), dtype=np.float64)
    if not np.any(valid):
        return out
    u_v = ui[valid]
    v_v = vi[valid]
    u0 = np.floor(u_v).astype(np.int64)
    v0 = np.floor(v_v).astype(np.int64)
    u1 = np.clip(u0 + 1, 0, w - 1)
    v1 = np.clip(v0 + 1, 0, h - 1)
    u0 = np.clip(u0, 0, w - 1)
    v0 = np.clip(v0, 0, h - 1)
    du = (u_v - u0)[:, None]
    dv = (v_v - v0)[:, None]
    c00 = img[v0, u0].astype(np.float64)
    c10 = img[v0, u1].astype(np.float64)
    c01 = img[v1, u0].astype(np.float64)
    c11 = img[v1, u1].astype(np.float64)
    interp = (1.0 - du) * (1.0 - dv) * c00 + du * (1.0 - dv) * c10 + (1.0 - du) * dv * c01 + du * dv * c11
    out[valid] = interp
    return out


def _infer_bounds_xy_m(
    bundle: CaptureBundle,
    frame_records: list[dict[str, Any]],
) -> list[float]:
    pts_x: list[float] = []
    pts_y: list[float] = []
    sin_min = math.sin(math.radians(5.0))
    table_z = float(bundle.table_z)

    for rec in frame_records:
        intr = rec["intr"]
        t_c2w = rec["t_c2w"]
        r_c2w = t_c2w[:3, :3]
        c_w = t_c2w[:3, 3]
        if c_w[2] <= table_z:
            continue
        us = np.linspace(0.0, float(intr.width - 1), 7)
        vs = np.linspace(0.0, float(intr.height - 1), 7)
        for u in us:
            for v in vs:
                d_c = np.array([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0], dtype=np.float64)
                d_w = r_c2w @ d_c
                d_w_norm = float(np.linalg.norm(d_w))
                if d_w_norm <= 1e-9:
                    continue
                ray_z_world = float(d_w[2]) / d_w_norm
                if ray_z_world >= 0.0 or abs(ray_z_world) < sin_min:
                    continue
                zc = (table_z - float(c_w[2])) / float(d_w[2])
                if zc <= _MIN_DEPTH_M:
                    continue
                hit = c_w + zc * d_w
                pts_x.append(float(hit[0]))
                pts_y.append(float(hit[1]))

    for obj in bundle.objects:
        if obj.centroid_m is not None:
            pts_x.append(float(obj.centroid_m[0]))
            pts_y.append(float(obj.centroid_m[1]))

    if bundle.robot_mount is not None:
        b2w = bundle.robot_mount.base_to_world_matrix(bundle.rail_pos_m)
        pts_x.append(float(b2w[0, 3]))
        pts_y.append(float(b2w[1, 3]))

    if not pts_x or not pts_y:
        return [-0.5, 0.5, -0.5, 0.5]

    pad = 0.05
    x_min = math.floor((min(pts_x) - pad) * 20.0) / 20.0
    x_max = math.ceil((max(pts_x) + pad) * 20.0) / 20.0
    y_min = math.floor((min(pts_y) - pad) * 20.0) / 20.0
    y_max = math.ceil((max(pts_y) + pad) * 20.0) / 20.0
    if x_max - x_min < 0.2:
        mid_x = 0.5 * (x_min + x_max)
        x_min, x_max = mid_x - 0.1, mid_x + 0.1
    if y_max - y_min < 0.2:
        mid_y = 0.5 * (y_min + y_max)
        y_min, y_max = mid_y - 0.1, mid_y + 0.1
    return [x_min, x_max, y_min, y_max]


def _world_to_bev_uv(
    x: float,
    y: float,
    *,
    x_min: float,
    y_max: float,
    px_per_m: float,
) -> tuple[float, float]:
    return (x - x_min) * px_per_m, (y_max - y) * px_per_m


def _draw_bev_overlays(
    canvas_rgb: np.ndarray,
    *,
    bundle: CaptureBundle,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    px_per_m: float,
    grid_step_m: float,
    draw_som: bool,
    draw_robot_base: bool,
) -> tuple[Any, list[dict[str, Any]]]:
    from PIL import Image, ImageDraw, ImageFont

    h_px, w_px, _ = canvas_rgb.shape
    base_img = Image.fromarray(canvas_rgb, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (w_px, h_px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    # Metric grid (minor = grid_step_m, major = 2 * grid_step_m)
    major_step = 2.0 * grid_step_m
    k_x0 = math.ceil(x_min / grid_step_m - 1e-9)
    k_x1 = math.floor(x_max / grid_step_m + 1e-9)
    for k in range(k_x0, k_x1 + 1):
        xv = k * grid_step_m
        u, _ = _world_to_bev_uv(xv, y_max, x_min=x_min, y_max=y_max, px_per_m=px_per_m)
        if u < 0 or u >= w_px:
            continue
        is_major = abs(xv / major_step - round(xv / major_step)) < 1e-5
        color = (230, 240, 255, 110) if is_major else (190, 200, 210, 60)
        draw.line([(u, 0), (u, h_px - 1)], fill=color, width=1)
        if is_major and u + 28 < w_px:
            draw.text((u + 3, 3), f"{xv:.2f}m", fill=(235, 245, 255, 200), font=font)

    k_y0 = math.ceil(y_min / grid_step_m - 1e-9)
    k_y1 = math.floor(y_max / grid_step_m + 1e-9)
    for k in range(k_y0, k_y1 + 1):
        yv = k * grid_step_m
        _, v = _world_to_bev_uv(x_min, yv, x_min=x_min, y_max=y_max, px_per_m=px_per_m)
        if v < 0 or v >= h_px:
            continue
        is_major = abs(yv / major_step - round(yv / major_step)) < 1e-5
        color = (230, 240, 255, 110) if is_major else (190, 200, 210, 60)
        draw.line([(0, v), (w_px - 1, v)], fill=color, width=1)
        if is_major and v - 12 >= 0:
            draw.text((3, max(2, v - 12)), f"{yv:.2f}m", fill=(235, 245, 255, 200), font=font)

    # Robot base and linear_rail axis
    if draw_robot_base:
        if bundle.robot_mount is not None:
            b2w = bundle.robot_mount.base_to_world_matrix(bundle.rail_pos_m)
            if bundle.robot_mount.kind == "linear_rail":
                t0 = bundle.robot_mount.base_to_world_matrix(bundle.robot_mount.range_m[0])
                t1 = bundle.robot_mount.base_to_world_matrix(bundle.robot_mount.range_m[1])
                u0, v0 = _world_to_bev_uv(
                    float(t0[0, 3]), float(t0[1, 3]), x_min=x_min, y_max=y_max, px_per_m=px_per_m
                )
                u1, v1 = _world_to_bev_uv(
                    float(t1[0, 3]), float(t1[1, 3]), x_min=x_min, y_max=y_max, px_per_m=px_per_m
                )
                draw.line([(u0, v0), (u1, v1)], fill=(0, 210, 255, 210), width=3)
                draw.ellipse([u0 - 4, v0 - 4, u0 + 4, v0 + 4], fill=(0, 210, 255, 220))
                draw.ellipse([u1 - 4, v1 - 4, u1 + 4, v1 + 4], fill=(0, 210, 255, 220))
        else:
            b2w = np.eye(4, dtype=np.float64)

        bx, by = float(b2w[0, 3]), float(b2w[1, 3])
        ub, vb = _world_to_bev_uv(bx, by, x_min=x_min, y_max=y_max, px_per_m=px_per_m)
        if -30 <= ub <= w_px + 30 and -30 <= vb <= h_px + 30:
            r = 8
            draw.ellipse([ub - r, vb - r, ub + r, vb + r], outline=(50, 255, 130, 235), width=2)
            hx = float(b2w[0, 0])
            hy = float(b2w[1, 0])
            draw.line([(ub, vb), (ub + hx * 18.0, vb - hy * 18.0)], fill=(50, 255, 130, 235), width=2)
            draw.text((ub + 10, vb + 4), "BASE", fill=(50, 255, 130, 235), font=font)

    # Set-of-Mark object markers
    som_objects: list[dict[str, Any]] = []
    if draw_som:
        for idx, obj in enumerate(bundle.objects, start=1):
            if obj.centroid_m is None:
                continue
            ox, oy = float(obj.centroid_m[0]), float(obj.centroid_m[1])
            uo, vo = _world_to_bev_uv(ox, oy, x_min=x_min, y_max=y_max, px_per_m=px_per_m)
            mark = f"[#{idx}]"
            som_objects.append(
                {
                    "mark": mark,
                    "index": idx,
                    "label": obj.label,
                    "centroid_m": [float(v) for v in obj.centroid_m],
                    "pixel_uv": [float(uo), float(vo)],
                }
            )
            if -20 <= uo <= w_px + 20 and -20 <= vo <= h_px + 20:
                draw.ellipse([uo - 5, vo - 5, uo + 5, vo + 5], outline=(255, 220, 40, 230), width=2)
                tx = min(max(2.0, uo + 7.0), max(2.0, w_px - 36.0))
                ty = min(max(2.0, vo - 14.0), max(2.0, h_px - 14.0))
                draw.rectangle([tx - 2, ty - 1, tx + len(mark) * 6 + 3, ty + 11], fill=(15, 18, 24, 190))
                draw.text((tx, ty), mark, fill=(255, 230, 80, 245), font=font)

    composited = Image.alpha_composite(base_img, overlay).convert("RGB")
    return composited, som_objects


def build_metric_bev(
    bundle: CaptureBundle | dict[str, Any] | str | Path,
    bundle_dir: str | Path,
    output_path: str | Path,
    *,
    bounds_xy_m: Sequence[float] | None = None,
    px_per_m: float = 1000,
    grid_step_m: float = 0.05,
    draw_som: bool = True,
    draw_robot_base: bool = True,
    max_canvas_px: int = 4096,
    max_frames: int = 20,
    allowed_roots: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Build an undistorted, metric top-down orthographic BEV PNG from a ``CaptureBundle``."""
    from PIL import Image

    try:
        import cv2
    except ImportError:
        cv2 = None  # type: ignore[assignment]

    px_per_m_f = _positive_finite_float(px_per_m, "px_per_m")
    grid_step_f = _positive_finite_float(grid_step_m, "grid_step_m")
    if grid_step_f * px_per_m_f < 4.0:
        raise ValueError(
            f"Grid density too high: grid_step_m * px_per_m = {grid_step_f * px_per_m_f:.3g} px < 4.0 px"
        )
    max_canvas_i = _positive_int(max_canvas_px, "max_canvas_px")
    max_frames_i = _positive_int(max_frames, "max_frames")

    input_paths: set[Path] = set()
    if isinstance(bundle, (str, Path)):
        bundle_path = Path(bundle).expanduser()
        input_paths.add(_check_allowed_roots(bundle_path, allowed_roots, "bundle"))
        parsed_bundle = CaptureBundle.load_json(bundle_path)
    elif isinstance(bundle, dict):
        parsed_bundle = CaptureBundle.from_dict(bundle)
    elif isinstance(bundle, CaptureBundle):
        parsed_bundle = bundle
    else:
        raise ValueError(f"bundle must be CaptureBundle, dict, or path, got {type(bundle).__name__}")

    bdir_raw = Path(bundle_dir).expanduser()
    bdir = _check_allowed_roots(bdir_raw, allowed_roots, "bundle_dir")
    if not bdir.is_dir():
        raise FileNotFoundError(f"bundle_dir not found: {bdir}")

    for frame in parsed_bundle.frames:
        if frame.image_path:
            input_paths.add(_resolve_within(bdir, frame.image_path).resolve())
    if parsed_bundle.snapshot_path:
        snap = Path(parsed_bundle.snapshot_path).expanduser()
        snap_resolved = snap.resolve() if snap.is_absolute() else (bdir / snap).resolve()
        input_paths.add(snap_resolved)

    out_raw = Path(output_path).expanduser()
    if out_raw.is_symlink():
        raise ValueError(f"Refusing symlink output_path: {out_raw}")
    out_resolved = _check_allowed_roots(out_raw, allowed_roots, "output_path")
    if out_resolved in input_paths:
        raise ValueError(f"output_path {out_resolved} cannot overwrite an input file")
    out_resolved.parent.mkdir(parents=True, exist_ok=True)

    valid_frames: list[CaptureFrame] = [
        f for f in parsed_bundle.frames if f.pose_valid and bool(f.image_path) and f.t_cam_to_world is not None
    ]
    if len(valid_frames) > max_frames_i:
        raise ValueError(f"Valid frame count {len(valid_frames)} exceeds max_frames={max_frames_i}")
    if not valid_frames:
        raise ValueError("No valid BEV frames overlap bounds_xy_m")

    frame_records: list[dict[str, Any]] = []
    any_undistorted = False
    budget = DecodeBudget()
    # Frames with the same image file and intrinsics share one decoded/undistorted copy.
    image_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray | None, CameraIntrinsics, np.ndarray]] = {}

    for frame in valid_frames:
        intr = frame.intrinsics or parsed_bundle.camera_intrinsics
        if intr is None:
            raise ValueError(f"Frame {frame.id!r} missing camera intrinsics")

        img_path = _resolve_within(bdir, frame.image_path)
        _check_allowed_roots(img_path, allowed_roots, f"frame[{frame.id!r}].image_path")
        if not img_path.is_file():
            raise FileNotFoundError(f"Frame {frame.id!r} image not found: {img_path}")

        actual_w, actual_h = probe_image_size(img_path, f"Frame {frame.id!r}")
        if (actual_w, actual_h) != (intr.width, intr.height):
            if actual_w * intr.height != actual_h * intr.width:
                aspect_actual = float(actual_w) / float(actual_h)
                aspect_intr = float(intr.width) / float(intr.height)
                raise ValueError(
                    f"Frame {frame.id!r} image dimensions {(actual_w, actual_h)} aspect ratio "
                    f"({aspect_actual:.6f}) do not match intrinsics {(intr.width, intr.height)} ({aspect_intr:.6f})"
                )
            sx = float(actual_w) / float(intr.width)
            sy = float(actual_h) / float(intr.height)
            eff_intr = CameraIntrinsics(
                width=actual_w,
                height=actual_h,
                fx=intr.fx * sx,
                fy=intr.fy * sy,
                cx=intr.cx * sx,
                cy=intr.cy * sy,
                dist=intr.dist,
            )
        else:
            eff_intr = intr

        cache_key = (
            img_path.resolve(),
            eff_intr.width,
            eff_intr.height,
            eff_intr.fx,
            eff_intr.fy,
            eff_intr.cx,
            eff_intr.cy,
            tuple(eff_intr.dist or ()),
        )
        cached = image_cache.get(cache_key)
        if cached is not None:
            img_rgb, valid_mask, eff_intr, k_mat = cached
            if valid_mask is not None:
                any_undistorted = True
        else:
            # Undistortion keeps a second full-size copy plus a mask: count it against the budget too.
            budget.reserve(actual_w, actual_h * (2 if eff_intr.dist else 1), f"Frame {frame.id!r}")
            if cv2 is not None:
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                if bgr is None:
                    raise ValueError(f"Failed to decode image for frame {frame.id!r}: {img_path}")
                img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            else:
                with Image.open(img_path) as im:
                    img_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            if (int(img_rgb.shape[1]), int(img_rgb.shape[0])) != (actual_w, actual_h):
                raise ValueError(
                    f"Frame {frame.id!r} decoded size {img_rgb.shape[1]}x{img_rgb.shape[0]} differs from "
                    f"its header size {actual_w}x{actual_h}"
                )

            k_mat = np.array(
                [[eff_intr.fx, 0.0, eff_intr.cx], [0.0, eff_intr.fy, eff_intr.cy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            valid_mask = None
            if eff_intr.dist:
                if cv2 is None:
                    raise RuntimeError(
                        f"Frame {frame.id!r} has distortion coefficients {eff_intr.dist}, "
                        f"but OpenCV (cv2) is unavailable for undistortion"
                    )
                dist_arr = np.asarray(eff_intr.dist, dtype=np.float64)
                map_x, map_y = cv2.initUndistortRectifyMap(
                    k_mat,
                    dist_arr,
                    np.eye(3, dtype=np.float64),
                    k_mat,
                    (actual_w, actual_h),
                    cv2.CV_32FC1,
                )
                img_rgb = cv2.remap(
                    img_rgb,
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                valid_mask = cv2.remap(
                    np.ones((actual_h, actual_w), dtype=np.float32),
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
                any_undistorted = True
            image_cache[cache_key] = (img_rgb, valid_mask, eff_intr, k_mat)

        t_c2w = validate_se3_matrix(frame.t_cam_to_world, f"frame[{frame.id!r}].t_cam_to_world")
        frame_records.append(
            {
                "frame": frame,
                "intr": eff_intr,
                "k_mat": k_mat,
                "img_rgb": img_rgb,
                "valid_mask": valid_mask,
                "t_c2w": t_c2w,
            }
        )

    if bounds_xy_m is not None:
        if isinstance(bounds_xy_m, (str, bytes)) or not isinstance(bounds_xy_m, Sequence) or len(bounds_xy_m) != 4:
            raise ValueError("bounds_xy_m must be a 4-element sequence [x_min, x_max, y_min, y_max]")
        bounds = []
        for idx, v in enumerate(bounds_xy_m):
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float, np.integer, np.floating))
                or not math.isfinite(float(v))
            ):
                raise ValueError(f"bounds_xy_m[{idx}] must be a finite number, got {v!r}")
            bounds.append(float(v))
        x_min, x_max, y_min, y_max = bounds
        if x_max <= x_min or y_max <= y_min:
            raise ValueError(f"bounds_xy_m must satisfy x_max > x_min and y_max > y_min, got {bounds}")
    else:
        x_min, x_max, y_min, y_max = _infer_bounds_xy_m(parsed_bundle, frame_records)

    width_px = int(math.ceil((x_max - x_min) * px_per_m_f - 1e-9))
    height_px = int(math.ceil((y_max - y_min) * px_per_m_f - 1e-9))
    if width_px <= 0 or height_px <= 0:
        raise ValueError(f"Invalid canvas size {(width_px, height_px)} for bounds {[x_min, x_max, y_min, y_max]}")
    if width_px > max_canvas_i or height_px > max_canvas_i:
        raise ValueError(
            f"BEV canvas {(width_px, height_px)} exceeds max_canvas_px={max_canvas_i}"
        )

    us = np.arange(width_px, dtype=np.float64)[None, :]
    vs = np.arange(height_px, dtype=np.float64)[:, None]
    xs = x_min + us / px_per_m_f
    ys = y_max - vs / px_per_m_f

    table_z = float(parsed_bundle.table_z)
    sin_min_elev = math.sin(math.radians(5.0))

    accum_rgb = np.zeros((height_px, width_px, 3), dtype=np.float64)
    accum_w = np.zeros((height_px, width_px), dtype=np.float64)
    frames_used: list[str] = []

    for rec in frame_records:
        frame = rec["frame"]
        intr = rec["intr"]
        k_mat = rec["k_mat"]
        img_rgb = rec["img_rgb"]
        valid_mask = rec["valid_mask"]
        t_c2w = rec["t_c2w"]

        c_w = t_c2w[:3, 3]
        dz = table_z - float(c_w[2])
        if dz >= 0.0:
            # Camera is at or below the table plane; cannot view top of table
            continue

        t_w2c = np.linalg.inv(t_c2w)
        rot = t_w2c[:3, :3]
        trans = t_w2c[:3, 3]
        r1 = rot[:, 0]
        r2 = rot[:, 1]
        t_z = trans + rot[:, 2] * table_z

        # Homography H_world_to_img = K @ [r1, r2, t + r3 * table_z]
        h_world_to_img = k_mat @ np.column_stack([r1, r2, t_z])

        pc_z = r1[2] * xs + r2[2] * ys + t_z[2]

        # Project using H_world_to_img directly on homogeneous [x, y, 1]
        # Note: pc_z is identical to (h_world_to_img[2, 0]*xs + h_world_to_img[2, 1]*ys + h_world_to_img[2, 2])
        denom = np.where(pc_z > _MIN_DEPTH_M, pc_z, 1.0)
        ui = (h_world_to_img[0, 0] * xs + h_world_to_img[0, 1] * ys + h_world_to_img[0, 2]) / denom
        vi = (h_world_to_img[1, 0] * xs + h_world_to_img[1, 1] * ys + h_world_to_img[1, 2]) / denom

        dx = xs - float(c_w[0])
        dy = ys - float(c_w[1])
        ray_norm = np.sqrt(dx * dx + dy * dy + dz * dz)
        abs_ray_z_world = abs(dz) / np.maximum(ray_norm, 1e-9)

        valid = (
            (pc_z > _MIN_DEPTH_M)
            & (abs_ray_z_world >= sin_min_elev)
            & (ui >= 0.0)
            & (ui <= float(intr.width - 1))
            & (vi >= 0.0)
            & (vi <= float(intr.height - 1))
        )
        if valid_mask is not None and np.any(valid):
            u0 = np.clip(np.floor(ui).astype(np.int64), 0, intr.width - 1)
            v0 = np.clip(np.floor(vi).astype(np.int64), 0, intr.height - 1)
            u1 = np.clip(u0 + 1, 0, intr.width - 1)
            v1 = np.clip(v0 + 1, 0, intr.height - 1)
            valid = (
                valid
                & (valid_mask[v0, u0] >= 0.999)
                & (valid_mask[v0, u1] >= 0.999)
                & (valid_mask[v1, u0] >= 0.999)
                & (valid_mask[v1, u1] >= 0.999)
            )
        if not np.any(valid):
            continue

        if cv2 is not None:
            map_x = np.where(valid, ui, -1.0).astype(np.float32)
            map_y = np.where(valid, vi, -1.0).astype(np.float32)
            sampled = cv2.remap(
                img_rgb,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            ).astype(np.float64)
        else:
            sampled = _bilinear_sample_rgb(img_rgb, ui, vi, valid)

        weight = np.where(valid, (abs_ray_z_world**3) / np.maximum(pc_z, 0.1), 0.0)
        accum_rgb += sampled * weight[..., None]
        accum_w += weight
        frames_used.append(frame.id)

    covered = accum_w > 0.0
    if not np.any(covered) or not frames_used:
        raise ValueError("No valid BEV frames overlap bounds_xy_m")

    canvas = np.full((height_px, width_px, 3), (28, 32, 38), dtype=np.uint8)
    blended = np.clip(accum_rgb[covered] / accum_w[covered, None], 0.0, 255.0).astype(np.uint8)
    canvas[covered] = blended

    final_img, som_objects = _draw_bev_overlays(
        canvas,
        bundle=parsed_bundle,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        px_per_m=px_per_m_f,
        grid_step_m=grid_step_f,
        draw_som=draw_som,
        draw_robot_base=draw_robot_base,
    )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out_resolved.parent,
            prefix=f".{out_resolved.stem}_",
            suffix=".png",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        final_img.save(tmp_path, format="PNG")
        os.replace(tmp_path, out_resolved)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return {
        "output_path": str(out_resolved),
        "bounds_xy_m": [float(x_min), float(x_max), float(y_min), float(y_max)],
        "width_px": int(width_px),
        "height_px": int(height_px),
        "px_per_m": float(px_per_m_f),
        "frames_used": frames_used,
        "undistorted": bool(any_undistorted),
        "som_objects": som_objects,
    }
