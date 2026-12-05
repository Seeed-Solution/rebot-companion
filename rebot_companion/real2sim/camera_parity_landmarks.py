"""Landmark validation, projection, and center-crop coordinate helpers for camera-parity."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .spec import CameraIntrinsics, CaptureFrame, read_json_bounded
from .verify import _check_allowed_roots


class CameraParityError(ValueError):
    """Raised when camera-parity inputs fail validation (fail-closed)."""


def finite_number(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise CameraParityError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise CameraParityError(f"{label} must be finite, got {value!r}")
    return out


def finite_vec(value: Any, length: int, label: str) -> list[float]:
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, (list, tuple, np.ndarray)):
        raise CameraParityError(f"{label} must be a sequence of {length} numbers, got {type(value).__name__}")
    items = list(value)
    if len(items) != length:
        raise CameraParityError(f"{label} must have length {length}, got {len(items)}")
    return [finite_number(v, f"{label}[{idx}]") for idx, v in enumerate(items)]


def compute_center_crop_box(src_h: int, src_w: int, target_h: int, target_w: int) -> dict[str, Any]:
    """Compute the exact center-crop rectangle used by ``rebot_companion.s2r.images.center_crop_resize_rgb``."""
    target_aspect = target_w / float(target_h)
    if src_w * target_h > target_w * src_h:
        crop_w = max(1, min(src_w, int(round(src_h * target_aspect))))
        x0 = (src_w - crop_w) // 2
        y0 = 0
        crop_h = src_h
    elif src_w * target_h < target_w * src_h:
        crop_h = max(1, min(src_h, int(round(src_w / target_aspect))))
        x0 = 0
        y0 = (src_h - crop_h) // 2
        crop_w = src_w
    else:
        x0, y0, crop_w, crop_h = 0, 0, src_w, src_h
    return {
        "x0": int(x0),
        "y0": int(y0),
        "width": int(crop_w),
        "height": int(crop_h),
        "aspect_cropped": bool(crop_w != src_w or crop_h != src_h),
    }


def map_uv_to_model_input(
    u: float,
    v: float,
    *,
    src_h: int,
    src_w: int,
    target_h: int,
    target_w: int,
) -> tuple[list[float], bool]:
    box = compute_center_crop_box(src_h, src_w, target_h, target_w)
    u_crop = u - float(box["x0"])
    v_crop = v - float(box["y0"])
    in_crop = (0.0 <= u_crop < float(box["width"])) and (0.0 <= v_crop < float(box["height"]))
    u_out = (u_crop + 0.5) * (float(target_w) / float(box["width"])) - 0.5
    v_out = (v_crop + 0.5) * (float(target_h) / float(box["height"])) - 0.5
    if not (math.isfinite(u_out) and math.isfinite(v_out)):
        raise CameraParityError(f"non-finite model-input landmark coordinates ({u_out}, {v_out})")
    return [float(u_out), float(v_out)], bool(in_crop)


def extract_raw_landmarks(
    landmarks: str | Path | Sequence[dict[str, Any]] | dict[str, Any] | None,
    *,
    embedded_raw: Any,
    allowed_roots: Sequence[Path] | None,
) -> tuple[Any, Path | None]:
    if landmarks is not None:
        if isinstance(landmarks, (str, Path)):
            lpath = _check_allowed_roots(Path(landmarks).expanduser(), allowed_roots, "landmarks")
            if not lpath.is_file():
                raise CameraParityError(f"missing landmarks: file not found: {lpath}")
            try:
                return read_json_bounded(lpath), lpath.resolve()
            except ValueError as exc:
                raise CameraParityError(f"missing landmarks: failed to parse {lpath}: {exc}") from exc
        return landmarks, None
    if embedded_raw is not None:
        return embedded_raw, None
    raise CameraParityError(
        "missing landmarks: provide --landmarks FILE or embed a non-empty 'landmarks' list in the CaptureBundle JSON"
    )


def parse_landmarks_by_frame(
    raw: Any,
    *,
    frame_ids: list[str],
) -> dict[str, list[dict[str, Any]]]:
    entries: list[tuple[str | None, dict[str, Any]]] = []
    if isinstance(raw, dict):
        has_landmarks = "landmarks" in raw
        has_frames = "frames" in raw
        if has_landmarks and has_frames:
            raise CameraParityError("invalid landmarks: JSON object cannot specify both 'landmarks' and 'frames'")
        if has_landmarks:
            items = raw["landmarks"]
            if not isinstance(items, list):
                raise CameraParityError("missing landmarks: 'landmarks' field must be a list")
            for item in items:
                if not isinstance(item, dict):
                    raise CameraParityError(f"invalid landmark entry: expected object, got {type(item).__name__}")
                entries.append((item.get("frame_id"), item))
        elif has_frames and isinstance(raw["frames"], dict):
            for fid, items in raw["frames"].items():
                if not isinstance(items, list):
                    raise CameraParityError(f"invalid landmarks for frame {fid!r}: expected list")
                for item in items:
                    if not isinstance(item, dict):
                        raise CameraParityError(f"invalid landmark entry: expected object, got {type(item).__name__}")
                    if "frame_id" in item and item["frame_id"] is not None and str(item["frame_id"]) != str(fid):
                        raise CameraParityError(
                            f"invalid landmark entry: conflicting frame_id {item['frame_id']!r} under frames[{fid!r}]"
                        )
                    entries.append((str(fid), item))
        else:
            raise CameraParityError(
                "missing landmarks: landmarks JSON object must contain 'landmarks' list or 'frames' mapping"
            )
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                raise CameraParityError(f"invalid landmark entry: expected object, got {type(item).__name__}")
            entries.append((item.get("frame_id"), item))
    else:
        raise CameraParityError(f"missing landmarks: expected list or object, got {type(raw).__name__}")

    if not entries:
        raise CameraParityError("missing landmarks: at least one 3D-to-2D landmark correspondence is required")

    frame_id_set = set(frame_ids)
    by_frame: dict[str, list[dict[str, Any]]] = {fid: [] for fid in frame_ids}
    seen_names: dict[str, set[str]] = {fid: set() for fid in frame_ids}

    for idx, (raw_fid, item) in enumerate(entries):
        if raw_fid is None:
            if len(frame_ids) == 1:
                fid = frame_ids[0]
            else:
                raise CameraParityError(
                    f"invalid landmark[{idx}]: 'frame_id' is required when CaptureBundle has multiple frames"
                )
        else:
            if not isinstance(raw_fid, str) or raw_fid not in frame_id_set:
                raise CameraParityError(
                    f"invalid landmark[{idx}]: unknown frame_id {raw_fid!r} (expected one of {frame_ids})"
                )
            fid = raw_fid

        has_name = "name" in item and item["name"] is not None
        has_id = "id" in item and item["id"] is not None
        if has_name and has_id:
            if not isinstance(item["name"], str) or not isinstance(item["id"], str):
                raise CameraParityError(f"invalid landmark[{idx}]: 'name' and 'id' must be strings")
            if item["name"].strip() != item["id"].strip():
                raise CameraParityError(
                    f"invalid landmark[{idx}]: conflicting 'name' ({item['name']!r}) and 'id' ({item['id']!r})"
                )
        raw_name = item.get("name", item.get("id"))
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise CameraParityError(f"invalid landmark[{idx}]: non-empty string 'name' is required")
        name = raw_name.strip()
        if name in seen_names[fid]:
            raise CameraParityError(f"invalid landmark[{idx}]: duplicate landmark name {name!r} in frame {fid!r}")
        seen_names[fid].add(name)

        if "world_xyz" not in item:
            raise CameraParityError(f"invalid landmark {name!r}: missing required 'world_xyz' [x, y, z]")
        world_xyz = finite_vec(item["world_xyz"], 3, f"landmark[{name!r}].world_xyz")

        present_uv_keys = [k for k in ("real_uv", "observed_uv", "uv") if k in item and item[k] is not None]
        if not present_uv_keys:
            raise CameraParityError(f"invalid landmark {name!r}: missing required 'real_uv' [u, v]")
        if len(present_uv_keys) > 1:
            raise CameraParityError(
                f"invalid landmark {name!r}: conflicting UV keys {present_uv_keys}; specify only one"
            )
        uv_key = present_uv_keys[0]
        real_uv = finite_vec(item[uv_key], 2, f"landmark[{name!r}].{uv_key}")

        by_frame[fid].append({"name": name, "frame_id": fid, "world_xyz": world_xyz, "real_uv": real_uv})

    for fid in frame_ids:
        if not by_frame[fid]:
            raise CameraParityError(f"missing landmarks: frame {fid!r} has zero landmark correspondences")
    return by_frame


def summarize_pixel_errors(errors: Sequence[float]) -> dict[str, float | int]:
    arr = np.asarray(errors, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise CameraParityError("landmark pixel errors contain non-finite or empty values")
    sq = arr * arr
    if not np.all(np.isfinite(sq)):
        raise CameraParityError("landmark squared pixel errors overflowed float64")
    rms = math.sqrt(float(np.mean(sq)))
    p95 = float(np.percentile(arr, 95))
    max_val = float(np.max(arr))
    if not (math.isfinite(rms) and math.isfinite(p95) and math.isfinite(max_val)):
        raise CameraParityError("landmark summary statistics produced non-finite values")
    return {
        "count": int(arr.size),
        "rms_px": round(rms, 6),
        "p95_px": round(p95, 6),
        "max_px": round(max_val, 6),
    }


def evaluate_frame_landmarks(
    *,
    frame: CaptureFrame,
    intr: CameraIntrinsics,
    landmarks: list[dict[str, Any]],
    k_virt: np.ndarray,
    w_r: int,
    h_r: int,
    target_h: int,
    target_w: int,
) -> tuple[list[dict[str, Any]], list[float], list[float]]:
    import cv2

    assert frame.t_cam_to_world is not None
    t_c2w = np.asarray(frame.t_cam_to_world, dtype=np.float64)
    t_w2c = np.linalg.inv(t_c2w)
    k_orig = np.array(
        [[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_arr = np.asarray(intr.dist, dtype=np.float64) if intr.dist else np.zeros(5, dtype=np.float64)
    zero_vec = np.zeros((3, 1), dtype=np.float64)

    details: list[dict[str, Any]] = []
    raw_errors: list[float] = []
    virt_errors: list[float] = []

    for lm in landmarks:
        u_real, v_real = lm["real_uv"]
        if not (0.0 <= u_real < float(intr.width) and 0.0 <= v_real < float(intr.height)):
            raise CameraParityError(
                f"invalid landmark {lm['name']!r} in frame {frame.id!r}: real_uv={[u_real, v_real]} "
                f"is outside image bounds ({intr.width}x{intr.height})"
            )

        p_w = np.array([lm["world_xyz"][0], lm["world_xyz"][1], lm["world_xyz"][2], 1.0], dtype=np.float64)
        p_c = (t_w2c @ p_w)[:3]
        if not np.all(np.isfinite(p_c)):
            raise CameraParityError(
                f"invalid landmark {lm['name']!r} in frame {frame.id!r}: non-finite camera-frame coordinates"
            )
        if p_c[2] <= 1e-6:
            raise CameraParityError(
                f"invalid pose: landmark {lm['name']!r} in frame {frame.id!r} projects behind camera "
                f"(z_cam={p_c[2]:.4f} m)"
            )

        proj_raw, _ = cv2.projectPoints(p_c.reshape(1, 1, 3), zero_vec, zero_vec, k_orig, dist_arr)
        u_sim = float(proj_raw[0, 0, 0])
        v_sim = float(proj_raw[0, 0, 1])
        if not (math.isfinite(u_sim) and math.isfinite(v_sim)):
            raise CameraParityError(
                f"invalid landmark {lm['name']!r} in frame {frame.id!r}: projection produced non-finite coordinates"
            )
        err_raw = math.hypot(u_sim - u_real, v_sim - v_real)
        if not math.isfinite(err_raw):
            raise CameraParityError(
                f"invalid landmark {lm['name']!r} in frame {frame.id!r}: raw pixel error overflowed"
            )

        uv_virt_sim = (k_virt @ (p_c / p_c[2]))[:2]
        real_pt = np.array([[[u_real, v_real]]], dtype=np.float64)
        uv_virt_real = cv2.undistortPoints(real_pt, k_orig, dist_arr, P=k_virt)[0, 0]
        if not (np.all(np.isfinite(uv_virt_sim)) and np.all(np.isfinite(uv_virt_real))):
            raise CameraParityError(
                f"invalid landmark {lm['name']!r} in frame {frame.id!r}: virtual projection produced non-finite values"
            )
        err_virt = math.hypot(float(uv_virt_sim[0] - uv_virt_real[0]), float(uv_virt_sim[1] - uv_virt_real[1]))
        if not math.isfinite(err_virt):
            raise CameraParityError(
                f"invalid landmark {lm['name']!r} in frame {frame.id!r}: virtual pixel error overflowed"
            )

        model_real_uv, real_in_crop = map_uv_to_model_input(
            float(uv_virt_real[0]),
            float(uv_virt_real[1]),
            src_h=h_r,
            src_w=w_r,
            target_h=target_h,
            target_w=target_w,
        )
        model_sim_uv, sim_in_crop = map_uv_to_model_input(
            float(uv_virt_sim[0]),
            float(uv_virt_sim[1]),
            src_h=h_r,
            src_w=w_r,
            target_h=target_h,
            target_w=target_w,
        )

        raw_errors.append(err_raw)
        virt_errors.append(err_virt)
        details.append(
            {
                "name": lm["name"],
                "frame_id": frame.id,
                "world_xyz": [float(v) for v in lm["world_xyz"]],
                "real_uv": [round(u_real, 4), round(v_real, 4)],
                "sim_uv": [round(u_sim, 4), round(v_sim, 4)],
                "error_px": round(err_raw, 6),
                "real_virtual_uv": [round(float(uv_virt_real[0]), 4), round(float(uv_virt_real[1]), 4)],
                "sim_virtual_uv": [round(float(uv_virt_sim[0]), 4), round(float(uv_virt_sim[1]), 4)],
                "virtual_error_px": round(err_virt, 6),
                "model_real_uv": [round(model_real_uv[0], 4), round(model_real_uv[1], 4)],
                "model_sim_uv": [round(model_sim_uv[0], 4), round(model_sim_uv[1], 4)],
                "in_model_crop": bool(real_in_crop and sim_in_crop),
            }
        )

    return details, raw_errors, virt_errors
