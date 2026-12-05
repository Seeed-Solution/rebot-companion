"""Offline camera parity check between a stationary CaptureBundle and a compiled MuJoCo scene pack."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..s2r.images import _resolve_image_spec, center_crop_resize_rgb
from .compile_mujoco import (
    MAX_OFFSCREEN_DIM,
    build_attached_verify_spec,
    build_standalone_verify_xml,
    check_offscreen_size,
    opencv_cam_to_mujoco_pos_xyaxes,
)
from .images import MAX_COMPARE_FRAMES, DecodeBudget, probe_image_size
from .spec import (
    CameraIntrinsics,
    CaptureBundle,
    CaptureFrame,
    _resolve_within,
    read_json_bounded,
    validate_se3_matrix,
)
from .verify import (
    _check_allowed_roots,
    _collect_xml_asset_paths,
    compose_overlay_and_compare,
)

CAMERA_PARITY_SCHEMA = 1
CAMERA_PARITY_REPORT_FILENAME = "camera_parity_report.json"


class CameraParityError(ValueError):
    """Raised when camera-parity inputs fail validation (fail-closed)."""


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise CameraParityError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise CameraParityError(f"{label} must be finite, got {value!r}")
    return out


def _finite_vec(value: Any, length: int, label: str) -> list[float]:
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, (list, tuple, np.ndarray)):
        raise CameraParityError(f"{label} must be a sequence of {length} numbers, got {type(value).__name__}")
    items = list(value)
    if len(items) != length:
        raise CameraParityError(f"{label} must have length {length}, got {len(items)}")
    return [_finite_number(v, f"{label}[{idx}]") for idx, v in enumerate(items)]


def compute_center_crop_box(src_h: int, src_w: int, target_h: int, target_w: int) -> dict[str, Any]:
    """Compute the exact center-crop rectangle used by ``rebot_companion.s2r.images.center_crop_resize_rgb``."""
    target_aspect = target_w / float(target_h)
    if src_w * target_h > target_w * src_h:
        crop_w = max(1, min(src_w, int(round(src_h * target_aspect))))
        x0 = (src_w - crop_w) // 2
        y0 = 0
        crop_h = src_h
        cropped = True
    elif src_w * target_h < target_w * src_h:
        crop_h = max(1, min(src_h, int(round(src_w / target_aspect))))
        x0 = 0
        y0 = (src_h - crop_h) // 2
        crop_w = src_w
        cropped = True
    else:
        x0, y0, crop_w, crop_h, cropped = 0, 0, src_w, src_h, False
    return {
        "x0": int(x0),
        "y0": int(y0),
        "width": int(crop_w),
        "height": int(crop_h),
        "aspect_cropped": bool(cropped),
    }


def _map_uv_to_model_input(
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
    return [float(u_out), float(v_out)], bool(in_crop)


def _intrinsics_match(a: CameraIntrinsics, b: CameraIntrinsics) -> bool:
    if a.width != b.width or a.height != b.height:
        return False
    if any(abs(x - y) > 1e-4 for x, y in ((a.fx, b.fx), (a.fy, b.fy), (a.cx, b.cx), (a.cy, b.cy))):
        return False
    da = list(a.dist) if a.dist else [0.0] * 5
    db = list(b.dist) if b.dist else [0.0] * 5
    max_len = max(len(da), len(db))
    da_pad = da + [0.0] * (max_len - len(da))
    db_pad = db + [0.0] * (max_len - len(db))
    return all(abs(x - y) <= 1e-6 for x, y in zip(da_pad, db_pad))


def _load_expected_intrinsics(
    intrinsics_spec: str | Path | CameraIntrinsics | dict[str, Any] | None,
    allowed_roots: Sequence[Path] | None,
) -> tuple[CameraIntrinsics | None, Path | None]:
    if intrinsics_spec is None:
        return None, None
    if isinstance(intrinsics_spec, CameraIntrinsics):
        return intrinsics_spec, None
    if isinstance(intrinsics_spec, dict):
        try:
            return CameraIntrinsics.from_dict(intrinsics_spec), None
        except ValueError as exc:
            raise CameraParityError(f"mismatched intrinsics: invalid expected intrinsics: {exc}") from exc
    if isinstance(intrinsics_spec, (str, Path)):
        ipath = _check_allowed_roots(Path(intrinsics_spec).expanduser(), allowed_roots, "intrinsics")
        if not ipath.is_file():
            raise CameraParityError(f"mismatched intrinsics: intrinsics file not found: {ipath}")
        raw = read_json_bounded(ipath)
        try:
            return CameraIntrinsics.from_dict(raw), ipath.resolve()
        except ValueError as exc:
            raise CameraParityError(f"mismatched intrinsics: invalid intrinsics file {ipath}: {exc}") from exc
    raise CameraParityError(f"mismatched intrinsics: unsupported intrinsics type {type(intrinsics_spec).__name__}")


def _extract_raw_landmarks(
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
            return read_json_bounded(lpath), lpath.resolve()
        return landmarks, None
    if embedded_raw is not None:
        return embedded_raw, None
    raise CameraParityError(
        "missing landmarks: provide --landmarks FILE or embed a non-empty 'landmarks' list in the CaptureBundle JSON"
    )


def _parse_landmarks_by_frame(
    raw: Any,
    *,
    frame_ids: list[str],
) -> dict[str, list[dict[str, Any]]]:
    entries: list[tuple[str | None, dict[str, Any]]] = []
    if isinstance(raw, dict):
        if "landmarks" in raw:
            items = raw["landmarks"]
            if not isinstance(items, list):
                raise CameraParityError("missing landmarks: 'landmarks' field must be a list")
            for item in items:
                if not isinstance(item, dict):
                    raise CameraParityError(f"invalid landmark entry: expected object, got {type(item).__name__}")
                entries.append((item.get("frame_id"), item))
        elif "frames" in raw and isinstance(raw["frames"], dict):
            for fid, items in raw["frames"].items():
                if not isinstance(items, list):
                    raise CameraParityError(f"invalid landmarks for frame {fid!r}: expected list")
                for item in items:
                    if not isinstance(item, dict):
                        raise CameraParityError(f"invalid landmark entry: expected object, got {type(item).__name__}")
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

        raw_name = item.get("name", item.get("id"))
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise CameraParityError(f"invalid landmark[{idx}]: non-empty string 'name' is required")
        name = raw_name.strip()
        if name in seen_names[fid]:
            raise CameraParityError(f"invalid landmark[{idx}]: duplicate landmark name {name!r} in frame {fid!r}")
        seen_names[fid].add(name)

        if "world_xyz" not in item:
            raise CameraParityError(f"invalid landmark {name!r}: missing required 'world_xyz' [x, y, z]")
        world_xyz = _finite_vec(item["world_xyz"], 3, f"landmark[{name!r}].world_xyz")

        uv_key = None
        for candidate in ("real_uv", "observed_uv", "uv"):
            if candidate in item and item[candidate] is not None:
                uv_key = candidate
                break
        if uv_key is None:
            raise CameraParityError(f"invalid landmark {name!r}: missing required 'real_uv' [u, v]")
        real_uv = _finite_vec(item[uv_key], 2, f"landmark[{name!r}].{uv_key}")

        by_frame[fid].append({"name": name, "frame_id": fid, "world_xyz": world_xyz, "real_uv": real_uv})

    for fid in frame_ids:
        if not by_frame[fid]:
            raise CameraParityError(f"missing landmarks: frame {fid!r} has zero landmark correspondences")
    return by_frame


def _summarize_errors(errors: Sequence[float]) -> dict[str, float | int]:
    arr = np.asarray(errors, dtype=np.float64)
    rms = math.sqrt(float(np.mean(arr * arr)))
    p95 = float(np.percentile(arr, 95))
    max_val = float(np.max(arr))
    return {
        "count": int(arr.size),
        "rms_px": round(rms, 6),
        "p95_px": round(p95, 6),
        "max_px": round(max_val, 6),
    }


def _evaluate_frame_landmarks(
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
        if p_c[2] <= 1e-6:
            raise CameraParityError(
                f"invalid pose: landmark {lm['name']!r} in frame {frame.id!r} projects behind camera "
                f"(z_cam={p_c[2]:.4f} m)"
            )

        proj_raw, _ = cv2.projectPoints(p_c.reshape(1, 1, 3), zero_vec, zero_vec, k_orig, dist_arr)
        u_sim = float(proj_raw[0, 0, 0])
        v_sim = float(proj_raw[0, 0, 1])
        err_raw = math.hypot(u_sim - u_real, v_sim - v_real)

        uv_virt_sim = (k_virt @ (p_c / p_c[2]))[:2]
        real_pt = np.array([[[u_real, v_real]]], dtype=np.float64)
        uv_virt_real = cv2.undistortPoints(real_pt, k_orig, dist_arr, P=k_virt)[0, 0]
        err_virt = math.hypot(float(uv_virt_sim[0] - uv_virt_real[0]), float(uv_virt_sim[1] - uv_virt_real[1]))

        model_real_uv, real_in_crop = _map_uv_to_model_input(
            float(uv_virt_real[0]),
            float(uv_virt_real[1]),
            src_h=h_r,
            src_w=w_r,
            target_h=target_h,
            target_w=target_w,
        )
        model_sim_uv, sim_in_crop = _map_uv_to_model_input(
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


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def run_camera_parity(
    pack_dir: str | Path,
    compare_bundle: str | Path | CaptureBundle,
    output_dir: str | Path,
    *,
    landmarks: str | Path | Sequence[dict[str, Any]] | dict[str, Any] | None = None,
    table_z: float | None = None,
    robot_xml: str | Path | None = None,
    overlay_alpha: float = 0.45,
    max_render_width: int = 640,
    preprocess_path: str | Path | None = None,
    image_size: tuple[int, int] | None = None,
    expected_intrinsics: str | Path | CameraIntrinsics | dict[str, Any] | None = None,
    latency_pairs: str | Path | None = None,
    bundle_dir: str | Path | None = None,
    allowed_roots: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Compare a stationary CaptureBundle against a compiled scene pack and write images + schema-1 report."""
    import cv2
    import mujoco
    from PIL import Image

    if (
        isinstance(overlay_alpha, bool)
        or not math.isfinite(float(overlay_alpha))
        or not (0.0 <= float(overlay_alpha) <= 1.0)
    ):
        raise CameraParityError(f"overlay_alpha must be in [0.0, 1.0], got {overlay_alpha!r}")
    if isinstance(max_render_width, bool) or not isinstance(max_render_width, int) or max_render_width <= 0:
        raise CameraParityError(f"max_render_width must be a positive int, got {max_render_width!r}")
    if max_render_width > MAX_OFFSCREEN_DIM:
        raise CameraParityError(f"max_render_width={max_render_width} exceeds {MAX_OFFSCREEN_DIM} px")

    try:
        target_h, target_w, resize_method, preprocess_sha256 = _resolve_image_spec(preprocess_path, image_size)
    except Exception as exc:
        raise CameraParityError(f"invalid model image spec: {exc}") from exc

    pack = _check_allowed_roots(Path(pack_dir).expanduser(), allowed_roots, "pack_dir")
    if not pack.is_dir() or not (pack / "world.xml").is_file():
        raise CameraParityError(f"invalid scene pack directory (missing world.xml): {pack}")

    input_paths: set[Path] = {
        (pack / "world.xml").resolve(),
        (pack / "scene.json").resolve(),
        (pack / "scene_spec.json").resolve(),
    }
    if robot_xml is not None:
        input_paths.add(Path(robot_xml).expanduser().resolve())
    if preprocess_path is not None:
        input_paths.add(Path(preprocess_path).expanduser().resolve())

    latency_report_dict: dict[str, Any] | None = None
    if latency_pairs is not None:
        from .latency_probe import LatencyProbeError, load_and_analyze_latency_pairs

        lat_path = _check_allowed_roots(Path(latency_pairs).expanduser(), allowed_roots, "latency_pairs")
        input_paths.add(lat_path.resolve())
        try:
            latency_report_dict = load_and_analyze_latency_pairs(lat_path).to_dict()
        except LatencyProbeError as exc:
            raise CameraParityError(f"invalid latency pairs: {exc}") from exc

    embedded_landmarks: Any = None
    bundle_path_str: str | None = None
    if isinstance(compare_bundle, (str, Path)):
        bpath = _check_allowed_roots(Path(compare_bundle).expanduser(), allowed_roots, "compare_bundle")
        if not bpath.is_file():
            raise CameraParityError(f"compare_bundle not found: {bpath}")
        input_paths.add(bpath.resolve())
        bundle_path_str = str(bpath.resolve())
        raw_bundle = read_json_bounded(bpath)
        if not isinstance(raw_bundle, dict):
            raise CameraParityError("CaptureBundle JSON must be an object")
        embedded_landmarks = raw_bundle.get("landmarks")
        try:
            bundle = CaptureBundle.from_dict(raw_bundle)
        except ValueError as exc:
            msg = str(exc)
            if any(tok in msg.lower() for tok in ("t_cam_to_world", "pose", "rotation", "matrix", "se3")):
                raise CameraParityError(f"invalid pose: {msg}") from exc
            if "intrinsics" in msg.lower():
                raise CameraParityError(f"mismatched intrinsics: {msg}") from exc
            raise CameraParityError(msg) from exc
        resolved_bundle_dir = bpath.parent if bundle_dir is None else Path(bundle_dir).expanduser().resolve()
    elif isinstance(compare_bundle, CaptureBundle):
        bundle = compare_bundle
        resolved_bundle_dir = pack if bundle_dir is None else Path(bundle_dir).expanduser().resolve()
    else:
        raise CameraParityError(
            f"compare_bundle must be a path or CaptureBundle, got {type(compare_bundle).__name__}"
        )

    resolved_table_z = float(bundle.table_z) if table_z is None else _finite_number(table_z, "table_z")
    if abs(float(bundle.table_z) - resolved_table_z) > 1e-4:
        raise CameraParityError(
            f"invalid pose/table_z: compare_bundle.table_z={bundle.table_z} mismatches table_z={resolved_table_z}"
        )
    scene_spec_path = pack / "scene_spec.json"
    if scene_spec_path.is_file():
        spec_raw = read_json_bounded(scene_spec_path)
        if isinstance(spec_raw, dict) and spec_raw.get("table_z") is not None:
            spec_tz = _finite_number(spec_raw["table_z"], "scene_spec.table_z")
            if abs(spec_tz - resolved_table_z) > 1e-4:
                raise CameraParityError(
                    f"invalid pose/table_z: bundle table_z={resolved_table_z} mismatches scene pack table_z={spec_tz}"
                )

    exp_intr, exp_intr_path = _load_expected_intrinsics(expected_intrinsics, allowed_roots)
    if exp_intr_path is not None:
        input_paths.add(exp_intr_path)

    if not bundle.frames:
        raise CameraParityError("invalid pose: CaptureBundle contains zero frames")
    if len(bundle.frames) > MAX_COMPARE_FRAMES:
        raise CameraParityError(
            f"compare_bundle has {len(bundle.frames)} frames, exceeding limit {MAX_COMPARE_FRAMES}"
        )

    raw_landmarks, lm_path = _extract_raw_landmarks(
        landmarks, embedded_raw=embedded_landmarks, allowed_roots=allowed_roots
    )
    if lm_path is not None:
        input_paths.add(lm_path)
    landmarks_by_frame = _parse_landmarks_by_frame(raw_landmarks, frame_ids=[f.id for f in bundle.frames])

    budget = DecodeBudget()
    decoded_full_by_path: dict[Path, np.ndarray] = {}
    prepared_frames: list[dict[str, Any]] = []
    extra_cameras: list[dict[str, Any]] = []

    for frame in bundle.frames:
        if not frame.pose_valid:
            raise CameraParityError(f"invalid pose: frame {frame.id!r} has pose_valid=False")
        if frame.t_cam_to_world is None:
            raise CameraParityError(f"invalid pose: frame {frame.id!r} is missing t_cam_to_world")
        try:
            validate_se3_matrix(frame.t_cam_to_world, f"frame[{frame.id!r}].t_cam_to_world")
        except ValueError as exc:
            raise CameraParityError(f"invalid pose: {exc}") from exc

        if frame.intrinsics is None and bundle.camera_intrinsics is None:
            raise CameraParityError(f"mismatched intrinsics: frame {frame.id!r} has no camera intrinsics")
        if (
            frame.intrinsics is not None
            and bundle.camera_intrinsics is not None
            and not _intrinsics_match(frame.intrinsics, bundle.camera_intrinsics)
        ):
            raise CameraParityError(
                f"mismatched intrinsics: frame {frame.id!r} intrinsics do not match bundle camera_intrinsics"
            )
        intr = frame.intrinsics or bundle.camera_intrinsics
        assert intr is not None
        if exp_intr is not None and not _intrinsics_match(intr, exp_intr):
            raise CameraParityError(
                f"mismatched intrinsics: frame {frame.id!r} intrinsics do not match expected intrinsics"
            )
        if intr.cx > float(intr.width) or intr.cy > float(intr.height):
            raise CameraParityError(
                f"mismatched intrinsics: frame {frame.id!r} principal point ({intr.cx}, {intr.cy}) "
                f"exceeds image size ({intr.width}x{intr.height})"
            )

        if not frame.image_path:
            raise CameraParityError(f"missing image_path for frame {frame.id!r}")
        img_path = _resolve_within(resolved_bundle_dir, frame.image_path)
        _check_allowed_roots(img_path, allowed_roots, f"frame[{frame.id!r}].image_path")
        input_paths.add(img_path.resolve())
        if not img_path.is_file():
            raise CameraParityError(f"frame {frame.id!r} image not found: {img_path}")

        actual_w, actual_h = probe_image_size(img_path, f"Frame {frame.id!r}")
        if (actual_w, actual_h) != (intr.width, intr.height):
            raise CameraParityError(
                f"mismatched intrinsics: frame {frame.id!r} image size {(actual_w, actual_h)} "
                f"does not match intrinsics {(intr.width, intr.height)}"
            )

        if intr.width > max_render_width:
            scale = max_render_width / float(intr.width)
            w_r = int(max_render_width)
            h_r = max(1, int(round(intr.height * scale)))
        else:
            w_r = int(intr.width)
            h_r = int(intr.height)
        check_offscreen_size(w_r, h_r, source_name=f"Frame {frame.id!r} camera-parity render")

        img_key = img_path.resolve()
        real_rgb_full = decoded_full_by_path.get(img_key)
        if real_rgb_full is None:
            budget.reserve(actual_w, actual_h, f"Frame {frame.id!r}")
            with Image.open(img_path) as im:
                real_rgb_full = np.asarray(im.convert("RGB"), dtype=np.uint8)
            decoded_full_by_path[img_key] = real_rgb_full

        if (w_r, h_r) != (actual_w, actual_h):
            real_rgb_scaled = np.asarray(
                Image.fromarray(real_rgb_full).resize((w_r, h_r), Image.BILINEAR),
                dtype=np.uint8,
            )
        else:
            real_rgb_scaled = real_rgb_full

        sx = float(w_r) / float(intr.width)
        sy = float(h_r) / float(intr.height)
        k_src = np.array(
            [[intr.fx * sx, 0.0, intr.cx * sx], [0.0, intr.fy * sy, intr.cy * sy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        fy_v = float(intr.fy) * sy
        fx_v = fy_v
        cx_v = float(w_r) / 2.0
        cy_v = float(h_r) / 2.0
        fovy_deg = math.degrees(2.0 * math.atan(float(h_r) / (2.0 * fy_v)))
        k_virt = np.array([[fx_v, 0.0, cx_v], [0.0, fy_v, cy_v], [0.0, 0.0, 1.0]], dtype=np.float64)

        lm_details, lm_raw_errs, lm_virt_errs = _evaluate_frame_landmarks(
            frame=frame,
            intr=intr,
            landmarks=landmarks_by_frame[frame.id],
            k_virt=k_virt,
            w_r=w_r,
            h_r=h_r,
            target_h=target_h,
            target_w=target_w,
        )

        pos, xyaxes = opencv_cam_to_mujoco_pos_xyaxes(frame.t_cam_to_world)
        cam_name = f"matched_{frame.id}"
        extra_cameras.append({"name": cam_name, "pos": pos, "xyaxes": xyaxes, "fovy": fovy_deg})
        prepared_frames.append(
            {
                "frame": frame,
                "intr": intr,
                "real_rgb_full": real_rgb_full,
                "real_rgb_scaled": real_rgb_scaled,
                "k_src": k_src,
                "k_virt": k_virt,
                "w_r": w_r,
                "h_r": h_r,
                "fx_v": fx_v,
                "fy_v": fy_v,
                "cx_v": cx_v,
                "cy_v": cy_v,
                "fovy_deg": fovy_deg,
                "cam_name": cam_name,
                "lm_details": lm_details,
                "lm_raw_errs": lm_raw_errs,
                "lm_virt_errs": lm_virt_errs,
            }
        )

    out_raw = Path(output_dir).expanduser()
    if out_raw.is_symlink():
        raise CameraParityError(f"Refusing symlink output_dir: {out_raw}")
    if out_raw.exists() and not out_raw.is_dir():
        raise CameraParityError(f"output_dir must be a directory: {out_raw}")
    out_dir = _check_allowed_roots(out_raw, allowed_roots, "output_dir")

    report_path = out_dir / CAMERA_PARITY_REPORT_FILENAME
    if report_path.is_symlink():
        raise CameraParityError(f"Refusing symlink report path: {report_path}")

    candidate_paths: list[Path] = [report_path.resolve()]
    for spec in prepared_frames:
        fid = spec["frame"].id
        for prefix in (
            "raw_real",
            "raw_sim",
            "raw_overlay",
            "raw_compare",
            "model_real",
            "model_sim",
            "model_overlay",
            "model_compare",
            "model_path_compare",
        ):
            candidate_paths.append((out_dir / f"{prefix}_{fid}.png").resolve())

    if robot_xml is None:
        xml_str = build_standalone_verify_xml(
            pack,
            table_z=resolved_table_z,
            extra_cameras=extra_cameras,
            allowed_roots=allowed_roots,
        )
        input_paths.update(_collect_xml_asset_paths(xml_str))
        attached_spec = None
    else:
        attached_spec, asset_paths = build_attached_verify_spec(
            pack,
            table_z=resolved_table_z,
            extra_cameras=extra_cameras,
            robot_xml=robot_xml,
            allowed_roots=allowed_roots,
        )
        input_paths.update(asset_paths)
        xml_str = None

    for cand in candidate_paths:
        if cand in input_paths:
            raise CameraParityError(f"Output path {cand} collides with an input file")

    offscreen_w = max(spec["w_r"] for spec in prepared_frames)
    offscreen_h = max(spec["h_r"] for spec in prepared_frames)
    check_offscreen_size(offscreen_w, offscreen_h, source_name="camera-parity renders")

    model = attached_spec.compile() if attached_spec is not None else mujoco.MjModel.from_xml_string(xml_str)
    if int(model.nflex) != 0 or int(model.nskin) != 0:
        raise CameraParityError(
            f"Unsupported compiled MuJoCo features: nflex={int(model.nflex)}, nskin={int(model.nskin)}"
        )

    for spec in prepared_frames:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, spec["cam_name"])
        if cid < 0:
            raise CameraParityError(f"Camera {spec['cam_name']!r} missing from compiled MuJoCo model")
        model.cam_projection[cid] = 0
        model.cam_fovy[cid] = float(spec["fovy_deg"])
        model.cam_sensorsize[cid] = [0.0, 0.0]
        model.cam_intrinsic[cid] = [0.0, 0.0, 0.0, 0.0]

    model.vis.global_.offwidth = int(offscreen_w)
    model.vis.global_.offheight = int(offscreen_h)

    data_init = mujoco.MjData(model)
    mujoco.mj_forward(model, data_init)

    out_dir.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []
    renderers: dict[tuple[int, int], Any] = {}
    all_raw_errs: list[float] = []
    all_virt_errs: list[float] = []
    all_lm_details: list[dict[str, Any]] = []
    frame_reports: list[dict[str, Any]] = []
    crop_resize_frames: list[dict[str, Any]] = []
    model_path_results: list[tuple[str, Any]] = []

    from .model_input_parity import compare_model_input_paths, summarize_model_input_parity

    try:
        def _get_renderer(w: int, h: int) -> Any:
            key = (w, h)
            if key not in renderers:
                renderers[key] = mujoco.Renderer(model, height=h, width=w)
            return renderers[key]

        alpha = float(overlay_alpha)
        for spec in prepared_frames:
            frame = spec["frame"]
            intr = spec["intr"]
            w_r = spec["w_r"]
            h_r = spec["h_r"]
            dist_arr = np.asarray(intr.dist, dtype=np.float64) if intr.dist else np.zeros(5, dtype=np.float64)
            map_x, map_y = cv2.initUndistortRectifyMap(
                spec["k_src"],
                dist_arr,
                np.eye(3, dtype=np.float64),
                spec["k_virt"],
                (w_r, h_r),
                cv2.CV_32FC1,
            )
            real_virt = cv2.remap(
                spec["real_rgb_scaled"],
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )

            renderer = _get_renderer(w_r, h_r)
            renderer.update_scene(data_init, camera=spec["cam_name"])
            sim_rgb = renderer.render()

            raw_overlay, raw_compare = compose_overlay_and_compare(real_virt, sim_rgb, alpha=alpha)

            model_real = center_crop_resize_rgb(real_virt, target_h, target_w, resize_method=resize_method)
            model_sim = center_crop_resize_rgb(sim_rgb, target_h, target_w, resize_method=resize_method)
            model_overlay, model_compare = compose_overlay_and_compare(model_real, model_sim, alpha=alpha)

            path_parity = compare_model_input_paths(
                spec["real_rgb_full"],
                target_h,
                target_w,
                resize_method=resize_method,
            )
            model_path_results.append((frame.id, path_parity))

            image_arrays = {
                "raw_real_path": (f"raw_real_{frame.id}.png", real_virt),
                "raw_sim_path": (f"raw_sim_{frame.id}.png", sim_rgb),
                "raw_overlay_path": (f"raw_overlay_{frame.id}.png", raw_overlay),
                "raw_compare_path": (f"raw_compare_{frame.id}.png", raw_compare),
                "model_real_path": (f"model_real_{frame.id}.png", model_real),
                "model_sim_path": (f"model_sim_{frame.id}.png", model_sim),
                "model_overlay_path": (f"model_overlay_{frame.id}.png", model_overlay),
                "model_compare_path": (f"model_compare_{frame.id}.png", model_compare),
                "model_path_compare_path": (f"model_path_compare_{frame.id}.png", path_parity.compare_strip_rgb),
            }
            saved_images: dict[str, str] = {}
            for key, (fname, arr) in image_arrays.items():
                dest = out_dir / fname
                Image.fromarray(arr).save(dest)
                written_files.append(dest)
                saved_images[key] = str(dest)

            crop_meta = {
                "frame_id": frame.id,
                "source_width": int(intr.width),
                "source_height": int(intr.height),
                "render_width": int(w_r),
                "render_height": int(h_r),
                "target_width": int(target_w),
                "target_height": int(target_h),
                "resize_method": resize_method,
                "source_bridge_crop": compute_center_crop_box(intr.height, intr.width, target_h, target_w),
                "render_bridge_crop": compute_center_crop_box(h_r, w_r, target_h, target_w),
                "aspect_mismatch": bool(intr.width * target_h != target_w * intr.height),
            }
            crop_resize_frames.append(crop_meta)

            raw_summary = _summarize_errors(spec["lm_raw_errs"])
            virt_summary = _summarize_errors(spec["lm_virt_errs"])
            all_raw_errs.extend(spec["lm_raw_errs"])
            all_virt_errs.extend(spec["lm_virt_errs"])
            all_lm_details.extend(spec["lm_details"])

            frame_reports.append(
                {
                    "frame_id": frame.id,
                    "camera_name": spec["cam_name"],
                    "source_width": int(intr.width),
                    "source_height": int(intr.height),
                    "render_width": int(w_r),
                    "render_height": int(h_r),
                    "fovy_deg": round(float(spec["fovy_deg"]), 6),
                    "intrinsics": intr.to_dict(),
                    "virtual_intrinsics": {
                        "width": int(w_r),
                        "height": int(h_r),
                        "fx": float(spec["fx_v"]),
                        "fy": float(spec["fy_v"]),
                        "cx": float(spec["cx_v"]),
                        "cy": float(spec["cy_v"]),
                    },
                    "crop_resize": crop_meta,
                    "model_input_parity": path_parity.stats,
                    "landmarks": {
                        "count": raw_summary["count"],
                        "rms_px": raw_summary["rms_px"],
                        "p95_px": raw_summary["p95_px"],
                        "max_px": raw_summary["max_px"],
                        "virtual_rms_px": virt_summary["rms_px"],
                        "virtual_p95_px": virt_summary["p95_px"],
                        "virtual_max_px": virt_summary["max_px"],
                    },
                    "images": saved_images,
                }
            )
    except Exception:
        for fpath in written_files:
            fpath.unlink(missing_ok=True)
        raise
    finally:
        for renderer in renderers.values():
            try:
                renderer.close()
            except Exception:
                pass
        renderers.clear()

    overall_raw = _summarize_errors(all_raw_errs)
    overall_virt = _summarize_errors(all_virt_errs)
    model_input_parity_summary = summarize_model_input_parity(
        model_path_results,
        target_h=target_h,
        target_w=target_w,
        resize_method=resize_method,
    )
    report: dict[str, Any] = {
        "schema": CAMERA_PARITY_SCHEMA,
        "ok": True,
        "pack_dir": str(pack),
        "bundle_path": bundle_path_str,
        "output_dir": str(out_dir),
        "report_path": str(report_path),
        "table_z": float(resolved_table_z),
        "overlay_alpha": float(overlay_alpha),
        "frame_count": len(frame_reports),
        "crop_resize": {
            "target_width": int(target_w),
            "target_height": int(target_h),
            "resize_method": resize_method,
            "preprocess_sha256": preprocess_sha256,
            "frames": crop_resize_frames,
        },
        "model_input_parity": model_input_parity_summary,
        "landmarks": {
            "count": overall_raw["count"],
            "rms_px": overall_raw["rms_px"],
            "p95_px": overall_raw["p95_px"],
            "max_px": overall_raw["max_px"],
            "virtual_rms_px": overall_virt["rms_px"],
            "virtual_p95_px": overall_virt["p95_px"],
            "virtual_max_px": overall_virt["max_px"],
            "per_landmark": all_lm_details,
        },
        "frames": frame_reports,
        "latency": latency_report_dict,
    }
    _write_json_atomic(report_path, report)
    return report
