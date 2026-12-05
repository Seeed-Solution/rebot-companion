"""Offline camera parity check between a stationary CaptureBundle and a compiled MuJoCo scene pack."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..s2r.images import _resolve_image_spec, center_crop_resize_rgb
from .camera_parity_landmarks import (
    CameraParityError,
    compute_center_crop_box,
    evaluate_frame_landmarks,
    extract_raw_landmarks,
    finite_number,
    parse_landmarks_by_frame,
    summarize_pixel_errors,
)
from .compile_mujoco import (
    MAX_OFFSCREEN_DIM,
    build_attached_verify_spec,
    build_standalone_verify_xml,
    check_offscreen_size,
    opencv_cam_to_mujoco_pos_xyaxes,
)
from .images import MAX_COMPARE_FRAMES, MAX_IMAGE_PIXELS, MAX_TOTAL_DECODED_PIXELS, DecodeBudget, probe_image_size
from .spec import (
    CameraIntrinsics,
    CaptureBundle,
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
            json.dump(payload, fh, indent=2, ensure_ascii=False, allow_nan=False)
            fh.write("\n")
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _file_identity(path: Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _ensure_headless_gl() -> None:
    """Default to EGL on headless Linux when MUJOCO_GL and display env vars are unset."""
    if (
        sys.platform.startswith("linux")
        and not os.environ.get("MUJOCO_GL")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        os.environ["MUJOCO_GL"] = "egl"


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
    _ensure_headless_gl()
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

    resolved_preprocess: Path | None = None
    if preprocess_path is not None:
        resolved_preprocess = _check_allowed_roots(Path(preprocess_path).expanduser(), allowed_roots, "preprocess")

    try:
        target_h, target_w, resize_method, preprocess_sha256 = _resolve_image_spec(resolved_preprocess, image_size)
    except Exception as exc:
        raise CameraParityError(f"invalid model image spec: {exc}") from exc

    if target_w * target_h > MAX_IMAGE_PIXELS:
        raise CameraParityError(
            f"model target size {target_w}x{target_h} = {target_w * target_h} pixels "
            f"exceeds {MAX_IMAGE_PIXELS} pixel limit"
        )

    pack = _check_allowed_roots(Path(pack_dir).expanduser(), allowed_roots, "pack_dir")
    if not pack.is_dir() or not (pack / "world.xml").is_file():
        raise CameraParityError(f"invalid scene pack directory (missing world.xml): {pack}")

    input_paths: set[Path] = {
        (pack / "world.xml").resolve(),
        (pack / "scene.json").resolve(),
        (pack / "scene_spec.json").resolve(),
    }
    if robot_xml is not None:
        input_paths.add(_check_allowed_roots(Path(robot_xml).expanduser(), allowed_roots, "robot_xml"))
    if resolved_preprocess is not None:
        input_paths.add(resolved_preprocess.resolve())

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
        try:
            raw_bundle = read_json_bounded(bpath)
        except ValueError as exc:
            raise CameraParityError(f"invalid CaptureBundle JSON: {exc}") from exc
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

    resolved_table_z = float(bundle.table_z) if table_z is None else finite_number(table_z, "table_z")
    if abs(float(bundle.table_z) - resolved_table_z) > 1e-4:
        raise CameraParityError(
            f"invalid pose/table_z: compare_bundle.table_z={bundle.table_z} mismatches table_z={resolved_table_z}"
        )
    scene_spec_path = pack / "scene_spec.json"
    if scene_spec_path.exists() or scene_spec_path.is_symlink():
        spec_checked = _check_allowed_roots(scene_spec_path, allowed_roots, "scene_spec.json")
        if spec_checked.is_file():
            spec_raw = read_json_bounded(spec_checked)
            if isinstance(spec_raw, dict) and spec_raw.get("table_z") is not None:
                spec_tz = finite_number(spec_raw["table_z"], "scene_spec.table_z")
                if abs(spec_tz - resolved_table_z) > 1e-4:
                    raise CameraParityError(
                        f"invalid pose/table_z: bundle table_z={resolved_table_z} "
                        f"mismatches scene pack table_z={spec_tz}"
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
    if len(bundle.frames) * target_w * target_h > MAX_TOTAL_DECODED_PIXELS:
        raise CameraParityError(
            f"total model-input pixels ({len(bundle.frames)} * {target_w}x{target_h}) "
            f"exceeds {MAX_TOTAL_DECODED_PIXELS} pixel budget"
        )

    raw_landmarks, lm_path = extract_raw_landmarks(
        landmarks, embedded_raw=embedded_landmarks, allowed_roots=allowed_roots
    )
    if lm_path is not None:
        input_paths.add(lm_path)
    landmarks_by_frame = parse_landmarks_by_frame(raw_landmarks, frame_ids=[f.id for f in bundle.frames])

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

        # Rectify directly from source pixels using native K_orig into (w_r, h_r) K_virt grid
        k_orig = np.array(
            [[intr.fx, 0.0, intr.cx], [0.0, intr.fy, intr.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        sy = float(h_r) / float(intr.height)
        fy_v = float(intr.fy) * sy
        fx_v = fy_v
        cx_v = float(w_r) / 2.0
        cy_v = float(h_r) / 2.0
        fovy_deg = math.degrees(2.0 * math.atan(float(h_r) / (2.0 * fy_v)))
        k_virt = np.array([[fx_v, 0.0, cx_v], [0.0, fy_v, cy_v], [0.0, 0.0, 1.0]], dtype=np.float64)

        lm_details, lm_raw_errs, lm_virt_errs = evaluate_frame_landmarks(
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
                "k_orig": k_orig,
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
    if report_path.exists() and not report_path.is_file():
        raise CameraParityError(f"report path exists and is not a regular file: {report_path}")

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

    input_identities = {ident for p in input_paths if (ident := _file_identity(p)) is not None}
    report_resolved = report_path.resolve()
    if report_resolved in input_paths or (
        (rep_id := _file_identity(report_path)) is not None and rep_id in input_identities
    ):
        raise CameraParityError(f"Output report path {report_resolved} collides with an input file")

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
    run_id = f"run_{uuid.uuid4().hex}"
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=False, exist_ok=False)

    committed = False
    renderers: dict[tuple[int, int], Any] = {}
    all_raw_errs: list[float] = []
    all_virt_errs: list[float] = []
    all_lm_details: list[dict[str, Any]] = []
    frame_reports: list[dict[str, Any]] = []
    crop_resize_frames: list[dict[str, Any]] = []
    model_path_results: list[tuple[str, np.ndarray, dict[str, Any]]] = []

    from .model_input_parity import compare_model_input_paths, summarize_model_input_parity

    try:
        def _get_renderer(w: int, h: int) -> Any:
            key = (w, h)
            if key not in renderers:
                renderers[key] = mujoco.Renderer(model, height=h, width=w)
            return renderers[key]

        alpha = float(overlay_alpha)
        for frame_idx, spec in enumerate(prepared_frames):
            frame = spec["frame"]
            intr = spec["intr"]
            w_r = spec["w_r"]
            h_r = spec["h_r"]
            dist_arr = np.asarray(intr.dist, dtype=np.float64) if intr.dist else np.zeros(5, dtype=np.float64)
            map_x, map_y = cv2.initUndistortRectifyMap(
                spec["k_orig"],
                dist_arr,
                np.eye(3, dtype=np.float64),
                spec["k_virt"],
                (w_r, h_r),
                cv2.CV_32FC1,
            )
            real_virt = cv2.remap(
                spec["real_rgb_full"],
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
            model_path_results.append((frame.id, path_parity.diff_hist, path_parity.stats))

            file_tag = f"{frame_idx:03d}_{frame.id}"
            image_arrays = {
                "raw_real_path": (f"raw_real_{file_tag}.png", real_virt),
                "raw_sim_path": (f"raw_sim_{file_tag}.png", sim_rgb),
                "raw_overlay_path": (f"raw_overlay_{file_tag}.png", raw_overlay),
                "raw_compare_path": (f"raw_compare_{file_tag}.png", raw_compare),
                "model_real_path": (f"model_real_{file_tag}.png", model_real),
                "model_sim_path": (f"model_sim_{file_tag}.png", model_sim),
                "model_overlay_path": (f"model_overlay_{file_tag}.png", model_overlay),
                "model_compare_path": (f"model_compare_{file_tag}.png", model_compare),
                "model_path_compare_path": (f"model_path_compare_{file_tag}.png", path_parity.compare_strip_rgb),
            }
            saved_images: dict[str, str] = {}
            for key, (fname, arr) in image_arrays.items():
                dest = run_dir / fname
                Image.fromarray(arr).save(dest)
                saved_images[key] = str(dest)

            crop_meta = {
                "frame_id": frame.id,
                "source_width": int(intr.width),
                "source_height": int(intr.height),
                "render_width": int(w_r),
                "render_height": int(h_r),
                "target_width": int(target_w),
                "target_height": int(target_h),
                "bridge_resize_method": resize_method,
                "runner_resize_method": "av_reformat_default",
                "source_bridge_crop": compute_center_crop_box(intr.height, intr.width, target_h, target_w),
                "render_bridge_crop": compute_center_crop_box(h_r, w_r, target_h, target_w),
                "aspect_mismatch": bool(intr.width * target_h != target_w * intr.height),
            }
            crop_resize_frames.append(crop_meta)

            raw_summary = summarize_pixel_errors(spec["lm_raw_errs"])
            virt_summary = summarize_pixel_errors(spec["lm_virt_errs"])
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

        overall_raw = summarize_pixel_errors(all_raw_errs)
        overall_virt = summarize_pixel_errors(all_virt_errs)
        model_input_parity_summary = summarize_model_input_parity(
            model_path_results,
            target_h=target_h,
            target_w=target_w,
            resize_method=resize_method,
        )
        report: dict[str, Any] = {
            "schema": CAMERA_PARITY_SCHEMA,
            "ok": True,
            "run_id": run_id,
            "run_dir": str(run_dir),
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
                "bridge_resize_method": resize_method,
                "runner_resize_method": "av_reformat_default",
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
        committed = True
        return report
    finally:
        for renderer in renderers.values():
            try:
                renderer.close()
            except Exception:
                pass
        renderers.clear()
        if not committed and run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)
