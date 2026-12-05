"""Headless MuJoCo stability verification, camera-matched rendering, and robot collision check."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .compile_mujoco import (
    MAX_OFFSCREEN_DIM,
    build_attached_verify_spec,
    build_standalone_verify_xml,
    check_offscreen_size,
    opencv_cam_to_mujoco_pos_xyaxes,
)
from .images import MAX_COMPARE_FRAMES, DecodeBudget, probe_image_size
from .spec import CaptureBundle, CaptureFrame, _resolve_within

VERIFY_MANIFEST_SCHEMA = "rebot-real2sim-verify/v1"


@dataclass
class BodyVerifyResult:
    """Physics verification summary for a single free-joint body."""

    name: str
    initial_pos: list[float]
    final_pos: list[float]
    displacement_m: float
    max_speed_mps: float
    min_z_m: float
    has_nan: bool
    ok: bool
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "initial_pos": list(self.initial_pos),
            "final_pos": list(self.final_pos),
            "displacement_m": self.displacement_m,
            "max_speed_mps": self.max_speed_mps,
            "min_z_m": self.min_z_m,
            "has_nan": self.has_nan,
            "ok": self.ok,
            "issues": list(self.issues),
        }


@dataclass
class VerifyReport:
    """Overall physics and rendering verification report for a compiled scene pack."""

    ok: bool
    sim_time_s: float
    bodies: list[BodyVerifyResult] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    renders: list[str] = field(default_factory=list)
    render_note: str = ""
    matched_renders: list[dict[str, Any]] = field(default_factory=list)
    robot_collisions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "sim_time_s": self.sim_time_s,
            "bodies": [b.to_dict() for b in self.bodies],
            "issues": list(self.issues),
            "renders": list(self.renders),
            "render_note": self.render_note,
            "matched_renders": list(self.matched_renders),
            "robot_collisions": list(self.robot_collisions),
        }


def compose_overlay_and_compare(
    real_rgb: np.ndarray,
    sim_rgb: np.ndarray,
    *,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend ``real_rgb`` and ``sim_rgb`` and concatenate ``[real | sim | overlay]`` horizontally."""
    if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"overlay_alpha must be in [0.0, 1.0], got {alpha!r}")
    real_arr = np.asarray(real_rgb, dtype=np.uint8)
    sim_arr = np.asarray(sim_rgb, dtype=np.uint8)
    if real_arr.ndim != 3 or real_arr.shape[2] != 3 or sim_arr.shape != real_arr.shape:
        raise ValueError(
            f"overlay inputs must be matching (H, W, 3) RGB uint8 arrays, got {real_arr.shape} vs {sim_arr.shape}"
        )
    a = float(alpha)
    overlay_rgb = np.clip(
        (1.0 - a) * real_arr.astype(np.float32) + a * sim_arr.astype(np.float32),
        0.0,
        255.0,
    ).astype(np.uint8)
    compare_rgb = np.concatenate([real_arr, sim_arr, overlay_rgb], axis=1)
    return overlay_rgb, compare_rgb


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


def _prepare_matched_frames(
    compare_bundle: str | Path | CaptureBundle,
    *,
    pack: Path,
    table_z: float,
    max_render_width: int,
    allowed_roots: Sequence[Path] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[Path], list[str]]:
    input_paths: set[Path] = set()
    if isinstance(compare_bundle, (str, Path)):
        bpath = _check_allowed_roots(Path(compare_bundle).expanduser(), allowed_roots, "compare_bundle")
        input_paths.add(bpath.resolve())
        bundle = CaptureBundle.load_json(bpath)
        bundle_dir = bpath.parent
    elif isinstance(compare_bundle, CaptureBundle):
        bundle = compare_bundle
        bundle_dir = pack
    else:
        raise ValueError(f"compare_bundle must be a path or CaptureBundle, got {type(compare_bundle).__name__}")

    if abs(float(bundle.table_z) - float(table_z)) > 1e-4:
        raise ValueError(
            f"compare_bundle.table_z={bundle.table_z} mismatches verify table_z={table_z} (> 1e-4 m)"
        )

    for frame in bundle.frames:
        if frame.image_path:
            input_paths.add(_resolve_within(bundle_dir, frame.image_path).resolve())
    if bundle.snapshot_path:
        snap = Path(bundle.snapshot_path).expanduser()
        snap_resolved = snap.resolve() if snap.is_absolute() else (bundle_dir / snap).resolve()
        input_paths.add(snap_resolved)

    from PIL import Image

    prepared: list[dict[str, Any]] = []
    extra_cameras: list[dict[str, Any]] = []
    frame_issues: list[str] = []

    valid_frames: list[CaptureFrame] = [
        f for f in bundle.frames if f.pose_valid and f.t_cam_to_world is not None and bool(f.image_path)
    ]
    if len(valid_frames) > MAX_COMPARE_FRAMES:
        raise ValueError(
            f"compare_bundle has {len(valid_frames)} renderable frames, above the {MAX_COMPARE_FRAMES} frame limit"
        )
    budget = DecodeBudget()
    # Frames sharing one image file share one decoded (and downscaled) copy.
    decoded_by_path: dict[Path, np.ndarray] = {}
    for frame in valid_frames:
        intr = frame.intrinsics or bundle.camera_intrinsics
        if intr is None:
            continue
        img_path = _resolve_within(bundle_dir, frame.image_path)
        _check_allowed_roots(img_path, allowed_roots, f"frame[{frame.id!r}].image_path")
        if not img_path.is_file():
            frame_issues.append(f"Frame {frame.id!r} image not found: {img_path}")
            continue

        try:
            actual_w, actual_h = probe_image_size(img_path, f"Frame {frame.id!r}")
        except ValueError as exc:
            frame_issues.append(str(exc))
            continue
        if (actual_w, actual_h) != (intr.width, intr.height):
            raise ValueError(
                f"Frame {frame.id!r} image dimensions {(actual_w, actual_h)} do not match "
                f"intrinsics {(intr.width, intr.height)}"
            )

        if intr.width > max_render_width:
            scale = max_render_width / float(intr.width)
            w_r = int(max_render_width)
            h_r = max(1, int(round(intr.height * scale)))
        else:
            w_r = int(intr.width)
            h_r = int(intr.height)
        check_offscreen_size(w_r, h_r, source_name=f"Frame {frame.id!r} matched render")

        img_key = img_path.resolve()
        real_rgb = decoded_by_path.get(img_key)
        if real_rgb is None:
            budget.reserve(actual_w, actual_h, f"Frame {frame.id!r}")
            try:
                with Image.open(img_path) as im:
                    if (w_r, h_r) != (actual_w, actual_h):
                        im.draft("RGB", (w_r, h_r))  # JPEG: decode at a reduced scale when possible
                    rgb_im = im.convert("RGB")
                    if rgb_im.size != (w_r, h_r):
                        rgb_im = rgb_im.resize((w_r, h_r), Image.BILINEAR)
                    real_rgb = np.asarray(rgb_im, dtype=np.uint8)
            except Exception as exc:
                frame_issues.append(f"Frame {frame.id!r} failed to decode image {img_path}: {exc}")
                continue
            decoded_by_path[img_key] = real_rgb
        # Source intrinsics at the stored (possibly downscaled) image resolution.
        sx = float(w_r) / float(intr.width)
        sy = float(h_r) / float(intr.height)
        k_src = np.array(
            [[intr.fx * sx, 0.0, intr.cx * sx], [0.0, intr.fy * sy, intr.cy * sy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

        fy_v = float(intr.fy) * (float(h_r) / float(intr.height))
        fx_v = fy_v
        cx_v = float(w_r) / 2.0
        cy_v = float(h_r) / 2.0
        fovy_deg = math.degrees(2.0 * math.atan(float(h_r) / (2.0 * fy_v)))

        pos, xyaxes = opencv_cam_to_mujoco_pos_xyaxes(frame.t_cam_to_world)
        cam_name = f"matched_{frame.id}"
        extra_cameras.append({"name": cam_name, "pos": pos, "xyaxes": xyaxes, "fovy": fovy_deg})
        prepared.append(
            {
                "frame": frame,
                "intr": intr,
                "real_rgb": real_rgb,
                "k_src": k_src,
                "w_r": w_r,
                "h_r": h_r,
                "fx_v": fx_v,
                "fy_v": fy_v,
                "cx_v": cx_v,
                "cy_v": cy_v,
                "fovy_deg": fovy_deg,
                "cam_name": cam_name,
            }
        )

    return prepared, extra_cameras, input_paths, frame_issues


def _collect_xml_asset_paths(xml_str: str) -> set[Path]:
    paths: set[Path] = set()
    root = ET.fromstring(xml_str)
    for asset_elem in root.findall("asset"):
        for child in asset_elem:
            tag = child.tag.split("}")[-1].lower() if isinstance(child.tag, str) else ""
            if tag not in ("mesh", "texture"):
                continue
            for attr, val in child.attrib.items():
                attr_l = attr.split("}")[-1].lower()
                if (attr_l == "file" or attr_l.startswith("file")) and val:
                    paths.add(Path(val).resolve())
    return paths


def _publish_verify_manifest(
    *,
    manifest_path: Path,
    rdir: Path,
    run_id: str,
    run_dir: Path,
    sim_time_s: float,
    renders: list[str],
    matched_renders: list[dict[str, Any]],
) -> None:
    manifest_payload = {
        "schema": VERIFY_MANIFEST_SCHEMA,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "ok": True,
        "sim_time_s": float(sim_time_s),
        "renders": list(renders),
        "matched_renders": list(matched_renders),
    }
    tmp_manifest_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=rdir,
            prefix=".verify_manifest_",
            suffix=".json",
            delete=False,
        ) as fh:
            tmp_manifest_path = Path(fh.name)
            json.dump(manifest_payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_manifest_path, manifest_path)
        tmp_manifest_path = None
    finally:
        if tmp_manifest_path is not None and tmp_manifest_path.exists():
            tmp_manifest_path.unlink(missing_ok=True)


def verify_scene_pack(
    pack_dir: str | Path,
    *,
    duration_s: float = 2.0,
    table_z: float = 0.0,
    max_displacement_m: float = 0.25,
    max_speed_mps: float = 5.0,
    min_z_margin_m: float = 0.05,
    render_dir: str | Path | None = None,
    compare_bundle: str | Path | CaptureBundle | None = None,
    robot_xml: str | Path | None = None,
    overlay_alpha: float = 0.45,
    max_render_width: int = 640,
    allowed_roots: Sequence[Path] | None = None,
    robot_base_to_world: Any | None = None,
) -> VerifyReport:
    """Simulate a compiled scene pack in MuJoCo, check stability, matched renders, and robot collisions.

    ``robot_xml`` is attached at ``robot_base_to_world`` (4x4); by default at the robot mount and rail
    position saved in the pack's ``scene_spec.json`` (from the capture bundle's ``robot_mount``).
    """
    import mujoco

    if isinstance(duration_s, bool) or duration_s < 0.0 or not math.isfinite(duration_s):
        raise ValueError(f"duration_s must be non-negative and finite, got {duration_s!r}")
    if isinstance(table_z, bool) or not math.isfinite(float(table_z)):
        raise ValueError(f"table_z must be finite, got {table_z!r}")
    if (
        isinstance(overlay_alpha, bool)
        or not math.isfinite(float(overlay_alpha))
        or not (0.0 <= float(overlay_alpha) <= 1.0)
    ):
        raise ValueError(f"overlay_alpha must be in [0.0, 1.0], got {overlay_alpha!r}")
    if isinstance(max_render_width, bool) or not isinstance(max_render_width, int) or max_render_width <= 0:
        raise ValueError(f"max_render_width must be a positive int, got {max_render_width!r}")
    if max_render_width > MAX_OFFSCREEN_DIM:
        raise ValueError(f"max_render_width={max_render_width} exceeds {MAX_OFFSCREEN_DIM} px")

    if compare_bundle is not None and render_dir is None:
        raise ValueError("compare_bundle requires render_dir")

    pack = _check_allowed_roots(Path(pack_dir).expanduser(), allowed_roots, "pack_dir")
    input_paths: set[Path] = {
        (pack / "world.xml").resolve(),
        (pack / "scene.json").resolve(),
        (pack / "scene_spec.json").resolve(),
    }
    if robot_xml is not None:
        input_paths.add(Path(robot_xml).expanduser().resolve())

    all_issues: list[str] = []
    matched_specs: list[dict[str, Any]] = []
    extra_cameras: list[dict[str, Any]] | None = None

    if compare_bundle is not None:
        matched_specs, extra_cameras, bundle_inputs, frame_issues = _prepare_matched_frames(
            compare_bundle,
            pack=pack,
            table_z=float(table_z),
            max_render_width=max_render_width,
            allowed_roots=allowed_roots,
        )
        input_paths.update(bundle_inputs)
        all_issues.extend(frame_issues)
        if not matched_specs:
            all_issues.append("compare_bundle contains zero valid renderable frames")

    # Offscreen framebuffer size used by every renderer below; bounded before any renderer exists.
    offscreen_w = max([640, *(spec["w_r"] for spec in matched_specs)])
    offscreen_h = max([480, *(spec["h_r"] for spec in matched_specs)])
    check_offscreen_size(offscreen_w, offscreen_h, source_name="verification renders")

    rdir: Path | None = None
    manifest_path: Path | None = None
    run_id = ""
    run_dir: Path | None = None
    target_candidates: list[Path] = []
    if render_dir is not None:
        rdir_raw = Path(render_dir).expanduser()
        if rdir_raw.is_symlink():
            raise ValueError(f"Refusing symlink render_dir: {rdir_raw}")
        if rdir_raw.exists() and not rdir_raw.is_dir():
            raise ValueError(f"render_dir must be a directory: {rdir_raw}")
        rdir = _check_allowed_roots(rdir_raw, allowed_roots, "render_dir")
        manifest_path = rdir / "verify_manifest.json"
        if manifest_path.is_symlink():
            raise ValueError(f"Refusing symlink verify_manifest.json: {manifest_path}")
        if manifest_path.exists() and not manifest_path.is_file():
            raise ValueError(f"verify_manifest.json must be a regular file: {manifest_path}")

        run_id = f"run_{uuid.uuid4().hex}"
        run_dir = rdir / run_id
        candidate_filenames = ["top.png", "oblique.png"]
        for spec in matched_specs:
            fid = spec["frame"].id
            candidate_filenames.extend([f"sim_{fid}.png", f"overlay_{fid}.png", f"compare_{fid}.png"])

        target_candidates = [manifest_path.resolve()]
        for fname in candidate_filenames:
            target_candidates.append((run_dir / fname).resolve())
        for cand in target_candidates:
            if cand in input_paths:
                raise ValueError(f"Render output path {cand} collides with an input file")

    if robot_xml is None:
        xml_str = build_standalone_verify_xml(
            pack,
            table_z=table_z,
            extra_cameras=extra_cameras,
            allowed_roots=allowed_roots,
        )
        input_paths.update(_collect_xml_asset_paths(xml_str))
        attached_spec = None
    else:
        attached_spec, asset_paths = build_attached_verify_spec(
            pack,
            table_z=table_z,
            extra_cameras=extra_cameras,
            robot_xml=robot_xml,
            allowed_roots=allowed_roots,
            robot_base_to_world=robot_base_to_world,
        )
        input_paths.update(asset_paths)
        xml_str = None

    if manifest_path is not None:
        for cand in target_candidates:
            if cand in input_paths:
                raise ValueError(f"Render output path {cand} collides with an input file")
        if manifest_path.exists():
            try:
                existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(
                    f"Refusing to overwrite unrelated existing {manifest_path}: invalid JSON ({exc})"
                ) from exc
            if (
                not isinstance(existing_manifest, dict)
                or existing_manifest.get("schema") != VERIFY_MANIFEST_SCHEMA
            ):
                raise ValueError(
                    f"Refusing to overwrite unrelated existing {manifest_path}: "
                    f"missing schema {VERIFY_MANIFEST_SCHEMA!r}"
                )

    model = attached_spec.compile() if attached_spec is not None else mujoco.MjModel.from_xml_string(xml_str)
    if int(model.nflex) != 0 or int(model.nskin) != 0:
        raise ValueError(
            f"Unsupported compiled MuJoCo features: nflex={int(model.nflex)}, nskin={int(model.nskin)} (expected 0)"
        )

    injected_cams: list[tuple[str, float]] = [("top", 45.0), ("oblique", 45.0)]
    for spec in matched_specs:
        injected_cams.append((spec["cam_name"], float(spec["fovy_deg"])))
    for cam_name, expected_fovy_deg in injected_cams:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cid >= 0:
            model.cam_projection[cid] = 0
            model.cam_fovy[cid] = float(expected_fovy_deg)
            model.cam_sensorsize[cid] = [0.0, 0.0]
            model.cam_intrinsic[cid] = [0.0, 0.0, 0.0, 0.0]

    # Initial state (pre-step) for matched-camera visual comparison & robot penetration check
    data_init = mujoco.MjData(model)
    mujoco.mj_forward(model, data_init)

    robot_collisions: list[dict[str, Any]] = []
    if robot_xml is not None:
        robot_gids: list[tuple[int, str]] = []
        scene_gids: list[tuple[int, str]] = []
        for gid in range(int(model.ngeom)):
            if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
                continue
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gname == "verify_table":
                continue
            if gname.startswith("__robot_"):
                if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                    is_horizontal = abs(float(data_init.geom_xmat[gid].reshape(3, 3)[2, 2])) > 0.99
                    near_table = abs(float(data_init.geom_xpos[gid][2]) - float(table_z)) <= 0.02
                    if is_horizontal and near_table:
                        continue
                robot_gids.append((gid, gname.removeprefix("__robot_")))
            else:
                scene_gids.append((gid, gname or f"scene_geom_{gid}"))

        if not robot_gids:
            raise ValueError("robot_xml contains no collision geoms")

        fromto = np.zeros(6, dtype=np.float64)
        for g_robot, robot_label in robot_gids:
            for g_scene, scene_label in scene_gids:
                fromto.fill(0.0)
                dist = float(mujoco.mj_geomDistance(model, data_init, g_robot, g_scene, 0.0, fromto))
                if dist < -1e-3:
                    penetration_m = -dist
                    mid = [float(0.5 * (fromto[i] + fromto[i + 3])) for i in range(3)]
                    robot_collisions.append(
                        {
                            "robot_geom": robot_label,
                            "scene_geom": scene_label,
                            "penetration_m": penetration_m,
                            "pos": mid,
                        }
                    )
                    all_issues.append(
                        f"Robot collision: {robot_label} penetrates {scene_label} "
                        f"by {penetration_m * 1000.0:.2f} mm"
                    )

    # Independent MjData for physics gravity-settle verification
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    tracked: list[dict[str, Any]] = []
    for jnt_id in range(model.njnt):
        if model.jnt_type[jnt_id] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        body_id = int(model.jnt_bodyid[jnt_id])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
        qpos_adr = int(model.jnt_qposadr[jnt_id])
        dof_adr = int(model.jnt_dofadr[jnt_id])
        init_pos = np.array(data.qpos[qpos_adr : qpos_adr + 3], dtype=np.float64)
        tracked.append(
            {
                "name": name,
                "qpos_adr": qpos_adr,
                "dof_adr": dof_adr,
                "init_pos": init_pos,
                "max_speed": 0.0,
                "min_z": float(init_pos[2]) if np.isfinite(init_pos[2]) else float("nan"),
                "has_nan": bool(not np.all(np.isfinite(init_pos))),
            }
        )

    global_nan = bool(not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)))

    while data.time < duration_s and not global_nan:
        mujoco.mj_step(model, data)
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            global_nan = True
        for item in tracked:
            q_adr = item["qpos_adr"]
            d_adr = item["dof_adr"]
            q_slice = data.qpos[q_adr : q_adr + 7]
            v_slice = data.qvel[d_adr : d_adr + 6]
            if not np.all(np.isfinite(q_slice)) or not np.all(np.isfinite(v_slice)):
                item["has_nan"] = True
                continue
            speed = float(np.linalg.norm(v_slice[:3]))
            if speed > item["max_speed"]:
                item["max_speed"] = speed
            z_val = float(q_slice[2])
            if math.isnan(item["min_z"]) or z_val < item["min_z"]:
                item["min_z"] = z_val
        if global_nan:
            break

    body_results: list[BodyVerifyResult] = []
    if global_nan:
        all_issues.append("Simulation state contains NaN or Inf values")

    for item in tracked:
        q_adr = item["qpos_adr"]
        final_pos_arr = np.array(data.qpos[q_adr : q_adr + 3], dtype=np.float64)
        init_pos_arr = item["init_pos"]
        body_issues: list[str] = []

        if item["has_nan"] or not np.all(np.isfinite(final_pos_arr)):
            item["has_nan"] = True
            displacement = float("nan")
            body_issues.append(f"{item['name']}: non-finite state detected")
        else:
            displacement = float(np.linalg.norm(final_pos_arr - init_pos_arr))
            if item["max_speed"] > max_speed_mps:
                body_issues.append(
                    f"{item['name']}: max speed {item['max_speed']:.3f} m/s exceeds {max_speed_mps:.3f} m/s"
                )
            if displacement > max_displacement_m:
                body_issues.append(
                    f"{item['name']}: displacement {displacement:.3f} m exceeds {max_displacement_m:.3f} m"
                )
            if float(final_pos_arr[2]) < table_z - min_z_margin_m:
                body_issues.append(
                    f"{item['name']}: final_z {float(final_pos_arr[2]):.3f} m "
                    f"fell below table_z - margin ({table_z - min_z_margin_m:.3f} m)"
                )
            elif float(item["min_z"]) < table_z - min_z_margin_m:
                body_issues.append(
                    f"{item['name']}: min_z {float(item['min_z']):.3f} m "
                    f"tunneled below table_z - margin ({table_z - min_z_margin_m:.3f} m)"
                )

        body_ok = len(body_issues) == 0
        all_issues.extend(body_issues)
        body_results.append(
            BodyVerifyResult(
                name=item["name"],
                initial_pos=[float(v) for v in init_pos_arr],
                final_pos=[float(v) for v in final_pos_arr],
                displacement_m=displacement,
                max_speed_mps=float(item["max_speed"]),
                min_z_m=float(item["min_z"]),
                has_nan=bool(item["has_nan"]),
                ok=body_ok,
                issues=body_issues,
            )
        )

    renders: list[str] = []
    matched_renders: list[dict[str, Any]] = []
    render_note = ""
    if rdir is not None and run_dir is not None and manifest_path is not None:
        rdir.mkdir(parents=True, exist_ok=True)
        staging_run_dir = run_dir
        staging_run_dir.mkdir(parents=True, exist_ok=False)
        committed = False
        try:
            renderers: dict[tuple[int, int], Any] = {}
            try:
                from PIL import Image

                if matched_specs:
                    import cv2

                # The XML's own <visual><global offwidth/offheight> is replaced, not enlarged: the
                # framebuffer only needs to fit the renders made here (bounded above).
                model.vis.global_.offwidth = int(offscreen_w)
                model.vis.global_.offheight = int(offscreen_h)

                def _get_renderer(w: int, h: int) -> Any:
                    key = (w, h)
                    if key not in renderers:
                        renderers[key] = mujoco.Renderer(model, height=h, width=w)
                    return renderers[key]

                default_renderer = _get_renderer(640, 480)
                for cam_name in ("top", "oblique"):
                    default_renderer.update_scene(data, camera=cam_name)
                    rgb = default_renderer.render()
                    final_png = staging_run_dir / f"{cam_name}.png"
                    Image.fromarray(rgb).save(final_png)
                    renders.append(str(final_png))

                alpha = float(overlay_alpha)
                for spec in matched_specs:
                    frame = spec["frame"]
                    intr = spec["intr"]
                    w_r = spec["w_r"]
                    h_r = spec["h_r"]
                    k_src = spec["k_src"]
                    dist_arr = (
                        np.asarray(intr.dist, dtype=np.float64) if intr.dist else np.zeros(5, dtype=np.float64)
                    )
                    k_virt = np.array(
                        [[spec["fx_v"], 0.0, spec["cx_v"]], [0.0, spec["fy_v"], spec["cy_v"]], [0.0, 0.0, 1.0]],
                        dtype=np.float64,
                    )
                    map_x, map_y = cv2.initUndistortRectifyMap(
                        k_src,
                        dist_arr,
                        np.eye(3, dtype=np.float64),
                        k_virt,
                        (w_r, h_r),
                        cv2.CV_32FC1,
                    )
                    real_virt = cv2.remap(
                        spec["real_rgb"],
                        map_x,
                        map_y,
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=(0, 0, 0),
                    )

                    m_renderer = _get_renderer(w_r, h_r)
                    m_renderer.update_scene(data_init, camera=spec["cam_name"])
                    sim_rgb = m_renderer.render()

                    overlay_rgb, compare_rgb = compose_overlay_and_compare(real_virt, sim_rgb, alpha=alpha)

                    sim_name = f"sim_{frame.id}.png"
                    overlay_name = f"overlay_{frame.id}.png"
                    compare_name = f"compare_{frame.id}.png"
                    sim_path = staging_run_dir / sim_name
                    overlay_path = staging_run_dir / overlay_name
                    compare_path = staging_run_dir / compare_name
                    Image.fromarray(sim_rgb).save(sim_path)
                    Image.fromarray(overlay_rgb).save(overlay_path)
                    Image.fromarray(compare_rgb).save(compare_path)

                    matched_renders.append(
                        {
                            "frame_id": frame.id,
                            "camera_name": spec["cam_name"],
                            "width": w_r,
                            "height": h_r,
                            "fovy_deg": spec["fovy_deg"],
                            "virtual_intrinsics": {
                                "width": w_r,
                                "height": h_r,
                                "fx": spec["fx_v"],
                                "fy": spec["fy_v"],
                                "cx": spec["cx_v"],
                                "cy": spec["cy_v"],
                            },
                            "sim_path": str(sim_path),
                            "overlay_path": str(overlay_path),
                            "compare_path": str(compare_path),
                        }
                    )
            finally:
                close_exc: Exception | None = None
                for renderer in renderers.values():
                    try:
                        renderer.close()
                    except Exception as exc:
                        if close_exc is None:
                            close_exc = exc
                renderers.clear()
                if close_exc is not None:
                    raise close_exc

            if compare_bundle is not None and not matched_renders and not any(
                "zero valid" in iss.lower() for iss in all_issues
            ):
                all_issues.append("compare_bundle produced zero matched renders")

            if len(all_issues) == 0:
                _publish_verify_manifest(
                    manifest_path=manifest_path,
                    rdir=rdir,
                    run_id=run_id,
                    run_dir=staging_run_dir,
                    sim_time_s=float(data.time),
                    renders=renders,
                    matched_renders=matched_renders,
                )
                committed = True
            else:
                renders.clear()
                matched_renders.clear()
        except Exception as exc:
            renders.clear()
            matched_renders.clear()
            render_note = f"Headless render unavailable: {exc}"
            if compare_bundle is not None:
                all_issues.append(f"Matched render failed: {exc}")
        finally:
            if not committed and staging_run_dir.exists():
                shutil.rmtree(staging_run_dir, ignore_errors=True)

    return VerifyReport(
        ok=len(all_issues) == 0,
        sim_time_s=float(data.time),
        bodies=body_results,
        issues=all_issues,
        renders=renders,
        render_note=render_note,
        matched_renders=matched_renders,
        robot_collisions=robot_collisions,
    )
