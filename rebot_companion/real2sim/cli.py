"""CLI entry point ``rebot-real2sim`` for scan2sim, build, verify, and deploy."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .camera_parity import run_camera_parity
from .compile_mujoco import compile_mujoco_scene_pack
from .scan2sim import MATERIAL_DENSITY_KG_M3, scan_to_sim_asset
from .spec import CaptureBundle, SceneSpec, capture_bundle_to_scene_spec, validate_id
from .verify import verify_scene_pack


def _cmd_scan2sim(args: argparse.Namespace) -> int:
    meta = scan_to_sim_asset(
        args.input_mesh,
        args.output_root,
        asset_id=args.id,
        unit=args.unit,
        mass_kg=args.mass_kg,
        material=args.material,
        semantic_label=args.label,
        max_visual_faces=args.max_faces,
        collision_method=args.collision,
        coacd_max_hulls=args.max_hulls,
        up_axis=args.up_axis,
        preserve_texture=not args.no_texture,
        wasm_compat=args.wasm_compat,
    )
    print(json.dumps(meta.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    if args.spec is not None:
        spec = SceneSpec.load_json(args.spec)
        if args.id is not None:
            spec.id = validate_id(args.id, "scene_id")
            if not spec.name:
                spec.name = spec.id
    else:
        bundle = CaptureBundle.load_json(args.bundle)
        scene_id = args.id or Path(args.output).expanduser().resolve().name or "captured_scene"
        spec = capture_bundle_to_scene_spec(
            bundle,
            scene_id=scene_id,
            asset_library_dir=args.assets,
        )

    pre_publish_validator = None
    if args.wasm_compat:
        from .adapters.rebot_scene import validate_rebot_scene_pack

        def _validate_wasm(stage_dir: Path) -> None:
            validate_rebot_scene_pack(stage_dir, wasm_compat=True)

        pre_publish_validator = _validate_wasm

    out_dir = compile_mujoco_scene_pack(
        spec,
        args.output,
        asset_library_dir=args.assets,
        wasm_compat=args.wasm_compat,
        pre_publish_validator=pre_publish_validator,
    )
    print(json.dumps({"output_dir": str(out_dir), "scene_id": spec.id, "objects": len(spec.objects)}, indent=2))
    return 0


def _parse_image_size(raw: str) -> tuple[int, int]:
    parts = raw.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"--image-size must have format WxH (e.g. 224x224), got {raw!r}")
    try:
        w = int(parts[0].strip())
        h = int(parts[1].strip())
    except ValueError as exc:
        raise ValueError(f"--image-size must have integer WxH (e.g. 224x224), got {raw!r}") from exc
    if w < 1 or h < 1:
        raise ValueError(f"--image-size dimensions must be positive integers, got {raw!r}")
    return (w, h)


def _cmd_camera_parity(args: argparse.Namespace) -> int:
    parsed_size = _parse_image_size(args.image_size) if args.image_size is not None else None
    report = run_camera_parity(
        args.pack_dir,
        args.compare_bundle,
        args.output,
        landmarks=args.landmarks,
        table_z=args.table_z,
        robot_xml=args.robot_xml,
        overlay_alpha=args.overlay_alpha,
        max_render_width=args.max_render_width,
        preprocess_path=args.preprocess,
        image_size=parsed_size,
        expected_intrinsics=args.intrinsics,
        latency_pairs=args.latency_pairs,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if report.get("ok") else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    report = verify_scene_pack(
        args.pack_dir,
        duration_s=args.duration,
        table_z=args.table_z,
        render_dir=args.render_dir,
        compare_bundle=args.compare_bundle,
        robot_xml=args.robot_xml,
        overlay_alpha=args.overlay_alpha,
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0 if report.ok else 1


def _validate_grid_step_m(grid_step_m: float) -> float:
    if (
        isinstance(grid_step_m, bool)
        or not isinstance(grid_step_m, (int, float))
        or not math.isfinite(float(grid_step_m))
        or not (0.0 < float(grid_step_m) <= 1.0)
    ):
        raise ValueError(f"grid_step_m must be in (0.0, 1.0] and finite, got {grid_step_m!r}")
    return float(grid_step_m)


def summarize_capture_bundle(
    bundle: CaptureBundle,
    *,
    bundle_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a structured JSON-serializable summary dictionary for a ``CaptureBundle``."""
    summary: dict[str, Any] = {}
    if bundle_path is not None:
        summary["bundle_path"] = str(bundle_path)
    summary.update(
        {
            "method": bundle.method,
            "table_z": float(bundle.table_z),
            "table_check": dict(bundle.table_check),
            "robot_model": bundle.robot_model,
            "robot_mount": bundle.robot_mount.to_dict() if bundle.robot_mount is not None else None,
            "rail_pos_m": bundle.rail_pos_m,
            "frame_count": len(bundle.frames),
            "valid_frame_count": sum(
                1
                for f in bundle.frames
                if f.pose_valid and bool(f.image_path) and f.t_cam_to_world is not None
            ),
            "object_count": len(bundle.objects),
            "objects": [o.to_dict() for o in bundle.objects],
            "failed_targets": [dict(ft) for ft in bundle.failed_targets],
            "has_intrinsics": (
                bundle.camera_intrinsics is not None
                or any(f.intrinsics is not None for f in bundle.frames)
            ),
        }
    )
    return summary


def _cmd_inspect_bundle(args: argparse.Namespace) -> int:
    grid_step_m = _validate_grid_step_m(args.grid_step_m)
    bundle_path = Path(args.bundle_json).expanduser().resolve()
    bundle = CaptureBundle.load_json(bundle_path)
    summary = summarize_capture_bundle(bundle, bundle_path=bundle_path)
    if args.bev_out is not None:
        from .bev import build_metric_bev

        bev_meta = build_metric_bev(
            bundle_path,
            bundle_path.parent,
            args.bev_out,
            px_per_m=args.px_per_m,
            grid_step_m=grid_step_m,
        )
        summary["bev"] = bev_meta
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_deploy(args: argparse.Namespace) -> int:
    from .adapters.rebot_scene import deploy_rebot_scene_pack

    res: dict[str, Any] = deploy_rebot_scene_pack(
        args.pack_dir,
        host=args.host,
        port=args.port,
        activate=args.activate,
        mode=args.mode,
        tool=args.tool,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def _cmd_capture(args: argparse.Namespace) -> int:
    from .adapters.rebot_capture import capture_scene_bundle

    if args.verify and not args.build_pack:
        raise ValueError("--verify requires --build-pack")

    extra_targets: list[dict[str, Any]] | None = None
    if args.extra_targets is not None:
        extra_path = Path(args.extra_targets).expanduser().resolve()
        raw_extra = json.loads(extra_path.read_text(encoding="utf-8"))
        if not isinstance(raw_extra, list):
            raise ValueError(f"--extra-targets JSON must be a list, got {type(raw_extra).__name__}")
        extra_targets = raw_extra

    sweep_poses: list[str] | None = None
    if args.sweep_poses is not None:
        sweep_poses = []
        for token in args.sweep_poses:
            for part in token.split(","):
                cleaned = part.strip()
                if not cleaned:
                    raise ValueError(f"--sweep-poses contains an empty pose name in {token!r}")
                sweep_poses.append(cleaned)

    robot_mount: dict[str, Any] | None = None
    if args.robot_mount is not None:
        mount_path = Path(args.robot_mount).expanduser().resolve()
        raw_mount = json.loads(mount_path.read_text(encoding="utf-8"))
        if not isinstance(raw_mount, dict):
            raise ValueError(f"--robot-mount JSON must be an object, got {type(raw_mount).__name__}")
        robot_mount = raw_mount

    armd_calib = None
    if args.calibration_from_armd:
        if args.hand_eye is not None or args.intrinsics is not None:
            raise ValueError("--calibration-from-armd cannot be combined with --hand-eye or --intrinsics")
        from .adapters.armd_calibration import fetch as fetch_armd_calibration

        armd_calib = fetch_armd_calibration(args.host, args.port)
    table_z = args.table_z
    if table_z is None:
        # armd's table_z_m is in the arm base frame; with a robot mount the bundle frame is the world frame
        use_armd_z = armd_calib is not None and armd_calib.table_z_m is not None and robot_mount is None
        table_z = armd_calib.table_z_m if use_armd_z else 0.0

    out_dir = Path(os.path.abspath(Path(args.output).expanduser()))
    if args.single_view_only and args.scan_pose is not None:
        raise ValueError("--single-view-only cannot be combined with --scan-pose")
    if args.no_move or args.single_view_only:
        scan_pose = None
    else:
        scan_pose = "scan" if args.scan_pose is None else args.scan_pose

    bundle = capture_scene_bundle(
        args.output,
        host=args.host,
        port=args.port,
        scan_pose=scan_pose,
        label=args.label,
        min_score=args.min_score,
        max_objects=args.max_objects,
        extra_targets=extra_targets,
        views=args.views,
        baseline_m=args.baseline_m,
        speed_scale=args.speed_scale,
        motion=args.motion,
        axes=args.axes,
        single_view_only=args.single_view_only,
        save_snapshot=args.save_snapshot,
        allow_insecure_operator_auth=True if args.allow_insecure_auth else None,
        table_z=table_z,
        sweep_poses=sweep_poses,
        hand_eye_path=args.hand_eye,
        intrinsics_path=args.intrinsics,
        robot_mount=robot_mount,
        rail_pos_m=args.rail_pos_m,
        operator_present=bool(args.i_am_at_the_arm),
        armd_calibration=armd_calib,
    )

    result: dict[str, Any] = {
        "output_dir": str(out_dir),
        "bundle_path": str(out_dir / "capture_bundle.json"),
        "bundle": bundle.to_dict(),
    }

    exit_code = 0
    if args.build_pack is not None:
        pack_out = Path(args.build_pack).expanduser().resolve()
        scene_id = args.scene_id or pack_out.name or "captured_scene"
        spec = capture_bundle_to_scene_spec(
            bundle,
            scene_id=scene_id,
            asset_library_dir=args.assets,
        )
        pack_dir = compile_mujoco_scene_pack(spec, pack_out, asset_library_dir=args.assets)
        result["pack"] = {
            "output_dir": str(pack_dir),
            "scene_id": spec.id,
            "objects": len(spec.objects),
        }
        if args.verify:
            report = verify_scene_pack(
                pack_dir,
                table_z=bundle.table_z,
                render_dir=args.render_dir,
            )
            result["verify"] = report.to_dict()
            if not report.ok:
                exit_code = 1

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return exit_code


def _cmd_export_calibration(args: argparse.Namespace) -> int:
    from .adapters.armd_calibration import fetch as fetch_armd_calibration

    calib = fetch_armd_calibration(args.host, args.port, use_correction=not args.no_correction)
    paths = calib.export(args.output)
    result: dict[str, Any] = {
        "files": paths,
        "intrinsics": calib.intrinsics.to_dict(),
        "table_z_m": calib.table_z_m,
        "armd": calib.provenance,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rebot-real2sim", description="Real-to-Sim asset and scene pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan2sim", help="Convert a 3D mesh or point cloud into a MuJoCo asset")
    p_scan.add_argument("input_mesh", help="Input mesh or point cloud file (.obj, .stl, .ply, .glb, ...)")
    p_scan.add_argument("--output-root", required=True, help="Root directory for generated asset folders")
    p_scan.add_argument("--id", default=None, help="Asset ID (defaults to sanitized input filename)")
    p_scan.add_argument("--unit", choices=("auto", "mm", "cm", "m"), default="auto", help="Input geometry unit")
    p_scan.add_argument("--mass-kg", type=float, default=None, help="Explicit mass in kg (overrides material density)")
    p_scan.add_argument(
        "--material",
        choices=sorted(MATERIAL_DENSITY_KG_M3),
        default="default",
        help="Material density preset used when --mass-kg is omitted",
    )
    p_scan.add_argument(
        "--collision",
        choices=("auto", "coacd", "convex_hull"),
        default="auto",
        help="Convex decomposition method",
    )
    p_scan.add_argument("--max-faces", type=int, default=10000, help="Target max faces for visual mesh")
    p_scan.add_argument("--max-hulls", type=int, default=8, help="Max convex hulls for CoACD collision decomposition")
    p_scan.add_argument("--label", default="", help="Semantic label stored in asset.json")
    p_scan.add_argument(
        "--up-axis",
        choices=("z", "y", "x", "-z", "-y", "-x"),
        default="z",
        help="Source mesh up-axis aligned to +Z before grounding",
    )
    p_scan.add_argument(
        "--no-texture",
        action="store_true",
        help="Disable texture/color extraction and sidecar MTL/image export",
    )
    p_scan.add_argument(
        "--wasm-compat",
        action="store_true",
        help="Enforce WASM/rebot-sim compatibility (disable mtllib/textures and cap hulls <= 8)",
    )
    p_scan.set_defaults(func=_cmd_scan2sim)

    p_build = sub.add_parser("build", help="Compile a SceneSpec or CaptureBundle into a MuJoCo scene pack")
    src_group = p_build.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--spec", default=None, help="Path to SceneSpec JSON file")
    src_group.add_argument("--bundle", default=None, help="Path to CaptureBundle JSON file")
    p_build.add_argument("--output", required=True, help="Destination scene pack directory")
    p_build.add_argument("--assets", default=None, help="Asset library root directory containing <asset_id>/asset.json")
    p_build.add_argument("--id", default=None, help="Override scene id")
    p_build.add_argument(
        "--wasm-compat",
        action="store_true",
        help="Validate WASM/rebot-sim pack budgets before publishing and strip mtllib/textures",
    )
    p_build.set_defaults(func=_cmd_build)

    p_verify = sub.add_parser("verify", help="Verify a compiled MuJoCo scene pack in headless simulation")
    p_verify.add_argument("pack_dir", help="Compiled scene pack directory")
    p_verify.add_argument("--duration", type=float, default=2.0, help="Simulation duration in seconds")
    p_verify.add_argument("--table-z", type=float, default=0.0, help="Table plane Z height in metres")
    p_verify.add_argument("--render-dir", default=None, help="Optional directory to write top/oblique PNG renders")
    p_verify.add_argument(
        "--compare-bundle",
        default=None,
        help="Optional CaptureBundle JSON for camera-matched render comparison",
    )
    p_verify.add_argument(
        "--robot-xml",
        default=None,
        help="Optional robot MJCF XML for attachment and collision checking",
    )
    p_verify.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.45,
        help="Blend alpha [0..1] for sim/real overlay renders",
    )
    p_verify.set_defaults(func=_cmd_verify)

    p_parity = sub.add_parser(
        "camera-parity",
        help="Offline camera parity comparison between a stationary CaptureBundle and a compiled scene pack",
    )
    p_parity.add_argument("pack_dir", help="Compiled scene pack directory")
    p_parity.add_argument(
        "--compare-bundle",
        required=True,
        help="Stationary CaptureBundle JSON for camera-matched comparison",
    )
    p_parity.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output directory for raw/model-input comparison PNGs and schema-1 JSON report",
    )
    p_parity.add_argument(
        "--landmarks",
        default=None,
        help="Path to landmarks JSON (if omitted, reads 'landmarks' from CaptureBundle JSON)",
    )
    p_parity.add_argument(
        "--table-z",
        type=float,
        default=None,
        help="Expected table plane Z height in metres (defaults to bundle table_z)",
    )
    p_parity.add_argument(
        "--robot-xml",
        default=None,
        help="Optional robot MJCF XML to include in matched renders",
    )
    p_parity.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.45,
        help="Blend alpha [0..1] for sim/real overlay renders",
    )
    p_parity.add_argument(
        "--max-render-width",
        type=int,
        default=640,
        help="Maximum width in pixels for raw matched renders",
    )
    p_parity.add_argument(
        "--preprocess",
        default=None,
        help="Optional preprocess.json specifying target model-input size and resize method",
    )
    p_parity.add_argument(
        "--image-size",
        default=None,
        help="Optional target model-input size as WxH (default: 224x224 or preprocess.json)",
    )
    p_parity.add_argument(
        "--intrinsics",
        default=None,
        help="Optional expected camera intrinsics JSON to verify against CaptureBundle",
    )
    p_parity.add_argument(
        "--latency-pairs",
        default=None,
        metavar="FILE",
        help="Optional JSON file of host-clock (optical onset, decoded frame ready) pairs for latency stats",
    )
    p_parity.set_defaults(func=_cmd_camera_parity)

    p_inspect = sub.add_parser(
        "inspect-bundle",
        help="Inspect a CaptureBundle JSON and optionally stitch a metric BEV PNG",
    )
    p_inspect.add_argument("bundle_json", help="Path to CaptureBundle JSON file")
    p_inspect.add_argument("--bev-out", default=None, help="Optional output path for metric BEV PNG")
    p_inspect.add_argument("--grid-step-m", type=float, default=0.05, help="Metric grid spacing in metres")
    p_inspect.add_argument("--px-per-m", type=float, default=1000.0, help="BEV resolution in pixels per metre")
    p_inspect.set_defaults(func=_cmd_inspect_bundle)

    p_deploy = sub.add_parser("deploy", help="Validate, upload, and optionally activate a scene pack on armd")
    p_deploy.add_argument("pack_dir", help="Compiled scene pack directory")
    p_deploy.add_argument("--host", default="127.0.0.1", help="armd HTTP host")
    p_deploy.add_argument("--port", type=int, default=8765, help="armd HTTP port")
    p_deploy.add_argument("--activate", action="store_true", help="Activate the scene after uploading")
    p_deploy.add_argument("--mode", default="sim", help="Sandbox mode used with --activate")
    p_deploy.add_argument("--tool", default=None, help="Optional tool id used with --activate")
    p_deploy.add_argument("--seed", type=int, default=None, help="Optional seed used with --activate")
    p_deploy.set_defaults(func=_cmd_deploy)

    p_cap = sub.add_parser("capture", help="Capture tabletop objects from a live or simulated arm into CaptureBundle")
    p_cap.add_argument("--output", required=True, help="Output directory for capture_bundle.json")
    p_cap.add_argument("--host", default="127.0.0.1", help="armd host")
    p_cap.add_argument("--port", type=int, default=8765, help="armd port")
    p_cap.add_argument("--scan-pose", default=None, help="Saved pose name to move to before scanning (default: scan)")
    p_cap.add_argument("--no-move", action="store_true", help="Do not move to a saved scan pose before measuring")
    p_cap.add_argument(
        "--sweep-poses",
        nargs="+",
        default=None,
        help="Saved poses to visit and capture calibrated multi-view frames",
    )
    p_cap.add_argument(
        "--calibration-from-armd",
        action="store_true",
        help="Use the camera calibration armd holds (intrinsics, mount, kinematic correction) for frame poses",
    )
    p_cap.add_argument("--hand-eye", default=None, help="Path to hand-eye calibration JSON file")
    p_cap.add_argument(
        "--intrinsics",
        default=None,
        help="Path to camera intrinsics (.json or /etc/aruco-detector.conf)",
    )
    p_cap.add_argument(
        "--robot-mount",
        default=None,
        help="Path to RobotMountSpec JSON file describing fixed or linear_rail mount",
    )
    p_cap.add_argument(
        "--rail-pos-m",
        type=float,
        default=None,
        help="Static measured linear rail position in metres",
    )
    p_cap.add_argument("--label", default=None, help="Optional detection label filter")
    p_cap.add_argument("--min-score", type=float, default=0.3, help="Minimum detection score (0..1)")
    p_cap.add_argument("--max-objects", type=int, default=10, help="Maximum objects to measure (1..30)")
    p_cap.add_argument(
        "--motion",
        choices=("orbit", "translate"),
        default="translate",
        help="Multi-view camera motion mode",
    )
    p_cap.add_argument("--axes", choices=("x", "xy"), default="xy", help="Multi-view motion axes")
    p_cap.add_argument("--views", type=int, default=None, help="Number of views (2..5)")
    p_cap.add_argument("--baseline-m", type=float, default=0.08, help="Multi-view baseline in metres (0.03..0.12)")
    p_cap.add_argument("--speed-scale", type=float, default=0.3, help="Motion speed scale (0.1..0.5)")
    p_cap.add_argument(
        "--table-z",
        type=float,
        default=None,
        help="Table plane Z height in metres (default: armd table_z_m with --calibration-from-armd, else 0)",
    )
    p_cap.add_argument(
        "--single-view-only",
        action="store_true",
        help="Use non-moving single-view depth estimate (arm.measure) instead of multi-view",
    )
    p_cap.add_argument(
        "--extra-targets",
        default=None,
        help="Path to JSON list of extra {label, box_norm} targets for non-YOLO objects",
    )
    p_cap.add_argument("--save-snapshot", action="store_true", help="Attempt to save camera snapshot.jpg")
    p_cap.add_argument(
        "--allow-insecure-auth",
        action="store_true",
        help="Allow sending operator PIN/token over plain HTTP to non-loopback hosts",
    )
    p_cap.add_argument(
        "--i-am-at-the-arm",
        action="store_true",
        help="required when armd drives a real arm (follower not mock/sim): you watch it and can cut power",
    )
    p_cap.add_argument("--build-pack", default=None, help="Immediately compile captured bundle into this pack dir")
    p_cap.add_argument("--assets", default=None, help="Asset library root directory used with --build-pack")
    p_cap.add_argument("--scene-id", default=None, help="Override scene id used with --build-pack")
    p_cap.add_argument("--verify", action="store_true", help="Run MuJoCo physics verification after --build-pack")
    p_cap.add_argument("--render-dir", default=None, help="Optional directory for verification renders")
    p_cap.set_defaults(func=_cmd_capture)

    p_exp = sub.add_parser(
        "export-calibration",
        help="Write armd's camera calibration as hand_eye.json + intrinsics.json (read-only GET, no motion)",
    )
    p_exp.add_argument("--output", required=True, help="Output directory")
    p_exp.add_argument("--host", default="127.0.0.1", help="armd host")
    p_exp.add_argument("--port", type=int, default=8765, help="armd port")
    p_exp.add_argument(
        "--no-correction",
        action="store_true",
        help="Leave out armd's kinematic correction (URDF chain); for comparisons only",
    )
    p_exp.set_defaults(func=_cmd_export_calibration)

    return parser


def _normalize_cli_argv(argv: Sequence[str]) -> list[str]:
    items = list(argv)
    out: list[str] = []
    idx = 0
    while idx < len(items):
        tok = items[idx]
        if tok == "--up-axis" and idx + 1 < len(items) and items[idx + 1] in ("-z", "-y", "-x"):
            out.append(f"--up-axis={items[idx + 1]}")
            idx += 2
            continue
        out.append(tok)
        idx += 1
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(_normalize_cli_argv(raw_argv))
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"rebot-real2sim: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
