"""``rebot-s2r`` CLI: Sim ``.npz`` <-> LeRobot v3.0 format bridge and real-arm evaluation."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

from .bridge import S2RBridgeError, detect_direction, lerobot_to_npz, npz_to_lerobot
from .eval_real import (
    DEFAULT_EVAL_FPS,
    DEFAULT_HORIZON_STEPS,
    DEFAULT_MAX_FIRST_RUN_SPEED_SCALE,
    DEFAULT_RUBRIC_TIMEOUT_S,
    DEFAULT_SCAN_POSE_TOL_RAD,
    DEFAULT_SERVO_HZ,
    DEFAULT_SPEED_SCALE,
    S2REvalError,
    load_rubric_file,
    make_rubric_file_provider,
    run_eval_real,
)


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


def _parse_joint_names(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if not parts or any(not p for p in parts):
        raise ValueError(f"--joint-names must be a comma-separated list of non-empty names, got {raw!r}")
    return parts


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rebot-s2r",
        description="Sim-to-Real / Real-to-Sim dataset tools (Sim .npz <-> LeRobot v3.0).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    conv = sub.add_parser(
        "convert",
        help="Convert between Sim .npz dataset directory and LeRobot v3.0 dataset directory.",
    )
    conv.add_argument("src", help="Source dataset directory")
    conv.add_argument("dst", help="Destination dataset directory (must not exist or must be empty)")
    conv.add_argument(
        "--direction",
        choices=("auto", "npz-to-lerobot", "lerobot-to-npz"),
        default="auto",
        help="Conversion direction (default: auto-detect from source directory)",
    )
    conv.add_argument(
        "--camera-key",
        default=None,
        help="Video feature key (npz-to-lerobot default: observation.images.wrist; lerobot-to-npz: auto if single)",
    )
    conv.add_argument(
        "--fps",
        type=int,
        default=None,
        help="FPS (npz-to-lerobot: info.json fps or 20; lerobot-to-npz target FPS default: 20)",
    )
    conv.add_argument(
        "--profile",
        default="b601dm",
        help="Robot profile: b601dm, so-arm101, auto, or path to profile JSON (default: b601dm)",
    )
    conv.add_argument(
        "--joint-names",
        default=None,
        help="Comma-separated explicit joint names override (e.g. joint1,joint2,...,duck_jaw_left)",
    )
    conv.add_argument(
        "--reorder-joints",
        action="store_true",
        help="Permute joint columns when dataset joints match the profile set in a different order (lerobot-to-npz)",
    )
    conv.add_argument(
        "--unit-mode",
        default="auto",
        help="Source dataset unit mode for lerobot-to-npz: auto, rad, deg, so101_norm (default: auto)",
    )
    conv.add_argument(
        "--calib-json",
        default=None,
        help="LeRobot calibration JSON path for unit conversion (lerobot-to-npz)",
    )
    conv.add_argument(
        "--preprocess",
        default=None,
        help="preprocess.json path specifying target RGB image size and resize method (lerobot-to-npz)",
    )
    conv.add_argument(
        "--image-size",
        default=None,
        help="Target image size as WxH for lerobot-to-npz (default: 224x224 or preprocess.json)",
    )
    conv.add_argument("--repo-id", default=None, help="LeRobot repo_id metadata (npz-to-lerobot)")
    conv.add_argument("--task", default=None, help="Task description stored in LeRobot episodes (npz-to-lerobot)")
    conv.add_argument("--vcodec", default=None, help="Video codec for npz-to-lerobot (default: auto)")
    conv.add_argument("--max-episodes", type=int, default=None, help="Convert at most N episodes")

    ev = sub.add_parser(
        "eval-real",
        help="Run fixed-placement real/mock arm evaluation and write a versioned JSON report.",
    )
    ev.add_argument("--placements", required=True, help="Versioned placements JSON file (schema: 1)")
    ev.add_argument(
        "--policy",
        required=True,
        help="Policy bundle dir or spec (onnx:<dir>, rmlp:<dir>, replay:<root>:<ep>, sine:...)",
    )
    ev.add_argument("--out", required=True, help="Output JSON report path (updated atomically per trial)")
    ev.add_argument("--armd", default="192.168.16.1", help="armd host or URL (default: 192.168.16.1)")
    ev.add_argument("--camera", default=None, help="Optional reCamera host or ws:// URL")
    ev.add_argument("--fps", type=int, default=DEFAULT_EVAL_FPS, help=f"Policy rate Hz (default: {DEFAULT_EVAL_FPS})")
    ev.add_argument(
        "--horizon-steps",
        type=int,
        default=DEFAULT_HORIZON_STEPS,
        help=f"Policy horizon steps per trial (default: {DEFAULT_HORIZON_STEPS})",
    )
    ev.add_argument(
        "--servo-hz", type=float, default=DEFAULT_SERVO_HZ, help=f"Servo rate Hz (default: {DEFAULT_SERVO_HZ:g})"
    )
    ev.add_argument("--max-seconds", type=float, default=None, help="Per-trial wall-clock cap (s)")
    ev.add_argument(
        "--speed-scale",
        type=float,
        default=DEFAULT_SPEED_SCALE,
        help=(
            f"Velocity scale in [0.1, 1.0] (default: {DEFAULT_SPEED_SCALE:g}; "
            f"> {DEFAULT_MAX_FIRST_RUN_SPEED_SCALE:g} requires --allow-fast)"
        ),
    )
    ev.add_argument(
        "--allow-fast",
        action="store_true",
        default=False,
        help=f"Authorize speed_scale > {DEFAULT_MAX_FIRST_RUN_SPEED_SCALE:g} (recorded in report)",
    )
    ev.add_argument(
        "--rubric-timeout",
        type=float,
        default=DEFAULT_RUBRIC_TIMEOUT_S,
        help=f"Max wait for operator rubric input per trial in seconds (default: {DEFAULT_RUBRIC_TIMEOUT_S:g})",
    )
    ev.add_argument("--max-start-gap-rad", type=float, default=0.5, help="Max step-0 joint gap rad (default: 0.5)")
    ev.add_argument("--ramp-seconds", type=float, default=2.0, help="Start ramp duration s (default: 2.0)")
    ev.add_argument("--ema-alpha", type=float, default=1.0, help="EMA smoothing alpha in (0, 1] (default: 1.0)")
    ev.add_argument(
        "--scan-pose-tol-rad",
        type=float,
        default=DEFAULT_SCAN_POSE_TOL_RAD,
        help=f"Max allowed joint error at scan pose rad (default: {DEFAULT_SCAN_POSE_TOL_RAD:g})",
    )
    ev.add_argument("--stall-s", type=float, default=1.0, help="Policy inference stall timeout s (default: 1.0)")
    ev.add_argument("--max-frame-age", type=float, default=0.5, help="Max camera frame age s (default: 0.5)")
    ev.add_argument("--max-obs-age", type=float, default=None, help="Max armd observation age s")
    ev.add_argument("--action-units", choices=["auto", "rad", "so101_norm", "deg"], default="auto")
    ev.add_argument("--state-units", choices=["auto", "rad", "so101_norm", "deg"], default="auto")
    ev.add_argument("--lerobot-calib", default=None, help="LeRobot calibration JSON for so101_norm units")
    ev.add_argument("--override-unit-mode", action="store_true", default=False)
    ev.add_argument("--release-gate", default=None, help="Release gate JSON for live ONNX on real hardware")
    ev.add_argument("--shadow-evidence", default=None, help="Shadow-mode evidence JSON for release gate")
    ev.add_argument("--scene", dest="scene_id", default=None, help="Active scene_id bound to release gate")
    ev.add_argument("--tool", dest="tool_id", default=None, help="Active tool_id bound to release gate")
    ev.add_argument("--calibration-digest", default=None, help="Calibration digest bound to release gate")
    ev.add_argument("--rubric-file", default=None, help="Optional JSON file supplying per-trial rubric scores")
    ev.add_argument("--evidence-dir", default=None, help="Optional directory to save held-pose camera frames")
    ev.add_argument("--task", default="", help="Task text for language-conditioned policies")
    ev.add_argument("--device", default=None, help="Torch device for LeRobot policies")
    ev.add_argument(
        "--no-park", action="store_true", default=False, help="Keep arm held after scoring instead of parking"
    )
    ev.add_argument(
        "--yes",
        action="store_true",
        default=False,
        help="Auto-confirm scene resets (permitted ONLY when armd follower is mock/sim)",
    )
    ev.add_argument(
        "--i-am-at-the-arm",
        action="store_true",
        default=False,
        help="Required when armd drives a real arm (operator present and able to cut power)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.cmd == "convert":
            src = Path(args.src)
            dst = Path(args.dst)
            direction = detect_direction(src) if args.direction == "auto" else args.direction
            parsed_joint_names = _parse_joint_names(args.joint_names)
            parsed_image_size = _parse_image_size(args.image_size) if args.image_size is not None else None

            if direction == "npz-to-lerobot":
                if args.unit_mode not in ("auto", "rad"):
                    raise S2RBridgeError(
                        f"npz-to-lerobot only supports unit_mode 'rad', got --unit-mode {args.unit_mode!r}"
                    )
                if args.calib_json is not None or args.preprocess is not None or parsed_image_size is not None:
                    raise S2RBridgeError(
                        "--calib-json, --preprocess, and --image-size are only supported for lerobot-to-npz"
                    )
                if args.reorder_joints:
                    raise S2RBridgeError("--reorder-joints is only supported for lerobot-to-npz")
                summary = npz_to_lerobot(
                    src,
                    dst,
                    camera_key="observation.images.wrist" if args.camera_key is None else args.camera_key,
                    fps=args.fps,
                    profile=args.profile,
                    joint_names=parsed_joint_names,
                    repo_id=args.repo_id,
                    task=args.task,
                    vcodec="auto" if args.vcodec is None else args.vcodec,
                    max_episodes=args.max_episodes,
                )
            else:
                if args.repo_id is not None or args.task is not None or args.vcodec is not None:
                    raise S2RBridgeError(
                        "--repo-id, --task, and --vcodec are only supported for npz-to-lerobot"
                    )
                summary = lerobot_to_npz(
                    src,
                    dst,
                    camera_key=args.camera_key,
                    target_fps=20 if args.fps is None else args.fps,
                    profile=args.profile,
                    joint_names=parsed_joint_names,
                    reorder_joints=bool(args.reorder_joints),
                    unit_mode=args.unit_mode,
                    calib_json=args.calib_json,
                    preprocess_path=args.preprocess,
                    image_size=parsed_image_size,
                    max_episodes=args.max_episodes,
                )

            print(json.dumps(summary, indent=2))
            return 0

        if args.cmd == "eval-real":
            old_term = None
            installed_term = False

            def _on_sigterm(_signum: int, _frame: object) -> None:
                raise KeyboardInterrupt

            try:
                old_term = signal.signal(signal.SIGTERM, _on_sigterm)
                installed_term = True
            except ValueError:
                pass
            try:
                rubric_fn = (
                    make_rubric_file_provider(load_rubric_file(args.rubric_file))
                    if args.rubric_file is not None
                    else None
                )
                report = run_eval_real(
                    placements_path=args.placements,
                    policy_spec=args.policy,
                    out_path=args.out,
                    armd_host=args.armd,
                    camera_host=args.camera,
                    fps=args.fps,
                    horizon_steps=args.horizon_steps,
                    servo_hz=args.servo_hz,
                    max_seconds=args.max_seconds,
                    speed_scale=args.speed_scale,
                    allow_fast=bool(args.allow_fast),
                    max_start_gap_rad=args.max_start_gap_rad,
                    ramp_seconds=args.ramp_seconds,
                    ema_alpha=args.ema_alpha,
                    scan_pose_tol_rad=args.scan_pose_tol_rad,
                    stall_s=args.stall_s,
                    max_frame_age_s=args.max_frame_age,
                    max_obs_age_s=args.max_obs_age,
                    rubric_timeout_s=args.rubric_timeout,
                    action_units=args.action_units,
                    state_units=args.state_units,
                    override_unit_mode=bool(args.override_unit_mode),
                    lerobot_calib=args.lerobot_calib,
                    release_gate=args.release_gate,
                    shadow_evidence=args.shadow_evidence,
                    scene_id=args.scene_id,
                    tool_id=args.tool_id,
                    calibration_digest=args.calibration_digest,
                    no_park=bool(args.no_park),
                    auto_confirm=bool(args.yes),
                    operator_present=bool(args.i_am_at_the_arm),
                    rubric_fn=rubric_fn,
                    evidence_dir=args.evidence_dir,
                    device=args.device,
                    task=args.task,
                )
            finally:
                if installed_term:
                    try:
                        signal.signal(signal.SIGTERM, old_term)
                    except ValueError:
                        pass
            print(json.dumps(report, indent=2))
            return 1 if report.get("aborted") else 0
    except KeyboardInterrupt:
        print("rebot-s2r: interrupted", file=sys.stderr)
        return 130
    except (S2RBridgeError, S2REvalError, ValueError, OSError) as exc:
        print(f"rebot-s2r: {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
