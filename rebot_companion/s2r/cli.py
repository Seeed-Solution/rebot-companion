"""``rebot-s2r`` CLI: Sim ``.npz`` <-> LeRobot v3.0 format bridge."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .bridge import S2RBridgeError, detect_direction, lerobot_to_npz, npz_to_lerobot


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
    except (S2RBridgeError, ValueError, OSError) as exc:
        print(f"rebot-s2r: {exc}", file=sys.stderr)
        return 2

    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
