#!/usr/bin/env python3
"""Example 2: interactive hand-eye calibration wizard.

Each capture reads the arm joints from rebot-armd (REST, no lease), triggers one reCamera ArUco
detection, computes the TCP pose with the B601-DM forward kinematics and stores the pair. Samples are
written to ``--samples`` after every capture, so an interrupted session can be resumed (``--resume``).

Methods (see README "Hand-eye calibration"):
  point  eye-to-hand, marker centre at the TCP. Same result as the rebot-armd Web cockpit.
  axxb   AX=XB (Park & Martin). Marker anywhere rigid on the gripper (eye_to_hand) or fixed in the
         scene (eye_in_hand). Needs orientation changes about >= 2 axes (J1 yaw AND wrist pitch).

Re-solve a Web cockpit export:  uv run python examples/02_hand_eye_calib.py --from-web-export rebot_hand_eye_*.json
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from rebot.client import ActiveTool
from rebot_companion import ArmdClient, CalibrationError, HandEyeCalibration, ReCameraClient, kinematics
from rebot_companion.calibration import check_b601_compatibility, rotation_spread_deg
from rebot_companion.ik import pitch_from_rotation

GUIDE = """
Pose the arm by hand or with teleop (e.g. the rebot-armd Web cockpit, or torque off and move it
manually), hold it still, then press Enter to capture. Recommendations:
  * 9+ samples spread over the camera view and over depth (near / far), not on one line or plane.
  * keep the marker fully visible and facing the camera (< 60 deg tilt).
  * method=point: the marker centre must sit on the TCP (gripper tip).
  * FK covers J1..J6 (URDF chain): J5 = wrist swing, J6 = tool roll; both may be moved freely.
    (The Web cockpit labels them the other way round: its "roll" slider is J5, "swing" is J6.)
  * method=axxb : change J1 yaw AND wrist pitch between samples (>= 15 deg each), not only position.
"""


def parse_csv_floats(text: str | None, n: int, scale: float = 1.0) -> list[float] | None:
    if not text:
        return None
    vals = [float(v) * scale for v in text.split(",")]
    if len(vals) != n:
        raise SystemExit(f"expected {n} comma-separated values, got {text!r}")
    return vals


def print_result(calib: HandEyeCalibration) -> None:
    r = calib.result
    assert r is not None
    has_rot = r.rot_residuals_deg is not None
    print("\n  #   TCP x,y,z [mm]          Zc [m]   pos res [mm]" + ("   rot res [deg]" if has_rot else ""))
    for i, s in enumerate(calib.samples):
        res = r.residuals[i]
        bad = res > 2.5 * r.rmse and res > 0.005
        line = (
            f"{i + 1:3d}   {','.join(f'{v * 1000:7.1f}' for v in s.p_base):24s} {s.p_cam[2]:6.3f}   {res * 1000:10.2f}"
        )
        if has_rot:
            line += f"   {r.rot_residuals_deg[i]:13.2f}"
        print(line + ("   <-- outlier, consider re-capturing" if bad else ""))
    T = r.transform
    name = "T_cam_to_base" if calib.mode == "eye_to_hand" else "T_cam_to_gripper"
    print(f"\n{name} (p_target = R p_cam + t):")
    print(np.array2string(T.matrix, precision=5, suppress_small=True))
    print("translation [mm]: " + ", ".join(f"{v * 1000:.1f}" for v in T.translation))
    print("rpy [deg] (R = Rz(yaw) Ry(pitch) Rx(roll)): " + ", ".join(f"{v:.2f}" for v in T.to_euler_deg()))
    print(f"RMSE {r.rmse * 1000:.2f} mm, max {r.max_error * 1000:.2f} mm, n = {r.n}")
    if has_rot:
        print(f"rotation RMSE {r.rot_rmse_deg:.2f} deg")
        if r.marker_offset is not None:
            what = "marker -> gripper offset" if calib.mode == "eye_to_hand" else "marker pose in base"
            print(f"{what}: t [mm] = " + ", ".join(f"{v * 1000:.1f}" for v in r.marker_offset.translation))
    if r.rmse > 0.01:
        print("WARNING: RMSE > 10 mm. Check the marker size / intrinsics on the camera, TCP assumption and outliers.")


def solve_and_save(calib: HandEyeCalibration, out: Path) -> int:
    try:
        calib.solve()
    except CalibrationError as exc:
        print(f"[!] cannot solve: {exc}")
        return 1
    print_result(calib)
    calib.save_to_file(out)
    print(f"\n[+] saved {out}")
    return 0


def velocities_of(obs) -> list[float]:
    v = getattr(obs, "joint_velocities", None)
    if v is None:
        v = getattr(obs, "velocities", [])
    return list(v or [])


def _validate_capture_schema(
    schema,
) -> tuple[
    kinematics.JointMap,
    tuple[str, int, str, str, str | None, tuple[float, float, float]],
    tuple[float, float, float],
    int,
]:
    """Validate observation schema, joint map, and active_tool identity for capture()."""
    raw_profile = schema.get("profile_id") if isinstance(schema, dict) else getattr(schema, "profile_id", None)
    if not isinstance(raw_profile, str) or not raw_profile.strip():
        raise ValueError(f"observation schema has missing/invalid profile_id={raw_profile!r}")
    check_b601_compatibility(schema, require_profile=True)

    dof = schema.get("dof") if isinstance(schema, dict) else getattr(schema, "dof", None)
    arm_dof = schema.get("arm_dof") if isinstance(schema, dict) else getattr(schema, "arm_dof", None)
    if isinstance(dof, bool) or not isinstance(dof, int) or dof not in (6, 7):
        raise ValueError(f"unsupported observation schema dof={dof!r}")
    if arm_dof is not None and (isinstance(arm_dof, bool) or not isinstance(arm_dof, int) or arm_dof != 6):
        raise ValueError(f"unsupported observation schema arm_dof={arm_dof!r}")

    profile_id = raw_profile.strip().lower().replace("_", "-")
    b601_dm_profiles = {
        "b601",
        "b601-dm",
        "b601dm",
        "rebot-b601",
        "rebot-b601dm",
        "rebot-b601-dm",
        "rebot-dm",
        "rebot-devarm",
    }
    b601_rs_profiles = {"b601-rs", "b601rs", "rebot-b601rs", "rebot-b601-rs", "rebot-rs"}
    if profile_id in b601_rs_profiles and dof != 6:
        raise ValueError(f"B601-RS profile {raw_profile!r} requires dof=6, got {dof!r}")
    if profile_id in {"b601-dm", "b601dm", "rebot-b601dm", "rebot-b601-dm", "rebot-dm"} and dof != 7:
        raise ValueError(f"B601-DM profile {raw_profile!r} requires dof=7, got {dof!r}")

    joint_map = kinematics.JointMap.from_schema(schema)
    if joint_map is None:
        has_map_key = (
            "model_joint_map" in schema
            if isinstance(schema, dict)
            else getattr(schema, "_has_model_joint_map", bool(getattr(schema, "model_joint_map", None)))
        )
        if not has_map_key and profile_id in b601_dm_profiles and dof == 7:
            joint_map = kinematics.B601DM_JOINT_MAP
        else:
            raise ValueError(f"observation schema (profile={raw_profile!r}) has no valid model_joint_map")

    if isinstance(schema, dict):
        if "active_tool" not in schema:
            return joint_map, (profile_id, dof, "legacy", "", None, (0.0, 0.0, 0.0)), (0.0, 0.0, 0.0), dof
        raw_active_tool = schema["active_tool"]
        if isinstance(raw_active_tool, ActiveTool):
            validated = ActiveTool.from_dict(raw_active_tool.to_dict())
        elif isinstance(raw_active_tool, dict):
            validated = ActiveTool.from_dict(raw_active_tool)
        else:
            raise ValueError(f"invalid observation schema active_tool={raw_active_tool!r}")
    else:
        if getattr(schema, "_active_tool_invalid", False):
            raise ValueError("observation schema has invalid active_tool")
        raw_active_tool = getattr(schema, "active_tool", None)
        if raw_active_tool is None:
            return joint_map, (profile_id, dof, "legacy", "", None, (0.0, 0.0, 0.0)), (0.0, 0.0, 0.0), dof
        if isinstance(raw_active_tool, ActiveTool):
            validated = ActiveTool.from_dict(raw_active_tool.to_dict())
        else:
            raise ValueError(f"invalid observation schema active_tool={raw_active_tool!r}")

    tcp_offset = kinematics.validate_tcp_offset(validated.tcp_offset_m, "active_tool.tcp_offset_m")
    return (
        joint_map,
        (profile_id, dof, validated.id, validated.config_digest, validated.pack_digest, tcp_offset),
        tcp_offset,
        dof,
    )


def capture(args, arm: ArmdClient, cam: ReCameraClient, calib: HandEyeCalibration, sign, offset) -> str:
    """Capture one sample. Returns a status message."""
    # Pre-check schema, profile/DOF compatibility, and motor -> URDF joint map before reading/triggering camera.
    schema = arm.get_schema()
    try:
        joint_map, schema_identity, tcp_offset, expected_dof = _validate_capture_schema(schema)
    except ValueError as exc:
        return f"rejected: {exc}"

    if calib.samples and not np.allclose(calib.tcp_offset_m, tcp_offset, rtol=0.0, atol=1e-9):
        return (
            f"rejected: active_tool tcp_offset_m {tcp_offset} does not match "
            f"existing samples {calib.tcp_offset_m}; restart or finish calibration"
        )

    obs = arm.get_observation()
    pos = list(obs.joint_positions)
    if len(pos) < 6:
        return f"rejected: observation has {len(pos)} joints (< 6); all 6 arm joints are required"
    if len(pos) != expected_dof:
        return f"rejected: observation has {len(pos)} joints (expected {expected_dof} for schema dof={expected_dof})"
    if any(abs(v) > args.vel_threshold for v in velocities_of(obs)):
        return "rejected: arm is moving; hold it still and retry"

    markers = cam.trigger(wait_ms=args.trigger_wait_ms)
    if args.marker_id is not None:
        markers = [m for m in markers if m.id == args.marker_id]
    elif calib.marker_id is not None:
        markers = [m for m in markers if m.id == calib.marker_id]
    if not markers:
        want = args.marker_id if args.marker_id is not None else calib.marker_id
        return "rejected: no marker detected" + (f" with id {want}" if want is not None else "")
    m = markers[0]

    obs2 = arm.get_observation()
    pos2 = list(obs2.joint_positions)
    if len(pos2) < 6:
        return f"rejected: observation has {len(pos2)} joints (< 6); all 6 arm joints are required"
    if len(pos2) != expected_dof:
        return f"rejected: observation has {len(pos2)} joints (expected {expected_dof} for schema dof={expected_dof})"
    if max(abs(a - b) for a, b in zip(pos[:6], pos2[:6])) > 0.002:
        return "rejected: arm moved during detection; retry"
    if any(abs(v) > args.vel_threshold for v in velocities_of(obs2)):
        return "rejected: arm is moving; hold it still and retry"

    schema2 = arm.get_schema()
    try:
        joint_map2, schema_identity2, _, _ = _validate_capture_schema(schema2)
    except ValueError as exc:
        return f"rejected: observation schema became invalid during capture: {exc}"
    if joint_map2 != joint_map or joint_map2._all_slots != joint_map._all_slots or schema_identity2 != schema_identity:
        return "rejected: observation schema or active_tool changed during capture; retry"

    G = kinematics.tcp_pose_from_joints(pos, sign, offset, joint_map, tcp_offset=tcp_offset)
    for i, s in enumerate(calib.samples):
        if np.linalg.norm(s.p_base - G.translation) < 0.01:
            return f"rejected: TCP within 10 mm of sample #{i + 1}; move further"
    prev_tcp_offset = calib.tcp_offset_m
    prev_marker_id = calib.marker_id
    prev_result = calib.result
    if not calib.samples:
        calib.tcp_offset_m = tcp_offset
    if calib.marker_id is None:
        calib.marker_id = m.id
    calib.add_sample(
        G,
        m.pose,
        joints=pos,
        marker_id=m.id,
        tcp_pitch=pitch_from_rotation(G.rotation),
        marker_reprojection_error=m.reprojection_error,
        corners=m.corners,
        ts=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    try:
        calib.save_to_file(args.samples, allow_unsolved=True)
    except BaseException:
        calib.samples.pop()
        calib.tcp_offset_m = prev_tcp_offset
        calib.marker_id = prev_marker_id
        calib.result = prev_result
        raise
    s = calib.samples[-1]
    return (
        f"captured #{len(calib.samples)}: marker {m.id} at Zc {s.p_cam[2]:.3f} m, "
        f"TCP [mm] {', '.join(f'{v * 1000:.0f}' for v in s.p_base)}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Hand-eye calibration wizard (reCamera + rebot-armd)")
    ap.add_argument("--camera-url", default="http://192.168.42.1:8090", help="reCamera aruco-detector HTTP API")
    ap.add_argument("--arm-url", default="http://127.0.0.1:8765", help="rebot-armd REST API")
    ap.add_argument("--mode", default="eye_to_hand", choices=["eye_to_hand", "eye_in_hand"])
    ap.add_argument("--method", default="point", choices=["point", "axxb"])
    ap.add_argument("--marker-id", type=int, default=None, help="ArUco id to use (default: first one seen)")
    ap.add_argument("--target", type=int, default=9, help="recommended number of samples")
    ap.add_argument("--samples", type=Path, default=Path("calib_samples.json"), help="incremental sample file")
    ap.add_argument("--resume", action="store_true", help="continue from the samples in --samples")
    ap.add_argument("--out", type=Path, default=Path("calibration.json"), help="output calibration file")
    ap.add_argument("--from-web-export", type=Path, default=None, help="re-solve samples from a Web cockpit export")
    ap.add_argument("--vel-threshold", type=float, default=0.02, help="rad/s; reject capture above this")
    ap.add_argument("--trigger-wait-ms", type=int, default=2500)
    ap.add_argument("--iksign", default=None, help="J1..J4 motor sign, e.g. 1,1,1,1 (same as Web ?iksign=)")
    ap.add_argument("--ikoff", default=None, help="J1..J4 motor offset in degrees (same as Web ?ikoff=)")
    args = ap.parse_args()

    if args.method == "point" and args.mode != "eye_to_hand":
        ap.error("--method point supports --mode eye_to_hand only; use --method axxb")
    sign = parse_csv_floats(args.iksign, 4) or list(kinematics.DEFAULT_SIGN)
    offset = parse_csv_floats(args.ikoff, 4, math.pi / 180) or list(kinematics.DEFAULT_OFFSET)

    if args.from_web_export:
        calib = HandEyeCalibration.load_samples(args.from_web_export, args.method, args.mode, sign, offset)
        print(f"[*] {len(calib.samples)} samples from {args.from_web_export} (method {args.method})")
        return solve_and_save(calib, args.out)

    if args.resume and args.samples.exists():
        calib = HandEyeCalibration.load_samples(args.samples, args.method, args.mode, sign, offset)
        print(f"[*] resumed {len(calib.samples)} samples from {args.samples}")
    else:
        calib = HandEyeCalibration(mode=args.mode, method=args.method)

    arm = ArmdClient(args.arm_url)
    cam = ReCameraClient(args.camera_url)
    try:
        obs = arm.get_observation()
        print(f"[*] armd OK, {len(obs.joint_positions)} joints")
        cam.get_inference_state()
        print("[*] reCamera OK")
    except Exception as exc:  # noqa: BLE001 - surface any connectivity error to the user
        print(f"[!] connectivity check failed: {exc}")
        return 1

    print(f"=== {args.mode} / {args.method} calibration ===")
    print(GUIDE)
    while True:
        n = len(calib.samples)
        try:
            cmd = input(f"[{n}/{args.target}] Enter=capture  u=undo  s=solve  d=done  q=quit > ").strip().lower()
        except EOFError:
            cmd = "q"
        if cmd == "q":
            print(f"Samples kept in {args.samples}")
            return 0
        if cmd == "u":
            if calib.samples:
                calib.samples.pop()
                calib.result = None
                calib.save_to_file(args.samples, allow_unsolved=True)
                print("removed last sample")
            continue
        if cmd in ("s", "d", "done"):
            if n < 3:
                print("need at least 3 samples")
                continue
            if args.method == "axxb":
                print(f"gripper rotation spread: {rotation_spread_deg(calib.samples):.1f} deg")
            if cmd == "s":
                try:
                    calib.solve()
                    print_result(calib)
                except CalibrationError as exc:
                    print(f"[!] {exc}")
                continue
            if n < args.target:
                print(f"note: {n} < {args.target} recommended samples")
            return solve_and_save(calib, args.out)
        if cmd == "":
            try:
                print(capture(args, arm, cam, calib, sign, offset))
            except Exception as exc:  # noqa: BLE001 - keep the wizard alive on transient HTTP errors
                print(f"[!] capture failed: {exc}")


if __name__ == "__main__":
    sys.exit(main())
