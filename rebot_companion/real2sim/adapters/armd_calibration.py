"""Read the camera calibration rebot-armd already holds (``GET /api/v1/calibration``).

armd's camera model (``src/grasp.rs`` ``CamModel``, ``src/kinematics.rs``):

* ``T_base_end(q)``: forward kinematics of the URDF chain to ``end_link`` with the installed kinematic
  correction (``kinematics_correction``, ``kinematics::frames_prepared``), on URDF angles
  ``model = sign * armd joint + offset_rad`` (observation schema ``model_joint_map``). The active tool's
  ``tcp_offset_m`` does not enter the camera pose.
* ``T_end_cam = [R(q_end_cam), offset_m]``: ``q_end_cam`` is ``[w, x, y, z]`` of ``R_end_cam``,
  ``offset_m`` the optical centre in ``end_link``; the camera frame is OpenCV (x right, y down, z forward).
* ``T_base_cam = T_base_end(q) @ T_end_cam`` (``CamModel::origin`` / ``CamModel::rotation``).

:func:`fetch` turns that into an eye_in_hand :class:`~rebot_companion.calibration.HandEyeResult`
(``transform = T_end_cam``, ``tcp_offset_m = 0``, so the "gripper" frame is ``end_link``) that carries the
kinematic correction and joint map, plus :class:`~rebot_companion.real2sim.spec.CameraIntrinsics` with the
lens distortion ``[k1, k2, p1, p2, k3]`` (OpenCV order). Only GET requests; no lease, no motion.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from rebot import RebotError

from ... import kinematics
from ...calibration import HandEyeResult, check_b601_compatibility
from ...transforms import Transform
from ..spec import CameraIntrinsics

SOURCE = "rebot-armd GET /api/v1/calibration"


class ArmdCalibrationError(ValueError):
    """armd has no usable camera calibration, or the response is malformed."""


def quat_wxyz_to_matrix(q: Sequence[float]) -> np.ndarray:
    """``[w, x, y, z]`` -> rotation matrix (armd ``kinematics::quat_to_r``, normalised)."""
    arr = np.asarray([float(v) for v in q], dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if arr.shape != (4,) or not math.isfinite(n) or n < 0.5:
        raise ArmdCalibrationError(f"q_end_cam must be a unit quaternion [w, x, y, z], got {list(q)!r}")
    w, x, y, z = arr / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def _num(raw: Mapping[str, Any], key: str, where: str) -> float:
    v = raw.get(key)
    if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(float(v)):
        raise ArmdCalibrationError(f"{where}.{key} must be a finite number, got {v!r}")
    return float(v)


@dataclass(frozen=True)
class ArmdCameraCalibration:
    """Camera calibration read from armd: intrinsics, mount and the FK it is relative to."""

    intrinsics: CameraIntrinsics
    hand_eye: HandEyeResult
    table_z_m: float | None = None
    solved_at: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def cam_to_base(self, joints: Sequence[float]) -> Transform:
        """``T_base_cam`` for armd joint positions (J1..J6 at least), as armd computes it."""
        return self.hand_eye.cam_to_base(joints)

    def hand_eye_dict(self) -> dict[str, Any]:
        """File form readable by :meth:`HandEyeCalibration.load_result` (``--hand-eye``)."""
        he = self.hand_eye
        jm = he.joint_map
        return {
            "kind": "hand_eye_result",
            "setup": "eye_in_hand",
            "source": SOURCE,
            "frame": "end_link (tcp_offset_m 0); T_base_cam = FK_corrected(q) @ T_cam_to_gripper",
            "tcp_offset_m": list(he.tcp_offset_m),
            "kinematics_correction": None
            if he.kinematics_correction is None
            else [j.to_dict() for j in he.kinematics_correction],
            "model_joint_map": None
            if jm is None
            else [{"sign": s, "offset_rad": o} for s, o in zip(jm.sign, jm.offset_rad)],
            "result": {"T_cam_to_gripper": he.transform.matrix.tolist(), "tcp_offset_m": list(he.tcp_offset_m)},
            "armd": dict(self.provenance),
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    def export(self, out_dir: str | Path) -> dict[str, str]:
        """Write ``hand_eye.json`` and ``intrinsics.json`` into ``out_dir``; returns their paths."""
        out = Path(out_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        paths = {"hand_eye": out / "hand_eye.json", "intrinsics": out / "intrinsics.json"}
        paths["hand_eye"].write_text(json.dumps(self.hand_eye_dict(), indent=2) + "\n", encoding="utf-8")
        paths["intrinsics"].write_text(json.dumps(self.intrinsics.to_dict(), indent=2) + "\n", encoding="utf-8")
        return {k: str(v) for k, v in paths.items()}


def from_documents(
    calibration: Mapping[str, Any],
    schema: Mapping[str, Any] | None = None,
    *,
    use_correction: bool = True,
) -> ArmdCameraCalibration:
    """Build the calibration from armd's ``/api/v1/calibration`` (and ``/api/v1/observation/schema``) JSON.

    The live mount and correction (top-level ``camera_mount`` / ``kinematics_correction``) are what armd
    uses; the stored ``calibration.*`` values are the fallback. ``use_correction=False`` drops the kinematic
    correction (URDF chain), for comparisons only.
    """
    if not isinstance(calibration, Mapping):
        raise ArmdCalibrationError("calibration response must be a JSON object")
    stored = calibration.get("calibration")
    stored = stored if isinstance(stored, Mapping) else {}
    if calibration.get("load_error"):
        raise ArmdCalibrationError(f"armd could not load its calibration: {calibration['load_error']}")

    mount = calibration.get("camera_mount")
    if not isinstance(mount, Mapping) or mount.get("q_end_cam") is None:
        mount = stored.get("camera_mount")
    if not isinstance(mount, Mapping) or mount.get("q_end_cam") is None or mount.get("offset_m") is None:
        raise ArmdCalibrationError(
            "armd has no camera calibration (camera_mount.q_end_cam / offset_m); calibrate the camera in the cockpit"
        )
    if mount.get("flip"):
        raise ArmdCalibrationError("camera_mount.flip=true is not supported with q_end_cam")
    r_end_cam = quat_wxyz_to_matrix(mount["q_end_cam"])
    off = mount["offset_m"]
    if isinstance(off, (str, bytes)) or not isinstance(off, Sequence) or len(off) != 3:
        raise ArmdCalibrationError(f"camera_mount.offset_m must be 3 numbers, got {off!r}")
    offset = np.asarray([float(v) for v in off], dtype=np.float64)
    if not np.all(np.isfinite(offset)):
        raise ArmdCalibrationError(f"camera_mount.offset_m must be finite, got {off!r}")

    intr = stored.get("intrinsics")
    if not isinstance(intr, Mapping):
        raise ArmdCalibrationError("armd calibration has no intrinsics")
    where = "calibration.intrinsics"
    try:
        width, height = intr.get("width"), intr.get("height")
        if isinstance(width, float) and width.is_integer():
            width = int(width)
        if isinstance(height, float) and height.is_integer():
            height = int(height)
        dist = [_num(intr, k, where) if intr.get(k) is not None else 0.0 for k in ("k1", "k2", "p1", "p2", "k3")]
        intrinsics = CameraIntrinsics(
            width=width,  # type: ignore[arg-type]
            height=height,  # type: ignore[arg-type]
            fx=_num(intr, "fx", where),
            fy=_num(intr, "fy", where),
            cx=_num(intr, "cx", where),
            cy=_num(intr, "cy", where),
            dist=dist if any(dist) else [],
        )
    except ValueError as exc:
        raise ArmdCalibrationError(f"{where}: {exc}") from exc

    corr_raw = calibration.get("kinematics_correction")
    if corr_raw is None:
        kin = stored.get("kinematics")
        corr_raw = kin.get("joints") if isinstance(kin, Mapping) else None
    try:
        correction = kinematics.parse_kinematic_correction(corr_raw) if use_correction else None
    except ValueError as exc:
        raise ArmdCalibrationError(str(exc)) from exc

    joint_map: kinematics.JointMap | None = None
    if schema is not None:
        try:
            check_b601_compatibility(dict(schema))
        except ValueError as exc:
            raise ArmdCalibrationError(f"{exc}; local FK does not apply") from exc
        joint_map = kinematics.JointMap.from_schema(dict(schema))
        if joint_map is None:
            raise ArmdCalibrationError("observation schema has no valid model_joint_map")

    t_end_cam = Transform.from_rot_trans(r_end_cam, offset)
    hand_eye = HandEyeResult(
        setup="eye_in_hand",
        transform=t_end_cam,
        tcp_offset_m=(0.0, 0.0, 0.0),
        kinematics_correction=correction,
        joint_map=joint_map,
    )
    tz = stored.get("table_z_m")
    table_z = float(tz) if isinstance(tz, numbers.Real) and not isinstance(tz, bool) and math.isfinite(tz) else None
    rms = stored.get("rms") if isinstance(stored.get("rms"), Mapping) else {}
    provenance = {
        "solved_at": stored.get("solved_at"),
        "calibrated": calibration.get("calibrated"),
        "stale": calibration.get("stale"),
        "q_end_cam": [float(v) for v in mount["q_end_cam"]],
        "offset_m": offset.tolist(),
        "tilt_deg": mount.get("tilt_deg"),
        "kin_level": rms.get("kin_level"),
        "kin_heldout_mm": rms.get("kin_heldout_mm"),
        "reproj_px": rms.get("reproj_px"),
        "correction_applied": correction is not None,
        "profile_id": None if schema is None else schema.get("profile_id"),
    }
    return ArmdCameraCalibration(
        intrinsics=intrinsics,
        hand_eye=hand_eye,
        table_z_m=table_z,
        solved_at=stored.get("solved_at"),
        provenance=provenance,
    )


def _get_json(url: str, timeout: float) -> Any:
    from rebot import _http

    res = _http.request("GET", url, timeout=timeout)
    res.raise_for_status()
    return res.json()


def fetch(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    timeout: float = 5.0,
    use_correction: bool = True,
    base_url: str | None = None,
) -> ArmdCameraCalibration:
    """``GET /api/v1/calibration`` and ``/api/v1/observation/schema`` from armd -> :class:`ArmdCameraCalibration`."""
    base = (base_url or f"http://{host}:{int(port)}").rstrip("/")
    try:
        calib = _get_json(f"{base}/api/v1/calibration", timeout)
        schema = _get_json(f"{base}/api/v1/observation/schema", timeout)
    except (RebotError, OSError, ValueError) as exc:
        raise ArmdCalibrationError(f"cannot read the calibration from armd at {base}: {exc}") from exc
    return from_documents(calib, schema, use_correction=use_correction)
