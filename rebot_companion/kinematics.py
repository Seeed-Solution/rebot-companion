"""Forward / inverse kinematics for the reBot B601-DM arm.

Two models, both in the URDF base frame (metres, radians, x forward / y left / z up):

* **Full FK** (:func:`tcp_pose`): the URDF chain ``base_link -> joint1 .. joint6 -> end_joint -> end_link``
  of ``reBot-DevArm_gripper.urdf`` (rebot-armd ``assets/``; a copy is in ``tests/fixtures/``), with
  the joint origins / axes embedded below. ``end_link`` x is the tool axis. URDF joint5 = wrist swing
  (axis vertical at the park pose), joint6 = tool roll (axis along the tool). Used for hand-eye
  calibration.
* **Planar FK/IK** (:func:`fk`, :func:`solve_ik`): port of the rebot-armd Web cockpit kinematics
  (``src/api/index.html``, block ``IK-BEGIN`` .. ``IK-END`` plus ``toModel`` / ``toMotor``). J1 yaw,
  J2/J3/J4 pitch chain, J5 held at 0, J6 / gripper ignored; constants rounded to 0.1 mm and the
  joint1 x offset (-0.084 mm) ignored, so its TCP position differs from the full FK by < 0.2 mm.
  ``pitch`` is the angle of the J4->TCP vector below horizontal, i.e. ``Ry`` angle minus ``DW``.

Motor -> URDF mapping (armd joint vector index 0..6), armd's ``model_joint_map``
(``GET /api/v1/observation/schema``): URDF angle = ``sign * motor + offset_rad`` per joint
(:class:`JointMap`). B601-DM (:data:`B601DM_JOINT_MAP`): J1..J6 motor = URDF angle (all offsets 0,
matching armd ``kits/recamera-b601dm/profile/rebot-b601dm.json``: zero at the folded rest pose, jaws
opening sideways, camera holder on top). Callers connected to armd should prefer the live
``model_joint_map`` from ``GET /api/v1/observation/schema``. J1..J4 can also go through the Web
``CFG.cart.sign`` / ``CFG.cart.off`` overrides (``model = (motor - offset) / sign``, defaults 1 / 0).
Index 6 is the gripper and is not part of the FK.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .transforms import Transform

MAX_TCP_OFFSET_NORM_M = 0.30


def validate_tcp_offset(raw: Any, label: str = "tcp_offset") -> tuple[float, float, float]:
    """Validate and normalize a finite 3-element real TCP offset (``||v|| <= 0.30`` m, no bool/str)."""
    if isinstance(raw, (str, bytes, Mapping)):
        raise ValueError(f"{label} must be a 3-element real sequence, got {raw!r}")
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.shape[0] != 3:
            raise ValueError(f"{label} must have 3 elements, got shape {raw.shape!r}")
        elems = list(raw)
    elif isinstance(raw, Sequence):
        if len(raw) != 3:
            raise ValueError(f"{label} must have 3 elements, got {len(raw)}")
        elems = list(raw)
    else:
        raise ValueError(f"{label} must be a 3-element real sequence, got {raw!r}")
    coords: list[float] = []
    for idx, comp in enumerate(elems):
        if isinstance(comp, (bool, np.bool_)) or not isinstance(comp, (numbers.Real, np.floating, np.integer)):
            raise ValueError(f"{label}[{idx}] must be a finite real number, got {comp!r}")
        try:
            val = float(comp)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label}[{idx}] is not a finite float: {comp!r}") from exc
        if not math.isfinite(val):
            raise ValueError(f"{label}[{idx}] must be finite, got {comp!r}")
        coords.append(val)
    norm = math.sqrt(coords[0] * coords[0] + coords[1] * coords[1] + coords[2] * coords[2])
    if norm > MAX_TCP_OFFSET_NORM_M:
        raise ValueError(f"|{label}|={norm:.4f} m exceeds maximum {MAX_TCP_OFFSET_NORM_M:.2f} m")
    return (coords[0], coords[1], coords[2])


# Geometry, (r, z) in the arm plane -- identical to the Web constants.
S0 = (0.0200, 0.1402)  # J2 axis (r, z) at J1 = 0
A = (-0.264, 0.0)  # J2 -> J3 at q = 0, (x, z)
B = (0.2426, 0.054)  # J3 -> J4
W = (0.2617, -0.0025)  # J4 -> TCP (end_link) with J5 = 0
LA = math.hypot(*A)
LB = math.hypot(*B)
LW = math.hypot(*W)
DB = math.atan2(B[1], B[0])
DW = math.atan2(W[1], W[0])
LIM = ((-math.pi, math.pi), (-2.5, 2.5), (-3.0, 3.0), (-math.pi, math.pi))  # kinematic bounds (model rad)
TAU = 2.0 * math.pi

# Full URDF chain (reBot-DevArm_gripper.urdf): (joint, origin xyz, origin rpy, axis or None if fixed).
URDF_CHAIN = (
    ("joint1", (-8.416e-05, 0.0, 0.08465), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("joint2", (0.020084, 0.031625, 0.05555), (-1.5708, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ("joint3", (-0.264, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("joint4", (0.2426, -0.054, -0.001625), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("joint5", (0.078308, -0.0375, -0.03), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("joint6", (0.028008, 0.0, 0.04), (0.0, 1.5708, 0.0), (0.0, 0.0, 1.0)),
    ("end_joint", (0.0, 0.0, 0.15539), (0.0, -1.5708, 3.1415), None),
)


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw: ``Rz(y) @ Ry(p) @ Rx(r)``."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _axis_rot(axis: np.ndarray, a: float) -> np.ndarray:
    """Rotation by ``a`` about the unit ``axis`` (Rodrigues)."""
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + math.sin(a) * k + (1.0 - math.cos(a)) * (k @ k)


_CHAIN = tuple(
    (
        np.vstack([np.column_stack([_rpy(*rpy), xyz]), [0.0, 0.0, 0.0, 1.0]]),
        None if axis is None else np.asarray(axis, dtype=float),
    )
    for _, xyz, rpy, axis in URDF_CHAIN
)

# Web defaults for CFG.cart.sign / CFG.cart.off (motor rad = sign * model rad + offset), J1..J4.
DEFAULT_SIGN = (1.0, 1.0, 1.0, 1.0)
DEFAULT_OFFSET = (0.0, 0.0, 0.0, 0.0)

# armd profile model_offsets_rad (rebot-b601dm.json): URDF angle = motor angle + offset, J1..J6.
B601DM_MODEL_OFFSETS_RAD = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class JointMap:
    """armd joint -> URDF joint angle, J1..J6: ``model = sign[i] * motor + offset_rad[i]``.

    Same convention as armd's ``model_joint_map`` (observation schema) and ``chain.joints[]``.
    """

    sign: tuple[float, ...] = (1.0,) * 6
    offset_rad: tuple[float, ...] = B601DM_MODEL_OFFSETS_RAD
    _all_slots: tuple[tuple[float, float], ...] = field(default=(), repr=False, compare=False)

    def to_model(self, positions: Sequence[float]) -> list[float]:
        """Motor positions (J1..J6; all 6 joints required) -> URDF angles J1..J6."""
        if len(positions) < 6:
            raise ValueError(f"need at least 6 joint positions for JointMap.to_model, got {len(positions)}")
        return [self.sign[i] * float(positions[i]) + self.offset_rad[i] for i in range(6)]

    def to_motor(self, q: Sequence[float]) -> list[float]:
        """URDF angles J1..J6 -> motor positions."""
        return [(float(q[i]) - self.offset_rad[i]) / self.sign[i] for i in range(6)]

    @classmethod
    def from_schema(cls, schema) -> JointMap | None:
        """From an observation schema (dict or :class:`rebot.client.ObservationSchema`).

        Returns ``None`` when the schema has no ``model_joint_map`` or a malformed one so
        callers never silently assume B601-DM defaults on an unverified or different profile.
        """
        entries = (
            schema.get("model_joint_map") if isinstance(schema, dict) else getattr(schema, "model_joint_map", None)
        )
        try:
            if isinstance(entries, Sequence) and not isinstance(entries, (str, bytes)) and len(entries) >= 6:
                parsed_sign: list[float] = []
                parsed_off: list[float] = []
                for e in entries:
                    if not isinstance(e, Mapping):
                        return None
                    raw_s = e["sign"]
                    raw_o = e["offset_rad"]
                    if (
                        isinstance(raw_s, bool)
                        or isinstance(raw_o, bool)
                        or (
                            type(raw_s).__name__ in ("bool", "bool_")
                            and type(raw_s).__module__.split(".")[0] == "numpy"
                        )
                        or (
                            type(raw_o).__name__ in ("bool", "bool_")
                            and type(raw_o).__module__.split(".")[0] == "numpy"
                        )
                        or not isinstance(raw_s, numbers.Real)
                        or not isinstance(raw_o, numbers.Real)
                    ):
                        return None
                    s = float(raw_s)
                    o = float(raw_o)
                    if s not in (1.0, -1.0) or not math.isfinite(o):
                        return None
                    parsed_sign.append(s)
                    parsed_off.append(o)
                return cls(
                    tuple(parsed_sign[:6]),
                    tuple(parsed_off[:6]),
                    _all_slots=tuple(zip(parsed_sign, parsed_off)),
                )
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        return None


B601DM_JOINT_MAP = JointMap()


@dataclass(frozen=True)
class TcpPoint:
    """Web FK output: TCP position (m) and tool pitch below horizontal (rad)."""

    x: float
    y: float
    z: float
    pitch: float


@dataclass(frozen=True)
class IkSolution:
    ok: bool
    q: tuple[float, float, float, float] | None = None
    branch: int | None = None
    dist: float | None = None
    err: str | None = None  # 'reach' | 'singular' | 'limit'


def _rot(v: Sequence[float], p: float) -> tuple[float, float]:
    """Rotate (x, z) by phi about +y (positive phi tips +x downward)."""
    c, s = math.cos(p), math.sin(p)
    return (v[0] * c + v[1] * s, -v[0] * s + v[1] * c)


def _near(a: float, ref: float) -> float:
    # JS Math.round rounds .5 toward +inf; floor(x + 0.5) reproduces that.
    return a + TAU * math.floor((ref - a) / TAU + 0.5)


def to_model(
    positions: Sequence[float],
    sign: Sequence[float] = DEFAULT_SIGN,
    offset: Sequence[float] = DEFAULT_OFFSET,
) -> list[float]:
    """Raw motor joint positions (rad, J1..J4 used) -> URDF model angles. Mirrors Web ``toModel``."""
    if len(positions) < 4:
        raise ValueError(f"need at least 4 joint positions, got {len(positions)}")
    return [(float(positions[i]) - offset[i]) / sign[i] for i in range(4)]


def to_motor(
    q: Sequence[float],
    sign: Sequence[float] = DEFAULT_SIGN,
    offset: Sequence[float] = DEFAULT_OFFSET,
) -> list[float]:
    """URDF model angles -> motor joint positions. Mirrors Web ``toMotor``."""
    return [sign[i] * float(x) + offset[i] for i, x in enumerate(q)]


def fk(q: Sequence[float]) -> TcpPoint:
    """Web ``IK.fk``: model angles [q1..q4] -> TCP position and pitch."""
    p2 = -q[1]
    p3 = p2 + q[2]
    p4 = p3 + q[3]
    a, b, w = _rot(A, p2), _rot(B, p3), _rot(W, p4)
    r = S0[0] + a[0] + b[0] + w[0]
    z = S0[1] + a[1] + b[1] + w[1]
    return TcpPoint(x=r * math.cos(q[0]), y=r * math.sin(q[0]), z=z, pitch=p4 - DW)


@dataclass(frozen=True)
class JointCorrection:
    """Kinematic fine calibration of one joint (rebot-armd ``kinematics.joints[i]``).

    armd ``src/kinematics.rs`` ``JointCorrection``: walking the chain, joint ``i`` becomes
    ``F_i @ [Rx(tilt_rad[0]) @ Ry(tilt_rad[1]), origin_m] @ Rot(axis_i, q_i * (1 + scale) + offset_rad)``
    with ``F_i`` the URDF joint origin and ``q_i`` the URDF (model) angle. All zero = the URDF chain.
    """

    offset_rad: float = 0.0
    scale: float = 0.0
    tilt_rad: tuple[float, float] = (0.0, 0.0)
    origin_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> JointCorrection:
        if not isinstance(raw, Mapping):
            raise ValueError(f"kinematic correction joint must be an object, got {raw!r}")
        unknown = set(raw) - {"offset_rad", "scale", "tilt_rad", "origin_m"}
        if unknown:
            raise ValueError(f"kinematic correction joint has unknown fields {sorted(unknown)}")

        def _num(v: Any, label: str) -> float:
            if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(float(v)):
                raise ValueError(f"kinematic correction {label} must be a finite number, got {v!r}")
            return float(v)

        def _vec(v: Any, n: int, label: str) -> tuple[float, ...]:
            if isinstance(v, (str, bytes, Mapping)) or not isinstance(v, Sequence) or len(v) != n:
                raise ValueError(f"kinematic correction {label} must be {n} numbers, got {v!r}")
            return tuple(_num(x, label) for x in v)

        return cls(
            offset_rad=_num(raw.get("offset_rad", 0.0), "offset_rad"),
            scale=_num(raw.get("scale", 0.0), "scale"),
            tilt_rad=_vec(raw.get("tilt_rad", (0.0, 0.0)), 2, "tilt_rad"),  # type: ignore[arg-type]
            origin_m=_vec(raw.get("origin_m", (0.0, 0.0, 0.0)), 3, "origin_m"),  # type: ignore[arg-type]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "offset_rad": self.offset_rad,
            "scale": self.scale,
            "tilt_rad": list(self.tilt_rad),
            "origin_m": list(self.origin_m),
        }


def parse_kinematic_correction(raw: Any) -> tuple[JointCorrection, ...] | None:
    """armd ``kinematics_correction`` (list of 6 joint objects, or ``{"joints": [...]}``); None stays None."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        raw = raw.get("joints")
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 6:
        raise ValueError(f"kinematic correction must list 6 joints, got {raw!r}")
    return tuple(j if isinstance(j, JointCorrection) else JointCorrection.from_dict(j) for j in raw)


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def tcp_pose(
    q: Sequence[float],
    *,
    tcp_offset: Sequence[float] = (0.0, 0.0, 0.0),
    correction: Sequence[JointCorrection] | None = None,
) -> Transform:
    """Full URDF FK ``T_base_tcp`` from model angles [q1..q4] or [q1..q6].

    Missing q5 / q6 are taken as 0. With q5 = q6 = 0 the rotation equals the planar model's
    ``Rz(q1) @ Ry(-q2 + q3 + q4)`` to < 1e-4. ``tcp_offset`` translates the TCP in the
    ``end_link`` frame (``p = p_end + R_end @ tcp_offset``). ``correction`` (6 :class:`JointCorrection`,
    armd ``kinematics_correction``) gives armd's corrected chain (``kinematics::frames_prepared``).
    """
    if len(q) < 4:
        raise ValueError(f"need at least 4 joint angles, got {len(q)}")
    if correction is not None and len(correction) != 6:
        raise ValueError(f"correction must have 6 joints, got {len(correction)}")
    offset_arr = np.asarray(validate_tcp_offset(tcp_offset, "tcp_offset"), dtype=np.float64)
    qs = [float(v) for v in q[:6]] + [0.0] * (6 - min(len(q), 6))
    M = np.eye(4)
    i = 0
    for fixed, axis in _CHAIN:
        if axis is not None and correction is not None:
            c = correction[i]
            fixed = fixed.copy()
            fixed[:3, 3] = fixed[:3, 3] + fixed[:3, :3] @ np.asarray(c.origin_m, dtype=np.float64)
            fixed[:3, :3] = fixed[:3, :3] @ _rx(c.tilt_rad[0]) @ _ry(c.tilt_rad[1])
        M = M @ fixed
        if axis is not None:
            a = qs[i]
            if correction is not None:
                a = a * (1.0 + correction[i].scale) + correction[i].offset_rad
            M[:3, :3] = M[:3, :3] @ _axis_rot(axis, a)
            i += 1
    T = Transform.from_matrix(M)
    if np.any(offset_arr != 0.0):
        return Transform.from_rot_trans(T.rotation, T.translation + T.rotation @ offset_arr)
    return T


def tcp_pose_from_joints(
    positions: Sequence[float],
    sign: Sequence[float] = DEFAULT_SIGN,
    offset: Sequence[float] = DEFAULT_OFFSET,
    joint_map: JointMap = B601DM_JOINT_MAP,
    *,
    tcp_offset: Sequence[float] = (0.0, 0.0, 0.0),
    correction: Sequence[JointCorrection] | None = None,
) -> Transform:
    """Raw motor positions (as returned by armd observation) -> ``T_base_tcp``.

    Requires at least 6 joint positions (J1..J6): J1..J4 go through ``joint_map`` and then the Web
    ``sign`` / ``offset`` overrides (:func:`to_model`; defaults leave them unchanged); J5 / J6
    (indices 4, 5) go through ``joint_map`` (B601-DM default: all offsets 0); the gripper
    (index 6) is ignored. ``tcp_offset`` translates the TCP in the ``end_link`` frame; ``correction``
    is armd's kinematic correction (:func:`tcp_pose`), applied to the URDF angles.
    """
    if joint_map is None:
        raise ValueError(
            "joint_map is required (observation schema has no valid model_joint_map; "
            "pass B601DM_JOINT_MAP explicitly for legacy B601-DM daemons)"
        )
    if len(positions) < 6:
        raise ValueError(f"need at least 6 joint positions, got {len(positions)}")
    q = joint_map.to_model(positions)
    return tcp_pose(to_model(q[:4], sign, offset) + q[4:6], tcp_offset=tcp_offset, correction=correction)


def reach(p: TcpPoint) -> float:
    """Distance from the shoulder axis to the TCP (workspace sphere)."""
    r = math.hypot(p.x, p.y)
    return math.hypot(r - S0[0], p.z - S0[1])


def solve_ik(
    target: TcpPoint,
    prev: Sequence[float],
    branch: int | None = None,
    in_limits: Callable[[Sequence[float]], bool] | None = None,
    r_min: float = 0.03,
    cos_max: float = 0.998,
) -> IkSolution:
    """Web ``IK.solve``: analytic IK for position + pitch, choosing the solution nearest ``prev``."""
    yaw = math.atan2(target.y, target.x)
    rr = math.hypot(target.x, target.y)
    if rr < r_min:  # over the base axis
        yaw = prev[0]
        rr = target.x * math.cos(yaw) + target.y * math.sin(yaw)
    aw = -target.pitch  # CCW angle of the J4 -> TCP vector
    best: tuple[list[float], int, float] | None = None
    err = "reach"
    for k in range(2):  # k = 1: reach over the back
        q1 = _near(yaw + math.pi if k else yaw, prev[0])
        r = -rr if k else rr
        px = r - LW * math.cos(aw) - S0[0]
        pz = target.z - LW * math.sin(aw) - S0[1]
        c = (px * px + pz * pz - LA * LA - LB * LB) / (2 * LA * LB)
        if abs(c) > 1:
            continue
        if abs(c) > cos_max:
            if err == "reach":
                err = "singular"
            continue
        for sg in (1, -1):
            g = sg * math.acos(c)
            aa = math.atan2(pz, px) - math.atan2(LB * math.sin(g), LA + LB * math.cos(g))
            ab = aa + g
            q2 = aa - math.pi
            p3 = DB - ab
            q = [q1, _near(q2, prev[1]), 0.0, 0.0]
            q[2] = _near(p3 + q[1], prev[2])
            q[3] = _near(DW - aw - (-q[1] + q[2]), prev[3])
            if in_limits is not None:
                lim = bool(in_limits(q))
            else:
                lim = all(LIM[i][0] <= q[i] <= LIM[i][1] for i in range(4))
            if not lim:
                err = "limit"
                continue
            d = sum((q[i] - prev[i]) ** 2 for i in range(4))
            br = k * 2 + (0 if sg > 0 else 1)
            if br == branch:
                d *= 0.8  # hysteresis: prefer staying on the current branch
            if best is None or d < best[2]:
                best = (q, br, d)
    if best is None:
        return IkSolution(ok=False, err=err)
    q, br, d = best
    return IkSolution(ok=True, q=(q[0], q[1], q[2], q[3]), branch=br, dist=math.sqrt(d))
