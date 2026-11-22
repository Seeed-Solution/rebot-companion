"""Canonical tool configuration digest and armd overlay validation.

Implements the cross-language ``v1:<sha256>`` digest and ``armd`` overlay
validation rules defined in ``canonical_tool_spec.md`` so ``rebot-armd``,
``rebot-companion``, and ``rebot-playground`` produce identical digests.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MAX_TCP_OFFSET_NORM_M = 0.30
MAX_CHECK_POINT_NORM_M = 0.50
MAX_EXTRA_CHECK_POINTS = 32
MAX_JAW_OPENING_M = 0.20
MAX_EDGE_TO_LOW_ABS_M = 0.10
MAX_MICRO_INPUT_ABS = 1_000_000_000.0
MAX_SAFE_MICRO_INT = 9_007_199_254_740_991

VALID_TOOL_KINDS = frozenset({"gripper", "suction", "screwdriver"})
VALID_HOLDING_MODES = frozenset({"torque_and_gap", "position_gap", "load_and_gap"})
KNOWN_ROBOT_PROFILES = frozenset({"b601dm", "b601rs", "so101", "so100"})
_VALID_TOOL_ID_RE = re.compile(r"\A[A-Za-z0-9_.-]{1,64}\Z")
_ROBOT_GRIPPER_LIMITS: dict[str, tuple[float, float]] = {
    "b601dm": (-5.75, 0.10),
    "so101": (-0.174533, 1.745329),
    "so100": (-0.174533, 1.745329),
}
_B601DM_SIM_DEFAULT_JAW_OPENING: list[list[float]] = [[-5.7, 0.085], [0.0, 0.0]]

_ROBOT_ALIASES: dict[str, str] = {
    "rebot_b601dm": "b601dm",
    "b601dm": "b601dm",
    "rebot_dm": "b601dm",
    "rebot_b601_rs": "b601rs",
    "rebot_b601rs": "b601rs",
    "b601rs": "b601rs",
    "b601_rs": "b601rs",
    "rebot_rs": "b601rs",
    "so_arm101": "so101",
    "so101": "so101",
    "so_arm100": "so100",
    "so100": "so100",
}

_B601DM_BASELINE_GRIPPER_POLICY: dict[str, Any] = {
    "closed_rad": 0.0,
    "open_rad": -5.7,
    "holding_gap_rad": 0.30,
    "holding_load_fraction": None,
    "holding_mode": "torque_and_gap",
    "holding_torque_nm": 0.0667,
    "contact_torque_nm": 0.6,
    "squeeze_rad": 0.15,
    "settle_ms": 300,
    "max_close_torque_nm": 1.0,
    "max_lead_rad": 0.35,
    "stream_contact_speed_rad_s": 0.3,
}
_B601DM_BASELINE_MAX_GRASP_WIDTH_M = 0.075
_B601DM_BASELINE_GRASP_HEIGHT_M = 0.015
_B601DM_STOCK_EDGE_TO_LOW_M = 0.0023

_SO101_BASELINE_GRIPPER_POLICY: dict[str, Any] = {
    "closed_rad": 0.0,
    "open_rad": 1.5,
    "jaw_opening_nominal": [[0.0, 0.0], [1.5, 0.065]],
    "holding_gap_rad": 0.08,
    "holding_load_fraction": 0.18,
    "holding_mode": "load_and_gap",
    "holding_torque_nm": 0.0,
    "contact_torque_nm": None,
    "squeeze_rad": 0.05,
    "settle_ms": 300,
    "max_close_torque_nm": None,
    "max_lead_rad": None,
    "stream_contact_speed_rad_s": None,
}
_SO101_BASELINE_MAX_GRASP_WIDTH_M = 0.065
_SO101_BASELINE_GRASP_HEIGHT_M = 0.015

_TOOL_TOP_KEYS = frozenset(
    {
        "id",
        "name",
        "kind",
        "version",
        "description",
        "tool_xml",
        "robots",
        "attach_body",
        "replace_bodies",
        "replace_geoms",
        "replace_equalities",
        "replace_actuators",
        "driven_joint",
        "coupled_joint",
        "actuator",
        "motor_to_joint_scale",
        "finger_geoms",
        "tcp_site",
        "tcp_offset",
        "suction_range_m",
        "io",
        "assets",
        "armd",
    }
)

_ARMD_TOP_KEYS = frozenset(
    {
        "extra_check_points_end_m",
        "physical_contact_end_m",
        "contact_opening_m",
        "dynamics",
        "gripper_policy",
        "grasp",
    }
)
_DYNAMICS_KEYS = frozenset({"mass_delta_kg", "com_moment_delta_nm"})
_GRIPPER_POLICY_KEYS = frozenset(
    {
        "closed_rad",
        "open_rad",
        "jaw_opening_nominal",
        "holding_gap_rad",
        "holding_torque_nm",
        "contact_torque_nm",
        "squeeze_rad",
        "max_close_torque_nm",
    }
)
_GRASP_KEYS = frozenset({"max_grasp_width_m", "grasp_height_m", "edge_to_low_m"})


def normalize_robot_id(robot_id: str) -> str:
    """Normalize robot profile/wire aliases to the canonical digest ``robot_id``."""
    raw = str(robot_id or "").strip()
    if not raw:
        return ""
    key = raw.lower().replace("-", "_")
    return _ROBOT_ALIASES.get(key, raw)


def _finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    vf = float(val)
    if not math.isfinite(vf):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return vf


def _opt_finite_float(val: Any, name: str) -> float | None:
    if val is None:
        return None
    return _finite_float(val, name)


def _to_f32(val: float) -> float:
    """Narrow a finite Python float to IEEE-754 float32 matching Rust ``as f32``."""
    try:
        return struct.unpack("f", struct.pack("f", float(val)))[0]
    except OverflowError as exc:
        raise ValueError(f"value {val!r} overflows IEEE-754 float32") from exc


def _to_micro(val: Any, name: str) -> int:
    """Convert a finite float to micro-units using exact half-away-from-zero rounding."""
    vf = _finite_float(val, name)
    if abs(vf) > MAX_MICRO_INPUT_ABS:
        raise ValueError(f"{name}={vf!r} overflows canonical micro-unit range +/-{MAX_MICRO_INPUT_ABS:.0f}")
    scaled = vf * 1_000_000.0
    abs_s = abs(scaled)
    tr = math.trunc(abs_s)
    mag = tr + (1 if (abs_s - tr) >= 0.5 else 0)
    return -mag if (scaled < 0 and mag != 0) else mag


def _to_micro_opt(val: Any, name: str) -> int | None:
    if val is None:
        return None
    return _to_micro(val, name)


def _check_vec3(val: Any, name: str, *, max_norm: float | None = None) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{name} must be a 3-element list, got {val!r}")
    coords = [_finite_float(v, f"{name}[{i}]") for i, v in enumerate(val)]
    if max_norm is not None:
        norm = math.sqrt(coords[0] * coords[0] + coords[1] * coords[1] + coords[2] * coords[2])
        if norm > max_norm:
            raise ValueError(f"|{name}|={norm:.4f} m exceeds maximum {max_norm:.2f} m")
    return coords


def _interp_jaw_opening(points: Sequence[Sequence[float]], rad: float) -> float:
    """Evaluate piecewise-linear jaw opening matching Rust ``JawOpening::opening_m`` f32 math."""
    if not points:
        return 0.0
    pts = [[_to_f32(p[0]), _to_f32(p[1])] for p in points]
    j7 = _to_f32(rad)
    if len(pts) == 1:
        return pts[0][1]
    p_first = pts[0]
    p_last = pts[-1]
    dir_r = _to_f32(p_last[0] - p_first[0])
    if dir_r > 0.0:
        if j7 <= p_first[0]:
            return p_first[1]
        if j7 >= p_last[0]:
            return p_last[1]
    else:
        if j7 >= p_first[0]:
            return p_first[1]
        if j7 <= p_last[0]:
            return p_last[1]
    for idx in range(len(pts) - 1):
        p0, p1 = pts[idx], pts[idx + 1]
        span = _to_f32(p1[0] - p0[0])
        if abs(span) > _to_f32(1e-6):
            t = _to_f32(_to_f32(j7 - p0[0]) / span)
            if 0.0 <= t <= 1.0:
                return _to_f32(p0[1] + _to_f32(t * _to_f32(p1[1] - p0[1])))
    return p_last[1]


def validate_jaw_opening_points(
    points: Any,
    *,
    closed_rad: float | None = None,
    open_rad: float | None = None,
    max_grasp_width_m: float | None = None,
    name: str = "armd.gripper_policy.jaw_opening_nominal",
) -> list[list[float]]:
    """Validate piecewise-linear jaw opening pairs ``[[rad, opening_m], ...]``."""
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise ValueError(f"{name} must contain at least 2 [rad, opening_m] pairs")

    parsed: list[list[float]] = []
    f32_pts: list[list[float]] = []
    for idx, pair in enumerate(points):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{name}[{idx}] must be a 2-element [rad, opening_m] pair, got {pair!r}")
        rad = _finite_float(pair[0], f"{name}[{idx}][0]")
        opening = _finite_float(pair[1], f"{name}[{idx}][1]")
        _to_micro(rad, f"{name}[{idx}][0]")
        _to_micro(opening, f"{name}[{idx}][1]")
        rad_f32 = _to_f32(rad)
        op_f32 = _to_f32(opening)
        if op_f32 < 0.0 or op_f32 > _to_f32(MAX_JAW_OPENING_M):
            raise ValueError(f"{name}[{idx}] opening {opening} m must be in [0.0, {MAX_JAW_OPENING_M}]")
        parsed.append([rad, opening])
        f32_pts.append([rad_f32, op_f32])

    dj0 = _to_f32(f32_pts[1][0] - f32_pts[0][0])
    dw0 = _to_f32(f32_pts[1][1] - f32_pts[0][1])
    if abs(dj0) < _to_f32(1e-6) or abs(dw0) < _to_f32(1e-6):
        raise ValueError(f"{name} points must be strictly monotonic")
    for idx in range(1, len(f32_pts)):
        dj = _to_f32(f32_pts[idx][0] - f32_pts[idx - 1][0])
        dw = _to_f32(f32_pts[idx][1] - f32_pts[idx - 1][1])
        if abs(dj) < _to_f32(1e-6) or abs(dw) < _to_f32(1e-6):
            raise ValueError(f"{name} points must be strictly monotonic")
        if (dj > 0.0) != (dj0 > 0.0) or (dw > 0.0) != (dw0 > 0.0):
            raise ValueError(f"{name} points must be strictly monotonic")

    if closed_rad is not None and open_rad is not None:
        c_rad = _to_f32(_finite_float(closed_rad, "closed_rad"))
        o_rad = _to_f32(_finite_float(open_rad, "open_rad"))
        if abs(_to_f32(o_rad - c_rad)) < _to_f32(1e-6):
            raise ValueError("closed_rad and open_rad must be distinct")
        # Opening must increase in the closed_rad -> open_rad direction.
        slope_dir = _to_f32(_to_f32(f32_pts[-1][1] - f32_pts[0][1]) / _to_f32(f32_pts[-1][0] - f32_pts[0][0]))
        if _to_f32(slope_dir * _to_f32(o_rad - c_rad)) <= 0.0:
            raise ValueError(
                f"{name} is inverted relative to closed_rad={c_rad} -> open_rad={o_rad} (must widen toward open_rad)"
            )
        rads = [p[0] for p in f32_pts]
        jo_min = min(rads)
        jo_max = max(rads)
        pol_min = min(c_rad, o_rad)
        pol_max = max(c_rad, o_rad)
        if jo_min > _to_f32(pol_min + _to_f32(1e-4)) or jo_max < _to_f32(pol_max - _to_f32(1e-4)):
            raise ValueError(
                f"{name} angular span [{jo_min:.4f}, {jo_max:.4f}] does not cover "
                f"policy span [{pol_min:.4f}, {pol_max:.4f}]"
            )
        w_closed = _interp_jaw_opening(f32_pts, c_rad)
        w_open = _interp_jaw_opening(f32_pts, o_rad)
        if w_open <= _to_f32(w_closed + _to_f32(1e-6)):
            raise ValueError(
                f"{name} at open_rad ({w_open:.4f} m) must be wider than at closed_rad ({w_closed:.4f} m)"
            )
        if max_grasp_width_m is not None:
            max_w = _finite_float(max_grasp_width_m, "max_grasp_width_m")
            if max_w > 0.0:
                if float(w_open) + 1e-6 < max_w:
                    raise ValueError(
                        f"{name} reachable open width {w_open:.4f} m at open_rad={o_rad:.4f} "
                        f"is below max_grasp_width_m={max_w:.4f} m"
                    )
    elif max_grasp_width_m is not None:
        max_w = _finite_float(max_grasp_width_m, "max_grasp_width_m")
        if max_w > 0.0:
            max_opening = max(p[1] for p in f32_pts)
            if max_opening + 1e-6 < max_w:
                raise ValueError(
                    f"{name} maximum reachable width {max_opening:.4f} m is below max_grasp_width_m={max_w:.4f} m"
                )

    return parsed


def validate_armd_overlay(
    armd: Mapping[str, Any],
    *,
    tcp_offset: Sequence[float] | None = None,
    closed_rad: float | None = None,
    open_rad: float | None = None,
    max_grasp_width_m: float | None = None,
    kind: str | None = None,
    attach_body: str | None = None,
) -> dict[str, Any]:
    """Validate an ``armd`` tool overlay dict strictly, rejecting unknown keys and invalid values."""
    if tcp_offset is not None:
        _check_vec3(tcp_offset, "tcp_offset", max_norm=MAX_TCP_OFFSET_NORM_M)

    if kind is not None:
        norm_kind = str(kind).strip().lower()
        if norm_kind not in VALID_TOOL_KINDS:
            raise ValueError(f"Invalid tool kind {kind!r}; expected one of {sorted(VALID_TOOL_KINDS)}")
    else:
        norm_kind = None

    if attach_body is not None:
        ab = str(attach_body).strip()
        if ab and ab != "end_link":
            raise ValueError(f"Unsupported attach_body {attach_body!r}; only 'end_link' is supported")

    if not isinstance(armd, Mapping):
        raise ValueError("armd overlay must be a JSON object")

    unknown = sorted(set(armd.keys()) - _ARMD_TOP_KEYS)
    if unknown:
        raise ValueError(f"Unknown key(s) in armd overlay: {', '.join(unknown)}")

    if norm_kind is not None and norm_kind != "gripper":
        if armd.get("gripper_policy") is not None or armd.get("grasp") is not None:
            raise ValueError(f"Tool with kind {norm_kind!r} cannot specify armd.gripper_policy or armd.grasp")

    if "extra_check_points_end_m" in armd:
        pts = armd["extra_check_points_end_m"]
        if not isinstance(pts, list):
            raise ValueError("armd.extra_check_points_end_m must be a list of [x, y, z] points")
        if len(pts) > MAX_EXTRA_CHECK_POINTS:
            raise ValueError(
                f"armd.extra_check_points_end_m has {len(pts)} points, exceeding max {MAX_EXTRA_CHECK_POINTS}"
            )
        for idx, pt in enumerate(pts):
            _check_vec3(pt, f"armd.extra_check_points_end_m[{idx}]", max_norm=MAX_CHECK_POINT_NORM_M)

    if armd.get("physical_contact_end_m") is not None:
        _check_vec3(armd["physical_contact_end_m"], "armd.physical_contact_end_m", max_norm=MAX_CHECK_POINT_NORM_M)

    if armd.get("contact_opening_m") is not None:
        opening = _finite_float(armd["contact_opening_m"], "armd.contact_opening_m")
        if opening < 0.0 or opening > MAX_JAW_OPENING_M:
            raise ValueError(f"armd.contact_opening_m={opening} must be in [0.0, {MAX_JAW_OPENING_M}]")

    dyn = armd.get("dynamics")
    if dyn is not None:
        if not isinstance(dyn, Mapping):
            raise ValueError("armd.dynamics must be a JSON object")
        unknown_dyn = sorted(set(dyn.keys()) - _DYNAMICS_KEYS)
        if unknown_dyn:
            raise ValueError(f"Unknown key(s) in armd.dynamics: {', '.join(unknown_dyn)}")
        _opt_finite_float(dyn.get("mass_delta_kg"), "armd.dynamics.mass_delta_kg")
        _opt_finite_float(dyn.get("com_moment_delta_nm"), "armd.dynamics.com_moment_delta_nm")

    grasp = armd.get("grasp")
    eff_max_w = max_grasp_width_m
    if grasp is not None:
        if not isinstance(grasp, Mapping):
            raise ValueError("armd.grasp must be a JSON object")
        unknown_grasp = sorted(set(grasp.keys()) - _GRASP_KEYS)
        if unknown_grasp:
            raise ValueError(f"Unknown key(s) in armd.grasp: {', '.join(unknown_grasp)}")
        max_w = _opt_finite_float(grasp.get("max_grasp_width_m"), "armd.grasp.max_grasp_width_m")
        if max_w is not None:
            if not (0.0 <= max_w <= MAX_JAW_OPENING_M):
                raise ValueError(f"armd.grasp.max_grasp_width_m={max_w} must be in [0.0, {MAX_JAW_OPENING_M}]")
            eff_max_w = max_w
        grasp_h = _opt_finite_float(grasp.get("grasp_height_m"), "armd.grasp.grasp_height_m")
        if grasp_h is not None and not (0.005 <= grasp_h <= 0.2):
            raise ValueError("armd.grasp.grasp_height_m must be in [0.005, 0.2] m")
        edge_to_low = _opt_finite_float(grasp.get("edge_to_low_m"), "armd.grasp.edge_to_low_m")
        if edge_to_low is not None and not (-MAX_EDGE_TO_LOW_ABS_M <= edge_to_low <= MAX_EDGE_TO_LOW_ABS_M):
            raise ValueError(
                f"armd.grasp.edge_to_low_m={edge_to_low} must be in [-{MAX_EDGE_TO_LOW_ABS_M:.2f}, {MAX_EDGE_TO_LOW_ABS_M:.2f}]"
            )

    gp = armd.get("gripper_policy")
    if gp is not None:
        if not isinstance(gp, Mapping):
            raise ValueError("armd.gripper_policy must be a JSON object")
        unknown_gp = sorted(set(gp.keys()) - _GRIPPER_POLICY_KEYS)
        if unknown_gp:
            raise ValueError(f"Unknown key(s) in armd.gripper_policy: {', '.join(unknown_gp)}")

        eff_closed = _opt_finite_float(gp.get("closed_rad"), "armd.gripper_policy.closed_rad")
        eff_open = _opt_finite_float(gp.get("open_rad"), "armd.gripper_policy.open_rad")
        if eff_closed is not None:
            _to_micro(eff_closed, "armd.gripper_policy.closed_rad")
        else:
            eff_closed = closed_rad
        if eff_open is not None:
            _to_micro(eff_open, "armd.gripper_policy.open_rad")
        else:
            eff_open = open_rad

        holding_gap = _opt_finite_float(gp.get("holding_gap_rad"), "armd.gripper_policy.holding_gap_rad")
        if holding_gap is not None:
            _to_micro(holding_gap, "armd.gripper_policy.holding_gap_rad")
            if _to_f32(holding_gap) < 0.0:
                raise ValueError("armd.gripper_policy.holding_gap_rad must be >= 0")

        holding_torque = _opt_finite_float(gp.get("holding_torque_nm"), "armd.gripper_policy.holding_torque_nm")
        if holding_torque is not None:
            _to_micro(holding_torque, "armd.gripper_policy.holding_torque_nm")
            if _to_f32(holding_torque) < 0.0:
                raise ValueError("armd.gripper_policy.holding_torque_nm must be >= 0")

        squeeze = _opt_finite_float(gp.get("squeeze_rad"), "armd.gripper_policy.squeeze_rad")
        if squeeze is not None:
            _to_micro(squeeze, "armd.gripper_policy.squeeze_rad")
            if not (0.0 <= _to_f32(squeeze) <= 0.5):
                raise ValueError("armd.gripper_policy.squeeze_rad must be in [0.0, 0.5]")

        contact_torque = _opt_finite_float(gp.get("contact_torque_nm"), "armd.gripper_policy.contact_torque_nm")
        if contact_torque is not None:
            _to_micro(contact_torque, "armd.gripper_policy.contact_torque_nm")
            if _to_f32(contact_torque) <= 0.0:
                raise ValueError("armd.gripper_policy.contact_torque_nm must be > 0")

        max_close_torque = _opt_finite_float(gp.get("max_close_torque_nm"), "armd.gripper_policy.max_close_torque_nm")
        if max_close_torque is not None:
            _to_micro(max_close_torque, "armd.gripper_policy.max_close_torque_nm")
            if _to_f32(max_close_torque) <= 0.0:
                raise ValueError("armd.gripper_policy.max_close_torque_nm must be > 0")

        if contact_torque is not None and max_close_torque is not None and _to_f32(contact_torque) >= _to_f32(max_close_torque):
            raise ValueError("armd.gripper_policy.contact_torque_nm must be < max_close_torque_nm")

        if gp.get("jaw_opening_nominal") is not None:
            validate_jaw_opening_points(
                gp["jaw_opening_nominal"],
                closed_rad=_to_f32(eff_closed) if eff_closed is not None else None,
                open_rad=_to_f32(eff_open) if eff_open is not None else None,
                max_grasp_width_m=eff_max_w,
            )

    return json.loads(json.dumps(armd))


def _robot_baseline_gripper_policy(robot: str) -> dict[str, Any] | None:
    if robot == "b601dm":
        return copy.deepcopy(_B601DM_BASELINE_GRIPPER_POLICY)
    if robot in ("so101", "so100"):
        return copy.deepcopy(_SO101_BASELINE_GRIPPER_POLICY)
    return None


def _robot_baseline_grasp(robot: str, *, is_stock: bool) -> dict[str, float | None]:
    if robot == "b601dm":
        return {
            "max_grasp_width_m": _B601DM_BASELINE_MAX_GRASP_WIDTH_M,
            "grasp_height_m": _B601DM_BASELINE_GRASP_HEIGHT_M,
            "edge_to_low_m": _B601DM_STOCK_EDGE_TO_LOW_M if is_stock else None,
        }
    if robot in ("so101", "so100"):
        return {
            "max_grasp_width_m": _SO101_BASELINE_MAX_GRASP_WIDTH_M,
            "grasp_height_m": _SO101_BASELINE_GRASP_HEIGHT_M,
            "edge_to_low_m": None,
        }
    return {
        "max_grasp_width_m": None,
        "grasp_height_m": None,
        "edge_to_low_m": None,
    }


def _normalize_jaw_opening_alias(src: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if src is None:
        return None
    out = dict(src)
    if "jaw_opening" in out:
        jo = out.pop("jaw_opening")
        if isinstance(jo, Mapping):
            if "points" not in jo or jo.get("points") is None:
                raise ValueError("Invalid gripper_policy.jaw_opening: mapping must contain non-null 'points'")
            pts = jo.get("points")
        else:
            pts = jo
        if out.get("jaw_opening_nominal") is None:
            if pts is not None:
                out["jaw_opening_nominal"] = pts
            elif "jaw_opening_nominal" not in out:
                out["jaw_opening_nominal"] = None
    return out


def _merge_gripper_policy(
    robot: str,
    armd_gp: Mapping[str, Any] | None,
    resolved_gripper_policy: Mapping[str, Any] | None,
    *,
    is_stock: bool = True,
) -> dict[str, Any] | None:
    baseline = _robot_baseline_gripper_policy(robot)
    if baseline is None and armd_gp is None and resolved_gripper_policy is None:
        return None
    norm_resolved = _normalize_jaw_opening_alias(resolved_gripper_policy)
    norm_armd = _normalize_jaw_opening_alias(armd_gp)
    merged: dict[str, Any] = dict(baseline) if baseline is not None else {}
    has_override_jaw = (
        (norm_resolved is not None and norm_resolved.get("jaw_opening_nominal") is not None)
        or (norm_armd is not None and norm_armd.get("jaw_opening_nominal") is not None)
    )
    if not is_stock and not has_override_jaw:
        merged.pop("jaw_opening_nominal", None)
    for src in (norm_resolved, norm_armd):
        if src is None:
            continue
        for k, v in src.items():
            if v is not None or k not in merged:
                merged[k] = v
    return merged


def _validate_merged_gripper_policy(
    merged: Mapping[str, Any],
    *,
    robot: str,
    max_grasp_width_m: float | None = None,
) -> None:
    """Validate all post-merge gripper_policy invariants, matching Rust ``validate_effective_gripper_policy``."""
    closed_rad_f64 = _opt_finite_float(merged.get("closed_rad"), "gripper_policy.closed_rad")
    open_rad_f64 = _opt_finite_float(merged.get("open_rad"), "gripper_policy.open_rad")
    holding_gap_f64 = _opt_finite_float(merged.get("holding_gap_rad"), "gripper_policy.holding_gap_rad")
    holding_torque_f64 = _opt_finite_float(merged.get("holding_torque_nm"), "gripper_policy.holding_torque_nm")
    squeeze_f64 = _opt_finite_float(merged.get("squeeze_rad"), "gripper_policy.squeeze_rad")

    if any(v is None for v in (closed_rad_f64, open_rad_f64, holding_gap_f64, holding_torque_f64, squeeze_f64)):
        raise ValueError("gripper_policy requires finite closed_rad, open_rad, holding_gap_rad, holding_torque_nm, squeeze_rad")
    assert closed_rad_f64 is not None and open_rad_f64 is not None
    assert holding_gap_f64 is not None and holding_torque_f64 is not None and squeeze_f64 is not None

    closed_rad = _to_f32(closed_rad_f64)
    open_rad = _to_f32(open_rad_f64)
    holding_gap_rad = _to_f32(holding_gap_f64)
    holding_torque_nm = _to_f32(holding_torque_f64)
    squeeze_rad = _to_f32(squeeze_f64)

    lim = _ROBOT_GRIPPER_LIMITS.get(robot)
    if lim is not None:
        lim_lo, lim_hi = _to_f32(lim[0]), _to_f32(lim[1])
        if not (lim_lo <= closed_rad <= lim_hi) or not (lim_lo <= open_rad <= lim_hi):
            raise ValueError(
                f"Invalid gripper policy: closed_rad={closed_rad} / open_rad={open_rad} outside {robot} limits {lim}"
            )
    if abs(_to_f32(closed_rad - open_rad)) < _to_f32(0.1):
        raise ValueError("Invalid gripper policy: |closed_rad - open_rad| must be >= 0.1 rad")
    if holding_gap_rad < 0.0:
        raise ValueError("Invalid gripper policy: holding_gap_rad must be >= 0")
    if holding_torque_nm < 0.0:
        raise ValueError("Invalid gripper policy: holding_torque_nm must be >= 0")
    if not (0.0 <= squeeze_rad <= 0.5):
        raise ValueError("Invalid gripper policy: squeeze_rad must be in [0.0, 0.5]")

    raw_settle = merged.get("settle_ms")
    if isinstance(raw_settle, bool) or not isinstance(raw_settle, int) or not (1 <= raw_settle <= 5000):
        raise ValueError(f"Invalid gripper policy: settle_ms={raw_settle!r} must be an integer in 1..=5000")

    load_frac_f64 = _opt_finite_float(merged.get("holding_load_fraction"), "gripper_policy.holding_load_fraction")
    load_frac = _to_f32(load_frac_f64) if load_frac_f64 is not None else None
    if load_frac is not None and not (0.0 <= load_frac <= 1.0):
        raise ValueError("Invalid gripper policy: holding_load_fraction must be in [0.0, 1.0]")

    max_close_f64 = _opt_finite_float(merged.get("max_close_torque_nm"), "gripper_policy.max_close_torque_nm")
    contact_f64 = _opt_finite_float(merged.get("contact_torque_nm"), "gripper_policy.contact_torque_nm")
    max_lead_f64 = _opt_finite_float(merged.get("max_lead_rad"), "gripper_policy.max_lead_rad")
    stream_speed_f64 = _opt_finite_float(
        merged.get("stream_contact_speed_rad_s"), "gripper_policy.stream_contact_speed_rad_s"
    )
    max_close_torque = _to_f32(max_close_f64) if max_close_f64 is not None else None
    contact_torque = _to_f32(contact_f64) if contact_f64 is not None else None
    max_lead_rad = _to_f32(max_lead_f64) if max_lead_f64 is not None else None
    stream_contact_speed = _to_f32(stream_speed_f64) if stream_speed_f64 is not None else None
    for label, val in (
        ("max_close_torque_nm", max_close_torque),
        ("contact_torque_nm", contact_torque),
        ("max_lead_rad", max_lead_rad),
        ("stream_contact_speed_rad_s", stream_contact_speed),
    ):
        if val is not None and val <= 0.0:
            raise ValueError(f"Invalid gripper policy: {label} must be > 0")
    if contact_torque is not None and max_close_torque is not None and contact_torque >= max_close_torque:
        raise ValueError("Invalid gripper policy: contact_torque_nm must be below max_close_torque_nm")

    raw_hm = merged.get("holding_mode")
    if raw_hm is None:
        holding_mode = "torque_and_gap"
    elif isinstance(raw_hm, str) and raw_hm in VALID_HOLDING_MODES:
        holding_mode = raw_hm
    else:
        raise ValueError(
            f"Invalid gripper_policy.holding_mode {raw_hm!r}; expected one of {sorted(VALID_HOLDING_MODES)}"
        )
    if holding_mode == "load_and_gap" and (load_frac is None or load_frac <= 0.0):
        raise ValueError("Invalid gripper policy: load_and_gap holding mode requires holding_load_fraction > 0.0")

    raw_jaw = merged.get("jaw_opening_nominal")
    if raw_jaw is None and "jaw_opening" in merged:
        jo = merged["jaw_opening"]
        raw_jaw = jo.get("points") if isinstance(jo, Mapping) else jo
    if raw_jaw is not None:
        parsed_jaw = validate_jaw_opening_points(
            raw_jaw,
            closed_rad=closed_rad,
            open_rad=open_rad,
            max_grasp_width_m=max_grasp_width_m,
            name="gripper_policy.jaw_opening_nominal",
        )
        if lim is not None:
            for idx, pt in enumerate(parsed_jaw):
                pt_f32 = _to_f32(pt[0])
                if pt_f32 < _to_f32(lim_lo - _to_f32(1e-4)) or pt_f32 > _to_f32(lim_hi + _to_f32(1e-4)):
                    raise ValueError(
                        f"Invalid gripper policy: jaw_opening_nominal[{idx}][0]={pt[0]} outside {robot} limits {lim}"
                    )
    elif max_grasp_width_m is not None and max_grasp_width_m > 0.0:
        w_open = _interp_jaw_opening(_B601DM_SIM_DEFAULT_JAW_OPENING, open_rad)
        if float(w_open) + 1e-6 < max_grasp_width_m:
            raise ValueError(
                f"Invalid gripper policy: reachable open width {w_open:.4f} m is below max_grasp_width_m {max_grasp_width_m:.4f} m"
            )


def _canonical_gripper_policy(merged: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if merged is None:
        return None

    raw_jaw = merged.get("jaw_opening_nominal")
    if raw_jaw is None and "jaw_opening" in merged:
        jo = merged["jaw_opening"]
        if isinstance(jo, Mapping):
            raw_jaw = jo.get("points")
        else:
            raw_jaw = jo

    jaw_pairs: list[list[int]] | None = None
    if raw_jaw is not None:
        jaw_pairs = sorted(
            [
                [_to_micro(p[0], "jaw_opening_nominal.rad"), _to_micro(p[1], "jaw_opening_nominal.opening")]
                for p in raw_jaw
            ],
            key=lambda item: (item[0], item[1]),
        )

    raw_holding_mode = merged.get("holding_mode")
    if raw_holding_mode is None:
        holding_mode = "torque_and_gap"
    elif isinstance(raw_holding_mode, str) and raw_holding_mode in VALID_HOLDING_MODES:
        holding_mode = raw_holding_mode
    else:
        raise ValueError(
            f"Invalid gripper_policy.holding_mode {raw_holding_mode!r}; expected one of {sorted(VALID_HOLDING_MODES)}"
        )

    raw_settle = merged.get("settle_ms")
    if isinstance(raw_settle, bool) or not isinstance(raw_settle, int) or not (1 <= raw_settle <= 5000):
        raise ValueError(f"Invalid gripper policy: settle_ms={raw_settle!r} must be an integer in 1..=5000")

    return {
        "closed_urad": _to_micro_opt(merged.get("closed_rad"), "gripper_policy.closed_rad"),
        "contact_torque_unm": _to_micro_opt(merged.get("contact_torque_nm"), "gripper_policy.contact_torque_nm"),
        "holding_gap_urad": _to_micro_opt(merged.get("holding_gap_rad"), "gripper_policy.holding_gap_rad"),
        "holding_load_fraction_um": _to_micro_opt(
            merged.get("holding_load_fraction"), "gripper_policy.holding_load_fraction"
        ),
        "holding_mode": holding_mode,
        "holding_torque_unm": _to_micro_opt(merged.get("holding_torque_nm"), "gripper_policy.holding_torque_nm"),
        "jaw_opening_nominal": jaw_pairs,
        "max_close_torque_unm": _to_micro_opt(merged.get("max_close_torque_nm"), "gripper_policy.max_close_torque_nm"),
        "max_lead_urad": _to_micro_opt(merged.get("max_lead_rad"), "gripper_policy.max_lead_rad"),
        "open_urad": _to_micro_opt(merged.get("open_rad"), "gripper_policy.open_rad"),
        "settle_ms": raw_settle,
        "squeeze_urad": _to_micro_opt(merged.get("squeeze_rad"), "gripper_policy.squeeze_rad"),
        "stream_contact_speed_urad_s": _to_micro_opt(
            merged.get("stream_contact_speed_rad_s"), "gripper_policy.stream_contact_speed_rad_s"
        ),
    }


def validate_reserved_default_tool(raw: Mapping[str, Any], *, tool_xml: str | None = None) -> None:
    """Reject any custom composition, XML, site, offset, IO, assets, or armd overlay under ``id='default'``."""
    if "kind" in raw:
        raw_kind = raw["kind"]
        if not isinstance(raw_kind, str) or raw_kind != "gripper":
            raise ValueError("Reserved tool id 'default' must have kind 'gripper'")

    if "attach_body" in raw:
        raw_attach = raw["attach_body"]
        if not isinstance(raw_attach, str) or (raw_attach.strip() and raw_attach != "end_link"):
            raise ValueError("Reserved tool id 'default' cannot override attach_body")

    if tool_xml is not None and str(tool_xml).strip():
        raise ValueError("Reserved tool id 'default' cannot specify custom tool_xml")

    raw_xml = raw.get("tool_xml")
    if raw_xml is not None and (not isinstance(raw_xml, str) or raw_xml.strip()):
        raise ValueError("Reserved tool id 'default' cannot specify custom tool_xml")

    raw_tcp_site = raw.get("tcp_site")
    if raw_tcp_site is not None and (not isinstance(raw_tcp_site, str) or raw_tcp_site.strip() != "tcp"):
        raise ValueError("Reserved tool id 'default' cannot override tcp_site")

    if "tcp_offset" in raw and raw["tcp_offset"] is not None:
        coords = _check_vec3(raw["tcp_offset"], "tcp_offset", max_norm=MAX_TCP_OFFSET_NORM_M)
        if any(c != 0.0 for c in coords):
            raise ValueError("Reserved tool id 'default' cannot specify non-zero tcp_offset")

    for list_key in ("replace_bodies", "replace_geoms", "replace_equalities", "replace_actuators", "finger_geoms", "io", "assets"):
        val = raw.get(list_key)
        if val is not None:
            if not isinstance(val, (list, tuple)) or len(val) > 0:
                raise ValueError(f"Reserved tool id 'default' cannot specify {list_key}")

    for str_key in ("driven_joint", "coupled_joint", "actuator"):
        if raw.get(str_key) is not None:
            raise ValueError(f"Reserved tool id 'default' cannot specify {str_key}")

    if raw.get("armd") is not None:
        raise ValueError("Reserved tool id 'default' cannot carry an 'armd' overlay block")


def validate_tool_top_fields(raw: Mapping[str, Any], tool_id: str) -> None:
    """Validate wire types for all top-level ``ToolPackConfig`` fields, matching Rust serde."""
    for str_key in ("name", "version", "description", "tool_xml", "attach_body"):
        if str_key in raw and not isinstance(raw[str_key], str):
            raise ValueError(f"tool '{tool_id}': {str_key} must be a string, got {raw[str_key]!r}")

    for opt_str_key in ("driven_joint", "coupled_joint", "actuator", "tcp_site"):
        if opt_str_key in raw and raw[opt_str_key] is not None and not isinstance(raw[opt_str_key], str):
            raise ValueError(f"tool '{tool_id}': {opt_str_key} must be a string or null, got {raw[opt_str_key]!r}")

    for str_list_key in (
        "robots",
        "replace_bodies",
        "replace_geoms",
        "replace_equalities",
        "replace_actuators",
        "finger_geoms",
    ):
        if str_list_key in raw:
            val = raw[str_list_key]
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                raise ValueError(f"tool '{tool_id}': {str_list_key} must be a list of strings, got {val!r}")

    for opt_float_key in ("motor_to_joint_scale", "suction_range_m"):
        if opt_float_key in raw and raw[opt_float_key] is not None:
            _finite_float(raw[opt_float_key], f"tool '{tool_id}'.{opt_float_key}")

    for vec_list_key in ("io", "assets"):
        if vec_list_key in raw:
            val = raw[vec_list_key]
            if not isinstance(val, list):
                raise ValueError(f"tool '{tool_id}': {vec_list_key} must be a list, got {val!r}")

    if "armd" in raw and raw["armd"] is not None and not isinstance(raw["armd"], Mapping):
        raise ValueError(f"tool '{tool_id}': armd overlay must be a JSON object")


def canonical_tool_config_payload(
    manifest: Mapping[str, Any] | Any,
    robot_id: str,
    resolved_gripper_policy: Mapping[str, Any] | None = None,
    *,
    tool_xml: str | None = None,
) -> dict[str, Any]:
    """Build the canonical micro-unit payload dict for ``tool_config_digest``."""
    raw: Mapping[str, Any]
    if hasattr(manifest, "to_dict") and callable(manifest.to_dict):
        raw = manifest.to_dict()
    elif isinstance(manifest, Mapping):
        raw = manifest
    else:
        raise ValueError(f"manifest must be a mapping or ToolManifest, got {type(manifest).__name__}")

    unknown_top = sorted(set(raw.keys()) - _TOOL_TOP_KEYS)
    if unknown_top:
        raise ValueError(f"Unknown key(s) in tool manifest: {', '.join(unknown_top)}")

    if not isinstance(robot_id, str) or not robot_id.strip():
        raise ValueError("robot_id must be a non-empty string")
    robot = normalize_robot_id(robot_id)
    if robot not in KNOWN_ROBOT_PROFILES:
        raise ValueError(f"unknown robot profile {robot_id!r}")

    if "id" not in raw or not isinstance(raw["id"], str):
        raise ValueError(f"tool id must be a string, got {raw.get('id')!r}")
    tool_id = raw["id"]
    if tool_id in (".", "..") or not _VALID_TOOL_ID_RE.fullmatch(tool_id):
        raise ValueError(f"Invalid tool id {tool_id!r}; expected 1..64 of A-Z, a-z, 0-9, _, -, .")

    validate_tool_top_fields(raw, tool_id)

    if "kind" not in raw:
        kind = "gripper"
    else:
        raw_kind = raw["kind"]
        if not isinstance(raw_kind, str) or raw_kind not in VALID_TOOL_KINDS:
            raise ValueError(f"Invalid tool kind {raw_kind!r}; expected one of {sorted(VALID_TOOL_KINDS)}")
        kind = raw_kind

    if "attach_body" not in raw:
        attach_body: str | None = None
    else:
        raw_attach = raw["attach_body"]
        if raw_attach.strip() and raw_attach != "end_link":
            raise ValueError(f"Unsupported attach_body {raw_attach!r}; only 'end_link' is supported")
        attach_body = raw_attach if raw_attach.strip() else None

    if "robots" in raw and raw["robots"]:
        allowed_robots: list[str] = []
        for r in raw["robots"]:
            norm_r = normalize_robot_id(r)
            if norm_r not in KNOWN_ROBOT_PROFILES:
                raise ValueError(f"tool '{tool_id}': unknown robot target {r!r}")
            allowed_robots.append(norm_r)
        if robot not in allowed_robots:
            raise ValueError(
                f"tool '{tool_id}': robot '{robot}' is not in supported robots {allowed_robots}"
            )

    is_stock = tool_id == "default"
    is_gripper = kind == "gripper"

    if is_stock:
        validate_reserved_default_tool(raw, tool_xml=tool_xml)
    elif is_gripper and robot == "b601rs":
        raise ValueError(f"tool '{tool_id}' has kind 'gripper' but profile has no gripper joint")

    has_explicit_tcp = "tcp_offset" in raw and raw["tcp_offset"] is not None
    if has_explicit_tcp:
        tcp_raw = raw["tcp_offset"]
    elif is_stock:
        tcp_raw = [0.0, 0.0, 0.0]
    else:
        raise ValueError(f"non-stock tool '{tool_id}' must declare explicit tcp_offset: [x, y, z]")
    tcp_coords = _check_vec3(tcp_raw, "tcp_offset", max_norm=MAX_TCP_OFFSET_NORM_M)
    if is_stock and any(c != 0.0 for c in tcp_coords):
        raise ValueError("Reserved tool id 'default' cannot specify non-zero tcp_offset")
    tcp_offset_um = [_to_micro(c, f"tcp_offset[{i}]") for i, c in enumerate(tcp_coords)]

    armd = raw.get("armd")
    if armd is not None and not isinstance(armd, Mapping):
        raise ValueError("armd overlay must be a JSON object")
    armd_map: Mapping[str, Any] = armd if isinstance(armd, Mapping) else {}

    if not is_gripper:
        if armd is not None:
            validate_armd_overlay(armd, tcp_offset=tcp_coords, kind=kind, attach_body=attach_body)
        gripper_policy_out = None
        max_grasp_width_um = None
        grasp_height_um = None
        edge_to_low_um = None
    else:
        armd_gp = armd_map.get("gripper_policy")
        merged_gp = _merge_gripper_policy(
            robot,
            armd_gp if isinstance(armd_gp, Mapping) else None,
            resolved_gripper_policy,
            is_stock=is_stock,
        )
        baseline_grasp = _robot_baseline_grasp(robot, is_stock=is_stock)
        grasp_raw = armd_map.get("grasp") if isinstance(armd_map.get("grasp"), Mapping) else {}
        eff_max_w = (
            grasp_raw.get("max_grasp_width_m")
            if grasp_raw.get("max_grasp_width_m") is not None
            else baseline_grasp["max_grasp_width_m"]
        )
        eff_grasp_h = (
            grasp_raw.get("grasp_height_m")
            if grasp_raw.get("grasp_height_m") is not None
            else baseline_grasp["grasp_height_m"]
        )
        eff_edge = (
            grasp_raw.get("edge_to_low_m")
            if grasp_raw.get("edge_to_low_m") is not None
            else baseline_grasp["edge_to_low_m"]
        )
        if armd is not None:
            eff_closed = merged_gp.get("closed_rad") if merged_gp is not None else None
            eff_open = merged_gp.get("open_rad") if merged_gp is not None else None
            validate_armd_overlay(
                armd,
                tcp_offset=tcp_coords,
                closed_rad=eff_closed,
                open_rad=eff_open,
                max_grasp_width_m=eff_max_w,
                kind=kind,
                attach_body=attach_body,
            )
        if armd_gp is not None and merged_gp is None:
            raise ValueError(f"tool '{tool_id}': profile has no base gripper_policy to overlay")
        if merged_gp is not None:
            _validate_merged_gripper_policy(
                merged_gp,
                robot=robot,
                max_grasp_width_m=eff_max_w,
            )
        gripper_policy_out = _canonical_gripper_policy(merged_gp)
        max_grasp_width_um = _to_micro_opt(eff_max_w, "armd.grasp.max_grasp_width_m")
        grasp_height_um = _to_micro_opt(eff_grasp_h, "armd.grasp.grasp_height_m")
        edge_to_low_um = _to_micro_opt(eff_edge, "armd.grasp.edge_to_low_m")

    pts_raw = armd_map.get("extra_check_points_end_m") or []
    pts_set = {
        (
            _to_micro(pt[0], "extra_check_points_end_m[0]"),
            _to_micro(pt[1], "extra_check_points_end_m[1]"),
            _to_micro(pt[2], "extra_check_points_end_m[2]"),
        )
        for pt in pts_raw
    }
    extra_points_um = [list(pt) for pt in sorted(pts_set)]

    phys_raw = armd_map.get("physical_contact_end_m")
    if phys_raw is not None:
        phys_coords = _check_vec3(phys_raw, "armd.physical_contact_end_m")
        physical_contact_um: list[int] | None = [
            _to_micro(c, f"physical_contact_end_m[{i}]") for i, c in enumerate(phys_coords)
        ]
    elif is_stock:
        physical_contact_um = [0, 0, 0]
    else:
        physical_contact_um = None

    contact_opening_raw = armd_map.get("contact_opening_m")
    if contact_opening_raw is not None:
        contact_opening_um: int | None = _to_micro(contact_opening_raw, "armd.contact_opening_m")
    elif is_stock:
        contact_opening_um = 0
    else:
        contact_opening_um = None

    dyn_raw = armd_map.get("dynamics")
    dynamics_out: dict[str, int | None] | None
    if isinstance(dyn_raw, Mapping):
        dynamics_out = {
            "com_moment_delta_unm": _to_micro_opt(dyn_raw.get("com_moment_delta_nm"), "dynamics.com_moment_delta_nm"),
            "mass_delta_mg": _to_micro_opt(dyn_raw.get("mass_delta_kg"), "dynamics.mass_delta_kg"),
        }
    else:
        dynamics_out = None

    return {
        "contact_opening_um": contact_opening_um,
        "dynamics": dynamics_out,
        "edge_to_low_um": edge_to_low_um,
        "extra_points_um": extra_points_um,
        "grasp_height_um": grasp_height_um,
        "gripper_policy": gripper_policy_out,
        "kind": kind,
        "max_grasp_width_um": max_grasp_width_um,
        "physical_contact_um": physical_contact_um,
        "robot_id": robot,
        "tcp_offset_um": tcp_offset_um,
        "tool_id": tool_id,
        "v": 1,
    }


def _find_armd_bin() -> Path | None:
    """Locate the ``armd`` binary via ``ARMD_BIN``, sibling ``rebot-armd-public``, or ``PATH``."""
    env_bin = os.environ.get("ARMD_BIN")
    if env_bin is not None:
        stripped = env_bin.strip()
        if not stripped:
            return None
        p = Path(stripped).expanduser()
        return p if p.is_file() else None
    sibling = Path(__file__).resolve().parents[2] / "rebot-armd-public" / "target" / "debug" / "armd"
    if sibling.is_file():
        return sibling
    which = shutil.which("armd")
    if which:
        return Path(which)
    return None


def resolve_tool_config_via_armd(
    tool_json_path_or_manifest: str | Path | Mapping[str, Any] | Any,
    robot_id: str | None = None,
) -> dict[str, Any]:
    """Invoke ``armd --tool-info`` as the single source of truth for tool validation & digest.

    Returns the parsed JSON summary dict containing ``tcp_offset_m``, ``config_digest``,
    and ``canonical_json`` (along with ``ok``, ``id``, ``robot_id``, ``is_stock``, ``kind``).
    """
    armd_bin = _find_armd_bin()
    if armd_bin is None:
        raise FileNotFoundError(
            "armd binary not found (set ARMD_BIN, build rebot-armd-public, or install armd in PATH)"
        )

    tmp_path: str | None = None
    try:
        if isinstance(tool_json_path_or_manifest, (str, Path)):
            target_path = Path(tool_json_path_or_manifest).expanduser()
            if target_path.is_dir():
                target_path = target_path / "tool.json"
            if not target_path.is_file():
                raise FileNotFoundError(f"Tool manifest not found: {target_path}")
            json_arg = str(target_path)
        else:
            if hasattr(tool_json_path_or_manifest, "to_dict") and callable(tool_json_path_or_manifest.to_dict):
                raw = tool_json_path_or_manifest.to_dict()
            elif isinstance(tool_json_path_or_manifest, Mapping):
                raw = dict(tool_json_path_or_manifest)
            else:
                raise ValueError(
                    f"tool_json_path_or_manifest must be a path, mapping, or ToolManifest, "
                    f"got {type(tool_json_path_or_manifest).__name__}"
                )
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".json",
                encoding="utf-8",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                json.dump(raw, tmp, ensure_ascii=False)
            json_arg = tmp_path

        cmd = [str(armd_bin), "--tool-info", json_arg]
        if robot_id is not None:
            if not isinstance(robot_id, str) or not robot_id.strip():
                raise ValueError("robot_id must be a non-empty string")
            norm_robot = normalize_robot_id(robot_id)
            cmd.extend(["--robot", norm_robot or robot_id.strip()])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"armd --tool-info exited with code {proc.returncode}").strip()
            raise ValueError(err)

        try:
            data = json.loads(proc.stdout)
        except Exception as exc:
            raise RuntimeError(f"armd --tool-info returned invalid JSON: {proc.stdout!r}") from exc
        if not isinstance(data, dict) or not data.get("ok"):
            raise RuntimeError(f"armd --tool-info returned unexpected payload: {data!r}")
        for required_key in ("tcp_offset_m", "config_digest", "canonical_json"):
            if required_key not in data:
                raise RuntimeError(f"armd --tool-info output missing {required_key!r}: {data!r}")
        return data
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _reject_default_custom_tool_xml(manifest: Mapping[str, Any] | Any, tool_xml: str | None) -> None:
    if tool_xml is None or not str(tool_xml).strip():
        return
    raw = manifest.to_dict() if hasattr(manifest, "to_dict") and callable(manifest.to_dict) else manifest
    if isinstance(raw, Mapping) and raw.get("id") == "default":
        raise ValueError("Reserved tool id 'default' cannot specify custom tool_xml")


def _resolve_canonical_json_and_digest(
    manifest: Mapping[str, Any] | Any,
    robot_id: str,
    resolved_gripper_policy: Mapping[str, Any] | None = None,
    *,
    tool_xml: str | None = None,
) -> tuple[str, str]:
    """Resolve ``(canonical_json, config_digest)`` via Rust ``armd --tool-info`` when available."""
    if not isinstance(robot_id, str) or not robot_id.strip():
        raise ValueError("robot_id must be a non-empty string")
    _reject_default_custom_tool_xml(manifest, tool_xml)
    if resolved_gripper_policy is not None and not isinstance(resolved_gripper_policy, Mapping):
        raise ValueError(
            f"resolved_gripper_policy must be a mapping or None, got {type(resolved_gripper_policy).__name__}"
        )
    if _find_armd_bin() is not None:
        armd_info = resolve_tool_config_via_armd(manifest, robot_id)
        armd_json = str(armd_info["canonical_json"])
        armd_digest = str(armd_info["config_digest"])
        if resolved_gripper_policy is not None:
            payload = canonical_tool_config_payload(
                manifest,
                robot_id,
                resolved_gripper_policy,
                tool_xml=tool_xml,
            )
            py_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            if py_json != armd_json:
                raise ValueError(
                    "resolved_gripper_policy conflicts with authoritative armd --tool-info resolution"
                )
        return armd_json, armd_digest

    payload = canonical_tool_config_payload(
        manifest,
        robot_id,
        resolved_gripper_policy,
        tool_xml=tool_xml,
    )
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return canonical_json, f"v1:{digest}"


def canonical_tool_config_json(
    manifest: Mapping[str, Any] | Any,
    robot_id: str,
    resolved_gripper_policy: Mapping[str, Any] | None = None,
    *,
    tool_xml: str | None = None,
) -> str:
    """Serialize canonical tool config payload as compact sorted-key UTF-8 JSON.

    Always delegates to Rust ``armd --tool-info`` when available (never bypassing Rust
    validation when ``resolved_gripper_policy`` is passed); falls back to pure-Python
    serialization when ``armd`` is unavailable.
    """
    canonical_json, _ = _resolve_canonical_json_and_digest(
        manifest,
        robot_id,
        resolved_gripper_policy,
        tool_xml=tool_xml,
    )
    return canonical_json


def compute_tool_config_digest(
    manifest: Mapping[str, Any] | Any,
    robot_id: str,
    resolved_gripper_policy: Mapping[str, Any] | None = None,
    *,
    tool_xml: str | None = None,
) -> str:
    """Compute ``v1:<sha256>`` canonical tool config digest via ``armd --tool-info`` or Python fallback."""
    _, digest = _resolve_canonical_json_and_digest(
        manifest,
        robot_id,
        resolved_gripper_policy,
        tool_xml=tool_xml,
    )
    return digest
