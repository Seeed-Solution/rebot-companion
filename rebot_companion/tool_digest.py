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
import shutil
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

_ROBOT_ALIASES: dict[str, str] = {
    "rebot_b601dm": "b601dm",
    "rebot_b601_dm": "b601dm",
    "b601dm": "b601dm",
    "b601_dm": "b601dm",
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
    "max_close_torque_nm": 1.0,
    "max_lead_rad": 0.35,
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
    "max_close_torque_nm": None,
    "max_lead_rad": None,
}
_SO101_BASELINE_MAX_GRASP_WIDTH_M = 0.065
_SO101_BASELINE_GRASP_HEIGHT_M = 0.015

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
        norm = math.sqrt(sum(c * c for c in coords))
        if norm > max_norm + 1e-12:
            raise ValueError(f"|{name}|={norm:.4f} m exceeds maximum {max_norm:.2f} m")
    return coords


def _interp_jaw_opening(points: Sequence[Sequence[float]], rad: float) -> float:
    ordered = sorted(points, key=lambda p: p[0])
    if rad <= ordered[0][0]:
        return float(ordered[0][1])
    if rad >= ordered[-1][0]:
        return float(ordered[-1][1])
    for idx in range(len(ordered) - 1):
        r0, w0 = ordered[idx][0], ordered[idx][1]
        r1, w1 = ordered[idx + 1][0], ordered[idx + 1][1]
        if r0 <= rad <= r1:
            t = (rad - r0) / (r1 - r0)
            return float(w0 + t * (w1 - w0))
    return float(ordered[-1][1])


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
    for idx, pair in enumerate(points):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"{name}[{idx}] must be a 2-element [rad, opening_m] pair, got {pair!r}")
        rad = _finite_float(pair[0], f"{name}[{idx}][0]")
        opening = _finite_float(pair[1], f"{name}[{idx}][1]")
        if opening < 0.0 or opening > MAX_JAW_OPENING_M:
            raise ValueError(f"{name}[{idx}] opening {opening} m must be in [0.0, {MAX_JAW_OPENING_M}]")
        parsed.append([rad, opening])

    dj0 = parsed[1][0] - parsed[0][0]
    dw0 = parsed[1][1] - parsed[0][1]
    if abs(dj0) < 1e-6 or abs(dw0) < 1e-6:
        raise ValueError(f"{name} points must be strictly monotonic")
    for idx in range(1, len(parsed)):
        dj = parsed[idx][0] - parsed[idx - 1][0]
        dw = parsed[idx][1] - parsed[idx - 1][1]
        if abs(dj) < 1e-6 or abs(dw) < 1e-6:
            raise ValueError(f"{name} points must be strictly monotonic")
        if (dj > 0.0) != (dj0 > 0.0) or (dw > 0.0) != (dw0 > 0.0):
            raise ValueError(f"{name} points must be strictly monotonic")

    if closed_rad is not None and open_rad is not None:
        c_rad = _finite_float(closed_rad, "closed_rad")
        o_rad = _finite_float(open_rad, "open_rad")
        if abs(o_rad - c_rad) < 1e-6:
            raise ValueError("closed_rad and open_rad must be distinct")
        # Opening must increase in the closed_rad -> open_rad direction.
        if (dw0 / dj0) * (o_rad - c_rad) <= 0.0:
            raise ValueError(
                f"{name} is inverted relative to closed_rad={c_rad} -> open_rad={o_rad} (must widen toward open_rad)"
            )
        rads = [p[0] for p in parsed]
        jo_min = min(rads)
        jo_max = max(rads)
        pol_min = min(c_rad, o_rad)
        pol_max = max(c_rad, o_rad)
        if jo_min > pol_min + 1e-3 or jo_max < pol_max - 1e-3:
            raise ValueError(
                f"{name} angular span [{jo_min:.4f}, {jo_max:.4f}] does not cover "
                f"policy span [{pol_min:.4f}, {pol_max:.4f}]"
            )
        if max_grasp_width_m is not None:
            max_w = _finite_float(max_grasp_width_m, "max_grasp_width_m")
            if max_w > 0.0:
                w_open = _interp_jaw_opening(parsed, o_rad)
                if w_open + 1e-6 < max_w:
                    raise ValueError(
                        f"{name} reachable open width {w_open:.4f} m at open_rad={o_rad:.4f} "
                        f"is below max_grasp_width_m={max_w:.4f} m"
                    )
    elif max_grasp_width_m is not None:
        max_w = _finite_float(max_grasp_width_m, "max_grasp_width_m")
        if max_w > 0.0:
            max_opening = max(p[1] for p in parsed)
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

    if "extra_check_points_end_m" in armd and armd["extra_check_points_end_m"] is not None:
        pts = armd["extra_check_points_end_m"]
        if not isinstance(pts, (list, tuple)):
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
        if grasp_h is not None and grasp_h < 0.0:
            raise ValueError("armd.grasp.grasp_height_m must be >= 0")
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
        if eff_closed is None:
            eff_closed = closed_rad
        if eff_open is None:
            eff_open = open_rad

        holding_gap = _opt_finite_float(gp.get("holding_gap_rad"), "armd.gripper_policy.holding_gap_rad")
        if holding_gap is not None and holding_gap < 0.0:
            raise ValueError("armd.gripper_policy.holding_gap_rad must be >= 0")

        holding_torque = _opt_finite_float(gp.get("holding_torque_nm"), "armd.gripper_policy.holding_torque_nm")
        if holding_torque is not None and holding_torque < 0.0:
            raise ValueError("armd.gripper_policy.holding_torque_nm must be >= 0")

        squeeze = _opt_finite_float(gp.get("squeeze_rad"), "armd.gripper_policy.squeeze_rad")
        if squeeze is not None and not (0.0 <= squeeze <= 0.5):
            raise ValueError("armd.gripper_policy.squeeze_rad must be in [0.0, 0.5]")

        contact_torque = _opt_finite_float(gp.get("contact_torque_nm"), "armd.gripper_policy.contact_torque_nm")
        if contact_torque is not None and contact_torque <= 0.0:
            raise ValueError("armd.gripper_policy.contact_torque_nm must be > 0")

        max_close_torque = _opt_finite_float(gp.get("max_close_torque_nm"), "armd.gripper_policy.max_close_torque_nm")
        if max_close_torque is not None and max_close_torque <= 0.0:
            raise ValueError("armd.gripper_policy.max_close_torque_nm must be > 0")

        if contact_torque is not None and max_close_torque is not None and contact_torque >= max_close_torque:
            raise ValueError("armd.gripper_policy.contact_torque_nm must be < max_close_torque_nm")

        if gp.get("jaw_opening_nominal") is not None:
            validate_jaw_opening_points(
                gp["jaw_opening_nominal"],
                closed_rad=eff_closed,
                open_rad=eff_open,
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
    merged: dict[str, Any] = dict(baseline) if baseline is not None else {}
    if not is_stock and resolved_gripper_policy is None and (
        armd_gp is None or armd_gp.get("jaw_opening_nominal") is None
    ):
        merged.pop("jaw_opening_nominal", None)
    for src in (resolved_gripper_policy, armd_gp):
        if src is None:
            continue
        for k, v in src.items():
            if v is not None or k not in merged:
                merged[k] = v
    return merged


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
    else:
        holding_mode = str(raw_holding_mode).strip().lower()
        if holding_mode not in VALID_HOLDING_MODES:
            raise ValueError(
                f"Invalid gripper_policy.holding_mode {raw_holding_mode!r}; expected one of {sorted(VALID_HOLDING_MODES)}"
            )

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
        "squeeze_urad": _to_micro_opt(merged.get("squeeze_rad"), "gripper_policy.squeeze_rad"),
    }


def validate_reserved_default_tool(raw: Mapping[str, Any], *, tool_xml: str | None = None) -> None:
    """Reject any custom composition, XML, site, offset, IO, assets, or armd overlay under ``id='default'``."""
    raw_kind = raw.get("kind")
    kind = "gripper" if raw_kind is None else str(raw_kind).strip().lower()
    if kind != "gripper":
        raise ValueError("Reserved tool id 'default' must have kind 'gripper'")

    raw_attach = raw.get("attach_body")
    if raw_attach is not None:
        ab = str(raw_attach).strip()
        if ab and ab != "end_link":
            raise ValueError("Reserved tool id 'default' cannot override attach_body")

    if tool_xml is not None and str(tool_xml).strip():
        raise ValueError("Reserved tool id 'default' cannot specify custom tool_xml")

    raw_xml = raw.get("tool_xml")
    if raw_xml is not None and (not isinstance(raw_xml, str) or raw_xml.strip()):
        raise ValueError("Reserved tool id 'default' cannot specify custom tool_xml")

    raw_tcp_site = raw.get("tcp_site")
    if raw_tcp_site is not None and (not isinstance(raw_tcp_site, str) or raw_tcp_site.strip() not in ("", "tcp")):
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
        val = raw.get(str_key)
        if val is not None and (not isinstance(val, str) or val.strip() != ""):
            raise ValueError(f"Reserved tool id 'default' cannot specify {str_key}")

    if raw.get("armd") is not None:
        raise ValueError("Reserved tool id 'default' cannot carry an 'armd' overlay block")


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

    robot = normalize_robot_id(robot_id)
    if not robot:
        raise ValueError("robot_id must be a non-empty string")

    tool_id = str(raw.get("id") or "default").strip() or "default"
    raw_kind = raw.get("kind")
    kind = "gripper" if raw_kind is None else str(raw_kind).strip().lower()
    if kind not in VALID_TOOL_KINDS:
        raise ValueError(f"Invalid tool kind {kind!r}; expected one of {sorted(VALID_TOOL_KINDS)}")

    raw_attach = raw.get("attach_body")
    attach_body = str(raw_attach).strip() if raw_attach is not None else None
    if attach_body and attach_body != "end_link":
        raise ValueError(f"Unsupported attach_body {attach_body!r}; only 'end_link' is supported")

    is_stock = tool_id == "default"
    is_gripper = kind == "gripper"

    if is_stock:
        validate_reserved_default_tool(raw, tool_xml=tool_xml)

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
                json.dump(raw, tmp, ensure_ascii=False)
                tmp_path = tmp.name
            json_arg = tmp_path

        cmd = [str(armd_bin), "--tool-info", json_arg]
        if robot_id is not None and str(robot_id).strip():
            norm_robot = normalize_robot_id(str(robot_id))
            cmd.extend(["--robot", norm_robot or str(robot_id).strip()])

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
    if isinstance(raw, Mapping):
        tool_id = str(raw.get("id") or "default").strip() or "default"
        if tool_id == "default":
            raise ValueError("Reserved tool id 'default' cannot specify custom tool_xml")


def canonical_tool_config_json(
    manifest: Mapping[str, Any] | Any,
    robot_id: str,
    resolved_gripper_policy: Mapping[str, Any] | None = None,
    *,
    tool_xml: str | None = None,
) -> str:
    """Serialize canonical tool config payload as compact sorted-key UTF-8 JSON.

    Prefers Rust ``armd --tool-info`` as the single source of truth when available and
    ``resolved_gripper_policy`` is not overridden; falls back to pure-Python serialization
    when ``armd`` is unavailable.
    """
    _reject_default_custom_tool_xml(manifest, tool_xml)
    if resolved_gripper_policy is None and _find_armd_bin() is not None:
        return str(resolve_tool_config_via_armd(manifest, robot_id)["canonical_json"])
    payload = canonical_tool_config_payload(
        manifest,
        robot_id,
        resolved_gripper_policy,
        tool_xml=tool_xml,
    )
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_tool_config_digest(
    manifest: Mapping[str, Any] | Any,
    robot_id: str,
    resolved_gripper_policy: Mapping[str, Any] | None = None,
    *,
    tool_xml: str | None = None,
) -> str:
    """Compute ``v1:<sha256>`` canonical tool config digest via ``armd --tool-info`` or Python fallback."""
    _reject_default_custom_tool_xml(manifest, tool_xml)
    if resolved_gripper_policy is None and _find_armd_bin() is not None:
        return str(resolve_tool_config_via_armd(manifest, robot_id)["config_digest"])
    canonical_json = canonical_tool_config_json(
        manifest,
        robot_id,
        resolved_gripper_policy,
        tool_xml=tool_xml,
    )
    digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return f"v1:{digest}"
