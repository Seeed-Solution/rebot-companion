"""Static Bundle Exporter for reBot Cyclops Playground.

Generates self-contained static playground bundles conforming to `rebot-playground-bundle/v1`
with pre-composed MJCF XML using armd's Rust composer (`armd.wasm` via Node or shared fallback),
embedded manifests, and zero hardcoded `/assets/wasm/` or `/api/v1/` URLs.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from ..tool_digest import validate_reserved_default_tool
from .spec import (
    SceneManifest,
    ToolManifest,
    pack_lock,
    resolve_builtin_path,
    resolve_effective_tcp_offset,
    validate_scene_dir,
    validate_tool_dir,
)

# armd checkout (rebot-armd) used to find armd.wasm and the base MuJoCo scenes; unset = none.
ARMD_DIR_ENV = "REBOT_ARMD_DIR"
ARMD_WASM_CANDIDATES = (
    "target/wasm32-unknown-unknown/release/armd.wasm",
    "dist/armd.wasm",
    "target/wasm32-unknown-unknown/debug/armd.wasm",
)
BASE_XML_SUBDIR = "sim/mujoco/models"


def _armd_dir() -> Path | None:
    raw = os.environ.get(ARMD_DIR_ENV)
    return Path(raw).expanduser() if raw else None

NODE_WASM_RUNNER = r"""
const fs = require('fs');
const wasmPath = process.argv[1];

let inputData = '';
process.stdin.setEncoding('utf-8');
process.stdin.on('data', chunk => { inputData += chunk; });
process.stdin.on('end', () => {
  try {
    const wasmBytes = fs.readFileSync(wasmPath);
    const wasmModule = new WebAssembly.Module(wasmBytes);
    const instance = new WebAssembly.Instance(wasmModule, {
      env: {
        abort: () => {},
      }
    });
    const { armd_alloc, armd_call_json, armd_free_result, armd_dealloc, memory } = instance.exports;
    if (!armd_call_json || !armd_alloc || !memory) {
      throw new Error('armd.wasm missing required exports (armd_call_json, armd_alloc, memory)');
    }

    const reqBuf = Buffer.from(inputData, 'utf-8');
    const reqLen = reqBuf.length;
    const reqPtr = armd_alloc(reqLen);
    const memView = new Uint8Array(memory.buffer);
    memView.set(reqBuf, reqPtr);

    const packed = armd_call_json(reqPtr, reqLen);
    const resPtr = Number(BigInt(packed) >> 32n);
    const resLen = Number(BigInt(packed) & 0xFFFFFFFFn);

    const resBytes = Buffer.from(memory.buffer, resPtr, resLen);
    const resText = resBytes.toString('utf-8');

    if (armd_free_result) {
      armd_free_result(resPtr, resLen);
    }
    if (armd_dealloc) {
      armd_dealloc(reqPtr, reqLen);
    }

    process.stdout.write(resText);
  } catch (err) {
    process.stderr.write(String(err && err.stack ? err.stack : err));
    process.exit(1);
  }
});
"""


def resolve_armd_wasm(explicit_path: str | Path | None = None) -> Path | None:
    """Find armd.wasm binary on disk or return None if not yet compiled."""
    if explicit_path is not None:
        p = Path(explicit_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified armd.wasm not found: {p}")

    env_path = os.environ.get("REBOT_ARMD_WASM")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file():
            return p

    armd_dir = _armd_dir()
    if armd_dir is None:
        return None
    for rel in ARMD_WASM_CANDIDATES:
        c = armd_dir / rel
        if c.is_file():
            return c
    return None


def _parse_mjcf_vec3(raw: str, attr: str) -> list[float]:
    parts = raw.split()
    if len(parts) != 3:
        raise ValueError(f"base MJCF <site name=\"tcp\"> {attr} must have 3 floats, got {raw!r}")
    vals = [float(p) for p in parts]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"base MJCF <site name=\"tcp\"> {attr} contains non-finite float: {raw!r}")
    return vals


def _parse_mjcf_compiler(root: ET.Element) -> tuple[str, str]:
    angle = "degree"
    eulerseq = "xyz"
    for comp in root.findall("compiler"):
        if "angle" in comp.attrib:
            angle = comp.attrib["angle"].strip().lower()
        if "eulerseq" in comp.attrib:
            eulerseq = comp.attrib["eulerseq"].strip()
    if angle not in ("degree", "radian"):
        raise ValueError(f"Unsupported MuJoCo <compiler angle={angle!r}>")
    if len(eulerseq) != 3 or not all(c in "xyzXYZ" for c in eulerseq):
        raise ValueError(f"Unsupported MuJoCo <compiler eulerseq={eulerseq!r}>")
    return angle, eulerseq


def _axis_mat3(axis: str, theta: float) -> list[list[float]]:
    c, s = math.cos(theta), math.sin(theta)
    ax = axis.lower()
    if ax == "x":
        return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
    if ax == "y":
        return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _mat3_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _collect_default_site_chains(root: ET.Element) -> dict[str, list[ET.Element]]:
    chains: dict[str, list[ET.Element]] = {}

    def _walk(elem: ET.Element, inherited: list[ET.Element]) -> None:
        cls_name = elem.get("class")
        site_defaults = elem.findall("site")
        if not cls_name or cls_name == "main":
            main_chain = chains.get("main", []) + site_defaults
            chains["main"] = main_chain
            cur_chain = main_chain
        else:
            cur_chain = (chains[cls_name] + site_defaults) if cls_name in chains else (inherited + site_defaults)
            chains[cls_name] = cur_chain
        for sub in elem.findall("default"):
            _walk(sub, cur_chain)

    for top in root.findall("default"):
        _walk(top, [])
    return chains


def _resolve_site_effective_attribs(
    site_elem: ET.Element,
    *,
    root: ET.Element,
    parent_map: dict[ET.Element, ET.Element],
) -> dict[str, str]:
    chains = _collect_default_site_chains(root)
    cls_name = site_elem.get("class")
    if cls_name is None:
        cur: ET.Element | None = parent_map.get(site_elem)
        while cur is not None:
            childcls = cur.get("childclass")
            if childcls:
                cls_name = childcls
                break
            cur = parent_map.get(cur)

    merged: dict[str, str] = {}
    if cls_name is not None:
        if cls_name not in chains:
            if cls_name == "main":
                return dict(site_elem.attrib)
            raise ValueError(
                f"base MJCF <site name=\"tcp\"> references unknown <default class={cls_name!r}>"
            )
        for def_site in chains[cls_name]:
            for k, v in def_site.attrib.items():
                if k in ("quat", "euler", "axisangle", "xyaxes", "zaxis"):
                    for orient_k in ("quat", "euler", "axisangle", "xyaxes", "zaxis"):
                        merged.pop(orient_k, None)
                merged[k] = v
    elif "main" in chains:
        for def_site in chains["main"]:
            for k, v in def_site.attrib.items():
                if k in ("quat", "euler", "axisangle", "xyaxes", "zaxis"):
                    for orient_k in ("quat", "euler", "axisangle", "xyaxes", "zaxis"):
                        merged.pop(orient_k, None)
                merged[k] = v

    for k, v in site_elem.attrib.items():
        if k in ("quat", "euler", "axisangle", "xyaxes", "zaxis"):
            for orient_k in ("quat", "euler", "axisangle", "xyaxes", "zaxis"):
                merged.pop(orient_k, None)
        merged[k] = v
    return merged


def _parse_mjcf_site_rotation_attrs(attrs: dict[str, str], *, root: ET.Element | None = None) -> list[list[float]]:
    q_raw = attrs.get("quat")
    if q_raw is not None:
        parts = q_raw.split()
        if len(parts) != 4:
            raise ValueError("base MJCF <site name=\"tcp\"> quat must have 4 finite numbers")
        vals = [float(p) for p in parts]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("base MJCF <site name=\"tcp\"> quat must have 4 finite numbers")
        norm = math.sqrt(vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2] + vals[3] * vals[3])
        if norm <= 1e-12:
            raise ValueError("base MJCF <site name=\"tcp\"> quat has zero norm")
        w, x, y, z = vals[0] / norm, vals[1] / norm, vals[2] / norm, vals[3] / norm
        return [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    e_raw = attrs.get("euler")
    if e_raw is not None:
        angles = _parse_mjcf_vec3(e_raw, "euler")
        angle_unit, eulerseq = _parse_mjcf_compiler(root) if root is not None else ("degree", "xyz")
        if angle_unit == "degree":
            angles = [math.radians(a) for a in angles]
        r_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        for ax, ang in zip(eulerseq, angles):
            rot = _axis_mat3(ax, ang)
            if ax.islower():
                r_mat = _mat3_mul(r_mat, rot)
            else:
                r_mat = _mat3_mul(rot, r_mat)
        return r_mat
    for unsupported in ("axisangle", "xyaxes", "zaxis"):
        if attrs.get(unsupported) is not None:
            raise ValueError(
                f"base MJCF <site name=\"tcp\"> uses unsupported orientation attribute {unsupported!r}"
            )
    return [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]


def _mat3_to_quat_wxyz(r: list[list[float]]) -> list[float]:
    s0 = r[0][0] + r[1][1] + r[2][2]
    if s0 > 0.0:
        s = math.sqrt(s0 + 1.0) * 2.0
        q = [s / 4.0, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s]
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0
        q = [(r[2][1] - r[1][2]) / s, s / 4.0, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s]
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0
        q = [(r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, s / 4.0, (r[1][2] + r[2][1]) / s]
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0
        q = [(r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, s / 4.0]
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if q[0] < 0.0:
        n = -n
    return [c / n for c in q]


def _resolve_attach_body_name(
    root: ET.Element,
    requested: str,
    parent_map: dict[ET.Element, ET.Element],
) -> str:
    req = (requested or "").strip()
    if not req or req == "end_link":
        for site in root.iter("site"):
            if site.get("name") != "tcp":
                continue
            anc = parent_map.get(site)
            while anc is not None:
                if anc.tag == "frame":
                    raise ValueError(
                        'base MJCF <site name="tcp"> inside <frame> is unsupported; place it directly under attach_body'
                    )
                anc = parent_map.get(anc)
            cur = parent_map.get(site)
            while cur is not None and cur.tag != "body":
                cur = parent_map.get(cur)
            if cur is None:
                raise ValueError(
                    'base MJCF <site name="tcp"> has no host <body>; place it directly under an attach <body>'
                )
            bname = (cur.get("name") or "").strip()
            if not bname:
                raise ValueError(
                    'base MJCF <site name="tcp"> is directly inside an unnamed <body>; give its host <body> a non-empty name'
                )
            return bname
        if any(elem.get("name") == "end_link" for elem in root.iter("body")):
            return "end_link"
    else:
        if any(elem.get("name") == req for elem in root.iter("body")):
            return req
    label = req or "end_link"
    raise ValueError(f"Base MJCF is missing <body name={label!r}>")


def compose_mjcf_fallback(
    base_xml: str,
    scene_world_xml: str | None = None,
    tool_manifest: dict[str, Any] | ToolManifest | None = None,
    tool_xml: str | None = None,
    tool_preset: str | None = None,
) -> str:
    """Pure-Python fallback composition strictly matching armd Rust mjcf_compose."""
    root = ET.fromstring(base_xml)

    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    # Validate tool manifest before composition (including direct ToolManifest instances)
    parsed_tm: ToolManifest | None = None
    eff_tcp: list[float] | None = None
    if tool_manifest is not None:
        raw_tm = tool_manifest.to_dict() if isinstance(tool_manifest, ToolManifest) else tool_manifest
        parsed_tm = ToolManifest.from_dict(raw_tm)
        tm: dict[str, Any] | None = parsed_tm.to_dict()
        tool_id = parsed_tm.id
        if tool_id == "default":
            validate_reserved_default_tool(tm, tool_xml=tool_xml)
        else:
            eff_tcp = resolve_effective_tcp_offset(parsed_tm, tool_xml=tool_xml)
    else:
        tm = None
        tool_id = tool_preset or "default"
        if tool_id == "default":
            if tool_xml and tool_xml.strip():
                raise ValueError("Reserved tool id 'default' cannot specify custom tool_xml")
        else:
            raise ValueError(f"non-stock tool '{tool_id}' requires tool_manifest with explicit tcp_offset: [x, y, z]")

    has_tool_xml = bool(tool_xml and tool_xml.strip())
    raw_attach_body = parsed_tm.attach_body if parsed_tm is not None else "end_link"
    base_parent_map = {child: parent for parent in root.iter() for child in parent}

    # Locate attach_body on the original base robot tree BEFORE merging scene bodies
    if tool_id != "default":
        attach_body_name = _resolve_attach_body_name(root, raw_attach_body, base_parent_map)
        attach_node = next(
            (elem for elem in root.iter("body") if elem.get("name") == attach_body_name),
            None,
        )
        if attach_node is None:
            raise ValueError(
                f"Base MJCF is missing <body name={attach_body_name!r}> required for tool '{tool_id}'"
            )
    else:
        attach_body_name = raw_attach_body
        attach_node = None

    # Validate base <site name="tcp"> placement/attributes BEFORE any replace_bodies deletions
    if tool_id != "default":
        for site_elem in root.iter("site"):
            if site_elem.get("name") != "tcp":
                continue
            anc = base_parent_map.get(site_elem)
            while anc is not None:
                if anc.tag == "frame":
                    raise ValueError(
                        "base MJCF <site name=\"tcp\"> inside <frame> is unsupported; place it directly under attach_body"
                    )
                anc = base_parent_map.get(anc)
            site_attrs = _resolve_site_effective_attribs(site_elem, root=root, parent_map=base_parent_map)
            if "fromto" in site_attrs:
                raise ValueError("base MJCF <site name=\"tcp\"> uses unsupported 'fromto' attribute")

    # 1. Remove cube if scene is active and merge scene worldbody/asset
    if scene_world_xml and scene_world_xml.strip():
        for body in list(worldbody.findall("body")):
            if body.get("name") == "cube":
                worldbody.remove(body)
        scene_root = ET.fromstring(scene_world_xml)
        scene_wb = scene_root.find("worldbody") if scene_root.tag != "worldbody" else scene_root
        if scene_wb is not None:
            for child in list(scene_wb):
                worldbody.append(child)
        scene_asset = scene_root.find("asset")
        if scene_asset is not None:
            base_asset = root.find("asset")
            if base_asset is None:
                base_asset = ET.SubElement(root, "asset")
            for child in list(scene_asset):
                base_asset.append(child)

    # 2. Tool composition
    if tool_id != "default" and has_tool_xml:
        assert tool_xml is not None
        assert attach_node is not None
        tool_root = ET.fromstring(tool_xml)

        # Elements to replace
        replace_bodies = set((tm or {}).get("replace_bodies", ["finger_left", "finger_right"]))
        replace_geoms = set((tm or {}).get("replace_geoms", ["palm", "motor_housing"]))
        replace_equalities = set((tm or {}).get("replace_equalities", ["jaw_coupling"]))
        replace_actuators = set((tm or {}).get("replace_actuators", ["m7"]))

        # Reject replace_bodies containing attach_body itself or any of its ancestor bodies
        parent_map = {child: parent for parent in root.iter() for child in parent}
        attach_lineage_names: set[str] = set()
        cur: ET.Element | None = attach_node
        while cur is not None:
            if cur.tag == "body" and cur.get("name"):
                attach_lineage_names.add(cur.get("name") or "")
            cur = parent_map.get(cur)
        conflicting_bodies = sorted(replace_bodies & attach_lineage_names)
        if conflicting_bodies:
            raise ValueError(
                f"replace_bodies {conflicting_bodies!r} cannot delete attach_body {attach_body_name!r} or its ancestors"
            )

        # Remove replaced elements from base
        for elem in list(root.iter()):
            for child in list(elem):
                if child.tag == "body" and child.get("name") in replace_bodies:
                    elem.remove(child)
                elif child.tag == "geom" and child.get("name") in replace_geoms:
                    elem.remove(child)
                elif elem.tag == "equality" and child.get("name") in replace_equalities:
                    elem.remove(child)
                elif elem.tag == "actuator" and child.get("name") in replace_actuators:
                    elem.remove(child)

        # Inject tool elements (strip <site name="tcp"> and any declared custom tcp_site from tool XML)
        strip_site_names = {"tcp"}
        if parsed_tm is not None and parsed_tm.tcp_site:
            strip_site_names.add(parsed_tm.tcp_site)
        tool_wb = tool_root.find("worldbody") if tool_root.tag != "worldbody" else tool_root
        if tool_wb is not None:
            for parent in list(tool_wb.iter()):
                for site_elem in list(parent.findall("site")):
                    if site_elem.get("name") in strip_site_names:
                        parent.remove(site_elem)
            tool_children = list(tool_wb)
            if tool_children:
                mount_parent: ET.Element = attach_node
                base_tcp_site = next((s for s in attach_node.findall("site") if s.get("name") == "tcp"), None)
                if base_tcp_site is not None:
                    cur_pmap = {child: parent for parent in root.iter() for child in parent}
                    site_attrs = _resolve_site_effective_attribs(base_tcp_site, root=root, parent_map=cur_pmap)
                    if "fromto" in site_attrs:
                        raise ValueError('base MJCF <site name="tcp"> uses unsupported \'fromto\' attribute')
                    raw_base_pos = site_attrs.get("pos")
                    base_pos = _parse_mjcf_vec3(raw_base_pos, "pos") if raw_base_pos is not None else [0.0, 0.0, 0.0]
                    r_site = _parse_mjcf_site_rotation_attrs(site_attrs, root=root)
                    has_pos = any(abs(v) > 1e-12 for v in base_pos)
                    has_rot = any(
                        abs(r_site[r][c] - (1.0 if r == c else 0.0)) > 1e-9 for r in range(3) for c in range(3)
                    )
                    if has_pos or has_rot:
                        q = _mat3_to_quat_wxyz(r_site)
                        fmt = lambda v: 0.0 if v == 0.0 else v
                        existing_body_names = {
                            b.get("name") for b in root.iter("body") if b.get("name")
                        } | {
                            b.get("name") for b in tool_wb.iter("body") if b.get("name")
                        }
                        mount_name = "__tool_mount_frame"
                        if mount_name in existing_body_names:
                            idx = 1
                            while f"__tool_mount_frame_{idx}" in existing_body_names:
                                idx += 1
                            mount_name = f"__tool_mount_frame_{idx}"
                        mount_parent = ET.SubElement(
                            attach_node,
                            "body",
                            {
                                "name": mount_name,
                                "pos": f"{fmt(base_pos[0])} {fmt(base_pos[1])} {fmt(base_pos[2])}",
                                "quat": f"{fmt(q[0])} {fmt(q[1])} {fmt(q[2])} {fmt(q[3])}",
                            },
                        )
                for child in tool_children:
                    mount_parent.append(child)

        tool_act = tool_root.find("actuator")
        if tool_act is not None:
            base_act = root.find("actuator")
            if base_act is None:
                base_act = ET.SubElement(root, "actuator")
            for child in list(tool_act):
                base_act.append(child)

        tool_eq = tool_root.find("equality")
        if tool_eq is not None:
            base_eq = root.find("equality")
            if base_eq is None:
                base_eq = ET.SubElement(root, "equality")
            for child in list(tool_eq):
                base_eq.append(child)

        tool_asset = tool_root.find("asset")
        if tool_asset is not None:
            base_asset = root.find("asset")
            if base_asset is None:
                base_asset = ET.SubElement(root, "asset")
            for child in list(tool_asset):
                base_asset.append(child)

    # Ensure single <site name="tcp"> directly under attach_body and accumulate p_base + R_site * eff_tcp
    if tool_id != "default":
        assert attach_node is not None
        parent_map = {child: parent for parent in root.iter() for child in parent}
        for site_elem in root.iter("site"):
            if site_elem.get("name") != "tcp":
                continue
            anc = parent_map.get(site_elem)
            while anc is not None:
                if anc.tag == "frame":
                    raise ValueError(
                        "base MJCF <site name=\"tcp\"> inside <frame> is unsupported; place it directly under attach_body"
                    )
                anc = parent_map.get(anc)

        for parent in list(root.iter()):
            if parent is attach_node:
                continue
            for site_elem in list(parent.findall("site")):
                if site_elem.get("name") == "tcp":
                    parent.remove(site_elem)

        direct_tcp = [s for s in attach_node.findall("site") if s.get("name") == "tcp"]
        for extra_site in direct_tcp[1:]:
            attach_node.remove(extra_site)

        if eff_tcp is not None:
            if direct_tcp:
                site_elem = direct_tcp[0]
                site_attrs = _resolve_site_effective_attribs(site_elem, root=root, parent_map=parent_map)
                if "fromto" in site_attrs:
                    raise ValueError("base MJCF <site name=\"tcp\"> uses unsupported 'fromto' attribute")
                raw_base_pos = site_attrs.get("pos")
                base_pos = _parse_mjcf_vec3(raw_base_pos, "pos") if raw_base_pos is not None else [0.0, 0.0, 0.0]
                if any(c != 0.0 for c in eff_tcp):
                    r_site = _parse_mjcf_site_rotation_attrs(site_attrs, root=root)
                    composed = [
                        base_pos[i] + r_site[i][0] * eff_tcp[0] + r_site[i][1] * eff_tcp[1] + r_site[i][2] * eff_tcp[2]
                        for i in range(3)
                    ]
                else:
                    composed = list(base_pos)
                composed = [0.0 if v == 0.0 else v for v in composed]
                site_elem.set("pos", f"{composed[0]} {composed[1]} {composed[2]}")
            elif has_tool_xml:
                pos_vals = [0.0 if v == 0.0 else v for v in eff_tcp]
                new_site = ET.SubElement(
                    attach_node, "site", {"name": "tcp", "pos": f"{pos_vals[0]} {pos_vals[1]} {pos_vals[2]}"}
                )
                parent_map[new_site] = attach_node
                new_site_attrs = _resolve_site_effective_attribs(new_site, root=root, parent_map=parent_map)
                if "fromto" in new_site_attrs:
                    raise ValueError("base MJCF <site name=\"tcp\"> inherits unsupported 'fromto' attribute")
            else:
                raise ValueError(
                    f"Base MJCF is missing <site name=\"tcp\"> under <body name={attach_body_name!r}> "
                    f"required to apply tcp_offset for tool '{tool_id}'"
                )

    return ET.tostring(root, encoding="utf-8").decode("utf-8")


def compose_mjcf_via_wasm(
    wasm_path: str | Path | None = None,
    base_xml: str | None = None,
    scene_world_xml: str | None = None,
    tool_manifest: dict[str, Any] | ToolManifest | None = None,
    tool_xml: str | None = None,
    tool_preset: str | None = None,
    allow_fallback: bool = False,
) -> str:
    """Compose complete MJCF model XML using armd.wasm via Node.js (or fallback)."""
    resolved_wasm = resolve_armd_wasm(wasm_path)

    if resolved_wasm is None:
        if allow_fallback and base_xml:
            return compose_mjcf_fallback(
                base_xml=base_xml,
                scene_world_xml=scene_world_xml,
                tool_manifest=tool_manifest,
                tool_xml=tool_xml,
                tool_preset=tool_preset,
            )
        where = wasm_path or f"${ARMD_DIR_ENV} ({os.environ.get(ARMD_DIR_ENV) or 'unset'})"
        raise FileNotFoundError(f"armd.wasm not found at {where}")

    node_bin = shutil.which("node")
    if not node_bin:
        if allow_fallback and base_xml:
            return compose_mjcf_fallback(
                base_xml=base_xml,
                scene_world_xml=scene_world_xml,
                tool_manifest=tool_manifest,
                tool_xml=tool_xml,
                tool_preset=tool_preset,
            )
        raise RuntimeError("Node.js ('node') executable not found in PATH")

    tm = tool_manifest.to_dict() if isinstance(tool_manifest, ToolManifest) else tool_manifest
    eff_tool_id = (tm or {}).get("id") or tool_preset or "default"
    if eff_tool_id == "default":
        if tm is not None:
            validate_reserved_default_tool(tm, tool_xml=tool_xml)
        elif tool_xml and tool_xml.strip():
            raise ValueError("Reserved tool id 'default' cannot specify custom tool_xml")
    req: dict[str, Any] = {
        "op": "compose_mjcf",
        "base_xml": base_xml,
        "scene_world_xml": scene_world_xml,
        "tool_manifest": tm,
        "tool_xml": tool_xml,
        "tool_preset": tool_preset,
    }

    proc = subprocess.run(
        [node_bin, "-e", NODE_WASM_RUNNER, str(resolved_wasm)],
        input=json.dumps(req, ensure_ascii=False),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or f"Node exited with code {proc.returncode}"
        raise RuntimeError(f"armd.wasm compose_mjcf invocation failed: {err}")

    try:
        reply = json.loads(proc.stdout)
    except Exception as exc:
        raise RuntimeError(f"armd.wasm returned non-JSON output: {proc.stdout!r}") from exc

    if not reply.get("ok"):
        code = reply.get("code", "ERROR")
        msg = reply.get("message", "MJCF composition failed")
        raise RuntimeError(f"armd compose_mjcf error [{code}]: {msg}")

    return str(reply["xml"])


def _read_pack_snapshot(
    pack_ref: str,
    *,
    kind: str,
) -> tuple[SceneManifest, str] | tuple[ToolManifest, str | None] | None:
    """Resolve and read a local or built-in pack under ``pack_lock`` before checking manifest existence."""
    manifest_name = "scene.json" if kind == "scene" else "tool.json"
    validate_fn = validate_scene_dir if kind == "scene" else validate_tool_dir
    p = Path(pack_ref).expanduser()
    if p.is_dir():
        with pack_lock(p, exclusive=False):
            if (p / manifest_name).is_file():
                manifest = validate_fn(p)
                if kind == "scene":
                    assert isinstance(manifest, SceneManifest)
                    world_xml = (
                        (manifest.source_dir / manifest.world_xml).read_text(encoding="utf-8")
                        if manifest.source_dir
                        else ""
                    )
                    return manifest, world_xml
                assert isinstance(manifest, ToolManifest)
                tool_xml = (
                    (manifest.source_dir / manifest.tool_xml).read_text(encoding="utf-8")
                    if manifest.source_dir and manifest.tool_xml
                    else None
                )
                return manifest, tool_xml
    builtin_dir = resolve_builtin_path(kind, pack_ref)
    if builtin_dir is None:
        return None
    with pack_lock(builtin_dir, exclusive=False):
        if not (builtin_dir / manifest_name).is_file():
            return None
        manifest = validate_fn(builtin_dir)
        if kind == "scene":
            assert isinstance(manifest, SceneManifest)
            world_xml = (
                (manifest.source_dir / manifest.world_xml).read_text(encoding="utf-8")
                if manifest.source_dir
                else ""
            )
            return manifest, world_xml
        assert isinstance(manifest, ToolManifest)
        tool_xml = (
            (manifest.source_dir / manifest.tool_xml).read_text(encoding="utf-8")
            if manifest.source_dir and manifest.tool_xml
            else None
        )
        return manifest, tool_xml


def export_static_bundle(
    out_dir: str | Path,
    *,
    scene_id: str | None = None,
    tool_id: str | None = None,
    policy_dir: str | Path | None = None,
    robot: str = "b601dm",
    wasm_path: str | Path | None = None,
    base_xml: str | None = None,
    overwrite: bool = True,
    allow_fallback: bool = True,
) -> Path:
    """Export a self-contained static playground bundle conforming to rebot-playground-bundle/v1."""
    dest = Path(out_dir).resolve()
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Output directory {dest} already exists and overwrite is False")
    dest.mkdir(parents=True, exist_ok=True)

    # 1. Resolve scene manifest & world XML
    scene_manifest: SceneManifest | None = None
    scene_world_xml: str | None = None
    eff_scene_id = scene_id or "default"

    if eff_scene_id not in ("default", "none"):
        scene_snap = _read_pack_snapshot(eff_scene_id, kind="scene")
        if scene_snap is None:
            raise FileNotFoundError(f"Scene pack not found: {eff_scene_id!r}")
        scene_manifest, scene_world_xml = scene_snap  # type: ignore[assignment]
        assert scene_manifest is not None
        eff_scene_id = scene_manifest.id

    # 2. Resolve tool manifest & tool XML
    eff_tool_id = tool_id or (scene_manifest.default_tool if scene_manifest else "default")
    tool_manifest: ToolManifest | None = None
    tool_xml: str | None = None
    tool_preset: str | None = None

    if eff_tool_id not in ("default", "none"):
        tool_snap = _read_pack_snapshot(eff_tool_id, kind="tool")
        if tool_snap is not None:
            tool_manifest, tool_xml = tool_snap  # type: ignore[assignment]
            assert tool_manifest is not None
            eff_tool_id = tool_manifest.id
        else:
            tool_preset = eff_tool_id
    else:
        tool_preset = "default"

    # 3. Base robot XML
    base_xml_content = base_xml
    if base_xml_content is None:
        robot_model_file = "so_arm101_scene.xml" if robot == "so-arm101" else "rebot_b601dm_scene.xml"
        armd_dir = _armd_dir()
        candidate = armd_dir / BASE_XML_SUBDIR / robot_model_file if armd_dir is not None else None
        if candidate is not None and candidate.is_file():
            base_xml_content = candidate.read_text(encoding="utf-8")
        else:
            # Fallback bare minimal XML
            base_xml_content = (
                f'<mujoco model="{robot}"><worldbody><body name="end_link" pos="0 0 0.2"></body>'
                '<body name="cube" pos="0.25 0 0.02"><freejoint/><geom type="box" size="0.02 0.02 0.02"/></body>'
                "</worldbody></mujoco>"
            )

    if robot == "so-arm101":
        base_xml_content = base_xml_content.replace('meshdir="../../../assets/so101"', 'meshdir="so101"')

    # 4. Compose MJCF via armd.wasm (or fallback)
    mjcf_xml = compose_mjcf_via_wasm(
        wasm_path=wasm_path,
        base_xml=base_xml_content,
        scene_world_xml=scene_world_xml,
        tool_manifest=tool_manifest,
        tool_xml=tool_xml,
        tool_preset=tool_preset,
        allow_fallback=allow_fallback,
    )

    if robot == "so-arm101":
        mjcf_xml = mjcf_xml.replace('meshdir="../../../assets/so101"', 'meshdir="so101"')

    mesh_files: list[str] = sorted(set(re.findall(r'<mesh\s+[^>]*file="([^"]+)"', base_xml_content)))

    # 5. Build tool packs dictionary for runtime browser hot-swapping
    tool_packs: dict[str, Any] = {"default": {"tool_preset": "default"}}
    candidate_tools: set[str] = set()
    if scene_manifest and scene_manifest.recommended_tools:
        candidate_tools.update(scene_manifest.recommended_tools)
    if robot == "b601dm":
        candidate_tools.update(["wide_cup_gripper", "suction", "screwdriver", "soft_finray_gripper"])
    if eff_tool_id not in ("default", "none"):
        candidate_tools.add(eff_tool_id)

    candidate_tools.discard("default")
    candidate_tools.discard("none")

    for t_name in sorted(candidate_tools):
        if tool_manifest is not None and tool_xml is not None and t_name == eff_tool_id:
            tool_packs[t_name] = {
                "tool_manifest": tool_manifest.to_dict(),
                "tool_xml": tool_xml,
            }
            continue
        cand_snap = _read_pack_snapshot(t_name, kind="tool")
        if cand_snap is None:
            continue
        t_manifest, t_xml_text = cand_snap  # type: ignore[assignment]
        if t_xml_text is not None:
            tool_packs[t_name] = {
                "tool_manifest": t_manifest.to_dict(),
                "tool_xml": t_xml_text,
            }

    # 6. Handle optional policy
    policy_manifest_dict: dict[str, Any] | None = None
    model_onnx_rel: str | None = None
    if policy_dir is not None:
        from ..onnx_policy import validate_policy_dir

        pdir = Path(policy_dir).resolve()
        policy_m = validate_policy_dir(pdir)
        policy_manifest_dict = policy_m.to_dict()
        model_src = pdir / policy_m.model_file
        model_dest = dest / "model.onnx"
        shutil.copy2(model_src, model_dest)
        model_onnx_rel = "./model.onnx"
        policy_manifest_dict["model_onnx_rel"] = model_onnx_rel

    bundle_id = f"bundle_{eff_scene_id}_{eff_tool_id}_{robot}"
    bundle_data: dict[str, Any] = {
        "format": "rebot-playground-bundle/v1",
        "bundle_id": bundle_id,
        "robot": robot,
        "scene_id": eff_scene_id,
        "tool_id": eff_tool_id,
        "base_xml": base_xml_content,
        "scene_world_xml": scene_world_xml,
        "mjcf_xml": mjcf_xml,
        "tool_packs": tool_packs,
        "scene_manifest": scene_manifest.to_dict() if scene_manifest else None,
        "tool_manifest": tool_manifest.to_dict() if tool_manifest else None,
        "policy_manifest": policy_manifest_dict,
        "model_onnx_rel": model_onnx_rel,
    }
    if robot == "so-arm101":
        bundle_data["mesh_files"] = mesh_files

    bundle_json_str = json.dumps(bundle_data, indent=2, ensure_ascii=False)

    # Hard invariant: zero hardcoded URL paths
    if "/assets/wasm/" in bundle_json_str or "/api/v1/" in bundle_json_str:
        raise ValueError("Static bundle must not contain hardcoded /assets/wasm/ or /api/v1/ URLs")

    (dest / "bundle.json").write_text(bundle_json_str, encoding="utf-8")
    return dest
