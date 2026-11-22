"""Scene and custom end-effector manifest schema, discovery, validation, and scaffolding."""

from __future__ import annotations

import contextlib
import copy
import fcntl
import hashlib
import json
import os
import re
import stat
import tempfile
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..tool_digest import (
    MAX_TCP_OFFSET_NORM_M,
    VALID_TOOL_KINDS as _DIGEST_VALID_TOOL_KINDS,
    _TOOL_TOP_KEYS,
    _VALID_TOOL_ID_RE,
    _check_vec3,
    _finite_float,
    validate_armd_overlay,
    validate_reserved_default_tool,
    validate_tool_top_fields,
)

VALID_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
VALID_TOOL_KINDS = set(_DIGEST_VALID_TOOL_KINDS)


def builtin_root() -> Path:
    """Return directory containing built-in scene and tool packs."""
    return Path(__file__).resolve().parent / "builtin"


def _resolve_within(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    root_resolved = root.resolve()
    if p != root_resolved and root_resolved not in p.parents:
        raise ValueError(f"Path {rel!r} escapes pack directory {root}")
    return p


@dataclass
class AssetRef:
    """Remote/cached asset descriptor aligned with solution-assets."""

    id: str
    filename: str
    url: str = ""
    fallback_urls: list[str] = field(default_factory=list)
    sha256: str = ""
    size_bytes: int | None = None
    tier: int = 1
    required: bool = False
    target: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AssetRef:
        filename = str(raw.get("filename") or raw.get("target") or "").strip()
        asset_id = str(raw.get("id") or filename).strip()
        if not asset_id or not filename:
            raise ValueError("Asset entry requires non-empty 'id' and 'filename'")
        return cls(
            id=asset_id,
            filename=filename,
            url=str(raw.get("url") or "").strip(),
            fallback_urls=[str(u).strip() for u in raw.get("fallback_urls", []) if str(u).strip()],
            sha256=str(raw.get("sha256") or "").strip().lower(),
            size_bytes=int(raw["size_bytes"]) if raw.get("size_bytes") is not None else None,
            tier=int(raw.get("tier", 1)),
            required=bool(raw.get("required", False)),
            target=str(raw.get("target") or "").strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "filename": self.filename,
            "url": self.url,
            "fallback_urls": list(self.fallback_urls),
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "tier": self.tier,
            "required": self.required,
            "target": self.target,
        }


@dataclass
class SceneManifest:
    """Declarative specification for a simulation scene pack."""

    id: str
    name: str
    version: str = "1.0.0"
    description: str = ""
    world_xml: str = "world.xml"
    robots: list[str] = field(default_factory=lambda: ["b601dm"])
    default_tool: str = "default"
    recommended_tools: list[str] = field(default_factory=list)
    objects: list[dict[str, Any]] = field(default_factory=list)
    zones: dict[str, Any] = field(default_factory=dict)
    io: list[dict[str, Any]] = field(default_factory=list)
    task_stages: list[dict[str, Any]] = field(default_factory=list)
    poses: dict[str, Any] = field(default_factory=dict)
    keepout_boxes: list[dict[str, Any]] = field(default_factory=list)
    training: dict[str, Any] = field(default_factory=dict)
    camera_extrinsics: dict[str, Any] = field(default_factory=dict)
    assets: list[AssetRef] = field(default_factory=list)
    source_dir: Path | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any], source_dir: Path | None = None) -> SceneManifest:
        if not isinstance(raw, dict):
            raise ValueError("Scene manifest must be a JSON object")
        pack_id = str(raw.get("id") or "").strip()
        if not VALID_ID_RE.fullmatch(pack_id):
            raise ValueError(f"Invalid scene id {pack_id!r}; expected match for {VALID_ID_RE.pattern}")
        name = str(raw.get("name") or pack_id).strip()
        assets = [AssetRef.from_dict(item) for item in raw.get("assets", [])]
        return cls(
            id=pack_id,
            name=name,
            version=str(raw.get("version") or "1.0.0"),
            description=str(raw.get("description") or ""),
            world_xml=str(raw.get("world_xml") or "world.xml"),
            robots=[str(r) for r in raw.get("robots", ["b601dm"])],
            default_tool=str(raw.get("default_tool") or "default"),
            recommended_tools=[str(t) for t in raw.get("recommended_tools", [])],
            objects=[dict(o) for o in raw.get("objects", [])],
            zones=dict(raw.get("zones", {})),
            io=[dict(ch) for ch in raw.get("io", [])],
            task_stages=[dict(st) for st in raw.get("task_stages", [])],
            poses=dict(raw.get("poses", {})),
            keepout_boxes=[dict(b) for b in raw.get("keepout_boxes", [])],
            training=dict(raw.get("training", {})),
            camera_extrinsics=dict(raw.get("camera_extrinsics", {})),
            assets=assets,
            source_dir=source_dir,
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "world_xml": self.world_xml,
            "robots": list(self.robots),
            "default_tool": self.default_tool,
            "recommended_tools": list(self.recommended_tools),
            "objects": list(self.objects),
            "zones": dict(self.zones),
            "io": list(self.io),
            "task_stages": list(self.task_stages),
            "poses": dict(self.poses),
            "keepout_boxes": list(self.keepout_boxes),
            "training": dict(self.training),
            "assets": [a.to_dict() for a in self.assets],
        }
        if self.camera_extrinsics:
            data["camera_extrinsics"] = dict(self.camera_extrinsics)
        return data


@dataclass
class ToolManifest:
    """Declarative specification for a custom gripper or end-effector pack."""

    id: str
    name: str
    kind: str = "gripper"
    version: str = "1.0.0"
    description: str = ""
    tool_xml: str = "tool.xml"
    robots: list[str] = field(default_factory=list)
    attach_body: str = "end_link"
    replace_bodies: list[str] = field(default_factory=lambda: ["finger_left", "finger_right"])
    replace_geoms: list[str] = field(default_factory=lambda: ["palm", "motor_housing"])
    replace_equalities: list[str] = field(default_factory=lambda: ["jaw_coupling"])
    replace_actuators: list[str] = field(default_factory=lambda: ["m7"])
    driven_joint: str | None = None
    coupled_joint: str | None = None
    actuator: str | None = None
    motor_to_joint_scale: float = 1.0
    finger_geoms: list[str] = field(default_factory=list)
    tcp_site: str = "tcp"
    tcp_offset: list[float] | None = None
    suction_range_m: float | None = None
    io: list[dict[str, Any]] = field(default_factory=list)
    assets: list[AssetRef] = field(default_factory=list)
    armd: dict[str, Any] | None = None
    source_dir: Path | None = None
    _tcp_site_declared: bool = field(default=False, repr=False, compare=False)
    _tool_xml_declared: bool = field(default=False, repr=False, compare=False)
    _robots_declared: bool = field(default=False, repr=False, compare=False)

    @staticmethod
    def _infer_gripper_polarity(robots: list[str]) -> tuple[float | None, float | None]:
        norm = {str(r).strip().lower().replace("_", "-") for r in robots if str(r).strip()}
        if norm and norm <= {"b601dm", "rebot-b601dm", "rebot-dm"}:
            return 0.0, -5.7
        if norm and norm <= {"so-arm101", "so101", "so-arm100"}:
            return 0.0, 1.5
        return None, None

    @staticmethod
    def _infer_max_grasp_width(robots: list[str]) -> float | None:
        norm = {str(r).strip().lower().replace("_", "-") for r in robots if str(r).strip()}
        if norm and norm <= {"b601dm", "rebot-b601dm", "rebot-dm"}:
            return 0.075
        return None

    @classmethod
    def from_dict(cls, raw: dict[str, Any], source_dir: Path | None = None) -> ToolManifest:
        if not isinstance(raw, dict):
            raise ValueError("Tool manifest must be a JSON object")
        unknown_top = sorted(set(raw.keys()) - _TOOL_TOP_KEYS)
        if unknown_top:
            raise ValueError(f"Unknown key(s) in tool manifest: {', '.join(unknown_top)}")
        raw_id = raw.get("id")
        if not isinstance(raw_id, str) or raw_id in (".", "..") or not _VALID_TOOL_ID_RE.fullmatch(raw_id):
            raise ValueError(f"Invalid tool id {raw_id!r}; expected match for {_VALID_TOOL_ID_RE.pattern} (not '.' or '..')")
        pack_id = raw_id
        validate_tool_top_fields(raw, pack_id)

        if "kind" not in raw:
            kind = "gripper"
        else:
            raw_kind = raw["kind"]
            if not isinstance(raw_kind, str) or raw_kind not in VALID_TOOL_KINDS:
                raise ValueError(f"Invalid tool kind {raw_kind!r}; expected one of {sorted(VALID_TOOL_KINDS)}")
            kind = raw_kind

        if "attach_body" not in raw:
            attach_body = "end_link"
        else:
            raw_attach = raw["attach_body"]
            if raw_attach != "end_link":
                raise ValueError(f"Invalid attach_body {raw_attach!r}; only 'end_link' is supported")
            attach_body = "end_link"

        raw_tcp = raw.get("tcp_offset")
        if "tcp_offset" in raw and raw_tcp is not None:
            tcp_offset: list[float] | None = _check_vec3(raw_tcp, "tcp_offset", max_norm=MAX_TCP_OFFSET_NORM_M)
        else:
            tcp_offset = None

        robots_declared = "robots" in raw
        robots = list(raw.get("robots", []))
        raw_armd = raw.get("armd")
        if pack_id == "default":
            validate_reserved_default_tool(raw)
        armd: dict[str, Any] | None = None
        if raw_armd is not None:
            closed_rad, open_rad = cls._infer_gripper_polarity(robots)
            max_grasp_width_m = cls._infer_max_grasp_width(robots)
            armd = validate_armd_overlay(
                raw_armd,
                tcp_offset=tcp_offset,
                closed_rad=closed_rad,
                open_rad=open_rad,
                max_grasp_width_m=max_grasp_width_m,
                kind=kind,
                attach_body=attach_body,
            )
        assets = [AssetRef.from_dict(item) for item in raw.get("assets", [])]
        raw_tcp_site_val = raw.get("tcp_site")
        tcp_site_declared = isinstance(raw_tcp_site_val, str) and bool(raw_tcp_site_val.strip())
        raw_tool_xml_val = raw.get("tool_xml")
        tool_xml_declared = isinstance(raw_tool_xml_val, str) and bool(raw_tool_xml_val.strip())
        raw_scale = raw.get("motor_to_joint_scale")
        motor_to_joint_scale = _finite_float(raw_scale, "motor_to_joint_scale") if raw_scale is not None else 1.0
        raw_suction = raw.get("suction_range_m")
        suction_range_m = _finite_float(raw_suction, "suction_range_m") if raw_suction is not None else None
        default_replace_bodies = [] if pack_id == "default" else ["finger_left", "finger_right"]
        default_replace_geoms = [] if pack_id == "default" else ["palm", "motor_housing"]
        default_replace_equalities = [] if pack_id == "default" else ["jaw_coupling"]
        default_replace_actuators = [] if pack_id == "default" else ["m7"]
        default_tool_xml = "" if pack_id == "default" else "tool.xml"
        return cls(
            id=pack_id,
            name=(raw.get("name") or pack_id).strip(),
            kind=kind,
            version=raw.get("version") or "1.0.0",
            description=raw.get("description") or "",
            tool_xml=raw_tool_xml_val.strip() if tool_xml_declared else default_tool_xml,
            robots=robots,
            attach_body=attach_body,
            replace_bodies=list(raw.get("replace_bodies", default_replace_bodies)),
            replace_geoms=list(raw.get("replace_geoms", default_replace_geoms)),
            replace_equalities=list(raw.get("replace_equalities", default_replace_equalities)),
            replace_actuators=list(raw.get("replace_actuators", default_replace_actuators)),
            driven_joint=raw.get("driven_joint"),
            coupled_joint=raw.get("coupled_joint"),
            actuator=raw.get("actuator"),
            motor_to_joint_scale=motor_to_joint_scale,
            finger_geoms=list(raw.get("finger_geoms", [])),
            tcp_site=raw_tcp_site_val.strip() if tcp_site_declared else "tcp",
            tcp_offset=tcp_offset,
            suction_range_m=suction_range_m,
            io=[dict(ch) for ch in raw.get("io", [])],
            assets=assets,
            armd=armd,
            source_dir=source_dir,
            _tcp_site_declared=tcp_site_declared,
            _tool_xml_declared=tool_xml_declared,
            _robots_declared=robots_declared,
        )

    def to_dict(self) -> dict[str, Any]:
        for seq_name, seq_val in (
            ("robots", self.robots),
            ("replace_bodies", self.replace_bodies),
            ("replace_geoms", self.replace_geoms),
            ("replace_equalities", self.replace_equalities),
            ("replace_actuators", self.replace_actuators),
            ("finger_geoms", self.finger_geoms),
            ("io", self.io),
            ("assets", self.assets),
        ):
            if not isinstance(seq_val, (list, tuple)):
                raise ValueError(f"ToolManifest.{seq_name} must be a list/tuple, got {type(seq_val).__name__}")
        data: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "version": self.version,
            "description": self.description,
            "attach_body": self.attach_body,
            "replace_bodies": list(self.replace_bodies),
            "replace_geoms": list(self.replace_geoms),
            "replace_equalities": list(self.replace_equalities),
            "replace_actuators": list(self.replace_actuators),
            "driven_joint": self.driven_joint,
            "coupled_joint": self.coupled_joint,
            "actuator": self.actuator,
            "motor_to_joint_scale": self.motor_to_joint_scale,
            "finger_geoms": list(self.finger_geoms),
            "io": list(self.io),
            "assets": [a.to_dict() if hasattr(a, "to_dict") else a for a in self.assets],
        }
        if self._robots_declared or self.robots:
            data["robots"] = list(self.robots)
        if self._tool_xml_declared or (self.tool_xml and self.tool_xml != "tool.xml"):
            data["tool_xml"] = self.tool_xml
        if self._tcp_site_declared or (self.tcp_site and self.tcp_site != "tcp"):
            data["tcp_site"] = self.tcp_site
        if self.tcp_offset is not None:
            if not isinstance(self.tcp_offset, (list, tuple)):
                raise ValueError(
                    f"ToolManifest.tcp_offset must be a list/tuple, got {type(self.tcp_offset).__name__}"
                )
            data["tcp_offset"] = list(self.tcp_offset)
        if self.suction_range_m is not None:
            data["suction_range_m"] = self.suction_range_m
        if self.armd is not None:
            data["armd"] = copy.deepcopy(self.armd)
        return data


def resolve_effective_tcp_offset(manifest: ToolManifest, tool_xml: str | None = None) -> list[float]:
    """Resolve effective ``end_link -> tcp`` translation: stock is zero, non-stock requires explicit ``tcp_offset``."""
    if manifest.id == "default":
        validate_reserved_default_tool(manifest.to_dict(), tool_xml=tool_xml)
        return [0.0, 0.0, 0.0]
    if manifest.tcp_offset is None:
        raise ValueError(f"non-stock tool '{manifest.id}' must declare explicit tcp_offset: [x, y, z]")
    return _check_vec3(manifest.tcp_offset, "tcp_offset", max_norm=MAX_TCP_OFFSET_NORM_M)


def validate_xml_security(xml_text: str, *, required_elem: str | None = None, source_name: str = "XML") -> None:
    """Reject NUL bytes and DOCTYPE/ENTITY declarations, and verify optional top-level child element."""
    if "\x00" in xml_text:
        raise ValueError(f"{source_name}: NUL bytes are forbidden in XML")
    lowered = xml_text.lower()
    if "<!doctype" in lowered or "<!entity" in lowered:
        raise ValueError(f"{source_name}: DOCTYPE and ENTITY declarations are forbidden")

    parser = ET.XMLParser()

    def _reject_dtd(*_args: Any, **_kwargs: Any) -> None:
        raise ValueError(f"{source_name}: DOCTYPE and ENTITY declarations are forbidden")

    expat = getattr(parser, "parser", None)
    if expat is not None:
        for handler_name in (
            "StartDoctypeDeclHandler",
            "EntityDeclHandler",
            "UnparsedEntityDeclHandler",
            "NotationDeclHandler",
            "ExternalEntityRefHandler",
        ):
            if hasattr(expat, handler_name):
                setattr(expat, handler_name, _reject_dtd)

    parser.feed(xml_text)
    root = parser.close()
    if required_elem and root.tag != required_elem and root.find(required_elem) is None:
        raise ValueError(f"{source_name}: missing required <{required_elem}> element")


def validate_scene_dir(path: str | Path) -> SceneManifest:
    """Validate and load a scene directory (or direct `scene.json` file)."""
    p = Path(path).expanduser().resolve()
    scene_json = p if p.is_file() and p.name == "scene.json" else p / "scene.json"
    if not scene_json.is_file():
        raise FileNotFoundError(f"Missing scene.json in {p}")
    scene_dir = scene_json.parent
    raw = json.loads(scene_json.read_text(encoding="utf-8"))
    manifest = SceneManifest.from_dict(raw, source_dir=scene_dir)
    world_path = _resolve_within(scene_dir, manifest.world_xml)
    if not world_path.is_file():
        raise FileNotFoundError(f"Scene world XML not found: {world_path}")
    validate_xml_security(
        world_path.read_text(encoding="utf-8"),
        required_elem="worldbody",
        source_name=str(world_path.name),
    )
    return manifest


def validate_tool_dir(path: str | Path) -> ToolManifest:
    """Validate and load a custom tool/gripper directory (or direct `tool.json` file)."""
    p = Path(path).expanduser().resolve()
    tool_json = p if p.is_file() and p.name == "tool.json" else p / "tool.json"
    if not tool_json.is_file():
        raise FileNotFoundError(f"Missing tool.json in {p}")
    tool_dir = tool_json.parent
    raw = json.loads(tool_json.read_text(encoding="utf-8"))
    manifest = ToolManifest.from_dict(raw, source_dir=tool_dir)
    if manifest.id == "default":
        if (tool_dir / "tool.xml").exists():
            raise ValueError("Reserved tool id 'default' cannot provide custom tool.xml")
        validate_reserved_default_tool(manifest.to_dict())
        return manifest
    tool_xml_text: str | None = None
    if manifest.tool_xml:
        tool_path = _resolve_within(tool_dir, manifest.tool_xml)
        if not tool_path.is_file():
            raise FileNotFoundError(f"Tool XML not found: {tool_path}")
        tool_xml_text = tool_path.read_text(encoding="utf-8")
        validate_xml_security(
            tool_xml_text,
            required_elem=None,
            source_name=str(tool_path.name),
        )
    resolve_effective_tcp_offset(manifest, tool_xml=tool_xml_text)
    return manifest


def load_registry() -> dict[str, Any]:
    """Load the built-in pack registry metadata."""
    reg_path = builtin_root() / "registry.json"
    if not reg_path.is_file():
        return {"scenes": [], "tools": []}
    return json.loads(reg_path.read_text(encoding="utf-8"))


def resolve_builtin_path(kind: str, pack_id: str) -> Path | None:
    """Return built-in pack directory if one exists for `kind` ('scene'|'tool') and `pack_id`."""
    if kind in {"scene", "scenes"}:
        if not VALID_ID_RE.fullmatch(pack_id):
            return None
        sub = "scenes"
    else:
        if pack_id in (".", "..") or not _VALID_TOOL_ID_RE.fullmatch(pack_id):
            return None
        sub = "tools"
    sub_root = (builtin_root() / sub).resolve()
    candidate = (sub_root / pack_id).resolve()
    if candidate.parent != sub_root:
        return None
    return candidate if candidate.is_dir() else None


def list_builtin_packs() -> dict[str, list[dict[str, Any]]]:
    """Return summarized built-in scenes and tools from disk + registry presets."""
    reg = load_registry()
    scenes: list[dict[str, Any]] = []
    seen_scenes: set[str] = set()
    scenes_dir = builtin_root() / "scenes"
    if scenes_dir.is_dir():
        for d in sorted(scenes_dir.iterdir()):
            if (d / "scene.json").is_file():
                m = validate_scene_dir(d)
                seen_scenes.add(m.id)
                scenes.append(
                    {
                        "id": m.id,
                        "name": m.name,
                        "version": m.version,
                        "description": m.description,
                        "robots": m.robots,
                        "default_tool": m.default_tool,
                        "path": str(d),
                        "builtin": True,
                    }
                )
    for item in reg.get("scenes", []):
        if item.get("id") not in seen_scenes:
            scenes.append({**item, "builtin": True})

    tools: list[dict[str, Any]] = []
    seen_tools: set[str] = set()
    tools_dir = builtin_root() / "tools"
    if tools_dir.is_dir():
        for d in sorted(tools_dir.iterdir()):
            if (d / "tool.json").is_file():
                t = validate_tool_dir(d)
                seen_tools.add(t.id)
                tools.append(
                    {
                        "id": t.id,
                        "name": t.name,
                        "kind": t.kind,
                        "version": t.version,
                        "description": t.description,
                        "robots": t.robots,
                        "path": str(d),
                        "builtin": True,
                    }
                )
    for item in reg.get("tools", []):
        if item.get("id") not in seen_tools:
            tools.append({**item, "builtin": True})

    return {"scenes": scenes, "tools": tools}


_STARTER_WORLD_XML = """<mujoco model="{pack_id}_world">
  <worldbody>
    <!-- Visual zone marker on table (z = 0.001) -->
    <geom name="target_mat" type="box" pos="0.28 -0.10 0.001" size="0.06 0.06 0.001"
          rgba="0.18 0.48 0.70 1" contype="0" conaffinity="0"/>

    <!-- Movable object detected by wrist segmentation & reported in /sim/state -->
    <body name="part_a" pos="0.25 0.08 0.02">
      <freejoint name="part_a_joint"/>
      <inertial pos="0 0 0" mass="0.04" diaginertia="1e-5 1e-5 1e-5"/>
      <geom name="part_a" type="box" size="0.018 0.018 0.020" rgba="0.88 0.36 0.22 1"
            friction="1.2 0.01 0.001" condim="4"/>
    </body>
  </worldbody>
</mujoco>
"""

_STARTER_TOOL_XML = """<mujoco model="{pack_id}_tool">
  <worldbody>
    <geom name="custom_palm" type="box" pos="-0.085 0 0" size="0.014 0.058 0.022"
          rgba="0.24 0.26 0.30 1"/>
    <body name="custom_jaw_left" pos="0 0 0">
      <joint name="custom_jaw_left" type="slide" axis="0 1 0" range="-0.001 0.048" damping="5"/>
      <inertial pos="-0.03 0.01 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
      <geom name="custom_pad_left" type="box" pos="-0.016 0.007 0" size="0.016 0.007 0.018"
            rgba="0.18 0.50 0.65 1" friction="1.6 0.02 0.002" condim="4"/>
    </body>
    <body name="custom_jaw_right" pos="0 0 0">
      <joint name="custom_jaw_right" type="slide" axis="0 -1 0" range="-0.001 0.048" damping="5"/>
      <inertial pos="-0.03 -0.01 0" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
      <geom name="custom_pad_right" type="box" pos="-0.016 -0.007 0" size="0.016 0.007 0.018"
            rgba="0.18 0.50 0.65 1" friction="1.6 0.02 0.002" condim="4"/>
    </body>
  </worldbody>
  <equality>
    <joint name="custom_jaw_coupling" joint1="custom_jaw_left" joint2="custom_jaw_right"
           polycoef="0 1 0 0 0" solimp="0.99 0.999 0.0001" solref="0.002 1"/>
  </equality>
  <actuator>
    <position name="m7_custom" joint="custom_jaw_left" kp="100" dampratio="1" forcerange="-20 20"/>
  </actuator>
</mujoco>
"""


def _stage_temp_bytes(target: Path, data: bytes, mode: int | None = None) -> Path:
    """Write ``data`` to a same-directory temp regular file and return its path.

    When ``mode`` is None, creates the temp file with ``0o666`` so the OS applies the
    current process umask natively without mutating global umask state.
    """
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.staged.tmp"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if mode is None else 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        if mode is not None:
            os.chmod(tmp_path, mode)
        return tmp_path
    except BaseException as exc:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as cu_exc:
            raise RuntimeError(
                f"Staging {tmp_path} failed ({exc!r}) and temp cleanup failed: {cu_exc}"
            ) from exc
        raise


def _atomic_write_bytes(target: Path, data: bytes, mode: int | None = None) -> None:
    """Write ``data`` to a same-directory temp regular file and atomically replace ``target``."""
    tmp_path = _stage_temp_bytes(target, data, mode)
    try:
        os.replace(tmp_path, target)
    except BaseException as exc:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as cu_exc:
            raise RuntimeError(
                f"Replacing {target} failed ({exc!r}) and temp cleanup failed: {cu_exc}"
            ) from exc
        raise


@contextlib.contextmanager
def pack_lock(pack_dir: Path, *, exclusive: bool = False):
    """Acquire shared (reader) or exclusive (writer) ``flock`` for ``pack_dir`` in temp dir."""
    resolved = pack_dir.expanduser().resolve()
    digest = hashlib.sha256(os.fsencode(resolved)).hexdigest()[:24]
    lock_path = Path(tempfile.gettempdir()) / f"rebot-pack-{digest}.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)


def _write_scaffold_files_atomically(
    dest: Path,
    files: dict[Path, str],
    *,
    overwrite: bool,
    kind_label: str,
    validate_fn: Any,
    validate_staged_fn: Any = None,
) -> Path:
    if dest.exists() and not dest.is_dir():
        raise NotADirectoryError(f"Target path {dest} exists and is not a directory")
    with pack_lock(dest, exclusive=True):
        if not overwrite:
            for p in files:
                try:
                    os.lstat(p)
                except FileNotFoundError:
                    continue
                raise FileExistsError(f"{kind_label} files already exist in {dest}; pass overwrite=True/--force")
        orig_modes: dict[Path, int | None] = {}
        for p in files:
            try:
                st = os.lstat(p)
            except FileNotFoundError:
                orig_modes[p] = None
                continue
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"Refusing to scaffold over symlink target {p}")
            if stat.S_ISDIR(st.st_mode):
                raise IsADirectoryError(f"Target file path {p} is a directory")
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Target path {p} is not a regular file")
            orig_modes[p] = stat.S_IMODE(st.st_mode)
        dest_created = not dest.exists()
        dest.mkdir(parents=True, exist_ok=True)
        staged: dict[Path, Path] = {}
        plan: list[tuple[Path, Path, Path, bool]] = []
        try:
            # Phase 1: stage all new files into same-directory temp files before touching targets.
            for p, content in files.items():
                staged[p] = _stage_temp_bytes(p, content.encode("utf-8"), orig_modes[p])
            if validate_staged_fn is not None:
                validate_staged_fn(staged)
            # Build commit/rollback plan before Phase 2 so Ctrl+C right after any os.replace recovers cleanly.
            for p, staged_path in staged.items():
                bak_path = p.parent / f".{p.name}.{os.getpid()}.{uuid.uuid4().hex}.bak.tmp"
                plan.append((p, bak_path, staged_path, orig_modes[p] is not None))
            # Phase 2: rename originals to backup paths so rollback uses zero-space os.replace.
            for orig_path, bak_path, staged_path, existed_before in plan:
                if existed_before:
                    os.replace(orig_path, bak_path)
                    os.replace(staged_path, orig_path)
                else:
                    os.replace(staged_path, orig_path)
            out_dir = validate_fn(dest).source_dir or dest
        except BaseException as exc:
            cleanup_errors: list[str] = []
            for orig_path, bak_path, staged_path, existed_before in plan:
                if existed_before:
                    if bak_path.exists():
                        try:
                            os.replace(bak_path, orig_path)
                        except OSError as rb_exc:
                            cleanup_errors.append(f"restore {orig_path}: {rb_exc}")
                else:
                    if orig_path.exists() and not staged_path.exists():
                        try:
                            orig_path.unlink()
                        except FileNotFoundError:
                            pass
                        except OSError as rb_exc:
                            cleanup_errors.append(f"unlink {orig_path}: {rb_exc}")
                if staged_path.exists():
                    try:
                        staged_path.unlink()
                    except FileNotFoundError:
                        pass
                    except OSError as cu_exc:
                        cleanup_errors.append(f"unlink staged {staged_path}: {cu_exc}")
            planned_staged = {staged_path for _, _, staged_path, _ in plan}
            for tmp_path in staged.values():
                if tmp_path not in planned_staged and tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except FileNotFoundError:
                        pass
                    except OSError as cu_exc:
                        cleanup_errors.append(f"unlink staged {tmp_path}: {cu_exc}")
            if dest_created and not cleanup_errors:
                try:
                    dest.rmdir()
                except FileNotFoundError:
                    pass
                except OSError as cu_exc:
                    cleanup_errors.append(f"rmdir {dest}: {cu_exc}")
            if cleanup_errors:
                raise RuntimeError(
                    f"Scaffold failed ({exc!r}) and rollback/cleanup failed: {'; '.join(cleanup_errors)}"
                ) from exc
            raise
        post_cleanup_errors: list[str] = []
        for _, bak_path, _, existed_before in plan:
            if not existed_before:
                continue
            try:
                bak_path.unlink()
            except FileNotFoundError:
                pass
            except OSError as cu_exc:
                post_cleanup_errors.append(f"unlink backup {bak_path}: {cu_exc}")
        if post_cleanup_errors:
            raise RuntimeError(f"Scaffold post-commit cleanup failed: {'; '.join(post_cleanup_errors)}")
        return out_dir


def scaffold_pack(
    target_dir: str | Path,
    *,
    kind: str = "scene",
    pack_id: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Create a starter custom scene or custom tool directory."""
    if kind not in {"scene", "tool"}:
        raise ValueError(f"kind must be 'scene' or 'tool', got {kind!r}")
    raw_dest = Path(target_dir).expanduser()
    cur = Path(raw_dest.anchor) if raw_dest.is_absolute() else Path(".")
    parts = raw_dest.parts[1:] if raw_dest.is_absolute() else raw_dest.parts
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing to scaffold through symlink path {cur}")
    dest = raw_dest.resolve()
    if pack_id is None:
        resolved_id = dest.name or f"custom_{kind}"
    else:
        if not isinstance(pack_id, str):
            raise ValueError(f"Invalid pack id {pack_id!r}")
        resolved_id = pack_id
    if kind == "scene":
        if not VALID_ID_RE.fullmatch(resolved_id):
            raise ValueError(f"Invalid pack id {resolved_id!r}")
    else:
        if resolved_id in (".", "..") or not _VALID_TOOL_ID_RE.fullmatch(resolved_id):
            raise ValueError(f"Invalid pack id {resolved_id!r}")
        if resolved_id == "default":
            raise ValueError("Reserved tool id 'default' cannot be scaffolded")

    if kind == "scene":
        manifest_path = dest / "scene.json"
        xml_path = dest / "world.xml"
        manifest = {
            "id": resolved_id,
            "name": resolved_id.replace("_", " ").title(),
            "version": "1.0.0",
            "description": "Custom local MuJoCo scene for rebot-sim.",
            "world_xml": "world.xml",
            "robots": ["b601dm"],
            "default_tool": "default",
            "objects": [
                {
                    "name": "part_a",
                    "body": "part_a",
                    "geom": "part_a",
                    "class_name": "part_a",
                    "default_pos": [0.25, 0.08, 0.02],
                    "jitter_xy": 0.02,
                }
            ],
            "zones": {"target": {"center": [0.28, -0.10, 0.02], "half_extents": [0.06, 0.06, 0.04]}},
            "task_stages": [
                {
                    "id": "part_grasped",
                    "type": "object_grasped",
                    "object": "part_a",
                    "min_z": 0.04,
                    "latch": True,
                },
                {
                    "id": "part_placed",
                    "type": "object_in_zone",
                    "object": "part_a",
                    "zone": "target",
                    "requires": ["part_grasped"],
                    "latch": True,
                },
            ],
            "assets": [],
        }
        xml_text = _STARTER_WORLD_XML.format(pack_id=resolved_id)
        SceneManifest.from_dict(manifest, source_dir=dest)
        validate_xml_security(xml_text, required_elem="worldbody", source_name="world.xml")
        def _validate_staged_scene(staged_map: dict[Path, Path]) -> None:
            raw_m = json.loads(staged_map[manifest_path].read_text(encoding="utf-8"))
            SceneManifest.from_dict(raw_m, source_dir=dest)
            validate_xml_security(
                staged_map[xml_path].read_text(encoding="utf-8"),
                required_elem="worldbody",
                source_name="world.xml",
            )

        return _write_scaffold_files_atomically(
            dest,
            {manifest_path: json.dumps(manifest, indent=2) + "\n", xml_path: xml_text},
            overwrite=overwrite,
            kind_label="Scene",
            validate_fn=validate_scene_dir,
            validate_staged_fn=_validate_staged_scene,
        )

    manifest_path = dest / "tool.json"
    xml_path = dest / "tool.xml"
    manifest = {
        "id": resolved_id,
        "name": resolved_id.replace("_", " ").title(),
        "kind": "gripper",
        "version": "1.0.0",
        "description": "Custom local gripper attachment for B601-DM end_link.",
        "tool_xml": "tool.xml",
        "robots": ["b601dm"],
        "attach_body": "end_link",
        "replace_bodies": ["finger_left", "finger_right"],
        "replace_geoms": ["palm", "motor_housing"],
        "replace_equalities": ["jaw_coupling"],
        "replace_actuators": ["m7"],
        "driven_joint": "custom_jaw_left",
        "coupled_joint": "custom_jaw_right",
        "actuator": "m7_custom",
        "motor_to_joint_scale": -0.007456140350877194,
        "finger_geoms": ["custom_pad_left", "custom_pad_right"],
        "tcp_site": "tcp",
        "tcp_offset": [0.0, 0.0, 0.0],
        "io": [],
        "assets": [],
    }
    xml_text = _STARTER_TOOL_XML.format(pack_id=resolved_id)
    ToolManifest.from_dict(manifest, source_dir=dest)
    validate_xml_security(xml_text, required_elem=None, source_name="tool.xml")
    def _validate_staged_tool(staged_map: dict[Path, Path]) -> None:
        raw_m = json.loads(staged_map[manifest_path].read_text(encoding="utf-8"))
        m_obj = ToolManifest.from_dict(raw_m, source_dir=dest)
        tx = staged_map[xml_path].read_text(encoding="utf-8")
        validate_xml_security(tx, required_elem=None, source_name="tool.xml")
        resolve_effective_tcp_offset(m_obj, tool_xml=tx)

    return _write_scaffold_files_atomically(
        dest,
        {manifest_path: json.dumps(manifest, indent=2) + "\n", xml_path: xml_text},
        overwrite=overwrite,
        kind_label="Tool",
        validate_fn=validate_tool_dir,
        validate_staged_fn=_validate_staged_tool,
    )
