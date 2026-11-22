"""Schema, serialization, validation, and capture-bundle conversion for real2sim."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
VALID_OBJECT_KINDS = frozenset({"box", "cylinder", "bin", "asset"})
VALID_POSE_ANCHORS = frozenset({"bottom", "center"})
VALID_UP_AXES = ("z", "y", "x", "-z", "-y", "-x")


def validate_id(value: Any, label: str = "id") -> str:
    """Validate an identifier against ``VALID_ID_RE``."""
    if not isinstance(value, str):
        raise ValueError(f"Invalid {label}: expected string, got {type(value).__name__}")
    cleaned = value.strip()
    if not VALID_ID_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {label} {value!r}; expected match for {VALID_ID_RE.pattern}")
    return cleaned


def _resolve_within(root: Path, rel: str) -> Path:
    """Resolve a relative path under ``root`` and reject traversal or absolute paths."""
    if not isinstance(rel, str) or not rel.strip() or "\x00" in rel:
        raise ValueError(f"Invalid relative path {rel!r}")
    rel_path = Path(rel)
    if rel_path.is_absolute():
        raise ValueError(f"Path {rel!r} must be relative to {root}")
    root_resolved = root.resolve()
    candidate = (root_resolved / rel_path).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError(f"Path {rel!r} escapes root directory {root}")
    return candidate


def _validate_rel_path_str(rel: Any, label: str = "path") -> str:
    """Validate a relative POSIX-style path string without hitting disk."""
    if not isinstance(rel, str) or not rel.strip() or "\x00" in rel:
        raise ValueError(f"Invalid {label}: {rel!r}")
    cleaned = rel.strip().replace("\\", "/")
    p = Path(cleaned)
    if p.is_absolute() or cleaned.startswith("/"):
        raise ValueError(f"{label} {rel!r} must be a relative path")
    if any(part == ".." for part in p.parts):
        raise ValueError(f"{label} {rel!r} must not contain '..'")
    return cleaned


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


def _finite_float_list(
    values: Any,
    length: int,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != length:
        raise ValueError(f"{name} must be a sequence of {length} numbers, got {values!r}")
    out: list[float] = []
    for idx, item in enumerate(values):
        f = _finite_float(item, f"{name}[{idx}]")
        if strictly_positive and f <= 0.0:
            raise ValueError(f"{name}[{idx}] must be > 0, got {f}")
        if min_value is not None and f < min_value:
            raise ValueError(f"{name}[{idx}] must be >= {min_value}, got {f}")
        if max_value is not None and f > max_value:
            raise ValueError(f"{name}[{idx}] must be <= {max_value}, got {f}")
        out.append(f)
    return out


def _sanitize_id(raw: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip()).strip("_-")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    return cleaned[:64]


@dataclass
class AssetMeta:
    """Metadata describing a compiled real2sim rigid-body mesh asset."""

    id: str
    source_kind: str = "mesh"
    source_file: str = ""
    unit_in: str = "m"
    scale_applied: float = 1.0
    size_m: list[float] = field(default_factory=lambda: [0.05, 0.05, 0.05])
    mass_kg: float = 0.1
    inertia_diag: list[float] = field(default_factory=lambda: [1e-5, 1e-5, 1e-5])
    com_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.025])
    friction: list[float] = field(default_factory=lambda: [1.0, 0.01, 0.001])
    visual_mesh: str = "visual.obj"
    collision_meshes: list[str] = field(default_factory=lambda: ["collision/hull_00.obj"])
    convex_method: str = "convex_hull"
    semantic_label: str = ""
    face_count_raw: int = 0
    face_count_visual: int = 0
    raw_extents_m: list[float] = field(default_factory=lambda: [0.05, 0.05, 0.05])
    up_axis: str = "z"
    material_file: str | None = None
    texture_file: str | None = None
    mean_rgba: list[float] | None = None

    def __post_init__(self) -> None:
        self.id = validate_id(self.id, "asset id")
        self.scale_applied = _finite_float(self.scale_applied, "scale_applied")
        if self.scale_applied <= 0.0:
            raise ValueError(f"scale_applied must be > 0, got {self.scale_applied}")
        self.size_m = _finite_float_list(self.size_m, 3, "size_m", strictly_positive=True)
        self.mass_kg = _finite_float(self.mass_kg, "mass_kg")
        if self.mass_kg <= 0.0:
            raise ValueError(f"mass_kg must be > 0, got {self.mass_kg}")
        self.inertia_diag = _finite_float_list(self.inertia_diag, 3, "inertia_diag", strictly_positive=True)
        self.com_m = _finite_float_list(self.com_m, 3, "com_m")
        self.friction = _finite_float_list(self.friction, 3, "friction", min_value=0.0)
        self.visual_mesh = _validate_rel_path_str(self.visual_mesh, "visual_mesh")
        self.collision_meshes = [
            _validate_rel_path_str(p, f"collision_meshes[{i}]") for i, p in enumerate(self.collision_meshes)
        ]
        if not self.collision_meshes:
            raise ValueError("collision_meshes must contain at least one mesh path")
        self.raw_extents_m = _finite_float_list(self.raw_extents_m, 3, "raw_extents_m", min_value=0.0)
        if self.up_axis not in VALID_UP_AXES:
            raise ValueError(f"Unsupported up_axis {self.up_axis!r}; expected one of {VALID_UP_AXES}")
        if self.material_file is not None:
            self.material_file = _validate_rel_path_str(self.material_file, "material_file")
        if self.texture_file is not None:
            self.texture_file = _validate_rel_path_str(self.texture_file, "texture_file")
        if self.mean_rgba is not None:
            self.mean_rgba = _finite_float_list(self.mean_rgba, 4, "mean_rgba", min_value=0.0, max_value=1.0)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> AssetMeta:
        if not isinstance(raw, dict):
            raise ValueError("AssetMeta must be a JSON object")
        return cls(
            id=raw.get("id", ""),
            source_kind=str(raw.get("source_kind", "mesh")),
            source_file=str(raw.get("source_file", "")),
            unit_in=str(raw.get("unit_in", "m")),
            scale_applied=raw.get("scale_applied", 1.0),
            size_m=raw.get("size_m", [0.05, 0.05, 0.05]),
            mass_kg=raw.get("mass_kg", 0.1),
            inertia_diag=raw.get("inertia_diag", [1e-5, 1e-5, 1e-5]),
            com_m=raw.get("com_m", [0.0, 0.0, 0.025]),
            friction=raw.get("friction", [1.0, 0.01, 0.001]),
            visual_mesh=raw.get("visual_mesh", "visual.obj"),
            collision_meshes=list(raw.get("collision_meshes", ["collision/hull_00.obj"])),
            convex_method=str(raw.get("convex_method", "convex_hull")),
            semantic_label=str(raw.get("semantic_label", "")),
            face_count_raw=int(raw.get("face_count_raw", 0)),
            face_count_visual=int(raw.get("face_count_visual", 0)),
            raw_extents_m=raw.get("raw_extents_m", raw.get("size_m", [0.05, 0.05, 0.05])),
            up_axis="z" if raw.get("up_axis") is None else str(raw.get("up_axis")),
            material_file=raw.get("material_file"),
            texture_file=raw.get("texture_file"),
            mean_rgba=raw.get("mean_rgba"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_kind": self.source_kind,
            "source_file": self.source_file,
            "unit_in": self.unit_in,
            "scale_applied": self.scale_applied,
            "size_m": list(self.size_m),
            "mass_kg": self.mass_kg,
            "inertia_diag": list(self.inertia_diag),
            "com_m": list(self.com_m),
            "friction": list(self.friction),
            "visual_mesh": self.visual_mesh,
            "collision_meshes": list(self.collision_meshes),
            "convex_method": self.convex_method,
            "semantic_label": self.semantic_label,
            "face_count_raw": self.face_count_raw,
            "face_count_visual": self.face_count_visual,
            "raw_extents_m": list(self.raw_extents_m),
            "up_axis": self.up_axis,
            "material_file": self.material_file,
            "texture_file": self.texture_file,
            "mean_rgba": list(self.mean_rgba) if self.mean_rgba is not None else None,
        }

    @classmethod
    def load_json(cls, path: str | Path) -> AssetMeta:
        p = Path(path).expanduser().resolve()
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p


@dataclass
class SceneRobotSpec:
    """Robot placement and tool configuration in a scene."""

    id: str = "arm"
    model: str = "b601dm"
    base_pose: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    tool: str = "default"
    mount_cameras: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.id = validate_id(self.id, "robot id")
        self.model = validate_id(self.model, "robot model")
        self.base_pose = _finite_float_list(self.base_pose, 6, "base_pose")
        self.tool = validate_id(self.tool, "robot tool")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SceneRobotSpec:
        if not isinstance(raw, dict):
            raise ValueError("SceneRobotSpec must be a JSON object")
        return cls(
            id=raw.get("id", "arm"),
            model=raw.get("model", "b601dm"),
            base_pose=raw.get("base_pose", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            tool=raw.get("tool", "default"),
            mount_cameras=[dict(c) for c in raw.get("mount_cameras", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "base_pose": list(self.base_pose),
            "tool": self.tool,
            "mount_cameras": [dict(c) for c in self.mount_cameras],
        }


@dataclass
class SceneObjectSpec:
    """One primitive or mesh-asset object in a ``SceneSpec``.

    ``pose`` is ``[x, y, z, roll, pitch, yaw]`` in metres and radians.
    """

    id: str
    name: str = ""
    kind: str = "box"
    asset_id: str | None = None
    size_m: list[float] = field(default_factory=lambda: [0.05, 0.05, 0.05])
    wall_thickness_m: float = 0.005
    pose: list[float] = field(default_factory=lambda: [0.25, 0.0, 0.0, 0.0, 0.0, 0.0])
    pose_anchor: str = "bottom"
    mass_kg: float = 0.1
    friction: list[float] = field(default_factory=lambda: [1.0, 0.01, 0.001])
    fixed: bool = False
    rgba: list[float] = field(default_factory=lambda: [0.7, 0.7, 0.7, 1.0])
    semantic_label: str = ""
    randomize: dict[str, Any] = field(default_factory=dict)
    measurement_meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = validate_id(self.id, "object id")
        if not self.name:
            self.name = self.id
        if self.kind not in VALID_OBJECT_KINDS:
            raise ValueError(f"Invalid object kind {self.kind!r}; expected one of {sorted(VALID_OBJECT_KINDS)}")
        if self.pose_anchor not in VALID_POSE_ANCHORS:
            raise ValueError(
                f"Invalid pose_anchor {self.pose_anchor!r}; expected one of {sorted(VALID_POSE_ANCHORS)}"
            )
        if self.kind == "asset":
            if not self.asset_id:
                raise ValueError(f"Object {self.id!r} with kind='asset' requires non-empty asset_id")
            self.asset_id = validate_id(self.asset_id, "asset_id")
        elif self.asset_id is not None:
            self.asset_id = validate_id(self.asset_id, "asset_id")
        self.size_m = _finite_float_list(self.size_m, 3, "size_m", strictly_positive=True)
        self.wall_thickness_m = _finite_float(self.wall_thickness_m, "wall_thickness_m")
        if self.wall_thickness_m <= 0.0:
            raise ValueError(f"wall_thickness_m must be > 0, got {self.wall_thickness_m}")
        if self.kind == "bin":
            max_wall = min(self.size_m[0] / 2.0, self.size_m[1] / 2.0, self.size_m[2])
            if not (0.0 < self.wall_thickness_m < max_wall):
                raise ValueError(
                    f"Bin {self.id!r} wall_thickness_m={self.wall_thickness_m} "
                    f"must satisfy 0 < wall_thickness_m < {max_wall} for size_m={self.size_m}"
                )
        self.pose = _finite_float_list(self.pose, 6, "pose")
        self.mass_kg = _finite_float(self.mass_kg, "mass_kg")
        if self.mass_kg <= 0.0:
            raise ValueError(f"mass_kg must be > 0, got {self.mass_kg}")
        self.friction = _finite_float_list(self.friction, 3, "friction", min_value=0.0)
        self.rgba = _finite_float_list(self.rgba, 4, "rgba", min_value=0.0, max_value=1.0)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SceneObjectSpec:
        if not isinstance(raw, dict):
            raise ValueError("SceneObjectSpec must be a JSON object")
        return cls(
            id=raw.get("id", ""),
            name=str(raw.get("name") or ""),
            kind=str(raw.get("kind", "box")),
            asset_id=raw.get("asset_id"),
            size_m=raw.get("size_m", [0.05, 0.05, 0.05]),
            wall_thickness_m=raw.get("wall_thickness_m", 0.005),
            pose=raw.get("pose", [0.25, 0.0, 0.0, 0.0, 0.0, 0.0]),
            pose_anchor=str(raw.get("pose_anchor", "bottom")),
            mass_kg=raw.get("mass_kg", 0.1),
            friction=raw.get("friction", [1.0, 0.01, 0.001]),
            fixed=bool(raw.get("fixed", False)),
            rgba=raw.get("rgba", [0.7, 0.7, 0.7, 1.0]),
            semantic_label=str(raw.get("semantic_label", "")),
            randomize=dict(raw.get("randomize", {})),
            measurement_meta=dict(raw.get("measurement_meta", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "asset_id": self.asset_id,
            "size_m": list(self.size_m),
            "wall_thickness_m": self.wall_thickness_m,
            "pose": list(self.pose),
            "pose_anchor": self.pose_anchor,
            "mass_kg": self.mass_kg,
            "friction": list(self.friction),
            "fixed": self.fixed,
            "rgba": list(self.rgba),
            "semantic_label": self.semantic_label,
            "randomize": dict(self.randomize),
            "measurement_meta": dict(self.measurement_meta),
        }


@dataclass
class SceneSpec:
    """Declarative intermediate representation for a real2sim simulation scene."""

    id: str
    name: str = ""
    version: str = "1.0"
    description: str = ""
    table_z: float = 0.0
    robots: list[SceneRobotSpec] = field(default_factory=lambda: [SceneRobotSpec()])
    cameras: list[dict[str, Any]] = field(default_factory=list)
    objects: list[SceneObjectSpec] = field(default_factory=list)
    poses: dict[str, Any] = field(default_factory=dict)
    keepout_boxes: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.id = validate_id(self.id, "scene id")
        if not self.name:
            self.name = self.id
        self.table_z = _finite_float(self.table_z, "table_z")
        seen_ids: set[str] = set()
        for obj in self.objects:
            if obj.id in seen_ids:
                raise ValueError(f"Duplicate object id {obj.id!r} in SceneSpec {self.id!r}")
            seen_ids.add(obj.id)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SceneSpec:
        if not isinstance(raw, dict):
            raise ValueError("SceneSpec must be a JSON object")
        robots_raw = raw.get("robots")
        robots = (
            [SceneRobotSpec.from_dict(r) for r in robots_raw]
            if robots_raw is not None
            else [SceneRobotSpec()]
        )
        objects_raw = raw.get("objects", [])
        if not isinstance(objects_raw, list):
            raise ValueError("SceneSpec 'objects' must be a list")
        return cls(
            version=str(raw.get("version", "1.0")),
            id=raw.get("id", ""),
            name=str(raw.get("name") or ""),
            description=str(raw.get("description", "")),
            table_z=raw.get("table_z", 0.0),
            robots=robots,
            cameras=[dict(c) for c in raw.get("cameras", [])],
            objects=[SceneObjectSpec.from_dict(o) for o in objects_raw],
            poses=dict(raw.get("poses", {})),
            keepout_boxes=[dict(b) for b in raw.get("keepout_boxes", [])],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "table_z": self.table_z,
            "robots": [r.to_dict() for r in self.robots],
            "cameras": [dict(c) for c in self.cameras],
            "objects": [o.to_dict() for o in self.objects],
            "poses": dict(self.poses),
            "keepout_boxes": [dict(b) for b in self.keepout_boxes],
        }

    @classmethod
    def load_json(cls, path: str | Path) -> SceneSpec:
        p = Path(path).expanduser().resolve()
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p


def _opt_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _finite_float(value, name)


def _opt_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return int(value)


@dataclass
class CaptureEntry:
    """Single measured object aligned 1:1 with ``MultiViewObject.to_dict()``."""

    label: str
    score: float | None = None
    centroid_m: list[float] | None = None
    top_z_m: float | None = None
    height_m: float | None = None
    width_m: float | None = None
    length_m: float | None = None
    yaw_deg: float | None = None
    n_points: int | None = None
    reproj_rms_px: float | None = None
    views_used: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, str):
            raise ValueError(f"CaptureEntry label must be a string, got {type(self.label).__name__}")
        if self.centroid_m is not None:
            self.centroid_m = _finite_float_list(self.centroid_m, 3, "centroid_m")
        self.score = _opt_float(self.score, "score")
        self.top_z_m = _opt_float(self.top_z_m, "top_z_m")
        self.height_m = _opt_float(self.height_m, "height_m")
        self.width_m = _opt_float(self.width_m, "width_m")
        self.length_m = _opt_float(self.length_m, "length_m")
        self.yaw_deg = _opt_float(self.yaw_deg, "yaw_deg")
        self.n_points = _opt_int(self.n_points, "n_points")
        self.reproj_rms_px = _opt_float(self.reproj_rms_px, "reproj_rms_px")
        self.views_used = _opt_int(self.views_used, "views_used")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CaptureEntry:
        if not isinstance(raw, dict):
            raise ValueError("CaptureEntry must be a JSON object")
        return cls(
            label=str(raw.get("label") or ""),
            score=raw.get("score"),
            centroid_m=list(raw["centroid_m"]) if raw.get("centroid_m") is not None else None,
            top_z_m=raw.get("top_z_m"),
            height_m=raw.get("height_m"),
            width_m=raw.get("width_m"),
            length_m=raw.get("length_m"),
            yaw_deg=raw.get("yaw_deg"),
            n_points=raw.get("n_points"),
            reproj_rms_px=raw.get("reproj_rms_px"),
            views_used=raw.get("views_used"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "score": self.score,
            "centroid_m": list(self.centroid_m) if self.centroid_m is not None else None,
            "top_z_m": self.top_z_m,
            "height_m": self.height_m,
            "width_m": self.width_m,
            "length_m": self.length_m,
            "yaw_deg": self.yaw_deg,
            "n_points": self.n_points,
            "reproj_rms_px": self.reproj_rms_px,
            "views_used": self.views_used,
        }


@dataclass
class CaptureBundle:
    """Measured scene capture aligned 1:1 with ``MultiViewResult.to_dict()``."""

    objects: list[CaptureEntry] = field(default_factory=list)
    table_check: dict[str, Any] = field(default_factory=dict)
    views: list[dict[str, Any]] = field(default_factory=list)
    method: str | None = "motion_stereo"
    why: str | None = None
    table_z: float = 0.0
    robot_model: str = "b601dm"
    scan_pose: str | None = None
    snapshot_path: str | None = None
    failed_targets: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.table_z = _finite_float(self.table_z, "table_z")
        self.robot_model = validate_id(self.robot_model, "robot_model")
        if self.scan_pose is not None and not isinstance(self.scan_pose, str):
            raise ValueError(f"scan_pose must be a string or None, got {type(self.scan_pose).__name__}")
        if self.snapshot_path is not None and not isinstance(self.snapshot_path, str):
            raise ValueError(f"snapshot_path must be a string or None, got {type(self.snapshot_path).__name__}")
        if not isinstance(self.failed_targets, list):
            raise ValueError("CaptureBundle 'failed_targets' must be a list")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CaptureBundle:
        if not isinstance(raw, dict):
            raise ValueError("CaptureBundle must be a JSON object")
        raw_objects = raw.get("objects", [])
        if not isinstance(raw_objects, list):
            raise ValueError("CaptureBundle 'objects' must be a list")
        raw_views = raw.get("views", [])
        if not isinstance(raw_views, list):
            raise ValueError("CaptureBundle 'views' must be a list")
        table_check = raw.get("table_check", {})
        if not isinstance(table_check, dict):
            raise ValueError("CaptureBundle 'table_check' must be an object")
        raw_failed = raw.get("failed_targets", [])
        if raw_failed is None:
            raw_failed = []
        if not isinstance(raw_failed, list):
            raise ValueError("CaptureBundle 'failed_targets' must be a list")
        raw_robot_model = raw.get("robot_model")
        robot_model = "b601dm" if raw_robot_model is None else raw_robot_model
        return cls(
            method=raw.get("method"),
            objects=[CaptureEntry.from_dict(item) for item in raw_objects],
            table_check=dict(table_check),
            views=[dict(v) for v in raw_views if isinstance(v, dict)],
            why=raw.get("why"),
            table_z=raw.get("table_z", 0.0),
            robot_model=robot_model,
            scan_pose=raw.get("scan_pose"),
            snapshot_path=raw.get("snapshot_path"),
            failed_targets=[dict(item) for item in raw_failed if isinstance(item, dict)],
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "method": self.method,
            "objects": [o.to_dict() for o in self.objects],
            "table_check": dict(self.table_check),
            "views": [dict(v) for v in self.views],
            "why": self.why,
            "table_z": self.table_z,
            "robot_model": self.robot_model,
        }
        if self.scan_pose is not None:
            out["scan_pose"] = self.scan_pose
        if self.snapshot_path is not None:
            out["snapshot_path"] = self.snapshot_path
        if self.failed_targets:
            out["failed_targets"] = [dict(item) for item in self.failed_targets]
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> CaptureBundle:
        p = Path(path).expanduser().resolve()
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def save_json(self, path: str | Path) -> Path:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p


def _load_asset_library(asset_library_dir: str | Path | None) -> dict[str, AssetMeta]:
    if asset_library_dir is None:
        return {}
    root = Path(asset_library_dir).expanduser().resolve()
    if not root.is_dir():
        return {}
    assets: dict[str, AssetMeta] = {}
    for child in sorted(root.iterdir()):
        manifest_path = child / "asset.json"
        if child.is_dir() and manifest_path.is_file():
            meta = AssetMeta.load_json(manifest_path)
            assets[meta.id] = meta
    return assets


def _match_asset(
    label: str,
    assets_by_id: dict[str, AssetMeta],
    label_to_asset: dict[str, str] | None,
) -> tuple[str | None, AssetMeta | None]:
    norm = label.strip().lower()
    if label_to_asset:
        mapped = label_to_asset.get(label) or label_to_asset.get(norm)
        if mapped:
            mapped_id = validate_id(mapped, "mapped asset_id")
            if assets_by_id:
                if mapped_id in assets_by_id:
                    return mapped_id, assets_by_id[mapped_id]
            else:
                return mapped_id, None

    if not assets_by_id:
        return None, None

    sanitized = _sanitize_id(label, fallback="obj").lower()
    for asset_id, meta in assets_by_id.items():
        if meta.semantic_label and meta.semantic_label.strip().lower() == norm:
            return asset_id, meta
    for asset_id, meta in assets_by_id.items():
        if asset_id.lower() in (norm, sanitized):
            return asset_id, meta
    return None, None


def capture_bundle_to_scene_spec(
    bundle: CaptureBundle | dict[str, Any],
    scene_id: str,
    asset_library_dir: str | Path | None = None,
    label_to_asset: dict[str, str] | None = None,
    min_points: int = 20,
    max_reproj_rms_px: float = 5.0,
) -> SceneSpec:
    """Convert a ``CaptureBundle`` (aligned with ``MultiViewResult.to_dict()``) into a ``SceneSpec``."""
    parsed_bundle = bundle if isinstance(bundle, CaptureBundle) else CaptureBundle.from_dict(bundle)
    validated_scene_id = validate_id(scene_id, "scene_id")
    assets_by_id = _load_asset_library(asset_library_dir)
    table_z = parsed_bundle.table_z

    objects: list[SceneObjectSpec] = []
    used_ids: set[str] = set()

    for entry in parsed_bundle.objects:
        if entry.centroid_m is None or entry.top_z_m is None:
            continue
        if entry.height_m is None or entry.width_m is None or entry.length_m is None:
            continue
        if entry.height_m <= 0.0 or entry.width_m <= 0.0 or entry.length_m <= 0.0:
            continue
        if entry.n_points is not None and entry.n_points < min_points:
            continue
        if entry.reproj_rms_px is not None and entry.reproj_rms_px > max_reproj_rms_px:
            continue

        base_id = _sanitize_id(entry.label or "object", fallback="obj")
        obj_id = base_id
        suffix = 2
        while obj_id in used_ids:
            tag = f"_{suffix}"
            obj_id = f"{base_id[: 64 - len(tag)]}{tag}"
            suffix += 1
        used_ids.add(obj_id)

        cx, cy, _cz = entry.centroid_m
        bottom_z = max(float(entry.top_z_m) - float(entry.height_m), table_z)
        yaw_rad = math.radians(float(entry.yaw_deg)) if entry.yaw_deg is not None else 0.0
        pose = [float(cx), float(cy), bottom_z, 0.0, 0.0, yaw_rad]

        measurement_meta = {
            "label": entry.label,
            "score": entry.score,
            "top_z_m": entry.top_z_m,
            "n_points": entry.n_points,
            "reproj_rms_px": entry.reproj_rms_px,
            "views_used": entry.views_used,
        }

        matched_id, matched_meta = _match_asset(entry.label, assets_by_id, label_to_asset)
        if matched_id is not None:
            objects.append(
                SceneObjectSpec(
                    id=obj_id,
                    name=entry.label or obj_id,
                    kind="asset",
                    asset_id=matched_id,
                    size_m=list(matched_meta.size_m)
                    if matched_meta is not None
                    else [float(entry.length_m), float(entry.width_m), float(entry.height_m)],
                    pose=pose,
                    pose_anchor="bottom",
                    mass_kg=matched_meta.mass_kg if matched_meta is not None else 0.1,
                    friction=list(matched_meta.friction) if matched_meta is not None else [1.0, 0.01, 0.001],
                    semantic_label=entry.label,
                    measurement_meta=measurement_meta,
                )
            )
        else:
            objects.append(
                SceneObjectSpec(
                    id=obj_id,
                    name=entry.label or obj_id,
                    kind="box",
                    size_m=[float(entry.length_m), float(entry.width_m), float(entry.height_m)],
                    pose=pose,
                    pose_anchor="bottom",
                    semantic_label=entry.label,
                    measurement_meta=measurement_meta,
                )
            )

    return SceneSpec(
        id=validated_scene_id,
        name=validated_scene_id.replace("_", " ").title(),
        description="Generated from real2sim multi-view capture bundle.",
        table_z=table_z,
        robots=[SceneRobotSpec(id="arm", model=parsed_bundle.robot_model)],
        objects=objects,
    )
