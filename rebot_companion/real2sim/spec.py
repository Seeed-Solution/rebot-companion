"""Schema, serialization, validation, and capture-bundle conversion for real2sim."""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

VALID_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
VALID_OBJECT_KINDS = frozenset({"box", "cylinder", "bin", "asset", "composite"})
VALID_COMPOSITE_SHAPES = frozenset({"box", "cylinder"})
MAX_COMPOSITE_PARTS = 32
# Upper bound for SceneSpec / CaptureBundle / AssetMeta JSON files read from disk.
MAX_SPEC_JSON_BYTES = 16 * 1024 * 1024


def read_json_bounded(path: str | Path, max_bytes: int | None = None) -> Any:
    """Read and parse a JSON file of at most ``max_bytes`` (default ``MAX_SPEC_JSON_BYTES``) bytes."""
    limit = MAX_SPEC_JSON_BYTES if max_bytes is None else int(max_bytes)
    p = Path(path).expanduser().resolve()
    with p.open("rb") as fh:
        raw = fh.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{p.name}: JSON file exceeds {limit} bytes")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"{p.name}: invalid JSON: {exc}") from exc
VALID_POSE_ANCHORS = frozenset({"bottom", "center"})
VALID_UP_AXES = ("z", "y", "x", "-z", "-y", "-x")
VALID_DIST_LENGTHS = frozenset({0, 4, 5, 8})
VALID_MOUNT_KINDS = frozenset({"fixed", "linear_rail"})
VALID_TIMESTAMP_SOURCES = frozenset({"", "device_ts_ms", "host_rx_ms", "none"})
DEFAULT_BASE_POSE = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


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


def _reject_raw_sequence_types(value: Any, name: str) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not bool")
    if isinstance(value, (str, bytes, bytearray, memoryview)):
        raise ValueError(f"{name} must be numeric, not {type(value).__name__}")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"{name} must be real-valued, not complex")
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or value.dtype.kind in ("b", "S", "U", "c") or np.iscomplexobj(value):
            raise ValueError(f"{name} must be real-valued numeric, got dtype {value.dtype}")
        if value.dtype == object:
            for idx, item in enumerate(value.flat):
                _reject_raw_sequence_types(item, f"{name}[{idx}]")
        return
    if isinstance(value, Sequence):
        for idx, item in enumerate(value):
            _reject_raw_sequence_types(item, f"{name}[{idx}]")


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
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
    _reject_raw_sequence_types(values, name)
    if not isinstance(values, Sequence) or len(values) != length:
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


def _pose6_to_matrix(pose: Sequence[float]) -> np.ndarray:
    """Convert ``[x, y, z, roll, pitch, yaw]`` (metres, rad, extrinsic XYZ) to SE(3) 4x4."""
    x, y, z, roll, pitch, yaw = (float(v) for v in pose)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rot = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = [x, y, z]
    return mat


def validate_se3_matrix(mat: Any, name: str = "matrix") -> np.ndarray:
    """Validate a 4x4 homogeneous transform and project ``R`` onto ``SO(3)`` within tolerance."""
    _reject_raw_sequence_types(mat, name)
    raw_arr = np.asarray(mat)
    if raw_arr.dtype == np.bool_ or raw_arr.dtype.kind == "b":
        raise ValueError(f"{name} must be real-valued numeric, got dtype {raw_arr.dtype}")
    try:
        arr = np.asarray(raw_arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a 4x4 numeric matrix: {exc}") from exc
    if arr.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite entries")
    if not np.allclose(arr[3, :], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-4):
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1] within 1e-4, got {arr[3, :].tolist()}")

    rot = arr[:3, :3]
    ortho_err = float(np.linalg.norm(rot.T @ rot - np.eye(3, dtype=np.float64), ord="fro"))
    if ortho_err >= 1e-3:
        raise ValueError(f"{name} rotation orthogonality error ||R^T R - I||_F={ortho_err:.6g} >= 1e-3")
    det_r = float(np.linalg.det(rot))
    if abs(det_r - 1.0) >= 1e-3:
        raise ValueError(f"{name} rotation determinant={det_r:.6g} outside |det - 1| < 1e-3")

    u, _, vt = np.linalg.svd(rot)
    rot_proj = u @ vt
    if np.linalg.det(rot_proj) < 0.0:
        u[:, -1] *= -1.0
        rot_proj = u @ vt
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot_proj
    out[:3, 3] = arr[:3, 3]
    return out


def _is_default_pose6(pose: Sequence[float]) -> bool:
    return all(abs(float(v)) <= 1e-12 for v in pose)


class CameraIntrinsics:
    """Pinhole camera intrinsics with OpenCV distortion coefficients."""

    def __init__(
        self,
        width: int,
        height: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        dist: Sequence[float] = (),
    ) -> None:
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError(f"CameraIntrinsics.width must be a positive int, got {width!r}")
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError(f"CameraIntrinsics.height must be a positive int, got {height!r}")
        self.width = width
        self.height = height
        self.fx = _finite_float(fx, "fx")
        if self.fx <= 0.0:
            raise ValueError(f"CameraIntrinsics.fx must be > 0, got {self.fx}")
        self.fy = _finite_float(fy, "fy")
        if self.fy <= 0.0:
            raise ValueError(f"CameraIntrinsics.fy must be > 0, got {self.fy}")
        self.cx = _finite_float(cx, "cx")
        if self.cx < 0.0:
            raise ValueError(f"CameraIntrinsics.cx must be >= 0, got {self.cx}")
        self.cy = _finite_float(cy, "cy")
        if self.cy < 0.0:
            raise ValueError(f"CameraIntrinsics.cy must be >= 0, got {self.cy}")
        self._dist: tuple[float, ...] = ()
        self.dist = dist

    @property
    def dist(self) -> list[float]:
        return list(self._dist)

    @dist.setter
    def dist(self, value: Any) -> None:
        _reject_raw_sequence_types(value, "CameraIntrinsics.dist")
        if not isinstance(value, Sequence):
            raise ValueError(f"CameraIntrinsics.dist must be a sequence of floats, got {value!r}")
        if len(value) not in VALID_DIST_LENGTHS:
            raise ValueError(
                f"CameraIntrinsics.dist length must be in {sorted(VALID_DIST_LENGTHS)}, got {len(value)}"
            )
        self._dist = tuple(_finite_float(v, f"dist[{idx}]") for idx, v in enumerate(value))

    @property
    def fovy_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.height / (2.0 * self.fy)))

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CameraIntrinsics:
        if not isinstance(raw, dict):
            raise ValueError("CameraIntrinsics must be a JSON object")
        for req in ("width", "height", "fx", "fy", "cx", "cy"):
            if req not in raw or raw[req] is None:
                raise ValueError(f"CameraIntrinsics missing required field {req!r}")
        raw_dist = raw["dist"] if "dist" in raw else ()
        _reject_raw_sequence_types(raw_dist, "CameraIntrinsics.dist")
        if not isinstance(raw_dist, Sequence):
            raise ValueError(f"CameraIntrinsics.dist must be a list, got {raw_dist!r}")
        return cls(
            width=raw["width"],
            height=raw["height"],
            fx=raw["fx"],
            fy=raw["fy"],
            cx=raw["cx"],
            cy=raw["cy"],
            dist=raw_dist,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "dist": list(self._dist),
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CameraIntrinsics):
            return NotImplemented
        return (
            self.width == other.width
            and self.height == other.height
            and self.fx == other.fx
            and self.fy == other.fy
            and self.cx == other.cx
            and self.cy == other.cy
            and self._dist == other._dist
        )

    def __repr__(self) -> str:
        return (
            f"CameraIntrinsics(width={self.width!r}, height={self.height!r}, "
            f"fx={self.fx!r}, fy={self.fy!r}, cx={self.cx!r}, cy={self.cy!r}, dist={self.dist!r})"
        )


class RobotMountSpec:
    """Mounting geometry of the robot base in world frame (fixed or static linear rail)."""

    def __init__(
        self,
        kind: str = "fixed",
        origin_pose: Sequence[float] = DEFAULT_BASE_POSE,
        axis: Sequence[float] = (0.0, 1.0, 0.0),
        range_m: Sequence[float] = (0.0, 0.0),
        initial_pos_m: float = 0.0,
    ) -> None:
        if kind not in VALID_MOUNT_KINDS:
            raise ValueError(f"RobotMountSpec.kind must be one of {sorted(VALID_MOUNT_KINDS)}, got {kind!r}")
        self._kind = kind
        self._origin_pose: tuple[float, ...] = DEFAULT_BASE_POSE
        self._axis: tuple[float, ...] = (0.0, 1.0, 0.0)
        self._range_m: tuple[float, ...] = (0.0, 0.0)
        self._initial_pos_m = _finite_float(initial_pos_m, "initial_pos_m")
        self.origin_pose = origin_pose
        self.axis = axis
        self.range_m = range_m

    @property
    def kind(self) -> str:
        return self._kind

    @kind.setter
    def kind(self, value: str) -> None:
        if value not in VALID_MOUNT_KINDS:
            raise ValueError(f"RobotMountSpec.kind must be one of {sorted(VALID_MOUNT_KINDS)}, got {value!r}")
        prev = self._kind
        self._kind = value
        try:
            self.axis = self._axis
            self.range_m = self._range_m
        except Exception:
            self._kind = prev
            raise

    @property
    def origin_pose(self) -> list[float]:
        return list(self._origin_pose)

    @origin_pose.setter
    def origin_pose(self, value: Any) -> None:
        pose = _finite_float_list(value, 6, "origin_pose")
        if abs(pose[3]) >= 1e-4 or abs(pose[4]) >= 1e-4:
            raise ValueError(
                f"RobotMountSpec.origin_pose must be world-vertical (|roll|<1e-4, |pitch|<1e-4), "
                f"got roll={pose[3]}, pitch={pose[4]}"
            )
        self._origin_pose = tuple(pose)

    @property
    def axis(self) -> list[float]:
        return list(self._axis)

    @axis.setter
    def axis(self, value: Any) -> None:
        raw_axis = _finite_float_list(value, 3, "axis")
        max_abs = max(abs(v) for v in raw_axis)
        if max_abs == 0.0:
            if self._kind == "linear_rail":
                raise ValueError("RobotMountSpec.axis must be non-zero when kind='linear_rail'")
            self._axis = tuple(raw_axis)
        else:
            scaled = [v / max_abs for v in raw_axis]
            scaled_norm = math.sqrt(sum(v * v for v in scaled))
            self._axis = tuple(v / scaled_norm for v in scaled)

    @property
    def range_m(self) -> list[float]:
        return list(self._range_m)

    @range_m.setter
    def range_m(self, value: Any) -> None:
        r = _finite_float_list(value, 2, "range_m")
        if self._kind == "linear_rail":
            if r[0] >= r[1]:
                raise ValueError(f"RobotMountSpec.range_m must satisfy min < max for linear_rail, got {r}")
            if not (r[0] <= self._initial_pos_m <= r[1]):
                raise ValueError(
                    f"RobotMountSpec.initial_pos_m={self._initial_pos_m} must lie within range_m={r}"
                )
        elif r[0] > r[1]:
            raise ValueError(f"RobotMountSpec.range_m must satisfy min <= max, got {r}")
        self._range_m = tuple(r)

    @property
    def initial_pos_m(self) -> float:
        return self._initial_pos_m

    @initial_pos_m.setter
    def initial_pos_m(self, value: Any) -> None:
        pos = _finite_float(value, "initial_pos_m")
        if self._kind == "linear_rail" and not (self._range_m[0] <= pos <= self._range_m[1]):
            raise ValueError(
                f"RobotMountSpec.initial_pos_m={pos} must lie within range_m={list(self._range_m)}"
            )
        self._initial_pos_m = pos

    def is_default(self) -> bool:
        return (
            self._kind == "fixed"
            and _is_default_pose6(self._origin_pose)
            and all(abs(a - b) <= 1e-9 for a, b in zip(self._axis, (0.0, 1.0, 0.0)))
            and all(abs(v) <= 1e-12 for v in self._range_m)
            and abs(self._initial_pos_m) <= 1e-12
        )

    def base_to_world_matrix(self, rail_pos_m: float | None = None) -> np.ndarray:
        """Compute ``T_base_to_world`` (4x4) at ``rail_pos_m`` (or ``initial_pos_m``)."""
        if self._kind == "fixed":
            if rail_pos_m is not None:
                raise ValueError("rail_pos_m cannot be specified when RobotMountSpec.kind == 'fixed'")
            return _pose6_to_matrix(self._origin_pose)

        s = self._initial_pos_m if rail_pos_m is None else _finite_float(rail_pos_m, "rail_pos_m")
        if not (self._range_m[0] <= s <= self._range_m[1]):
            raise ValueError(f"rail_pos_m={s} outside RobotMountSpec.range_m={list(self._range_m)}")
        t_origin = _pose6_to_matrix(self._origin_pose)
        t_slide = np.eye(4, dtype=np.float64)
        t_slide[:3, 3] = np.asarray(self._axis, dtype=np.float64) * s
        return t_origin @ t_slide

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RobotMountSpec:
        if not isinstance(raw, dict):
            raise ValueError("RobotMountSpec must be a JSON object")
        return cls(
            kind=str(raw.get("kind", "fixed")),
            origin_pose=raw.get("origin_pose", DEFAULT_BASE_POSE),
            axis=raw.get("axis", (0.0, 1.0, 0.0)),
            range_m=raw.get("range_m", (0.0, 0.0)),
            initial_pos_m=raw.get("initial_pos_m", 0.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self._kind,
            "origin_pose": list(self._origin_pose),
            "axis": list(self._axis),
            "range_m": list(self._range_m),
            "initial_pos_m": self._initial_pos_m,
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RobotMountSpec):
            return NotImplemented
        return (
            self._kind == other._kind
            and self._origin_pose == other._origin_pose
            and self._axis == other._axis
            and self._range_m == other._range_m
            and self._initial_pos_m == other._initial_pos_m
        )

    def __repr__(self) -> str:
        return (
            f"RobotMountSpec(kind={self._kind!r}, origin_pose={self.origin_pose!r}, "
            f"axis={self.axis!r}, range_m={self.range_m!r}, initial_pos_m={self._initial_pos_m!r})"
        )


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
        return cls.from_dict(read_json_bounded(path))

    def save_json(self, path: str | Path) -> Path:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p


class SceneRobotSpec:
    """Robot placement and tool configuration in a scene."""

    def __init__(
        self,
        id: str = "arm",
        model: str = "b601dm",
        base_pose: Sequence[float] = DEFAULT_BASE_POSE,
        tool: str = "default",
        mount_cameras: Sequence[dict[str, Any]] | None = None,
        mount: RobotMountSpec | dict[str, Any] | None = None,
    ) -> None:
        self.id = validate_id(id, "robot id")
        self.model = validate_id(model, "robot model")
        parsed_base_pose = _finite_float_list(base_pose, 6, "base_pose")
        self.tool = validate_id(tool, "robot tool")
        self.mount_cameras = [dict(c) for c in (mount_cameras or [])]

        if mount is None:
            self._mount = RobotMountSpec(origin_pose=parsed_base_pose)
        else:
            if isinstance(mount, dict):
                normalized = RobotMountSpec.from_dict(mount)
            elif isinstance(mount, RobotMountSpec):
                normalized = RobotMountSpec.from_dict(mount.to_dict())
            else:
                raise ValueError(f"SceneRobotSpec.mount must be RobotMountSpec, got {type(mount).__name__}")

            pose_default = _is_default_pose6(parsed_base_pose)
            mount_origin_default = _is_default_pose6(normalized.origin_pose)
            if pose_default and not mount_origin_default:
                self._mount = normalized
            elif not pose_default and normalized.is_default():
                self._mount = RobotMountSpec(
                    kind=normalized.kind,
                    origin_pose=parsed_base_pose,
                    axis=normalized.axis,
                    range_m=normalized.range_m,
                    initial_pos_m=normalized.initial_pos_m,
                )
            elif not pose_default and not normalized.is_default():
                if any(abs(a - b) > 1e-6 for a, b in zip(parsed_base_pose, normalized.origin_pose)):
                    raise ValueError(
                        f"Conflicting SceneRobotSpec.base_pose {parsed_base_pose} and "
                        f"mount.origin_pose {normalized.origin_pose}"
                    )
                self._mount = normalized
            else:
                self._mount = normalized

    @property
    def mount(self) -> RobotMountSpec:
        return self._mount

    @mount.setter
    def mount(self, value: RobotMountSpec | dict[str, Any]) -> None:
        if isinstance(value, dict):
            self._mount = RobotMountSpec.from_dict(value)
        elif isinstance(value, RobotMountSpec):
            self._mount = RobotMountSpec.from_dict(value.to_dict())
        else:
            raise ValueError(f"SceneRobotSpec.mount must be RobotMountSpec, got {type(value).__name__}")

    @property
    def base_pose(self) -> list[float]:
        return self._mount.origin_pose

    @base_pose.setter
    def base_pose(self, value: Sequence[float]) -> None:
        self._mount.origin_pose = value

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SceneRobotSpec:
        if not isinstance(raw, dict):
            raise ValueError("SceneRobotSpec must be a JSON object")
        raw_mount = raw.get("mount")
        mount = RobotMountSpec.from_dict(raw_mount) if raw_mount is not None else None
        return cls(
            id=raw.get("id", "arm"),
            model=raw.get("model", "b601dm"),
            base_pose=raw.get("base_pose", DEFAULT_BASE_POSE),
            tool=raw.get("tool", "default"),
            mount_cameras=[dict(c) for c in raw.get("mount_cameras", [])],
            mount=mount,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model": self.model,
            "base_pose": self.base_pose,
            "tool": self.tool,
            "mount_cameras": [dict(c) for c in self.mount_cameras],
            "mount": self._mount.to_dict(),
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SceneRobotSpec):
            return NotImplemented
        return (
            self.id == other.id
            and self.model == other.model
            and self.tool == other.tool
            and self.mount_cameras == other.mount_cameras
            and self._mount == other._mount
        )

    def __repr__(self) -> str:
        return (
            f"SceneRobotSpec(id={self.id!r}, model={self.model!r}, base_pose={self.base_pose!r}, "
            f"tool={self.tool!r}, mount_cameras={self.mount_cameras!r}, mount={self._mount!r})"
        )


@dataclass
class CompositePartSpec:
    """One rigid primitive child geometry inside a ``SceneObjectSpec(kind='composite')``."""

    name: str
    shape: str = "box"
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    euler_rad: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    size_m: list[float] = field(default_factory=lambda: [0.05, 0.05, 0.05])
    mass_ratio: float | None = None
    rgba: list[float] | None = None

    def __post_init__(self) -> None:
        self.name = validate_id(self.name, "composite part name")
        if not isinstance(self.shape, str) or self.shape not in VALID_COMPOSITE_SHAPES:
            raise ValueError(
                f"Composite part {self.name!r} invalid shape {self.shape!r}; "
                f"expected one of {sorted(VALID_COMPOSITE_SHAPES)}"
            )
        self.pos = _finite_float_list(self.pos, 3, f"parts[{self.name!r}].pos")
        self.euler_rad = _finite_float_list(self.euler_rad, 3, f"parts[{self.name!r}].euler_rad")
        self.size_m = _finite_float_list(
            self.size_m, 3, f"parts[{self.name!r}].size_m", strictly_positive=True
        )
        if self.shape == "cylinder" and abs(self.size_m[0] - self.size_m[1]) > 1e-6:
            raise ValueError(
                f"Composite cylinder part {self.name!r} requires equal XY diameters "
                f"(|size_m[0] - size_m[1]| <= 1e-6), got size_m={self.size_m}"
            )
        if self.mass_ratio is not None:
            _reject_raw_sequence_types(self.mass_ratio, f"parts[{self.name!r}].mass_ratio")
            mr = _finite_float(self.mass_ratio, f"parts[{self.name!r}].mass_ratio")
            if mr <= 0.0:
                raise ValueError(f"parts[{self.name!r}].mass_ratio must be > 0, got {mr}")
            self.mass_ratio = mr
        if self.rgba is not None:
            self.rgba = _finite_float_list(
                self.rgba, 4, f"parts[{self.name!r}].rgba", min_value=0.0, max_value=1.0
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CompositePartSpec:
        if not isinstance(raw, dict):
            raise ValueError("CompositePartSpec must be a JSON object")
        for req in ("name", "shape", "pos", "size_m"):
            if req not in raw or raw[req] is None:
                raise ValueError(f"CompositePartSpec missing required field {req!r}")
        euler_rad = raw["euler_rad"] if "euler_rad" in raw else [0.0, 0.0, 0.0]
        return cls(
            name=raw["name"],
            shape=raw["shape"],
            pos=raw["pos"],
            euler_rad=euler_rad,
            size_m=raw["size_m"],
            mass_ratio=raw.get("mass_ratio"),
            rgba=raw.get("rgba"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": self.shape,
            "pos": list(self.pos),
            "euler_rad": list(self.euler_rad),
            "size_m": list(self.size_m),
            "mass_ratio": self.mass_ratio,
            "rgba": list(self.rgba) if self.rgba is not None else None,
        }


@dataclass
class SceneObjectSpec:
    """One primitive, composite, or mesh-asset object in a ``SceneSpec``.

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
    parts: list[CompositePartSpec] = field(default_factory=list)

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

        _reject_raw_sequence_types(self.parts, "parts")
        if not isinstance(self.parts, list):
            raise ValueError(f"Object {self.id!r} parts must be a list, got {type(self.parts).__name__}")
        normalized_parts: list[CompositePartSpec] = []
        for item in self.parts:
            if isinstance(item, CompositePartSpec):
                normalized_parts.append(CompositePartSpec.from_dict(item.to_dict()))
            elif isinstance(item, dict):
                normalized_parts.append(CompositePartSpec.from_dict(item))
            else:
                raise ValueError(
                    f"Object {self.id!r} parts entries must be CompositePartSpec, got {type(item).__name__}"
                )
        self.parts = normalized_parts

        if self.kind == "composite":
            if not (1 <= len(self.parts) <= MAX_COMPOSITE_PARTS):
                raise ValueError(
                    f"Composite object {self.id!r} must have 1..{MAX_COMPOSITE_PARTS} parts, "
                    f"got {len(self.parts)}"
                )
            seen_part_names: set[str] = set()
            for part in self.parts:
                if part.name in seen_part_names:
                    raise ValueError(
                        f"Composite object {self.id!r} has duplicate part name {part.name!r}"
                    )
                seen_part_names.add(part.name)
            has_ratio = [p.mass_ratio is not None for p in self.parts]
            if any(has_ratio) and not all(has_ratio):
                raise ValueError(
                    f"Composite object {self.id!r} parts must either ALL specify mass_ratio "
                    f"or NONE specify mass_ratio"
                )
        elif self.parts:
            raise ValueError(f"Object {self.id!r} with kind={self.kind!r} cannot specify parts")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SceneObjectSpec:
        if not isinstance(raw, dict):
            raise ValueError("SceneObjectSpec must be a JSON object")
        raw_parts = raw["parts"] if "parts" in raw else []
        _reject_raw_sequence_types(raw_parts, "SceneObjectSpec.parts")
        if not isinstance(raw_parts, list):
            raise ValueError("SceneObjectSpec 'parts' must be a list")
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
            parts=[CompositePartSpec.from_dict(p) for p in raw_parts],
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
            "parts": [p.to_dict() for p in self.parts],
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
        return cls.from_dict(read_json_bounded(path))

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
        raw_centroid = raw.get("centroid_m")
        if raw_centroid is not None:
            _reject_raw_sequence_types(raw_centroid, "CaptureEntry.centroid_m")
        return cls(
            label=str(raw.get("label") or ""),
            score=raw.get("score"),
            centroid_m=list(raw_centroid) if raw_centroid is not None else None,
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


class CaptureFrame:
    """One calibrated camera frame captured during a real2sim sweep."""

    def __init__(
        self,
        id: str,
        image_path: str = "",
        t_cam_to_world: Sequence[Sequence[float]] | np.ndarray | None = None,
        t_base_to_world: Sequence[Sequence[float]] | np.ndarray | None = None,
        rail_pos_m: float | None = None,
        intrinsics: CameraIntrinsics | dict[str, Any] | None = None,
        pose_name: str | None = None,
        tcp: dict[str, Any] | None = None,
        joints: Sequence[float] | None = None,
        pose_valid: bool = True,
        timestamp_source: str = "",
    ) -> None:
        self.id = id
        self.image_path = image_path
        self._t_cam_to_world: tuple[tuple[float, ...], ...] | None = None
        self._t_base_to_world: tuple[tuple[float, ...], ...] | None = None
        self.t_cam_to_world = t_cam_to_world
        self.t_base_to_world = t_base_to_world
        self.rail_pos_m = rail_pos_m
        self.intrinsics = intrinsics
        self.pose_name = pose_name
        self.tcp = tcp
        self._joints: tuple[float, ...] | None = None
        self.joints = joints
        self.pose_valid = pose_valid
        self.timestamp_source = timestamp_source
        self.__post_init__()

    @property
    def t_cam_to_world(self) -> list[list[float]] | None:
        if self._t_cam_to_world is None:
            return None
        return [list(row) for row in self._t_cam_to_world]

    @t_cam_to_world.setter
    def t_cam_to_world(self, value: Any) -> None:
        if value is None:
            self._t_cam_to_world = None
        else:
            mat = validate_se3_matrix(value, "t_cam_to_world")
            self._t_cam_to_world = tuple(tuple(float(x) for x in row) for row in mat.tolist())

    @property
    def t_base_to_world(self) -> list[list[float]] | None:
        if self._t_base_to_world is None:
            return None
        return [list(row) for row in self._t_base_to_world]

    @t_base_to_world.setter
    def t_base_to_world(self, value: Any) -> None:
        if value is None:
            self._t_base_to_world = None
        else:
            mat = validate_se3_matrix(value, "t_base_to_world")
            self._t_base_to_world = tuple(tuple(float(x) for x in row) for row in mat.tolist())

    @property
    def joints(self) -> list[float] | None:
        if self._joints is None:
            return None
        return list(self._joints)

    @joints.setter
    def joints(self, value: Any) -> None:
        if value is None:
            self._joints = None
        else:
            _reject_raw_sequence_types(value, "CaptureFrame.joints")
            if not isinstance(value, Sequence):
                raise ValueError(f"joints must be a sequence of floats, got {type(value).__name__}")
            self._joints = tuple(_finite_float(v, f"joints[{idx}]") for idx, v in enumerate(value))

    def __post_init__(self) -> None:
        self.id = validate_id(self.id, "frame id")
        if self.image_path:
            self.image_path = _validate_rel_path_str(self.image_path, "image_path")
        elif not isinstance(self.image_path, str):
            raise ValueError(f"image_path must be a string, got {type(self.image_path).__name__}")
        self.rail_pos_m = _opt_float(self.rail_pos_m, "rail_pos_m")
        if self.intrinsics is not None:
            if isinstance(self.intrinsics, dict):
                self.intrinsics = CameraIntrinsics.from_dict(self.intrinsics)
            elif isinstance(self.intrinsics, CameraIntrinsics):
                self.intrinsics = CameraIntrinsics.from_dict(self.intrinsics.to_dict())
            else:
                raise ValueError(
                    f"CaptureFrame.intrinsics must be CameraIntrinsics, got {type(self.intrinsics).__name__}"
                )
        if self.pose_name is not None and not isinstance(self.pose_name, str):
            raise ValueError(f"pose_name must be a string or None, got {type(self.pose_name).__name__}")
        if self.tcp is not None:
            if not isinstance(self.tcp, dict):
                raise ValueError(f"tcp must be a dict or None, got {type(self.tcp).__name__}")
            self.tcp = copy.deepcopy(self.tcp)
        if not isinstance(self.pose_valid, bool):
            raise ValueError(f"pose_valid must be a bool, got {self.pose_valid!r}")
        if self.timestamp_source not in VALID_TIMESTAMP_SOURCES:
            raise ValueError(
                f"timestamp_source must be one of {sorted(VALID_TIMESTAMP_SOURCES)}, got {self.timestamp_source!r}"
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CaptureFrame:
        if not isinstance(raw, dict):
            raise ValueError("CaptureFrame must be a JSON object")
        raw_intrinsics = raw.get("intrinsics")
        raw_pose_valid = raw.get("pose_valid", True)
        if not isinstance(raw_pose_valid, bool):
            raise ValueError(f"CaptureFrame.pose_valid must be a bool, got {raw_pose_valid!r}")
        raw_image_path = raw.get("image_path", "")
        if raw_image_path is None:
            raw_image_path = ""
        if not isinstance(raw_image_path, str):
            raise ValueError(f"CaptureFrame.image_path must be a string, got {type(raw_image_path).__name__}")
        raw_joints = raw.get("joints")
        if raw_joints is not None:
            _reject_raw_sequence_types(raw_joints, "CaptureFrame.joints")
        return cls(
            id=raw.get("id", ""),
            image_path=raw_image_path,
            t_cam_to_world=raw.get("t_cam_to_world"),
            t_base_to_world=raw.get("t_base_to_world"),
            rail_pos_m=raw.get("rail_pos_m"),
            intrinsics=CameraIntrinsics.from_dict(raw_intrinsics) if raw_intrinsics is not None else None,
            pose_name=raw.get("pose_name"),
            tcp=raw.get("tcp"),
            joints=raw_joints,
            pose_valid=raw_pose_valid,
            timestamp_source="" if raw.get("timestamp_source") is None else str(raw.get("timestamp_source")),
        )

    def to_dict(self) -> dict[str, Any]:
        self.__post_init__()
        return {
            "id": self.id,
            "image_path": self.image_path,
            "t_cam_to_world": self.t_cam_to_world,
            "t_base_to_world": self.t_base_to_world,
            "rail_pos_m": self.rail_pos_m,
            "intrinsics": self.intrinsics.to_dict() if self.intrinsics is not None else None,
            "pose_name": self.pose_name,
            "tcp": copy.deepcopy(self.tcp) if self.tcp is not None else None,
            "joints": self.joints,
            "pose_valid": self.pose_valid,
            "timestamp_source": self.timestamp_source,
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CaptureFrame):
            return NotImplemented
        return (
            self.id == other.id
            and self.image_path == other.image_path
            and self._t_cam_to_world == other._t_cam_to_world
            and self._t_base_to_world == other._t_base_to_world
            and self.rail_pos_m == other.rail_pos_m
            and self.intrinsics == other.intrinsics
            and self.pose_name == other.pose_name
            and self.tcp == other.tcp
            and self._joints == other._joints
            and self.pose_valid == other.pose_valid
            and self.timestamp_source == other.timestamp_source
        )

    def __repr__(self) -> str:
        return (
            f"CaptureFrame(id={self.id!r}, image_path={self.image_path!r}, "
            f"pose_name={self.pose_name!r}, pose_valid={self.pose_valid!r})"
        )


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
    robot_mount: RobotMountSpec | None = None
    rail_pos_m: float | None = None
    camera_intrinsics: CameraIntrinsics | None = None
    frames: list[CaptureFrame] = field(default_factory=list)
    table_checks: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        _reject_raw_sequence_types(self.table_z, "table_z")
        self.table_z = _finite_float(self.table_z, "table_z")
        self.robot_model = validate_id(self.robot_model, "robot_model")
        if self.scan_pose is not None and not isinstance(self.scan_pose, str):
            raise ValueError(f"scan_pose must be a string or None, got {type(self.scan_pose).__name__}")
        if self.snapshot_path is not None and not isinstance(self.snapshot_path, str):
            raise ValueError(f"snapshot_path must be a string or None, got {type(self.snapshot_path).__name__}")
        _reject_raw_sequence_types(self.objects, "CaptureBundle.objects")
        if not isinstance(self.objects, list):
            raise ValueError("CaptureBundle 'objects' must be a list")
        _reject_raw_sequence_types(self.views, "CaptureBundle.views")
        if not isinstance(self.views, list):
            raise ValueError("CaptureBundle 'views' must be a list")
        _reject_raw_sequence_types(self.failed_targets, "CaptureBundle.failed_targets")
        if not isinstance(self.failed_targets, list):
            raise ValueError("CaptureBundle 'failed_targets' must be a list")
        if self.robot_mount is not None:
            if isinstance(self.robot_mount, dict):
                self.robot_mount = RobotMountSpec.from_dict(self.robot_mount)
            elif isinstance(self.robot_mount, RobotMountSpec):
                self.robot_mount = RobotMountSpec.from_dict(self.robot_mount.to_dict())
            else:
                raise ValueError(f"robot_mount must be RobotMountSpec, got {type(self.robot_mount).__name__}")
        _reject_raw_sequence_types(self.rail_pos_m, "rail_pos_m")
        self.rail_pos_m = _opt_float(self.rail_pos_m, "rail_pos_m")
        if self.rail_pos_m is not None:
            if self.robot_mount is None or self.robot_mount.kind != "linear_rail":
                raise ValueError("rail_pos_m requires robot_mount with kind='linear_rail'")
            self.robot_mount.base_to_world_matrix(self.rail_pos_m)
        if self.camera_intrinsics is not None:
            if isinstance(self.camera_intrinsics, dict):
                self.camera_intrinsics = CameraIntrinsics.from_dict(self.camera_intrinsics)
            elif isinstance(self.camera_intrinsics, CameraIntrinsics):
                self.camera_intrinsics = CameraIntrinsics.from_dict(self.camera_intrinsics.to_dict())
            else:
                raise ValueError(
                    f"camera_intrinsics must be CameraIntrinsics, got {type(self.camera_intrinsics).__name__}"
                )
        _reject_raw_sequence_types(self.frames, "CaptureBundle.frames")
        if not isinstance(self.frames, list):
            raise ValueError("CaptureBundle 'frames' must be a list")
        validated_frames: list[CaptureFrame] = []
        seen_frame_ids: set[str] = set()
        for frame in self.frames:
            if isinstance(frame, dict):
                validated_frame = CaptureFrame.from_dict(frame)
            elif isinstance(frame, CaptureFrame):
                validated_frame = CaptureFrame.from_dict(frame.to_dict())
            else:
                raise ValueError(f"CaptureBundle 'frames' entries must be CaptureFrame, got {type(frame).__name__}")
            if validated_frame.id in seen_frame_ids:
                raise ValueError(f"Duplicate frame id {validated_frame.id!r} in CaptureBundle")
            seen_frame_ids.add(validated_frame.id)
            validated_frames.append(validated_frame)

        expected_b2w: np.ndarray = np.eye(4, dtype=np.float64)
        expected_rail_pos: float | None = None
        if self.robot_mount is not None:
            if self.robot_mount.kind == "linear_rail":
                expected_rail_pos = (
                    self.rail_pos_m if self.rail_pos_m is not None else self.robot_mount.initial_pos_m
                )
                expected_b2w = self.robot_mount.base_to_world_matrix(expected_rail_pos)
            else:
                expected_b2w = self.robot_mount.base_to_world_matrix(None)

        for validated_frame in validated_frames:
            if self.robot_mount is None or self.robot_mount.kind != "linear_rail":
                if validated_frame.rail_pos_m is not None:
                    raise ValueError(
                        f"Frame {validated_frame.id!r} specifies rail_pos_m={validated_frame.rail_pos_m} "
                        f"without a linear_rail robot_mount"
                    )
            else:
                if validated_frame.rail_pos_m is not None:
                    self.robot_mount.base_to_world_matrix(validated_frame.rail_pos_m)
                    assert expected_rail_pos is not None
                    if abs(validated_frame.rail_pos_m - expected_rail_pos) > 1e-6:
                        raise ValueError(
                            f"Frame {validated_frame.id!r} rail_pos_m={validated_frame.rail_pos_m} "
                            f"conflicts with bundle rail_pos_m={expected_rail_pos}"
                        )
            if validated_frame.t_base_to_world is not None:
                if not np.allclose(
                    np.asarray(validated_frame.t_base_to_world, dtype=np.float64),
                    expected_b2w,
                    rtol=0.0,
                    atol=1e-4,
                ):
                    raise ValueError(
                        f"Frame {validated_frame.id!r} t_base_to_world conflicts with bundle robot_mount"
                    )

        self.frames = validated_frames
        _reject_raw_sequence_types(self.table_checks, "CaptureBundle.table_checks")
        if not isinstance(self.table_checks, list) or not all(isinstance(tc, dict) for tc in self.table_checks):
            raise ValueError("CaptureBundle 'table_checks' must be a list of dicts")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CaptureBundle:
        if not isinstance(raw, dict):
            raise ValueError("CaptureBundle must be a JSON object")
        raw_objects = raw.get("objects", [])
        _reject_raw_sequence_types(raw_objects, "CaptureBundle.objects")
        if not isinstance(raw_objects, list):
            raise ValueError("CaptureBundle 'objects' must be a list")
        raw_views = raw.get("views", [])
        _reject_raw_sequence_types(raw_views, "CaptureBundle.views")
        if not isinstance(raw_views, list):
            raise ValueError("CaptureBundle 'views' must be a list")
        table_check = raw.get("table_check", {})
        if not isinstance(table_check, dict):
            raise ValueError("CaptureBundle 'table_check' must be an object")
        raw_failed = raw.get("failed_targets", [])
        if raw_failed is None:
            raw_failed = []
        _reject_raw_sequence_types(raw_failed, "CaptureBundle.failed_targets")
        if not isinstance(raw_failed, list):
            raise ValueError("CaptureBundle 'failed_targets' must be a list")
        raw_robot_model = raw.get("robot_model")
        robot_model = "b601dm" if raw_robot_model is None else raw_robot_model
        raw_mount = raw.get("robot_mount")
        raw_intrinsics = raw.get("camera_intrinsics")
        raw_frames = raw.get("frames", [])
        if raw_frames is None:
            raw_frames = []
        _reject_raw_sequence_types(raw_frames, "CaptureBundle.frames")
        if not isinstance(raw_frames, list):
            raise ValueError("CaptureBundle 'frames' must be a list")
        raw_table_checks = raw.get("table_checks", [])
        if raw_table_checks is None:
            raw_table_checks = []
        _reject_raw_sequence_types(raw_table_checks, "CaptureBundle.table_checks")
        if not isinstance(raw_table_checks, list) or not all(isinstance(tc, dict) for tc in raw_table_checks):
            raise ValueError("CaptureBundle 'table_checks' must be a list of objects")
        raw_rail_pos = raw.get("rail_pos_m")
        _reject_raw_sequence_types(raw_rail_pos, "CaptureBundle.rail_pos_m")
        raw_table_z = raw.get("table_z", 0.0)
        _reject_raw_sequence_types(raw_table_z, "CaptureBundle.table_z")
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
            robot_mount=RobotMountSpec.from_dict(raw_mount) if raw_mount is not None else None,
            rail_pos_m=raw.get("rail_pos_m"),
            camera_intrinsics=CameraIntrinsics.from_dict(raw_intrinsics) if raw_intrinsics is not None else None,
            frames=[CaptureFrame.from_dict(f) for f in raw_frames],
            table_checks=[dict(tc) for tc in raw_table_checks],
        )

    def to_dict(self) -> dict[str, Any]:
        self.__post_init__()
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
        if self.robot_mount is not None:
            out["robot_mount"] = self.robot_mount.to_dict()
        if self.rail_pos_m is not None:
            out["rail_pos_m"] = self.rail_pos_m
        if self.camera_intrinsics is not None:
            out["camera_intrinsics"] = self.camera_intrinsics.to_dict()
        if self.frames:
            out["frames"] = [f.to_dict() for f in self.frames]
        if self.table_checks:
            out["table_checks"] = [dict(tc) for tc in self.table_checks]
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> CaptureBundle:
        return cls.from_dict(read_json_bounded(path))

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

    robot_spec: SceneRobotSpec
    if parsed_bundle.robot_mount is not None:
        mount = RobotMountSpec.from_dict(parsed_bundle.robot_mount.to_dict())
        if mount.kind == "linear_rail" and parsed_bundle.rail_pos_m is not None:
            mount = RobotMountSpec(
                kind=mount.kind,
                origin_pose=list(mount.origin_pose),
                axis=list(mount.axis),
                range_m=list(mount.range_m),
                initial_pos_m=parsed_bundle.rail_pos_m,
            )
        robot_spec = SceneRobotSpec(
            id="arm",
            model=parsed_bundle.robot_model,
            base_pose=list(mount.origin_pose),
            mount=mount,
        )
    else:
        robot_spec = SceneRobotSpec(id="arm", model=parsed_bundle.robot_model)

    return SceneSpec(
        id=validated_scene_id,
        name=validated_scene_id.replace("_", " ").title(),
        description="Generated from real2sim multi-view capture bundle.",
        table_z=table_z,
        robots=[robot_spec],
        objects=objects,
    )
