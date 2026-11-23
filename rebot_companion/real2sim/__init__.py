"""Real-to-Sim asset conversion, scene specification, MuJoCo compilation, and verification."""

from __future__ import annotations

from .compile_mujoco import build_standalone_verify_xml, compile_mujoco_scene_pack
from .scan2sim import MATERIAL_DENSITY_KG_M3, scan_to_sim_asset
from .spec import (
    AssetMeta,
    CameraIntrinsics,
    CaptureBundle,
    CaptureEntry,
    CaptureFrame,
    RobotMountSpec,
    SceneObjectSpec,
    SceneRobotSpec,
    SceneSpec,
    capture_bundle_to_scene_spec,
    validate_se3_matrix,
)
from .verify import BodyVerifyResult, VerifyReport, verify_scene_pack

__all__ = [
    "AssetMeta",
    "BodyVerifyResult",
    "CameraIntrinsics",
    "CaptureBundle",
    "CaptureEntry",
    "CaptureFrame",
    "MATERIAL_DENSITY_KG_M3",
    "RobotMountSpec",
    "SceneObjectSpec",
    "SceneRobotSpec",
    "SceneSpec",
    "VerifyReport",
    "build_standalone_verify_xml",
    "capture_bundle_to_scene_spec",
    "compile_mujoco_scene_pack",
    "scan_to_sim_asset",
    "validate_se3_matrix",
    "verify_scene_pack",
]
