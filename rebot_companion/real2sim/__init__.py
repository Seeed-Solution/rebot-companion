"""Real-to-Sim asset conversion, scene specification, MuJoCo compilation, and verification."""

from __future__ import annotations

from .bev import build_metric_bev
from .camera_parity import CAMERA_PARITY_SCHEMA, CameraParityError, run_camera_parity
from .compile_mujoco import (
    build_standalone_verify_xml,
    compile_mujoco_scene_pack,
    opencv_cam_to_mujoco_pos_xyaxes,
    validate_xml_safe,
)
from .latency_probe import (
    LatencyProbeError,
    LatencyReport,
    LatencySample,
    analyze_latency_pairs,
    load_and_analyze_latency_pairs,
    pair_onset_and_ready_edges,
)
from .model_input_parity import ModelInputParityResult, compare_model_input_paths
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
from .verify import BodyVerifyResult, VerifyReport, compose_overlay_and_compare, verify_scene_pack

__all__ = [
    "AssetMeta",
    "BodyVerifyResult",
    "CAMERA_PARITY_SCHEMA",
    "CameraIntrinsics",
    "CameraParityError",
    "CaptureBundle",
    "CaptureEntry",
    "CaptureFrame",
    "LatencyProbeError",
    "LatencyReport",
    "LatencySample",
    "MATERIAL_DENSITY_KG_M3",
    "ModelInputParityResult",
    "RobotMountSpec",
    "SceneObjectSpec",
    "SceneRobotSpec",
    "SceneSpec",
    "VerifyReport",
    "analyze_latency_pairs",
    "build_metric_bev",
    "build_standalone_verify_xml",
    "capture_bundle_to_scene_spec",
    "compare_model_input_paths",
    "compile_mujoco_scene_pack",
    "compose_overlay_and_compare",
    "load_and_analyze_latency_pairs",
    "opencv_cam_to_mujoco_pos_xyaxes",
    "pair_onset_and_ready_edges",
    "run_camera_parity",
    "scan_to_sim_asset",
    "validate_se3_matrix",
    "validate_xml_safe",
    "verify_scene_pack",
]
