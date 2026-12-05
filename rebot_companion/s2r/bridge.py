"""Bidirectional dataset format bridge between Sim ``.npz`` demos and LeRobot v3.0.

Zero new dependencies: uses Python stdlib, ``numpy``, lazy ``av`` / ``pyarrow``
(``--extra record``), and existing ``rebot_companion`` primitives.
"""

from __future__ import annotations

from ._common import BRIDGE_FORMAT, S2RBridgeError, _atomic_stage, _RunningStats
from .images import _resolve_image_spec, center_crop_resize_rgb
from .lerobot_read import lerobot_to_npz
from .lerobot_write import detect_direction, npz_to_lerobot
from .profiles import PROFILES, ProfileSpec, check_joint_order, load_profile_json, resolve_profile
from .resample import _convert_rows_to_rad, _resample_episode, _resolve_unit_bounds

__all__ = [
    "BRIDGE_FORMAT",
    "PROFILES",
    "ProfileSpec",
    "S2RBridgeError",
    "_RunningStats",
    "_atomic_stage",
    "_convert_rows_to_rad",
    "_resample_episode",
    "_resolve_image_spec",
    "_resolve_unit_bounds",
    "center_crop_resize_rgb",
    "check_joint_order",
    "detect_direction",
    "lerobot_to_npz",
    "load_profile_json",
    "npz_to_lerobot",
    "resolve_profile",
]
