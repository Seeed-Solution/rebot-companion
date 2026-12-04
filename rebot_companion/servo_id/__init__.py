"""Host-side servo identification package (excite, record, fit, propose ``jog_lag``)."""

from .fit import estimate_encoder_quantum, fit_joint_episode, segment_recorded_trials
from .parquet_io import V2A_COLUMNS, audit_axis_capture, decode_episode_parquet
from .preflight import run_preflight
from .proposal import (
    build_proposal,
    derive_joint_lag_cap,
    resolve_baseline_fallback,
    resolve_baseline_from_kinematics,
)
from .runner import run_servo_id
from .types import AbortError, PreflightError, ServoIdConfig, ServoIdError, ServoIdReport

__all__ = [
    "V2A_COLUMNS", "AbortError", "PreflightError", "ServoIdConfig", "ServoIdError", "ServoIdReport",
    "audit_axis_capture", "build_proposal", "decode_episode_parquet", "derive_joint_lag_cap",
    "estimate_encoder_quantum", "fit_joint_episode", "resolve_baseline_fallback",
    "resolve_baseline_from_kinematics", "run_preflight", "run_servo_id", "segment_recorded_trials",
]
