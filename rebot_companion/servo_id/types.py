"""Data types, constants, and errors for host-side servo identification."""

from __future__ import annotations

from collections import namedtuple
from dataclasses import asdict, dataclass, field
from typing import Any

MIN_AMPLITUDE_RAD, MAX_AMPLITUDE_RAD, DEFAULT_AMPLITUDE_RAD = 0.005, 0.05, 0.02
MIN_REPEATS, MAX_REPEATS, DEFAULT_REPEATS = 1, 5, 2
MIN_SPEED_SCALE, MAX_SPEED_SCALE, DM_MAX_SPEED_SCALE = 0.05, 0.30, 0.10
MIN_SETTLE_S, MAX_SETTLE_S, DEFAULT_SETTLE_S = 0.2, 5.0, 1.5
B601DM_DEFAULT_AXES: tuple[int, ...] = (0, 1, 2, 3, 5)
SO_ARM101_DEFAULT_AXES: tuple[int, ...] = (0, 1, 2, 3, 4)
HARD_EXCLUDED_AXES: dict[str, dict[int, str]] = {
    "rebot_b601dm": {4: "J5 cable"},
    "b601dm": {4: "J5 cable"},
}
MAX_FIT_DELAY_TICKS = 10
DELAY_UNCERTAINTY_MAX_PERIODS = 2.0
REPEATABILITY_TAU_MAX_SPREAD = 0.25
LAG_HOLD_FRAC, LAG_MARGIN_RAD, FEETECH_SERVED_PERIOD_S = 1.0, 0.005, 0.04
DEFAULT_MAX_RX_AGE_S = 0.20

CODE_INSUFFICIENT_EXCITATION = "INSUFFICIENT_EXCITATION"
CODE_POOR_FIT = "POOR_FIT"
CODE_NON_REPEATABLE = "NON_REPEATABLE"
CODE_UNIDENTIFIABLE_DELAY = "UNIDENTIFIABLE_DELAY"
CODE_FEEDBACK_CAPTURE_INCOMPLETE = "FEEDBACK_CAPTURE_INCOMPLETE"


class ServoIdError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code, self.message = code, message


class PreflightError(ServoIdError): ...


class AbortError(ServoIdError): ...


@dataclass
class ServoIdConfig:
    host: str = "127.0.0.1"
    port: int | None = None
    axes: list[str | int] | None = None
    amplitude_rad: float | None = None
    repeats: int = DEFAULT_REPEATS
    speed_scale: float | None = None
    settle_s: float = DEFAULT_SETTLE_S
    pre_roll_s: float = 0.5
    post_roll_s: float = 0.5
    obs_hz: int = 50
    pose: str | None = None
    i_am_at_the_arm: bool = False
    profile_path: str | None = None
    dataset: str | None = None
    output_path: str | None = None
    operator_pin: str | None = None
    operator_token: str | None = None
    allow_insecure_auth: bool | None = None


EffectiveLagBaseline = namedtuple(
    "EffectiveLagBaseline",
    "source tau_s dead_band_rad feedback_age_s served_period_s servo_max_lead_rad max_velocity model_rev",
    defaults=(None,),
)
PreflightPlan = namedtuple(
    "PreflightPlan",
    "profile_id follower dof arm_dof arm_joints gripper_joint joint_names axes amplitude_rad "
    "repeats diagnostic_only speed_scale settle_s pre_roll_s post_roll_s tick_period_s "
    "served_period_s following_error_max_rad off_axis_tol_rad baseline_lag baseline_reason "
    "start_pose start_target start_tols start_max_total_dev joint_bounds warnings max_feedback_age_s",
    defaults=(DEFAULT_MAX_RX_AGE_S,),
)
DecodedEpisode = namedtuple(
    "DecodedEpisode",
    "timestamps state action release_seq fb_rx_t fb_seq v2a_columns_present metadata cmd_submit_t",
    defaults=(None, None, None, (), {}, None),
)
AxisCaptureAudit = namedtuple(
    "AxisCaptureAudit",
    "joint timing_evidence capture_complete issues fresh_samples period_p50_s period_p95_s "
    "feedback_hold_ticks cmd_time_source",
    defaults=("timestamp",),
)
TrialSegment = namedtuple(
    "TrialSegment",
    "joint kind repeat baseline_rad target_rad start_idx end_idx motion_end_idx",
)


@dataclass
class TrialFitSummary:
    repeat: int
    kind: str
    start_idx: int
    end_idx: int
    tau_s: float | None
    delay_ticks: int | None
    rms_rad: float | None


@dataclass
class JointFitResult:
    joint_index: int
    joint_name: str
    status: str
    timing_evidence: str
    quality_codes: list[str] = field(default_factory=list)
    tau_s: float | None = None
    tau_trials_s: list[float] = field(default_factory=list)
    tau_spread_ratio: float | None = None
    delay_s: float | None = None
    delay_ticks: int | None = None
    delay_uncertainty_s: float | None = None
    delay_interval_ticks: tuple[int, int] | None = None
    dead_band_rad: float | None = None
    break_away_rad: float | None = None
    held_out_rms_rad: float | None = None
    capture_complete: bool = True
    capture_issues: list[str] = field(default_factory=list)
    trials: list[TrialFitSummary] = field(default_factory=list)
    episode_id: str | None = None
    cmd_time_source: str = "timestamp"


@dataclass
class ServoIdProposal:
    jog_lag: dict[str, Any]
    derived_caps: dict[str, Any]
    existing_jog_lag: dict[str, Any]
    existing_derived_caps: dict[str, Any]
    baseline_source: str
    model_rev: str | None
    timing_evidence: str
    tick_period_s: float
    served_period_s: float
    partial_axes: bool
    identified_axes: list[int]
    refused_axes: list[int]
    untested_axes: list[int]
    rounding_notes: str
    cmd_time_source: str = "timestamp"


@dataclass
class ServoIdReport:
    complete: bool
    abort_code: str | None = None
    abort_reason: str | None = None
    timing_evidence: str = "weak"
    profile_id: str | None = None
    follower: str | None = None
    tick_period_s: float | None = None
    diagnostic_only: bool = False
    final_torqued: bool | None = None
    exit_state: str | None = None
    start_pose: str | None = None
    warnings: list[str] = field(default_factory=list)
    joints: list[JointFitResult] = field(default_factory=list)
    lag_validation_error: str | None = None
    proposal: ServoIdProposal | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
