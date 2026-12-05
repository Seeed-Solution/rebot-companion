"""reBot arm SDK core: standard library only, Python >= 3.8.

Runs unchanged on a PC (arm over the network) and on the reCamera itself (127.0.0.1).
"""

from .arm import Arm
from .client import (
    ActionResult,
    ActionStatus,
    ActiveTool,
    ArmdClient,
    ArmObservation,
    ArmSession,
    ArmStatus,
    GripperStatus,
    JointLimit,
    ObservationSchema,
    PolicyHandle,
    SafeExitOutcome,
    TcpPose,
)
from .detection import Detection, DetectionClient, parse_detections
from .errors import (
    ActionFailed,
    ArmCommandRejected,
    ArmConnectionError,
    ArmdError,
    ArmdRestarted,
    ArmFaultError,
    DetectorUnavailable,
    GuardTimeout,
    LeaseError,
    MotionTimeout,
    ObservationUnavailable,
    OperatorRequired,
    RebotError,
    ServoJumpError,
    ServoRejected,
    UnloadFailed,
    UnsupportedError,
)
from .grasp_search import GraspSearchDryRunResult, GraspSearchResult
from .measure import MeasuredObject, MeasureResult, MultiViewObject, MultiViewResult
from .session_evidence import EvidenceEvent, SessionControlSnapshot, SessionEvidenceStore
from .teach import Recording, SequenceResult

__all__ = [
    "Arm",
    "ArmdClient",
    "ArmSession",
    "ArmStatus",
    "ArmObservation",
    "TcpPose",
    "GripperStatus",
    "ActionStatus",
    "ActionResult",
    "PolicyHandle",
    "ObservationSchema",
    "ActiveTool",
    "JointLimit",
    "SafeExitOutcome",
    "Detection",
    "DetectionClient",
    "parse_detections",
    "RebotError",
    "ArmdError",
    "ArmConnectionError",
    "ArmdRestarted",
    "UnsupportedError",
    "LeaseError",
    "ArmCommandRejected",
    "ServoRejected",
    "ArmFaultError",
    "MotionTimeout",
    "ActionFailed",
    "ServoJumpError",
    "UnloadFailed",
    "DetectorUnavailable",
    "ObservationUnavailable",
    "GuardTimeout",
    "OperatorRequired",
    "SequenceResult",
    "Recording",
    "GraspSearchResult",
    "GraspSearchDryRunResult",
    "MeasureResult",
    "MeasuredObject",
    "MultiViewResult",
    "MultiViewObject",
    "EvidenceEvent",
    "SessionControlSnapshot",
    "SessionEvidenceStore",
]
