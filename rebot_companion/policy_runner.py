"""Run a policy on the reBot arm through armd's servo stream (``rebot-policy``).

The runner builds each observation the way ``rebot-record`` writes a dataset row
(:mod:`rebot_companion.lerobot_recorder`), asks the policy for the next joint target and streams
targets to armd as servo frames. armd's servo guard (speed cap, lead cap, blocked hold, collision
hold, faults) applies unchanged; the runner adds its own lead clip and stops on every guard event.

Observation (keys and units as in the dataset):

* ``observation.state`` = ``positions`` (7: joints 1..6 + gripper, rad, float32)
* ``observation.velocity`` = ``velocities``, ``observation.effort`` = ``torques`` when the policy
  lists them as inputs (``rebot-record --extras``)
* ``observation.images.<key>`` = the newest decoded reCamera frame, RGB uint8 (H, W, 3), resized
  with PyAV to the policy's input size. The recorder scales with the same PyAV call before encoding
  the mp4, so the only difference to a training frame is the video codec's loss.

The action (7 values) is the joint target: ``commanded_positions`` in the recorded data.

Timing: policy steps run at ``fps`` (default: the dataset's fps for ``replay``, the fps in a learned
policy's ``train_config.json`` or its training dataset, which is required otherwise; 30 for ``sine``) on the
main thread. A sender thread streams servo frames at ``servo_hz`` (default 50 Hz, armd's control
rate): when a policy step publishes a target, the sender interpolates linearly from the frame it
last sent to the new target over one policy period, then holds the target. When the policy ends
(end of a replay, ``max_steps``) the stream continues until the last segment has reached its target,
plus one policy period. Every frame is clipped
to the joint limits and, for joints 1..6, to ``measured +- 0.95 x servo_max_lead_rad`` (schema
field, default 0.2 rad), so armd's lead cap does not have to act.

Stop conditions: E-stop, Fault, collision hold, servo ``blocked`` hold, torque off, lease loss,
servo rejection, connection loss, policy stall (no new target for ``stall_s``), stale camera frame,
non-finite or wrong-sized action, end of a replayed episode, ``max_steps``, ``max_seconds``,
Ctrl-C / SIGTERM.
After a stop the stream ends, the arm holds (``motion/stop``) and parks (``unload``) unless
``park=False`` or armd cannot park (Fault, E-stop, collision hold, lease lost).

Policies (``--policy``):

* ``replay:<dataset root>:<episode>``: the ``action`` column of a recorded episode (pyarrow).
* ``sine:<joint>:<amp rad>:<period s>``: ``start + amp * sin(2 pi t / period)`` on one joint
  (1..7 or a joint name); ``amp`` <= 0.5 rad.
* ``onnx:<dir>`` or local directory containing ``policy.json``: an ONNX policy package
  (``rebot-onnx-policy/v1``) driven by ``onnxruntime``.
* anything else: a LeRobot pretrained policy directory or Hub repo id (``PreTrainedConfig`` /
  ``PreTrainedPolicy.from_pretrained``, the saved pre/post-processors, ``predict_action``).
  Needs ``torch`` and ``lerobot`` 0.6.1 / 0.7.0 (Python >= 3.12), which are not dependencies of this package;
  e.g. ``uv run --python 3.12 --with 'lerobot[dataset]' rebot-policy ...``. Imported only for this case.

A ``scripted:`` prefix on ``replay:`` / ``sine:`` is accepted. When armd's follower is not ``mock``
or ``sim`` (``GET /api/v1/safety/describe`` ``device.follower``, unknown on armd without
``safety_describe``), the run needs ``operator_present=True`` (CLI ``--i-am-at-the-arm``).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import math
import os
import queue
import re
import signal
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rebot import _ws
from rebot.client import ArmdClient, ArmSession, ArmStatus, ObservationSchema
from rebot.errors import (
    ArmConnectionError,
    LeaseError,
    RebotError,
    ServoRejected,
    format_command_rejection,
)

from . import units
from .embedding_publisher import (
    EmbeddingError,
    EmbeddingPublisher,
    EmbeddingStaleError,
    assemble_embedding_input,
)
from .lerobot_recorder import EXTRAS, JOINT_NAMES, armd_url
from .onnx_policy import (
    TOP1_BOX_NORM_V1_LAYOUT,
    VIDEO_EMBEDDING_SOURCE,
    OnnxPolicyManifest,
    allowed_concrete_action_shapes,
    canonical_robot_id,
    format_expected_action_shapes,
    is_compatible_onnx_action_shape,
    is_unflattened_chunk_onnx_shape,
    validate_chunking_horizon,
    validate_execution_contract,
    validate_image_spec,
    validate_normalization_stats,
)
from .release_gate import (
    EMPTY_CALIBRATION_DIGEST,
    SHADOW_EVIDENCE_SCHEMA_VERSION,
    PolicyGateError,
    ReleaseGate,
    ReleaseGateError,
    RunnerError,
    _resolve_policy_dir_files,
    compute_policy_bundle_digest_bytes,
    load_immutable_onnx_snapshot,
    load_release_gate,
    reject_external_onnx_data,
    verify_release_gate,
)
from .rmlp_export import eval_rmlp_numpy, validate_rmlp_against_manifest

log = logging.getLogger("rebot_companion.policy_runner")

SIM_FOLLOWERS = ("mock", "sim")
DEFAULT_LEAD_RAD = 0.2  # armd's servo_max_lead_rad default (control_safety_contract.md)
LEAD_FRACTION = 0.95  # clip inside armd's lead: the observation the clip uses is a few ms old
LIMIT_MARGIN = 1e-3  # rad inside the joint limits
DEFAULT_MAX_VELOCITY_RAD_S = 0.6  # conservative fallback when schema omits max_velocity
WARMUP_TIMEOUT_S = 120.0  # first inference (model load, CUDA init) before the stream starts
SEND_TIMEOUT_S = 1.0  # bound on one blocking WebSocket send (servo frame)
MIN_POLICY_INPUT_AGE_MS = 50
MAX_POLICY_INPUT_AGE_MS = 200
STATE_KEY = "observation.state"


def max_policy_input_age_ms(fps: float) -> int:
    """Largest age (ms) of the joint observation behind a fresh policy step: ``clamp(round(2000/fps), 50, 200)``."""
    if not math.isfinite(fps) or fps <= 0.0:
        return MAX_POLICY_INPUT_AGE_MS
    return max(MIN_POLICY_INPUT_AGE_MS, min(MAX_POLICY_INPUT_AGE_MS, int(round(2000.0 / float(fps)))))


def max_cached_chunk_source_age_ms(fps: float, replan_every: int) -> int:
    """Largest age (ms) of the source observation behind a cached chunk slot."""
    base = max_policy_input_age_ms(fps)
    if not math.isfinite(fps) or fps <= 0.0:
        return base
    horizon_ms = int(max(0.0, round(float(replan_every) * (1000.0 / float(fps)))))
    return base + horizon_ms


def _elapsed_period(now_s: float, origin_s: float, period_s: float) -> int:
    """Floor elapsed control periods ``floor((now_s - origin_s) / period_s)`` using nanosecond integer math."""
    period_ns = max(1, int(round(float(period_s) * 1_000_000_000.0)))
    elapsed_ns = max(0, int(round((float(now_s) - float(origin_s)) * 1_000_000_000.0)))
    return elapsed_ns // period_ns


def _policy_chunk_size(policy: Any) -> int:
    raw = getattr(policy, "chunk_size", 1)
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else 1


def _policy_replan_every(policy: Any) -> int:
    raw = getattr(policy, "replan_every", None)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return _policy_chunk_size(policy)
EMBEDDING_KEY = "observation.embedding"
VISION_KEY = "observation.vision"
EXTRA_KEYS = dict(EXTRAS.values())  # dataset key -> ArmStatus attribute, as rebot-record writes them
ROBOT_TYPE = "rebot_b601_dm"


def _positive(name: str, value: Any) -> float:
    """``value`` as a finite float > 0, else ValueError naming the parameter."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}") from None
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return v


def _non_negative(name: str, value: Any) -> float:
    """``value`` as a finite float >= 0, else ValueError naming the parameter."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}") from None
    if not math.isfinite(v) or v < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return v


def _bounded_float(name: str, value: Any, lo: float, hi: float, *, lo_inclusive: bool = True) -> float:
    """``value`` as a finite float within ``[lo, hi]`` (or ``(lo, hi]``), else ValueError."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number, got {value!r}") from None
    in_lo = v >= lo if lo_inclusive else v > lo
    if not math.isfinite(v) or not (in_lo and v <= hi):
        bracket = "[" if lo_inclusive else "("
        raise ValueError(f"{name} must be in {bracket}{lo:g}, {hi:g}], got {value!r}")
    return v


# --------------------------------------------------------------------------- policies


class Policy:
    """``select(obs, step, t)`` returns the next 7 joint targets, or None when the policy is finished.

    ``inputs``: observation keys the policy reads; ``image_key`` / ``image_size`` (H, W) name the
    camera input (None: no camera). ``fps``: the rate the policy was made for (None: unknown, the
    runner then needs an explicit ``fps``); scripted policies default to 30.
    """

    name = "policy"
    source = ""  # where a learned policy was loaded from (local directory / Hugging Face Hub)
    fps: int | None = 30
    fps_problem = ""  # why fps is None (shown when the runner asks for an explicit fps)
    inputs: tuple[str, ...] = (STATE_KEY,)
    image_key: str | None = None
    image_size: tuple[int, int] | None = None
    warmup = False  # run one inference before the stream starts (first-call latency)
    # set by the runner: the inference thread of the last run. While it is alive (a call abandoned after
    # a stall or the deadline is still inside select) the policy cannot be used by another run.
    _inference_thread: threading.Thread | None = None

    def reset(self) -> None:
        pass

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        raise NotImplementedError


class ReplayPolicy(Policy):
    """Plays the ``action`` column of one episode of a LeRobot v3.0 dataset."""

    def __init__(self, root: str | Path, episode: int) -> None:
        import pyarrow.parquet as pq

        root = Path(root)
        info = json.loads((root / "meta" / "info.json").read_text())
        if "stats" not in info:
            for stats_file in (root / "meta" / "stats.json", root / "stats.json"):
                if stats_file.is_file():
                    try:
                        stats_data = json.loads(stats_file.read_text())
                        if isinstance(stats_data, dict):
                            info["stats"] = stats_data
                            break
                    except Exception as exc:
                        log.warning("failed to read %s: %s", stats_file, exc)
        self.fps = int(info["fps"])
        rows = []
        for f in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
            rows += pq.read_table(f, columns=["episode_index", "data/chunk_index", "data/file_index"]).to_pylist()
        row = next((r for r in rows if r["episode_index"] == episode), None)
        if row is None:
            raise RunnerError(f"episode {episode} not in {root} (episodes: {[r['episode_index'] for r in rows]})")
        path = self._data_file(root, info, row)
        data = pq.read_table(path, columns=["episode_index", "action"]).to_pydict()
        actions = [a for e, a in zip(data["episode_index"], data["action"]) if e == episode]
        if not actions:
            raise RunnerError(f"episode {episode} has no rows in {path}")
        self.actions = np.asarray(actions, dtype=np.float64)
        self.action_dim = int(self.actions.shape[1])
        self.info = info
        self.unit_mode = info.get("unit_mode")
        self.name = f"replay:{root}:{episode}"

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        return self.actions[step] if step < len(self.actions) else None

    @staticmethod
    def _data_file(root: Path, info: dict, row: dict) -> Path:
        """The episode's data file from ``info.json`` ``data_path``; it must resolve inside the dataset root."""
        template = info.get("data_path")
        if not isinstance(template, str) or not template:
            raise RunnerError(f"{root / 'meta' / 'info.json'} has no data_path")
        try:
            rel = template.format(chunk_index=int(row["data/chunk_index"]), file_index=int(row["data/file_index"]))
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise RunnerError(f"info.json data_path {template!r} cannot be resolved: {exc!r}") from None
        base = root.resolve()
        path = (base / rel).resolve()
        if not path.is_relative_to(base):
            raise RunnerError(f"info.json data_path {template!r} resolves to {path}, outside the dataset {base}")
        return path


class SinePolicy(Policy):
    """``start + amp * sin(2 pi t / period)`` on one joint; the other joints hold their start position."""

    def __init__(self, joint: int | str, amp: float, period: float, target_joint: str | int | None = None) -> None:
        if not 0 < amp <= 0.5:
            raise ValueError("amp must be in (0, 0.5] rad")
        if period < 0.5:
            raise ValueError("period must be >= 0.5 s")

        self.amp, self.period = float(amp), float(period)
        self._start: np.ndarray | None = None

        if isinstance(joint, str):
            self.target_joint: str | int = joint
            if joint.isdigit():
                val = int(joint)
                if not 1 <= val <= len(JOINT_NAMES):
                    raise ValueError(f"joint must be 1..{len(JOINT_NAMES)} or one of {JOINT_NAMES}")
                self.joint = val - 1
            elif joint == "gripper":
                self.joint = 6
            elif joint in JOINT_NAMES:
                self.joint = JOINT_NAMES.index(joint)
            else:
                if not joint.isidentifier():
                    raise ValueError(f"invalid joint specification {joint!r}")
                self.joint = -1
        else:
            if not 0 <= joint < len(JOINT_NAMES):
                raise ValueError(f"joint must be 1..{len(JOINT_NAMES)} or one of {JOINT_NAMES}")
            self.joint = int(joint)
            self.target_joint = target_joint if target_joint is not None else (self.joint + 1)

        name_target = (
            str(self.target_joint)
            if not isinstance(self.target_joint, int)
            else (JOINT_NAMES[self.joint] if 0 <= self.joint < len(JOINT_NAMES) else str(self.target_joint))
        )
        self.name = f"sine:{name_target}:{self.amp:g}:{self.period:g}"

    def reset(self) -> None:
        self._start = None

    def bind_schema(self, schema: ObservationSchema) -> None:
        """Resolve symbolic joint names and validate joint target against arm schema."""
        dof = schema.dof
        gripper_joint = schema.gripper_joint
        joint_names = list(schema.joint_names) if schema.joint_names else []

        if self.target_joint == "gripper":
            if gripper_joint is None:
                raise RunnerError("sine:gripper specified but arm has no gripper joint in schema")
            if not 0 <= gripper_joint < dof:
                raise RunnerError(f"schema gripper_joint {gripper_joint} out of range for dof {dof}")
            self.joint = gripper_joint
            return

        if isinstance(self.target_joint, str) and not self.target_joint.isdigit():
            target = self.target_joint
            if joint_names:
                if target in joint_names:
                    self.joint = joint_names.index(target)
                else:
                    raise RunnerError(f"unknown joint name {target!r} in sine policy (schema joints: {joint_names})")
            elif target in JOINT_NAMES:
                idx = JOINT_NAMES.index(target)
                if idx >= dof or (gripper_joint is not None and idx == gripper_joint):
                    raise RunnerError(
                        f"unknown joint name {target!r} in sine policy (schema joints: {JOINT_NAMES[:dof]})"
                    )
                self.joint = idx
            else:
                raise RunnerError(f"unknown joint name {target!r} in sine policy (schema joints: {JOINT_NAMES[:dof]})")
            return

        # 1-based integer or 0-based joint index
        if self.joint < 0 or self.joint >= dof:
            one_based = self.joint + 1 if self.joint >= 0 else self.target_joint
            raise RunnerError(f"sine policy joint index {one_based} exceeds arm DOF {dof}")

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        if self._start is None:
            self._start = np.asarray(obs[STATE_KEY], dtype=np.float64).copy()
        out = self._start.copy()
        if not 0 <= self.joint < len(out):
            raise RunnerError(f"sine policy joint {self.joint} out of bounds for state dim {len(out)}")
        out[self.joint] += self.amp * math.sin(2 * math.pi * t / self.period)
        return out


class LeRobotPolicy(Policy):
    """A LeRobot ``PreTrainedPolicy`` with its saved pre/post-processors (lerobot 0.6.1 / 0.7.0 API)."""

    warmup = True

    def __init__(self, path: str, device: str | None = None, task: str = "") -> None:
        try:
            import torch
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.configs.types import FeatureType
            from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        except ImportError as exc:
            raise RunnerError(
                "learned policies need torch and lerobot in this Python (>= 3.12), e.g. "
                f"uv run --python 3.12 --with 'lerobot[dataset]' rebot-policy ...: {exc}"
            ) from exc
        try:
            from lerobot.common.control_utils import predict_action  # 0.6.1, 0.7.0
        except ImportError:  # pragma: no cover - older layout
            from lerobot.utils.control_utils import predict_action

        self._torch, self._predict = torch, predict_action
        local = Path(path).expanduser()
        if local.is_dir():
            path = str(local)
            self.source = f"local directory {local.resolve()}"
        elif path.startswith(("/", ".", "~")) or path.count("/") > 1:
            raise RunnerError(f"policy directory {path} does not exist")
        else:
            self.source = f"Hugging Face Hub repo {path}"
        log.info("loading policy from %s", self.source)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_path = path
        cfg.device = device
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.device = torch.device(device)
        self.task = task
        self.name = f"lerobot:{cfg.type}:{path}"
        inputs = dict(cfg.input_features or {})
        visual = [k for k, v in inputs.items() if v.type == FeatureType.VISUAL]
        if len(visual) > 1:
            raise RunnerError(f"policy expects {len(visual)} cameras {visual}; rebot-policy feeds one")
        unsupported = [k for k in inputs if k not in visual and k != STATE_KEY and k not in EXTRA_KEYS]
        if unsupported:
            raise RunnerError(f"policy inputs {unsupported} are not produced by rebot-policy")
        if visual:
            self.image_key = visual[0]
            _, h, w = inputs[self.image_key].shape
            self.image_size = (int(h), int(w))
        self.inputs = tuple(inputs)
        self.info = pretrained_info(path)
        try:
            found = pretrained_fps(path)
        except ValueError as exc:
            found, self.fps_problem = None, str(exc)
            log.warning("policy fps unknown: %s", exc)
        else:
            self.fps_problem = "" if found else "no fps in its train_config.json or training dataset"
        self.fps = found[0] if found else None
        if found:
            log.info("policy fps %d from %s", *found)
        action = (cfg.output_features or {}).get("action")
        self.action_dim = int(action.shape[0]) if action is not None else None

    def reset(self) -> None:
        self.policy.reset()
        for p in (self.pre, self.post):
            if hasattr(p, "reset"):
                p.reset()

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        action = self._predict(
            obs, self.policy, self.device, self.pre, self.post, use_amp=False, task=self.task, robot_type=ROBOT_TYPE
        )
        return action.squeeze(0).to("cpu").numpy().astype(np.float64)


def _effective_embedding_staleness_ms(vision_cfg: dict[str, Any], fps: float | int | None) -> float:
    """Compute effective embedding staleness budget clamped by fps_staleness_budget_ms or loop period."""
    manifest_stale = float(vision_cfg["max_staleness_ms"])
    fps_budget_raw = vision_cfg.get("fps_staleness_budget_ms")
    if fps_budget_raw is not None:
        fps_budget_ms = float(fps_budget_raw)
        if not math.isfinite(fps_budget_ms) or fps_budget_ms <= 0.0:
            raise RunnerError(f"policy vision.fps_staleness_budget_ms must be > 0, got {fps_budget_raw!r}")
        return min(manifest_stale, fps_budget_ms)
    if fps:
        period_derived_ms = min(500.0, max(50.0, float(round(2000.0 / float(fps)))))
        return min(manifest_stale, period_derived_ms)
    return manifest_stale


def _is_video_embedding_policy(policy: Any) -> bool:
    """Return True iff ``policy`` explicitly declares a ``video_embedding`` string vision source."""
    manifest = getattr(policy, "manifest", None)
    if isinstance(manifest, OnnxPolicyManifest):
        return (
            isinstance(manifest.vision, dict)
            and isinstance(manifest.vision.get("source"), str)
            and manifest.vision["source"] == VIDEO_EMBEDDING_SOURCE
        )
    m_vis = getattr(manifest, "vision", None)
    if isinstance(m_vis, dict) and isinstance(m_vis.get("source"), str):
        return m_vis["source"] == VIDEO_EMBEDDING_SOURCE

    vis = getattr(policy, "vision", None)
    if isinstance(vis, dict) and isinstance(vis.get("source"), str):
        return vis["source"] == VIDEO_EMBEDDING_SOURCE
    vis_src = getattr(vis, "source", None)
    if isinstance(vis_src, str):
        return vis_src == VIDEO_EMBEDDING_SOURCE

    info = getattr(policy, "info", None)
    if isinstance(info, dict):
        info_vis = info.get("vision")
        if isinstance(info_vis, dict) and isinstance(info_vis.get("source"), str):
            return info_vis["source"] == VIDEO_EMBEDDING_SOURCE

    vs = getattr(policy, "vision_source", None)
    if isinstance(vs, str):
        return vs == VIDEO_EMBEDDING_SOURCE

    return False


def _extract_embedding_from_obs(
    obs: dict[str, np.ndarray],
    embedding_key: str,
    embedding_dim: int,
    history_len: int,
) -> np.ndarray:
    """Extract and validate a ``(T * D,)`` embedding tensor from an observation dict."""
    if embedding_key in obs:
        raw_emb = obs[embedding_key]
    elif EMBEDDING_KEY in obs:
        raw_emb = obs[EMBEDDING_KEY]
    elif "embedding" in obs:
        raw_emb = obs["embedding"]
    else:
        raise ValueError(f"Missing embedding observation key {embedding_key!r}")
    arr = np.asarray(raw_emb, dtype=np.float32)
    expected = int(history_len) * int(embedding_dim)
    if arr.size != expected:
        raise ValueError(f"Embedding shape {arr.shape} does not match expected size {expected}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding observation contains non-finite values")
    return arr.reshape(-1)


DETECTOR_TARGET_SAME_IOU_MIN: float = 0.5


def _box_iou_f32(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = (float(np.float32(v)) for v in a)
    bx1, by1, bx2, by2 = (float(np.float32(v)) for v in b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(np.float32(inter / union))


@dataclass(frozen=True)
class DetectorTargetIdentity:
    """Fixed-size identity of the top-1 detector target behind a cached chunk (mirrors armd).

    Uses ``track_id`` when reported; otherwise identifies by 128-bit SHA-256 label digest +
    normalized bounding box ``[x1, y1, x2, y2]`` matched via ``IoU >= 0.5`` (``frame_id`` is
    excluded so a stationary target stays identical across new frames), or ``absent``.
    """

    kind: str  # "absent" | "track_id" | "detection"
    track_id: int | None = None
    label_digest: bytes = b""
    box_norm: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    @classmethod
    def absent(cls) -> DetectorTargetIdentity:
        return cls(kind="absent")

    @classmethod
    def from_detection(
        cls,
        track_id: int | None,
        label: str,
        box_norm: Sequence[float],
    ) -> DetectorTargetIdentity:
        if track_id is not None:
            return cls(kind="track_id", track_id=int(track_id))
        digest = hashlib.sha256(str(label).encode("utf-8")).digest()[:16]
        coords = tuple(float(np.float32(min(1.0, max(0.0, float(v))))) for v in box_norm[:4])
        if len(coords) != 4:
            raise ValueError(f"box_norm must have 4 elements, got {box_norm!r}")
        return cls(
            kind="detection",
            label_digest=digest,
            box_norm=(coords[0], coords[1], coords[2], coords[3]),
        )

    def matches(self, other: DetectorTargetIdentity) -> bool:
        """Return True when ``self`` and ``other`` refer to the same target."""
        if self.kind != other.kind:
            return False
        if self.kind == "absent":
            return True
        if self.kind == "track_id":
            return self.track_id == other.track_id
        if self.kind == "detection":
            return (
                self.label_digest == other.label_digest
                and _box_iou_f32(self.box_norm, other.box_norm) >= DETECTOR_TARGET_SAME_IOU_MIN
            )
        return False


@dataclass(frozen=True)
class ChunkEmbeddingLiveContext:
    """Live embedding publisher state verified against cached chunk embedding provenance."""

    encoder_artifact_sha256: str | None = None
    preprocess_config_sha256: str | None = None
    invalidation_generation: int = 0
    now_ms: float | None = None  # When None inside commit_gate, derived from commit_gate's single `now_s * 1000.0`.


@dataclass(frozen=True)
class ChunkEmbeddingProvenance:
    """PC-side equivalent of armd's ``InferenceTicket`` for video-embedding chunk provenance."""

    encoder_artifact_sha256: str | None = None
    preprocess_config_sha256: str | None = None
    invalidation_generation: int = 0
    window_newest_deadline_ms: float | None = None
    window_oldest_deadline_ms: float | None = None

    def is_hard_mismatch(self, live: ChunkEmbeddingLiveContext) -> bool:
        if (
            self.encoder_artifact_sha256 is not None
            and live.encoder_artifact_sha256 is not None
            and self.encoder_artifact_sha256 != live.encoder_artifact_sha256
        ):
            return True
        if (
            self.preprocess_config_sha256 is not None
            and live.preprocess_config_sha256 is not None
            and self.preprocess_config_sha256 != live.preprocess_config_sha256
        ):
            return True
        return self.invalidation_generation != live.invalidation_generation

    def verify_identity_and_horizon(
        self,
        live: ChunkEmbeddingLiveContext,
        horizon_ms: float,
        *,
        fallback_now_ms: float | None = None,
    ) -> bool:
        if self.is_hard_mismatch(live):
            return False
        now_ms = live.now_ms if live.now_ms is not None else fallback_now_ms
        if now_ms is not None:
            if (
                self.window_newest_deadline_ms is not None
                and now_ms > self.window_newest_deadline_ms + float(horizon_ms)
            ):
                return False
            if (
                self.window_oldest_deadline_ms is not None
                and now_ms > self.window_oldest_deadline_ms + float(horizon_ms)
            ):
                return False
        return True


@dataclass(frozen=True)
class ChunkSource:
    """Provenance metadata for the observation behind an inferred action chunk."""

    joint_captured_at: float
    joint_base_age_ms: float = 0.0
    vision_captured_at: float | None = None
    vision_generation: int | None = None
    vision_target: DetectorTargetIdentity | None = None
    embedding_provenance: ChunkEmbeddingProvenance | None = None
    infer_seq: int = 0

    def joint_age_ms(self, now_s: float) -> float:
        return self.joint_base_age_ms + max(0.0, float(now_s) - self.joint_captured_at) * 1000.0

    def vision_age_ms(self, now_s: float) -> float | None:
        if self.vision_captured_at is None:
            return None
        return max(0.0, float(now_s) - self.vision_captured_at) * 1000.0


@dataclass(frozen=True)
class ChunkRunContext:
    """Execution-state snapshot used to clear the chunk ring on stop/E-stop, fault, lease, epoch, or mode switch."""

    mode: str  # "shadow" | "live"
    epoch_id: int
    lease_generation: int | None
    active_ok: bool


@dataclass(frozen=True)
class ChunkFreshnessLimits:
    """Freshness and provenance bounds enforced when pruning cached chunk entries."""

    now_s: float
    max_source_joint_age_ms: float
    max_source_vision_age_ms: float | None = None
    horizon_ms: float = 0.0
    vision_generation: int | None = None
    vision_target: DetectorTargetIdentity | None = None
    live_embedding_ctx: ChunkEmbeddingLiveContext | None = None


@dataclass(frozen=True)
class CommitGateParams:
    """Parameters for the single final ``commit_gate(now)`` check immediately before target submission."""

    max_fresh_joint_age_ms: float
    max_cached_joint_age_ms: float
    max_fresh_vision_age_ms: float | None = None
    max_cached_vision_age_ms: float | None = None
    horizon_ms: float = 0.0
    vision_generation: int | None = None
    vision_target: DetectorTargetIdentity | None = None
    live_embedding_ctx: ChunkEmbeddingLiveContext | None = None


@dataclass(frozen=True)
class CommitGateDecision:
    """Decision returned by ``commit_gate`` / ``commit_gate_now``."""

    submit: bool
    commit_period: int
    target: np.ndarray | None = None


class _ActionChunker:
    """Action-chunk ring, temporal ensemble, provenance pruning, and single final commit gate."""

    def __init__(
        self,
        *,
        action_dim: int,
        chunk_size: int,
        replan_every: int,
        temporal_ensemble_k: float | None,
        control_fps: float,
    ) -> None:
        self.action_dim = int(action_dim)
        self.chunk_size = int(chunk_size)
        self.replan_every = int(replan_every)
        self.temporal_ensemble_k = float(temporal_ensemble_k) if temporal_ensemble_k is not None else None
        self.control_fps = float(control_fps)
        self._lock = threading.RLock()
        self._slots: collections.deque[list[tuple[np.ndarray, ChunkSource]]] = collections.deque()
        self._front_period: int | None = None
        self._next_infer_seq: int = 1
        self._last_replan_period: int | None = None
        self._staged_period: int | None = None
        self._staged_infer_seq: int | None = None
        self._staged_target_norm: np.ndarray | None = None
        self._staged_ready: bool = False
        self._single_step_source: ChunkSource | None = None
        self._single_step_seq: int = 1
        self._last_step_sources: list[ChunkSource] = []
        self._last_run_ctx: ChunkRunContext | None = None

    def set_control_fps(self, fps: float) -> None:
        val = float(fps)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"control_fps must be a finite number > 0, got {fps!r}")
        with self._lock:
            self.control_fps = val

    def clear(self) -> None:
        with self._lock:
            self._slots.clear()
            self._front_period = None
            self._last_replan_period = None
            self._staged_period = None
            self._staged_infer_seq = None
            self._staged_target_norm = None
            self._staged_ready = False
            self._single_step_source = None
            self._last_step_sources.clear()

    def reset(self) -> None:
        with self._lock:
            self.clear()
            self._last_run_ctx = None

    def buffer_len(self) -> int:
        with self._lock:
            return len(self._slots)

    def last_step_sources(self) -> list[ChunkSource]:
        with self._lock:
            return list(self._last_step_sources)

    def sync_run_context(self, ctx: ChunkRunContext) -> bool:
        with self._lock:
            must_clear = (
                not ctx.active_ok
                or ctx.lease_generation is None
                or (
                    self._last_run_ctx is not None
                    and (
                        self._last_run_ctx.mode != ctx.mode
                        or self._last_run_ctx.epoch_id != ctx.epoch_id
                        or self._last_run_ctx.lease_generation != ctx.lease_generation
                    )
                )
            )
            self._last_run_ctx = ctx
            if must_clear:
                self.clear()
                return True
            return False

    def period_index(self, t: float) -> int:
        if not math.isfinite(t) or t <= 0.0:
            return 0
        return int(math.floor(t * self.control_fps + 1e-6))

    def _discard_front(self, count: int) -> None:
        drop_n = min(count, len(self._slots))
        for _ in range(drop_n):
            self._slots.popleft()
        if not self._slots:
            self._front_period = None
        elif self._front_period is not None:
            self._front_period += drop_n

    def _advance_to_period(self, target_period: int) -> None:
        if self._front_period is not None and target_period > self._front_period:
            self._discard_front(target_period - self._front_period)

    def prune_invalid_or_stale(self, limits: ChunkFreshnessLimits) -> bool:
        with self._lock:
            if not self._slots:
                return False
            # Pass 1: hard invalidation clears the entire ring immediately.
            for slot in self._slots:
                for _, src in slot:
                    if limits.vision_generation is not None and src.vision_generation != limits.vision_generation:
                        self.clear()
                        return True
                    if limits.vision_target is not None and (
                        src.vision_target is None or not src.vision_target.matches(limits.vision_target)
                    ):
                        self.clear()
                        return True
                    if (
                        src.embedding_provenance is not None
                        and limits.live_embedding_ctx is not None
                        and src.embedding_provenance.is_hard_mismatch(limits.live_embedding_ctx)
                    ):
                        self.clear()
                        return True

            # Pass 2: drop predictions whose source age or embedding horizon expired.
            dropped_any = False
            fallback_now_ms = limits.now_s * 1000.0
            for slot in self._slots:
                kept: list[tuple[np.ndarray, ChunkSource]] = []
                for pred, src in slot:
                    fresh = True
                    if src.joint_age_ms(limits.now_s) > limits.max_source_joint_age_ms:
                        fresh = False
                    elif limits.max_source_vision_age_ms is not None:
                        v_age = src.vision_age_ms(limits.now_s)
                        if v_age is not None and v_age > limits.max_source_vision_age_ms:
                            fresh = False
                    if fresh and src.embedding_provenance is not None and limits.live_embedding_ctx is not None:
                        if not src.embedding_provenance.verify_identity_and_horizon(
                            limits.live_embedding_ctx,
                            limits.horizon_ms,
                            fallback_now_ms=fallback_now_ms,
                        ):
                            fresh = False
                    if fresh:
                        kept.append((pred, src))
                    else:
                        dropped_any = True
                slot[:] = kept

            if not self._slots[0]:
                self.clear()
                return True
            while self._slots and not self._slots[-1]:
                self._slots.pop()
            if not self._slots:
                self.clear()
                return True
            return dropped_any

    def _push_chunk(
        self,
        chunk_2d: np.ndarray,
        chunk_start_period: int,
        source: ChunkSource,
        *,
        clear_existing: bool,
    ) -> int:
        seq = self._next_infer_seq
        self._next_infer_seq += 1
        stamped = ChunkSource(
            joint_captured_at=source.joint_captured_at,
            joint_base_age_ms=source.joint_base_age_ms,
            vision_captured_at=source.vision_captured_at,
            vision_generation=source.vision_generation,
            vision_target=source.vision_target,
            embedding_provenance=source.embedding_provenance,
            infer_seq=seq,
        )
        if clear_existing or not self._slots:
            self._slots.clear()
            self._front_period = chunk_start_period
        else:
            self._advance_to_period(chunk_start_period)
            if self._slots and self._front_period != chunk_start_period:
                self._slots.clear()
            if not self._slots:
                self._front_period = chunk_start_period
        while len(self._slots) < self.chunk_size:
            self._slots.append([])
        for offset in range(self.chunk_size):
            self._slots[offset].append((chunk_2d[offset].copy(), stamped))
        return seq

    def _collect_front_sources(self) -> list[ChunkSource]:
        if not self._slots or not self._slots[0]:
            return []
        slot = self._slots[0]
        if self.temporal_ensemble_k is not None and len(slot) > 1:
            return [src for _, src in slot]
        return [slot[-1][1]]

    def _reduce_front(self) -> tuple[np.ndarray, list[ChunkSource]]:
        if not self._slots or not self._slots[0]:
            raise RuntimeError("action chunk buffer unexpectedly empty")
        slot = self._slots[0]
        if self.temporal_ensemble_k is not None and len(slot) > 1:
            k = self.temporal_ensemble_k
            acc = np.zeros(self.action_dim, dtype=np.float64)
            w_sum = 0.0
            sources: list[ChunkSource] = []
            for age_idx, (pred, src) in enumerate(slot):
                w = math.exp(-k * float(age_idx))
                w_sum += w
                acc += w * pred.astype(np.float64)
                sources.append(src)
            out = acc / w_sum if w_sum > 0.0 else slot[-1][0].astype(np.float64)
            return out, sources
        pred, src = slot[-1]
        return pred.astype(np.float64), [src]

    def plan_step(
        self,
        sample_period: int,
        infer_fn: Any,
        *,
        source: ChunkSource,
        freshness: ChunkFreshnessLimits | None = None,
    ) -> tuple[int | None, np.ndarray]:
        """Stage the candidate normalized action for ``sample_period`` without consuming the ring slot."""
        p = max(0, int(sample_period))
        if self.chunk_size <= 1:
            new_chunk = infer_fn()
            step_norm = new_chunk[0].astype(np.float64, copy=True)
            with self._lock:
                seq = self._single_step_seq
                self._single_step_seq += 1
                stamped = ChunkSource(
                    joint_captured_at=source.joint_captured_at,
                    joint_base_age_ms=source.joint_base_age_ms,
                    vision_captured_at=source.vision_captured_at,
                    vision_generation=source.vision_generation,
                    vision_target=source.vision_target,
                    embedding_provenance=source.embedding_provenance,
                    infer_seq=seq,
                )
                self._single_step_source = stamped
                self._last_step_sources = [stamped]
                self._staged_period = p
                self._staged_infer_seq = seq
                self._staged_target_norm = step_norm
                self._staged_ready = True
                return seq, step_norm

        with self._lock:
            if freshness is not None:
                self.prune_invalid_or_stale(freshness)
            front_after = self._front_period
            remaining = len(self._slots)
            if front_after is not None and p > front_after:
                drop_n = min(p - front_after, remaining)
                remaining -= drop_n
                front_after = None if remaining == 0 else front_after + drop_n
            need_replan = (
                remaining == 0
                or front_after != p
                or self._last_replan_period is None
                or p < self._last_replan_period
                or (p - self._last_replan_period) >= self.replan_every
            )

        # Run inference outside lock so stop/ring-clear callers never block on slow inference.
        new_chunk = infer_fn() if need_replan else None

        with self._lock:
            if freshness is not None:
                self.prune_invalid_or_stale(freshness)
            self._advance_to_period(p)
            fresh_seq: int | None = None
            if new_chunk is not None:
                fresh_seq = self._push_chunk(
                    new_chunk,
                    p,
                    source,
                    clear_existing=(self.temporal_ensemble_k is None),
                )
                self._last_replan_period = p
            elif not self._slots or self._front_period != p:
                # Ring was cleared concurrently while inference wasn't run; do not stage.
                self._staged_ready = False
                self._staged_period = None
                self._staged_infer_seq = None
                self._staged_target_norm = None
                return None, np.zeros(self.action_dim, dtype=np.float64)

            step_norm, sources = self._reduce_front()
            self._last_step_sources = sources
            self._staged_period = p
            self._staged_infer_seq = fresh_seq
            self._staged_target_norm = step_norm
            self._staged_ready = True
            return fresh_seq, step_norm

    def commit_gate(
        self,
        now_s: float,
        interval_origin_s: float,
        period_s: float,
        last_committed_period: int | None,
        params: CommitGateParams,
        denorm_fn: Any,
    ) -> CommitGateDecision:
        """Single final commit gate right before submission using one monotonic clock reading ``now_s``."""
        with self._lock:
            commit_period = _elapsed_period(now_s, interval_origin_s, period_s)

            if self.chunk_size <= 1:
                if (
                    not self._staged_ready
                    or self._single_step_source is None
                    or self._staged_target_norm is None
                ):
                    self._staged_ready = False
                    return CommitGateDecision(submit=False, commit_period=commit_period)
                src = self._single_step_source
                now_ms = now_s * 1000.0
                if params.vision_generation is not None and src.vision_generation != params.vision_generation:
                    self.clear()
                    return CommitGateDecision(submit=False, commit_period=commit_period)
                if src.embedding_provenance is not None and params.live_embedding_ctx is not None:
                    if not src.embedding_provenance.verify_identity_and_horizon(
                        params.live_embedding_ctx,
                        0.0,
                        fallback_now_ms=now_ms,
                    ):
                        self.clear()
                        return CommitGateDecision(submit=False, commit_period=commit_period)
                step_norm = self._staged_target_norm
                self._staged_ready = False
                self._staged_period = None
                self._staged_infer_seq = None
                self._staged_target_norm = None
                self._single_step_source = None
                target = denorm_fn(step_norm)
                return CommitGateDecision(submit=True, commit_period=commit_period, target=target)

            # (a) Select the slot for commit_period; skip if already committed/passed or missing.
            if last_committed_period is not None and commit_period <= last_committed_period:
                self._staged_ready = False
                return CommitGateDecision(submit=False, commit_period=commit_period)
            if not self._slots or self._front_period is None:
                self._staged_ready = False
                return CommitGateDecision(submit=False, commit_period=commit_period)
            if commit_period < self._front_period:
                self._staged_ready = False
                return CommitGateDecision(submit=False, commit_period=commit_period)
            offset = commit_period - self._front_period
            if offset >= len(self._slots):
                self.clear()
                return CommitGateDecision(submit=False, commit_period=commit_period)
            if offset > 0:
                self._discard_front(offset)
                self._staged_ready = False

            # (b) & (c) Enforce source freshness and provenance on every contributing source at `now_s`.
            sources = self._collect_front_sources()
            self._last_step_sources = list(sources)
            if not sources:
                self.clear()
                return CommitGateDecision(submit=False, commit_period=commit_period)

            fresh_seq = self._staged_infer_seq
            now_ms = now_s * 1000.0
            for src in sources:
                if params.vision_generation is not None and src.vision_generation != params.vision_generation:
                    self.clear()
                    return CommitGateDecision(submit=False, commit_period=commit_period)
                if params.vision_target is not None and (
                    src.vision_target is None or not src.vision_target.matches(params.vision_target)
                ):
                    self.clear()
                    return CommitGateDecision(submit=False, commit_period=commit_period)
                is_fresh = fresh_seq is not None and src.infer_seq == fresh_seq
                joint_limit = params.max_fresh_joint_age_ms if is_fresh else params.max_cached_joint_age_ms
                if src.joint_age_ms(now_s) > joint_limit:
                    self.clear()
                    return CommitGateDecision(submit=False, commit_period=commit_period)
                vision_limit = params.max_fresh_vision_age_ms if is_fresh else params.max_cached_vision_age_ms
                if vision_limit is not None:
                    v_age = src.vision_age_ms(now_s)
                    if v_age is not None and v_age > vision_limit:
                        self.clear()
                        return CommitGateDecision(submit=False, commit_period=commit_period)
                if src.embedding_provenance is not None and params.live_embedding_ctx is not None:
                    ticket_horizon = 0.0 if is_fresh else params.horizon_ms
                    if not src.embedding_provenance.verify_identity_and_horizon(
                        params.live_embedding_ctx,
                        ticket_horizon,
                        fallback_now_ms=now_ms,
                    ):
                        self.clear()
                        return CommitGateDecision(submit=False, commit_period=commit_period)

            if self._staged_ready and self._staged_period == commit_period and self._staged_target_norm is not None:
                step_norm = self._staged_target_norm
                self._discard_front(1)
            else:
                step_norm, used_sources = self._reduce_front()
                self._last_step_sources = used_sources
                self._discard_front(1)

            self._staged_ready = False
            self._staged_period = None
            self._staged_infer_seq = None
            self._staged_target_norm = None
            target = denorm_fn(step_norm)
            return CommitGateDecision(submit=True, commit_period=commit_period, target=target)

    def step(
        self,
        t: float,
        infer_fn: Any,
        *,
        source: ChunkSource | None = None,
        freshness: ChunkFreshnessLimits | None = None,
    ) -> np.ndarray:
        """Direct single-call step (used by ``Policy.select``): plan and consume ``period_index(t)``."""
        p = self.period_index(t)
        src = source if source is not None else ChunkSource(joint_captured_at=time.monotonic())
        with self._lock:
            if freshness is not None:
                self.prune_invalid_or_stale(freshness)
            front_after = self._front_period
            remaining = len(self._slots)
            if front_after is not None and p > front_after:
                drop_n = min(p - front_after, remaining)
                remaining -= drop_n
                front_after = None if remaining == 0 else front_after + drop_n
            need_replan = (
                remaining == 0
                or front_after != p
                or self._last_replan_period is None
                or p < self._last_replan_period
                or (p - self._last_replan_period) >= self.replan_every
            )
            if need_replan:
                new_chunk = infer_fn()
                self._advance_to_period(p)
                self._push_chunk(
                    new_chunk,
                    p,
                    src,
                    clear_existing=(self.temporal_ensemble_k is None),
                )
                self._last_replan_period = p
            else:
                self._advance_to_period(p)
            step_norm, sources = self._reduce_front()
            self._last_step_sources = sources
            # Note: do NOT pop if called repeatedly at same period? Wait: direct select() advances t each call;
            # popping matches armd's step_infer_with_source and keeps chunk_buffer_len() accurate!
            self._discard_front(1)
            return step_norm


class _ManifestPolicyBase(Policy):
    """Shared manifest metadata, normalization, and video_embedding assembly for ONNX and RMLP policies."""

    warmup = True

    def _init_manifest_attrs(
        self, manifest: OnnxPolicyManifest, dir_path: Path, policy_sha256: str, prefix: str
    ) -> None:
        self.policy_dir = dir_path
        self.policy_sha256 = policy_sha256
        self.manifest = manifest
        self.action_space = manifest.action_space
        self.name = f"{prefix}:{manifest.name}"
        self.source = f"local directory {dir_path}"
        self.fps = manifest.fps
        self.action_dim = manifest.action_dim
        self.chunk_size = manifest.chunk_size
        self.replan_every = manifest.replan_every
        self.temporal_ensemble_k = manifest.temporal_ensemble_k
        self._chunker: _ActionChunker = _ActionChunker(
            action_dim=manifest.action_dim,
            chunk_size=manifest.chunk_size,
            replan_every=manifest.replan_every,
            temporal_ensemble_k=manifest.temporal_ensemble_k,
            control_fps=float(manifest.fps),
        )
        self.is_video_embedding = manifest.is_video_embedding
        self.embedding_dim = int(manifest.vision["embedding_dim"]) if manifest.is_video_embedding else 0
        self.history_len = int(manifest.vision["history_len"]) if manifest.is_video_embedding else 0
        self.encoder_artifact_sha256 = (
            str(manifest.vision["encoder_artifact_sha256"]) if manifest.is_video_embedding else None
        )
        self.preprocess_config_sha256 = (
            str(manifest.vision["preprocess_config_sha256"]) if manifest.is_video_embedding else None
        )
        self._embedding_norm = (
            manifest.vision.get("embedding_norm") if manifest.is_video_embedding and manifest.vision else None
        )
        self._is_top1_box = (
            isinstance(manifest.vision, dict) and manifest.vision.get("layout") == TOP1_BOX_NORM_V1_LAYOUT
        )

        if manifest.has_explicit_unit_mode:
            self.unit_mode = manifest.unit_mode
            self.info = {"unit_mode": manifest.unit_mode, "fps": manifest.fps}
        else:
            self.unit_mode = None
            self.info = {"fps": manifest.fps}

        state_spec = manifest.inputs["state"]
        self._state_input_name = str(state_spec["name"])
        state_shape = state_spec.get("shape", [])
        self._state_dim = int(state_shape[-1]) if state_shape else manifest.action_dim

        norm = manifest.normalization or {}
        validate_normalization_stats(norm, state_dim=self._state_dim, action_dim=manifest.action_dim)

        self._state_mean = (
            np.asarray(norm["state_mean"], dtype=np.float32).reshape(-1) if norm.get("state_mean") is not None else None
        )
        self._state_std = (
            np.asarray(norm["state_std"], dtype=np.float32).reshape(-1) if norm.get("state_std") is not None else None
        )
        self._action_mean = (
            np.asarray(norm["action_mean"], dtype=np.float32).reshape(-1)
            if norm.get("action_mean") is not None
            else None
        )
        self._action_std = (
            np.asarray(norm["action_std"], dtype=np.float32).reshape(-1) if norm.get("action_std") is not None else None
        )

    def set_control_fps(self, fps: float) -> None:
        if self._chunker is not None:
            self._chunker.set_control_fps(fps)

    def clear_chunk_buffer(self) -> None:
        if self._chunker is not None:
            self._chunker.clear()

    def chunk_buffer_len(self) -> int:
        return self._chunker.buffer_len() if self._chunker is not None else 0

    def last_step_sources(self) -> list[ChunkSource]:
        return self._chunker.last_step_sources() if self._chunker is not None else []

    def sync_run_context(self, ctx: ChunkRunContext) -> bool:
        if self._chunker is None:
            return False
        return self._chunker.sync_run_context(ctx)

    def prune_chunk_buffer(self, limits: ChunkFreshnessLimits) -> bool:
        if self._chunker is None:
            return False
        return self._chunker.prune_invalid_or_stale(limits)

    def _infer_chunk_for_obs(self, obs: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def plan_chunk_step(
        self,
        obs: dict[str, np.ndarray],
        sample_period: int,
        *,
        source: ChunkSource | None = None,
        freshness: ChunkFreshnessLimits | None = None,
    ) -> int | None:
        """Off-lock planning stage for both single-step (``chunk_size == 1``) and chunked policies."""
        state = self._normalize_state(obs)
        src = source if source is not None else ChunkSource(joint_captured_at=time.monotonic())
        fresh_seq, _ = self._chunker.plan_step(
            sample_period,
            lambda: self._infer_chunk_for_obs(obs, state),
            source=src,
            freshness=freshness,
        )
        return fresh_seq

    def commit_gate(
        self,
        now_s: float,
        interval_origin_s: float,
        period_s: float,
        last_committed_period: int | None,
        params: CommitGateParams,
    ) -> CommitGateDecision:
        """Single final commit gate for both single-step and chunked policies using one clock read ``now_s``."""
        return self._chunker.commit_gate(
            now_s,
            interval_origin_s,
            period_s,
            last_committed_period,
            params,
            self._denormalize_action_step,
        )

    def commit_gate_now(
        self,
        interval_origin_s: float,
        period_s: float,
        last_committed_period: int | None,
        params: CommitGateParams,
    ) -> tuple[CommitGateDecision, float]:
        """Read monotonic clock once and evaluate ``commit_gate``."""
        now_s = time.monotonic()
        decision = self.commit_gate(now_s, interval_origin_s, period_s, last_committed_period, params)
        return decision, now_s

    def reset(self) -> None:
        if self._chunker is not None:
            self._chunker.reset()

    def _normalize_state(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        raw_state = obs[STATE_KEY] if STATE_KEY in obs else obs[self._state_input_name]
        state = np.asarray(raw_state, dtype=np.float32).reshape(-1)
        if self._state_mean is not None and self._state_std is not None:
            if state.shape != self._state_mean.shape:
                raise ValueError(
                    f"Observation state shape {state.shape} does not match "
                    f"normalization state_mean shape {self._state_mean.shape}"
                )
            state = (state - self._state_mean) / self._state_std
        return state

    def _validate_chunk_output(self, raw_action: np.ndarray) -> np.ndarray:
        allowed = allowed_concrete_action_shapes(self.action_dim, self.chunk_size)
        if raw_action.shape not in allowed:
            shape_desc = format_expected_action_shapes(self.action_dim, self.chunk_size)
            raise ValueError(f"Action output shape {raw_action.shape} must be {shape_desc}")
        flat = raw_action.reshape(-1)
        if not np.all(np.isfinite(flat)):
            raise ValueError(f"Action output contains non-finite values: {flat.tolist()}")
        return np.ascontiguousarray(flat.reshape(self.chunk_size, self.action_dim), dtype=np.float32)

    def _denormalize_action_step(self, step_action: np.ndarray) -> np.ndarray:
        action = np.asarray(step_action, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(action)):
            raise ValueError(f"Action output contains non-finite values: {action.tolist()}")
        if self._action_mean is not None and self._action_std is not None:
            if action.shape != self._action_mean.shape:
                raise ValueError(
                    f"Action output shape {action.shape} does not match "
                    f"normalization action_mean shape {self._action_mean.shape}"
                )
            action = action * self._action_std.astype(np.float64) + self._action_mean.astype(np.float64)
            if not np.all(np.isfinite(action)):
                raise ValueError(f"Denormalized action output contains non-finite values: {action.tolist()}")
        return action.astype(np.float64)

    def _denormalize_action(self, raw_action: np.ndarray) -> np.ndarray:
        if raw_action.shape not in ((self.action_dim,), (1, self.action_dim)):
            raise ValueError(
                f"Action output shape {raw_action.shape} must be ({self.action_dim},) or (1, {self.action_dim})"
            )
        action = raw_action.reshape(-1)
        if not np.all(np.isfinite(action)):
            raise ValueError(f"Action output contains non-finite values: {action.tolist()}")
        if self._action_mean is not None and self._action_std is not None:
            if action.shape != self._action_mean.shape:
                raise ValueError(
                    f"Action output shape {action.shape} does not match "
                    f"normalization action_mean shape {self._action_mean.shape}"
                )
            action = action * self._action_std + self._action_mean
            if not np.all(np.isfinite(action)):
                raise ValueError(f"Denormalized action output contains non-finite values: {action.tolist()}")
        return action.astype(np.float64)


class OnnxPolicy(_ManifestPolicyBase):
    """Unified ``rebot-onnx-policy/v1`` policy executed via ``onnxruntime``."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path).expanduser()
        if p.is_file() and p.name == "policy.json":
            p = p.parent
        if not p.is_dir():
            raise RunnerError(f"ONNX policy directory {path} does not exist")

        try:
            dir_path, policy_json_bytes, _, model_bytes, policy_sha256 = load_immutable_onnx_snapshot(p)
        except ReleaseGateError as exc:
            msg = str(exc)
            if "not found:" in msg or "does not exist:" in msg:
                raise RunnerError(msg) from exc
            raise RunnerError(msg) from exc

        try:
            raw_manifest = json.loads(policy_json_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to read {dir_path / 'policy.json'}: {exc}") from exc
        manifest = OnnxPolicyManifest.from_dict(raw_manifest)

        if manifest.action_space != "joint_positions":
            raise RunnerError(
                f"ONNX policy {manifest.name!r} has action_space={manifest.action_space!r}; "
                "only 'joint_positions' is supported by joint-servo OnnxPolicy"
            )

        try:
            reject_external_onnx_data(model_bytes)
        except ReleaseGateError as exc:
            raise RunnerError(str(exc)) from exc

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RunnerError("ONNX policies require onnxruntime, e.g. uv run --extra onnx rebot-policy ...") from exc

        try:
            session = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ValueError(f"onnxruntime failed to load {dir_path / manifest.model_file}: {exc}") from exc

        sess_inputs = session.get_inputs()
        sess_in_map = {inp.name: inp for inp in sess_inputs}
        sess_in_names = set(sess_in_map)
        sess_out_map = {out.name: out for out in session.get_outputs()}
        sess_out_names = set(sess_out_map)
        state_name = manifest.inputs["state"]["name"]
        if state_name not in sess_in_names:
            raise ValueError(f"Model inputs {sess_in_names} do not contain declared state input {state_name!r}")
        if "image" in manifest.inputs:
            img_name = manifest.inputs["image"]["name"]
            if img_name not in sess_in_names:
                raise ValueError(f"Model inputs {sess_in_names} do not contain declared image input {img_name!r}")
        if "embedding" in manifest.inputs:
            emb_name = manifest.inputs["embedding"]["name"]
            if emb_name not in sess_in_names:
                raise ValueError(f"Model inputs {sess_in_names} do not contain declared embedding input {emb_name!r}")
        action_name = manifest.outputs["action"]["name"]
        if action_name not in sess_out_names:
            raise ValueError(f"Model outputs {sess_out_names} do not contain declared action output {action_name!r}")
        action_out_shape = sess_out_map[action_name].shape
        if is_unflattened_chunk_onnx_shape(action_out_shape, manifest.action_dim, manifest.chunk_size):
            expected_flat = manifest.action_dim * manifest.chunk_size
            raise ValueError(
                f"ONNX action output {action_name!r} shape {action_out_shape} is not supported; "
                f"export flattened [1, {expected_flat}] (chunk_size * action_dim)"
            )
        if not is_compatible_onnx_action_shape(action_out_shape, manifest.action_dim, manifest.chunk_size):
            raise ValueError(
                f"ONNX action output {action_name!r} shape {action_out_shape} is incompatible with "
                f"{format_expected_action_shapes(manifest.action_dim, manifest.chunk_size)}"
            )
        if "io" in manifest.outputs:
            io_name = manifest.outputs["io"].get("name")
            if io_name and io_name not in sess_out_names:
                raise ValueError(f"Model outputs {sess_out_names} do not contain declared io output {io_name!r}")

        self.session = session
        self._init_manifest_attrs(manifest, dir_path, policy_sha256, "onnx")

        emb_spec = manifest.inputs.get("embedding")
        if self.is_video_embedding:
            if emb_spec is not None:
                self._embedding_input_name: str | None = str(emb_spec["name"])
                self._embedding_input_shape = tuple(int(v) for v in emb_spec["shape"])
                self.embedding_key = self._embedding_input_name
                expected_state_in_dim = self._state_dim
            else:
                self._embedding_input_name = None
                self._embedding_input_shape = (1, self.embedding_dim * self.history_len)
                self.embedding_key = EMBEDDING_KEY
                expected_state_in_dim = self._state_dim + self.embedding_dim * self.history_len

            state_inp_shape = sess_in_map[state_name].shape
            if (
                len(state_inp_shape) == 2
                and isinstance(state_inp_shape[1], int)
                and state_inp_shape[1] != expected_state_in_dim
            ):
                raise ValueError(
                    f"ONNX state input {state_name!r} dim {state_inp_shape[1]} != expected {expected_state_in_dim}"
                )
        else:
            self._embedding_input_name = None
            self._embedding_input_shape = ()
            self.embedding_key = EMBEDDING_KEY

        img_spec = manifest.inputs.get("image")
        if img_spec is not None:
            validate_image_spec(img_spec)
            self._image_input_name = str(img_spec["name"])
            self._image_layout = str(img_spec.get("layout", "NCHW")).upper()
            shape = [int(v) for v in img_spec["shape"]]
            if self._image_layout == "NCHW":
                self._image_channels = shape[1]
                h, w = shape[2], shape[3]
                mean_broadcast = (1, -1, 1, 1)
            else:
                self._image_channels = shape[3]
                h, w = shape[1], shape[2]
                mean_broadcast = (1, 1, 1, -1)
            self.image_size = (h, w)
            self.image_key = (
                self._image_input_name
                if self._image_input_name.startswith("observation.images.")
                else "observation.images.wrist"
            )
            self._image_scale = float(img_spec.get("scale", 1.0 / 255.0))
            mean = img_spec.get("mean")
            std = img_spec.get("std")
            self._image_mean = np.asarray(mean, dtype=np.float32).reshape(mean_broadcast) if mean is not None else None
            self._image_std = np.asarray(std, dtype=np.float32).reshape(mean_broadcast) if std is not None else None
            self.inputs = (STATE_KEY, self.image_key)
        else:
            self._image_input_name = None
            self._image_channels = 3
            self.image_key = None
            self.image_size = None
            self._image_layout = "NCHW"
            self._image_scale = 1.0 / 255.0
            self._image_mean = None
            self._image_std = None
            self.inputs = (STATE_KEY, self.embedding_key) if self.is_video_embedding else (STATE_KEY,)

        self._action_output_name = str(manifest.outputs["action"]["name"])
        io_spec = manifest.outputs.get("io") or {}
        self._io_output_name = io_spec.get("name")
        self._io_channels = list(io_spec.get("channels") or ())
        self.last_io_updates: dict[str, Any] = {}

    def reset(self) -> None:
        super().reset()
        self.last_io_updates = {}

    def _run_session(self, obs: dict[str, np.ndarray], state: np.ndarray) -> list[Any]:
        if self.is_video_embedding:
            raw_emb = _extract_embedding_from_obs(obs, self.embedding_key, self.embedding_dim, self.history_len)
            if self._embedding_input_name is None:
                combined = assemble_embedding_input(
                    state,
                    raw_emb,
                    embedding_dim=self.embedding_dim,
                    history_len=self.history_len,
                    embedding_norm=self._embedding_norm,
                )
                feed: dict[str, np.ndarray] = {self._state_input_name: np.ascontiguousarray(combined.reshape(1, -1))}
            else:
                emb_normed = assemble_embedding_input(
                    np.empty((0,), dtype=np.float32),
                    raw_emb,
                    embedding_dim=self.embedding_dim,
                    history_len=self.history_len,
                    embedding_norm=self._embedding_norm,
                )
                feed = {
                    self._state_input_name: np.ascontiguousarray(state.reshape(1, -1)),
                    self._embedding_input_name: np.ascontiguousarray(
                        emb_normed.reshape(self._embedding_input_shape)
                    ),
                }
        else:
            feed = {self._state_input_name: np.ascontiguousarray(state.reshape(1, -1))}

        if self._image_input_name is not None and self.image_key is not None:
            raw_img = obs[self.image_key] if self.image_key in obs else obs[self._image_input_name]
            arr = np.asarray(raw_img)
            if arr.ndim == 4 and arr.shape[0] == 1:
                arr = arr[0]
            if (
                arr.ndim == 3
                and arr.shape[-1] in (1, 3, 4)
                and self.image_size is not None
                and arr.shape[:2] != self.image_size
                and np.issubdtype(arr.dtype, np.integer)
            ):
                arr = to_image(arr, self.image_size)
            scale = self._image_scale if np.issubdtype(arr.dtype, np.integer) else 1.0
            arr_f = arr.astype(np.float32) * scale
            if arr_f.ndim == 3 and arr_f.shape[-1] in (1, 3, 4):
                if self._image_layout == "NCHW":
                    arr_f = np.transpose(arr_f[..., : self._image_channels], (2, 0, 1))
                else:
                    arr_f = arr_f[..., : self._image_channels]
            elif arr_f.ndim == 3 and arr_f.shape[0] in (1, 3, 4) and self._image_layout == "NHWC":
                arr_f = np.transpose(arr_f[: self._image_channels, ...], (1, 2, 0))
            batch = arr_f[np.newaxis, ...]
            if self._image_mean is not None and self._image_std is not None and batch.ndim == 4:
                batch = (batch - self._image_mean) / self._image_std
            feed[self._image_input_name] = np.ascontiguousarray(batch, dtype=np.float32)

        output_names = [self._action_output_name]
        if self._io_output_name:
            output_names.append(str(self._io_output_name))
        return list(self.session.run(output_names, feed))

    def _parse_io_updates(self, outs: list[Any]) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if not self._io_output_name:
            return updates
        if len(outs) <= 1:
            raise ValueError(f"Model did not return declared IO output {self._io_output_name!r}")
        raw_io = np.asarray(outs[1], dtype=np.float32)
        n_io = len(self._io_channels)
        if raw_io.shape not in ((n_io,), (1, n_io)):
            raise ValueError(
                f"IO output shape {raw_io.shape} must be ({n_io},) or (1, {n_io}) to match declared io channels"
            )
        io_vals = raw_io.reshape(-1)
        if not np.all(np.isfinite(io_vals)):
            raise ValueError(f"IO output contains non-finite values: {io_vals.tolist()}")
        for idx, ch in enumerate(self._io_channels):
            val = float(io_vals[idx])
            if isinstance(ch, dict):
                ch_name = str(ch.get("name", ""))
                if ch_name:
                    updates[ch_name] = bool(val > 0.5) if ch.get("kind") == "bool" else val
            elif isinstance(ch, str) and ch:
                updates[ch] = bool(val > 0.5) if ch == "vacuum" else val
        return updates

    def _infer_chunk_for_obs(self, obs: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        outs = self._run_session(obs, state)
        chunk = self._validate_chunk_output(np.asarray(outs[0], dtype=np.float32))
        if self._io_output_name:
            self.last_io_updates = self._parse_io_updates(outs)
        return chunk

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        state = self._normalize_state(obs)
        if self.chunk_size <= 1:
            outs = self._run_session(obs, state)
            action_out = self._denormalize_action(np.asarray(outs[0], dtype=np.float32))
            if self._io_output_name:
                self.last_io_updates = self._parse_io_updates(outs)
            return action_out

        step_norm = self._chunker.step(t, lambda: self._infer_chunk_for_obs(obs, state))
        return self._denormalize_action_step(step_norm)


class RmlpPolicy(_ManifestPolicyBase):
    """Pure-NumPy ``RMLP\\x01`` policy for PC ``mock`` / ``sim`` / ``shadow`` evaluation."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path).expanduser()
        if p.is_file() and p.name == "policy.json":
            p = p.parent
        if not p.is_dir():
            raise RunnerError(f"RMLP policy directory {path} does not exist")

        try:
            dir_path, _, policy_json_bytes, model_rel_posix, _, rmlp_bytes = _resolve_policy_dir_files(p)
            policy_sha256 = compute_policy_bundle_digest_bytes(
                policy_json_bytes, rmlp_bytes, model_rel_posix, reject_external_onnx=False
            )
        except ReleaseGateError as exc:
            raise RunnerError(str(exc)) from exc

        try:
            raw_manifest = json.loads(policy_json_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to read {dir_path / 'policy.json'}: {exc}") from exc
        manifest = OnnxPolicyManifest.from_dict(raw_manifest)

        if manifest.action_space != "joint_positions":
            raise RunnerError(
                f"RMLP policy {manifest.name!r} has action_space={manifest.action_space!r}; "
                "only 'joint_positions' is supported by joint-servo RmlpPolicy"
            )
        if not str(manifest.model_file).lower().endswith(".rmlp"):
            raise RunnerError(
                f"RMLP policy {manifest.name!r} declares model_file={manifest.model_file!r}; expected a .rmlp file"
            )

        layers = validate_rmlp_against_manifest(rmlp_bytes, raw_manifest)
        self.layers = layers
        self._init_manifest_attrs(manifest, dir_path, policy_sha256, "rmlp")
        self.image_key = None
        self.image_size = None
        self.embedding_key = EMBEDDING_KEY
        self.inputs = (STATE_KEY, EMBEDDING_KEY) if self.is_video_embedding else (STATE_KEY,)

    def _eval_model(self, obs: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        if self.is_video_embedding:
            raw_emb = _extract_embedding_from_obs(obs, self.embedding_key, self.embedding_dim, self.history_len)
            model_in = assemble_embedding_input(
                state,
                raw_emb,
                embedding_dim=self.embedding_dim,
                history_len=self.history_len,
                embedding_norm=self._embedding_norm,
            )
        elif self._is_top1_box:
            if VISION_KEY not in obs:
                raise ValueError(f"Missing vision observation key {VISION_KEY!r} for top1_box_norm_v1")
            vis = np.asarray(obs[VISION_KEY], dtype=np.float32).reshape(-1)
            if vis.shape != (6,) or not np.all(np.isfinite(vis)):
                raise ValueError(f"top1_box_norm_v1 requires 6 finite floats, got {vis.shape}")
            model_in = np.ascontiguousarray(np.concatenate([state, vis], axis=0), dtype=np.float32)
        else:
            model_in = np.ascontiguousarray(state, dtype=np.float32)

        return np.asarray(eval_rmlp_numpy(self.layers, model_in.reshape(1, -1)), dtype=np.float32)

    def _infer_chunk_for_obs(self, obs: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        return self._validate_chunk_output(self._eval_model(obs, state))

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        state = self._normalize_state(obs)
        if self.chunk_size <= 1:
            return self._denormalize_action(self._eval_model(obs, state))

        step_norm = self._chunker.step(t, lambda: self._infer_chunk_for_obs(obs, state))
        return self._denormalize_action_step(step_norm)


def _fps_field(container: Any, where: str) -> int | None:
    """``container["fps"]`` as a whole number > 0; None when absent. ValueError when ``container`` is not
    a JSON object or the fps is not a finite, positive, integral number."""
    if container is None:
        return None
    if not isinstance(container, dict):
        raise ValueError(f"{where} is not a JSON object")
    v = container.get("fps")
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 or v != int(v):
        raise ValueError(f"{where} fps {v!r} is not a whole number > 0")
    return int(v)


def _load_train_config(path: str | Path) -> tuple[dict | None, Path | None]:
    """Load ``train_config.json`` from a local directory or download it from the Hub.

    Returns ``(cfg_dict, cfg_path)``, or ``(None, None)`` when the file is absent.
    Raises ValueError when the JSON is malformed or not a dict.
    """
    local = Path(path).expanduser()
    cfg_file = local / "train_config.json"
    if not local.is_dir():
        try:
            from huggingface_hub import hf_hub_download

            cfg_file = Path(hf_hub_download(str(path), "train_config.json"))
        except Exception as exc:  # no huggingface_hub, offline, no such file
            log.info("no train_config.json for %s: %s", path, exc)
            return None, None
    try:
        cfg = json.loads(cfg_file.read_text())
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as exc:
        raise ValueError(f"{cfg_file} is not readable JSON: {exc}") from None
    if not isinstance(cfg, dict):
        raise ValueError(f"{cfg_file} is not a JSON object")
    return cfg, cfg_file


def _resolve_dataset_roots(cfg: dict, cfg_file: Path | None = None) -> list[Path]:
    """Extract candidate dataset root paths from a train_config dict."""
    dataset = cfg.get("dataset") or {}
    for key in ("root", "repo_id"):
        if dataset.get(key) is not None and not isinstance(dataset[key], str):
            prefix = f"{cfg_file} " if cfg_file else ""
            raise ValueError(f"{prefix}dataset.{key} {dataset[key]!r} is not a string")
    roots = []
    if dataset.get("root"):
        roots.append(Path(dataset["root"]).expanduser())
    if dataset.get("repo_id"):
        home = os.environ.get("HF_LEROBOT_HOME") or Path.home() / ".cache" / "huggingface" / "lerobot"
        roots.append(Path(home) / dataset["repo_id"])
    return roots


def pretrained_fps(path: str | Path) -> tuple[int, str] | None:
    """``(fps, where it came from)`` for a LeRobot pretrained directory or Hub repo id, from its
    ``train_config.json``: ``env.fps``, ``dataset.fps``, else the training dataset's ``meta/info.json``
    (``dataset.root``, else ``$HF_LEROBOT_HOME/<dataset.repo_id>``). None when none of them is available;
    ValueError when one of them is malformed (not an object, fps not a whole number > 0)."""
    cfg, cfg_file = _load_train_config(path)
    if cfg is None:
        return None
    for section in ("env", "dataset"):
        fps = _fps_field(cfg.get(section), f"{cfg_file} {section}")
        if fps:
            return fps, f"{cfg_file} {section}.fps"
    roots = _resolve_dataset_roots(cfg, cfg_file)
    for root in roots:
        info = root / "meta" / "info.json"
        try:
            meta = json.loads(info.read_text())
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            raise ValueError(f"{info} is not readable JSON: {exc}") from None
        fps = _fps_field(meta, str(info))
        if fps:
            return fps, str(info)
    return None


def pretrained_info(path: str | Path) -> dict | None:
    """Read dataset and policy metadata (``meta/info.json``, ``stats.json``, configs) for a pretrained policy.

    Returns a dict with dataset info/stats/unit_mode, or None. Logs warnings on non-fatal errors.
    """
    local = Path(path).expanduser()
    try:
        cfg, cfg_file = _load_train_config(path)
    except Exception as exc:
        log.warning("failed to load train_config for %s: %s", path, exc)
        cfg, cfg_file = None, None

    policy_cfg: dict | None = None
    if local.is_dir():
        p_cfg = local / "config.json"
        if p_cfg.is_file():
            try:
                data = json.loads(p_cfg.read_text())
                if isinstance(data, dict):
                    policy_cfg = data
            except Exception as exc:
                log.warning("failed to read %s: %s", p_cfg, exc)

    roots: list[Path] = []
    if local.is_dir():
        roots.append(local)
    if cfg is not None:
        try:
            roots.extend(_resolve_dataset_roots(cfg, cfg_file))
        except Exception as exc:
            log.warning("failed to resolve dataset roots for %s: %s", path, exc)

    info_dict: dict | None = None
    info_path: Path | None = None
    for root in roots:
        candidates = [root / "meta" / "info.json", root / "info.json"]
        found = False
        for info_file in candidates:
            if info_file.is_file():
                try:
                    data = json.loads(info_file.read_text())
                    if isinstance(data, dict):
                        info_dict = data
                        info_path = info_file
                        found = True
                        break
                except Exception as exc:
                    log.warning("failed to read %s: %s", info_file, exc)
        if found:
            break

    stats_data: dict | None = None
    if info_dict is not None and "stats" in info_dict and isinstance(info_dict["stats"], dict):
        stats_data = info_dict["stats"]
    else:
        stats_candidates: list[Path] = []
        if info_path is not None:
            stats_candidates.append(info_path.parent / "stats.json")
        for root in roots:
            stats_candidates.append(root / "meta" / "stats.json")
            stats_candidates.append(root / "stats.json")
        if local.is_dir():
            stats_candidates.append(local / "meta" / "stats.json")
            stats_candidates.append(local / "stats.json")
        for stats_file in stats_candidates:
            if stats_file.is_file():
                try:
                    s_data = json.loads(stats_file.read_text())
                    if isinstance(s_data, dict):
                        stats_data = s_data
                        break
                except Exception as exc:
                    log.warning("failed to read %s: %s", stats_file, exc)

    if stats_data is not None:
        if info_dict is None:
            info_dict = {"stats": stats_data}
        else:
            info_dict["stats"] = stats_data

    cfg_unit_mode = None
    candidates = [cfg]
    if isinstance(cfg, dict) and isinstance(cfg.get("dataset"), dict):
        candidates.append(cfg["dataset"])
    if isinstance(policy_cfg, dict):
        candidates.append(policy_cfg)
    for candidate in candidates:
        if isinstance(candidate, dict):
            m = candidate.get("unit_mode") or candidate.get("rebot_unit_mode")
            if m:
                cfg_unit_mode = m
                break

    if cfg_unit_mode:
        if info_dict is None:
            info_dict = {"unit_mode": cfg_unit_mode}
        elif "unit_mode" not in info_dict and "rebot_unit_mode" not in info_dict:
            info_dict["unit_mode"] = cfg_unit_mode

    return info_dict


_PREFIX = re.compile(r"[A-Za-z][\w.+-]*:")


def _policy_from_manifest_path(path: Path) -> Policy:
    manifest_file = path if path.is_file() else (path / "policy.json")
    try:
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return OnnxPolicy(path)
    if isinstance(raw, dict) and str(raw.get("model_file", "model.onnx")).lower().endswith(".rmlp"):
        return RmlpPolicy(path)
    return OnnxPolicy(path)


def parse_policy(spec: str, device: str | None = None, task: str = "") -> Policy:
    """``replay:<root>:<episode>``, ``sine:<joint>:<amp>:<period>`` (optional ``scripted:`` prefix),
    ``onnx:<dir>``, ``rmlp:<dir>``, a directory with ``policy.json``, or a LeRobot pretrained path / repo id."""
    s = spec[len("scripted:") :] if spec.startswith("scripted:") else spec
    if s.startswith("replay:"):
        root, sep, ep = s[len("replay:") :].rpartition(":")
        if not sep or not root or not ep.isdigit():
            raise ValueError("replay policy: replay:<dataset root>:<episode index>")
        return ReplayPolicy(root, int(ep))
    if s.startswith("sine:"):
        parts = s[len("sine:") :].split(":")
        if not 1 <= len(parts) <= 3:
            raise ValueError("sine policy: sine:<joint>[:<amp rad>[:<period s>]]")
        j = parts[0]
        amp = float(parts[1]) if len(parts) > 1 else 0.05
        period = float(parts[2]) if len(parts) > 2 else 4.0
        return SinePolicy(j, amp, period)
    if s.startswith("onnx:") and not spec.startswith("scripted:"):
        return OnnxPolicy(s[len("onnx:") :])
    if s.startswith("rmlp:") and not spec.startswith("scripted:"):
        return RmlpPolicy(s[len("rmlp:") :])
    if spec.startswith("scripted:"):
        raise ValueError(f"unknown scripted policy {spec!r}: replay:<root>:<episode> or sine:<joint>:<amp>:<period>")
    local = Path(spec).expanduser()
    if local.is_dir() and (local / "policy.json").is_file():
        if not (local / "config.json").is_file() and not (local / "pretrained_model").is_dir():
            return _policy_from_manifest_path(local)
    elif local.is_file() and local.name == "policy.json":
        return _policy_from_manifest_path(local)
    # a Hub repo id ("org/name") has no colon: "<word>:..." is a mistyped prefix unless it is a local directory
    if _PREFIX.match(spec) and not local.is_dir():
        raise ValueError(
            f"unknown policy prefix in {spec!r}: use onnx:<dir>, rmlp:<dir>, replay:<root>:<episode>, "
            "sine:<joint>:<amp>:<period>, a LeRobot pretrained directory or a Hub repo id"
        )
    return LeRobotPolicy(spec, device=device, task=task)


# --------------------------------------------------------------------------- images


def to_image(frame: Any, size: tuple[int, int] | None) -> np.ndarray:
    """Camera item (``CameraFrame``, ``av.VideoFrame`` or RGB array) -> RGB uint8 (H, W, 3) at ``size`` (H, W)."""
    frame = getattr(frame, "frame", frame)
    if isinstance(frame, np.ndarray):
        arr = np.ascontiguousarray(frame[..., :3], dtype=np.uint8)
        if size is None or arr.shape[:2] == tuple(size):
            return arr
        import av

        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
    if size is None:
        return frame.to_ndarray(format="rgb24")
    h, w = size
    return frame.reformat(width=w, height=h, format="rgb24").to_ndarray()


# --------------------------------------------------------------------------- runner


def _stats_ms(values: Sequence[float]) -> dict | None:
    if not values:
        return None
    a = np.asarray(values, dtype=np.float64) * 1000.0
    return {
        "mean": round(float(a.mean()), 2),
        "p50": round(float(np.percentile(a, 50)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "max": round(float(a.max()), 2),
        "n": len(a),
    }


@dataclass
class CameraClockMapping:
    """Measured affine mapping from camera ``device_ts_ms`` to host monotonic ms."""

    offset_ms: float
    uncertainty_ms: float
    expires_at_ms: float | None = None
    source: str = "measured"

    def __post_init__(self) -> None:
        if isinstance(self.offset_ms, bool) or not isinstance(self.offset_ms, (int, float)):
            raise ValueError(f"offset_ms must be a finite number, got {self.offset_ms!r}")
        self.offset_ms = float(self.offset_ms)
        if not math.isfinite(self.offset_ms):
            raise ValueError(f"offset_ms must be finite, got {self.offset_ms!r}")
        self.uncertainty_ms = _non_negative("uncertainty_ms", self.uncertainty_ms)
        if self.expires_at_ms is not None:
            if isinstance(self.expires_at_ms, bool) or not isinstance(self.expires_at_ms, (int, float)):
                raise ValueError(f"expires_at_ms must be a finite number, got {self.expires_at_ms!r}")
            self.expires_at_ms = float(self.expires_at_ms)
            if not math.isfinite(self.expires_at_ms):
                raise ValueError(f"expires_at_ms must be finite, got {self.expires_at_ms!r}")

    def map_device_ts_ms(
        self,
        device_ts_ms: float,
        *,
        now_ms: float | None = None,
    ) -> tuple[float, float] | None:
        if isinstance(device_ts_ms, bool) or not isinstance(device_ts_ms, (int, float)):
            return None
        dev = float(device_ts_ms)
        if not math.isfinite(dev):
            return None
        now = time.monotonic() * 1000.0 if now_ms is None else float(now_ms)
        if not math.isfinite(now):
            return None
        if self.expires_at_ms is not None and now >= self.expires_at_ms:
            return None
        mapped = dev + self.offset_ms
        if not math.isfinite(mapped) or mapped < 0.0:
            return None
        return (mapped, self.uncertainty_ms)


def measure_camera_clock_mapping(
    sample_device_ts_ms: Callable[[], float],
    *,
    ttl_ms: float | None = None,
    clock_fn: Callable[[], float] | None = None,
) -> CameraClockMapping:
    """Measure a bounded-uncertainty mapping from camera ``device_ts_ms`` to host monotonic ms."""
    if not callable(sample_device_ts_ms):
        raise ValueError("sample_device_ts_ms must be callable")
    clk = (lambda: time.monotonic() * 1000.0) if clock_fn is None else clock_fn
    if not callable(clk):
        raise ValueError("clock_fn must be callable")
    ttl_val = _positive("ttl_ms", ttl_ms) if ttl_ms is not None else None
    t0 = float(clk())
    dev_ts = float(sample_device_ts_ms())
    t1 = float(clk())
    if not (math.isfinite(t0) and math.isfinite(dev_ts) and math.isfinite(t1)):
        raise ValueError("clock_fn and sample_device_ts_ms must return finite numbers")
    rtt = max(0.0, t1 - t0)
    offset_ms = (t0 + t1) / 2.0 - dev_ts
    uncertainty_ms = max(1.0, rtt / 2.0)
    expires_at_ms = (t1 + ttl_val) if ttl_val is not None else None
    return CameraClockMapping(
        offset_ms=offset_ms,
        uncertainty_ms=uncertainty_ms,
        expires_at_ms=expires_at_ms,
        source="measured",
    )


def _probe_camera_clock_mapping(
    _client: Any = None,
    *,
    camera: Any = None,
    ttl_ms: float | None = 30_000.0,
    clock_fn: Callable[[], float] | None = None,
) -> CameraClockMapping | None:
    """Measure a stream-tied camera clock mapping from ``camera`` itself; returns None when unavailable."""
    if camera is None:
        return None

    measure_fn = getattr(camera, "measure_clock_mapping", None)
    if callable(measure_fn):
        try:
            mapping = measure_fn()
            if isinstance(mapping, CameraClockMapping):
                return mapping
        except Exception:
            pass

    for attr in ("sample_device_clock_ms", "device_time_ms"):
        dev_fn = getattr(camera, attr, None)
        if callable(dev_fn):
            try:
                return measure_camera_clock_mapping(
                    lambda fn=dev_fn: float(fn()), ttl_ms=ttl_ms, clock_fn=clock_fn
                )
            except Exception:
                pass
    return None


@dataclass
class RunResult:
    reason: str  # max_seconds | max_steps | policy_done | interrupted | estop | fault | collision_hold | blocked | ...
    detail: str = ""
    policy: str = ""
    follower: str | None = None
    dry_run: bool = False
    fps: int = 0
    servo_hz: float = 0.0
    duration_s: float = 0.0
    steps: int = 0
    late_steps: int = 0
    frames: int = 0
    late_frames: int = 0
    lead_clipped_frames: int = 0
    lead_clips_per_joint: list[int] = field(default_factory=list)
    limit_clipped_frames: int = 0
    camera_repeats: int = 0
    armd_motion_limits: dict[str, int] = field(default_factory=dict)  # observation.motion_limit reasons seen
    parked: bool = False
    park_detail: str = ""
    latency_ms: dict[str, dict | None] = field(default_factory=dict)
    capture_age_ms: float | None = None
    capture_age_known: bool | None = None
    capture_age_source: str | None = None
    clock_uncertainty_ms: float | None = None

    @property
    def ok(self) -> bool:
        return self.reason in ("max_seconds", "max_steps", "policy_done")

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


class _ObservationStream:
    """Read-only WebSocket telemetry subscriber for shadow mode (``--dry-run``).

    Connects to ``/api/v1/ws`` and receives pushed :class:`ArmStatus` observations without
    acquiring a control lease, sending heartbeats, or issuing any actuator commands.
    """

    def __init__(self, client: ArmdClient, *, obs_hz: int | None = None, connect_timeout: float = 5.0) -> None:
        self.client = client
        self.obs_hz = None if obs_hz is None else max(1, int(obs_hz))
        self.connect_timeout = connect_timeout
        self._ws = None
        self._state = threading.Condition()
        self._obs: ArmStatus | None = None
        self._obs_rx: float | None = None
        self._frames = 0
        self._closed_reason: str | None = None
        self._stop = threading.Event()
        self._reader_thread: threading.Thread | None = None

    @property
    def ws_url(self) -> str:
        base = self.client.base_url
        if base.startswith("https://"):
            base = "wss://" + base[len("https://") :]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://") :]
        query = f"?obs_hz={self.obs_hz}" if self.obs_hz else ""
        return f"{base}/api/v1/ws{query}"

    def open(self) -> _ObservationStream:
        if self._ws is not None:
            return self
        ws_url = self.ws_url
        token = getattr(self.client, "operator_token", None)
        if token and hasattr(self.client, "_require_secure_operator_auth"):
            self.client._require_secure_operator_auth(ws_url)
        connect_kw: dict[str, Any] = {"timeout": self.connect_timeout}
        if token:
            connect_kw["headers"] = {"Authorization": f"Bearer {token}"}
        try:
            self._ws = _ws.connect(ws_url, **connect_kw)
        except RebotError:
            raise
        except Exception as exc:
            raise ArmConnectionError(f"Cannot open read-only observation stream {ws_url}: {exc}") from exc
        self._stop.clear()
        self._reader_thread = threading.Thread(target=self._reader, name="shadow-obs-reader", daemon=True)
        self._reader_thread.start()
        try:
            self.wait_for_observation(timeout=self.connect_timeout)
        except BaseException:
            self.close()
            raise
        return self

    def _reader(self) -> None:
        ws = self._ws
        try:
            while not self._stop.is_set():
                text = ws.recv()
                try:
                    msg = json.loads(text)
                except (TypeError, ValueError):
                    continue
                if isinstance(msg, dict) and msg.get("type") is None and "positions" in msg and "safety_state" in msg:
                    obs = ArmStatus.from_dict(msg)
                    rx = time.monotonic()
                    with self._state:
                        self._obs = obs
                        self._obs_rx = rx
                        self._frames += 1
                        self._state.notify_all()
        except _ws.WebSocketClosed as exc:
            reason = f"WebSocket closed ({exc})"
        except Exception as exc:  # pragma: no cover - defensive
            reason = f"reader failed: {type(exc).__name__}: {exc}"
        else:
            reason = "stream closed"
        with self._state:
            self._closed_reason = reason
            self._state.notify_all()

    def wait_for_observation(self, timeout: float = 2.0) -> ArmStatus:
        with self._state:
            start = self._frames
            if not self._state.wait_for(lambda: self._frames > start or self._closed_reason, timeout):
                raise ArmConnectionError("No telemetry from armd")
            if self._closed_reason is not None:
                raise ArmConnectionError(self._closed_reason)
            assert self._obs is not None
            return self._obs

    def latest_observation(self) -> ArmStatus | None:
        with self._state:
            if self._closed_reason is not None:
                raise ArmConnectionError(self._closed_reason)
            return self._obs

    def latest_observation_timed(self) -> tuple[float, ArmStatus] | None:
        with self._state:
            if self._closed_reason is not None:
                raise ArmConnectionError(self._closed_reason)
            return None if self._obs is None or self._obs_rx is None else (self._obs_rx, self._obs)

    def close(self) -> None:
        self._stop.set()
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        t, self._reader_thread = self._reader_thread, None
        if t is not None and t is not threading.current_thread():
            t.join(timeout=2.0)


class _InferenceWorker:
    """Runs ``policy.select`` on a daemon thread so the main loop can wait with a bound. A call that does
    not return in time is abandoned (the thread stays blocked; the runner stops and cleans up).
    :meth:`close` ends the thread: at once when idle, else when the abandoned call returns."""

    def __init__(self, policy: Policy, wake: threading.Event) -> None:
        self.policy, self.wake = policy, wake
        self._req: queue.Queue = queue.Queue()
        self._done = threading.Event()
        self._out: tuple[Any, BaseException | None] = (None, None)
        self.busy = False
        self.thread = threading.Thread(target=self._run, name="policy-inference", daemon=True)
        policy._inference_thread = self.thread
        self.thread.start()

    def close(self, timeout: float) -> bool:
        """Stop the thread (sentinel) and wait up to ``timeout``; True when it has ended. An abandoned
        call is not waited for: the thread ends when it returns."""
        self._req.put(None)
        if not self.busy:
            self.thread.join(timeout)
        self._out = (None, None)
        return not self.thread.is_alive()

    def _run(self) -> None:
        while True:
            item = self._req.get()
            if item is None:
                return
            fn, args, kwargs = item
            try:
                self._out = (fn(*args, **kwargs), None)
            except BaseException as exc:
                self._out = (None, exc)
            self._done.set()
            self.wake.set()

    def call(self, args: tuple, timeout: float) -> tuple[bool, Any]:
        """``(True, action)`` or ``(False, None)`` on timeout / wake-up by a stop; re-raises the policy's error."""
        return self.call_fn(self.policy.select, args, {}, timeout)

    def call_fn(self, fn: Any, args: tuple, kwargs: dict[str, Any], timeout: float) -> tuple[bool, Any]:
        """Run ``fn(*args, **kwargs)`` on the worker thread with a bounded wait."""
        if self.busy:
            return False, None  # a previous call is still running
        self._done.clear()
        self.busy = True
        self._req.put((fn, args, kwargs))
        end = time.monotonic() + max(0.0, timeout)
        while not self._done.is_set():
            left = end - time.monotonic()
            if left <= 0 or not self.wake.wait(left):
                return False, None
            self.wake.clear()
            if not self._done.is_set():
                return False, None  # woken by request_stop
        self.busy = False
        value, exc = self._out
        if exc is not None:
            raise exc
        return True, value


class _Segment:
    """Linear interpolation from ``start`` to ``end`` over [t0, t0 + duration], then hold ``end``."""

    def __init__(self, start: np.ndarray, end: np.ndarray, t0: float, duration: float) -> None:
        self.start, self.end, self.t0, self.duration = start, end, t0, duration

    def at(self, t: float) -> np.ndarray:
        if self.duration <= 0:
            return self.end
        a = min(1.0, max(0.0, (t - self.t0) / self.duration))
        return self.start + (self.end - self.start) * a


def _check_lerobot_calib_compatible(
    lerobot_calib: str | Path | None,
    action_units: str,
    state_units: str,
) -> None:
    if lerobot_calib is not None and ("deg" in (action_units, state_units)):
        raise RunnerError(
            "--lerobot-calib is incompatible with 'deg' unit mode; it calibrates 'so101_norm' [-100, 100] ranges"
        )


class PolicyRunner:
    """One policy run on one armd. ``client`` is a :class:`rebot.client.ArmdClient`; ``camera`` is any
    source with ``latest() -> (host_monotonic_s, frame) | None`` (optional ``start()``,
    ``wait_first(timeout)``, ``close()``), e.g. :class:`rebot_companion.lerobot_recorder.CameraStream`.
    """

    def __init__(
        self,
        client: ArmdClient,
        policy: Policy,
        camera: Any = None,
        *,
        fps: int | None = None,
        servo_hz: float = 50.0,
        max_seconds: float = 60.0,
        max_steps: int | None = None,
        park: bool = True,
        operator_present: bool = False,
        dry_run: bool = False,
        max_start_gap_rad: float = 0.5,
        ramp_seconds: float = 2.0,
        speed_scale: float = 0.3,
        ema_alpha: float = 1.0,
        strict_manifest: bool | None = None,
        stall_s: float = 1.0,
        max_frame_age_s: float = 0.5,
        max_obs_age_s: float | None = None,
        log_path: str | Path | None = None,
        client_id: str | None = None,
        connect_timeout: float = 5.0,
        send_timeout_s: float = SEND_TIMEOUT_S,
        sender_join_s: float = 2 * SEND_TIMEOUT_S,
        action_units: str = "auto",
        state_units: str = "auto",
        override_unit_mode: bool = False,
        lerobot_calib: str | Path | None = None,
        io_sender: Any = None,
        release_gate: str | Path | ReleaseGate | None = None,
        write_shadow_evidence: str | Path | None = None,
        shadow_evidence: str | Path | None = None,
        scene_id: str | None = None,
        tool_id: str | None = None,
        calibration_digest: str | None = None,
        embedding_publisher: EmbeddingPublisher | None = None,
        camera_clock_mapping: CameraClockMapping | None = None,
    ) -> None:
        if fps is None and policy.fps is None:
            raise ValueError(f"fps of {policy.name} is unknown ({policy.fps_problem or 'not given'}): pass --fps")
        if fps is not None and policy.fps is not None and fps != policy.fps:
            log.warning("fps %s differs from the %d fps %s was made for", fps, policy.fps, policy.name)
        fps_v = _positive("fps", policy.fps if fps is None else fps)
        if fps_v != int(fps_v):
            raise ValueError(f"fps must be a whole number, got {fps!r}")
        self.fps = int(fps_v)
        p_manifest = getattr(policy, "manifest", None)
        p_chunk_size = _policy_chunk_size(policy)
        if isinstance(p_manifest, OnnxPolicyManifest) and p_manifest.chunk_size > 1:
            try:
                validate_chunking_horizon(p_manifest.chunking, self.fps)
            except ValueError as exc:
                raise RunnerError(str(exc)) from exc
        elif p_chunk_size > 1:
            try:
                validate_chunking_horizon(
                    {
                        "chunk_size": p_chunk_size,
                        "replan_every": _policy_replan_every(policy),
                    },
                    self.fps,
                )
            except ValueError as exc:
                raise RunnerError(str(exc)) from exc
        self.servo_hz = _positive("servo_hz", servo_hz)
        if self.servo_hz < 10:
            raise ValueError("servo_hz must be >= 10 (armd drops a stream 200 ms after its last frame)")
        self.max_seconds = _positive("max_seconds", max_seconds)
        if max_steps is not None and (isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1):
            raise ValueError(f"max_steps must be a whole number >= 1, got {max_steps!r}")
        self.max_steps = max_steps
        self.dry_run = bool(dry_run)
        if write_shadow_evidence is not None and not self.dry_run:
            raise RunnerError("--write-shadow-evidence can only be used with --dry-run")
        self.release_gate = release_gate
        self.write_shadow_evidence = Path(write_shadow_evidence) if write_shadow_evidence is not None else None
        self.shadow_evidence = Path(shadow_evidence) if shadow_evidence is not None else None
        self.scene_id = scene_id
        self.tool_id = tool_id
        self.calibration_digest = calibration_digest
        self._shadow_run_id: str | None = None
        self.max_start_gap_rad = _positive("max_start_gap_rad", max_start_gap_rad)
        self.ramp_seconds = _non_negative("ramp_seconds", ramp_seconds)
        self.speed_scale = _bounded_float("speed_scale", speed_scale, 0.1, 1.0, lo_inclusive=True)
        self.ema_alpha = _bounded_float("ema_alpha", ema_alpha, 0.0, 1.0, lo_inclusive=False)
        self.strict_manifest = strict_manifest
        self.stall_s = _positive("stall_s", stall_s)
        self.max_frame_age_s = _positive("max_frame_age_s", max_frame_age_s)
        # None: max(0.1 s, 3 observation periods) at the rate armd actually sends, resolved at start
        self._obs_age_explicit = max_obs_age_s is not None
        self.max_obs_age_s = _positive("max_obs_age_s", max_obs_age_s) if self._obs_age_explicit else 0.1
        self.obs_hz = int(max(self.servo_hz, 50))  # requested observation rate
        self._control_hz: float | None = None
        self.client = client
        self.policy = policy
        self.camera = camera
        self.embedding_publisher = embedding_publisher
        self._camera_clock_mapping: CameraClockMapping | None = camera_clock_mapping
        self._last_mapped_device_ts_ms: float | None = None
        self._last_camera_reconnect_count: Any = (
            getattr(camera, "reconnect_count", None) if camera is not None else None
        )
        self._last_emb_cam_seq: Any = None
        self._last_emb_cam_rx: float | None = None
        self._last_emb_cam_cap_ms: float | None = None
        self._last_emb_cam_unc_ms: float = 0.0
        self._emb_max_staleness_ms: float | None = None
        self._emb_max_window_span_ms: float | None = None
        self._last_step_vision_rx: float | None = None
        self._last_step_embedding_prov: ChunkEmbeddingProvenance | None = None
        self._step0_origin: float = 0.0
        self._step0_committed_period: int | None = None
        self._run_epoch_id: int = 1
        self._lease_gen: int = 1
        self._emb_ramp_target_deadline_ms: float | None = None
        self._last_attached_emb_meta: dict[str, Any] | None = None
        self._emb_capture_age_known: bool | None = None
        self._emb_capture_age_ms: float | None = None
        self._emb_capture_age_source: str | None = None
        self._emb_clock_uncertainty_ms: float | None = None
        self.park = park
        self.operator_present = operator_present
        self.log_path = Path(log_path) if log_path else None
        self.client_id = client_id
        self.connect_timeout = connect_timeout
        self.action_units_requested = action_units
        self.state_units_requested = state_units
        self.override_unit_mode = bool(override_unit_mode)
        self.lerobot_calib = lerobot_calib
        p_name = getattr(policy, "name", None)
        if p_name == "sine" or (isinstance(p_name, str) and p_name.startswith("sine:")):
            preview_action_units = "rad"
            preview_state_units = "rad"
        else:
            p_info = getattr(policy, "info", None)
            info_dict = p_info if isinstance(p_info, dict) else None
            try:
                preview_action_units = units.resolve_unit_mode(action_units, info_dict, require_metadata=False)
                preview_state_units = units.resolve_unit_mode(state_units, info_dict, require_metadata=False)
            except ValueError as exc:
                raise RunnerError(str(exc)) from exc
        _check_lerobot_calib_compatible(self.lerobot_calib, preview_action_units, preview_state_units)

        self._lerobot_limits: list[tuple[float, float]] | None = None
        self._lerobot_closed_rad: float | None = None
        self._lerobot_open_rad: float | None = None
        self._lerobot_calib_digest: str | None = None
        self._recorded_limits: list[tuple[float, float]] | None = None
        self._recorded_closed_rad: float | None = None
        self._recorded_open_rad: float | None = None
        self.action_units = "rad"
        self.state_units = "rad"
        self.dof = len(JOINT_NAMES)
        self.gripper_joint: int | None = 6
        self.closed_rad: float = 0.0
        self.open_rad: float = -5.7
        self.schema: ObservationSchema | None = None
        # The sender's in-flight send ends within send_timeout_s; joining it must allow for that plus margin,
        # else a slow but healthy send would be treated as a stuck sender (REST e-stop).
        self.send_timeout_s = _positive("send_timeout_s", send_timeout_s)
        self.sender_join_s = _positive("sender_join_s", sender_join_s)
        if self.sender_join_s < 1.5 * self.send_timeout_s:
            raise ValueError(
                f"sender_join_s ({sender_join_s}) must be >= 1.5 x send_timeout_s ({self.send_timeout_s:g} s)"
            )
        if policy.image_key and camera is None:
            raise RunnerError(f"policy reads {policy.image_key}: a camera is required")
        if _is_video_embedding_policy(policy):
            if embedding_publisher is None:
                raise RunnerError(f"policy {policy.name} uses video_embedding: an EmbeddingPublisher is required")
            p_enc_sha = getattr(policy, "encoder_artifact_sha256", None)
            p_prep_sha = getattr(policy, "preprocess_config_sha256", None)
            if p_enc_sha and embedding_publisher.encoder_artifact_sha256 != p_enc_sha:
                raise RunnerError(
                    f"EmbeddingPublisher encoder_artifact_sha256 ({embedding_publisher.encoder_artifact_sha256}) "
                    f"does not match policy ({p_enc_sha})"
                )
            if p_prep_sha and embedding_publisher.preprocess_config_sha256 != p_prep_sha:
                raise RunnerError(
                    f"EmbeddingPublisher preprocess_config_sha256 ({embedding_publisher.preprocess_config_sha256}) "
                    f"does not match policy ({p_prep_sha})"
                )
            if embedding_publisher.embedding_dim != int(getattr(policy, "embedding_dim", 0)):
                raise RunnerError(
                    f"EmbeddingPublisher embedding_dim ({embedding_publisher.embedding_dim}) "
                    f"does not match policy ({getattr(policy, 'embedding_dim', None)})"
                )
            if embedding_publisher.history_len != int(getattr(policy, "history_len", 0)):
                raise RunnerError(
                    f"EmbeddingPublisher history_len ({embedding_publisher.history_len}) "
                    f"does not match policy ({getattr(policy, 'history_len', None)})"
                )
            manifest_vis = getattr(getattr(policy, "manifest", None), "vision", None)
            if isinstance(manifest_vis, dict):
                manifest_stale = _effective_embedding_staleness_ms(manifest_vis, self.fps)
                manifest_span = float(manifest_vis["max_window_span_ms"])
                with embedding_publisher.ring_buffer._lock:
                    eff_stale = min(float(embedding_publisher.ring_buffer.max_staleness_ms), manifest_stale)
                    eff_span = min(float(embedding_publisher.ring_buffer.max_window_span_ms), manifest_span)
                    if embedding_publisher.history_len > 1 and eff_span < eff_stale:
                        raise RunnerError(
                            f"Clamped max_window_span_ms ({eff_span:g}) < max_staleness_ms ({eff_stale:g}) "
                            "for history_len > 1"
                        )
                    embedding_publisher.ring_buffer.max_staleness_ms = eff_stale
                    embedding_publisher.ring_buffer.max_window_span_ms = eff_span
                self._emb_max_staleness_ms = eff_stale
                self._emb_max_window_span_ms = eff_span

        self.session: ArmSession | None = None
        self._obs_stream: _ObservationStream | None = None
        self.lead = DEFAULT_LEAD_RAD
        self.limits: list[tuple[float, float]] = []
        self.max_velocities: list[float] = []
        self.result = RunResult(
            reason="", policy=policy.name, dry_run=self.dry_run, fps=self.fps, servo_hz=self.servo_hz
        )
        self._stop = threading.Event()
        self._wake = threading.Event()  # set by request_stop and by a finished inference
        self._worker: _InferenceWorker | None = None
        self._ran = False  # a runner runs once
        # _lock guards the segment and the last committed frame; it is never held across I/O.
        self._lock = threading.RLock()
        # _send_lock is held across "stop requested?" + the servo send only. request_stop takes it with a
        # timeout, so after it returns no further frame is sent unless the sender is stuck in a send
        # (then _stop_sender fails closed). _reason_lock only guards the stop reason.
        self._send_lock = threading.RLock()
        self._reason_lock = threading.Lock()
        self._segment: _Segment | None = None
        self._last_sent: np.ndarray | None = None
        self._last_target_t = 0.0
        self._deadline = math.inf  # monotonic end of the stream, set when it starts
        self._sender: threading.Thread | None = None
        self._ramp_done = threading.Event()
        self._ramp_done.set()
        self._ramp_start: np.ndarray | None = None
        self._ramp_target: np.ndarray | None = None
        self._ramp_duration: float = 0.0
        self._ramp_t0: float = 0.0
        self._smoothed_target: np.ndarray | None = None
        self._lat: dict[str, list[float]] = {
            "obs_age": [],
            "camera_age": [],
            "inference": [],
            "step_lag": [],
            "send_lag": [],
        }
        self._log_file = None
        self._last_seq: Any = None
        self._streaming = False
        self.io_sender = io_sender
        self._last_io_sent: dict[str, Any] = {}
        self._sandbox_io_checked: bool = False
        self._sandbox_io_enabled: bool = bool(io_sender is not None)
        base_url = getattr(client, "base_url", None)
        if isinstance(base_url, str) and base_url:
            from urllib.parse import urlparse

            parsed = urlparse(base_url)
            self.host = parsed.hostname or "127.0.0.1"
            self.port = parsed.port or 8765
        else:
            raw_host = getattr(client, "host", None)
            raw_port = getattr(client, "port", None)
            self.host = raw_host if isinstance(raw_host, str) else "127.0.0.1"
            self.port = raw_port if isinstance(raw_port, int) else 8765

        self._torque_sent = False  # torque-on was sent: the arm may be armed, so cleanup stops and parks
        self._stopping = False  # stop/cleanup in progress: handle_signal ignores further signals

    def _is_learned_policy(self) -> bool:
        """Positive whitelist: only exact ReplayPolicy and SinePolicy types are allowed as scripted policies."""
        return type(self.policy) not in (ReplayPolicy, SinePolicy)

    # ---- stop bookkeeping ----------------------------------------------------

    def handle_signal(self, signum: int, frame: Any = None) -> None:
        """SIGINT / SIGTERM handler (install on the main thread, which calls :meth:`run`). The first signal
        while the run is active raises KeyboardInterrupt, which stops the run on its normal path. Once a stop
        is in progress, later signals are ignored so stop, e-stop and park complete."""
        if self._stopping or self._stop.is_set():
            os.write(2, b"rebot-policy: stopping; finishing stop and park\n")  # print() is not reentrant
            return
        self._stopping = True
        raise KeyboardInterrupt

    def request_stop(self, reason: str, detail: str = "") -> None:
        """First reason wins. Cancels the stream first; returns after any in-flight frame has been written."""
        self._stop.set()
        self._wake.set()
        if isinstance(self.policy, _ManifestPolicyBase):
            self.policy.clear_chunk_buffer()
        # Wait for an in-flight frame (bounded by the send timeout). If the lock is not free within
        # sender_join_s the sender is stuck; _stop_sender then fails closed.
        locked = self._send_lock.acquire(timeout=self.sender_join_s)
        try:
            with self._reason_lock:  # never held across anything that blocks
                first = not self.result.reason
                if first:
                    self.result.reason, self.result.detail = reason, detail
        finally:
            if locked:
                self._send_lock.release()
        if first:
            log.warning("stop: %s %s", reason, detail)

    def _check_telemetry(self, timed: tuple[float, ArmStatus] | None, now: float) -> tuple[str, str] | None:
        """Age and shape of the newest observation (before every servo frame and policy step)."""
        if timed is None:
            return "stale_observation", "no observation"
        rx, obs = timed
        age = now - rx
        if age > self.max_obs_age_s:
            return "stale_observation", f"newest observation is {age * 1000:.0f} ms old"
        pos = obs.positions
        if len(pos) != self.dof or not all(math.isfinite(p) for p in pos):
            return "bad_observation", f"positions {pos}"
        return None

    def _check(self, obs: ArmStatus, count: bool = False) -> tuple[str, str] | None:
        if obs.safety_state == "EStop":
            return "estop", "E-stop latched"
        if obs.safety_state == "Fault":
            return "fault", obs.fault_code or str(obs.fault_reason or "")
        if obs.collision and obs.collision.get("active"):
            return "collision_hold", f"joint {obs.collision.get('joint')}"
        ml = obs.motion_limit
        if ml:
            reason = str(ml.get("reason"))
            if count:  # once per servo frame
                self.result.armd_motion_limits[reason] = self.result.armd_motion_limits.get(reason, 0) + 1
            if reason == "blocked":
                return "blocked", f"armd held a blocked joint (index {ml.get('joint')})"
        if not obs.is_torqued or not obs.is_operational:
            return "not_armed", f"state {obs.safety_state}, torque {'on' if obs.is_torqued else 'off'}"
        s = self.session
        if s is not None and s.lease_lost is not None:
            return "lease_lost", str(s.lease_lost.get("reason", ""))
        return None

    # ---- setup ---------------------------------------------------------------

    def _read_arm(self) -> None:
        follower = None
        try:
            describe = self.client.get_safety_describe()
            follower = (describe.get("device") or {}).get("follower")
            hz = (describe.get("timing") or {}).get("control_hz")
            if isinstance(hz, (int, float)) and math.isfinite(hz) and hz > 0:
                self._control_hz = float(hz)
        except (RebotError, OSError, ValueError) as exc:
            log.info("no safety description (%s); follower unknown", exc)
        self.result.follower = follower
        if not self.dry_run and follower not in SIM_FOLLOWERS:
            policy_manifest = getattr(self.policy, "manifest", None)
            is_rmlp = isinstance(self.policy, RmlpPolicy) or (
                isinstance(policy_manifest, OnnxPolicyManifest)
                and str(policy_manifest.model_file).lower().endswith(".rmlp")
            )
            is_video_emb = _is_video_embedding_policy(self.policy)
            if is_video_emb:
                extra = " (and RMLP_PC_LIVE_FORBIDDEN)" if is_rmlp else ""
                raise PolicyGateError(
                    f"VIDEO_EMBEDDING_PC_LIVE_FORBIDDEN{extra}: armd follower is {follower or 'unknown'} "
                    "(not mock/sim); PC live execution of video_embedding policies is forbidden. "
                    "Use --dry-run (shadow mode) on PC, or run onboard via armd live_gated."
                )
            if is_rmlp:
                raise PolicyGateError(
                    f"RMLP_PC_LIVE_FORBIDDEN: armd follower is {follower or 'unknown'} "
                    "(not mock/sim); PC live execution of .rmlp policies is forbidden. "
                    "Use --dry-run (shadow mode) on PC, or run onboard via armd live_gated."
                )
            if self._is_learned_policy():
                if self.release_gate is None:
                    raise RunnerError(
                        f"armd follower is {follower or 'unknown'} (not mock/sim): live execution of learned policy "
                        f"{self.policy.name!r} on real hardware is blocked pending the P1 release gate, "
                        "even when --i-am-at-the-arm is set. Use --dry-run (shadow mode) to evaluate without actuation."
                    )
                if not isinstance(self.policy, OnnxPolicy):
                    raise RunnerError(
                        f"armd follower is {follower or 'unknown'} (not mock/sim): --release-gate only supports "
                        f"OnnxPolicy (rebot-onnx-policy/v1), got {type(self.policy).__name__}."
                    )
                if not self.operator_present:
                    raise RunnerError(
                        f"armd follower is {follower or 'unknown'} (not mock/sim): live execution with --release-gate "
                        "still requires --i-am-at-the-arm."
                    )
            elif not self.operator_present:
                raise RunnerError(
                    f"armd follower is {follower or 'unknown'} (not mock/sim): the policy would move a real arm. "
                    "Stand at the arm with a way to cut power and pass --i-am-at-the-arm."
                )
        res = self.client.request("GET", "/api/v1/observation/schema")
        res.raise_for_status()
        raw_schema = res.json()
        schema = ObservationSchema.from_dict(raw_schema)
        self.schema = schema
        self.dof = schema.dof
        self.gripper_joint = schema.gripper_joint

        try:
            limits = [
                (float(lim["min_position"]), float(lim["max_position"])) for lim in raw_schema.get("limits") or []
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise RunnerError(f"armd schema joint limits are malformed: {exc}") from exc
        if len(limits) != self.dof or not all(
            math.isfinite(lo) and math.isfinite(hi) and hi - lo > 2 * LIMIT_MARGIN for lo, hi in limits
        ):
            raise RunnerError(f"armd schema joint limits are unusable (need {self.dof} finite min < max): {limits}")
        self.limits = limits

        max_velocities: list[float] = []
        for idx, lim in enumerate(raw_schema.get("limits") or []):
            raw_v = lim.get("max_velocity") if isinstance(lim, dict) else getattr(lim, "max_velocity", None)
            if raw_v is None:
                max_velocities.append(DEFAULT_MAX_VELOCITY_RAD_S)
            else:
                if isinstance(raw_v, bool):
                    raise RunnerError(f"armd schema joint {idx + 1} max_velocity must be numeric, got {raw_v!r}")
                try:
                    vf = float(raw_v)
                except (TypeError, ValueError) as exc:
                    raise RunnerError(f"armd schema joint {idx + 1} max_velocity is malformed: {exc}") from exc
                if not math.isfinite(vf) or vf <= 0:
                    raise RunnerError(
                        f"armd schema joint {idx + 1} max_velocity must be finite > 0, got {raw_v!r}"
                    )
                max_velocities.append(vf)
        self.max_velocities = max_velocities

        self.closed_rad, self.open_rad = units.resolve_schema_gripper_bounds(
            schema.gripper_policy, limits, self.gripper_joint
        )

        if self.lerobot_calib is not None:
            if not (
                self.dof == 6 and self.gripper_joint == 5 and (self.schema is None or self.schema.arm_dof in (None, 5))
            ):
                raise RunnerError(
                    f"--lerobot-calib requires a 6-DOF arm with gripper_joint=5 (got dof={self.dof}, "
                    f"gripper_joint={self.gripper_joint}, arm_dof={getattr(self.schema, 'arm_dof', None)})"
                )
            if self.schema is None or getattr(self.schema, "feetech_joints", None) is None:
                log.warning(
                    "PolicyRunner: --lerobot-calib used but follower feetech_joints schema is missing; "
                    "assuming default direction and center ticks"
                )
            calib_path = Path(self.lerobot_calib).expanduser().resolve()
            if not calib_path.is_file():
                raise RunnerError(f"calibration file not found: {calib_path}")
            try:
                calib_bytes = calib_path.read_bytes()
            except OSError as exc:
                raise RunnerError(f"failed to read calibration file {calib_path}: {exc}") from exc
            if not calib_bytes:
                raise RunnerError(f"calibration file is empty: {calib_path}")
            self._lerobot_calib_digest = hashlib.sha256(calib_bytes).hexdigest()
            tmp_calib: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    suffix=".json",
                    delete=False,
                ) as tf:
                    tmp_calib = tf.name
                    tf.write(calib_bytes)
                    tf.flush()
                l_limits, l_closed, l_open = units.load_lerobot_norm_bounds(tmp_calib, schema=self.schema)
            finally:
                if tmp_calib is not None:
                    try:
                        os.unlink(tmp_calib)
                    except OSError:
                        pass
            self._lerobot_limits = l_limits
            self._lerobot_closed_rad = l_closed
            self._lerobot_open_rad = l_open

        lead = raw_schema.get("servo_max_lead_rad")
        self.lead = float(lead) if isinstance(lead, (int, float)) and lead > 0 else DEFAULT_LEAD_RAD

        policy_dof = None
        if hasattr(self.policy, "action_dim") and self.policy.action_dim is not None:
            policy_dof = self.policy.action_dim
        elif (
            hasattr(self.policy, "actions")
            and hasattr(self.policy.actions, "shape")
            and len(self.policy.actions.shape) > 1
        ):
            policy_dof = int(self.policy.actions.shape[1])
        elif hasattr(self.policy, "dof"):
            policy_dof = self.policy.dof

        if policy_dof is not None and policy_dof != self.dof:
            raise RunnerError(f"policy action dimension ({policy_dof}) does not match arm DOF ({self.dof})")

        raw_as = getattr(self.policy, "action_space", None)
        if isinstance(raw_as, str) and raw_as != "joint_positions":
            raise RunnerError(
                f"policy {self.policy.name!r} uses action_space={raw_as!r}; only 'joint_positions' is supported"
            )
        manifest = getattr(self.policy, "manifest", None)
        if isinstance(manifest, OnnxPolicyManifest):
            effective_strict = (follower not in SIM_FOLLOWERS) or bool(self.strict_manifest)
            try:
                validate_execution_contract(
                    manifest,
                    schema,
                    follower=follower,
                    strict=effective_strict,
                )
            except ValueError as exc:
                raise RunnerError(str(exc)) from exc

        if isinstance(self.policy, SinePolicy):
            self.policy.bind_schema(schema)

        prof = (schema.profile_id or "").lower()
        is_so_arm = (
            prof.startswith("so_arm")
            or prof.startswith("so-arm")
            or schema.arm_dof == 5
            or (self.dof == 6 and self.gripper_joint is not None)
        )
        is_learned_or_replay = isinstance(self.policy, (LeRobotPolicy, ReplayPolicy, OnnxPolicy, RmlpPolicy))
        require_meta = is_learned_or_replay and is_so_arm

        policy_info = getattr(self.policy, "info", None)
        if isinstance(self.policy, LeRobotPolicy) and policy_info is None:
            extracted_stats = None
            for proc in (getattr(self.policy, "pre", None), getattr(self.policy, "post", None)):
                if proc is not None and hasattr(proc, "stats") and isinstance(proc.stats, dict):
                    extracted_stats = proc.stats
                    break
            if extracted_stats:
                policy_info = {"stats": extracted_stats}
            elif not is_so_arm:
                log.warning("LeRobotPolicy metadata/stats unavailable; falling back to rad units on 7-DOF arm")

        if isinstance(self.policy, SinePolicy):
            if self.action_units_requested not in ("auto", "rad") or self.state_units_requested not in ("auto", "rad"):
                raise RunnerError("sine policy works in radians only; omit --state-units/--action-units or pass 'rad'")
            self.action_units = "rad"
            self.state_units = "rad"
        else:
            try:
                self.action_units = units.resolve_unit_mode(
                    self.action_units_requested, policy_info, require_metadata=require_meta
                )
                self.state_units = units.resolve_unit_mode(
                    self.state_units_requested, policy_info, require_metadata=require_meta
                )
            except ValueError as exc:
                raise RunnerError(str(exc)) from exc

        _check_lerobot_calib_compatible(self.lerobot_calib, self.action_units, self.state_units)

        if isinstance(policy_info, dict):
            meta_unit = policy_info.get("unit_mode") or policy_info.get("rebot_unit_mode")
            if meta_unit is not None:
                meta_unit_str = str(meta_unit).strip()
                if meta_unit_str:
                    if self.action_units_requested != "auto" and self.action_units_requested != meta_unit_str:
                        if not self.override_unit_mode:
                            raise RunnerError(
                                f"explicit action_units {self.action_units_requested!r} conflicts with policy "
                                f"metadata unit_mode {meta_unit_str!r}; pass --override-unit-mode to force"
                            )
                        log.warning(
                            "explicit action_units %r differs from policy metadata unit_mode %r",
                            self.action_units_requested,
                            meta_unit_str,
                        )
                    if self.state_units_requested != "auto" and self.state_units_requested != meta_unit_str:
                        if not self.override_unit_mode:
                            raise RunnerError(
                                f"explicit state_units {self.state_units_requested!r} conflicts with policy "
                                f"metadata unit_mode {meta_unit_str!r}; pass --override-unit-mode to force"
                            )
                        log.warning(
                            "explicit state_units %r differs from policy metadata unit_mode %r",
                            self.state_units_requested,
                            meta_unit_str,
                        )

        if (
            any(m in ("so101_norm", "deg") for m in (self.action_units, self.state_units))
            and self.lerobot_calib is None
        ):
            norm_b = policy_info.get("normalization_bounds") if isinstance(policy_info, dict) else None
            if isinstance(norm_b, dict) and ("limits" in norm_b or "closed_rad" in norm_b or "open_rad" in norm_b):
                rec_lims = norm_b.get("limits")
                if rec_lims is not None:
                    if not isinstance(rec_lims, (list, tuple)) or len(rec_lims) != self.dof:
                        lims_len = len(rec_lims) if isinstance(rec_lims, (list, tuple)) else "invalid"
                        raise RunnerError(
                            f"normalization_bounds limits length ({lims_len}) does not match arm DOF ({self.dof})"
                        )
                    parsed_lims = []
                    for i, lim in enumerate(rec_lims):
                        if not isinstance(lim, (list, tuple)) or len(lim) != 2:
                            raise RunnerError(
                                f"normalization_bounds limits[{i}] must be sequence of length 2, got {lim!r}"
                            )
                        try:
                            lo = float(lim[0])
                            hi = float(lim[1])
                        except (ValueError, TypeError) as exc:
                            raise RunnerError(
                                f"normalization_bounds limits[{i}] values must be floats, got {lim!r}: {exc}"
                            ) from exc
                        if not (math.isfinite(lo) and math.isfinite(hi)):
                            raise RunnerError(
                                f"normalization_bounds limits[{i}] values must be finite floats, got ({lo}, {hi})"
                            )
                        if abs(hi - lo) <= 1e-6:
                            raise RunnerError(
                                f"normalization_bounds limits[{i}] range must satisfy "
                                f"abs(hi - lo) > 1e-6, got ({lo}, {hi})"
                            )
                        parsed_lims.append((lo, hi))
                    self._recorded_limits = parsed_lims

                if "closed_rad" in norm_b and norm_b.get("closed_rad") is not None:
                    val = norm_b["closed_rad"]
                    try:
                        c_rad = float(val)
                    except (ValueError, TypeError) as exc:
                        raise RunnerError(f"normalization_bounds closed_rad must be float, got {val!r}: {exc}") from exc
                    if not math.isfinite(c_rad):
                        raise RunnerError(f"normalization_bounds closed_rad must be finite, got {val!r}")
                    self._recorded_closed_rad = c_rad

                if "open_rad" in norm_b and norm_b.get("open_rad") is not None:
                    val = norm_b["open_rad"]
                    try:
                        o_rad = float(val)
                    except (ValueError, TypeError) as exc:
                        raise RunnerError(f"normalization_bounds open_rad must be float, got {val!r}: {exc}") from exc
                    if not math.isfinite(o_rad):
                        raise RunnerError(f"normalization_bounds open_rad must be finite, got {val!r}")
                    self._recorded_open_rad = o_rad

                if self._recorded_closed_rad is not None and self._recorded_open_rad is not None:
                    if abs(self._recorded_open_rad - self._recorded_closed_rad) <= 1e-6:
                        raise RunnerError(
                            f"normalization_bounds open_rad ({self._recorded_open_rad}) and "
                            f"closed_rad ({self._recorded_closed_rad}) must satisfy abs(open_rad - closed_rad) > 1e-6"
                        )
            elif (self.action_units == "so101_norm" or self.state_units == "so101_norm") and not (
                isinstance(policy_info, dict) and policy_info.get("rebot_unit_mode")
            ):
                log.warning(
                    "so101_norm is active without --lerobot-calib and without 'rebot_unit_mode' in metadata; "
                    "normalizing using armd schema joint limits (rebot-record convention). "
                    "If running an external LeRobot policy, pass --lerobot-calib <calib.json> to align motor ranges."
                )

        if self.release_gate is not None and not self.dry_run:
            if not isinstance(self.policy, OnnxPolicy):
                raise RunnerError(
                    f"--release-gate only supports OnnxPolicy (rebot-onnx-policy/v1), got {type(self.policy).__name__}"
                )
            policy_sha256 = getattr(self.policy, "policy_sha256", None)
            policy_manifest = getattr(self.policy, "manifest", None)
            if not isinstance(policy_sha256, str) or not isinstance(policy_manifest, OnnxPolicyManifest):
                raise RunnerError(
                    "OnnxPolicy is missing immutable snapshot digest/manifest; cannot verify release gate"
                )
            if self.action_units != self.state_units:
                raise RunnerError(
                    f"action_units ({self.action_units!r}) and state_units ({self.state_units!r}) "
                    "must match under --release-gate"
                )
            try:
                gate = (
                    self.release_gate
                    if isinstance(self.release_gate, ReleaseGate)
                    else load_release_gate(self.release_gate)
                )
                eff_scene_id, eff_tool_id, eff_calib_digest = self._resolve_release_gate_context()
                verified_digest = verify_release_gate(
                    gate,
                    policy_sha256=policy_sha256,
                    manifest=policy_manifest,
                    profile_id=schema.profile_id,
                    speed_scale=self.speed_scale,
                    unit_mode=self.action_units,
                    action_space=policy_manifest.action_space,
                    fps=self.fps,
                    scene_id=eff_scene_id,
                    tool_id=eff_tool_id,
                    calibration_digest=eff_calib_digest,
                    shadow_evidence_path=self.shadow_evidence,
                )
            except ReleaseGateError as exc:
                raise RunnerError(str(exc)) from exc
            log.info(
                "Release gate verified (tier=%s, profile=%s, policy_sha256=%s)",
                gate.authorization_tier,
                gate.profile_id,
                verified_digest[:12],
            )

    def _resolve_release_gate_context(self) -> tuple[str | None, str | None, str]:
        """Resolve runtime ``(scene_id, tool_id, calibration_digest)`` for release-gate verification."""
        scene_id = self.scene_id.strip() if isinstance(self.scene_id, str) and self.scene_id.strip() else None
        tool_id = self.tool_id.strip() if isinstance(self.tool_id, str) and self.tool_id.strip() else None

        sandbox_state: dict[str, Any] | None = None
        try:
            raw_state = self._sandbox_get("/api/v1/sandbox/state")
            if isinstance(raw_state, dict):
                sandbox_state = raw_state
        except Exception:
            sandbox_state = None

        if sandbox_state is not None:
            sb_mode = sandbox_state.get("mode")
            sb_scene = sandbox_state.get("active_scene")
            sb_tool = sandbox_state.get("active_tool")
            sb_scene_str = sb_scene.strip() if isinstance(sb_scene, str) and sb_scene.strip() else None
            sb_tool_str = sb_tool.strip() if isinstance(sb_tool, str) and sb_tool.strip() else None
            if sb_mode in ("sim", "wasm"):
                if scene_id is not None and sb_scene_str is not None and sb_scene_str != scene_id:
                    raise RunnerError(
                        f"Runtime scene_id {scene_id!r} conflicts with armd active_scene {sb_scene_str!r}"
                    )
                if tool_id is not None and sb_tool_str is not None and sb_tool_str != tool_id:
                    raise RunnerError(
                        f"Runtime tool_id {tool_id!r} conflicts with armd active_tool {sb_tool_str!r}"
                    )
            else:
                if scene_id is not None and sb_scene_str not in (None, "default") and sb_scene_str != scene_id:
                    raise RunnerError(
                        f"Runtime scene_id {scene_id!r} conflicts with armd active_scene {sb_scene_str!r}"
                    )
                if tool_id is not None and sb_tool_str not in (None, "default") and sb_tool_str != tool_id:
                    raise RunnerError(
                        f"Runtime tool_id {tool_id!r} conflicts with armd active_tool {sb_tool_str!r}"
                    )
            if scene_id is None and sb_scene_str is not None:
                scene_id = sb_scene_str
            if tool_id is None and sb_tool_str is not None:
                tool_id = sb_tool_str

        if self.lerobot_calib is not None:
            calib_file_digest = self._lerobot_calib_digest
            if calib_file_digest is None:
                raise RunnerError("Internal error: --lerobot-calib digest was not captured during _read_arm()")
            if isinstance(self.calibration_digest, str) and self.calibration_digest.strip():
                explicit_calib = self.calibration_digest.strip()
                if explicit_calib != calib_file_digest:
                    raise RunnerError(
                        f"Explicit calibration_digest {explicit_calib!r} does not match "
                        f"--lerobot-calib file SHA-256 {calib_file_digest!r}"
                    )
            calib_digest = calib_file_digest
        elif isinstance(self.calibration_digest, str) and self.calibration_digest.strip():
            explicit_calib = self.calibration_digest.strip()
            if explicit_calib != EMPTY_CALIBRATION_DIGEST:
                raise RunnerError(
                    "Explicit --calibration-digest without --lerobot-calib must match "
                    f"EMPTY_CALIBRATION_DIGEST ({EMPTY_CALIBRATION_DIGEST}), got {explicit_calib!r}"
                )
            calib_digest = EMPTY_CALIBRATION_DIGEST
        else:
            calib_digest = EMPTY_CALIBRATION_DIGEST

        return scene_id, tool_id, calib_digest

    def _unit_bounds(self) -> tuple[Any, Any, Any]:
        """``(limits, closed_rad, open_rad)`` for unit conversion: LeRobot calib, else recorded, else schema."""
        if self._lerobot_limits is not None:
            return self._lerobot_limits, self._lerobot_closed_rad, self._lerobot_open_rad
        return (
            self._recorded_limits if self._recorded_limits is not None else self.limits,
            self._recorded_closed_rad if self._recorded_closed_rad is not None else self.closed_rad,
            self._recorded_open_rad if self._recorded_open_rad is not None else self.open_rad,
        )

    def _observation(self, obs: ArmStatus) -> dict[str, np.ndarray]:
        limits, closed_rad, open_rad = self._unit_bounds()
        positions = units.from_armd(
            obs.positions,
            self.state_units,
            limits=limits,
            gripper_joint=self.gripper_joint,
            closed_rad=closed_rad,
            open_rad=open_rad,
        )
        out = {STATE_KEY: np.asarray(positions, dtype=np.float32)}
        for key, attr in EXTRA_KEYS.items():
            if key in self.policy.inputs:
                out[key] = np.asarray(getattr(obs, attr), dtype=np.float32)
        return out

    def _camera_stale(self, now: float, age: float | None = None) -> bool:
        """True (and a ``camera_stale`` stop) when the newest frame is older than ``max_frame_age_s``."""
        if age is None:
            item = self.camera.latest()
            if item is None:
                self.request_stop("camera_stale", "no camera frame")
                return True
            age = now - item[0]
        if age > self.max_frame_age_s:
            self.request_stop("camera_stale", f"newest frame is {age * 1000:.0f} ms old")
            return True
        return False

    def _camera_image(self, now: float) -> np.ndarray | None:
        item = self.camera.latest()
        if item is None:
            raise RunnerError("no camera frame")
        rx, frame = item
        self._last_step_vision_rx = rx
        age = now - rx
        self._lat["camera_age"].append(age)
        if self._camera_stale(now, age):
            return None
        seq = getattr(frame, "seq", None)
        if seq is not None and seq == self._last_seq:
            self.result.camera_repeats += 1
        self._last_seq = seq
        return to_image(frame, self.policy.image_size)

    def _resolve_frame_capture_time(
        self,
        frame: Any,
        *,
        now_ms: float | None = None,
    ) -> tuple[float | None, float, str]:
        """Resolve ``(captured_at_monotonic_ms, uncertainty_ms, source)`` without guessing clock domains."""
        raw_unc = getattr(frame, "capture_uncertainty_ms", None)
        unc = 0.0
        if raw_unc is not None:
            if isinstance(raw_unc, bool) or not isinstance(raw_unc, (int, float)):
                return (None, 0.0, "unknown")
            f_unc = float(raw_unc)
            if not math.isfinite(f_unc) or f_unc < 0.0:
                return (None, 0.0, "unknown")
            unc = f_unc

        for attr, scale in (
            ("captured_at_ms", 1.0),
            ("captured_at_s", 1000.0),
            ("capture_monotonic_s", 1000.0),
            ("monotonic_s", 1000.0),
        ):
            val = getattr(frame, attr, None)
            if val is not None and not isinstance(val, bool) and isinstance(val, (int, float)):
                fval = float(val) * scale
                if math.isfinite(fval) and fval >= 0.0:
                    return (fval, unc, "monotonic_capture")

        dev_ts = getattr(frame, "device_ts_ms", None)
        if (
            dev_ts is not None
            and not isinstance(dev_ts, bool)
            and isinstance(dev_ts, (int, float))
            and self._camera_clock_mapping is not None
        ):
            fdev = float(dev_ts)
            if math.isfinite(fdev):
                cur_reconnect = getattr(self.camera, "reconnect_count", None) if self.camera is not None else None
                if (
                    self._last_mapped_device_ts_ms is not None and fdev < self._last_mapped_device_ts_ms
                ) or cur_reconnect != self._last_camera_reconnect_count:
                    self._camera_clock_mapping = None
                    return (None, 0.0, "unknown")
                mapped = self._camera_clock_mapping.map_device_ts_ms(fdev, now_ms=now_ms)
                if mapped is None:
                    return (None, 0.0, "unknown")
                mapped_ms, unc_ms = mapped
                self._last_mapped_device_ts_ms = fdev
                self._last_camera_reconnect_count = cur_reconnect
                total_unc = unc_ms + unc
                return (mapped_ms, total_unc, "measured_clock_mapping")

        return (None, 0.0, "unknown")

    def _feed_embedding_camera_frame(self) -> None:
        if self.camera is None or self.embedding_publisher is None:
            return
        item = self.camera.latest()
        if item is None:
            return
        cam_rx, frame = item
        seq = getattr(frame, "seq", None)
        if (seq is not None and seq != self._last_emb_cam_seq) or (seq is None and cam_rx != self._last_emb_cam_rx):
            now_ms = time.monotonic() * 1000.0
            cap_ms, unc_ms, source = self._resolve_frame_capture_time(frame, now_ms=now_ms)
            if cap_ms is None:
                self._emb_capture_age_known = False
                self._emb_capture_age_ms = None
                self._emb_capture_age_source = "unknown"
                self._emb_clock_uncertainty_ms = None
                raise EmbeddingStaleError(
                    "Camera capture timestamp unknown: measured clock mapping required "
                    "(never substituting receipt time)"
                )

            plausible_age_ms = max(0.0, now_ms - cap_ms) + unc_ms
            self._emb_capture_age_known = True
            self._emb_capture_age_ms = plausible_age_ms
            self._emb_capture_age_source = source
            self._emb_clock_uncertainty_ms = unc_ms

            max_future_skew = float(self.embedding_publisher.ring_buffer.max_future_skew_ms)
            if cap_ms > now_ms + max_future_skew + unc_ms:
                raise EmbeddingStaleError(
                    f"Mapped capture timestamp is {cap_ms - now_ms:.1f} ms in the future "
                    f"(> tolerance {max_future_skew + unc_ms:g} ms)"
                )
            max_stale = float(
                self._emb_max_staleness_ms
                if self._emb_max_staleness_ms is not None
                else self.embedding_publisher.ring_buffer.max_staleness_ms
            )
            if plausible_age_ms > max_stale:
                raise EmbeddingStaleError(
                    f"Camera capture age+uncertainty ({plausible_age_ms:.1f} ms) "
                    f"exceeds max_staleness_ms ({max_stale:g} ms)"
                )

            effective_cap_ms = max(0.0, cap_ms - unc_ms)
            self.embedding_publisher.publish_frame(frame, captured_at_ms=effective_cap_ms, mode="inprocess")
            self._last_emb_cam_seq = seq
            self._last_emb_cam_rx = cam_rx
            self._last_emb_cam_cap_ms = cap_ms
            self._last_emb_cam_unc_ms = unc_ms
        elif self._emb_capture_age_known and self._last_emb_cam_cap_ms is not None:
            self._emb_capture_age_ms = (
                max(0.0, (time.monotonic() * 1000.0) - self._last_emb_cam_cap_ms) + self._last_emb_cam_unc_ms
            )

    def _wait_for_embedding_window(self) -> bool:
        """Hold cleanly during T > 1 startup warm-up until the ring buffer fills, without emitting zero-padding."""
        if not (_is_video_embedding_policy(self.policy) and self.embedding_publisher is not None):
            return True
        pub = self.embedding_publisher
        needed = pub.history_len
        if len(pub.ring_buffer) >= needed:
            return True
        wait_budget_s = max(self.connect_timeout, float(needed) / max(1, self.fps) + 0.5)
        deadline = time.monotonic() + wait_budget_s
        poll_s = min(0.01, max(0.001, 0.25 / max(1, self.fps)))
        while not self._stop.is_set():
            try:
                self._feed_embedding_camera_frame()
            except EmbeddingError as exc:
                self.request_stop("embedding_stale", str(exc))
                return False
            if len(pub.ring_buffer) >= needed:
                return True
            if time.monotonic() >= deadline:
                self.request_stop(
                    "embedding_stale",
                    f"Embedding ring buffer warm-up timed out ({len(pub.ring_buffer)}/{needed} frames)",
                )
                return False
            self._stop.wait(poll_s)
        return False

    def _attach_vision_inputs(
        self,
        o: dict[str, np.ndarray],
        now: float,
        obs_rx: float,
    ) -> bool:
        self._last_step_vision_rx = None
        self._last_step_embedding_prov = None
        if self.policy.image_key:
            image = self._camera_image(now)
            if image is None:
                return False
            o[self.policy.image_key] = image
        if _is_video_embedding_policy(self.policy) and self.embedding_publisher is not None:
            emb_key = getattr(self.policy, "embedding_key", EMBEDDING_KEY)
            pub = self.embedding_publisher
            try:
                self._feed_embedding_camera_frame()
                # Re-sample monotonic clock after encoding finishes so encoding latency counts against staleness.
                post_now_ms = time.monotonic() * 1000.0
                meta: dict[str, Any] | None = None
                if hasattr(pub, "get_window_with_meta") and callable(pub.get_window_with_meta):
                    emb, meta = pub.get_window_with_meta(
                        now_ms=post_now_ms,
                        state_captured_at_ms=obs_rx * 1000.0,
                        max_staleness_ms=self._emb_max_staleness_ms,
                        max_window_span_ms=self._emb_max_window_span_ms,
                    )
                    eff_stale = (
                        float(self._emb_max_staleness_ms)
                        if self._emb_max_staleness_ms is not None
                        else float(pub.ring_buffer.max_staleness_ms)
                    )
                    eff_span = (
                        float(self._emb_max_window_span_ms)
                        if self._emb_max_window_span_ms is not None
                        else float(pub.ring_buffer.max_window_span_ms)
                    )
                    newest_anchor_ms = float(meta.get("newest_clip_oldest_ms", meta["newest_ms"]))
                    self._last_step_embedding_prov = ChunkEmbeddingProvenance(
                        encoder_artifact_sha256=getattr(pub, "encoder_artifact_sha256", None),
                        preprocess_config_sha256=getattr(pub, "preprocess_config_sha256", None),
                        invalidation_generation=int(meta.get("invalidation_generation", 0)),
                        window_newest_deadline_ms=newest_anchor_ms + eff_stale,
                        window_oldest_deadline_ms=float(meta["oldest_ms"]) + eff_span,
                    )
                else:
                    emb = pub.get_window(
                        now_ms=post_now_ms,
                        state_captured_at_ms=obs_rx * 1000.0,
                        max_staleness_ms=self._emb_max_staleness_ms,
                        max_window_span_ms=self._emb_max_window_span_ms,
                    )
            except EmbeddingError as exc:
                self.request_stop("embedding_stale", str(exc))
                return False
            o[emb_key] = emb
            self._last_attached_emb_meta = meta
        return True

    def _compute_window_deadline_ms(self, meta: dict[str, Any]) -> float:
        assert self.embedding_publisher is not None
        eff_stale = (
            float(self._emb_max_staleness_ms)
            if self._emb_max_staleness_ms is not None
            else float(self.embedding_publisher.ring_buffer.max_staleness_ms)
        )
        eff_span = (
            float(self._emb_max_window_span_ms)
            if self._emb_max_window_span_ms is not None
            else float(self.embedding_publisher.ring_buffer.max_window_span_ms)
        )
        newest_clip_oldest = float(meta["newest_clip_oldest_ms"])
        oldest_ms = float(meta["oldest_ms"])
        return min(newest_clip_oldest + eff_stale, oldest_ms + eff_span)

    # ---- servo sender --------------------------------------------------------

    def _shape(
        self,
        frame: np.ndarray,
        measured: Sequence[float],
        *,
        prev_sent: Sequence[float] | None = None,
        dt: float | None = None,
    ) -> tuple[np.ndarray | None, str]:
        """Clip ``frame`` per joint to [limit] intersected with [measured +- lead] (gripper: limit only)
        and, when ``prev_sent`` and ``dt`` are given, [prev_sent +- speed_scale * max_velocity * dt].
        Returns ``(frame, "")``, or ``(None, detail)`` when any joint's interval is empty."""
        out = np.array(frame, dtype=np.float64)
        lead = self.lead * LEAD_FRACTION
        limit_clip = lead_clip = False
        for j in range(len(out)):
            lim_lo, lim_hi = self.limits[j][0] + LIMIT_MARGIN, self.limits[j][1] - LIMIT_MARGIN
            lo_lead, hi_lead = lim_lo, lim_hi
            if self.gripper_joint is None or j != self.gripper_joint:  # armd exempts the gripper from the lead cap
                m = float(measured[j])
                lo_lead, hi_lead = max(lim_lo, m - lead), min(lim_hi, m + lead)
            lo, hi = lo_lead, hi_lead
            if prev_sent is not None and dt is not None:
                v_max = self.max_velocities[j] if j < len(self.max_velocities) else 2.0
                max_step = self.speed_scale * v_max * dt
                p = float(prev_sent[j])
                lo, hi = max(lo, p - max_step), min(hi, p + max_step)
            if lo > hi + 1e-9:
                return (
                    None,
                    f"joint {j + 1} empty safe interval [{lo:.4f}, {hi:.4f}] "
                    f"(measured={float(measured[j]):.3f}, limits=[{lim_lo:.3f}, {lim_hi:.3f}])",
                )
            x = out[j]
            v = 0.5 * (lo + hi) if lo > hi else min(max(x, lo), hi)
            if not lim_lo <= x <= lim_hi:
                limit_clip = True
            if (self.gripper_joint is None or j != self.gripper_joint) and not (
                lo_lead <= min(max(x, lim_lo), lim_hi) <= hi_lead
            ):
                self.result.lead_clips_per_joint[j] += 1
                lead_clip = True
            out[j] = v
        self.result.limit_clipped_frames += limit_clip
        self.result.lead_clipped_frames += lead_clip
        return out, ""

    def _send_loop(self) -> None:
        period = 1.0 / self.servo_hz
        next_t = time.monotonic()
        prev_t = next_t - period
        s = self.session
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if now >= self._deadline:
                    self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                    break
                dt = min(max(now - prev_t, 1e-3), 3.0 * period)
                prev_t = now
                self._lat["send_lag"].append(max(0.0, now - next_t))
                timed = s.latest_observation_timed()
                stop = self._check_telemetry(timed, time.monotonic())
                if stop:
                    self.request_stop(*stop)
                    break
                obs = timed[1]
                stop = self._check(obs, count=True)
                if stop:
                    self.request_stop(*stop)
                    break
                ramping = not self._ramp_done.is_set()
                with self._lock:
                    last_target = self._last_target_t
                if not ramping and now - last_target > self.stall_s:
                    self.request_stop("policy_stall", f"no new target for {now - last_target:.2f} s")
                    break
                # Compute and commit the frame under _lock (it becomes the next segment's start before it is
                # sent, so _publish never starts from an older frame), then send under _send_lock only.
                with self._lock:
                    if ramping and self._ramp_start is not None and self._ramp_target is not None:
                        s_prog = (
                            min(1.0, max(0.0, (now - self._ramp_t0) / self._ramp_duration))
                            if self._ramp_duration > 0
                            else 1.0
                        )
                        alpha = 10.0 * (s_prog**3) - 15.0 * (s_prog**4) + 6.0 * (s_prog**5)
                        desired = self._ramp_start + (self._ramp_target - self._ramp_start) * alpha
                    else:
                        s_prog = 1.0
                        desired = self._segment.at(now)
                    frame, problem = self._shape(desired, obs.positions, prev_sent=self._last_sent, dt=dt)
                    if frame is not None:
                        self._last_sent = frame
                        if ramping and s_prog >= 1.0:
                            self._segment = _Segment(frame.copy(), self._ramp_target.copy(), now, 0.0)
                            self._last_target_t = now
                            self._ramp_done.set()
                if frame is None:
                    self.request_stop("outside_limits", problem)
                    break
                with self._send_lock:
                    if self._stop.is_set() or time.monotonic() >= self._deadline:
                        break
                    if ramping and _is_video_embedding_policy(self.policy) and self.embedding_publisher is not None:
                        now_ms = time.monotonic() * 1000.0
                        with self._lock:
                            emb_target_deadline_ms = self._emb_ramp_target_deadline_ms
                        if emb_target_deadline_ms is not None and now_ms > emb_target_deadline_ms:
                            self.request_stop(
                                "embedding_stale",
                                f"Step-0 ramp target embedding window expired during ramp "
                                f"({now_ms - emb_target_deadline_ms:.1f} ms past deadline)",
                            )
                            break
                        try:
                            _, ring_meta = self.embedding_publisher.ring_buffer.assemble(
                                now_ms=now_ms,
                                max_staleness_ms=self._emb_max_staleness_ms,
                                max_window_span_ms=self._emb_max_window_span_ms,
                            )
                        except EmbeddingError as exc:
                            self.request_stop("embedding_stale", str(exc))
                            break
                        eff_stale = (
                            float(self._emb_max_staleness_ms)
                            if self._emb_max_staleness_ms is not None
                            else float(self.embedding_publisher.ring_buffer.max_staleness_ms)
                        )
                        if float(ring_meta["newest_clip_oldest_ms"]) + eff_stale < now_ms:
                            self.request_stop(
                                "embedding_stale",
                                "Newest clip oldest capture exceeded staleness budget during ramp",
                            )
                            break
                    s.servo(frame.tolist())
                self.result.frames += 1
                next_t += period
                delay = next_t - time.monotonic()
                if delay > 0:
                    if self._stop.wait(delay):
                        break
                elif -delay > period:
                    self.result.late_frames += 1
                    next_t = time.monotonic()
            if time.monotonic() >= self._deadline:
                self.request_stop("max_seconds", f"{self.max_seconds:g} s")  # first reason wins
        except ServoRejected as exc:
            self.request_stop("servo_rejected", format_command_rejection(exc))
        except LeaseError as exc:
            self.request_stop("lease_lost", str(exc))
        except ArmConnectionError as exc:
            self.request_stop("connection_lost", str(exc))
        except RebotError as exc:  # ServoJumpError, ...
            self.request_stop(exc.code.lower() if exc.code else "armd_error", str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            self.request_stop("sender_error", f"{type(exc).__name__}: {exc}")

    def _publish(self, target: np.ndarray, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            # start from what armd last received (after clipping), not from the nominal path;
            # _prepare sets _last_sent to the measured position before the first step
            self._segment = _Segment(self._last_sent.copy(), target, ts, 1.0 / self.fps)
            self._last_target_t = ts

    def _policy_has_io(self) -> bool:
        if getattr(self.policy, "io", None):
            return True
        manifest = getattr(self.policy, "manifest", None)
        if manifest and hasattr(manifest, "outputs") and isinstance(manifest.outputs, dict):
            if manifest.outputs.get("io"):
                return True
        if getattr(self.policy, "_io_output_name", None) or getattr(self.policy, "_io_channels", None):
            return True
        if getattr(self.policy, "last_io_updates", None) is not None or hasattr(self.policy, "io_sequence"):
            return True
        return False

    def _sandbox_get(self, path: str) -> Any:
        """GET ``path`` from armd (via ``client.request`` when available, else urllib) and return the JSON body."""
        if hasattr(self.client, "request"):
            res = self.client.request("GET", path)
            status = getattr(res, "status_code", getattr(res, "status", 200))
            if isinstance(status, int) and status >= 400:
                raise RuntimeError(f"HTTP {status}")
            if hasattr(res, "raise_for_status") and callable(res.raise_for_status):
                res.raise_for_status()
            if hasattr(res, "json") and callable(res.json):
                return res.json()
            if hasattr(res, "text") and isinstance(res.text, str):
                return json.loads(res.text) if res.text else {}
            return {}
        req = urllib.request.Request(
            f"http://{self.host}:{self.port}{path}",
            headers={"Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def _sandbox_post(self, path: str, body: dict[str, Any], timeout: float) -> None:
        """POST ``body`` to armd ``path`` (``client.request`` if available, else urllib); raises on HTTP errors."""
        if hasattr(self.client, "request"):
            res = self.client.request("POST", path, json=body)
            if hasattr(res, "raise_for_status") and callable(res.raise_for_status):
                res.raise_for_status()
            elif hasattr(res, "status_code") and isinstance(res.status_code, int) and res.status_code >= 400:
                raise RuntimeError(f"HTTP {res.status_code}")
            elif hasattr(res, "status") and isinstance(res.status, int) and res.status >= 400:
                raise RuntimeError(f"HTTP {res.status}")
            return
        req = urllib.request.Request(
            f"http://{self.host}:{self.port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout):
            pass

    def _check_sandbox_io(self) -> None:
        """Check armd sandbox mode and decide whether to enable sandbox IO forwarding."""
        if self._sandbox_io_checked:
            return
        self._sandbox_io_checked = True

        if self.io_sender is not None:
            self._sandbox_io_enabled = True
            return

        if not self._policy_has_io():
            self._sandbox_io_enabled = False
            return

        try:
            data = self._sandbox_get("/api/v1/sandbox/state")
            mode = data.get("mode") if isinstance(data, dict) else None
        except Exception as exc:
            log.warning(
                "Sandbox IO forwarding disabled: /api/v1/sandbox/state unavailable (%s). "
                "Running on real hardware or unconfigured sandbox.",
                exc,
            )
            self._sandbox_io_enabled = False
            return

        if mode in {"sim", "wasm"}:
            self._sandbox_io_enabled = True
            log.info("Sandbox IO forwarding enabled (armd sandbox mode: %s).", mode)
        else:
            self._sandbox_io_enabled = False
            log.warning(
                "Sandbox IO forwarding disabled: armd sandbox mode is %r (requires 'sim' or 'wasm').",
                mode,
            )

    def _reset_io_channels(self) -> None:
        """Best-effort reset of previously sent boolean IO channels back to False."""
        if not self._sandbox_io_enabled:
            return
        if self.result.reason == "lease_lost" or (
            self.session is not None and (not self.session.has_lease or getattr(self.session, "lease_lost", None))
        ):
            log.warning("Skipping boolean IO reset on stop: control lease is not held")
            return
        bool_resets = {k: False for k, v in self._last_io_sent.items() if isinstance(v, bool) and v is not False}
        if not bool_resets:
            bool_resets = {k: False for k, v in self._last_io_sent.items() if isinstance(v, bool)}
        if not bool_resets:
            return
        try:
            if self.io_sender is not None:
                self.io_sender(bool_resets)
            else:
                self._sandbox_post("/api/v1/sandbox/io", {"updates": bool_resets}, timeout=3.0)
            self._last_io_sent.update(bool_resets)
        except Exception as exc:
            log.warning("Failed to reset boolean IO channels to False on stop: %s", exc)

    def _verify_live_control_state(self) -> ArmStatus | None:
        """Re-verify stop flag, telemetry freshness, safety state, and lease before actuating or sending IO."""
        if self._stop.is_set():
            return None
        s = self.session
        if s is None:
            self.request_stop("connection_lost", "session closed")
            return None
        timed = s.latest_observation_timed()
        stop = self._check_telemetry(timed, time.monotonic())
        if stop:
            self.request_stop(*stop)
            return None
        obs = timed[1]
        stop = self._check(obs)
        if stop:
            self.request_stop(*stop)
            return None
        return obs

    def _send_io_update(self, updates: dict[str, Any]) -> None:
        """Send changed IO outputs to armd POST /api/v1/sandbox/io."""
        if not updates or self._stop.is_set():
            return
        if self.session is not None and self._verify_live_control_state() is None:
            return
        if not self._sandbox_io_checked:
            self._check_sandbox_io()
        if not self._sandbox_io_enabled:
            return
        # deduplicate identical consecutive updates
        changed = {k: v for k, v in updates.items() if self._last_io_sent.get(k) != v}
        if not changed:
            return

        try:
            if self.io_sender is not None:
                self.io_sender(changed)
            else:
                self._sandbox_post("/api/v1/sandbox/io", {"updates": changed}, timeout=5.0)
            self._last_io_sent.update(changed)
        except Exception as exc:
            self.request_stop("io_delivery_failed", f"Failed to deliver IO updates: {exc}")
            raise

    # ---- run -----------------------------------------------------------------

    def _validate_and_convert_action(self, raw_action: Any) -> tuple[np.ndarray | None, str]:
        raw_arr = np.asarray(raw_action, dtype=np.float64)
        if raw_arr.shape not in ((self.dof,), (1, self.dof)):
            return None, f"policy returned invalid shape {raw_arr.shape}"
        action = raw_arr.reshape(-1)
        if not np.all(np.isfinite(action)):
            return None, f"policy returned {action.tolist()}"
        if self.action_units != "rad":
            limits, closed_rad, open_rad = self._unit_bounds()
            action_rad = units.to_armd(
                action.tolist(),
                self.action_units,
                limits=limits,
                gripper_joint=self.gripper_joint,
                closed_rad=closed_rad,
                open_rad=open_rad,
            )
            action = np.asarray(action_rad, dtype=np.float64).reshape(-1)
            if action.shape[0] != self.dof or not np.all(np.isfinite(action)):
                return None, f"post-conversion action returned {action.tolist()}"
        return action, ""

    def _apply_ema(self, target: np.ndarray, *, step: int) -> np.ndarray:
        if step == 0 or self._smoothed_target is None or self.ema_alpha >= 1.0:
            self._smoothed_target = target.copy()
            return target
        smoothed = self.ema_alpha * target + (1.0 - self.ema_alpha) * self._smoothed_target
        self._smoothed_target = smoothed.copy()
        return smoothed

    def _write_log_step(
        self,
        step: int,
        t_rel: float,
        obs_age_s: float,
        inf_s: float,
        lag_s: float,
        action: Sequence[float] | np.ndarray,
        positions: Sequence[float],
    ) -> None:
        if self._log_file is None:
            return
        self._log_file.write(
            json.dumps(
                {
                    "step": step,
                    "t": round(t_rel, 4),
                    "obs_age_ms": round(obs_age_s * 1000, 2),
                    "camera_age_ms": round(self._lat["camera_age"][-1] * 1000, 2)
                    if self.policy.image_key and self._lat["camera_age"]
                    else None,
                    "inference_ms": round(inf_s * 1000, 2),
                    "step_lag_ms": round(lag_s * 1000, 2),
                    "action": [round(float(x), 5) for x in action],
                    "state": [round(float(x), 5) for x in positions],
                }
            )
            + "\n"
        )

    def run(self) -> RunResult:
        """Blocks until a stop condition; returns the result (``result.reason`` says why it stopped).
        A runner runs once; a policy whose inference from an earlier run is still blocked is refused."""
        if self._ran:
            raise RunnerError("a PolicyRunner runs once; create a new one")
        self._ran = True
        t = self.policy._inference_thread
        if t is not None and t.is_alive():
            raise RunnerError(
                f"policy {self.policy.name} is still inside an inference abandoned by an earlier run; "
                "wait for it or create a new policy"
            )
        if self.dry_run:
            return self._run_shadow()
        self._read_arm()
        self._check_sandbox_io()
        self.result.lead_clips_per_joint = [0] * self.dof
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(self.log_path, "w", encoding="utf-8")
        cam_started = False
        t_start = time.monotonic()
        try:
            if self.camera is not None and (self.policy.image_key or _is_video_embedding_policy(self.policy)):
                if hasattr(self.camera, "start"):
                    self.camera.start()
                cam_started = True
                if hasattr(self.camera, "wait_first"):
                    self.camera.wait_first(self.connect_timeout)
            self.session = ArmSession(
                self.client,
                client_id=self.client_id or f"rebot-policy-{os.getpid()}",
                safe_exit="off",
                connect_timeout=self.connect_timeout,
                obs_hz=self.obs_hz,
                send_timeout=self.send_timeout_s,
            ).open()
            if self.session._schema is None:
                self.session.set_schema(self.schema)
            try:
                self._prepare()
                t_start = time.monotonic()
                self._loop()
            except KeyboardInterrupt:
                self._stopping = True
                self.request_stop("interrupted", "Ctrl-C / SIGTERM")
            except Exception as exc:
                self._stopping = True
                if not self._streaming:
                    raise
                self.request_stop("error", str(exc) if isinstance(exc, RunnerError) else f"{type(exc).__name__}: {exc}")
            finally:
                self._stopping = True
                self._stop.set()
                sender_done = self._stop_sender()
                s = self.session
                if (
                    sender_done
                    and s is not None
                    and s.has_lease
                    and not getattr(s, "lease_lost", None)
                    and self.result.reason != "lease_lost"
                ):
                    self._reset_io_channels()
                elif self._last_io_sent:
                    log.warning("Skipping boolean IO reset on stop: control lease lost or sender did not stop")
                self.result.duration_s = round(time.monotonic() - t_start, 3)
                if (self._streaming or self._torque_sent) and sender_done:
                    self._finish()
        finally:
            self._stopping = True
            w, self._worker = self._worker, None
            if w is not None and not w.close(timeout=1.0):
                log.warning("policy inference is still running (abandoned); its thread ends when it returns")
            if self.session is not None:
                try:
                    self.session.close()
                except Exception as exc:  # pragma: no cover - defensive
                    log.warning("closing the session failed: %s", exc)
            if cam_started and hasattr(self.camera, "close"):
                self.camera.close()
            self.result.latency_ms = {k + "_ms": _stats_ms(v) for k, v in self._lat.items()}
            self._sync_capture_age_result()
            if self._log_file is not None:
                self._log_file.write(json.dumps({"summary": self.result.to_dict()}) + "\n")
                self._log_file.close()
                self._log_file = None
        return self.result

    def _run_shadow(self) -> RunResult:
        """Independent read-only shadow mode lifecycle (0 lease, 0 torque, 0 servo, 0 IO write)."""
        self._sandbox_io_checked = True
        self._sandbox_io_enabled = False
        self._shadow_run_id = uuid.uuid4().hex
        self.result.lead_clips_per_joint = [0] * self.dof
        self.result.park_detail = "dry-run (shadow mode: no control lease, no actuation)"
        cam_started = False
        t_start = time.monotonic()
        stream: _ObservationStream | None = None
        try:
            self._read_arm()
            self.result.lead_clips_per_joint = [0] * self.dof
            if self.log_path:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log_file = open(self.log_path, "w", encoding="utf-8")
            if self.camera is not None and (self.policy.image_key or _is_video_embedding_policy(self.policy)):
                if hasattr(self.camera, "start"):
                    self.camera.start()
                cam_started = True
                if hasattr(self.camera, "wait_first"):
                    self.camera.wait_first(self.connect_timeout)
            try:
                stream = _ObservationStream(
                    self.client,
                    obs_hz=self.obs_hz,
                    connect_timeout=self.connect_timeout,
                ).open()
                self._obs_stream = stream
                self._prepare_shadow(stream)
                t_start = time.monotonic()
                self._shadow_loop(stream)
            except KeyboardInterrupt:
                self._stopping = True
                self._stop.set()
                if not self.result.reason:
                    self.result.reason, self.result.detail = "interrupted", "Ctrl-C / SIGTERM"
            except Exception as exc:
                self._stopping = True
                self._stop.set()
                if not self.result.reason:
                    self.result.reason = "error"
                    self.result.detail = (
                        str(exc) if isinstance(exc, RunnerError) else f"{type(exc).__name__}: {exc}"
                    )
            finally:
                self._stopping = True
                self._stop.set()
                self.result.duration_s = round(time.monotonic() - t_start, 3)
        except BaseException as exc:
            self._stopping = True
            self._stop.set()
            if not self.result.reason:
                self.result.reason = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
                self.result.detail = str(exc) or type(exc).__name__
            raise
        finally:
            self._stopping = True
            w, self._worker = self._worker, None
            if w is not None and not w.close(timeout=1.0):
                log.warning("policy inference is still running (abandoned); its thread ends when it returns")
            self._obs_stream = None
            if stream is not None:
                try:
                    stream.close()
                except Exception as exc:  # pragma: no cover - defensive
                    log.warning("closing observation stream failed: %s", exc)
            if cam_started and hasattr(self.camera, "close"):
                self.camera.close()
            self.result.latency_ms = {k + "_ms": _stats_ms(v) for k, v in self._lat.items()}
            self._sync_capture_age_result()
            if self._log_file is not None:
                self._log_file.write(json.dumps({"summary": self.result.to_dict()}) + "\n")
                self._log_file.close()
                self._log_file = None
            if self.write_shadow_evidence is not None:
                self._write_shadow_evidence_file()
        return self.result

    def _sync_capture_age_result(self) -> None:
        self.result.capture_age_ms = self._emb_capture_age_ms
        self.result.capture_age_known = self._emb_capture_age_known
        self.result.capture_age_source = self._emb_capture_age_source
        self.result.clock_uncertainty_ms = self._emb_clock_uncertainty_ms

    def _build_shadow_evidence(self) -> dict[str, Any]:
        policy_sha256: str | None = getattr(self.policy, "policy_sha256", None)
        violations: list[dict[str, Any]] = []
        if not self.result.ok:
            violations.append(
                {
                    "type": self.result.reason or "unknown",
                    "detail": self.result.detail,
                }
            )
        if self.result.steps <= 0:
            violations.append({"type": "no_steps_executed", "detail": "shadow run executed 0 policy steps"})
        if self.result.limit_clipped_frames > 0:
            violations.append(
                {
                    "type": "joint_limit_clipped",
                    "count": int(self.result.limit_clipped_frames),
                    "detail": f"{self.result.limit_clipped_frames} shadow step(s) exceeded joint limits",
                }
            )
        shadow_run_passed = bool(self.result.ok and self.result.steps > 0 and not violations)
        profile_id = self.schema.profile_id if self.schema is not None else None
        return {
            "schema_version": SHADOW_EVIDENCE_SCHEMA_VERSION,
            "run_id": self._shadow_run_id or uuid.uuid4().hex,
            "policy": self.policy.name,
            "policy_sha256": policy_sha256,
            "profile_id": profile_id,
            "canonical_profile_id": canonical_robot_id(profile_id),
            "follower": self.result.follower,
            "fps": self.fps,
            "steps": int(self.result.steps),
            "frames": int(self.result.frames),
            "reason": self.result.reason,
            "detail": self.result.detail,
            "capture_age_ms": self._emb_capture_age_ms,
            "capture_age_known": self._emb_capture_age_known,
            "capture_age_source": self._emb_capture_age_source,
            "clock_uncertainty_ms": self._emb_clock_uncertainty_ms,
            "violations": violations,
            "shadow_run_passed": shadow_run_passed,
            "dry_run": True,
        }

    def _write_shadow_evidence_file(self) -> None:
        assert self.write_shadow_evidence is not None
        _write_shadow_evidence_atomic(self.write_shadow_evidence, self._build_shadow_evidence())

    def _warmup_policy(self, stream: Any, fallback_obs: Any) -> bool:
        if not self.policy.warmup:
            return True
        timed = stream.latest_observation_timed()
        obs_rx = timed[0] if timed is not None else time.monotonic()
        obs = timed[1] if timed is not None else fallback_obs
        o = self._observation(obs)
        if not self._attach_vision_inputs(o, time.monotonic(), obs_rx):
            return False
        t = time.perf_counter()
        ok, _ = self._infer((o, 0, 0.0), WARMUP_TIMEOUT_S)
        if not ok:
            raise RunnerError(f"warm-up inference did not return within {WARMUP_TIMEOUT_S:g} s")
        log.info("warm-up inference %.1f ms", (time.perf_counter() - t) * 1000)
        self.policy.reset()
        return True

    def _prepare_shadow(self, stream: _ObservationStream) -> None:
        obs = stream.wait_for_observation(self.connect_timeout)
        self._resolve_obs_age()
        if isinstance(self.policy, _ManifestPolicyBase):
            self.policy.set_control_fps(self.fps)
        self.policy.reset()
        if not self._wait_for_embedding_window():
            return
        if not self._warmup_policy(stream, obs):
            return
        self._deadline = time.monotonic() + self.max_seconds

    def _shadow_loop(self, stream: _ObservationStream) -> None:
        period = 1.0 / self.fps
        t0 = time.monotonic()
        t_origin = t0
        uses_gate = self._uses_commit_gate()
        is_chunked = _policy_chunk_size(self.policy) > 1
        last_committed_period: int | None = None
        tick_k = 0
        k = 0
        while not self._stop.is_set():
            due = t0 + tick_k * period
            now = time.monotonic()
            if due > now:
                if self._stop.wait(due - now):
                    break
                now = time.monotonic()
            lag = now - due
            self._lat["step_lag"].append(lag)
            if lag > period:
                self.result.late_steps += 1
                t0 = now - tick_k * period
            if now >= self._deadline:
                self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                break
            cur_period = _elapsed_period(max(now, due), t_origin, period)
            if is_chunked and last_committed_period is not None and cur_period <= last_committed_period:
                tick_k += 1
                continue
            timed = stream.latest_observation_timed()
            stop = self._check_telemetry(timed, time.monotonic())
            if stop:
                self.request_stop(*stop)
                break
            rx, obs = timed
            self._lat["obs_age"].append(now - rx)
            o = self._observation(obs)
            if not self._attach_vision_inputs(o, now, rx):
                break
            if uses_gate:
                self.policy.sync_run_context(
                    ChunkRunContext(
                        mode="shadow",
                        epoch_id=self._run_epoch_id,
                        lease_generation=0,
                        active_ok=not self._stop.is_set(),
                    )
                )
                source = self._make_chunk_source(rx)
                freshness = self._make_chunk_freshness_limits(now)
                t_inf = time.perf_counter()
                ok, _ = self._infer_call(
                    self.policy.plan_chunk_step,
                    (o, cur_period),
                    {"source": source, "freshness": freshness},
                    min(self._deadline - time.monotonic(), self.stall_s),
                )
                inf = time.perf_counter() - t_inf
                if not ok:
                    if time.monotonic() >= self._deadline:
                        self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                    else:
                        self.request_stop("policy_stall", f"inference took longer than {self.stall_s:g} s")
                    break
                self._lat["inference"].append(inf)
                gate_params = self._make_commit_gate_params()
                decision, gate_now = self.policy.commit_gate_now(
                    t_origin, period, last_committed_period, gate_params
                )
                if not decision.submit or decision.target is None:
                    tick_k += 1
                    continue
                last_committed_period = decision.commit_period
                action = decision.target
                t_elapsed = max(0.0, gate_now - t_origin)
            else:
                t_elapsed = 0.0 if k == 0 else max(0.0, max(now, due) - t_origin)
                t_inf = time.perf_counter()
                ok, action = self._infer((o, k, t_elapsed), min(self._deadline - time.monotonic(), self.stall_s))
                inf = time.perf_counter() - t_inf
                if not ok:
                    if time.monotonic() >= self._deadline:
                        self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                    else:
                        self.request_stop("policy_stall", f"inference took longer than {self.stall_s:g} s")
                    break
                self._lat["inference"].append(inf)
                if action is None:
                    self.request_stop("policy_done", f"{k} steps")
                    break
            action_rad, bad_detail = self._validate_and_convert_action(action)
            if action_rad is None:
                self.request_stop("bad_action", bad_detail)
                break
            target = self._apply_ema(action_rad, step=k)
            shaped, problem = self._shape(target, obs.positions)
            if shaped is None:
                self.request_stop("outside_limits", problem)
                break
            self.result.steps = k + 1
            self._write_log_step(k, t_elapsed, now - rx, inf, lag, target, obs.positions)
            k += 1
            tick_k += 1
            if self.max_steps is not None and k >= self.max_steps:
                self.request_stop("max_steps", f"{k} steps")
                break

    def _resolve_obs_age(self) -> None:
        """Default observation age bound: max(0.1 s, 3 periods) at min(requested obs_hz, armd control_hz,
        the rate measured over the next 4 observations)."""
        if self._obs_age_explicit:
            return
        hz = float(self.obs_hz)
        if self._control_hz:
            hz = min(hz, self._control_hz)
        s = self._obs_stream if self._obs_stream is not None else self.session
        rx = []
        end = time.monotonic() + self.connect_timeout
        while len(rx) < 4 and time.monotonic() < end:
            s.wait_for_observation(self.connect_timeout)
            rx.append(s.latest_observation_timed()[0])
        if len(rx) >= 2 and rx[-1] > rx[0]:
            hz = min(hz, (len(rx) - 1) / (rx[-1] - rx[0]))
        self.max_obs_age_s = max(0.1, 3.0 / hz)
        log.info("observations at %.1f Hz; max observation age %.0f ms", hz, self.max_obs_age_s * 1000)

    def _uses_commit_gate(self) -> bool:
        """True for manifest policies (both single-step ``chunk_size == 1`` and chunked ``chunk_size > 1``)."""
        return isinstance(self.policy, _ManifestPolicyBase)

    def _chunk_horizon_ms(self) -> float:
        replan_every = _policy_replan_every(self.policy)
        return float(max(0, round(float(replan_every) * (1000.0 / float(self.fps)))))

    def _make_live_embedding_ctx(self, *, now_ms: float | None = None) -> ChunkEmbeddingLiveContext | None:
        pub = self.embedding_publisher
        if pub is None:
            return None
        inv_gen = int(getattr(pub.ring_buffer, "invalidation_generation", 0))
        return ChunkEmbeddingLiveContext(
            encoder_artifact_sha256=getattr(pub, "encoder_artifact_sha256", None),
            preprocess_config_sha256=getattr(pub, "preprocess_config_sha256", None),
            invalidation_generation=inv_gen,
            now_ms=now_ms,
        )

    def _make_chunk_source(self, obs_rx: float) -> ChunkSource:
        return ChunkSource(
            joint_captured_at=obs_rx,
            vision_captured_at=self._last_step_vision_rx,
            embedding_provenance=self._last_step_embedding_prov,
        )

    def _make_chunk_vision_age_limits_ms(self) -> tuple[float | None, float | None]:
        horizon_ms = self._chunk_horizon_ms()
        manifest_vis = getattr(getattr(self.policy, "manifest", None), "vision", None)
        if isinstance(manifest_vis, dict) and manifest_vis.get("max_staleness_ms") is not None:
            fresh_ms = float(manifest_vis["max_staleness_ms"])
            return fresh_ms, fresh_ms + horizon_ms
        if self.policy.image_key:
            fresh_ms = float(self.max_frame_age_s) * 1000.0
            return fresh_ms, fresh_ms + horizon_ms
        return None, None

    def _make_chunk_freshness_limits(self, now_s: float) -> ChunkFreshnessLimits:
        replan_every = _policy_replan_every(self.policy)
        _, cached_vis_ms = self._make_chunk_vision_age_limits_ms()
        return ChunkFreshnessLimits(
            now_s=now_s,
            max_source_joint_age_ms=float(max_cached_chunk_source_age_ms(self.fps, replan_every)),
            max_source_vision_age_ms=cached_vis_ms,
            horizon_ms=self._chunk_horizon_ms(),
            live_embedding_ctx=self._make_live_embedding_ctx(now_ms=now_s * 1000.0),
        )

    def _make_commit_gate_params(self) -> CommitGateParams:
        replan_every = _policy_replan_every(self.policy)
        fresh_vis_ms, cached_vis_ms = self._make_chunk_vision_age_limits_ms()
        return CommitGateParams(
            max_fresh_joint_age_ms=float(max_policy_input_age_ms(self.fps)),
            max_cached_joint_age_ms=float(max_cached_chunk_source_age_ms(self.fps, replan_every)),
            max_fresh_vision_age_ms=fresh_vis_ms,
            max_cached_vision_age_ms=cached_vis_ms,
            horizon_ms=self._chunk_horizon_ms(),
            live_embedding_ctx=self._make_live_embedding_ctx(now_ms=None),
        )

    def _infer(self, args: tuple, timeout: float) -> tuple[bool, Any]:
        if self._worker is None:
            self._worker = _InferenceWorker(self.policy, self._wake)
        return self._worker.call(args, timeout)

    def _infer_call(
        self, fn: Any, args: tuple, kwargs: dict[str, Any], timeout: float
    ) -> tuple[bool, Any]:
        if self._worker is None:
            self._worker = _InferenceWorker(self.policy, self._wake)
        return self._worker.call_fn(fn, args, kwargs, timeout)

    def _stop_sender(self) -> bool:
        """Wait for the sender thread; True when it has ended. A sender still alive after ``sender_join_s``
        is stuck in a socket send, so the WebSocket cannot carry ``motion/stop``: fail closed with the
        lease-free REST e-stop (latched; a person clears it in the cockpit)."""
        t = self._sender
        if t is None:
            return True
        t.join(self.sender_join_s)
        if not t.is_alive():
            return True
        log.error("servo sender did not stop within %.1f s; sending e-stop", self.sender_join_s)
        try:
            self.client.e_stop()
            self.result.park_detail = "not parked: the servo sender did not stop; e-stop sent"
        except Exception as exc:
            self.result.park_detail = f"not parked: the servo sender did not stop; e-stop failed: {exc}"
        return False

    def _prepare(self) -> None:
        s = self.session
        obs = s.wait_for_observation(self.connect_timeout)
        if obs.is_stopped:
            raise RunnerError(
                f"arm is in {obs.safety_state} ({obs.fault_code or obs.fault_reason}); "
                "check it and clear the fault in the cockpit"
            )
        if obs.collision and obs.collision.get("active"):
            raise RunnerError("arm is holding after a collision; wait until it resumes")
        if not obs.is_torqued or not obs.is_operational:
            self._torque_sent = True  # before the call: an interrupt can arrive after armd applied it
            s.torque(True)
            deadline = time.monotonic() + self.connect_timeout
            while not (obs.is_torqued and obs.is_operational):
                if time.monotonic() > deadline:
                    raise RunnerError(f"torque on did not arm the arm (state {obs.safety_state})")
                obs = s.wait_for_observation(self.connect_timeout)
        self._resolve_obs_age()
        if isinstance(self.policy, _ManifestPolicyBase):
            self.policy.set_control_fps(self.fps)
        self.policy.reset()
        if not self._wait_for_embedding_window():
            return
        if not self._warmup_policy(s, obs):
            return

        # First-frame inference & unclipped start-alignment gate before starting the servo stream.
        uses_gate = self._uses_commit_gate()
        period = 1.0 / self.fps
        self._deadline = time.monotonic() + self.max_seconds
        self._step0_origin = 0.0
        self._step0_committed_period = None
        if uses_gate:
            raw_action = None
            inf = 0.0
            step0_start = time.monotonic()
            while not self._stop.is_set():
                now = time.monotonic()
                if now >= self._deadline:
                    self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                    return
                if now - step0_start > self.stall_s:
                    self.request_stop("policy_stall", f"no fresh chunk committed within {self.stall_s:g} s")
                    return
                timed = s.latest_observation_timed()
                stop = self._check_telemetry(timed, now)
                if stop:
                    self.request_stop(*stop)
                    return
                rx, obs = timed
                stop = self._check(obs)
                if stop:
                    self.request_stop(*stop)
                    return
                o = self._observation(obs)
                if not self._attach_vision_inputs(o, now, rx):
                    return
                step0_origin = now
                self.policy.sync_run_context(
                    ChunkRunContext(
                        mode="live",
                        epoch_id=self._run_epoch_id,
                        lease_generation=self._lease_gen if (s.has_lease and s.lease_lost is None) else None,
                        active_ok=not self._stop.is_set() and obs.is_operational and obs.is_torqued,
                    )
                )
                source = self._make_chunk_source(rx)
                freshness = self._make_chunk_freshness_limits(now)
                t_inf = time.perf_counter()
                try:
                    ok, _ = self._infer_call(
                        self.policy.plan_chunk_step,
                        (o, 0),
                        {"source": source, "freshness": freshness},
                        min(self._deadline - time.monotonic(), self.stall_s),
                    )
                except Exception as exc:
                    self.request_stop(
                        "error", str(exc) if isinstance(exc, RunnerError) else f"{type(exc).__name__}: {exc}"
                    )
                    return
                inf = time.perf_counter() - t_inf
                if not ok:
                    if time.monotonic() >= self._deadline:
                        self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                    else:
                        self.request_stop("policy_stall", f"inference took longer than {self.stall_s:g} s")
                    return
                self._lat["inference"].append(inf)
                if self._verify_live_control_state() is None:
                    return
                if (
                    _is_video_embedding_policy(self.policy)
                    and self.embedding_publisher is not None
                    and self._last_attached_emb_meta is not None
                ):
                    check_ms = time.monotonic() * 1000.0
                    emb_deadline_ms = self._compute_window_deadline_ms(self._last_attached_emb_meta)
                    if check_ms > emb_deadline_ms:
                        self.request_stop(
                            "embedding_stale",
                            f"Step-0 embedding window expired before actuation "
                            f"({check_ms - emb_deadline_ms:.1f} ms past deadline)",
                        )
                        return
                decision, _gate_now = self.policy.commit_gate_now(
                    step0_origin, period, None, self._make_commit_gate_params()
                )
                if decision.submit and decision.target is not None:
                    raw_action = decision.target
                    self._step0_origin = step0_origin
                    self._step0_committed_period = decision.commit_period
                    break
                # Expired or overrun before commit: wait briefly and replan on next period without failing.
                left = min(period, max(0.0, self._deadline - time.monotonic()))
                if left > 0 and self._stop.wait(left):
                    return
            if raw_action is None:
                return
        else:
            now = time.monotonic()
            timed = s.latest_observation_timed()
            stop = self._check_telemetry(timed, now)
            if stop:
                self.request_stop(*stop)
                return
            rx, obs = timed
            stop = self._check(obs)
            if stop:
                self.request_stop(*stop)
                return
            o = self._observation(obs)
            if not self._attach_vision_inputs(o, now, rx):
                return

            t_inf = time.perf_counter()
            try:
                ok, raw_action = self._infer((o, 0, 0.0), min(self._deadline - time.monotonic(), self.stall_s))
            except Exception as exc:
                self.request_stop("error", str(exc) if isinstance(exc, RunnerError) else f"{type(exc).__name__}: {exc}")
                return
            inf = time.perf_counter() - t_inf
            if not ok:
                if time.monotonic() >= self._deadline:
                    self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                else:
                    self.request_stop("policy_stall", f"inference took longer than {self.stall_s:g} s")
                return
            self._lat["inference"].append(inf)
            if raw_action is None:
                self.request_stop("policy_done", "0 steps")
                return
        first_target, bad_detail = self._validate_and_convert_action(raw_action)
        if first_target is None:
            self.request_stop("bad_action", bad_detail)
            return

        obs_now = self._verify_live_control_state()
        if obs_now is None:
            return
        here = np.asarray(obs_now.positions, dtype=np.float64)
        gaps = np.abs(first_target - here)
        worst_idx = int(np.argmax(gaps)) if len(gaps) else 0
        worst_gap = float(gaps[worst_idx]) if len(gaps) else 0.0
        if worst_gap > self.max_start_gap_rad:
            raise RunnerError(
                f"start alignment gap {worst_gap:.3f} rad on joint {worst_idx + 1} "
                f"(target={first_target[worst_idx]:.3f}, measured={here[worst_idx]:.3f}) "
                f"exceeds --max-start-gap-rad {self.max_start_gap_rad:.3f}"
            )

        if worst_gap <= 1e-6:
            effective_ramp = 0.0
            self._ramp_done.set()
            self._ramp_start = None
            self._ramp_target = None
            self._ramp_duration = 0.0
            seg = _Segment(here.copy(), first_target.copy(), time.monotonic(), 0.0)
        else:
            t_min = 0.0
            for j in range(self.dof):
                v_max = self.max_velocities[j] if j < len(self.max_velocities) else DEFAULT_MAX_VELOCITY_RAD_S
                v_cap = self.speed_scale * v_max
                t_min = max(t_min, 1.875 * float(gaps[j]) / v_cap)
            effective_ramp = max(self.ramp_seconds, t_min)
            if effective_ramp > self.ramp_seconds + 1e-6:
                log.info(
                    "extending ramp_seconds from %.2f s to %.2f s to respect speed_scale=%.2f * max_velocity",
                    self.ramp_seconds,
                    effective_ramp,
                    self.speed_scale,
                )
            self._ramp_done.clear()
            self._ramp_start = here.copy()
            self._ramp_target = first_target.copy()
            self._ramp_duration = effective_ramp
            seg = _Segment(here.copy(), here.copy(), time.monotonic(), 0.0)

        emb_target_deadline_ms: float | None = None
        if _is_video_embedding_policy(self.policy) and self.embedding_publisher is not None:
            try:
                check_ms = time.monotonic() * 1000.0
                _, ring_meta = self.embedding_publisher.ring_buffer.assemble(
                    now_ms=check_ms,
                    max_staleness_ms=self._emb_max_staleness_ms,
                    max_window_span_ms=self._emb_max_window_span_ms,
                )
                step0_meta = self._last_attached_emb_meta or ring_meta
                emb_target_deadline_ms = self._compute_window_deadline_ms(step0_meta)
                with self._lock:
                    self._emb_ramp_target_deadline_ms = emb_target_deadline_ms
                if check_ms > emb_target_deadline_ms:
                    raise EmbeddingStaleError(
                        f"Step-0 embedding window expired before actuation "
                        f"({check_ms - emb_target_deadline_ms:.1f} ms past deadline)"
                    )
            except EmbeddingError as exc:
                self.request_stop("embedding_stale", str(exc))
                return

        self._smoothed_target = first_target.copy()
        io_updates = getattr(self.policy, "last_io_updates", None)
        if io_updates:
            if self._verify_live_control_state() is None:
                return
            try:
                self._send_io_update(io_updates)
            except Exception:
                return

        stream_t0 = time.monotonic()
        if emb_target_deadline_ms is not None and self.embedding_publisher is not None:
            try:
                stream_ms = stream_t0 * 1000.0
                self.embedding_publisher.ring_buffer.assemble(
                    now_ms=stream_ms,
                    max_staleness_ms=self._emb_max_staleness_ms,
                    max_window_span_ms=self._emb_max_window_span_ms,
                )
                if stream_ms > emb_target_deadline_ms:
                    raise EmbeddingStaleError(
                        f"Step-0 embedding window expired before servo start "
                        f"({stream_ms - emb_target_deadline_ms:.1f} ms past deadline)"
                    )
            except EmbeddingError as exc:
                self.request_stop("embedding_stale", str(exc))
                return

        self.result.steps = 1
        self._write_log_step(0, 0.0, now - rx, inf, 0.0, first_target, obs.positions)

        with self._lock:
            self._segment = seg
            self._last_sent = here.copy()  # reference for the first segment: the measured position
            self._last_target_t = stream_t0
        self._ramp_t0 = stream_t0
        self._sender = threading.Thread(target=self._send_loop, name="policy-servo", daemon=True)
        # absolute end of the stream, enforced by the sender whatever the policy's inference time
        self._deadline = stream_t0 + self.max_seconds
        self._streaming = True
        self._sender.start()

    def _loop(self) -> None:
        if self._stop.is_set():
            return
        ramped = self._ramp_duration > 0.0
        while not self._ramp_done.is_set() and not self._stop.is_set():
            now = time.monotonic()
            if now >= self._deadline:
                self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                return
            if self.policy.image_key and self._camera_stale(now):
                return
            if _is_video_embedding_policy(self.policy) and self.embedding_publisher is not None:
                try:
                    self._feed_embedding_camera_frame()
                    check_ms = time.monotonic() * 1000.0
                    _, ring_meta = self.embedding_publisher.ring_buffer.assemble(
                        now_ms=check_ms,
                        max_staleness_ms=self._emb_max_staleness_ms,
                        max_window_span_ms=self._emb_max_window_span_ms,
                    )
                    if check_ms > self._compute_window_deadline_ms(ring_meta):
                        raise EmbeddingStaleError("Newest clip oldest capture exceeded staleness budget during ramp")
                except EmbeddingError as exc:
                    self.request_stop("embedding_stale", str(exc))
                    return
                self._ramp_done.wait(min(0.01, max(0.002, self._deadline - now)))
            else:
                self._ramp_done.wait(min(0.05, max(0.005, self._deadline - now)))
        if self._stop.is_set():
            return
        if self.max_steps is not None and 1 >= self.max_steps:
            self._end_of_policy("max_steps", "1 steps")
            return

        s = self.session
        period = 1.0 / self.fps
        uses_gate = self._uses_commit_gate()
        is_chunked = _policy_chunk_size(self.policy) > 1
        if uses_gate:
            if ramped:
                # Quintic ramp-in lasted across multiple periods; drop step-0 cached chunk so _loop replans fresh.
                self.policy.clear_chunk_buffer()
                t_origin = time.monotonic()
                t0 = t_origin
                last_committed_period: int | None = None
                tick_k = 0
            else:
                t_origin = self._step0_origin if self._step0_origin > 0.0 else time.monotonic()
                t0 = t_origin
                last_committed_period = self._step0_committed_period
                tick_k = (last_committed_period + 1) if last_committed_period is not None else 1
        else:
            t0 = time.monotonic() - (period if ramped else 0.0)
            t_origin = t0
            last_committed_period = None
            tick_k = 1
        k = 1
        while not self._stop.is_set():
            due = t0 + tick_k * period
            now = time.monotonic()
            if due > now:
                if self._stop.wait(due - now):
                    break
                now = time.monotonic()
            lag = now - due
            self._lat["step_lag"].append(lag)
            if lag > period:
                self.result.late_steps += 1
                t0 = now - tick_k * period  # re-anchor: one step per tick, never a burst of catch-up steps
            if now >= self._deadline:
                self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                break
            cur_period = _elapsed_period(max(now, due), t_origin, period)
            if is_chunked and last_committed_period is not None and cur_period <= last_committed_period:
                tick_k += 1
                continue
            timed = s.latest_observation_timed()
            stop = self._check_telemetry(timed, time.monotonic())
            if stop:
                self.request_stop(*stop)
                break
            rx, obs = timed
            self._lat["obs_age"].append(now - rx)
            stop = self._check(obs)
            if stop:
                self.request_stop(*stop)
                break
            o = self._observation(obs)
            if not self._attach_vision_inputs(o, now, rx):
                break
            publish_now: float | None = None
            if uses_gate:
                self.policy.sync_run_context(
                    ChunkRunContext(
                        mode="live",
                        epoch_id=self._run_epoch_id,
                        lease_generation=self._lease_gen if (s.has_lease and s.lease_lost is None) else None,
                        active_ok=(
                            not self._stop.is_set()
                            and obs.is_operational
                            and obs.is_torqued
                            and not (obs.collision and obs.collision.get("active"))
                        ),
                    )
                )
                source = self._make_chunk_source(rx)
                freshness = self._make_chunk_freshness_limits(now)
                t_inf = time.perf_counter()
                ok, _ = self._infer_call(
                    self.policy.plan_chunk_step,
                    (o, cur_period),
                    {"source": source, "freshness": freshness},
                    min(self._deadline - time.monotonic(), self.stall_s),
                )
                inf = time.perf_counter() - t_inf
                if not ok:
                    if time.monotonic() >= self._deadline:
                        self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                    else:
                        self.request_stop("policy_stall", f"inference took longer than {self.stall_s:g} s")
                    break
                self._lat["inference"].append(inf)
                if self._verify_live_control_state() is None:
                    break
                gate_params = self._make_commit_gate_params()
                decision, gate_now = self.policy.commit_gate_now(
                    t_origin, period, last_committed_period, gate_params
                )
                if not decision.submit or decision.target is None:
                    tick_k += 1
                    continue
                last_committed_period = decision.commit_period
                action = decision.target
                publish_now = gate_now
                t_elapsed = max(0.0, gate_now - t_origin)
            else:
                t_elapsed = max(0.0, max(now, due) - t_origin)
                t_inf = time.perf_counter()
                # bounded wait: inference that blocks past the deadline or stall_s does not block the stop
                ok, action = self._infer((o, k, t_elapsed), min(self._deadline - time.monotonic(), self.stall_s))
                inf = time.perf_counter() - t_inf
                if not ok:
                    if time.monotonic() >= self._deadline:
                        self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                    else:
                        self.request_stop("policy_stall", f"inference took longer than {self.stall_s:g} s")
                    break
                self._lat["inference"].append(inf)
                if action is None:
                    self._end_of_policy("policy_done", f"{k} steps")
                    break
                if self._verify_live_control_state() is None:
                    break
            action_rad, bad_detail = self._validate_and_convert_action(action)
            if action_rad is None:
                self.request_stop("bad_action", bad_detail)
                break
            target = self._apply_ema(action_rad, step=k)
            self._publish(target, now=publish_now)
            io_updates = getattr(self.policy, "last_io_updates", None)
            if io_updates:
                if self._verify_live_control_state() is None:
                    break
                try:
                    self._send_io_update(io_updates)
                except Exception:
                    break
            self.result.steps = k + 1
            self._write_log_step(k, t_elapsed, now - rx, inf, lag, target, obs.positions)
            k += 1
            tick_k += 1
            if self.max_steps is not None and k >= self.max_steps:
                self._end_of_policy("max_steps", f"{k} steps")
                break

    def _end_of_policy(self, reason: str, detail: str) -> None:
        """No further target: keep streaming until the last segment has reached its target, plus one
        policy period of hold, then stop. During the hold the camera must stay fresh (``camera_stale``); reaching
        the deadline ends it as ``max_seconds``; any other stop meanwhile wins."""
        with self._lock:
            seg_end = self._segment.t0 + self._segment.duration
        hold_end = max(seg_end, time.monotonic()) + 1.0 / self.fps
        tick = 1.0 / self.servo_hz
        while not self._stop.is_set():
            now = time.monotonic()
            # the deadline outranks the end of the policy: a hold that reaches it ends as max_seconds
            if now >= self._deadline:
                self.request_stop("max_seconds", f"{self.max_seconds:g} s")
                return
            if now >= hold_end:
                self.request_stop(reason, detail)
                return
            if self.policy.image_key and self._camera_stale(now):  # same freshness rule as a policy step
                return
            self._stop.wait(min(hold_end, self._deadline, now + tick) - now)

    def _finish(self) -> None:
        s = self.session
        if not self.result.reason:
            self.result.reason = "stopped"
        try:
            # a fresh observation: after an interrupt during torque-on the latest one predates the ack
            obs = s.wait_for_observation(1.0)
        except RebotError as exc:
            self.result.park_detail = f"not parked: {exc}"
            return
        if obs is None or s.lease_lost is not None or not s.has_lease:
            self.result.park_detail = "not parked: the control lease is gone"
            return
        if obs.is_stopped:
            self.result.park_detail = f"not parked: arm in {obs.safety_state}; clear it in the cockpit"
            return
        if obs.collision and obs.collision.get("active"):
            self.result.park_detail = "not parked: collision hold"
            return
        try:
            if obs.is_operational:
                s.stop()
            if not self.park:
                self.result.park_detail = "holding (--no-park)"
                return
            if not obs.is_torqued:
                self.result.park_detail = "not parked: torque is off"
                return
            s.unload(wait=True, timeout=30.0)
            self.result.parked = True
            self.result.park_detail = "parked"
        except RebotError as exc:
            self.result.park_detail = f"park failed: {exc}"


# --------------------------------------------------------------------------- CLI


def _print_summary(r: RunResult) -> None:
    print(f"stopped: {r.reason}" + (f" ({r.detail})" if r.detail else ""))
    print(f"policy {r.policy}, follower {r.follower or 'unknown'}, {r.fps} Hz policy, {r.servo_hz:g} Hz servo")
    print(
        f"{r.steps} steps ({r.late_steps} late), {r.frames} servo frames ({r.late_frames} late), {r.duration_s:.2f} s"
    )
    print(
        f"lead-clipped frames {r.lead_clipped_frames} (per joint {r.lead_clips_per_joint}), "
        f"limit-clipped frames {r.limit_clipped_frames}"
        + (f", armd motion limits {r.armd_motion_limits}" if r.armd_motion_limits else "")
    )
    for name, st in r.latency_ms.items():
        if st:
            cols = "  ".join(f"{k} {st[k]:7.2f}" for k in ("mean", "p50", "p95", "max"))
            print(f"  {name:16s} {cols}")
    print(r.park_detail)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="rebot-policy",
        description="Run a LeRobot or scripted policy on the reBot arm through armd's servo stream.",
    )
    p.add_argument("--armd", default="192.168.16.1", help="armd host or URL (default port 8765)")
    p.add_argument("--camera", help="reCamera host or ws:// URL (default port 8001); needed by image policies")
    p.add_argument(
        "--policy",
        required=True,
        help="LeRobot pretrained dir / Hub repo id, replay:<dataset root>:<episode>, or sine:<joint>:<amp>:<period>",
    )
    p.add_argument(
        "--fps",
        type=int,
        help="policy steps per second (default: dataset fps for replay, train_config.json fps for a learned policy "
        "(required when it has none), 30 for sine)",
    )
    p.add_argument("--servo-hz", type=float, default=50.0, help="servo frame rate (default 50)")
    p.add_argument("--max-seconds", type=float, default=60.0)
    p.add_argument("--max-steps", type=int, help="stop after this many policy steps")
    p.add_argument("--task", default="", help="task text for language-conditioned policies")
    p.add_argument("--device", help="torch device (default cuda if available, else cpu)")
    p.add_argument("--no-park", action="store_true", help="hold position at the end instead of parking")
    p.add_argument(
        "--action-units",
        choices=["auto", "rad", "so101_norm", "deg"],
        default="auto",
        help=(
            "units for policy actions: auto (read from info.json, default rad; strictly requires unit_mode on SO-ARM), "
            "rad, so101_norm ([-100, 100], gripper [0, 100]), deg"
        ),
    )
    p.add_argument(
        "--state-units",
        choices=["auto", "rad", "so101_norm", "deg"],
        default="auto",
        help=(
            "units for policy observations: auto (read from info.json, default rad; strictly requires unit_mode on "
            "SO-ARM), rad, so101_norm, deg"
        ),
    )
    p.add_argument(
        "--lerobot-calib",
        help="path to LeRobot SO-100/SO-101 calibration JSON to align motor tick bounds for so101_norm",
    )
    p.add_argument(
        "--override-unit-mode",
        action="store_true",
        default=False,
        help="allow explicit action_units / state_units to override policy metadata unit_mode",
    )
    p.add_argument("--stall-s", type=float, default=1.0, help="stop when the policy gives no target for this long")
    p.add_argument("--max-frame-age", type=float, default=0.5, help="stop when the newest camera frame is older (s)")
    p.add_argument(
        "--max-obs-age",
        type=float,
        help="stop when the newest armd observation is older (s; default max(0.1, 3 / observation rate))",
    )
    p.add_argument("--log", help="write per-step JSON lines (latency, action, state) and a summary")
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="shadow mode: read-only telemetry + inference + validation without lease, torque, servo, or IO writes",
    )
    p.add_argument(
        "--max-start-gap-rad",
        type=float,
        default=0.5,
        help="maximum allowed per-joint gap (rad) between step-0 target and measured positions (default 0.5)",
    )
    p.add_argument(
        "--ramp-seconds",
        type=float,
        default=2.0,
        help="quintic ramp-in duration (s) when initial target differs from measured (default 2.0)",
    )
    p.add_argument(
        "--speed-scale",
        type=float,
        default=0.3,
        help="velocity scaling factor in [0.1, 1.0] applied to schema max_velocity in the 50 Hz sender (default 0.3)",
    )
    p.add_argument(
        "--ema-alpha",
        type=float,
        default=1.0,
        help="EMA smoothing factor in (0.0, 1.0] for policy targets after step 0 (default 1.0 = disabled)",
    )
    p.add_argument(
        "--release-gate",
        help="path to rebot-release-gate/v1 JSON authorizing live OnnxPolicy execution on real hardware",
    )
    p.add_argument(
        "--shadow-evidence",
        help="path to shadow-mode verification receipt JSON (required when gate declares shadow_evidence_sha256)",
    )
    p.add_argument(
        "--scene",
        dest="scene_id",
        help="active scene_id bound to the release gate (fallback: armd /api/v1/sandbox/state active_scene)",
    )
    p.add_argument(
        "--tool",
        dest="tool_id",
        help="active tool_id bound to the release gate (fallback: armd /api/v1/sandbox/state active_tool)",
    )
    p.add_argument(
        "--calibration-digest",
        help="calibration digest bound to the release gate (defaults to SHA-256 of --lerobot-calib or empty digest)",
    )
    p.add_argument(
        "--write-shadow-evidence",
        help="write shadow-mode verification receipt JSON to this path (requires --dry-run)",
    )
    p.add_argument(
        "--encoder",
        help="path to frozen encoder.onnx for video_embedding policies (default: <policy_dir>/encoder.onnx)",
    )
    p.add_argument(
        "--preprocess",
        help="path to preprocess.json for video_embedding policies (default: <policy_dir>/preprocess.json)",
    )
    p.add_argument(
        "--camera-clock-offset-ms",
        type=float,
        default=None,
        help="measured affine offset (ms) from camera device_ts_ms to host monotonic ms",
    )
    p.add_argument(
        "--camera-clock-uncertainty-ms",
        type=float,
        default=None,
        help="clock mapping uncertainty (ms, >= 0); required when --camera-clock-offset-ms is given",
    )
    p.add_argument(
        "--i-am-at-the-arm",
        action="store_true",
        help="required when armd drives a real arm (follower not mock/sim): you watch it and can cut power",
    )
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    def _term(*_: Any) -> None:
        raise KeyboardInterrupt

    saved: dict[int, Any] = {}

    def _handle(sig: int, handler: Any) -> None:
        try:
            old = signal.signal(sig, handler)
        except ValueError:  # not the main thread
            return
        saved.setdefault(sig, old)

    _handle(signal.SIGTERM, _term)
    try:
        return _main(args, _handle)
    finally:
        for sig, old in saved.items():
            signal.signal(sig, old)


def _write_shadow_evidence_atomic(target: Path, payload: dict[str, Any]) -> None:
    """Atomically publish a shadow-evidence JSON receipt via temp file + fsync + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(serialized)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _write_early_shadow_failure_evidence(
    args: argparse.Namespace,
    policy: Policy | None,
    *,
    reason: str,
    detail: str,
) -> None:
    if not (getattr(args, "dry_run", False) and getattr(args, "write_shadow_evidence", None)):
        return
    fps_val = args.fps if getattr(args, "fps", None) is not None else getattr(policy, "fps", None)
    payload = {
        "schema_version": SHADOW_EVIDENCE_SCHEMA_VERSION,
        "run_id": uuid.uuid4().hex,
        "policy": getattr(policy, "name", str(args.policy)),
        "policy_sha256": getattr(policy, "policy_sha256", None),
        "profile_id": None,
        "canonical_profile_id": None,
        "follower": None,
        "fps": int(fps_val) if isinstance(fps_val, int) and not isinstance(fps_val, bool) else 0,
        "steps": 0,
        "frames": 0,
        "reason": reason,
        "detail": detail,
        "violations": [
            {"type": reason, "detail": detail},
            {"type": "no_steps_executed", "detail": "shadow run failed before executing policy steps"},
        ],
        "shadow_run_passed": False,
        "dry_run": True,
    }
    _write_shadow_evidence_atomic(Path(args.write_shadow_evidence), payload)


def _main(args: argparse.Namespace, handle: Any) -> int:
    camera = None
    policy: Policy | None = None
    shadow_run_started = False
    try:
        policy = parse_policy(args.policy, device=args.device, task=args.task)
        embedding_publisher: EmbeddingPublisher | None = None
        if _is_video_embedding_policy(policy):
            pol_dir = Path(getattr(policy, "policy_dir", "."))
            enc_path = Path(args.encoder).expanduser() if args.encoder else (pol_dir / "encoder.onnx")
            prep_path = Path(args.preprocess).expanduser() if args.preprocess else (pol_dir / "preprocess.json")
            if not enc_path.is_file():
                raise RunnerError(
                    f"video_embedding policy requires encoder artifact ({enc_path} not found; pass --encoder)"
                )
            if not prep_path.is_file():
                raise RunnerError(
                    f"video_embedding policy requires preprocess config ({prep_path} not found; pass --preprocess)"
                )
            vis = getattr(getattr(policy, "manifest", None), "vision", None) or {}
            max_stale_ms = int(_effective_embedding_staleness_ms(vis, args.fps if args.fps is not None else policy.fps))
            embedding_publisher = EmbeddingPublisher(
                encoder_path=enc_path,
                preprocess_path=prep_path,
                embedding_dim=int(policy.embedding_dim),
                history_len=int(policy.history_len),
                max_staleness_ms=max_stale_ms,
                max_window_span_ms=int(vis["max_window_span_ms"]),
                expected_encoder_sha256=getattr(policy, "encoder_artifact_sha256", None),
                expected_preprocess_sha256=getattr(policy, "preprocess_config_sha256", None),
            )
        if policy.image_key and not args.camera:
            raise RunnerError(f"policy reads {policy.image_key}: pass --camera")
        if args.camera and (policy.image_key or _is_video_embedding_policy(policy)):
            from .lerobot_recorder import CameraStream

            camera = CameraStream(args.camera)
        client = ArmdClient(armd_url(args.armd))
        camera_clock_mapping: CameraClockMapping | None = None
        if args.camera_clock_offset_ms is not None:
            if args.camera_clock_uncertainty_ms is None:
                raise RunnerError(
                    "--camera-clock-uncertainty-ms is required when --camera-clock-offset-ms is provided"
                )
            camera_clock_mapping = CameraClockMapping(
                offset_ms=args.camera_clock_offset_ms,
                uncertainty_ms=args.camera_clock_uncertainty_ms,
                source="cli",
            )
        elif args.camera_clock_uncertainty_ms is not None:
            raise RunnerError(
                "--camera-clock-offset-ms is required when --camera-clock-uncertainty-ms is provided"
            )
        elif args.dry_run and _is_video_embedding_policy(policy):
            camera_clock_mapping = _probe_camera_clock_mapping(client, camera=camera)
        runner = PolicyRunner(
            client,
            policy,
            camera,
            fps=args.fps,
            servo_hz=args.servo_hz,
            max_seconds=args.max_seconds,
            max_steps=args.max_steps,
            park=not args.no_park,
            operator_present=args.i_am_at_the_arm,
            dry_run=args.dry_run,
            max_start_gap_rad=args.max_start_gap_rad,
            ramp_seconds=args.ramp_seconds,
            speed_scale=args.speed_scale,
            ema_alpha=args.ema_alpha,
            stall_s=args.stall_s,
            max_frame_age_s=args.max_frame_age,
            max_obs_age_s=args.max_obs_age,
            log_path=args.log,
            action_units=args.action_units,
            state_units=args.state_units,
            override_unit_mode=args.override_unit_mode,
            lerobot_calib=args.lerobot_calib,
            release_gate=args.release_gate,
            write_shadow_evidence=args.write_shadow_evidence,
            shadow_evidence=args.shadow_evidence,
            scene_id=args.scene_id,
            tool_id=args.tool_id,
            calibration_digest=args.calibration_digest,
            embedding_publisher=embedding_publisher,
            camera_clock_mapping=camera_clock_mapping,
        )
        print(
            f"policy {policy.name}"
            + (f" from {policy.source}" if policy.source else "")
            + (f", camera {policy.image_key} {policy.image_size}" if policy.image_key else "")
        )
        # from here a second Ctrl-C / SIGTERM during the stop and park is ignored instead of aborting it
        handle(signal.SIGINT, runner.handle_signal)
        handle(signal.SIGTERM, runner.handle_signal)
        shadow_run_started = True
        result = runner.run()
    except (RunnerError, ReleaseGateError, ValueError, ImportError, RebotError, OSError) as exc:
        if not shadow_run_started:
            _write_early_shadow_failure_evidence(args, policy, reason="error", detail=str(exc) or type(exc).__name__)
        print(f"rebot-policy: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # before the stream started (loading the policy, connecting)
        if not shadow_run_started:
            _write_early_shadow_failure_evidence(args, policy, reason="interrupted", detail="Ctrl-C / SIGTERM")
        print("rebot-policy: interrupted", file=sys.stderr)
        return 130
    _print_summary(result)
    if result.reason == "interrupted":
        return 130
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
