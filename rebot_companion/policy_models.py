from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from rebot.client import ObservationSchema

from . import units
from ._policy_chunking import (
    ChunkFreshnessLimits,
    ChunkRunContext,
    ChunkSource,
    CommitGateDecision,
    CommitGateParams,
    _ActionChunker,
)
from .embedding_publisher import assemble_embedding_input
from .lerobot_recorder import EXTRAS, JOINT_NAMES
from .onnx_policy import (
    TOP1_BOX_NORM_V1_LAYOUT,
    VIDEO_EMBEDDING_SOURCE,
    OnnxPolicyManifest,
    ResidualPolicySpec,
    allowed_concrete_action_shapes,
    format_expected_action_shapes,
    is_compatible_onnx_action_shape,
    is_unflattened_chunk_onnx_shape,
    validate_image_spec,
    validate_normalization_stats,
)
from .release_gate import (
    ReleaseGateError,
    RunnerError,
    _resolve_policy_dir_bundle,
    load_immutable_onnx_snapshot,
    reject_external_onnx_data,
)
from .rmlp_export import (
    RmlpExportError,
    RmlpLayer,
    eval_rmlp_numpy,
    validate_rmlp_against_manifest,
    validate_rmlp_pair_against_manifest,
)

log = logging.getLogger("rebot_companion.policy_runner")

STATE_KEY = "observation.state"
EMBEDDING_KEY = "observation.embedding"
VISION_KEY = "observation.vision"
EXTRA_KEYS = dict(EXTRAS.values())  # dataset key -> ArmStatus attribute, as rebot-record writes them
ROBOT_TYPE = "rebot_b601_dm"


class NonFiniteActionError(ValueError):
    """Raised when policy inference or residual combination produces a non-finite value."""

    code = "NON_FINITE"


def stop_reason_for_exception(exc: Exception) -> tuple[str, str]:
    """Map a policy step exception to ``PolicyRunner.request_stop(reason, detail)`` arguments."""
    if isinstance(exc, NonFiniteActionError):
        return "NON_FINITE", str(exc)
    return "error", str(exc) if isinstance(exc, RunnerError) else f"{type(exc).__name__}: {exc}"


def eval_residual_step_f32(
    base_layers: list[RmlpLayer],
    residual_layers: list[RmlpLayer],
    obs_in: np.ndarray,
    *,
    spec: ResidualPolicySpec,
    base_action_mean: np.ndarray | None = None,
    base_action_std: np.ndarray | None = None,
) -> np.ndarray:
    """Execute the exact ``armd`` f32 residual pipeline:
    base -> finite -> residual -> finite -> independent denorm -> finite ->
    scale -> finite (BEFORE clamp) -> clamp(±max_residual) -> add -> finite.

    Always executes and validates residual inference even when ``scale == 0.0``.
    """
    obs_f32 = np.ascontiguousarray(obs_in, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(obs_f32)):
        raise NonFiniteActionError(f"NON_FINITE: policy input contains non-finite values: {obs_f32.tolist()}")

    # 1. Infer base and check raw output finiteness.
    try:
        base_raw = np.asarray(eval_rmlp_numpy(base_layers, obs_f32), dtype=np.float32).reshape(-1)
    except RmlpExportError as exc:
        if "non-finite" in str(exc).lower():
            raise NonFiniteActionError(f"NON_FINITE: base model inference produced non-finite output: {exc}") from exc
        raise
    if not np.all(np.isfinite(base_raw)):
        raise NonFiniteActionError(f"NON_FINITE: base model output is non-finite: {base_raw.tolist()}")

    # 2. Assemble residual input: obs_in or [obs_in, base_raw].
    if spec.input_includes_base_action:
        res_in = np.ascontiguousarray(np.concatenate([obs_f32, base_raw], axis=0), dtype=np.float32)
    else:
        res_in = obs_f32

    # 3. Always run and validate residual inference, even when scale == 0.0.
    try:
        res_raw = np.asarray(eval_rmlp_numpy(residual_layers, res_in), dtype=np.float32).reshape(-1)
    except RmlpExportError as exc:
        if "non-finite" in str(exc).lower():
            raise NonFiniteActionError(
                f"NON_FINITE: residual model inference produced non-finite output: {exc}"
            ) from exc
        raise
    if not np.all(np.isfinite(res_raw)):
        raise NonFiniteActionError(f"NON_FINITE: residual model output is non-finite: {res_raw.tolist()}")

    # 4. Independently denormalize base and residual in f32 into base policy's declared units.
    with np.errstate(over="ignore", invalid="ignore"):
        if base_action_mean is not None and base_action_std is not None:
            base_u = np.add(
                np.multiply(base_raw, base_action_std.astype(np.float32, copy=False), dtype=np.float32),
                base_action_mean.astype(np.float32, copy=False),
                dtype=np.float32,
            )
        else:
            base_u = base_raw.copy()
        if not np.all(np.isfinite(base_u)):
            raise NonFiniteActionError(f"NON_FINITE: denormalized base output is non-finite: {base_u.tolist()}")

        if spec.normalization is not None:
            r_mean = np.asarray(spec.normalization.action_mean, dtype=np.float32)
            r_std = np.asarray(spec.normalization.action_std, dtype=np.float32)
            res_u = np.add(np.multiply(res_raw, r_std, dtype=np.float32), r_mean, dtype=np.float32)
        else:
            res_u = res_raw.copy()
        if not np.all(np.isfinite(res_u)):
            raise NonFiniteActionError(f"NON_FINITE: denormalized residual output is non-finite: {res_u.tolist()}")

        # 5. Scale (check finiteness BEFORE clamp), signed per-axis clamp, and add in f32.
        scale_arr = np.asarray(spec.scale, dtype=np.float32)
        max_arr = np.asarray(spec.max_residual, dtype=np.float32)
        scaled = np.multiply(scale_arr, res_u, dtype=np.float32)
        if not np.all(np.isfinite(scaled)):
            raise NonFiniteActionError(f"NON_FINITE: scaled residual is non-finite: {scaled.tolist()}")
        clamped = np.clip(scaled, -max_arr, max_arr).astype(np.float32, copy=False)
        combined = np.add(base_u, clamped, dtype=np.float32)
        if not np.all(np.isfinite(combined)):
            raise NonFiniteActionError(f"NON_FINITE: combined residual action is non-finite: {combined.tolist()}")
    return combined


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
    """Pure-NumPy ``RMLP\\x01`` policy (single-model or residual pair) for PC ``mock`` / ``sim`` / ``shadow``."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path).expanduser()
        if p.is_file() and p.name == "policy.json":
            p = p.parent
        if not p.is_dir():
            raise RunnerError(f"RMLP policy directory {path} does not exist")

        try:
            snap = _resolve_policy_dir_bundle(p, reject_external_onnx=False)
        except ReleaseGateError as exc:
            raise RunnerError(str(exc)) from exc

        dir_path = snap.dir_path
        policy_json_bytes = snap.policy_json_bytes
        rmlp_bytes = snap.model_bytes
        policy_sha256 = snap.digest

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

        self.is_residual = manifest.is_residual
        self.residual_spec = manifest.residual_spec
        self.residual_layers: list[RmlpLayer] | None = None
        self.budget_warnings: list[str] = []

        if self.is_residual:
            if snap.residual_bytes is None or self.residual_spec is None:
                raise RunnerError(f"Residual policy {manifest.name!r} is missing residual model bytes")
            try:
                base_layers, res_layers, warnings = validate_rmlp_pair_against_manifest(
                    rmlp_bytes, snap.residual_bytes, raw_manifest
                )
            except RmlpExportError as exc:
                raise RunnerError(str(exc)) from exc
            self.layers = base_layers
            self.residual_layers = res_layers
            self.budget_warnings = warnings
        else:
            self.layers = validate_rmlp_against_manifest(rmlp_bytes, raw_manifest)

        self._init_manifest_attrs(manifest, dir_path, policy_sha256, "rmlp")
        self.image_key = None
        self.image_size = None
        self.embedding_key = EMBEDDING_KEY
        self.inputs = (STATE_KEY, EMBEDDING_KEY) if self.is_video_embedding else (STATE_KEY,)

    def _assemble_model_in(self, obs: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        if self.is_video_embedding:
            raw_emb = _extract_embedding_from_obs(obs, self.embedding_key, self.embedding_dim, self.history_len)
            return assemble_embedding_input(
                state,
                raw_emb,
                embedding_dim=self.embedding_dim,
                history_len=self.history_len,
                embedding_norm=self._embedding_norm,
            )
        if self._is_top1_box:
            if VISION_KEY not in obs:
                raise ValueError(f"Missing vision observation key {VISION_KEY!r} for top1_box_norm_v1")
            vis = np.asarray(obs[VISION_KEY], dtype=np.float32).reshape(-1)
            if vis.shape != (6,) or not np.all(np.isfinite(vis)):
                raise NonFiniteActionError(
                    f"NON_FINITE: top1_box_norm_v1 requires 6 finite floats, got shape={vis.shape}"
                )
            return np.ascontiguousarray(np.concatenate([state, vis], axis=0), dtype=np.float32)
        return np.ascontiguousarray(state, dtype=np.float32)

    def _eval_model(self, obs: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        model_in = self._assemble_model_in(obs, state)
        try:
            return np.asarray(eval_rmlp_numpy(self.layers, model_in.reshape(1, -1)), dtype=np.float32)
        except RmlpExportError as exc:
            if "non-finite" in str(exc).lower():
                raise NonFiniteActionError(f"NON_FINITE: {exc}") from exc
            raise

    def _eval_residual_policy_units(self, obs: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        assert self.residual_layers is not None and self.residual_spec is not None
        model_in = self._assemble_model_in(obs, state)
        return eval_residual_step_f32(
            self.layers,
            self.residual_layers,
            model_in,
            spec=self.residual_spec,
            base_action_mean=self._action_mean,
            base_action_std=self._action_std,
        )

    def _infer_chunk_for_obs(self, obs: dict[str, np.ndarray], state: np.ndarray) -> np.ndarray:
        if self.is_residual:
            combined = self._eval_residual_policy_units(obs, state)
            return self._validate_chunk_output(combined.reshape(1, -1))
        return self._validate_chunk_output(self._eval_model(obs, state))

    def _denormalize_action_step(self, step_action: np.ndarray) -> np.ndarray:
        if self.is_residual:
            action = np.asarray(step_action, dtype=np.float64).reshape(-1)
            if not np.all(np.isfinite(action)):
                raise NonFiniteActionError(f"NON_FINITE: combined residual action is non-finite: {action.tolist()}")
            return action
        return super()._denormalize_action_step(step_action)

    def select(self, obs: dict[str, np.ndarray], step: int, t: float) -> np.ndarray | None:
        state = self._normalize_state(obs)
        if self.is_residual:
            return self._eval_residual_policy_units(obs, state).astype(np.float64)
        if self.chunk_size <= 1:
            return self._denormalize_action(self._eval_model(obs, state))

        step_norm = self._chunker.step(t, lambda: self._infer_chunk_for_obs(obs, state))
        return self._denormalize_action_step(step_norm)

    def step_arm_rad(
        self,
        measured_arm_rad: list[float] | tuple[float, ...] | np.ndarray,
        arm_limits: list[dict[str, Any]],
        *,
        gripper_index: int | None = None,
        gripper_bounds: tuple[float, float] | list[float] | None = None,
        vision_features: list[float] | tuple[float, ...] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Run one full armd-equivalent step: permute arm->policy -> units -> infer -> units -> permute policy->arm."""
        arm_rad = np.asarray(measured_arm_rad, dtype=np.float32).reshape(-1)
        arm_names = [str(lim["name"]) for lim in arm_limits]
        policy_names = list(self.manifest.joint_names) if self.manifest.joint_names is not None else arm_names
        arm_to_pol = [arm_names.index(name) for name in policy_names]

        pol_rad = [float(arm_rad[i]) for i in arm_to_pol]
        pol_limits = [arm_limits[i] for i in arm_to_pol]
        pol_gripper_idx = (
            arm_to_pol.index(gripper_index) if (gripper_index is not None and gripper_index in arm_to_pol) else None
        )
        closed_rad = float(gripper_bounds[0]) if gripper_bounds is not None else None
        open_rad = float(gripper_bounds[1]) if gripper_bounds is not None else None

        unit_mode = self.manifest.unit_mode
        if unit_mode != "rad":
            state_units = units.from_armd(
                pol_rad,
                unit_mode,
                limits=pol_limits,
                gripper_joint=pol_gripper_idx,
                closed_rad=closed_rad,
                open_rad=open_rad,
            )
        else:
            state_units = pol_rad

        obs: dict[str, np.ndarray] = {STATE_KEY: np.asarray(state_units, dtype=np.float32)}
        if vision_features is not None:
            obs[VISION_KEY] = np.asarray(vision_features, dtype=np.float32)

        action_units = self.select(obs, 0, 0.0)
        assert action_units is not None
        if unit_mode != "rad":
            pol_target_rad = units.to_armd(
                action_units.tolist(),
                unit_mode,
                limits=pol_limits,
                gripper_joint=pol_gripper_idx,
                closed_rad=closed_rad,
                open_rad=open_rad,
            )
        else:
            pol_target_rad = action_units.tolist()

        out_arm_rad = np.empty(len(arm_names), dtype=np.float32)
        for pol_i, arm_i in enumerate(arm_to_pol):
            out_arm_rad[arm_i] = np.float32(pol_target_rad[pol_i])
        return out_arm_rad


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
