"""Shared helpers for S2R fine-tuning tests."""

from __future__ import annotations

import functools
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "scenes" / "module_assembly" / "train_and_export.py"
EXPECTED_BUNDLE_FILES = {
    "model.rmlp",
    "vision_encoder.onnx",
    "browser_policy.onnx",
    "preprocess.json",
    "policy.json",
    "export_report.json",
}
DEFAULT_JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"]


@functools.lru_cache(maxsize=1)
def load_train_module() -> Any:
    spec = importlib.util.spec_from_file_location("module_assembly_train_and_export", TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_dataset(
    root: Path,
    *,
    num_episodes: int = 2,
    frames_per_ep: int = 28,
    seed: int = 0,
    fps: int = 20,
    unit_mode: str = "rad",
    joint_names: list[str] | None = None,
    image_size_hw: list[int] | None = None,
    state_shift: float = 0.0,
    action_shift: float = 0.0,
    photometric_shift: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Create a tiny synthetic module_assembly dataset on disk."""
    rng = np.random.default_rng(seed)
    ep_dir = root / "episodes"
    meta_dir = root / "meta"
    ep_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    for ep_idx in range(num_episodes):
        t = np.linspace(0.0, 1.0, frames_per_ep, dtype=np.float32)[:, None]
        phase = np.arange(7, dtype=np.float32)[None, :] * 0.25 + ep_idx * 0.1
        states = np.sin(t * 2.0 + phase).astype(np.float32) * 0.4 + state_shift
        states += rng.normal(0.0, 0.03, size=states.shape).astype(np.float32)
        actions = states + 0.05 + action_shift

        base_img = rng.integers(40, 180, size=(frames_per_ep, 224, 224, 3), dtype=np.uint8)
        if photometric_shift is not None:
            gain, bias, blue_tint = photometric_shift
            shifted = base_img.astype(np.float32) * gain + bias
            shifted[..., 2] += blue_tint
            base_img = np.clip(shifted, 0.0, 255.0).astype(np.uint8)

        np.savez_compressed(
            ep_dir / f"ep_{ep_idx:04d}.npz",
            states=states,
            actions=actions,
            images=base_img,
            seed=np.int64(seed + ep_idx),
        )
        all_states.append(states)
        all_actions.append(actions)

    cat_s = np.concatenate(all_states, axis=0)
    cat_a = np.concatenate(all_actions, axis=0)
    jn = list(DEFAULT_JOINT_NAMES if joint_names is None else joint_names)
    info = {
        "scene": "module_assembly",
        "robot": "b601dm",
        "tool": "thin_compliant_gripper",
        "fps": fps,
        "unit_mode": unit_mode,
        "joint_names": jn,
        "image_size_hw": [224, 224] if image_size_hw is None else image_size_hw,
        "num_episodes": num_episodes,
        "total_frames": int(cat_s.shape[0]),
    }
    stats = {
        "observation.state": {
            "mean": cat_s.mean(axis=0).tolist(),
            "std": np.maximum(cat_s.std(axis=0), 1e-4).tolist(),
        },
        "action": {
            "mean": cat_a.mean(axis=0).tolist(),
            "std": np.maximum(cat_a.std(axis=0), 1e-4).tolist(),
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def assert_stats_equal(a: dict[str, dict[str, list[float]]], b: dict[str, dict[str, list[float]]]) -> None:
    for group in ("observation.state", "action"):
        for key in ("mean", "std"):
            np.testing.assert_allclose(a[group][key], b[group][key], rtol=0.0, atol=1e-7)
