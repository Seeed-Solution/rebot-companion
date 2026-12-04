"""Tests for mixed-data weighted fine-tuning with frozen base-model stats in train_and_export.py."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from rebot_companion.onnx_policy import OnnxPolicyManifest  # noqa: E402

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


def _load_train_module():
    spec = importlib.util.spec_from_file_location("module_assembly_train_and_export", TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tae = _load_train_module()


def _make_dataset(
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


def _assert_stats_equal(a: dict[str, dict[str, list[float]]], b: dict[str, dict[str, list[float]]]) -> None:
    for group in ("observation.state", "action"):
        for key in ("mean", "std"):
            np.testing.assert_allclose(a[group][key], b[group][key], rtol=0.0, atol=1e-7)


def test_end_to_end_base_train_and_mixed_finetune_frozen_stats(tmp_path: Path) -> None:
    sim_dir = tmp_path / "sim"
    real_dir = tmp_path / "real"
    sim_stats = _make_dataset(sim_dir, num_episodes=2, frames_per_ep=28, seed=10)
    real_stats = _make_dataset(
        real_dir,
        num_episodes=2,
        frames_per_ep=28,
        seed=20,
        state_shift=0.85,
        action_shift=-0.45,
        photometric_shift=(1.2, 18.0, -25.0),
    )

    # Confirm real dataset's own stats differ substantially from sim's stats.
    mean_diff = np.max(
        np.abs(np.asarray(sim_stats["observation.state"]["mean"]) - np.asarray(real_stats["observation.state"]["mean"]))
    )
    assert mean_diff > 0.5

    # 1. Base train (1 epoch, default single-root path).
    base_ckpt_dir = tmp_path / "base_ckpt"
    base_bundle_dir = tmp_path / "base_bundle"
    rc_base = tae.main(
        [
            "--dataset-dir",
            str(sim_dir),
            "--ckpt-dir",
            str(base_ckpt_dir),
            "--bundle-dir",
            str(base_bundle_dir),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--chunk-size",
            "8",
            "--hidden-dim",
            "64",
            "--skip-tpu",
            "--no-pretrained",
            "--num-workers",
            "0",
            "--seed",
            "7",
        ]
    )
    assert rc_base == 0
    assert EXPECTED_BUNDLE_FILES.issubset({p.name for p in base_bundle_dir.iterdir()})

    base_ckpt_path = base_ckpt_dir / "module_assembly_act_lite.pt"
    base_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    base_policy_json = json.loads((base_bundle_dir / "policy.json").read_text())
    OnnxPolicyManifest.from_dict(base_policy_json)
    _assert_stats_equal(base_ckpt["meta"]["stats"], sim_stats)

    # 2. Mixed fine-tune (2 epochs, sim:0.7 + real:0.3, --stats-from omitted -> defaults to --resume).
    ft_ckpt_dir = tmp_path / "ft_ckpt"
    ft_bundle_dir = tmp_path / "ft_bundle"
    rc_ft = tae.main(
        [
            "--data",
            f"{sim_dir}:0.7,{real_dir}:0.3",
            "--resume",
            str(base_ckpt_path),
            "--ckpt-dir",
            str(ft_ckpt_dir),
            "--bundle-dir",
            str(ft_bundle_dir),
            "--epochs",
            "2",
            "--batch-size",
            "10",
            "--chunk-size",
            "8",
            "--hidden-dim",
            "64",
            "--skip-tpu",
            "--num-workers",
            "0",
            "--seed",
            "42",
        ]
    )
    assert rc_ft == 0

    ft_ckpt_path = ft_ckpt_dir / "module_assembly_act_lite.pt"
    ft_ckpt = torch.load(ft_ckpt_path, map_location="cpu", weights_only=False)
    assert np.isfinite(ft_ckpt["meta"]["final_l1"])

    # Verify model weights actually updated during fine-tuning.
    weight_diffs = [
        float((ft_ckpt["model_state"][k].float() - base_ckpt["model_state"][k].float()).abs().max())
        for k in base_ckpt["model_state"]
        if base_ckpt["model_state"][k].is_floating_point()
    ]
    assert max(weight_diffs) > 1e-6

    # (a) Dataset normalization uses frozen base stats (not real's own stats).
    real_ds_frozen = tae.EpisodeChunkDataset(real_dir, chunk_size=8, stats=base_ckpt["meta"]["stats"])
    real_ds_own = tae.EpisodeChunkDataset(real_dir, chunk_size=8)
    raw_state0 = real_ds_frozen.episodes[0]["states"][0]
    expected_norm = (raw_state0 - np.asarray(sim_stats["observation.state"]["mean"], dtype=np.float32)) / np.asarray(
        sim_stats["observation.state"]["std"], dtype=np.float32
    )
    np.testing.assert_allclose(real_ds_frozen[0]["state"].numpy(), expected_norm, rtol=0.0, atol=1e-6)
    assert float(np.max(np.abs(real_ds_frozen[0]["state"].numpy() - real_ds_own[0]["state"].numpy()))) > 1.0

    # (b) Saved fine-tuned checkpoint meta["stats"] matches base stats bit-for-bit.
    _assert_stats_equal(ft_ckpt["meta"]["stats"], base_ckpt["meta"]["stats"])
    assert ft_ckpt["meta"]["joint_names"] == DEFAULT_JOINT_NAMES
    assert ft_ckpt["meta"]["fps"] == 20
    assert ft_ckpt["meta"]["unit_mode"] == "rad"
    assert ft_ckpt["meta"]["resumed_from"] == str(base_ckpt_path)
    assert ft_ckpt["meta"]["stats_source"] == str(base_ckpt_path)
    assert len(ft_ckpt["meta"]["data_sources"]) == 2
    assert ft_ckpt["meta"]["data_sources"][0]["weight"] == pytest.approx(0.7)
    assert ft_ckpt["meta"]["data_sources"][1]["weight"] == pytest.approx(0.3)

    # (c) Exported bundle artifacts & policy.json["normalization"] match base stats exactly and differ from real.
    assert EXPECTED_BUNDLE_FILES.issubset({p.name for p in ft_bundle_dir.iterdir()})
    ft_policy_json = json.loads((ft_bundle_dir / "policy.json").read_text())
    manifest = OnnxPolicyManifest.from_dict(ft_policy_json)
    assert manifest.chunk_size == 8
    assert manifest.fps == 20
    assert list(manifest.joint_names or ()) == DEFAULT_JOINT_NAMES

    ft_norm = ft_policy_json["normalization"]
    base_norm = base_policy_json["normalization"]
    for key in ("state_mean", "state_std", "action_mean", "action_std"):
        np.testing.assert_allclose(ft_norm[key], base_norm[key], rtol=0.0, atol=1e-7)
    assert np.max(np.abs(np.asarray(ft_norm["state_mean"]) - np.asarray(real_stats["observation.state"]["mean"]))) > 0.5

    ft_report = json.loads((ft_bundle_dir / "export_report.json").read_text())
    assert ft_report["rmlp_max_err"] < 1e-4
    assert ft_report["encoder_sha256"] == ft_policy_json["vision"]["encoder_artifact_sha256"]
    assert ft_report["preprocess_sha256"] == ft_policy_json["vision"]["preprocess_config_sha256"]


def test_weighted_batch_sampler_exact_proportions_and_small_wrap() -> None:
    sampler = tae.WeightedBatchSampler(lengths=[100, 7], weights=[0.7, 0.3], batch_size=10, seed=123)
    assert len(sampler) == 11  # ceil((100 + 7) / 10)

    batches = list(sampler)
    assert len(batches) == 11
    real_indices_seen: list[int] = []
    for batch in batches:
        assert len(batch) == 10
        sim_count = sum(1 for i in batch if 0 <= i < 100)
        real_count = sum(1 for i in batch if 100 <= i < 107)
        assert sim_count == 7
        assert real_count == 3
        real_indices_seen.extend(i - 100 for i in batch if i >= 100)

    # Small dataset (7 frames) wraps cleanly and covers every single frame evenly.
    assert set(real_indices_seen) == set(range(7))
    assert len(real_indices_seen) == 33
    # First 7 batches draw 21 = 3 * 7 real samples -> exact 3 visits per index.
    counts_21 = {idx: real_indices_seen[:21].count(idx) for idx in range(7)}
    assert counts_21 == {idx: 3 for idx in range(7)}
    # Full 33 = 4 * 7 + 5 draws -> every index appears 4 or 5 times.
    counts_33 = [real_indices_seen.count(idx) for idx in range(7)]
    assert min(counts_33) == 4 and max(counts_33) == 5

    # Deterministic replay with same seed, and distinct shuffling on next epoch.
    sampler_dup = tae.WeightedBatchSampler(lengths=[100, 7], weights=[0.7, 0.3], batch_size=10, seed=123)
    assert list(sampler_dup) == batches
    next_epoch_batches = list(sampler)
    assert len(next_epoch_batches) == 11
    assert next_epoch_batches != batches

    # Non-integer quota (batch_size=64, weights=[0.7, 0.3]) averages within 0.01 of 0.7 / 0.3.
    sampler64 = tae.WeightedBatchSampler(
        lengths=[200, 15], weights=[0.7, 0.3], batch_size=64, num_batches=200, seed=99
    )
    sim_total = 0
    real_total = 0
    for batch in sampler64:
        assert len(batch) == 64
        s_cnt = sum(1 for i in batch if i < 200)
        r_cnt = sum(1 for i in batch if i >= 200)
        assert s_cnt in (44, 45)
        assert r_cnt in (19, 20)
        sim_total += s_cnt
        real_total += r_cnt
    total = sim_total + real_total
    assert abs(sim_total / total - 0.7) < 0.01
    assert abs(real_total / total - 0.3) < 0.01


def test_stats_from_variants_and_legacy_checkpoint(tmp_path: Path) -> None:
    sim_dir = tmp_path / "sim"
    real_dir = tmp_path / "real"
    sim_stats = _make_dataset(sim_dir, num_episodes=1, frames_per_ep=16, seed=1)
    _make_dataset(real_dir, num_episodes=1, frames_per_ep=16, seed=2, state_shift=0.9)

    base_ckpt_dir = tmp_path / "base_ckpt"
    base_bundle_dir = tmp_path / "base_bundle"
    assert (
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--ckpt-dir",
                str(base_ckpt_dir),
                "--bundle-dir",
                str(base_bundle_dir),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
                "--seed",
                "5",
            ]
        )
        == 0
    )

    base_ckpt_path = base_ckpt_dir / "module_assembly_act_lite.pt"
    stats_json_path = sim_dir / "meta" / "stats.json"
    policy_json_path = base_bundle_dir / "policy.json"

    # Load from .pt, stats.json, policy.json, dataset dir, bundle dir, and flat stats dir.
    flat_stats_dir = tmp_path / "flat_stats"
    flat_stats_dir.mkdir()
    (flat_stats_dir / "stats.json").write_text(stats_json_path.read_text())

    for source in (base_ckpt_path, stats_json_path, policy_json_path, sim_dir, base_bundle_dir, flat_stats_dir):
        loaded = tae.load_stats_from(source, expected_dim=7, expected_joint_names=DEFAULT_JOINT_NAMES, expected_fps=20)
        _assert_stats_equal(loaded, sim_stats)

    # Create a legacy checkpoint missing joint_names, fps, and unit_mode in meta.
    raw_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    for legacy_key in ("joint_names", "fps", "unit_mode"):
        raw_ckpt["meta"].pop(legacy_key, None)
    legacy_ckpt_path = tmp_path / "legacy.pt"
    torch.save(raw_ckpt, legacy_ckpt_path)

    ft_ckpt_dir = tmp_path / "legacy_ft_ckpt"
    ft_bundle_dir = tmp_path / "legacy_ft_bundle"
    with pytest.warns(UserWarning, match="missing legacy metadata"):
        rc = tae.main(
            [
                "--data",
                f"{sim_dir}:0.5",
                "--data",
                f"{real_dir}:0.5",
                "--resume",
                str(legacy_ckpt_path),
                "--stats-from",
                str(policy_json_path),
                "--ckpt-dir",
                str(ft_ckpt_dir),
                "--bundle-dir",
                str(ft_bundle_dir),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--num-workers",
                "0",
                "--lr-scale",
                "0.5",
                "--seed",
                "11",
            ]
        )
    assert rc == 0
    ft_policy = json.loads((ft_bundle_dir / "policy.json").read_text())
    np.testing.assert_allclose(
        ft_policy["normalization"]["state_mean"], sim_stats["observation.state"]["mean"], rtol=0.0, atol=1e-7
    )


def test_fail_closed_guards(tmp_path: Path) -> None:
    sim_dir = tmp_path / "sim"
    real_dir = tmp_path / "real"
    _make_dataset(sim_dir, num_episodes=1, frames_per_ep=12, seed=1)
    _make_dataset(real_dir, num_episodes=1, frames_per_ep=12, seed=2)

    base_ckpt_dir = tmp_path / "base_ckpt"
    base_bundle_dir = tmp_path / "base_bundle"
    assert (
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--ckpt-dir",
                str(base_ckpt_dir),
                "--bundle-dir",
                str(base_bundle_dir),
                "--epochs",
                "1",
                "--batch-size",
                "6",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )
        == 0
    )
    base_ckpt_path = base_ckpt_dir / "module_assembly_act_lite.pt"
    base_policy_path = base_bundle_dir / "policy.json"

    # 1. Refuses overwriting --resume checkpoint in-place.
    with pytest.raises(ValueError, match="collides with --resume"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--resume",
                str(base_ckpt_path),
                "--ckpt-dir",
                str(base_ckpt_dir),
                "--bundle-dir",
                str(tmp_path / "b1"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--num-workers",
                "0",
            ]
        )

    # 2. Refuses overwriting --stats-from inside --bundle-dir (file and dir) or at output checkpoint.
    for bad_stats_from in (base_policy_path, base_bundle_dir):
        with pytest.raises(ValueError, match="overwrite stats source"):
            tae.main(
                [
                    "--dataset-dir",
                    str(sim_dir),
                    "--stats-from",
                    str(bad_stats_from),
                    "--ckpt-dir",
                    str(tmp_path / "c2"),
                    "--bundle-dir",
                    str(base_bundle_dir),
                    "--epochs",
                    "1",
                    "--chunk-size",
                    "8",
                    "--hidden-dim",
                    "64",
                    "--skip-tpu",
                    "--no-pretrained",
                    "--num-workers",
                    "0",
                ]
            )
    with pytest.raises(ValueError, match="collides with stats source"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--stats-from",
                str(base_ckpt_path),
                "--ckpt-dir",
                str(base_ckpt_dir),
                "--bundle-dir",
                str(tmp_path / "b2_ckpt"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )

    # 3. Cross-root fps mismatch refused before training.
    bad_fps_dir = tmp_path / "bad_fps"
    _make_dataset(bad_fps_dir, num_episodes=1, frames_per_ep=12, fps=30)
    with pytest.raises(ValueError, match="fps mismatch"):
        tae.main(
            [
                "--data",
                f"{sim_dir}:0.7,{bad_fps_dir}:0.3",
                "--ckpt-dir",
                str(tmp_path / "c3"),
                "--bundle-dir",
                str(tmp_path / "b3"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )

    # 4. Cross-root joint_names mismatch refused before training.
    bad_jn_dir = tmp_path / "bad_jn"
    _make_dataset(
        bad_jn_dir,
        num_episodes=1,
        frames_per_ep=12,
        joint_names=["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"],
    )
    with pytest.raises(ValueError, match="joint_names mismatch"):
        tae.main(
            [
                "--data",
                f"{sim_dir}:0.7,{bad_jn_dir}:0.3",
                "--ckpt-dir",
                str(tmp_path / "c4"),
                "--bundle-dir",
                str(tmp_path / "b4"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )

    # 5. Non-rad unit_mode refused before training.
    bad_unit_dir = tmp_path / "bad_unit"
    _make_dataset(bad_unit_dir, num_episodes=1, frames_per_ep=12, unit_mode="deg")
    with pytest.raises(ValueError, match="unit_mode='rad'"):
        tae.main(
            [
                "--data",
                f"{sim_dir}:0.7,{bad_unit_dir}:0.3",
                "--ckpt-dir",
                str(tmp_path / "c5"),
                "--bundle-dir",
                str(tmp_path / "b5"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )

    # 6. Non-B601-DM joint order refused in multi-root / fine-tune.
    reordered_dir = tmp_path / "reordered"
    _make_dataset(
        reordered_dir,
        num_episodes=1,
        frames_per_ep=12,
        joint_names=["joint6", "joint5", "joint4", "joint3", "joint2", "joint1", "gripper"],
    )
    with pytest.raises(ValueError, match="B601-DM order"):
        tae.main(
            [
                "--data",
                f"{reordered_dir}:0.5,{reordered_dir}:0.5",
                "--ckpt-dir",
                str(tmp_path / "c6"),
                "--bundle-dir",
                str(tmp_path / "b6"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )

    # 7. Mismatched --resume chunk_size / hidden_dim refused (even with explicit --stats-from).
    with pytest.raises(ValueError, match="chunk_size"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--resume",
                str(base_ckpt_path),
                "--stats-from",
                str(sim_dir / "meta" / "stats.json"),
                "--ckpt-dir",
                str(tmp_path / "c7"),
                "--bundle-dir",
                str(tmp_path / "b7"),
                "--epochs",
                "1",
                "--chunk-size",
                "12",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--num-workers",
                "0",
            ]
        )

    with pytest.raises(ValueError, match="hidden_dim"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--resume",
                str(base_ckpt_path),
                "--stats-from",
                str(sim_dir / "meta" / "stats.json"),
                "--ckpt-dir",
                str(tmp_path / "c8"),
                "--bundle-dir",
                str(tmp_path / "b8"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "128",
                "--skip-tpu",
                "--num-workers",
                "0",
            ]
        )

    # 8. Conflicting fps in --resume checkpoint meta refused regardless of --stats-from.
    bad_ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    bad_ckpt["meta"]["fps"] = 30
    bad_ckpt_path = tmp_path / "bad_fps_ckpt.pt"
    torch.save(bad_ckpt, bad_ckpt_path)
    with pytest.raises(ValueError, match="fps"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--resume",
                str(bad_ckpt_path),
                "--stats-from",
                str(sim_dir / "meta" / "stats.json"),
                "--ckpt-dir",
                str(tmp_path / "c9"),
                "--bundle-dir",
                str(tmp_path / "b9"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--num-workers",
                "0",
            ]
        )

    # 9. Invalid --data specs and weights refused fail-closed.
    for bad_spec in (
        [f"{sim_dir}:0"],
        [f"{sim_dir}:-0.3"],
        [f"{sim_dir}:nan"],
        [f"{sim_dir}:inf"],
        [f"{sim_dir}:0.7,"],
        [f",{sim_dir}:0.7"],
        [f"{sim_dir}:abc"],
        [":0.5"],
        [""],
    ):
        with pytest.raises(ValueError):
            tae.parse_data_specs(bad_spec)

    # 10. Invalid --lr-scale refused.
    with pytest.raises(ValueError, match="--lr-scale"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--ckpt-dir",
                str(tmp_path / "c10"),
                "--bundle-dir",
                str(tmp_path / "b10"),
                "--epochs",
                "1",
                "--lr-scale",
                "0.0",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )

    # 11. Bad image_size_hw and invalid episode arrays (NaN) refused fail-closed.
    bad_hw_dir = tmp_path / "bad_hw"
    _make_dataset(bad_hw_dir, num_episodes=1, frames_per_ep=4, image_size_hw=[128, 128])
    with pytest.raises(ValueError, match="image_size_hw"):
        tae.validate_dataset_info(bad_hw_dir)

    nan_dir = tmp_path / "nan_ep"
    _make_dataset(nan_dir, num_episodes=1, frames_per_ep=4)
    ep_path = nan_dir / "episodes" / "ep_0000.npz"
    with np.load(ep_path) as d:
        s_nan = d["states"].copy()
        s_nan[0, 0] = np.nan
        np.savez_compressed(ep_path, states=s_nan, actions=d["actions"], images=d["images"])
    with pytest.raises(ValueError, match="non-finite"):
        tae.EpisodeChunkDataset(nan_dir, chunk_size=4)

    # 12. Valid repeatable & default-weight --data specs parse identically.
    assert tae.parse_data_specs([f"{sim_dir}:0.7", f"{real_dir}:0.3"]) == [(sim_dir, 0.7), (real_dir, 0.3)]
    assert tae.parse_data_specs([str(sim_dir)]) == [(sim_dir, 1.0)]


def test_output_collisions_symlinks_hardlinks_and_non_dir_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim_dir = tmp_path / "sim"
    _make_dataset(sim_dir, num_episodes=1, frames_per_ep=12, seed=1)

    base_ckpt_dir = tmp_path / "base_ckpt"
    base_bundle_dir = tmp_path / "base_bundle"
    assert (
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--ckpt-dir",
                str(base_ckpt_dir),
                "--bundle-dir",
                str(base_bundle_dir),
                "--epochs",
                "1",
                "--batch-size",
                "6",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )
        == 0
    )
    base_ckpt_path = base_ckpt_dir / "module_assembly_act_lite.pt"

    # B1a: --resume placed inside --bundle-dir (named policy.json) refused.
    bundle_with_resume = tmp_path / "bundle_with_resume"
    bundle_with_resume.mkdir()
    resume_inside_bundle = bundle_with_resume / "policy.json"
    shutil.copy2(base_ckpt_path, resume_inside_bundle)
    with pytest.raises(ValueError, match="--resume"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--resume",
                str(resume_inside_bundle),
                "--ckpt-dir",
                str(tmp_path / "c_b1a"),
                "--bundle-dir",
                str(bundle_with_resume),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--num-workers",
                "0",
            ]
        )

    # B1b: symlink inside --bundle-dir pointing to --resume refused.
    bundle_with_symlink = tmp_path / "bundle_with_symlink"
    bundle_with_symlink.mkdir()
    (bundle_with_symlink / "policy.json").symlink_to(base_ckpt_path)
    with pytest.raises(ValueError, match="--resume"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--resume",
                str(base_ckpt_path),
                "--ckpt-dir",
                str(tmp_path / "c_b1b"),
                "--bundle-dir",
                str(bundle_with_symlink),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--num-workers",
                "0",
            ]
        )

    # B1c: hard link between output checkpoint and --resume refused.
    hardlink_ckpt_dir = tmp_path / "hardlink_ckpt"
    hardlink_ckpt_dir.mkdir()
    os.link(base_ckpt_path, hardlink_ckpt_dir / "module_assembly_act_lite.pt")
    with pytest.raises(ValueError, match="collides with --resume"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--resume",
                str(base_ckpt_path),
                "--ckpt-dir",
                str(hardlink_ckpt_dir),
                "--bundle-dir",
                str(tmp_path / "b_b1c"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--num-workers",
                "0",
            ]
        )

    # M16: --bundle-dir or --ckpt-dir pointing to an existing regular file refused BEFORE training.
    def _should_not_construct_model(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Training/model construction must not start when output dir is invalid")

    monkeypatch.setattr(tae, "ModuleAssemblyACTLite", _should_not_construct_model)
    reg_file = tmp_path / "not_a_dir.txt"
    reg_file.write_text("occupied\n")
    with pytest.raises(ValueError, match="not a directory"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--ckpt-dir",
                str(tmp_path / "c_m16"),
                "--bundle-dir",
                str(reg_file),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )
    with pytest.raises(ValueError, match="not a directory"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--ckpt-dir",
                str(reg_file),
                "--bundle-dir",
                str(tmp_path / "b_m16"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "64",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )


def test_export_bundles_atomic_staging_cleans_up_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sim_dir = tmp_path / "sim"
    _make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=3)
    model = tae.ModuleAssemblyACTLite(chunk_size=8, hidden_dim=32, pretrained_backbone=False)

    bundle_dir = tmp_path / "existing_bundle"
    bundle_dir.mkdir()
    sentinel = bundle_dir / "policy.json"
    sentinel.write_text('{"sentinel": true}\n')

    def _fail_onnx(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("simulated onnx failure")

    monkeypatch.setattr(torch.onnx, "export", _fail_onnx)
    with pytest.raises(RuntimeError, match="simulated onnx failure"):
        tae.export_bundles(model, sim_dir, bundle_dir, chunk_size=8, compile_cvimodel=False)

    # Existing bundle remains untouched and no staging temp dirs remain.
    assert sentinel.read_text() == '{"sentinel": true}\n'
    assert not (bundle_dir / "model.rmlp").exists()
    assert not list(tmp_path.glob("*.bundle-tmp-*"))


def test_weighted_batch_sampler_unbiased_three_root_and_overflow_safe() -> None:
    # M10: 3-root systematic remainder allocation matches exact marginal expectation [0.9, 0.9, 0.2].
    sampler = tae.WeightedBatchSampler(
        lengths=[20, 20, 20],
        weights=[0.45, 0.45, 0.10],
        batch_size=2,
        num_batches=20_000,
        seed=2026,
    )
    totals = np.zeros(3, dtype=np.int64)
    for batch in sampler:
        assert len(batch) == 2
        for idx in batch:
            totals[idx // 20] += 1
    mean_counts = totals / 20_000.0
    np.testing.assert_allclose(mean_counts, [0.9, 0.9, 0.2], atol=0.02)

    # M11: overflow-safe normalization for extreme float64 weights.
    huge_sampler = tae.WeightedBatchSampler(
        lengths=[10, 10],
        weights=[1e308, 1e308],
        batch_size=4,
        num_batches=5,
        seed=7,
    )
    assert np.all(np.isfinite(huge_sampler.probs))
    np.testing.assert_allclose(huge_sampler.probs, [0.5, 0.5], atol=1e-12)
    for batch in huge_sampler:
        assert len(batch) == 4
        assert sum(1 for i in batch if i < 10) == 2
        assert sum(1 for i in batch if i >= 10) == 2


def test_dataset_dtype_and_stats_float32_and_sibling_meta_checks(tmp_path: Path) -> None:
    # M3: non-float dtypes (complex, bool, int, string) and float64->float32 overflow rejected.
    base_dir = tmp_path / "base_ep"
    _make_dataset(base_dir, num_episodes=1, frames_per_ep=4, seed=9)
    with np.load(base_dir / "episodes" / "ep_0000.npz") as d:
        good_states = d["states"].copy()
        good_actions = d["actions"].copy()
        good_images = d["images"].copy()

    bad_arrays = [
        ("complex", good_states.astype(np.complex64)),
        ("bool", np.ones_like(good_states, dtype=np.bool_)),
        ("int", np.zeros_like(good_states, dtype=np.int32)),
        ("str", np.full(good_states.shape, "0.1", dtype="<U4")),
        ("f64_overflow", np.full(good_states.shape, 1e100, dtype=np.float64)),
    ]
    for name, bad_s in bad_arrays:
        d_dir = tmp_path / f"bad_dtype_{name}"
        shutil.copytree(base_dir, d_dir)
        np.savez_compressed(
            d_dir / "episodes" / "ep_0000.npz",
            states=bad_s,
            actions=good_actions,
            images=good_images,
        )
        with pytest.raises(ValueError):
            tae.EpisodeChunkDataset(d_dir, chunk_size=4)

    # M12: float32 underflow-to-zero std (1e-100) and overflow-to-inf mean (1e100) rejected.
    bad_std_stats = {
        "observation.state": {"mean": [0.0] * 7, "std": [1e-100] + [1.0] * 6},
        "action": {"mean": [0.0] * 7, "std": [1.0] * 7},
    }
    with pytest.raises(ValueError, match="float32"):
        tae._validate_stats_dict(bad_std_stats)

    bad_mean_stats = {
        "observation.state": {"mean": [1e100] + [0.0] * 6, "std": [1.0] * 7},
        "action": {"mean": [0.0] * 7, "std": [1.0] * 7},
    }
    with pytest.raises(ValueError, match="float32"):
        tae._validate_stats_dict(bad_mean_stats)

    # M13: direct meta/stats.json path from an incompatible fps dataset rejected.
    fps30_dir = tmp_path / "fps30_ds"
    _make_dataset(fps30_dir, num_episodes=1, frames_per_ep=4, fps=30)
    with pytest.raises(ValueError, match="fps"):
        tae.load_stats_from(
            fps30_dir / "meta" / "stats.json",
            expected_dim=7,
            expected_joint_names=DEFAULT_JOINT_NAMES,
            expected_fps=20,
        )


def test_resume_checkpoint_required_meta_and_finite_weights(tmp_path: Path) -> None:
    sim_dir = tmp_path / "sim"
    _make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=4)
    primary_info = tae.validate_dataset_info(sim_dir, strict_s2r=True)

    model = tae.ModuleAssemblyACTLite(chunk_size=8, hidden_dim=32, pretrained_backbone=False)
    valid_meta = {
        "chunk_size": 8,
        "hidden_dim": 32,
        "joint_names": DEFAULT_JOINT_NAMES,
        "fps": 20,
        "unit_mode": "rad",
    }

    # M14: missing chunk_size rejected.
    no_chunk = tmp_path / "no_chunk.pt"
    meta_no_chunk = dict(valid_meta)
    meta_no_chunk.pop("chunk_size")
    torch.save({"model_state": model.state_dict(), "meta": meta_no_chunk}, no_chunk)
    with pytest.raises(ValueError, match="chunk_size"):
        tae._load_and_validate_resume_checkpoint(no_chunk, chunk_size=8, hidden_dim=32, primary_info=primary_info)

    # M14: missing hidden_dim rejected.
    no_hidden = tmp_path / "no_hidden.pt"
    meta_no_hidden = dict(valid_meta)
    meta_no_hidden.pop("hidden_dim")
    torch.save({"model_state": model.state_dict(), "meta": meta_no_hidden}, no_hidden)
    with pytest.raises(ValueError, match="hidden_dim"):
        tae._load_and_validate_resume_checkpoint(no_hidden, chunk_size=8, hidden_dim=32, primary_info=primary_info)

    # M15: NaN weight in model_state rejected.
    nan_state = {k: v.clone() for k, v in model.state_dict().items()}
    first_float_key = next(k for k, v in nan_state.items() if v.is_floating_point())
    nan_state[first_float_key].view(-1)[0] = float("nan")
    nan_ckpt = tmp_path / "nan_weights.pt"
    torch.save({"model_state": nan_state, "meta": valid_meta}, nan_ckpt)
    with pytest.raises(ValueError, match="non-finite"):
        tae._load_and_validate_resume_checkpoint(nan_ckpt, chunk_size=8, hidden_dim=32, primary_info=primary_info)


def test_strict_s2r_vs_legacy_default_and_joint_aliases_and_cli_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M17 + M18: legacy single-root dataset missing unit_mode & image_size_hw still trains & exports cleanly.
    legacy_dir = tmp_path / "legacy_ds"
    _make_dataset(legacy_dir, num_episodes=1, frames_per_ep=10, seed=6)
    info_path = legacy_dir / "meta" / "info.json"
    legacy_info = json.loads(info_path.read_text())
    legacy_info.pop("unit_mode", None)
    legacy_info.pop("image_size_hw", None)
    info_path.write_text(json.dumps(legacy_info, indent=2) + "\n")

    legacy_ckpt_dir = tmp_path / "legacy_ckpt"
    legacy_bundle_dir = tmp_path / "legacy_bundle"
    rc = tae.main(
        [
            "--dataset-dir",
            str(legacy_dir),
            "--ckpt-dir",
            str(legacy_ckpt_dir),
            "--bundle-dir",
            str(legacy_bundle_dir),
            "--epochs",
            "1",
            "--batch-size",
            "5",
            "--chunk-size",
            "8",
            "--hidden-dim",
            "32",
            "--skip-tpu",
            "--no-pretrained",
            "--num-workers",
            "0",
        ]
    )
    assert rc == 0
    assert EXPECTED_BUNDLE_FILES.issubset({p.name for p in legacy_bundle_dir.iterdir()})

    # Under --data / --resume, missing image_size_hw is rejected fail-closed.
    no_hw_dir = tmp_path / "no_hw_ds"
    _make_dataset(no_hw_dir, num_episodes=1, frames_per_ep=10, seed=8)
    no_hw_info_path = no_hw_dir / "meta" / "info.json"
    no_hw_info = json.loads(no_hw_info_path.read_text())
    no_hw_info.pop("image_size_hw", None)
    no_hw_info_path.write_text(json.dumps(no_hw_info, indent=2) + "\n")

    with pytest.raises(ValueError, match="image_size_hw"):
        tae.main(
            [
                "--data",
                f"{no_hw_dir}:1.0",
                "--ckpt-dir",
                str(tmp_path / "c_nohw_data"),
                "--bundle-dir",
                str(tmp_path / "b_nohw_data"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "32",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )

    legacy_ckpt_path = legacy_ckpt_dir / "module_assembly_act_lite.pt"
    with pytest.raises(ValueError, match="image_size_hw"):
        tae.main(
            [
                "--dataset-dir",
                str(no_hw_dir),
                "--resume",
                str(legacy_ckpt_path),
                "--ckpt-dir",
                str(tmp_path / "c_nohw_resume"),
                "--bundle-dir",
                str(tmp_path / "b_nohw_resume"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "32",
                "--skip-tpu",
                "--num-workers",
                "0",
            ]
        )

    # m1: resuming with stats defaulting to --resume deserializes the checkpoint only once.
    sim_dir = tmp_path / "sim_once"
    _make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=12)
    real_torch_load = torch.load
    load_calls = 0

    def _counting_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal load_calls
        load_calls += 1
        return real_torch_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", _counting_load)
    assert (
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--resume",
                str(legacy_ckpt_path),
                "--ckpt-dir",
                str(tmp_path / "c_once"),
                "--bundle-dir",
                str(tmp_path / "b_once"),
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "32",
                "--skip-tpu",
                "--num-workers",
                "0",
            ]
        )
        == 0
    )
    assert load_calls == 1

    # m2: per-joint B601-DM aliases (matching bridge.py) accepted.
    tae._validate_b601_joint_order(
        ["joint1", "joint_2", "joint3", "joint_4", "joint5", "joint_6", "gripper"],
        "mixed_alias",
    )

    # m3: default CLI arguments remain backward-compatible.
    parsed = tae.build_arg_parser().parse_args([])
    assert parsed.num_workers == 2
    assert parsed.no_pretrained is False
    assert parsed.lr_scale == 1.0
    assert parsed.resume is None
    assert parsed.data is None
    assert parsed.stats_from is None


def test_b1_ckpt_and_dataset_collisions_and_type_mismatch_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim_dir = tmp_path / "sim"
    _make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=1)

    def _should_not_construct_model(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Training/model construction must not start on output collision")

    monkeypatch.setattr(tae, "ModuleAssemblyACTLite", _should_not_construct_model)

    out_dir = tmp_path / "out"
    for bad_ckpt_sub in ("policy.json", "cali_images"):
        with pytest.raises(ValueError, match="collides with bundle output target"):
            tae.main(
                [
                    "--dataset-dir",
                    str(sim_dir),
                    "--ckpt-dir",
                    str(out_dir / bad_ckpt_sub),
                    "--bundle-dir",
                    str(out_dir),
                    "--epochs",
                    "1",
                    "--chunk-size",
                    "8",
                    "--hidden-dim",
                    "32",
                    "--skip-tpu",
                    "--no-pretrained",
                    "--num-workers",
                    "0",
                ]
            )

    # Dataset root inside --bundle-dir or equal to --ckpt-dir refused before training.
    ds_inside_bundle = tmp_path / "out_ds" / "cali_images"
    _make_dataset(ds_inside_bundle, num_episodes=1, frames_per_ep=8, seed=2)
    with pytest.raises(ValueError, match="input dataset|stats source"):
        tae.main(
            [
                "--dataset-dir",
                str(ds_inside_bundle),
                "--ckpt-dir",
                str(tmp_path / "c_ds_b"),
                "--bundle-dir",
                str(tmp_path / "out_ds"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "32",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )
    with pytest.raises(ValueError, match="collides with input dataset"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--ckpt-dir",
                str(sim_dir),
                "--bundle-dir",
                str(tmp_path / "b_ds_c"),
                "--epochs",
                "1",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "32",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )

    # _commit_staged_dir must NEVER rmtree an existing directory when publishing a staged regular file.
    bundle_dir = tmp_path / "type_mismatch_bundle"
    bundle_dir.mkdir()
    occupied_policy_dir = bundle_dir / "policy.json"
    occupied_policy_dir.mkdir()
    saved_ckpt = occupied_policy_dir / "module_assembly_act_lite.pt"
    saved_ckpt.write_bytes(b"precious-checkpoint")
    (bundle_dir / "model.rmlp").write_bytes(b"existing-rmlp")

    stage_dir = tmp_path / "stage_file_vs_dir"
    stage_dir.mkdir()
    (stage_dir / "model.rmlp").write_bytes(b"new-rmlp")
    (stage_dir / "policy.json").write_text('{"new": true}\n')
    with pytest.raises(ValueError, match="existing target is a directory"):
        tae._commit_staged_dir(stage_dir, bundle_dir)
    assert saved_ckpt.read_bytes() == b"precious-checkpoint"
    assert (bundle_dir / "model.rmlp").read_bytes() == b"existing-rmlp"

    # Conversely, staged directory targeting an existing regular file raises ValueError before touching anything.
    bundle_dir2 = tmp_path / "type_mismatch_bundle2"
    bundle_dir2.mkdir()
    (bundle_dir2 / "cali_images").write_text("not-a-dir\n")
    (bundle_dir2 / "model.rmlp").write_bytes(b"existing-rmlp-2")

    stage_dir2 = tmp_path / "stage_dir_vs_file"
    stage_dir2.mkdir()
    (stage_dir2 / "cali_images").mkdir()
    (stage_dir2 / "cali_images" / "img.png").write_bytes(b"png")
    (stage_dir2 / "model.rmlp").write_bytes(b"new-rmlp-2")
    with pytest.raises(ValueError, match="existing target is not a directory"):
        tae._commit_staged_dir(stage_dir2, bundle_dir2)
    assert (bundle_dir2 / "cali_images").read_text() == "not-a-dir\n"
    assert (bundle_dir2 / "model.rmlp").read_bytes() == b"existing-rmlp-2"


def test_m16_commit_staged_dir_rollback_on_publish_failure_and_empty_fastpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle_dir = tmp_path / "live_bundle"
    bundle_dir.mkdir()
    (bundle_dir / "model.rmlp").write_bytes(b"old-rmlp")
    (bundle_dir / "policy.json").write_text('{"old": true}\n')
    (bundle_dir / "cali_images").mkdir()
    (bundle_dir / "cali_images" / "old.txt").write_text("old-cali\n")
    (bundle_dir / "keep_me.txt").write_text("untouched\n")

    stage_dir = tmp_path / ".live_bundle.bundle-tmp-stage"
    stage_dir.mkdir()
    (stage_dir / "browser_policy.onnx").write_bytes(b"new-onnx")
    (stage_dir / "model.rmlp").write_bytes(b"new-rmlp")
    (stage_dir / "policy.json").write_text('{"new": true}\n')
    (stage_dir / "cali_images").mkdir()
    (stage_dir / "cali_images" / "new.txt").write_text("new-cali\n")

    real_replace = os.replace
    stage_move_count = 0

    def _fail_second_stage_move(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        nonlocal stage_move_count
        if Path(src).parent == stage_dir:
            stage_move_count += 1
            if stage_move_count == 2:
                raise OSError("simulated publish failure on second entry")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_second_stage_move)
    with pytest.raises(OSError, match="simulated publish failure"):
        tae._commit_staged_dir(stage_dir, bundle_dir)

    assert stage_move_count == 2
    assert (bundle_dir / "model.rmlp").read_bytes() == b"old-rmlp"
    assert (bundle_dir / "policy.json").read_text() == '{"old": true}\n'
    assert (bundle_dir / "cali_images" / "old.txt").read_text() == "old-cali\n"
    assert not (bundle_dir / "cali_images" / "new.txt").exists()
    assert not (bundle_dir / "browser_policy.onnx").exists()
    assert (bundle_dir / "keep_me.txt").read_text() == "untouched\n"
    assert not list(tmp_path.glob("*.bundle-bak-*"))

    # Empty existing bundle_dir uses single atomic os.replace(stage_dir, bundle_dir).
    monkeypatch.setattr(os, "replace", real_replace)
    empty_bundle = tmp_path / "empty_bundle"
    empty_bundle.mkdir()
    stage_empty = tmp_path / ".empty_bundle.bundle-tmp-stage"
    stage_empty.mkdir()
    (stage_empty / "policy.json").write_text('{"atomic": true}\n')

    replace_calls: list[tuple[Path, Path]] = []

    def _spy_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        replace_calls.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _spy_replace)
    tae._commit_staged_dir(stage_empty, empty_bundle)
    assert replace_calls == [(stage_empty, empty_bundle)]
    assert (empty_bundle / "policy.json").read_text() == '{"atomic": true}\n'
    assert not stage_empty.exists()


def test_m12_post_normalization_overflow_and_nonfinite_loss_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_dir = tmp_path / "tiny_std_ds"
    _make_dataset(ds_dir, num_episodes=1, frames_per_ep=6, seed=13)
    ep_path = ds_dir / "episodes" / "ep_0000.npz"
    with np.load(ep_path) as d:
        ones_s = np.ones_like(d["states"], dtype=np.float32)
        np.savez_compressed(ep_path, states=ones_s, actions=d["actions"], images=d["images"])

    tiny_std_stats = {
        "observation.state": {"mean": [0.0] * 7, "std": [1e-40] + [1.0] * 6},
        "action": {"mean": [0.0] * 7, "std": [1.0] * 7},
    }
    (ds_dir / "meta" / "stats.json").write_text(json.dumps(tiny_std_stats, indent=2) + "\n")

    with pytest.raises(ValueError, match="non-finite values after normalization"):
        tae.EpisodeChunkDataset(ds_dir, chunk_size=4)

    def _should_not_construct_model(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Model must not be constructed when post-normalization values overflow")

    monkeypatch.setattr(tae, "ModuleAssemblyACTLite", _should_not_construct_model)
    with pytest.raises(ValueError, match="non-finite values after normalization"):
        tae.main(
            [
                "--dataset-dir",
                str(ds_dir),
                "--ckpt-dir",
                str(tmp_path / "c_tiny_std"),
                "--bundle-dir",
                str(tmp_path / "b_tiny_std"),
                "--epochs",
                "1",
                "--chunk-size",
                "4",
                "--hidden-dim",
                "32",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )

    # Non-finite training loss is rejected before saving checkpoint.
    monkeypatch.undo()
    ok_dir = tmp_path / "ok_ds"
    _make_dataset(ok_dir, num_episodes=1, frames_per_ep=6, seed=14)
    ckpt_dir = tmp_path / "c_nan_loss"

    def _nan_forward(self: Any, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return torch.full(
            (state.shape[0], self.head.chunk_size, self.head.action_dim),
            float("nan"),
            device=state.device,
        )

    monkeypatch.setattr(tae.ModuleAssemblyACTLite, "forward", _nan_forward)
    with pytest.raises(ValueError, match="Non-finite training loss"):
        tae.main(
            [
                "--dataset-dir",
                str(ok_dir),
                "--ckpt-dir",
                str(ckpt_dir),
                "--bundle-dir",
                str(tmp_path / "b_nan_loss"),
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--chunk-size",
                "4",
                "--hidden-dim",
                "32",
                "--skip-tpu",
                "--no-pretrained",
                "--num-workers",
                "0",
            ]
        )
    assert not (ckpt_dir / "module_assembly_act_lite.pt").exists()


def test_m15_resume_float64_overflow_rejected_after_load_state_dict(tmp_path: Path) -> None:
    sim_dir = tmp_path / "sim"
    sim_stats = _make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=15)

    model = tae.ModuleAssemblyACTLite(chunk_size=8, hidden_dim=32, pretrained_backbone=False)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    first_float_key = next(k for k, v in state.items() if v.is_floating_point())
    state[first_float_key] = torch.full_like(state[first_float_key], 1e39, dtype=torch.float64)

    ckpt_path = tmp_path / "f64_overflow.pt"
    torch.save(
        {
            "model_state": state,
            "meta": {
                "chunk_size": 8,
                "hidden_dim": 32,
                "stats": sim_stats,
                "joint_names": DEFAULT_JOINT_NAMES,
                "fps": 20,
                "unit_mode": "rad",
            },
        },
        ckpt_path,
    )

    out_ckpt_dir = tmp_path / "c_m15"
    with pytest.raises(ValueError, match="non-finite"):
        tae.main(
            [
                "--dataset-dir",
                str(sim_dir),
                "--resume",
                str(ckpt_path),
                "--ckpt-dir",
                str(out_ckpt_dir),
                "--bundle-dir",
                str(tmp_path / "b_m15"),
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "32",
                "--skip-tpu",
                "--num-workers",
                "0",
            ]
        )
    assert not (out_ckpt_dir / "module_assembly_act_lite.pt").exists()


def test_m1_single_stats_validation_and_m3_default_training_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim_dir = tmp_path / "sim"
    real_dir = tmp_path / "real"
    sim_stats = _make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=16)
    _make_dataset(real_dir, num_episodes=1, frames_per_ep=8, seed=17)

    # m1: main() validates stats once across resume + 2 datasets + export, while direct callers still validate.
    base_model = tae.ModuleAssemblyACTLite(chunk_size=8, hidden_dim=32, pretrained_backbone=False)
    base_ckpt_path = tmp_path / "base_m1.pt"
    torch.save(
        {
            "model_state": base_model.state_dict(),
            "meta": {
                "chunk_size": 8,
                "hidden_dim": 32,
                "stats": sim_stats,
                "joint_names": DEFAULT_JOINT_NAMES,
                "fps": 20,
                "unit_mode": "rad",
            },
        },
        base_ckpt_path,
    )

    real_validate_stats = tae._validate_stats_dict
    validate_calls = 0

    def _counting_validate_stats(*args: Any, **kwargs: Any) -> Any:
        nonlocal validate_calls
        validate_calls += 1
        return real_validate_stats(*args, **kwargs)

    monkeypatch.setattr(tae, "_validate_stats_dict", _counting_validate_stats)
    assert (
        tae.main(
            [
                "--data",
                f"{sim_dir}:0.7,{real_dir}:0.3",
                "--resume",
                str(base_ckpt_path),
                "--ckpt-dir",
                str(tmp_path / "c_m1"),
                "--bundle-dir",
                str(tmp_path / "b_m1"),
                "--epochs",
                "1",
                "--batch-size",
                "4",
                "--chunk-size",
                "8",
                "--hidden-dim",
                "32",
                "--skip-tpu",
                "--num-workers",
                "0",
            ]
        )
        == 0
    )
    assert validate_calls == 1

    bad_raw_stats = {
        "observation.state": {"mean": [0.0] * 7, "std": [0.0] * 7},
        "action": {"mean": [0.0] * 7, "std": [1.0] * 7},
    }
    with pytest.raises(ValueError, match="strictly positive"):
        tae.EpisodeChunkDataset(sim_dir, chunk_size=8, stats=bad_raw_stats)
    with pytest.raises(ValueError, match="strictly positive"):
        tae.export_bundles(
            base_model, sim_dir, tmp_path / "b_direct_bad", chunk_size=8, compile_cvimodel=False, stats=bad_raw_stats
        )

    # m3: default main() passes shuffle=True, num_workers=2, and pretrained_backbone=True.
    monkeypatch.undo()
    real_dataloader = tae.DataLoader
    real_model_cls = tae.ModuleAssemblyACTLite
    loader_kwargs_seen: list[dict[str, Any]] = []
    model_kwargs_seen: list[dict[str, Any]] = []

    def _spy_dataloader(dataset: Any, *args: Any, **kwargs: Any) -> Any:
        loader_kwargs_seen.append(dict(kwargs))
        safe_kwargs = dict(kwargs)
        safe_kwargs["num_workers"] = 0
        return real_dataloader(dataset, *args, **safe_kwargs)

    def _spy_model(*args: Any, **kwargs: Any) -> Any:
        model_kwargs_seen.append(dict(kwargs))
        safe_kwargs = dict(kwargs)
        safe_kwargs["pretrained_backbone"] = False
        safe_kwargs["hidden_dim"] = 32
        return real_model_cls(*args, **safe_kwargs)

    monkeypatch.setattr(tae, "DataLoader", _spy_dataloader)
    monkeypatch.setattr(tae, "ModuleAssemblyACTLite", _spy_model)
    monkeypatch.setattr(tae, "export_bundles", lambda *_a, **_kw: {"stub": True})

    rc = tae.main(
        [
            "--dataset-dir",
            str(sim_dir),
            "--ckpt-dir",
            str(tmp_path / "c_defaults"),
            "--bundle-dir",
            str(tmp_path / "b_defaults"),
            "--epochs",
            "1",
            "--skip-tpu",
        ]
    )
    assert rc == 0
    assert len(loader_kwargs_seen) == 1
    assert loader_kwargs_seen[0]["shuffle"] is True
    assert loader_kwargs_seen[0]["num_workers"] == 2
    assert len(model_kwargs_seen) == 1
    assert model_kwargs_seen[0]["pretrained_backbone"] is True
