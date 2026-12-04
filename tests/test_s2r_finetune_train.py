"""Training, weighted sampling, and CLI boundary tests for S2R fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from rebot_companion.onnx_policy import OnnxPolicyManifest  # noqa: E402
from rebot_companion.s2r import finetune_stats  # noqa: E402
from tests._s2r_finetune_helpers import (  # noqa: E402
    DEFAULT_JOINT_NAMES,
    EXPECTED_BUNDLE_FILES,
    assert_stats_equal,
    load_train_module,
    make_dataset,
)

tae = load_train_module()


def test_end_to_end_base_train_and_mixed_finetune_frozen_stats(tmp_path: Path) -> None:
    sim_dir = tmp_path / "sim"
    real_dir = tmp_path / "real"
    sim_stats = make_dataset(sim_dir, num_episodes=2, frames_per_ep=28, seed=10)
    real_stats = make_dataset(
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
    assert_stats_equal(base_ckpt["meta"]["stats"], sim_stats)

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
    assert_stats_equal(ft_ckpt["meta"]["stats"], base_ckpt["meta"]["stats"])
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


def test_strict_s2r_vs_legacy_default_and_joint_aliases_and_cli_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M17 + M18: legacy single-root dataset missing unit_mode & image_size_hw still trains & exports cleanly.
    legacy_dir = tmp_path / "legacy_ds"
    make_dataset(legacy_dir, num_episodes=1, frames_per_ep=10, seed=6)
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
    make_dataset(no_hw_dir, num_episodes=1, frames_per_ep=10, seed=8)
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
    make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=12)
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
    finetune_stats._validate_b601_joint_order(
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


def test_m1_single_stats_validation_and_m3_default_training_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim_dir = tmp_path / "sim"
    real_dir = tmp_path / "real"
    sim_stats = make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=16)
    make_dataset(real_dir, num_episodes=1, frames_per_ep=8, seed=17)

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

    real_validate_stats = finetune_stats._validate_stats_dict
    validate_calls = 0

    def _counting_validate_stats(*args: Any, **kwargs: Any) -> Any:
        nonlocal validate_calls
        validate_calls += 1
        return real_validate_stats(*args, **kwargs)

    monkeypatch.setattr(finetune_stats, "_validate_stats_dict", _counting_validate_stats)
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
