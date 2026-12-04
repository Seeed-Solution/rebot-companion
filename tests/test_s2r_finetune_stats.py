"""Statistics loading, metadata validation, and fail-closed schema tests for S2R fine-tuning."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from rebot_companion.s2r import finetune, finetune_stats  # noqa: E402
from tests._s2r_finetune_helpers import (  # noqa: E402
    DEFAULT_JOINT_NAMES,
    assert_stats_equal,
    load_train_module,
    make_dataset,
)

tae = load_train_module()


def test_stats_from_variants_and_legacy_checkpoint(tmp_path: Path) -> None:
    sim_dir = tmp_path / "sim"
    real_dir = tmp_path / "real"
    sim_stats = make_dataset(sim_dir, num_episodes=1, frames_per_ep=16, seed=1)
    make_dataset(real_dir, num_episodes=1, frames_per_ep=16, seed=2, state_shift=0.9)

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
        assert_stats_equal(loaded, sim_stats)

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
    make_dataset(sim_dir, num_episodes=1, frames_per_ep=12, seed=1)
    make_dataset(real_dir, num_episodes=1, frames_per_ep=12, seed=2)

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
    make_dataset(bad_fps_dir, num_episodes=1, frames_per_ep=12, fps=30)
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
    make_dataset(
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
    make_dataset(bad_unit_dir, num_episodes=1, frames_per_ep=12, unit_mode="deg")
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
    make_dataset(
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
    make_dataset(bad_hw_dir, num_episodes=1, frames_per_ep=4, image_size_hw=[128, 128])
    with pytest.raises(ValueError, match="image_size_hw"):
        tae.validate_dataset_info(bad_hw_dir)

    nan_dir = tmp_path / "nan_ep"
    make_dataset(nan_dir, num_episodes=1, frames_per_ep=4)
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


def test_dataset_dtype_and_stats_float32_and_sibling_meta_checks(tmp_path: Path) -> None:
    # M3: non-float dtypes (complex, bool, int, string) and float64->float32 overflow rejected.
    base_dir = tmp_path / "base_ep"
    make_dataset(base_dir, num_episodes=1, frames_per_ep=4, seed=9)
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
        finetune_stats._validate_stats_dict(bad_std_stats)

    bad_mean_stats = {
        "observation.state": {"mean": [1e100] + [0.0] * 6, "std": [1.0] * 7},
        "action": {"mean": [0.0] * 7, "std": [1.0] * 7},
    }
    with pytest.raises(ValueError, match="float32"):
        finetune_stats._validate_stats_dict(bad_mean_stats)

    # M13: direct meta/stats.json path from an incompatible fps dataset rejected.
    fps30_dir = tmp_path / "fps30_ds"
    make_dataset(fps30_dir, num_episodes=1, frames_per_ep=4, fps=30)
    with pytest.raises(ValueError, match="fps"):
        tae.load_stats_from(
            fps30_dir / "meta" / "stats.json",
            expected_dim=7,
            expected_joint_names=DEFAULT_JOINT_NAMES,
            expected_fps=20,
        )


def test_resume_checkpoint_required_meta_and_finite_weights(tmp_path: Path) -> None:
    sim_dir = tmp_path / "sim"
    make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=4)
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
        finetune._load_and_validate_resume_checkpoint(
            no_chunk, chunk_size=8, hidden_dim=32, primary_info=primary_info
        )

    # M14: missing hidden_dim rejected.
    no_hidden = tmp_path / "no_hidden.pt"
    meta_no_hidden = dict(valid_meta)
    meta_no_hidden.pop("hidden_dim")
    torch.save({"model_state": model.state_dict(), "meta": meta_no_hidden}, no_hidden)
    with pytest.raises(ValueError, match="hidden_dim"):
        finetune._load_and_validate_resume_checkpoint(
            no_hidden, chunk_size=8, hidden_dim=32, primary_info=primary_info
        )

    # M15: NaN weight in model_state rejected.
    nan_state = {k: v.clone() for k, v in model.state_dict().items()}
    first_float_key = next(k for k, v in nan_state.items() if v.is_floating_point())
    nan_state[first_float_key].view(-1)[0] = float("nan")
    nan_ckpt = tmp_path / "nan_weights.pt"
    torch.save({"model_state": nan_state, "meta": valid_meta}, nan_ckpt)
    with pytest.raises(ValueError, match="non-finite"):
        finetune._load_and_validate_resume_checkpoint(
            nan_ckpt, chunk_size=8, hidden_dim=32, primary_info=primary_info
        )
