"""Output collision, atomic staging rollback, and numeric finiteness safety tests."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from rebot_companion.s2r import finetune  # noqa: E402
from tests._s2r_finetune_helpers import (  # noqa: E402
    DEFAULT_JOINT_NAMES,
    load_train_module,
    make_dataset,
)

tae = load_train_module()


def test_output_collisions_symlinks_hardlinks_and_non_dir_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim_dir = tmp_path / "sim"
    make_dataset(sim_dir, num_episodes=1, frames_per_ep=12, seed=1)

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
    make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=3)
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


def test_b1_ckpt_and_dataset_collisions_and_type_mismatch_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim_dir = tmp_path / "sim"
    make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=1)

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
    make_dataset(ds_inside_bundle, num_episodes=1, frames_per_ep=8, seed=2)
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
        finetune._commit_staged_dir(stage_dir, bundle_dir)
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
        finetune._commit_staged_dir(stage_dir2, bundle_dir2)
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
        finetune._commit_staged_dir(stage_dir, bundle_dir)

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
    finetune._commit_staged_dir(stage_empty, empty_bundle)
    assert replace_calls == [(stage_empty, empty_bundle)]
    assert (empty_bundle / "policy.json").read_text() == '{"atomic": true}\n'
    assert not stage_empty.exists()


def test_m12_post_normalization_overflow_and_nonfinite_loss_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_dir = tmp_path / "tiny_std_ds"
    make_dataset(ds_dir, num_episodes=1, frames_per_ep=6, seed=13)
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
    make_dataset(ok_dir, num_episodes=1, frames_per_ep=6, seed=14)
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
    sim_stats = make_dataset(sim_dir, num_episodes=1, frames_per_ep=8, seed=15)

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
