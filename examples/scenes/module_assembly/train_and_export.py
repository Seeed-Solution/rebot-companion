"""Train single-wrist-camera ACT-lite (MobileNetV3-Small + SpatialSoftmax 128-d INT8 + 1.41M RMLP head)
for the de-sensitized built-in `module_assembly` sandbox scene, and export BOTH:
  1. SG2002 reCamera bundle: model.rmlp + vision_encoder_cv181x_int8.cvimodel + policy.json + preprocess.json
  2. Browser Playground single-file ONNX: browser_policy.onnx (self-contained, for onnxruntime-web)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from torch.utils.data import ConcatDataset, DataLoader, Dataset

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rebot_companion.s2r import finetune as s2r_ft  # noqa: E402
from rebot_companion.s2r.finetune import (  # noqa: E402, F401
    WeightedBatchSampler,
    load_stats_from,
    parse_data_specs,
    validate_cross_root_infos,
    validate_dataset_info,
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
RMLP_MAGIC = b"RMLP\x01"
ACT_NONE = 0
ACT_GELU = 3


class EpisodeChunkDataset(Dataset):
    def __init__(
        self,
        dataset_dir: Path,
        chunk_size: int = 24,
        stats: dict[str, Any] | None = None,
        *,
        _stats_validated: bool = False,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.chunk_size = s2r_ft._parse_positive_int(chunk_size, "chunk_size")
        stats = s2r_ft.resolve_dataset_stats(self.dataset_dir, stats, _stats_validated=_stats_validated)
        self.stats = stats
        self.state_mean = np.asarray(stats["observation.state"]["mean"], dtype=np.float32)
        self.state_std = np.asarray(stats["observation.state"]["std"], dtype=np.float32)
        self.action_mean = np.asarray(stats["action"]["mean"], dtype=np.float32)
        self.action_std = np.asarray(stats["action"]["std"], dtype=np.float32)

        ep_files = sorted((self.dataset_dir / "episodes").glob("ep_*.npz"))
        if not ep_files:
            raise ValueError(f"No episode files (ep_*.npz) found in {self.dataset_dir / 'episodes'}")
        self.episodes: list[dict[str, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []
        for ep_idx, p in enumerate(ep_files):
            ep = s2r_ft.load_validated_episode_npz(
                p,
                state_mean=self.state_mean,
                state_std=self.state_std,
                action_mean=self.action_mean,
                action_std=self.action_std,
            )
            self.episodes.append(ep)
            for t in range(len(ep["states"])):
                self.index.append((ep_idx, t))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ep_idx, t = self.index[idx]
        ep = self.episodes[ep_idx]
        T = len(ep["states"])
        s = (ep["states"][t] - self.state_mean) / self.state_std

        end = min(t + self.chunk_size, T)
        a_slice = ep["actions"][t:end]
        pad_len = self.chunk_size - len(a_slice)
        if pad_len > 0:
            pad = np.repeat(ep["actions"][-1:], pad_len, axis=0)
            a_chunk = np.concatenate([a_slice, pad], axis=0)
            is_pad = np.zeros(self.chunk_size, dtype=np.float32)
            is_pad[len(a_slice) :] = 1.0
        else:
            a_chunk = a_slice
            is_pad = np.zeros(self.chunk_size, dtype=np.float32)
        a_norm = (a_chunk - self.action_mean) / self.action_std

        img = torch.from_numpy(ep["images"][t]).permute(2, 0, 1).float().div_(255.0)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return {
            "image": img,
            "state": torch.from_numpy(s),
            "action_chunk": torch.from_numpy(a_norm),
            "is_pad": torch.from_numpy(is_pad),
        }


def fake_quantize_int8(x: torch.Tensor) -> torch.Tensor:
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale
    return x + (q - x).detach()


class SpatialSoftmax(nn.Module):
    def __init__(self, height: int = 7, width: int = 7) -> None:
        super().__init__()
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        attn = F.softmax(feat.reshape(B, C, H * W), dim=-1)
        exp_x = torch.sum(attn * self.pos_x.view(1, 1, -1), dim=-1)
        exp_y = torch.sum(attn * self.pos_y.view(1, 1, -1), dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


class PolicyHeadMLP(nn.Module):
    def __init__(self, input_dim: int = 135, hidden_dim: int = 768, chunk_size: int = 24, action_dim: int = 7) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, chunk_size * action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(x.shape[0], self.chunk_size, self.action_dim)


class ModuleAssemblyACTLite(nn.Module):
    def __init__(
        self,
        state_dim: int = 7,
        action_dim: int = 7,
        chunk_size: int = 24,
        embedding_dim: int = 128,
        hidden_dim: int = 768,
        pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        weights = tvm.MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
        mb = tvm.mobilenet_v3_small(weights=weights)
        self.vision_features = mb.features
        self.spatial_conv = nn.Conv2d(576, 32, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax(height=7, width=7)
        self.vision_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.semantic_proj = nn.Sequential(
            nn.Linear(576, embedding_dim - 64),
            nn.LayerNorm(embedding_dim - 64),
            nn.Tanh(),
        )
        self.head = PolicyHeadMLP(
            input_dim=state_dim + embedding_dim,
            hidden_dim=hidden_dim,
            chunk_size=chunk_size,
            action_dim=action_dim,
        )

    def encode_vision(self, image: torch.Tensor, quantize: bool = True) -> torch.Tensor:
        fmap = self.vision_features(image)
        kp = self.spatial_softmax(self.spatial_conv(fmap))
        sem = self.semantic_proj(self.vision_pool(fmap).flatten(1))
        emb = torch.cat([kp, sem], dim=-1)
        return fake_quantize_int8(emb) if quantize else emb

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        emb = self.encode_vision(image, quantize=True)
        return self.head(torch.cat([state, emb], dim=-1))


class _VisionExportWrapper(nn.Module):
    def __init__(self, policy: ModuleAssemblyACTLite) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.policy.encode_vision(image, quantize=False)


class _BrowserExportWrapper(nn.Module):
    """Single-file browser ONNX wrapper: (image [1,3,224,224], state [1,7]) -> action_chunk [1, K*7]."""

    def __init__(self, policy: ModuleAssemblyACTLite) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        emb = self.policy.encode_vision(image, quantize=False)
        out = self.policy.head(torch.cat([state, emb], dim=-1))
        return out.reshape(state.shape[0], -1)


def _gelu_exact_np(x: np.ndarray) -> np.ndarray:
    vec_erf = np.vectorize(math.erf, otypes=[np.float64])
    x64 = x.astype(np.float64)
    return (0.5 * x64 * (1.0 + vec_erf(x64 / math.sqrt(2.0)))).astype(np.float32)


def export_head_rmlp(policy: ModuleAssemblyACTLite, out_path: Path) -> tuple[float, int]:
    modules = list(policy.head.net.children())
    layers: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    i = 0
    while i < len(modules):
        mod = modules[i]
        assert isinstance(mod, nn.Linear)
        act = ACT_NONE
        if i + 1 < len(modules) and isinstance(modules[i + 1], nn.GELU):
            act = ACT_GELU
            i += 2
        else:
            i += 1
        w = np.ascontiguousarray(mod.weight.detach().cpu().numpy(), dtype="<f4")
        b = np.ascontiguousarray(mod.bias.detach().cpu().numpy(), dtype="<f4")
        layers.append((int(mod.in_features), int(mod.out_features), act, w, b))

    chunks = [RMLP_MAGIC, struct.pack("<I", len(layers))]
    for in_d, out_d, act, w, b in layers:
        chunks.append(struct.pack("<IIB", in_d, out_d, act))
        chunks.append(w.tobytes(order="C"))
        chunks.append(b.tobytes(order="C"))
    rmlp_bytes = b"".join(chunks)
    out_path.write_bytes(rmlp_bytes)

    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((16, layers[0][0])).astype(np.float32)
    with torch.no_grad():
        ref = policy.head.cpu().eval()(torch.from_numpy(x_np)).numpy().reshape(16, -1)
    max_err = 0.0
    for k in range(16):
        h = x_np[k]
        for _, _, act, w, b in layers:
            h = (w @ h + b).astype(np.float32)
            if act == ACT_GELU:
                h = _gelu_exact_np(h)
        max_err = max(max_err, float(np.max(np.abs(h - ref[k]))))
    return max_err, len(rmlp_bytes)


def _write_staged_bundles(
    policy: ModuleAssemblyACTLite,
    dataset_dir: Path,
    bundle_dir: Path,
    *,
    chunk_size: int,
    replan_every: int,
    temporal_ensemble_k: float,
    compile_cvimodel: bool,
    info: dict[str, Any],
    stats: dict[str, dict[str, list[float]]],
    dataset_dirs: Sequence[Path] | None,
) -> dict[str, Any]:
    policy_cpu = policy.cpu().eval()

    rmlp_path = bundle_dir / "model.rmlp"
    rmlp_err, rmlp_bytes = export_head_rmlp(policy_cpu, rmlp_path)
    print(f"[export] model.rmlp: {rmlp_bytes / (1024 * 1024):.2f} MB, max_err={rmlp_err:.2e}", flush=True)

    # Vision encoder ONNX (opset 13 for TPU-MLIR)
    vis_onnx = bundle_dir / "vision_encoder.onnx"
    torch.onnx.export(
        _VisionExportWrapper(policy_cpu),
        torch.zeros((1, 3, 224, 224), dtype=torch.float32),
        str(vis_onnx),
        input_names=["image"],
        output_names=["embedding"],
        opset_version=13,
        dynamo=False,
    )

    # Single-file browser ONNX (opset 13, self-contained for onnxruntime-web)
    browser_onnx = bundle_dir / "browser_policy.onnx"
    torch.onnx.export(
        _BrowserExportWrapper(policy_cpu),
        (torch.zeros((1, 3, 224, 224), dtype=torch.float32), torch.zeros((1, 7), dtype=torch.float32)),
        str(browser_onnx),
        input_names=["observation.images.wrist", "observation.state"],
        output_names=["action_chunk"],
        opset_version=13,
        dynamo=False,
    )
    print(f"[export] browser_policy.onnx: {browser_onnx.stat().st_size / (1024 * 1024):.2f} MB", flush=True)

    preprocess = {
        "height": 224,
        "width": 224,
        "layout": "NCHW",
        "color_order": "RGB",
        "resize_method": "bilinear",
        "scale": 1.0 / 255.0,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "temporal_frames": 1,
    }
    preprocess_path = bundle_dir / "preprocess.json"
    preprocess_path.write_text(json.dumps(preprocess, indent=2) + "\n")
    preprocess_sha = hashlib.sha256(preprocess_path.read_bytes()).hexdigest()

    cvimodel_path = bundle_dir / "vision_encoder_cv181x_int8.cvimodel"
    if compile_cvimodel:
        s2r_ft.save_calibration_images(dataset_dirs or [dataset_dir], bundle_dir / "cali_images")
        work_dir = bundle_dir / "tpu_work"
        work_dir.mkdir(parents=True, exist_ok=True)
        cmd = """
set -euo pipefail
cd /work/tpu_work
model_transform.py --model_name vision_encoder --model_def /work/vision_encoder.onnx \
  --input_shapes [[1,3,224,224]] --mean 123.675,116.28,103.53 \
  --scale 0.01712475,0.01750700,0.01742919 --pixel_format rgb --mlir vision_encoder.mlir
run_calibration.py vision_encoder.mlir --dataset /work/cali_images --input_num 40 -o vision_encoder_cali_table
model_deploy.py --mlir vision_encoder.mlir --quantize INT8 --calibration_table vision_encoder_cali_table \
  --chip cv181x --model /work/vision_encoder_cv181x_int8.cvimodel
"""
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--platform",
                "linux/amd64",
                "-v",
                f"{bundle_dir.resolve()}:/work",
                "recamera-tpu-mlir:1.7",
                "bash",
                "-lc",
                cmd,
            ],
            capture_output=True,
            text=True,
        )
        (bundle_dir / "tpu_export.log").write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"TPU-MLIR export failed (exit {proc.returncode}): {proc.stderr[-1000:]}")
        encoder_sha = hashlib.sha256(cvimodel_path.read_bytes()).hexdigest()
        print(
            f"[export] vision_encoder_cv181x_int8.cvimodel: {cvimodel_path.stat().st_size / (1024 * 1024):.2f} MB",
            flush=True,
        )
    else:
        encoder_sha = hashlib.sha256(vis_onnx.read_bytes()).hexdigest()

    joint_names = list(info["joint_names"])
    action_dim = len(joint_names)
    manifest = {
        "format": "rebot-onnx-policy/v1",
        "name": "module_assembly_act_lite",
        "robot": "b601dm",
        "fps": int(info["fps"]),
        "action_dim": action_dim,
        "action_space": "joint_positions",
        "unit_mode": "rad",
        "model_file": "model.rmlp",
        "joint_names": joint_names,
        "inputs": {
            "state": {
                "name": "observation.state",
                "shape": [1, action_dim],
                "dtype": "float32",
                "joint_names": joint_names,
            }
        },
        "outputs": {
            "action": {
                "name": "action_chunk",
                "shape": [1, chunk_size * action_dim],
                "dtype": "float32",
            }
        },
        "chunking": {
            "chunk_size": chunk_size,
            "replan_every": replan_every,
            "temporal_ensemble_k": temporal_ensemble_k,
        },
        "normalization": {
            "state_mean": list(stats["observation.state"]["mean"]),
            "state_std": list(stats["observation.state"]["std"]),
            "action_mean": list(stats["action"]["mean"]),
            "action_std": list(stats["action"]["std"]),
        },
        "vision": {
            "source": "video_embedding",
            "layout": "embedding_v1",
            "embedding_dim": 128,
            "history_len": 1,
            "max_staleness_ms": 200,
            "max_window_span_ms": 500,
            "encoder_artifact_sha256": encoder_sha,
            "preprocess_config_sha256": preprocess_sha,
        },
        "description": "Original MIT module_assembly ACT-lite policy for reCamera SG2002 & Playground.",
    }
    (bundle_dir / "policy.json").write_text(json.dumps(manifest, indent=2) + "\n")
    report = {
        "rmlp_mb": round(rmlp_bytes / (1024 * 1024), 2),
        "rmlp_max_err": rmlp_err,
        "browser_onnx_mb": round(browser_onnx.stat().st_size / (1024 * 1024), 2),
        "cvimodel_mb": round(cvimodel_path.stat().st_size / (1024 * 1024), 2) if cvimodel_path.is_file() else None,
        "encoder_sha256": encoder_sha,
        "preprocess_sha256": preprocess_sha,
    }
    (bundle_dir / "export_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def export_bundles(
    policy: ModuleAssemblyACTLite,
    dataset_dir: Path,
    bundle_dir: Path,
    *,
    chunk_size: int,
    replan_every: int = 2,
    temporal_ensemble_k: float = 0.01,
    compile_cvimodel: bool = True,
    stats: dict[str, dict[str, list[float]]] | None = None,
    dataset_dirs: Sequence[Path] | None = None,
    primary_info: dict[str, Any] | None = None,
    _stats_validated: bool = False,
) -> dict[str, Any]:
    s2r_ft._validate_output_dir(bundle_dir, "--bundle-dir")
    info, resolved_stats = s2r_ft.resolve_export_stats(
        dataset_dir, stats=stats, primary_info=primary_info, _stats_validated=_stats_validated
    )
    with s2r_ft.stage_bundle_dir(bundle_dir) as stage_dir:
        return _write_staged_bundles(
            policy,
            dataset_dir,
            stage_dir,
            chunk_size=chunk_size,
            replan_every=replan_every,
            temporal_ensemble_k=temporal_ensemble_k,
            compile_cvimodel=compile_cvimodel,
            info=info,
            stats=resolved_stats,
            dataset_dirs=dataset_dirs,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path(__file__).resolve().parent / "dataset")
    parser.add_argument("--ckpt-dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints")
    parser.add_argument("--bundle-dir", type=Path, default=Path(__file__).resolve().parent / "bundle")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=24)
    parser.add_argument("--hidden-dim", type=int, default=768)
    parser.add_argument("--skip-tpu", action="store_true")
    return s2r_ft.add_finetune_args(parser)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = s2r_ft.prepare_finetune_run(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = [EpisodeChunkDataset(r, args.chunk_size, cfg.stats, _stats_validated=True) for r in cfg.dataset_dirs]
    pin_memory = device.type == "cuda"
    if len(datasets) == 1:
        ds = datasets[0]
        gen = torch.Generator().manual_seed(cfg.seed) if cfg.seed is not None else None
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=pin_memory,
            generator=gen,
        )
        print(f"Training module_assembly ACT-lite on {device}: {len(ds.episodes)} eps, {len(ds)} frames", flush=True)
    else:
        sampler = WeightedBatchSampler([len(d) for d in datasets], cfg.weights, args.batch_size, seed=cfg.seed)
        loader = DataLoader(
            ConcatDataset(datasets), batch_sampler=sampler, num_workers=cfg.num_workers, pin_memory=pin_memory
        )
        parts = ", ".join(
            f"{r.name}({len(d.episodes)} eps/{len(d)} frames, w={w:g})" for (r, w), d in zip(cfg.data_specs, datasets)
        )
        print(f"Training module_assembly ACT-lite on {device} [mixed]: {parts}", flush=True)

    model = ModuleAssemblyACTLite(
        chunk_size=args.chunk_size, hidden_dim=args.hidden_dim, pretrained_backbone=cfg.pretrained_backbone
    ).to(device)
    if cfg.resume_ckpt is not None:
        model.load_state_dict(cfg.resume_ckpt["model_state"], strict=True)
        s2r_ft._validate_model_finite(model, f"Loaded resume checkpoint {cfg.resume_path}")
    backbone_p, other_p = [], []
    for n, p in model.named_parameters():
        (backbone_p if n.startswith("vision_features.") else other_p).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": backbone_p, "lr": 1e-4 * cfg.lr_scale}, {"params": other_p, "lr": 3e-4 * cfg.lr_scale}],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=6e-6 * cfg.lr_scale)
    use_bf16 = device.type == "cuda"

    t0 = time.perf_counter()
    final_l1 = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        nb = 0
        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            st = batch["state"].to(device, non_blocking=True)
            tgt = batch["action_chunk"].to(device, non_blocking=True)
            is_pad = batch["is_pad"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = model(img, st)
                mask = (1.0 - is_pad).unsqueeze(-1)
                loss = (F.l1_loss(pred, tgt, reduction="none") * mask).sum() / (mask.sum() * tgt.shape[-1] + 1e-6)
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise ValueError(f"Non-finite training loss ({loss_val!r}) encountered at epoch {ep}, batch {nb + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot += loss_val
            nb += 1
        scheduler.step()
        final_l1 = tot / max(1, nb)
        if ep == 1 or ep % 25 == 0 or ep == args.epochs:
            elapsed = time.perf_counter() - t0
            print(
                f"[module_assembly_lite] epoch {ep:03d}/{args.epochs}  l1={final_l1:.4f}  elapsed={elapsed:.1f}s",
                flush=True,
            )

    meta = s2r_ft.build_checkpoint_meta(
        arch="module_assembly_act_lite",
        chunk_size=args.chunk_size,
        hidden_dim=args.hidden_dim,
        run_cfg=cfg,
        final_l1=final_l1,
        train_time_s=time.perf_counter() - t0,
    )
    s2r_ft.save_checkpoint_atomic(model, meta, cfg.ckpt_path, final_l1=final_l1)
    report = export_bundles(
        model,
        cfg.primary_root,
        args.bundle_dir,
        chunk_size=args.chunk_size,
        compile_cvimodel=not args.skip_tpu,
        stats=cfg.stats,
        dataset_dirs=cfg.dataset_dirs,
        primary_info=cfg.primary_info,
        _stats_validated=True,
    )
    print("Export report:", json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
