"""Mixed-data weighted fine-tuning, safety guards, and atomic export staging for S2R policies."""

from __future__ import annotations

import argparse
import copy
import errno
import fcntl
import math
import os
import shutil
import uuid
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import finetune_stats as _fs
from .finetune_stats import (
    _B601_ARM_JOINT_ALIASES,
    EXPECTED_IMAGE_HW,
    EXPECTED_STATE_DIM,
    _check_optional_meta_compatibility,
    _parse_float_vector,
    _parse_joint_names,
    _parse_non_negative_int,
    _parse_positive_int,
    _validate_b601_joint_order,
    _validate_canonical_stats,
    _validate_stats_dict,
    load_stats_from,
    load_validated_episode_npz,
    parse_data_specs,
    resolve_dataset_stats,
    resolve_export_stats,
    validate_cross_root_infos,
    validate_dataset_info,
)

try:
    from torch.utils.data import Sampler as _SamplerBase
except ImportError:  # pragma: no cover - allow importing without torch installed
    _SamplerBase = object  # type: ignore[assignment,misc]

BUNDLE_OUTPUT_FILES = (
    "model.rmlp",
    "vision_encoder.onnx",
    "browser_policy.onnx",
    "preprocess.json",
    "policy.json",
    "export_report.json",
    "vision_encoder_cv181x_int8.cvimodel",
    "tpu_export.log",
)
BUNDLE_OUTPUT_SUBDIRS = ("cali_images", "tpu_work")

__all__ = [
    "BUNDLE_OUTPUT_FILES",
    "BUNDLE_OUTPUT_SUBDIRS",
    "EXPECTED_IMAGE_HW",
    "EXPECTED_STATE_DIM",
    "FinetuneRunConfig",
    "WeightedBatchSampler",
    "_B601_ARM_JOINT_ALIASES",
    "_check_optional_meta_compatibility",
    "_check_output_collisions",
    "_commit_staged_dir",
    "_is_same_or_within",
    "_load_and_validate_resume_checkpoint",
    "_parse_float_vector",
    "_parse_joint_names",
    "_parse_non_negative_int",
    "_parse_positive_int",
    "_paths_same_file",
    "_validate_b601_joint_order",
    "_validate_canonical_stats",
    "_validate_model_finite",
    "_validate_output_dir",
    "_validate_stats_dict",
    "add_finetune_args",
    "build_checkpoint_meta",
    "load_stats_from",
    "load_validated_episode_npz",
    "parse_data_specs",
    "prepare_finetune_run",
    "resolve_dataset_stats",
    "resolve_export_stats",
    "save_calibration_images",
    "save_checkpoint_atomic",
    "stage_bundle_dir",
    "validate_cross_root_infos",
    "validate_dataset_info",
]


@dataclass(frozen=True)
class FinetuneRunConfig:
    """Validated configuration and loaded state for a single training / fine-tuning run."""

    data_specs: list[tuple[Path, float]]
    dataset_dirs: list[Path]
    weights: list[float]
    primary_root: Path
    ckpt_path: Path
    stats_source: Path
    primary_info: dict[str, Any]
    resume_ckpt: dict[str, Any] | None
    stats: dict[str, dict[str, list[float]]]
    pretrained_backbone: bool
    lr_scale: float
    num_workers: int
    seed: int | None
    resume_path: Path | None


def _load_and_validate_resume_checkpoint(
    resume_path: Path, *, chunk_size: int, hidden_dim: int, primary_info: dict[str, Any]
) -> dict[str, Any]:
    import torch

    if not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
    ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model_state"), dict):
        raise ValueError(f"Resume checkpoint {resume_path} must be a dict containing 'model_state'")

    model_state = ckpt["model_state"]
    if not model_state:
        raise ValueError(f"Resume checkpoint {resume_path} has an empty 'model_state'")
    for key, tensor in model_state.items():
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"Resume checkpoint {resume_path} model_state[{key!r}] must be a Tensor, got {type(tensor).__name__}"
            )
        if tensor.is_complex():
            raise ValueError(
                f"Resume checkpoint {resume_path} model_state[{key!r}] must not be complex ({tensor.dtype})"
            )
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"Resume checkpoint {resume_path} model_state[{key!r}] contains non-finite values")

    meta = ckpt.get("meta")
    if not isinstance(meta, dict):
        raise ValueError(f"Resume checkpoint {resume_path} must contain a 'meta' dictionary")

    for field, flag, expected in (
        ("chunk_size", "--chunk-size", chunk_size),
        ("hidden_dim", "--hidden-dim", hidden_dim),
    ):
        if meta.get(field) is None:
            raise ValueError(f"Resume checkpoint {resume_path} meta is missing required {field!r}")
        got = _parse_positive_int(meta[field], f"{resume_path} meta.{field}")
        if got != int(expected):
            raise ValueError(f"Resume checkpoint {resume_path} {field} ({got}) does not match {flag} ({expected})")

    if meta.get("stats") is not None:
        meta["stats"] = _fs._validate_stats_dict(
            meta["stats"], expected_dim=len(primary_info["joint_names"]), source_label=f"{resume_path} meta.stats"
        )
    _check_optional_meta_compatibility(
        source_label=str(resume_path),
        unit_mode=meta.get("unit_mode"),
        joint_names=meta.get("joint_names"),
        fps=meta.get("fps"),
        expected_joint_names=primary_info["joint_names"],
        expected_fps=primary_info["fps"],
    )
    missing_legacy = [k for k in ("joint_names", "fps", "unit_mode") if meta.get(k) is None]
    if missing_legacy:
        warnings.warn(
            f"Resume checkpoint {resume_path} is missing legacy metadata fields {missing_legacy}; "
            "proceeding after chunk_size/hidden_dim validation.",
            UserWarning,
            stacklevel=2,
        )
    return ckpt


def _validate_output_dir(path: Path, label: str) -> None:
    if (path.exists() or path.is_symlink()) and not path.is_dir():
        raise ValueError(f"{label} exists and is not a directory: {path}")
    for parent in path.parents:
        if parent.exists() or parent.is_symlink():
            if not parent.is_dir():
                raise ValueError(f"{label} parent path exists and is not a directory: {parent}")
            break


def _paths_same_file(a: Path, b: Path) -> bool:
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        return False
    return False


def _is_same_or_within(candidate: Path, directory: Path) -> bool:
    return candidate == directory or directory in candidate.parents


def _paths_overlap(path_a: Path, res_a: Path, path_b: Path, res_b: Path) -> bool:
    return (
        res_a == res_b
        or _is_same_or_within(res_a, res_b)
        or _is_same_or_within(res_b, res_a)
        or _paths_same_file(path_a, path_b)
    )


def _check_output_collisions(
    *,
    resume_path: Path | None,
    stats_source: Path,
    ckpt_path: Path,
    bundle_dir: Path,
    dataset_dirs: Sequence[Path] = (),
) -> None:
    if ckpt_path.exists() and ckpt_path.is_dir():
        raise ValueError(f"Output checkpoint path exists and is a directory: {ckpt_path}")

    resolved_ckpt, resolved_ckpt_dir = ckpt_path.resolve(), ckpt_path.parent.resolve()
    resolved_bundle = bundle_dir.resolve()
    bundle_targets = [bundle_dir / name for name in (*BUNDLE_OUTPUT_FILES, *BUNDLE_OUTPUT_SUBDIRS)]

    if _is_same_or_within(resolved_bundle, resolved_ckpt) or _paths_same_file(bundle_dir, ckpt_path):
        raise ValueError(
            f"Output bundle directory {bundle_dir} collides with output checkpoint {ckpt_path}; "
            "pass separate --ckpt-dir and --bundle-dir"
        )
    for target in bundle_targets:
        cands = [resolved_bundle / target.name]
        if target.exists() or target.is_symlink():
            cands.append(target.resolve())
        for cand in cands:
            if (
                _is_same_or_within(resolved_ckpt, cand)
                or _is_same_or_within(resolved_ckpt_dir, cand)
                or _paths_same_file(ckpt_path, target)
                or _paths_same_file(ckpt_path.parent, target)
            ):
                raise ValueError(
                    f"Output checkpoint {ckpt_path} collides with bundle output target {target}; "
                    "pass separate --ckpt-dir and --bundle-dir"
                )

    protected: list[tuple[str, Path, Path]] = []
    if resume_path is not None:
        protected.append(("--resume", resume_path, resume_path))
    protected.append(("stats source", stats_source, stats_source))
    if stats_source.is_dir():
        for cand in (stats_source / "meta" / "stats.json", stats_source / "policy.json", stats_source / "stats.json"):
            if cand.is_file():
                protected.append(("stats source", stats_source, cand))
                break
    for ds_dir in dataset_dirs:
        protected.append(("input dataset", ds_dir, ds_dir))
        for ds_meta in (ds_dir / "meta" / "info.json", ds_dir / "meta" / "stats.json"):
            if ds_meta.exists() or ds_meta.is_symlink():
                protected.append(("input dataset", ds_dir, ds_meta))

    for label, display_src, prot_path in protected:
        resolved_prot = prot_path.resolve()
        if _paths_overlap(ckpt_path, resolved_ckpt, prot_path, resolved_prot):
            raise ValueError(
                f"Output checkpoint {ckpt_path} collides with {label} {display_src}; pass a separate --ckpt-dir"
            )
        if _paths_overlap(bundle_dir, resolved_bundle, prot_path, resolved_prot) or _is_same_or_within(
            prot_path.parent.resolve(), resolved_bundle
        ):
            raise ValueError(
                f"Output bundle directory {bundle_dir} would overwrite {label} {display_src} "
                f"(collides with {label}); pass a separate --bundle-dir"
            )
        for target in bundle_targets:
            if (target.exists() or target.is_symlink()) and _paths_overlap(
                target, target.resolve(), prot_path, resolved_prot
            ):
                raise ValueError(
                    f"Output bundle target {target} would overwrite {label} {display_src} "
                    f"(collides with {label}); pass a separate --bundle-dir"
                )


def _validate_model_finite(model: Any, context: str) -> None:
    import torch

    for name, param in model.named_parameters():
        if param.is_floating_point() and not bool(torch.isfinite(param).all()):
            raise ValueError(f"{context}: parameter {name!r} contains non-finite values ({param.dtype})")
    for name, buf in model.named_buffers():
        if buf.is_floating_point() and not bool(torch.isfinite(buf).all()):
            raise ValueError(f"{context}: buffer {name!r} contains non-finite values ({buf.dtype})")


def _commit_staged_dir(stage_dir: Path, bundle_dir: Path) -> None:
    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = bundle_dir.parent / f".{bundle_dir.name}.export.lock"
    with lock_path.open("a+") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if (bundle_dir.exists() or bundle_dir.is_symlink()) and not bundle_dir.is_dir():
                raise ValueError(f"--bundle-dir exists and is not a directory: {bundle_dir}")

            if not bundle_dir.exists() and not bundle_dir.is_symlink():
                os.replace(stage_dir, bundle_dir)
                return

            if not bundle_dir.is_symlink() and bundle_dir.is_dir() and not any(bundle_dir.iterdir()):
                try:
                    os.replace(stage_dir, bundle_dir)
                    return
                except OSError as exc:
                    if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                        raise

            tail = {"policy.json", "export_report.json"}
            entries = sorted(stage_dir.iterdir(), key=lambda p: (p.name in tail, p.name))

            for src_entry in entries:
                dst_entry = bundle_dir / src_entry.name
                if not (dst_entry.exists() or dst_entry.is_symlink()):
                    continue
                if src_entry.is_dir() and not src_entry.is_symlink():
                    if dst_entry.is_symlink() or not dst_entry.is_dir():
                        raise ValueError(
                            f"Cannot publish staged directory {src_entry.name!r} to {dst_entry}: "
                            "existing target is not a directory"
                        )
                elif dst_entry.is_dir():
                    raise ValueError(
                        f"Cannot publish staged file {src_entry.name!r} to {dst_entry}: existing target is a directory"
                    )

            backup_dir = bundle_dir.parent / f".{bundle_dir.name}.bundle-bak-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            backup_dir.mkdir(parents=False, exist_ok=False)
            backed_up: list[str] = []
            moved_in: list[str] = []
            try:
                for src_entry in entries:
                    dst_entry = bundle_dir / src_entry.name
                    if dst_entry.exists() or dst_entry.is_symlink():
                        os.replace(dst_entry, backup_dir / src_entry.name)
                        backed_up.append(src_entry.name)
                for src_entry in entries:
                    os.replace(src_entry, bundle_dir / src_entry.name)
                    moved_in.append(src_entry.name)
            except BaseException:
                for name in reversed(moved_in):
                    dst_entry = bundle_dir / name
                    try:
                        if dst_entry.is_symlink() or dst_entry.is_file():
                            dst_entry.unlink()
                        elif dst_entry.is_dir():
                            shutil.rmtree(dst_entry)
                    except OSError:
                        pass
                restore_ok = True
                for name in reversed(backed_up):
                    bak_entry = backup_dir / name
                    if bak_entry.exists() or bak_entry.is_symlink():
                        try:
                            os.replace(bak_entry, bundle_dir / name)
                        except OSError:
                            restore_ok = False
                if restore_ok:
                    shutil.rmtree(backup_dir, ignore_errors=True)
                raise

            shutil.rmtree(backup_dir, ignore_errors=True)
            shutil.rmtree(stage_dir, ignore_errors=True)
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


@contextmanager
def stage_bundle_dir(bundle_dir: Path) -> Iterator[Path]:
    """Create a sibling staging directory and atomically commit it to ``bundle_dir`` on success."""
    _validate_output_dir(bundle_dir, "--bundle-dir")
    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = bundle_dir.parent / f".{bundle_dir.name}.bundle-tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    try:
        yield stage_dir
        _commit_staged_dir(stage_dir, bundle_dir)
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def save_calibration_images(roots: Sequence[Path], cali_dir: Path, *, max_images: int = 40) -> int:
    """Save up to ``max_images`` RGB calibration frames (round-robin across multi-root datasets)."""
    from PIL import Image

    cali_dir.mkdir(parents=True, exist_ok=True)
    per_root_frames: list[list[np.ndarray]] = []
    for root in roots:
        frames: list[np.ndarray] = []
        ep_files = sorted((root / "episodes").glob("ep_*.npz"))
        for ep_p in ep_files[:: max(1, len(ep_files) // 20)]:
            with np.load(ep_p) as d:
                imgs = d["images"]
            for fidx in (0, len(imgs) // 3, (2 * len(imgs)) // 3):
                frames.append(imgs[fidx])
                if len(frames) >= max_images:
                    break
            if len(frames) >= max_images:
                break
        per_root_frames.append(frames)
    saved = 0
    idx = 0
    while saved < max_images and any(idx < len(f) for f in per_root_frames):
        for frames in per_root_frames:
            if idx < len(frames) and saved < max_images:
                Image.fromarray(frames[idx]).save(cali_dir / f"cali_{saved:03d}.png")
                saved += 1
        idx += 1
    return saved


def save_checkpoint_atomic(model: Any, meta: dict[str, Any], ckpt_path: Path, *, final_l1: float) -> None:
    """Validate finite loss and model parameters, then write checkpoint atomically via sibling temp file."""
    import torch

    if not math.isfinite(final_l1):
        raise ValueError(f"Non-finite final_l1 ({final_l1!r}) before saving checkpoint")
    _validate_model_finite(model, "Trained model before saving checkpoint")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_tmp = ckpt_path.parent / f".{ckpt_path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        torch.save({"model_state": model.state_dict(), "meta": meta}, ckpt_tmp)
        os.replace(ckpt_tmp, ckpt_path)
    except BaseException:
        ckpt_tmp.unlink(missing_ok=True)
        raise


class WeightedBatchSampler(_SamplerBase):
    """Per-batch weighted sampler across concatenated datasets with cyclic small-dataset wrap."""

    def __init__(
        self,
        lengths: Sequence[int],
        weights: Sequence[float],
        batch_size: int,
        num_batches: int | None = None,
        seed: int | None = None,
    ) -> None:
        if not lengths:
            raise ValueError("WeightedBatchSampler requires at least one dataset")
        if len(lengths) != len(weights):
            raise ValueError(f"lengths ({len(lengths)}) and weights ({len(weights)}) must have the same length")
        self.lengths = [_parse_positive_int(n, f"lengths[{i}]") for i, n in enumerate(lengths)]
        raw_w: list[float] = []
        for i, w in enumerate(weights):
            if isinstance(w, bool) or not isinstance(w, (int, float, np.number)):
                raise ValueError(f"weights[{i}] must be a positive finite float, got {w!r}")
            fw = float(w)
            if not math.isfinite(fw) or fw <= 0.0:
                raise ValueError(f"weights[{i}] must be finite and > 0, got {w!r}")
            raw_w.append(fw)
        self.batch_size = _parse_positive_int(batch_size, "batch_size")
        self.num_batches = (
            max(1, math.ceil(sum(self.lengths) / self.batch_size))
            if num_batches is None
            else _parse_positive_int(num_batches, "num_batches")
        )

        w_arr = np.asarray(raw_w, dtype=np.float64)
        w_arr = w_arr / w_arr.max()
        self.probs = w_arr / w_arr.sum()
        self.offsets = [sum(self.lengths[:i]) for i in range(len(self.lengths))]
        self._rng = np.random.default_rng(seed)
        self._streams: list[np.ndarray] = [self._rng.permutation(n) for n in self.lengths]
        self._cursors: list[int] = [0] * len(self.lengths)

    def __len__(self) -> int:
        return self.num_batches

    def _draw_local(self, ds_idx: int, count: int) -> np.ndarray:
        if count <= 0:
            return np.empty(0, dtype=np.int64)
        length = self.lengths[ds_idx]
        out = np.empty(count, dtype=np.int64)
        filled = 0
        while filled < count:
            pos = self._cursors[ds_idx]
            if pos >= length:
                self._streams[ds_idx] = self._rng.permutation(length)
                pos = 0
            take = min(length - pos, count - filled)
            out[filled : filled + take] = self._streams[ds_idx][pos : pos + take]
            self._cursors[ds_idx] = pos + take
            filled += take
        return out

    def _batch_counts(self) -> np.ndarray:
        raw = self.batch_size * self.probs
        counts = np.floor(raw).astype(np.int64)
        rem = int(self.batch_size - int(counts.sum()))
        if rem > 0:
            frac = np.clip(raw - counts, 0.0, None)
            nz_idx = np.flatnonzero(frac > 0.0)
            if len(nz_idx) > 0:
                nz_frac = frac[nz_idx]
                cdf = np.cumsum(nz_frac * (rem / float(nz_frac.sum())))
                cdf[-1] = float(rem)
                u = float(self._rng.random())
                targets = np.minimum(np.arange(rem, dtype=np.float64) + u, np.nextafter(float(rem), 0.0))
                chosen_pos = np.minimum(np.searchsorted(cdf, targets, side="right"), len(nz_idx) - 1)
                counts[nz_idx] += np.bincount(chosen_pos, minlength=len(nz_idx))
            else:
                for idx in self._rng.choice(len(self.lengths), size=rem, replace=True, p=self.probs):
                    counts[int(idx)] += 1
        assert int(counts.sum()) == self.batch_size and bool(np.all(counts >= 0))
        return counts

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self.num_batches):
            counts = self._batch_counts()
            parts = [self._draw_local(m, int(c)) + self.offsets[m] for m, c in enumerate(counts) if int(c) > 0]
            batch = np.concatenate(parts, axis=0)
            self._rng.shuffle(batch)
            yield batch.tolist()


def add_finetune_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach mixed-data fine-tuning CLI arguments to an ``ArgumentParser``."""
    parser.add_argument(
        "--data",
        action="append",
        default=None,
        help="Repeatable and/or comma-separated <path>[:<weight>] specs (e.g. sim:0.7,real:0.3)",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Base checkpoint (.pt) to resume/fine-tune from")
    parser.add_argument(
        "--stats-from",
        type=Path,
        default=None,
        help="Normalization stats source (.pt, policy.json, stats.json, or directory); defaults to --resume when set",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    return parser


def prepare_finetune_run(
    args: argparse.Namespace, *, ckpt_name: str = "module_assembly_act_lite.pt"
) -> FinetuneRunConfig:
    """Validate CLI args, output paths, dataset metadata, resume checkpoint, and frozen stats."""
    for raw_val, flag in (
        (args.epochs, "--epochs"),
        (args.batch_size, "--batch-size"),
        (args.chunk_size, "--chunk-size"),
        (args.hidden_dim, "--hidden-dim"),
    ):
        _parse_positive_int(raw_val, flag)
    _parse_non_negative_int(args.num_workers, "--num-workers")
    if not math.isfinite(args.lr_scale) or args.lr_scale <= 0.0:
        raise ValueError(f"--lr-scale must be finite and > 0, got {args.lr_scale!r}")

    data_specs = parse_data_specs(args.data) if args.data else [(args.dataset_dir, 1.0)]
    dataset_dirs, weights = [p for p, _ in data_specs], [w for _, w in data_specs]
    primary_root = dataset_dirs[0]

    _validate_output_dir(args.ckpt_dir, "--ckpt-dir")
    _validate_output_dir(args.bundle_dir, "--bundle-dir")

    ckpt_path = args.ckpt_dir / ckpt_name
    stats_source = (
        args.stats_from
        if args.stats_from is not None
        else (args.resume if args.resume is not None else primary_root / "meta" / "stats.json")
    )
    _check_output_collisions(
        resume_path=args.resume,
        stats_source=stats_source,
        ckpt_path=ckpt_path,
        bundle_dir=args.bundle_dir,
        dataset_dirs=dataset_dirs,
    )

    strict_s2r = bool(args.data) or (args.resume is not None) or (args.stats_from is not None)
    primary_info = validate_cross_root_infos(
        dataset_dirs,
        expected_dim=EXPECTED_STATE_DIM,
        check_b601_joint_order=strict_s2r,
        strict_s2r=strict_s2r,
    )[0]

    resume_ckpt = (
        _load_and_validate_resume_checkpoint(
            args.resume,
            chunk_size=args.chunk_size,
            hidden_dim=args.hidden_dim,
            primary_info=primary_info,
        )
        if args.resume is not None
        else None
    )

    if resume_ckpt is not None and (
        stats_source.resolve() == args.resume.resolve() or _paths_same_file(stats_source, args.resume)
    ):
        resume_stats = resume_ckpt["meta"].get("stats")
        if resume_stats is None:
            raise ValueError(f"{args.resume} meta is missing required 'stats' dictionary")
        stats = copy.deepcopy(resume_stats)
    else:
        stats = load_stats_from(
            stats_source,
            expected_dim=len(primary_info["joint_names"]),
            expected_joint_names=primary_info["joint_names"],
            expected_fps=primary_info["fps"],
        )

    if args.seed is not None:
        import torch

        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    return FinetuneRunConfig(
        data_specs=data_specs,
        dataset_dirs=dataset_dirs,
        weights=weights,
        primary_root=primary_root,
        ckpt_path=ckpt_path,
        stats_source=stats_source,
        primary_info=primary_info,
        resume_ckpt=resume_ckpt,
        stats=stats,
        pretrained_backbone=(args.resume is None) and (not args.no_pretrained),
        lr_scale=float(args.lr_scale),
        num_workers=int(args.num_workers),
        seed=args.seed,
        resume_path=args.resume,
    )


def build_checkpoint_meta(
    *, arch: str, chunk_size: int, hidden_dim: int, run_cfg: FinetuneRunConfig, final_l1: float, train_time_s: float
) -> dict[str, Any]:
    """Build canonical checkpoint metadata dict matching policy export stats and provenance."""
    return {
        "arch": arch,
        "chunk_size": chunk_size,
        "hidden_dim": hidden_dim,
        "stats": copy.deepcopy(run_cfg.stats),
        "joint_names": list(run_cfg.primary_info["joint_names"]),
        "fps": int(run_cfg.primary_info["fps"]),
        "unit_mode": str(run_cfg.primary_info["unit_mode"]),
        "data_sources": [{"path": str(p), "weight": float(w)} for p, w in run_cfg.data_specs],
        "resumed_from": str(run_cfg.resume_path) if run_cfg.resume_path is not None else None,
        "stats_source": str(run_cfg.stats_source),
        "final_l1": round(final_l1, 5),
        "train_time_s": round(train_time_s, 1),
    }
