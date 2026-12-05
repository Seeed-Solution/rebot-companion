English | [中文](./sim_to_real.zh-CN.md)

# Sim-to-Real Policy Loop

Workflow for learned visuomotor policies (ACT-lite and LeRobot ACT): train in simulation, deploy to hardware, record real episodes, fine-tune on mixed data, and redeploy.

See also [lerobot_dataset.md](./lerobot_dataset.md) (LeRobot v3.0 layout) and [real2sim_quickstart.md](./real2sim_quickstart.md) (scene modeling and calibration).

## 1. Loop Overview and Status

| Stage | Tool / Path | Status |
|---|---|---|
| Sim training | `collect_demos.py` -> `train_and_export.py` -> ACT-lite bundle (`model.rmlp`, `vision_encoder_cv181x_int8.cvimodel`, `policy.json`, `preprocess.json`, `browser_policy.onnx`) | **Available** |
| Real recording | `rebot-record` -> LeRobot v3.0 dataset (30 fps, `observation.images.recamera`) | **Available** |
| Step 1: Format bridge | `rebot-s2r convert` (`.npz` <-> LeRobot v3.0) | **Available** |
| Step 2: Mixed-data fine-tuning | `train_and_export.py --resume ... --data sim:0.7,real:0.3 --stats-from ...` | **Available** |
| Step 3: Intervention recording | Leader-arm takeover and flagged segment recording in `rebot-policy` (real-arm DAgger) | **Not yet available** |
| Step 4: Real-arm eval harness | `rebot-s2r eval-real` (fixed placements and sim-equivalent success scoring) | **Available (mock-tested; real-arm run pending)** |
| Step 5: Camera parity check | `rebot-real2sim camera-parity` calibration render vs real frame comparison, model-input path diff, and host-side latency stats | **Partly available (offline comparison; latency measurement needs a device run)** |

## 2. Commands for Available Steps

### 2.1 Collect Demos and Train Base ACT-Lite in Sim

`collect_demos.py` writes 20 fps, `224x224` RGB episodes in radians (`episodes/ep_XXXX.npz`) together with `meta/info.json` and `meta/stats.json`. It requires a Python environment with both `mujoco` and `rebot_sim` installed (for example, `uv sync --extra real2sim` with `rebot-sim` installed in the same venv, or running with the `rebot-sim` venv Python):

```bash
MUJOCO_GL=egl <sim_venv_python> examples/scenes/module_assembly/collect_demos.py \
  --episodes 200 --out-dir <sim_npz_dir>
```

Train the base ACT-lite policy and export the deployment bundle (omit `--skip-tpu` on hosts with the TPU-MLIR Docker image to also compile `vision_encoder_cv181x_int8.cvimodel`):

```bash
uv run --with torch --with torchvision --with pillow --with onnx --python 3.12 \
  python examples/scenes/module_assembly/train_and_export.py \
  --dataset-dir <sim_npz_dir> \
  --ckpt-dir <base_ckpt_dir> \
  --bundle-dir <base_bundle_dir> \
  --skip-tpu
```

### 2.2 Record Real Episodes (`rebot-record`)

`rebot-record` is a lease-free observer that reads `armd` observations and the reCamera H.264 stream and writes a LeRobot v3.0 dataset (default 30 fps, `observation.images.recamera`):

```bash
uv run --extra record rebot-record \
  --armd 192.168.42.1 \
  --camera 192.168.42.1 \
  --repo-id user/real_task \
  --root <real_lerobot_dir> \
  --task "pick and place module" \
  --fps 30 \
  --episodes 20
```

### 2.3 Convert Between LeRobot v3.0 and Sim `.npz` (`rebot-s2r convert`)

Real LeRobot v3.0 -> sim `.npz` (for ACT-lite mixed-data fine-tuning):

```bash
uv run --extra record rebot-s2r convert \
  <real_lerobot_dir> <real_npz_dir> \
  --profile b601dm \
  --fps 20 \
  --preprocess <base_bundle_dir>/preprocess.json
```

Sim `.npz` -> LeRobot v3.0 (for LeRobot ACT training or dataset inspection):

```bash
uv run --extra record rebot-s2r convert \
  <sim_npz_dir> <sim_lerobot_dir> \
  --camera-key observation.images.wrist
```

### 2.4 Mixed-Data Fine-Tuning (ACT-Lite)

Resume from the sim checkpoint on weighted sim + real `.npz` datasets while keeping the base model's normalization statistics frozen (omit `--skip-tpu` on hosts with the TPU-MLIR Docker image to also compile `vision_encoder_cv181x_int8.cvimodel`):

```bash
uv run --with torch --with torchvision --with pillow --with onnx --python 3.12 \
  python examples/scenes/module_assembly/train_and_export.py \
  --data <sim_npz_dir>:0.7,<real_npz_dir>:0.3 \
  --resume <base_ckpt_dir>/module_assembly_act_lite.pt \
  --ckpt-dir <ft_ckpt_dir> \
  --bundle-dir <ft_bundle_dir> \
  --epochs 30 \
  --lr-scale 0.3 \
  --skip-tpu
```

Notes:
- `--stats-from` defaults to `--resume` when `--resume` is set, keeping the base model's normalization statistics frozen. If you explicitly pass another compatible `stats.json`, `policy.json`, `.pt` checkpoint, or dataset directory to `--stats-from`, those explicit statistics are used uniformly across training, saved checkpoint metadata, and exported `policy.json`.
- `--ckpt-dir` and `--bundle-dir` must differ from `--resume` and `--stats-from` paths; in-place overwrite is refused.
- For full LeRobot ACT training, convert sim `.npz` to LeRobot v3.0 with `rebot-s2r convert` and train with LeRobot directly.

### 2.5 Offline Camera Parity Check (`rebot-real2sim camera-parity`)

Compare a stationary `CaptureBundle` against a compiled MuJoCo scene pack offline, measure landmark reprojection error, quantify bridge vs runner model-input image differences, and optionally compute host-side latency statistics from recorded `(optical_onset_s, frame_ready_s)` pairs:

```bash
uv run --extra real2sim --extra policy rebot-real2sim camera-parity \
  <scene_pack_dir> \
  --compare-bundle <capture_bundle.json> \
  --landmarks <landmarks.json> \
  --preprocess <base_bundle_dir>/preprocess.json \
  --output <parity_out_dir> \
  --latency-pairs <latency_pairs.json>
```

Outputs written to `<parity_out_dir>`:
- `run_<id>/raw_*_<frame_id>.png` and `run_<id>/model_*_<frame_id>.png`: rectified real frame, MuJoCo matched render, alpha overlay, and `[real | sim | overlay]` strips at raw and model-input resolutions.
- `run_<id>/model_path_compare_<frame_id>.png`: `[bridge | runner | amplified_abs_diff]` strip comparing `rebot_companion.s2r.images.center_crop_resize_rgb` against `rebot_companion.policy_runner.to_image` (image policies; offline stills use an `rgb24_array_proxy` input to `to_image`).
- `camera_parity_report.json` (`schema: 1`): landmark RMS / p95 / max pixel errors, crop/resize metadata, bridge-vs-runner pixel difference stats, and (when `--latency-pairs` is passed) host-side p50 / p95 / max latency, drops, and repeats.

Minimal input formats (timestamps in seconds on the same host monotonic clock; `null` `frame_ready_s` marks a missing edge).

`landmarks.json`:

```json
{
  "landmarks": [
    {
      "name": "corner_fl",
      "frame_id": "f0",
      "world_xyz": [0.25, 0.0, 0.002],
      "real_uv": [320.0, 240.0]
    }
  ]
}
```

`latency_pairs.json` (optional fields: `receive_s`, `eval_s`, `frame_seq`, `preprocess_ms`, `uncertainty_ms`):

```json
{
  "max_latency_s": 0.5,
  "pairs": [
    {"onset_s": 10.0, "frame_ready_s": 10.042, "frame_seq": 1},
    {"onset_s": 11.0, "frame_ready_s": null, "dropped": true}
  ]
}
```

The command fails closed on invalid camera poses, mismatched intrinsics, missing landmarks, or ambiguous/unbounded latency edge pairings. On-device LED optical-onset capture requires a hardware run and is not part of this offline check.

### 2.6 Evaluate Fixed Placements (`rebot-s2r eval-real`)

Run a policy bundle across indexed fixed placements (`schema: 1` placements JSON with base-frame start poses and a saved `scan_pose`), scoring `grasp`, `mate`, `latch` (`success = latch`), and final bracket XY error (mm) using shared `eval_lite`-equivalent reporting (`rebot_companion/s2r/eval_report.py`):

```bash
uv run rebot-s2r eval-real \
  --armd 192.168.42.1 \
  --placements placements.json \
  --policy <bundle_dir> \
  --out eval_result.json \
  --fps 20 \
  --horizon-steps 200 \
  --i-am-at-the-arm
```

Notes:
- Before opening any motion session, the harness checks `--i-am-at-the-arm` and live-policy gates on non-`mock`/`sim` followers, enforces a first-run `speed_scale <= 0.5` cap (pass `--allow-fast` to override; recorded in the report), verifies `armd` safety state and `scan_pose`, and writes an initial `completed: false` checkpoint at `--out`.
- Each trial confirms an independent scene reset (`--yes` is restricted to `mock`/`sim` followers), runs via `PolicyRunner(..., park=False)`, records incomplete horizons separately as `early_stop` (unscored), captures held-pose + fresh camera frame evidence and bounded-timeout (`--rubric-timeout`) operator rubric inputs (`source: "operator"`), rechecks safety and lease (including under `--no-park`), returns to `scan_pose` at the capped speed, then parks and updates `--out` atomically.
- Missing/stale camera frames, failed image writes, unbound/mismatched `--rubric-file` entries (must bind `trial_id` and `evidence_sha256`), or XY errors mismatched to configured `target_xy_m` invalidate the trial. Known limitation: full time-indexed video recording during eval trials is not yet available (current evidence captures the held-pose PNG frame plus per-trial frame receipt timestamps).
- On safety faults, `lease_lost` (including late `park_detail` lease loss), park/unload failure, Ctrl+C, or SIGTERM, evaluation stops immediately via a terminal ownership latch (never clears faults; never reacquires a lost lease) and preserves partial results. When zero valid trials latch, `success_median_xy_err_mm` is written as strict JSON `null` (legacy `eval_lite.py` writes `NaN`).

## 3. Image Preprocessing and Aspect-Ratio Handling

When converting real videos to sim `.npz`, `rebot-s2r convert` applies **center crop** to the target aspect ratio (`1:1` for `224x224`) followed by resizing with `preprocess.json`'s `resize_method` (`bilinear` by default, or `nearest` when configured in `preprocess.json`, via `rebot_companion.embedding_publisher._resize_hwc_float32`), rather than letterboxing:

- Sim wrist renders are full-frame square `224x224` with no black borders.
- Letterboxing `16:9` (`1280x720`) or `4:3` (`640x480`) frames introduces constant-zero bars that were never present in sim and shift MobileNetV3-Small / SpatialSoftmax activations.
- Center cropping preserves aspect ratio and pixel density across the central gripper and workpiece region.

**Runtime parity caveat:** `rebot_companion/embedding_publisher.py` (`preprocess_rgb_frame`) currently resizes input frames directly to `(height, width)` without center-cropping when fed non-square frames. On live non-square cameras, either capture square frames or apply the same center crop before `preprocess_rgb_frame`. End-to-end camera parity verification is tracked under Step 5 (not yet available).

## 4. Data Conversion Guarantees and Checks

- **Temporal resampling:** `observation.state` and `action` are resampled by linear interpolation; image frames are selected by nearest timestamp, scoped per episode inside packed LeRobot video files.
- **Units:** State and action vectors are converted to radians (`rad`) according to `unit_mode` (`rad`, `deg`, `so101_norm`). `--unit-mode auto` requires an explicit `unit_mode` field in `meta/info.json` and fails closed if missing.
- **Joint order:** Joint names are checked against the robot profile (`b601dm`, `so-arm101`, custom JSON profile, or `--joint-names`). Any order mismatch fails closed unless `--reorder-joints` is explicitly passed.
- **Round-trip fidelity:** Converting sim `.npz` (20 fps, `224x224`, `rad`, `float32`) -> LeRobot v3.0 -> `.npz` preserves `states` and `actions` within `1e-6` and keeps exact image shapes `(T, H, W, 3)` (video pixels undergo MP4 codec re-encoding).

## 5. Not Yet Available (Steps 3–5)

- **Step 3 — Intervention recording (`rebot-policy`):** Leader-arm takeover during policy execution with flagged human-intervention segments saved for real-arm DAgger fine-tuning.
- **Step 4 — Real-arm evaluation harness:** Reproducible fixed object placements and sim-equivalent task success scoring on physical hardware.
- **Step 5 — Camera parity check:** Side-by-side comparison of `real2sim` calibrated renders against real camera frames, plus end-to-end camera pipeline latency measurement.
