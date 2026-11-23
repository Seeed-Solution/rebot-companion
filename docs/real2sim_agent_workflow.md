# Agent Real2Sim Standard Operating Procedure

This workflow builds, verifies, and deploys MuJoCo simulation scene packs (`world.xml` + `scene.json`) from a calibrated physical tabletop workcell using `rebot-real2sim`.

---

## 1. Calibrated Sweep Capture

Move the robot through saved sweep poses and record multi-view object triangulation (`CaptureBundle` v2) together with calibrated camera frames, intrinsics, and robot mount geometry:

> **Safety Warning — Live Arm Motion:** `rebot-real2sim capture` moves the real robot arm (to `--scan-pose` if set, through `--sweep-poses`, and around each target during `measure_multiview`). Note that `--no-move` **only** skips the initial `scan_pose` move while `--sweep-poses` and `measure_multiview` still move the arm; **only** `--single-view-only` is completely motion-free. Before running any moving capture, ensure clear paths between all poses with no obstacles or people in the workspace, and have the operator physically at the arm with immediate access to the stop button and power cut.
>
> When armd drives a real arm (`device.follower` in `GET /api/v1/safety/describe` is not `mock` or `sim`, or armd does not report it), a moving capture is refused before torque is turned on unless `--i-am-at-the-arm` is given (`capture_scene_bundle(..., operator_present=True)` in Python). Pass it only after the operator confirms they are next to the arm and can cut power; do not put it in scripts or defaults. Against `armd --follower mock` / `sim` the flag is not needed. Once the arm has started moving, the capture parks the arm when it ends, also after an error, Ctrl+C or SIGTERM.

```bash
rebot-real2sim capture \
  --output ./captures/workcell_01 \
  --host 192.168.42.1 \
  --sweep-poses scan,view_left,view_right \
  --calibration-from-armd \
  --i-am-at-the-arm
```

`--calibration-from-armd` (default choice) reads the camera calibration armd already holds (`GET /api/v1/calibration` and `/api/v1/observation/schema`, read-only, no lease):

- intrinsics `fx, fy, cx, cy` and distortion `[k1, k2, p1, p2, k3]` (OpenCV order) for 640x360 frames;
- the camera mount `T_end_cam` (`camera_mount.q_end_cam` `[w, x, y, z]`, `offset_m` in `end_link`);
- the kinematic correction (`kinematics_correction`) and joint map (`model_joint_map`) armd's FK uses.

Each sweep frame gets `T_base_cam = FK_corrected(q) @ T_end_cam`, the camera pose armd itself computes (checked against armd's `measure_multiview` debug bundles: < 1e-6 mm, < 1e-6 deg; without the correction the same views are off by 13 mm / 3.1 deg on the B601-DM office unit). `--table-z` defaults to armd's `table_z_m` (arm base frame) unless `--robot-mount` is given. It cannot be combined with `--hand-eye` / `--intrinsics`.

To inspect the values or reuse them offline:

```bash
rebot-real2sim export-calibration --host 192.168.42.1 --output ./calib
# ./calib/hand_eye.json   eye_in_hand, T_cam_to_gripper = T_end_cam, tcp_offset_m 0, kinematics_correction, model_joint_map
# ./calib/intrinsics.json width, height, fx, fy, cx, cy, dist
```

The exported files work with `--hand-eye ./calib/hand_eye.json --intrinsics ./calib/intrinsics.json` and give the same frame poses. A hand-eye file from another source (`--hand-eye` / `--intrinsics`) is used with companion's URDF FK; it carries a kinematic correction only when it has a `kinematics_correction` field.

Options for mounted setups:
- Pass `--robot-mount ./calib/mount.json` (`kind="fixed"` or `"linear_rail"`) and `--rail-pos-m <metres>` when the robot base is offset or on a linear rail.
- Add `--extra-targets ./targets.json` (`[{"label": "fixture", "box_norm": [x0, y0, x1, y1]}]`) for objects not covered by the loaded YOLO detector.
- Pass `--allow-insecure-auth` when sending `REBOT_OPERATOR_PIN` over plain HTTP to a non-loopback host.

---

## 2. BEV + SoM Inspection

Inspect the bundle summary and stitch a metric Bird's-Eye-View (`BEV`) image overlaid with a metric grid, robot base marker, and numbered Set-of-Mark (`SoM`) object labels:

```bash
rebot-real2sim inspect-bundle ./captures/workcell_01/capture_bundle.json \
  --bev-out ./captures/workcell_01/bev.png \
  --grid-step-m 0.05 \
  --px-per-m 1000
```

Use the `BEV` coordinates (`x`, `y` in base/world metres) and `capture_bundle.json` object heights/yaws to cross-check placement before modeling or refining `SceneSpec`.

---

## 3. Modeling Paths

Choose one of three modeling paths per object in `SceneSpec`:

### Path A: 3D Scan / CAD Mesh (`scan2sim`, e.g. MetroX)

Convert `.ply`, `.stl`, `.obj`, or `.glb` scans into grounded, Z-up, PCA-aligned MuJoCo assets with CoACD convex collision hulls:

Accepted inputs: `.stl`, `.obj`, `.ply`, `.off`, `.glb`, `.gltf`, `.xyz`, up to 256 MiB. Archives (`.zip`, `.3mf`, `.tar.*`) are refused; extract them first. Referenced files (OBJ `mtllib` / textures, glTF buffers) are read only from the input file's directory (64 MiB each).

```bash
rebot-real2sim scan2sim ./scans/part_metrox.ply \
  --output-root ./assets \
  --id part_metrox \
  --unit auto \
  --up-axis z \
  --material pla \
  --label part_metrox
```

Add `--wasm-compat` when targeting browser WASM / `rebot-sim` (strips `.mtl`/textures and caps CoACD hulls at `<= 8`). Reference the asset in `SceneSpec` with `kind="asset"` and `asset_id="part_metrox"`.

### Path B: Primitives & Multi-Geom Composite Bodies (`SceneSpec`)

Author `kind="box"`, `kind="cylinder"`, `kind="bin"`, or `kind="composite"` directly in `SceneSpec`:

- `kind="composite"` combines `1..32` `box`/`cylinder` parts (`CompositePartSpec`) under one rigid `<body>` with exact parallel-axis `fullinertia`:
  - `pos`: part geometric center relative to the parent object bottom-center frame (metres).
  - `euler_rad`: intrinsic XYZ Euler angles (radians, matching MuJoCo `eulerseq="xyz"`).
  - `size_m`: `[L, W, H]` for `box`; `[D, D, H]` for `cylinder`.
  - `mass_ratio`: either specified on **all** parts (normalized to sum to `1.0`) or omitted on **all** parts (volume-proportional distribution of `mass_kg`).

### Path C: Agent Procedural `.obj`

For custom non-primitive shapes without a scan, generate a watertight manifold `.obj` (in metres, Z-up, bottom at `z=0`, centered XY, no `mtllib` for WASM) and run it through `rebot-real2sim scan2sim` with `--unit m --collision coacd`.

---

## 4. Build, Physics & Camera-Matched Verification

Compile the `SceneSpec` or `CaptureBundle` into a scene pack:

```bash
rebot-real2sim build \
  --spec ./scenes/workcell_01_spec.json \
  --assets ./assets \
  --output ./packs/workcell_01 \
  --wasm-compat
```

Run headless MuJoCo physics settle, camera-matched render overlays against captured frames, and robot-collision checks:

```bash
MUJOCO_GL=egl rebot-real2sim verify ./packs/workcell_01 \
  --table-z 0.0 \
  --duration 2.0 \
  --render-dir ./verify_out \
  --compare-bundle ./captures/workcell_01/capture_bundle.json \
  --robot-xml /path/to/b601dm.xml
```

Inspect `sim_<frame>.png`, `overlay_<frame>.png`, `compare_<frame>.png`, and `robot_collisions` in the JSON report before deploying.

---

## 5. WASM / `rebot-sim` Deployment

Packs compiled with `--wasm-compat` are atomically staged and validated against `rebot_companion.scenes.client.validate_scene_tool_pack_files` before publishing to `--output`:

- Maximum `16` mesh files across the entire scene pack (`1` visual + `<= N` collision hulls per asset).
- Maximum `10 MiB` total decoded pack size (`<= 4 MiB` per mesh, `<= 512 KiB` per XML, `<= 150,000` total vertices).
- Inline `<mesh vertex=...>` elements in XML are disallowed in `--wasm-compat` mode (use external `.obj`/`.stl` mesh files under `meshes/`).
- No `.mtl` sidecars or `mtllib` directives in `.obj` meshes.

Upload and activate the verified pack on `armd` / `rebot-sim`:

```bash
rebot-real2sim deploy ./packs/workcell_01 \
  --host 192.168.42.1 \
  --port 8765 \
  --activate \
  --mode sim
```
