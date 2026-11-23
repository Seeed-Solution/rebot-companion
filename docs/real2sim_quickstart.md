# Rebot Real2Sim 场景建模与仿真快速上手指南 / Quickstart Guide

本文面向需要将**真实桌面/工位场景快速导入 MuJoCo (`rebot-sim`) 或浏览器 3D Playground (WASM)** 进行策略仿真（YOLO 联动、模仿学习、强化学习）的开发者。

This guide walks through creating, verifying, and loading custom tabletop/workcell scenes into **MuJoCo (`rebot-sim`)** and the **browser 3D Playground (WASM)** using `rebot-real2sim`.

> 完整命令参数与底层契约另见英文 SOP：[real2sim_agent_workflow.md](./real2sim_agent_workflow.md)。

---

## 0. 环境准备 / Setup (One-Time)

在 `rebot-companion` 仓库根目录安装可选依赖 `real2sim` 与 `real2sim-coacd`（核心 SDK 仍保持零污染）：

```bash
cd rebot-companion
uv sync --extra real2sim --extra real2sim-coacd
```

---

## 1. 选择你的建模路线 / Choose Your Path

| 场景 / Scenario | 推荐路线 / Recommended Path | 耗时 / Time |
|---|---|---|
| 无真机，手头有 3D 扫描件（如 Revopoint MetroX `.ply`/`.obj`/`.stl`）或纯靠代码/Agent 建模 | **路线 A**（直接跳过真机采集） | ~5 min |
| 有真机 Rebot + reCamera，希望机械臂自己多角度拍图、测 3D 尺寸，并输出米制 BEV 网格图给 Agent 建模 | **路线 B**（真机采图 + 叠图闭环） | ~15 min |
| 希望由 AI Agent 通过 MCP 全自动串联「看图 → 建模 → 沉降与叠图自检 → 上传」 | **路线 C**（`rebot-mcp` 闭环） | ~5 min |

---

## 2. 路线 A：无真机快速建场景 / Path A: No-Hardware Quickstart

### 第 1 步：把 3D 扫描件 / CAD 模型入库（可选）/ Convert 3D Scans to Assets

支持 `.ply`、`.obj`、`.stl`、`.glb`、`.gltf`、`.off`、`.xyz`（单文件 `<= 256 MiB`，压缩包 `.zip`/`.3mf` 需先解压）：

```bash
uv run rebot-real2sim scan2sim ./scans/part_metrox.ply \
  --output-root ./sim_assets \
  --id my_part \
  --unit auto \
  --up-axis z \
  --mass-kg 0.12 \
  --collision coacd \
  --wasm-compat
```

- `--unit auto`：自动识别毫米/米（最大边长 `> 2.0` 按 `mm → m` 缩放）；也可显式传 `mm` / `cm` / `m`。
- `--up-axis`：若扫描件导出为 Y-up 导致模型侧躺（例如 Stanford Bunny），改为 `--up-axis y`（支持 `z|y|x|-z|-y|-x`）。
- `--wasm-compat`：**进浏览器 Playground 或 `rebot-sim` 强烈建议加上**——自动剥离 `.mtl`/纹理（保留 `mean_rgba` 上色）并将 CoACD 凸包限制在 `<= 8` 个。

### 第 2 步：编写（或让 Agent 生成）`scene_spec.json` / Author `scene_spec.json`

最小可复制模板（同时演示 `asset` 扫描件、`box` 方块、`bin` 5 面中空料框、`composite` 多部件复合刚体，以及可选 `linear_rail` 滑轨配置）：

```json
{
  "version": "1.0",
  "id": "demo_workcell",
  "name": "Demo Tabletop Workcell",
  "table_z": 0.0,
  "robots": [
    {
      "id": "arm",
      "model": "b601dm",
      "tool": "default",
      "mount": {
        "kind": "fixed",
        "origin_pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
      }
    }
  ],
  "objects": [
    {
      "id": "my_part",
      "kind": "asset",
      "asset_id": "my_part",
      "pose": [0.24, 0.0, 0.0, 0.0, 0.0, 0.0],
      "pose_anchor": "bottom",
      "mass_kg": 0.12,
      "fixed": false,
      "semantic_label": "my_part"
    },
    {
      "id": "sorting_bin",
      "kind": "bin",
      "size_m": [0.16, 0.12, 0.06],
      "wall_thickness_m": 0.006,
      "pose": [0.24, 0.22, 0.0, 0.0, 0.0, 0.0],
      "pose_anchor": "bottom",
      "fixed": true,
      "rgba": [0.18, 0.45, 0.72, 1.0],
      "semantic_label": "bin"
    },
    {
      "id": "dual_tray",
      "kind": "composite",
      "pose": [0.24, -0.22, 0.0, 0.0, 0.0, 0.0],
      "pose_anchor": "bottom",
      "fixed": true,
      "mass_kg": 0.30,
      "parts": [
        {
          "name": "base",
          "shape": "box",
          "pos": [0.0, 0.0, 0.005],
          "size_m": [0.16, 0.10, 0.01],
          "rgba": [0.22, 0.28, 0.36, 1.0]
        },
        {
          "name": "divider",
          "shape": "box",
          "pos": [0.0, 0.0, 0.030],
          "size_m": [0.008, 0.10, 0.04],
          "rgba": [0.35, 0.42, 0.52, 1.0]
        }
      ]
    }
  ]
}
```

> **提示 / Tips**：
> - `pose` 为 `[x, y, z, roll, pitch, yaw]`（单位：米、弧度），`pose_anchor: "bottom"` 表示 `z` 为物体底面高度（放在桌面即 `z = 0.0`）。
> - 若机械臂装在滑轨上，`mount` 可写 `{"kind": "linear_rail", "axis": [0, 1, 0], "range_m": [0.0, 1.2], "initial_pos_m": 0.2}`；双臂只需在 `robots` 数组中添加第二项。

### 第 3 步：编译为 Scene Pack 并做物理 + 穿模自检 / Build & Verify

```bash
# 编译并通过权威 WASM / rebot-sim 预算校验
uv run rebot-real2sim build \
  --spec ./scene_spec.json \
  --assets ./sim_assets \
  --output ./packs/demo_workcell \
  --wasm-compat

# MuJoCo 无头 2s 重力沉降 + 机械臂初始穿模检测 + 双视角渲染
MUJOCO_GL=egl uv run rebot-real2sim verify ./packs/demo_workcell \
  --duration 2.0 \
  --render-dir ./verify_out \
  --robot-xml /path/to/rebot_b601dm_scene.xml
```

确认输出 JSON 中 `"ok": true`、`"robot_collisions": []`，可查看 `./verify_out/run_*/top.png` 与 `oblique.png`。

---

## 3. 路线 B：真机 Rebot + reCamera 自动采集与视觉纠偏 / Path B: Real-Arm Capture & Visual Loop

### 一次性标定 / One-Time Calibration
1. 腕部相机内参：`uv run python tools/calibrate_intrinsics.py` → 保存 `aruco-detector.conf` 或 JSON。
2. 眼在手标定：`uv run python examples/02_hand_eye_calib.py` → 保存 `hand_eye.json`。
3. 在 Web Cockpit 示教 3~5 个俯视/斜视扫描姿态（如 `scan_top`、`scan_left`、`scan_right`）。

### 第 1 步：机械臂多航点巡拍 + 多视角测尺寸 / Calibrated Sweep Capture

> **安全警告 / Safety Warning**：
> `rebot-real2sim capture` 会驱动真实机械臂移动（`--no-move` 仅跳过初始 `scan_pose`，`--sweep-poses` 与 `measure_multiview` 仍会动臂；仅 `--single-view-only` 完全不动臂）。
> 真机首次运行请保持 `--speed-scale 0.3`，确认路径畅通，操作者守在机械臂/急停/断电开关旁，并显式传入 **`--i-am-at-the-arm`**（勿写死进默认脚本）。

```bash
REBOT_OPERATOR_PIN=<pin> uv run rebot-real2sim capture \
  --host 192.168.42.1 --allow-insecure-auth \
  --scan-pose scan_top \
  --sweep-poses scan_top,scan_left,scan_right \
  --hand-eye ./calib/hand_eye.json \
  --intrinsics ./calib/aruco-detector.conf \
  --speed-scale 0.3 --motion translate --axes xy \
  --output ./captures/workcell_01 \
  --i-am-at-the-arm
```

- YOLO 认不出的料框/治具，可用 `--extra-targets targets.json`（`[{"label": "bin_a", "box_norm": [x0, y0, x1, y1]}]`）一并精测 3D 尺寸与位姿。

### 第 2 步：生成米制 BEV 网格图 + Set-of-Mark 给 Agent / Generate Metric BEV & SoM

```bash
uv run rebot-real2sim inspect-bundle ./captures/workcell_01/capture_bundle.json \
  --bev-out ./captures/workcell_01/bev_grid.png \
  --grid-step-m 0.05
```

将 `bev_grid.png`（带 5cm/10cm 米制坐标网格 + `[#1] [#2]` 编号）和 `capture_bundle.json` 交给 Agent 生成或细化 `scene_spec.json`（也可先用 `rebot-real2sim build --bundle ./captures/workcell_01/capture_bundle.json ...` 直接出初版）。

### 第 3 步：同视角「真机 vs 仿真」叠图自检 / Camera-Matched Overlay Verification

```bash
MUJOCO_GL=egl uv run rebot-real2sim verify ./packs/workcell_01 \
  --duration 2.0 \
  --compare-bundle ./captures/workcell_01/capture_bundle.json \
  --robot-xml /path/to/rebot_b601dm_scene.xml \
  --render-dir ./verify_out
```

检查 `./verify_out/run_*/compare_frame_*.png`（左：去畸变真机图，中：同位姿仿真图，右：Alpha 叠图）。若有位置/朝向偏差，微调 `scene_spec.json` 后重跑 `build` + `verify` 即可收敛。

---

## 4. 在浏览器 Playground 3D 中预览与运行 / Preview in Browser Playground

```bash
# 终端 1：启动本地仿真后端
armd --follower sim --port 8765

# 终端 2：上传并激活场景包（浏览器 WASM 渲染用 --mode wasm；后端 MuJoCo 策略训练用 --mode sim）
uv run rebot-real2sim deploy ./packs/demo_workcell \
  --host 127.0.0.1 --port 8765 --activate --mode wasm

# 终端 3：启动同源反代 Playground 前端
uv run rebot-scene playground-serve \
  --static-dir /path/to/rebot-playground/dist \
  --armd-url http://127.0.0.1:8765 \
  --host 0.0.0.0 --port 4173
```

- **本机访问**：打开 `http://127.0.0.1:4173/?mode=sandbox&armdUrl=http://127.0.0.1:4173`
- **远程 MacBook 访问（推荐 SSH 端口转发，避免非 localhost 的 WASM 线程限制）**：
  ```bash
  ssh -N -L 4173:127.0.0.1:4173 <user>@<workstation_ip>
  ```
  然后浏览器打开 `http://127.0.0.1:4173/?mode=sandbox&armdUrl=http://127.0.0.1:4173`。
- **页面内加载自定义场景（重要）**：
  点击 **`+ Add Scene` → `Sync from armd` → `Load Active Scene`**。
  > 不要用 `Local JSON`（仅传单 JSON，不含 `meshes/*.obj`），也不要点 `Fetch Catalog` 列表里的单独 `Load`（不拉 `composed_xml`）；请统一使用 **`Load Active Scene`**。

---

## 5. 路线 C：通过 `rebot-mcp` 让 AI Agent 自动完成 / Path C: MCP Agent Automation

启动 MCP 服务并指定允许读写的工作根目录（所有路径严格限制在该目录内）：

```bash
uv run rebot-mcp --host 127.0.0.1 --port 8765 --sandbox-pack-root ./workspace_real2sim
```

可用工具：
- `real2sim_inspect_bundle`：读取 bundle 摘要（只读模式可用）；非只读模式可传 `bev_output_path` 生成米制 BEV 图。
- `real2sim_scan_asset`：把扫描件转成标准 MuJoCo 资产包。
- `real2sim_build_scene`：直接吃内联 `scene_spec` 或 `capture_bundle` 编译并校验 Scene Pack。
- `real2sim_verify_scene`：运行重力沉降、同视角 `compare_bundle` 叠图与 `robot_xml` 穿模检查。
- 配合已有 `upload_sandbox_pack` + `activate_sandbox`，Agent 可自主走完建场到运行全闭环。

---

## 6. WASM 预算限制与常见问题 / WASM Limits & FAQ

### `--wasm-compat` 硬上限（浏览器 WASM & `rebot-sim`）
- 整包 mesh 文件数 `<= 16`（每个资产 `1` visual + `<= 8` CoACD 凸包）
- 整包总大小 `<= 10 MiB`（单 mesh `<= 4 MiB`，单 XML `<= 512 KiB`）
- 整包总顶点数 `<= 150,000`
- 禁止 `.obj` 内 `mtllib` 指令与 XML 内联 `<mesh vertex=...>`

### 常见报错速查 / Troubleshooting

| 现象 / Symptom | 原因 / Cause | 解决 / Fix |
|---|---|---|
| `OBJ 'mtllib' directive is forbidden` | 扫描件带 UV 贴图，`.obj` 含 `mtllib` | 重新运行 `scan2sim` 时加 `--wasm-compat`（或 `--no-texture`） |
| `Mesh file count exceeds limit 16` | 多资产凸包总数超过 16 | `scan2sim` 调低 `--max-hulls`（如 `4`）或规则体改用 `box`/`bin`/`composite` |
| 扫描物体在仿真里侧躺 | 扫描仪导出坐标系为 Y-up | `scan2sim` 加 `--up-axis y` |
| 真机 `capture` 报拒绝动臂 | 缺少操作者在场确认 | 确认人守在机械臂旁后加 `--i-am-at-the-arm` |
| 线上 CDN 打开报 `NoSuchKey` | OSS 未配子目录默认首页 | URL 末尾显式加 `/index.html` |
| HTTPS CDN 无法连局域网真机 IP | 浏览器 Mixed Content 拦截 | 本地跑 `rebot-scene playground-serve` 同源反代 |
