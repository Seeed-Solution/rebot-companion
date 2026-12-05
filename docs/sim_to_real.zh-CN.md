[English](./sim_to_real.md) | 中文

# Sim-to-Real 策略闭环指南

学习型视觉运动策略（ACT-lite 与 LeRobot ACT）的 Sim-to-Real 工作流：仿真训练 -> 真机部署 -> 真机录数 -> 混合数据微调 -> 重新部署。

相关文档：[lerobot_dataset.md](./lerobot_dataset.md)（LeRobot v3.0 数据集结构）与 [real2sim_quickstart.md](./real2sim_quickstart.md)（场景建模与标定）。

## 1. 闭环总览与当前状态

| 阶段 | 工具 / 路径 | 状态 |
|---|---|---|
| 仿真训练 | `collect_demos.py` -> `train_and_export.py` -> ACT-lite 部署包（`model.rmlp`、`vision_encoder_cv181x_int8.cvimodel`、`policy.json`、`preprocess.json`、`browser_policy.onnx`） | **已可用** |
| 真机录数 | `rebot-record` -> LeRobot v3.0 数据集（30 fps，`observation.images.recamera`） | **已可用** |
| 第 1 步：格式桥接 | `rebot-s2r convert`（`.npz` <-> LeRobot v3.0） | **已可用** |
| 第 2 步：混合数据微调 | `train_and_export.py --resume ... --data sim:0.7,real:0.3 --stats-from ...` | **已可用** |
| 第 3 步：接管干预录制 | `rebot-policy` 主臂接管与干预片段标记录制（真机 DAgger） | **暂未提供** |
| 第 4 步：真机评测工具 | `rebot-s2r eval-real`（固定摆放位姿与仿真等价成功率评分） | **已可用（已完成 mock 测试；待真机实测）** |
| 第 5 步：相机一致性检查 | `rebot-real2sim camera-parity` 标定渲染与真机画面比对、模型输入路径像素差异及主机侧延迟统计 | **部分可用（离线比对已可用；延迟采集需真机运行）** |

## 2. 已可用步骤命令

### 2.1 仿真采数与基础 ACT-Lite 训练

`collect_demos.py` 生成 20 fps、`224x224` RGB、弧度制（`rad`）的 `episodes/ep_XXXX.npz` 以及 `meta/info.json`、`meta/stats.json`。运行该脚本需要已安装 `mujoco` 与 `rebot_sim` 的 Python 环境（例如先执行 `uv sync --extra real2sim` 并在同一虚拟环境中安装 `rebot-sim`，或直接使用 `rebot-sim` 虚拟环境的 Python）：

```bash
MUJOCO_GL=egl <sim_venv_python> examples/scenes/module_assembly/collect_demos.py \
  --episodes 200 --out-dir <sim_npz_dir>
```

训练基础 ACT-lite 模型并导出部署包（本机具备 TPU-MLIR Docker 镜像时省略 `--skip-tpu`，以一并编译 `vision_encoder_cv181x_int8.cvimodel`）：

```bash
uv run --with torch --with torchvision --with pillow --with onnx --python 3.12 \
  python examples/scenes/module_assembly/train_and_export.py \
  --dataset-dir <sim_npz_dir> \
  --ckpt-dir <base_ckpt_dir> \
  --bundle-dir <base_bundle_dir> \
  --skip-tpu
```

### 2.2 真机录制（`rebot-record`）

`rebot-record` 以无控制权（lease-free）观察者模式订阅 `armd` 状态与 reCamera H.264 视频流，写入 LeRobot v3.0 数据集（默认 30 fps，`observation.images.recamera`）：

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

### 2.3 LeRobot v3.0 与仿真 `.npz` 互转（`rebot-s2r convert`）

真机 LeRobot v3.0 -> 仿真 `.npz`（供 ACT-lite 混合微调使用）：

```bash
uv run --extra record rebot-s2r convert \
  <real_lerobot_dir> <real_npz_dir> \
  --profile b601dm \
  --fps 20 \
  --preprocess <base_bundle_dir>/preprocess.json
```

仿真 `.npz` -> LeRobot v3.0（供 LeRobot ACT 训练或检查使用）：

```bash
uv run --extra record rebot-s2r convert \
  <sim_npz_dir> <sim_lerobot_dir> \
  --camera-key observation.images.wrist
```

### 2.4 混合数据微调（ACT-Lite）

从仿真基础权重恢复，按比例混合仿真与真机 `.npz` 数据进行微调，并保持基础模型的归一化统计量冻结（本机具备 TPU-MLIR Docker 镜像时省略 `--skip-tpu`，以一并编译 `vision_encoder_cv181x_int8.cvimodel`）：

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

说明：
- 指定 `--resume` 时，`--stats-from` 默认指向 `--resume`，保持基础模型的归一化统计量冻结。如果向 `--stats-from` 显式传入其他兼容的 `stats.json`、`policy.json`、`.pt` checkpoint 或数据集目录，则训练阶段、保存的 checkpoint 元数据与导出的 `policy.json` 将统一采用该显式指定的统计量。
- `--ckpt-dir` 与 `--bundle-dir` 不能与 `--resume` 或 `--stats-from` 路径重合（拒绝原地覆盖）。
- 如需训练完整 LeRobot ACT，用 `rebot-s2r convert` 将仿真 `.npz` 转为 LeRobot v3.0 后直接接入 LeRobot 训练流程。

### 2.5 离线相机一致性检查（`rebot-real2sim camera-parity`）

离线比对静止 `CaptureBundle` 与已编译 MuJoCo 场景包，计算标志点重投影像素误差、量化桥接裁剪与运行时推理图像路径的像素差异，并可选读取主机时钟 `(optical_onset_s, frame_ready_s)` 配对文件计算延迟统计：

```bash
uv run --extra real2sim --extra policy rebot-real2sim camera-parity \
  <scene_pack_dir> \
  --compare-bundle <capture_bundle.json> \
  --landmarks <landmarks.json> \
  --preprocess <base_bundle_dir>/preprocess.json \
  --output <parity_out_dir> \
  --latency-pairs <latency_pairs.json>
```

输出到 `<parity_out_dir>` 的产物：
- `run_<id>/raw_*_<frame_id>.png` 与 `run_<id>/model_*_<frame_id>.png`：原始视角与模型输入分辨率下的校正实拍图、MuJoCo 匹配渲染图、透明叠加图及 `[real | sim | overlay]` 对比图。
- `run_<id>/model_path_compare_<frame_id>.png`：同一帧经 `rebot_companion.s2r.images.center_crop_resize_rgb` 与 `rebot_companion.policy_runner.to_image`（面向图像策略；离线静帧以 `rgb24_array_proxy` 形式传入 `to_image`）处理后的 `[bridge | runner | amplified_abs_diff]` 差异图。
- `camera_parity_report.json`（`schema: 1`）：标志点 RMS / p95 / max 像素误差、裁剪缩放元数据、桥接与运行时模型输入像素差异统计，以及传入 `--latency-pairs` 时的主机侧 p50 / p95 / max 延迟、丢帧与重复帧统计。

最小输入 JSON 示例（时间戳单位为秒且使用同一主机单调时钟；`frame_ready_s` 为 `null` 表示缺失边沿）。

`landmarks.json`：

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

`latency_pairs.json`（可选字段：`receive_s`、`eval_s`、`frame_seq`、`preprocess_ms`、`uncertainty_ms`）：

```json
{
  "max_latency_s": 0.5,
  "pairs": [
    {"onset_s": 10.0, "frame_ready_s": 10.042, "frame_seq": 1},
    {"onset_s": 11.0, "frame_ready_s": null, "dropped": true}
  ]
}
```

遇到无效位姿、内参不匹配、缺失标志点或存在歧义/越界的延迟边沿配对时，命令会直接拒绝执行。端侧 LED 光边沿采集需在真机运行，不包含在此离线检查中。

### 2.6 固定位姿真机评测（`rebot-s2r eval-real`）

按版本化固定摆放清单（`schema: 1` JSON，包含带编号夹具、基座标系起始位姿及已保存的 `scan_pose`）运行策略包，复用与 `eval_lite` 等价的共享评分与报告模块（`rebot_companion/s2r/eval_report.py`），统计 `grasp`、`mate`、`latch`（`success = latch`）及最终支架 XY 误差（mm）：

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

说明：
- 在打开任何运动会话前，评测工具会先校验非 `mock`/`sim` 从臂的 `--i-am-at-the-arm` 与在线策略门禁、强制 `speed_scale <= 0.5` 上限（超过需显式传 `--allow-fast`，并记录于报告）、校验 `armd` 安全状态与 `scan_pose` 存在性，并先在 `--out` 原子写入 `completed: false` 初始检查点。
- 每次试验先确认独立场景复位（`--yes` 仅限 `mock`/`sim` 从臂），通过 `PolicyRunner(..., park=False)` 运行策略；未跑满 horizon 的试验不计分并单独记为 `early_stop`；跑满后在保持位姿期间采集位姿/新鲜相机帧与带超时的（`--rubric-timeout`）人工评分（`source: "operator"`），随后复查安全状态与 lease（含 `--no-park` 模式），以限速回到 `scan_pose` 后再归位并原子更新报告。
- 相机帧缺失/过期、图片写入失败、预置 `--rubric-file` 未绑定或哈希不匹配（须同时匹配 `trial_id` 与 `evidence_sha256`）以及 XY 误差与配置 `target_xy_m` 不一致，均会将该次试验标记为 `invalid`。已知限制：评测期间完整时间索引视频录制暂未提供（当前证据为保持位姿 PNG 帧与单次试验帧接收时间戳索引）。
- 发生安全故障、`lease_lost`（含晚到的 `park_detail` 丢权）、归位（park/unload）失败、Ctrl+C 或 SIGTERM 时，通过所有权终态锁存立即中止整个运行（绝不自动清故障，失 lease 后绝不重新申请 lease 或动臂）并写入中止报告。当有效锁紧试验数为 0 时，严格 JSON 报告将 `success_median_xy_err_mm` 写为 `null`（区别于旧版 `eval_lite.py` 的 `NaN`）。

## 3. 图像预处理与宽高比处理

真机视频转为仿真 `.npz` 时，`rebot-s2r convert` 先按目标宽高比（`224x224` 对应 `1:1`）执行**中心裁剪（center crop）**，再按 `preprocess.json` 的 `resize_method` 执行缩放（默认为 `bilinear`，在 `preprocess.json` 中配置时使用 `nearest`，调用 `rebot_companion.embedding_publisher._resize_hwc_float32`），而不采用黑边填充（letterbox）：

- 仿真腕部相机渲染输出为无黑边的满幅正方形 `224x224`。
- 对 `16:9`（`1280x720`）或 `4:3`（`640x480`）画面做 letterbox 会引入大面积零值黑边；这些黑边从未在仿真中出现，会偏移 MobileNetV3-Small 与 SpatialSoftmax 的特征激活。
- 中心裁剪保留原始几何比例，并保持画面中央夹爪与工件区域的像素密度。

**运行时一致性注意：** `rebot_companion/embedding_publisher.py` 中的 `preprocess_rgb_frame` 当前在输入非正方形图像时直接缩放至 `(height, width)`，尚未执行中心裁剪。在线部署若使用非正方形相机流，需采集正方形画面或在调用 `preprocess_rgb_frame` 前施加相同的中心裁剪。端到端相机一致性校验归属第 5 步（暂未提供）。

## 4. 数据转换保证与校验

- **时间重采样**：`observation.state` 与 `action` 按时间戳线性插值；图像在打包视频中按单条 episode 范围选取最近时间戳帧。
- **单位转换**：依据 `unit_mode`（`rad`、`deg`、`so101_norm`）统一转换为弧度（`rad`）。`--unit-mode auto` 要求 `meta/info.json` 显式声明 `unit_mode`，缺失时直接报错（fail-closed）。
- **关节顺序校验**：对照机型配置（`b601dm`、`so-arm101`、自定义 JSON 或 `--joint-names`）检查关节顺序；顺序不匹配时默认报错，仅在显式传入 `--reorder-joints` 时重排。
- **往返一致性**：仿真 `.npz`（20 fps、`224x224`、`rad`、`float32`）-> LeRobot v3.0 -> `.npz` 往返转换后，`states` 与 `actions` 误差保持在 `1e-6` 以内，图像维度 `(T, H, W, 3)` 保持不变（视频帧会经过 MP4 编解码重压）。

## 5. 暂未提供（第 3–5 步）

- **第 3 步 — 接管干预录制（`rebot-policy`）**：策略执行期间支持主臂接管，并录制带标记的人工干预片段用于真机 DAgger 微调。
- **第 4 步 — 真机评测工具**：在真机上按固定初始摆放位姿评测策略，输出与仿真对齐的任务成功率指标。
- **第 5 步 — 相机一致性检查**：对比 `real2sim` 标定视角渲染图与真机实拍画面，并测量端到端相机采集与传输延迟。
