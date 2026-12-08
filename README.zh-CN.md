# rebot-companion

<div align="center">

### 🤖 面向 AI Agent 的机械臂视觉伴侣 SDK 与 MCP 工具服务器

**通过 MCP 让 AI Agent 控制 reBot 机械臂，并使用 reCamera 快照、检测和手眼标定**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?style=flat-square&logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)
[![MCP Server](https://img.shields.io/badge/MCP-2.x_Stdio-purple.svg?style=flat-square)](https://modelcontextprotocol.io)
[![CI](https://img.shields.io/github/actions/workflow/status/Seeed-Solution/rebot-companion/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/Seeed-Solution/rebot-companion/actions)
[![Target Arm](https://img.shields.io/badge/Robot-reBot_B601--DM-orange.svg?style=flat-square)](https://github.com/Seeed-Solution/rebot-armd)
[![Vision](https://img.shields.io/badge/Vision-Seeed_reCamera_SG2002-red.svg?style=flat-square)](https://www.seeedstudio.com)

[English](./README.md) | 中文

<!-- TODO: Add demo GIF of AI Agent controlling the arm and camera via MCP here -->

</div>

---

用于 **reBot B601-DM** 机械臂的 Python SDK 和 stdio [MCP](https://modelcontextprotocol.io) 服务器。机械臂由运行在 **Seeed reCamera** 上的 [rebot-armd](https://github.com/Seeed-Solution/rebot-armd) 驱动；本项目同时提供相机快照、目标检测、ArUco 标记位姿和手眼标定。

- `rebot`（机械臂控制核心）：只依赖 Python 标准库，Python >= 3.8。`Arm` 类用于编写不经修改即可在电脑和 reCamera 上运行的短程序（设备上尚未运行过）（见[编写自己的程序](#编写自己的程序)），底层是 armd 协议客户端和检测接口。
- `rebot_companion`（SDK）：rebot-armd 客户端（从 `rebot` 重新导出）（REST 读取、WebSocket 控制租约、关节与笛卡尔动作）、reCamera ArUco 触发客户端、从相机 H.264 流截取 JPEG 快照、B601-DM 运动学、手眼标定、确定性抓放流水线。
- `rebot-mcp`：stdio [MCP](https://modelcontextprotocol.io) 服务器，把机械臂、快照和检测作为工具提供给各类 AI Agent。

## 核心特性

- **面向 AI Agent 的 stdio MCP 服务器（`rebot-mcp`）**：**默认 42 个工具**（加 `--allow-clear-fault` 和 `--allow-safety-config` 最多 **45** 个；`--read-only` 模式下 **18 个**不需要租约的工具：从不获取控制租约，包括 `detect` 推理触发、`grasp_dry_run` 和 `e_stop`，因此并非全部是只读查询）。覆盖状态与环境信息、快照、检测、不需要租约的 `grasp_dry_run`、单视角/多视角物体测量、运动、夹爪、停止、命名位姿、放置、序列/轨迹、禁入区、故障恢复、碰撞保护、安全说明、调试电机扫描、沙箱包、real2sim 场景构建与检查和板载策略运行。可用于支持 stdio 服务器的 MCP 客户端；端到端测试使用 Python `mcp` 客户端连接真机。运动、获取租约和写入默认只对 `mock`/`sim` follower 开放，除非传入 `--allow-real-arm`；清除故障和从驾驶舱接管默认关闭，需启动时显式开启（见 [MCP 服务器](#mcp-服务器agent-控制)）。
- **手眼标定**：眼在手外（闭式 Horn 点配准）与眼在手上（Park & Martin $AX=XB$），测试中与 OpenCV `CALIB_HAND_EYE_PARK` 交叉对比。精度仅在合成数据上验证，尚未在真机上实测。
- **两阶段**：阶段 1 由 Agent 编排工具；阶段 2 为不依赖大模型的本地确定性抓放流水线。
- **运动学**：完整 URDF 正运动学（测试中与独立 URDF 解析器相差 0.1 mm 以内）及 B601-DM 平面解析逆运动学。
- **reCamera 接入**：`rebot_companion` 和 MCP 服务器在主机上运行；仅依赖标准库的 `rebot` 包也用于在相机上运行（尚未在设备上运行过）。支持按需触发检测（ArUco 标记 6-DoF 位姿、YOLO 2D 框），以及在主机端从相机 H.264 流解码 JPEG 快照。

> 本软件会驱动真实的机械臂。运行任何会动的代码之前，先阅读[安全](#安全)。

---

## 目录

- [核心特性](#核心特性)
- [架构](#架构)
- [硬件与软件要求](#硬件与软件要求)
- [安装](#安装)
- [快速上手](#快速上手)
- [编写自己的程序](#编写自己的程序)
- [项目结构](#项目结构)
- [拓扑](#拓扑)
- [机械臂控制](#机械臂控制)
- [MCP 服务器（agent 控制）](#mcp-服务器agent-控制)
- [手眼标定](#手眼标定)
- [夹爪标定](#夹爪标定)
- [相机内参](#相机内参)
- [录制 LeRobot 数据集](#录制-lerobot-数据集)
- [示教：序列与设备端录制](#示教序列与设备端录制)
- [运行学习策略](#运行学习策略)
- [示例](#示例)
- [安全](#安全)
- [开发](#开发)
- [致谢](#致谢)
- [许可证](#许可证)

---

## 架构

```text
┌────────────────────────────────────────────────────────────┐
│ 上位机：rebot-companion (Python)                            │
│  阶段 1：agent / 脚本编排 (rebot-mcp, 示例 03)              │
│  阶段 2：确定性流水线 (pipeline.py, 示例 04)                │
└───────────────────────────┬────────────────────────────────┘
                            │ HTTP / WebSocket
                            ▼
┌──────────────────────────────┬─────────────────────────────┐
│ rebot-armd（机械臂守护进程） │ reCamera 服务               │
│ REST + WS 租约   :8765       │ rebot-vision HTTP    :8090  │
│ 动作、限位、看门狗           │ H.264 WebSocket      :8001  │
│ 检测 API /api/v1/...         │ RTSP /live0          :8554  │
└──────────────────────────────┴─────────────────────────────┘
```

SDK 不在相机上运行。相机和 armd 提供单一用途的接口：

- `POST /api/trigger`（rebot-vision，:8090）：执行一次检测，返回标记位姿
  （`x, y, z, roll, pitch, yaw`）。
- `ws://<host>:8001/`：H.264 视频流；`rebot_companion.snapshot` 解码一个 IDR 帧为 JPEG。
- `rtsp://<host>:8554/live0`（1280x720）：内参标定工具使用。
- 设备上没有 HTTP 快照接口（`:80/snapshot.jpg` 会重定向到 supervisor 界面）。
  `ReCameraClient.get_snapshot()` 只有在显式传入 `snapshot_url=` 时才可用。
- armd 上的 `/api/v1/detection/*`：目标检测（`detect` / `snapshot_annotated` 工具）。

两个阶段：

- **阶段 1**：agent（通过 `rebot-mcp`）或上位机脚本调用上述接口，并决定下一步动作。
- **阶段 2**：标定、位姿和抓取参数确定后，`DeterministicPickPlacePipeline` 在不依赖 LLM 的情况下
  执行整个循环：触发、坐标变换、工作空间检查、在租约内运动。

---

## 硬件与软件要求

硬件：

- reBot B601-DM 机械臂（armd 使用 7 关节向量：J1..J6，夹爪为下标 6）。
- Seeed reCamera。默认配置假定 USB 网络地址为 `192.168.42.1`。
- 手眼标定和抓放流水线需要一个 ArUco 标记：贴在夹爪上（eye-to-hand）或固定在场景中（eye-in-hand）。

设备端软件：

- rebot-armd，可通过 HTTP/WebSocket 访问（默认端口 8765）。笛卡尔运动、夹爪和动作状态功能需要
  提供 `/api/v1/action/*` 且在 observation 中报告 `action` 的 armd 版本；`home` / `park` 在旧版本上也可用。
- reCamera 上的 `rebot-vision`，用于标记触发（包含在 `rebot-teleop` 安装包内，与 rebot-armd 一起安装，无需另装相机应用）。相机自带的 aruco-detector 也可使用：触发请求需要 JSON body（aruco-detector >= 0.1.3
  否则返回 `415`；SDK 会发送 JSON body），畸变参数需要 aruco-detector >= 0.1.1。
- SenseCraft 方案 `rebot_agent_arm` 安装 `rebot-teleop`、本 MCP 服务器并运行标定验证步骤。
- reCamera 上的 `rebot`（该包在设备上以 Python 3.8 为目标）不从本项目的 wheel 安装（wheel 要求
  Python >= 3.10）。用 `REBOT_SDK_DIR=<rebot-companion 检出目录>` 构建的 rebot-teleop deb 把 `rebot/`
  目录装到 `/usr/share/rebot-teleop/python`，其程序运行器把该目录加入 `PYTHONPATH`。没有该目录时，
  把 `rebot/` 目录复制到程序的 `main.py` 旁边。

上位机：

- `rebot_companion` 与 MCP 服务器需要 Python >= 3.10 和 [uv](https://docs.astral.sh/uv/)。
  单独使用 `rebot` 包只需 Python >= 3.8，不需要第三方包。
- 快照：PyAV（在 `agent` extra 中）或 `PATH` 上的 `ffmpeg`。
- 可选：Node.js，仅用于重新生成测试用的 JS 参考值。

---

## 安装

```bash
git clone https://github.com/Seeed-Solution/rebot-companion
cd rebot-companion
uv sync                      # 仅 SDK
uv sync --extra agent        # + MCP 服务器：mcp 2.x、av、pillow
uv sync --extra calib        # + OpenCV，用于 tools/calibrate_intrinsics.py
uv sync --extra record       # + PyAV、pyarrow，用于 rebot-record
uv sync --extra policy       # + PyAV、pyarrow，用于 rebot-policy（学习策略见“运行学习策略”）
uv sync --extra onnx         # + onnxruntime，无需 PyTorch/LeRobot 即可执行 ONNX 策略
uv sync --all-extras         # 全部（开发用）
```

| Extra | 包 | 用途 |
|---|---|---|
| `agent` | `mcp>=2.3,<3`、`av>=12`、`pillow>=10` | `rebot-mcp`、PyAV 解码快照、带检测框的快照 |
| `calib` | `opencv-python-headless>=4.8,<5` | 相机内参工具 |
| `record` | `av>=12`、`pyarrow>=14` | `rebot-record`（LeRobot 数据集录制） |
| `policy` | `av>=12`、`pyarrow>=14` | `rebot-policy`（相机、脚本策略）；torch 和 lerobot 需另行安装 |
| `onnx` | `onnxruntime>=1.18` | `rebot-policy --policy onnx:<dir>` 与 `rebot-scene` ONNX 策略校验 |

测试在 `uv.lock` 锁定的版本上运行（例如 mcp 2.3.0）。

---

## 快速上手

连接 armd、读取状态、截取快照、做一次小幅运动并停靠。用
`uv run --extra agent python quickstart.py` 运行。保持机械臂工作范围内无人无物。

```python
from rebot_companion import ArmdClient
from rebot_companion.snapshot import snapshot_once

arm = ArmdClient("http://192.168.42.1:8765")

# 1. 状态（REST，不需要租约）。MCP 工具 get_state 返回相同数据，另加上位机 FK 位姿。
obs = arm.get_observation()
print(obs.safety_state, obs.is_torqued, [round(q, 3) for q in obs.positions])

# 2. 快照：等待相机流上的下一个 IDR 帧（超时 6 s）。
snap = snapshot_once("ws://192.168.42.1:8001/", max_width=800)
open("snapshot.jpg", "wb").write(snap.jpeg)

# 3. 在控制租约内小幅运动并停靠（每 150 ms 心跳）。
with arm.session() as s:
    s.torque(True)
    s.home_action()
    s.move_relative("base", (0.0, 0.0, 0.02))  # 基座坐标系上移 2 cm；需要动作 API
    s.park_action()  # 回到休息位，然后关闭力矩
```

这段代码的机械臂部分在测试使用的 fake armd（`tests/fake_armd.py`）上验证过，未在硬件上验证。
没有动作 API 时，改用关节空间调用：`s.home()`、`s.move_to(q, duration=2.0)`、`s.unload()`
（见[机械臂控制](#机械臂控制)）。

---

## 编写自己的程序

`rebot` 是 SDK 中供用户脚本使用的部分，只导入 Python 标准库，因此同一份脚本可以在电脑上
（通过网络控制机械臂）和 reCamera 上（`127.0.0.1`）运行。

```python
from rebot import Arm

with Arm() as arm:  # $REBOT_HOST，未设置时为 127.0.0.1；获取控制权并上力矩
    arm.home()
    for obj in arm.detect("cup"):  # 检测结果按分数从高到低：label、score、box_norm
        if arm.grasp(obj).holding:
            arm.move_to((0.25, -0.15, 0.15))  # 米，机械臂基座坐标系（x 向前、y 向左、z 向上）
            arm.gripper_open()
        break
# 离开 with 块时停靠机械臂（关闭力矩）并释放控制权，
# 出错或 Ctrl+C 时也一样。
```

在电脑上运行（`rebot/` 文件夹与脚本放在同一目录，或用 `uv sync` 安装本包）：

```bash
REBOT_HOST=192.168.42.1 python3 main.py
```

在 reCamera 上运行：把 `rebot/` 文件夹和脚本复制到设备上，用设备的 `python3` 运行：

```bash
scp -r rebot main.py <user>@192.168.42.1:~/arm/
ssh <user>@192.168.42.1 'cd ~/arm && python3 main.py'
```

| 方法 | 作用 |
|---|---|
| `Arm(host=None, port=None, enable=True, park_on_exit=True, force=False, obs_hz=10, handle_sigterm=True, operator_token=None, allow_insecure_operator_auth=None, operator_pin=None)` | 连接、获取控制租约、上力矩；`operator_token` 默认取 `$REBOT_OPERATOR_TOKEN`，`operator_pin` 默认取 `$REBOT_OPERATOR_PIN` |
| `unlock(pin=None)`（别名 `unlock_operator`）、`lock()`（别名 `lock_operator`）、`auth_status()` | armd 上的操作员会话（见[操作员 PIN](#操作员-pin)） |
| `home()`、`park()` | 回零位；回休息位并关闭力矩（下一次运动会重新上力矩） |
| `move_to(xyz, rpy=None, speed=None)` | 夹爪直线运动到目标；`rpy` 单位为弧度，`speed` 单位为 m/s |
| `move_relative(dx, dy, dz, frame="base", droll, dpitch, dyaw, speed)` | 在 `base`、`tool` 或 `camera` 坐标系中相对运动 |
| `move_joints(positions, duration=None)` | 关节空间运动（7 个值，弧度） |
| `gripper_open()`、`gripper_close()`、`gripper_move(fraction)` | 夹爪；`gripper_close().holding` 表示是否夹住物体 |
| `gripper_zero_check(store_offset=False, threshold_rad=0.10)` | 机械零位检查；结果带 `stop_rad`、`offset_rad`、`pass_`（`.passed`） |
| `gripper_calibration()`、`set_gripper_calibration(points, offset_rad=None)` | 读取标定（GET）；写入开度表与零位偏差（WS） |
| `detect(label=None, pipelines=("yolo",), min_score=0.3)` | 经 armd 运行一次检测，返回检测列表（支持 OBB 字段 `angle_deg`、`angle_conf`、`grasp_width_px`、`obb_corners_norm`、`mask_focus`） |
| `grasp(detection, task=None, measure=None, strategy=None, evidence=None, pose_preferences=None, budget_ms=None)` 或 `grasp("cup", box=(x0, y0, x1, y1), ...)` | armd 的抓取动作；结果中的 `.holding`；`task` 指定 armd 中保存的抓取任务（能力 `grasp_tasks`）；`measure` 转发多视角测量（能力 `grasp_multiview_evidence`）；`strategy="adaptive"` 执行自适应 6-DOF 抓取（能力 `grasp_select_exec`；省略 `strategy` 时若 `task` 已指定规划器则沿用该规划器，否则默认 `top_down`/`"legacy"`；同时显式传入 `task` 和 `strategy` 时，一致则接受、冲突返回 `INVALID_COMMAND`；不自动重试） |
| `grasp_dry_run(detection, task=None, measure=None, strategy=None, evidence=None, pose_preferences=None, budget_ms=None)` / `grasp_dry_run_detail(...)` | 检查目标抓取可达性，不产生运动且无需租约（`grasp_dry_run_detail` 返回完整响应字典）；不支持的任务返回 `(False, "TASK_UNSUPPORTED", reason)`；`strategy="adaptive"` 需要能力 `grasp_select` |
| `grasp_any(label=None, min_score=0.3, max_candidates=5, task=None, strategy=None, evidence=None, pose_preferences=None, budget_ms=None)` | 检测物体、按得分顺序 dry-run，抓取首个可达目标；`TASK_UNSUPPORTED` 只抛出一次 `ActionFailed`；`strategy="adaptive"` 需要能力 `grasp_select` 和 `grasp_select_exec` |
| `measure(label=None, min_score=0.3)` | 在当前位姿用 armd 的深度模型做单视角尺寸估计；不运动，不需要租约 |
| `measure_multiview(label=None, target=None, views=None, baseline_m=0.08, speed_scale=0.3, return_to_start=True, min_score=0.3, timeout=None, motion=None, axes=None, debug=False, pose_refine=None, settle_min_s=None)` | **会移动机械臂**，到物体周围 2..5 个视点位姿，三角测量物体尺寸和位置（能力 `measure_multiview`）；见 [AGENTS.md](AGENTS.md#measuring-objects) |
| `state()` | 最新 observation（`positions`、`safety_state`、`is_torqued`、`fault` 等） |
| `poses()`、`save_pose(name)`、`delete_pose(name)`、`move_to_pose(name, speed_scale=1.0)` | 保存在 armd 中的命名位姿 |
| `place(pose=None, position=None, rpy=None, approach_height_m=0.08, release=True, retreat=True, speed_scale=1.0)` | 放下手中物体：抬升、接近、下降、张开、撤离（能力 `place`） |
| `stop()`、`e_stop()` | 停止并保持（不锁存；`/api/v1/motion/stop`，与 Web 驾驶舱的 Stop 按钮相同）；锁存急停 |
| `wait_until_clear(timeout_s=10)` | 动作因 `COLLISION` 失败后：阻塞到机械臂自行恢复（能力 `collision_guard`） |
| `set_collision_guard(enabled=None, sensitivity=None)`、`collision_guard()` | 开关碰撞保护、设置 `"low"`/`"medium"`/`"high"`、读取配置（能力 `collision_guard`） |
| `recover(max_attempts=1)` | 清除 armd 标记为可恢复的故障，然后上力矩 |
| `guard(timeout_s)`、`feed()` | 主循环不再调用 `feed()` 时释放控制权 |
| `sequences()`、`save_sequence(name, steps)`、`run_sequence(name, repeat=1, record=None)`、`record(dataset, task)`、`episodes(dataset)` | 序列、设备端录制与轨迹（能力 `teach`；见[示教](#示教序列与设备端录制)） |

起点：`examples/templates/sort_by_label.py`（YOLO 检测、抓取、按标签放入对应料框）和
`examples/templates/demo_wave.py`（依次访问三个示教位姿）。用 AI 助手构建程序时见
[AGENTS.md](AGENTS.md)（流程、API 速查、安全规则、错误码；英文）。

行为：

- `Arm` 在主线程把 SIGTERM 转为 `SystemExit`（`handle_sigterm=False` 可关闭），设备上的应用运行器发出
  停止信号时，机械臂会收纳并释放控制权。
- 错误都是 `rebot.RebotError` 的子类，带 `.code` 和 `.message`，例如
  `IK_BRANCH_FLIP: target (0.9, 0, 0.1) needs the arm to flip its elbow; choose a closer or higher
  target (...)`（取自下文的集成测试输出）。
- `recover()` 只清除 observation 中 `fault.recoverable` 为 true 的故障（看门狗超时、控制周期超时、
  交接未稳定、J7 夹爪反馈过期）。急停、其他故障，以及不报告故障码的 armd 上的所有故障，都抛出 `ArmFaultError`；
  这些故障需要检查机械臂后在 Web 驾驶舱中清除。离开 `with` 块时也不会清除它们。停止或故障后机械臂保持当前位置；
  只有处于休息位时被接受的断力矩请求（或过温跳闸、进程退出）才会切断力矩。
- `guard(timeout_s)`：后台线程在 `timeout_s` 秒内没有调用 `feed()` 时释放租约。在 `Arm` 方法内部的
  时间不计入，上限为该调用自身的超时加 15 秒（运动用 `timeout` 或 60 秒，其他调用 30 秒）；调用方法不等于
  `feed()`，只轮询 `state()` 或 `detect()` 的循环仍须调用 `feed()`。之后由 armd 的租约看门狗处理机械臂，
  后续调用都抛出 `GuardTimeout`。
- 命名位姿、`move_to_pose`、`obs_hz` 和故障码需要报告 capabilities 版本 6（`poses`、`obs_rate`、
  `fault_codes`）的 armd。旧版 armd 上位姿相关方法抛出 `UnsupportedError`（`code == "UNSUPPORTED"`），
  不发送 `obs_hz`（armd 按每个控制周期推送），`recover()` 不清除故障。

### 操作员 PIN

rebot-armd 1.4.1（rc10 及以后）可以强制操作员 PIN。启用后，仅限操作员的调用在程序解锁前抛出
`OperatorRequired`（错误码 `OPERATOR_REQUIRED`）：`detect()`、`measure()` / `measure_multiview()`、`save_pose` / `delete_pose`、序列保存、
禁入区、碰撞保护与夹爪标定的写入、录制、轨迹导入，以及清除锁存的急停。

- PIN 在 reCamera 控制台设置：rebot-teleop 设置，分组 **Operator Access**。
- 脚本从 `REBOT_OPERATOR_PIN` 读取；`Arm()` 在第一次仅限操作员的调用时解锁，会话过期后再解锁一次。
  令牌只保存在内存中，SDK 不记录到日志。`lock()` 结束会话；只传给 `unlock(pin)` 的 PIN 随之丢弃，
  通过 `operator_pin` / `REBOT_OPERATOR_PIN` 配置的 PIN 仍按需解锁。
- 也可以用令牌代替 PIN：`REBOT_OPERATOR_TOKEN`（或 `operator_token=`）；`ArmdClient.unlock_operator(pin)`
  返回令牌。令牌和 PIN 共用同一个会话。
- SDK 不会通过明文 `http://` 把 PIN 或令牌发给 `127.0.0.1` / `localhost` 以外的主机，而是抛出
  `INSECURE_TRANSPORT`。在 PC 上通过 `http://192.168.42.1` 控制机械臂时，设置
  `REBOT_ALLOW_INSECURE_OPERATOR_AUTH=1`（或 `allow_insecure_operator_auth=True`）显式放行；此时 PIN
  和令牌以明文经过 USB 链路。设备上的程序使用 `127.0.0.1`，不需要放行。
- 不要把 PIN 写进脚本。

```bash
# PC 上，机械臂在 USB 链路上
REBOT_HOST=192.168.42.1 REBOT_ALLOW_INSECURE_OPERATOR_AUTH=1 REBOT_OPERATOR_PIN=<pin> python3 main.py
# 设备上
REBOT_OPERATOR_PIN=<pin> python3 main.py
```

验证情况：

- `import rebot` 不加载任何第三方模块（`numpy`、`httpx`、`websockets` 不出现在 `sys.modules` 中）。
  `rebot` 的单元测试（WebSocket 客户端、`Arm`、协议）在 CPython 3.8.20 和 3.13 上对进程内 fake armd
  通过；CI 在 3.8 上运行它们（任务 `stdlib-core`）。未检查 reCamera 上 `python3` 的版本，需为 3.8 或更高。
- `tests/test_integration_armd.py` 用从 rebot-armd `ad923df` 编译的 armd（`--follower mock`，B601-DM
  profile）驱动 `Arm`：连接、上力矩、`move_to`、`home`、`park`、释放、退出时停靠、错误信息。该 armd
  报告 capabilities 版本 5，因此版本 6 的功能只在 fake armd 上验证过。未在硬件上运行。

```bash
ARMD_BIN=/path/to/armd ARMD_PROFILE=/path/to/rebot-b601dm.json uv run pytest tests/test_integration_armd.py -s
```

---

## 项目结构

```text
rebot-companion/
├── pyproject.toml              # uv 项目；extras：[agent] = MCP 服务器，[calib] = OpenCV
├── rebot/                      # 机械臂控制核心，仅标准库（Python >= 3.8）
│   ├── arm.py                  # 用户程序使用的 Arm 类
│   ├── client.py               # rebot-armd 客户端（REST 读取 + WebSocket 租约会话 + 动作）
│   ├── detection.py            # 经 armd 检测代理获取检测结果
│   ├── errors.py               # RebotError 及其子类
│   ├── teach.py                # 序列步骤辅助函数、SequenceResult、Recording（能力 teach）
│   ├── _ws.py                  # 最小 RFC 6455 WebSocket 客户端
│   └── _http.py                # 基于 urllib 的 JSON 请求
├── rebot_companion/            # SDK（numpy / scipy）
│   ├── arm_client.py           # 重新导出 rebot.client
│   ├── camera_client.py        # reCamera rebot-vision / aruco-detector 客户端（触发 / 最新结果）
│   ├── snapshot.py             # 从 H.264 流截取 JPEG 快照 + 检测框叠加
│   ├── lerobot_recorder.py     # LeRobot v3.0 数据集录制（rebot-record）
│   ├── dataset_cli.py          # 设备轨迹 <-> LeRobot v3.0 导出 / 推送（rebot-dataset）
│   ├── policy_runner.py        # LeRobot / 脚本策略 -> armd servo 流（rebot-policy）
│   ├── mcp_server.py           # stdio MCP 服务器（rebot-mcp）
│   ├── kinematics.py           # B601-DM FK（完整 URDF 链）与平面 FK/IK（Web 驾驶舱移植）
│   ├── ik.py                   # IK 适配器：基座系位姿 -> armd 7 关节向量（含夹爪）
│   ├── transforms.py           # SE(3) 变换，欧拉角 ZYX 约定
│   ├── calibration.py          # 手眼标定：点配准 + AX=XB
│   └── pipeline.py             # 阶段 2 确定性抓放
├── examples/                   # 见「示例」
├── tools/
│   ├── calibrate_intrinsics.py # 相机内参 + 畸变（OpenCV）
│   └── gen_web_fixtures.mjs    # 重新生成测试用的 JS 参考值
└── tests/
```

---

## 拓扑

```mermaid
flowchart LR
    subgraph Bench["工位"]
        CAM["reCamera (SG2002)<br/>rebot-vision HTTP :8090<br/>H.264 WS :8001, RTSP :8554"]
        ARMD["rebot-armd<br/>REST/WS :8765, Web 驾驶舱"]
        ARM["reBot B601-DM 机械臂"]
    end
    PC["上位机<br/>rebot-companion / rebot-mcp"]
    ARMD -- "电机总线" --> ARM
    CAM -. "观察标记 / 场景" .-> ARM
    PC -- "http://192.168.42.1:8090<br/>/api/trigger, /api/results/latest" --> CAM
    PC -- "ws://192.168.42.1:8001/（快照）<br/>rtsp://192.168.42.1:8554/live0（内参）" --> CAM
    PC -- "http://&lt;armd-host&gt;:8765<br/>/api/v1/observation, WS 租约, 检测" --> ARMD
```

默认地址：

| 组件 | `rebot-mcp` 默认值 | 示例默认值 |
|---|---|---|
| rebot-armd | `http://192.168.42.1:8765`（armd 运行在 reCamera 上） | `http://127.0.0.1:8765`（用 `--arm-url` 指定） |
| 相机 H.264 流 | `ws://192.168.42.1:8001/` | — |
| rebot-vision（`:8090`） | — | `http://192.168.42.1:8090` |

---

## 机械臂控制

rebot-armd 只接受持有控制租约的 WebSocket 连接发出的执行器命令；REST 的 `motion/*`、力矩和
`clear_fault` 返回 `LEASE_REQUIRED`。

- 无需租约读取状态：`ArmdClient.get_observation()` / `ArmdClient.get_schema()`。
- 在 `with arm.session() as s:` 内运动（获取租约，每 150 ms 心跳；armd 默认租约超时 2500 ms）：
  `s.torque(True)`、`s.home()`、`s.move_to(q, duration=2.0)`（阻塞直到到位）、
  `s.servo_stream(frames, rate_hz=50)`、`s.unload()`。
- `ArmdClient.e_stop()` 不需要租约。
- 租约过期时如果机械臂仍有力矩，由 armd 的看门狗处理。在本 README 核对的 rebot-armd 源码
  （commit `5aba3d5`）中：机械臂状态正常且有休息位时，停靠并关闭力矩；否则保持力矩原地锁定，
  并锁存 `Fault(WatchdogTimeout)`。旧版 armd 只做原地锁定并锁存故障。结束时调用 `s.unload()`；
  出现故障后先 `s.clear_fault()` 再 `s.torque(True)`。
- 安全退出：`arm.session(safe_exit="error")`（默认）在 `with` 块抛出异常（包括 Ctrl-C）时卸载
  有力矩的机械臂：清除 Fault、重新使能、`unload(wait=True)`（受 `safe_exit_timeout` 30 s 限制），
  然后释放租约。`safe_exit="always"` 在正常退出时也这样做；`"off"` 只释放租约。结果在
  `s.safe_exit_outcome`（`unloaded`、`not_needed`、`unsupported`、`estop`、`no_lease`、`failed`）。
  已锁存的 EStop 不会被清除。armd 没有休息位配置时，`unload` 返回 `UNSUPPORTED`，结果为
  `unsupported`，机械臂保持力矩。
- 机械臂未稳定在休息位时，armd 拒绝 `s.torque(False)`（`ARM_NOT_AT_RESTING_POSE`）；请使用 `s.unload()`。
- 卸载运动后 armd 报告 `Armed` 且力矩仍开启（切力矩失败）时，`s.unload()` 立即抛出 `UnloadFailed`。
  `s.unload(wait=False)` 之后关闭会话会先等待卸载完成，因为释放租约会让 armd 取消卸载。
- 伺服：`servo_stream()` 需要 `rate_hz >= 10`（armd 在最后一帧 200 ms 后丢弃流）。与指令位置相差超过
  0.35 rad 的帧会被 armd 静默丢弃（夹爪除外）；`servo()` 遇到这样的步长会抛出 `ServoJumpError`，不会发送。
- `force=True` 抢占之后，armd 在一段短暂的稳定期内以 `HANDOVER_SETTLING` 拒绝运动。
- 动作（armd 提供 `/api/v1/action/*` 时）：`s.move_pose(xyz, rpy=None | quat=None)`（`end_link`
  的笛卡尔直线运动；`move_to` 仍是关节空间运动）、`s.move_relative(frame, d, dyaw=, dpitch=, droll=)`、
  `s.gripper("open" | "close" | "move", fraction=)`、`s.home_action()`、`s.park_action()`，或
  `s.action(path, body)`。每个调用阻塞到 `observation.action` 中与 ack 的 `action_id` 对应的动作结束，
  返回 `ActionResult`；`failed` / `cancelled` 抛出 `ActionFailed(code)`。默认超时为
  `2 * expected_duration_s + 5` s，上限 60 s；超时后发送 `stop` 并抛出 `MotionTimeout`。
  armd 没有这些字段时，`ArmStatus.commanded_positions` 和 `ArmStatus.action` 为空 / None。

```python
from rebot_companion import ArmdClient

arm = ArmdClient("http://127.0.0.1:8765")
with arm.session() as s:
    s.torque(True)
    target = list(s.home().positions)  # 保留 home 的 J6 (pi/2) 和夹爪
    target[0] += 0.2  # J1 相对 home +0.2 rad
    s.move_to(target, duration=2.0)
    s.unload()  # 释放租约前停靠并关闭力矩
```

标记触发（`ReCameraClient`）：`trigger()` 发送 JSON body；返回 `415` 时抛出 `CameraError`。
HTTP 超时或回复 `success: false` 时抛出 `CameraTriggerTimeout`；空列表表示画面中没有标记。
没有 `pose` 的标记会被跳过。

---

## MCP 服务器（agent 控制）

`rebot_companion/mcp_server.py` 是 stdio MCP 服务器，需要 `agent` extra。

```bash
uv run --directory /path/to/rebot-companion --extra agent rebot-mcp \
  --armd http://192.168.42.1:8765 --camera-ws ws://192.168.42.1:8001/ \
  [--client-id rebot-mcp] [--no-auto-lease] [--read-only] [--sim-only] [--allow-real-arm] \
  [--decoder auto|pyav|ffmpeg] [--sandbox-pack-root DIR] \
  [--allow-clear-fault] [--allow-preempt] [--allow-safety-config] [--log-level INFO]
```

### 接入 AI Agent 客户端

#### 通用 MCP 客户端配置（使用 `mcpServers` 字段的客户端，如 Claude Desktop 的 `claude_desktop_config.json`、Cursor、Windsurf）

在 Agent 的 MCP 配置文件中的 `mcpServers` 字段中添加：

```json
{
  "mcpServers": {
    "rebot": {
      "command": "uv",
      "args": [
        "run",
        "--directory", "/path/to/rebot-companion",
        "--extra", "agent",
        "rebot-mcp",
        "--armd", "http://192.168.42.1:8765"
      ]
    }
  }
}
```

相机流默认 `ws://192.168.42.1:8001/`；reCamera 地址不同时加 `"--camera-ws", "ws://<host>:8001/"`。配置格式不同的客户端（如 OpenCode）按其自身格式填写同样的命令和参数。

#### Claude Code 命令行添加

```bash
claude mcp add rebot -- uv run --directory /path/to/rebot-companion --extra agent rebot-mcp \
  --armd http://192.168.42.1:8765
```

日志输出到 stderr；stdout 是 MCP 通道。

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--armd` | `http://192.168.42.1:8765` | rebot-armd 地址（机械臂和检测 API） |
| `--camera-ws` | `ws://192.168.42.1:8001/` | 用于快照的相机 H.264 流 |
| `--client-id` | `rebot-mcp` | 其他客户端看到的租约名称 |
| `--no-auto-lease` | 关 | 在 `take_control` 之前不获取租约 |
| `--read-only` | **关** | 只注册 18 个不需要租约的工具（从不获取控制租约；包括 `detect` 推理触发、`grasp_dry_run` 和 `e_stop`，并非全部是只读查询）（优先级最高） |
| `--sim-only` | **关** | 除非 `safety_describe.device.follower` 为 `mock` 或 `sim`，拒绝运动、力矩、租约、配置写入（包括 `save_pose`）以及沙箱上传/激活（覆盖 `--allow-real-arm`） |
| `--allow-real-arm` | **关** | 在真实或未知 follower 上允许运动、租约和写入工具（被 `--read-only` 和 `--sim-only` 覆盖） |
| `--decoder` | `auto` | `pyav`、`ffmpeg`，或 `auto`（已安装 PyAV 时用 PyAV） |
| `--sandbox-pack-root` | `[]` | 允许 `pack_dir` 上传的上位机根目录；可重复（也读取 `REBOT_MCP_PACK_ROOTS`） |
| `--allow-clear-fault` | **关** | 增加 `clear_fault` 工具（`--read-only` 下忽略） |
| `--allow-preempt` | **关** | 给 `take_control` 增加 `force` 参数（从 Web 驾驶舱抢占控制；`--read-only` 下忽略） |
| `--allow-safety-config` | **关** | 增加 `set_keepout` 和 `set_collision_guard` 工具（默认：禁入区与碰撞保护为只读；`--read-only` 下忽略） |
| `--operator-token` | `None` | 受保护命令使用的操作员令牌（或 `REBOT_OPERATOR_TOKEN`） |
| `--operator-pin` | `None` | 操作员 PIN，仅限操作员的调用按需解锁（或 `REBOT_OPERATOR_PIN`，推荐：命令行参数会出现在进程列表中） |
| `--allow-insecure-auth` | `None` | 允许通过明文非回环 `http://` / `ws://` 发送操作员凭据（`--armd http://192.168.42.1:8765` 配合 PIN 或令牌时需要） |

工具：

| 工具 | 输入 | 结果 |
|---|---|---|
| `get_state` | — | 安全状态、故障、力矩、租约、关节（位置 / 指令 / 速度 / 力矩 / 温度）、当前末端的 `tcp`（armd `obs.tcp`，否则用 observation schema 中 `active_tool.tcp_offset_m` 做上位机 FK；`xyz_m`、`rpy_deg`、`quat` [w,x,y,z]；未知时为 null）、夹爪、最近的 `action`、`epoch_id`、`environment: {follower, is_sim, sandbox_mode, profile_id}`。不需要租约 |
| `snapshot` | `max_width`（800，64..1920）、`quality`（80，10..95） | JPEG 图像 + JSON `{width, height, device_ts_ms, age_ms}` |
| `snapshot_annotated` | `min_score`（0.3）、`max_width`、`quality` | 叠加最新检测框的 JPEG + JSON `{detections, det_frame_id, det_age_vs_frame_ms, note?}` |
| `detect` | `wait_ms`（2500，0..5000）、`min_score`（0.3）、`pipelines`（`yolo` / `aruco` / `both`，默认 both） | `{frame_id, ts_ms, pipelines, count, detections[{label, score, box_norm, center_norm, track_id, angle_deg?, angle_conf?, grasp_width_px?, obb_corners_norm?, mask_focus?}]}`；检测程序报告 `per_request_pipelines` 时（rebot-vision >= 1.3，感知接口版本 2）以 `{"pipelines": [...]}` 调用 `POST /api/v1/detection/trigger`；旧版检测程序运行其当前模式，结果中的 `pipelines` 为 null；返回 404 时：开启推理 → `latest` → 关闭（仅当推理是本次开启的） |
| `grasp_dry_run` | `label`、`box_norm`（`[x0, y0, x1, y1]`），可选 `frame_id`、`ts_ms`、`task`、`timeout_s`、`strategy`（`legacy`/`adaptive`）、`evidence`、`pose_preferences`、`budget_ms` | 经免租约 REST `POST /api/v1/action/grasp`（`dry_run: true`）检查可达性；省略 `strategy` 时若 `task` 已指定规划器则沿用该规划器，否则默认 `top_down`/`legacy`；同时显式传入 `task` 和 `strategy` 时，一致则接受、冲突返回 `INVALID_COMMAND`；legacy/top_down 返回 `{reachable, code, message}`，`strategy="adaptive"`（能力 `grasp_select`）返回 `outcome`、`failing_phase`、`pregrasp_mode`、`expected_duration_s`、`selected_candidate`、`margins`、`search`（`search.budget_ms`）、`grasp_selection`、`legacy` 及可选的服务端已验证 `hint`；`--read-only` 下可用，真实机械臂上不需要 `--allow-real-arm`。可选的 `task` 需要能力 `grasp_tasks` |
| `measure_objects` | 可选 `label`、`min_score`（0.3） | 单视角深度模型尺寸估计（`{frame_id, table_fit, objects, reasons, note}`）；不运动，不需要租约（`--read-only` 下可用） |
| `measure_objects_multiview` | 可选 `label`、`box_norm`、`frame_id`、`min_score`（0.3）、`views`（3，2..5）、`baseline_m`（0.08，0.03..0.12）、`speed_scale`（0.3，0.1..0.5）、`return_to_start`、`motion`（`orbit` / `translate`）、`axes`（`x` / `xy`）、`pose_refine`（`auto` / `aruco` / `off`）、`settle_min_s`（armd 默认 1.0，0.5..3.0；仅在给出时发送）、`timeout_s` | **会移动机械臂**，绕物体运动并三角测量尺寸（`measurement`，armd 1.5.0 起带 `timing`、`settle_min_s`、`camera_hold`、`frame_source`、`pose_refine`，否则为 null）；机械臂在某个视点不能保持静止时以 `NOT_SETTLED` / `MOVED` 失败；能力 `measure_multiview` |
| `move_to` | `x, y, z`（m）、`roll_deg/pitch_deg/yaw_deg` 或 `quat`、`speed_mps`（≤ 0.15，默认 0.05）、`timeout_s`（≤ 60） | `{action_id, state, settled, tcp_after, duration_s}`；`end_link` 直线运动；省略姿态 = 保持当前姿态 |
| `move_relative` | `frame`（`base`/`tool`/`camera`）、`dx/dy/dz`（每项 ≤ 0.30 m）、`dyaw_deg/dpitch_deg/droll_deg`（每项 ≤ 90）、`level`、`speed_mps` | 同 `move_to` |
| `gripper` | `command`（`open`/`close`/`move`）、`fraction`（0 闭合 .. 1 张开）、`grasp` | `{holding, gap_rad, torque_nm, fraction, state}` |
| `home` / `park` | — | 动作结果；`park` 结束于 Idle 且力矩关闭 |
| `stop` | — | `{state}`；在其他工具运动时也可执行 |
| `e_stop` | — | `{safety_state, epoch_id}`；不需要租约；始终可用，包括 `--read-only` |
| `enable` | — | 开启力矩 |
| `list_poses` | — | `{count, poses[{name, positions, tcp}]}`；不需要租约。需要 armd 能力 `poses` |
| `save_pose` | `name`（字母、数字、`_`、`-`；最长 64） | 以 `name` 保存当前关节位置，同名位姿被替换。会修改设备上保存的位姿。能力 `poses` |
| `move_to_pose` | `name`、`speed_scale`（0.1..1.0，默认 0.5） | 动作结果；关节空间运动。能力 `poses` |
| `place` | `pose` 或 `x, y, z`；`rpy_deg`、`approach_height_m`（0.08，0.02..0.30）、`release`、`retreat`、`speed_scale`（0.5）、`timeout_s` | 动作结果；抬升、接近、下降、张开、撤离。能力 `place` |
| `get_keepout` | — | `{boxes[{name, min_m, max_m}], source}`；不需要租约。能力 `keepout` |
| `set_keepout` | `boxes`（最多 16 个） | 替换运行时禁入区（`[]` 为清空）。会修改设备配置；仅在 `--allow-safety-config` 时列出。能力 `keepout` |
| `recover` | — | 清除 armd 标为可恢复的故障（`WATCHDOG_TIMEOUT`、`CONTROL_DEADLINE`、`HANDOVER_UNSETTLED`、`J7_FEEDBACK_STALE`）并重新开启力矩；其他故障和急停返回 `NOT_RECOVERABLE` 并保持锁定。能力 `fault_codes` |
| `collision_guard_status` | — | `{enabled, sensitivity, thresholds_nm}`；不需要租约。`get_state.collision` 显示进行中的碰撞停止。能力 `collision_guard` |
| `describe_safety` | — | 停止方式、故障（含 `recoverable`）、速度和关节限位、时序、`hardware.physical_estop`，以及一行 `summary`；不需要租约。能力 `safety_describe` |
| `motor_scan` | — | 只读调试电机身份与遥测扫描（不需要租约、不上力矩；带力矩或运动中返回 `MOTOR_SCAN_ARMED` 或 `MOTION_BUSY`；不支持扫描的驱动返回 `UNSUPPORTED`） |
| `set_collision_guard` | `enabled`、`sensitivity`（`low`/`medium`/`high`） | 开关碰撞保护和/或设置灵敏度。会修改设备配置；仅在 `--allow-safety-config` 时列出。能力 `collision_guard` |
| `list_sequences` | — | `{count, sequences[{id, name, description, steps, rev, max_speed_scale}]}`；不需要租约。能力 `teach` |
| `run_sequence` | `sequence`（名称或 id）、`repeat`（1..100）、`from_step`、`single_step`、`allow_stale`（false）、`record_dataset`、`record_task`、`timeout_s` | 动作结果 + `steps_seen`；失败时错误中带 `failed_step`。能力 `teach` |
| `list_episodes` | `dataset`、`limit`（50，1..500） | `{count, episodes[{id, dataset, task, source, outcome, duration_s, frames, stale, ...}]}`；不需要租约。能力 `teach` |
| `clear_fault` | — | 清除 EStop 或 Fault；仅在 `--allow-clear-fault` 时列出 |
| `take_control` | `force`（仅在 `--allow-preempt` 时） | 获取空闲租约；带 `--allow-preempt` 时，`force=true` 从 Web 驾驶舱抢占控制 |
| `release_control` | — | 释放租约；机械臂带力矩时，armd 看门狗会将其收纳 |
| `sandbox_catalog` | — | 列出服务器上的场景、末端、策略、当前模式和内置本地包；不需要租约 |
| `sandbox_status` | — | 当前沙箱模式、激活的场景/末端/策略 ID、任务阶段、I/O 和策略状态；不需要租约 |
| `upload_sandbox_pack` | `kind`、`pack_dir` 或 `files`，可选 `pack_id` | 校验场景/末端/策略包并上传到 armd 的沙箱存储 |
| `activate_sandbox` | `mode`（`none`/`wasm`/`sim`），可选 `scene`、`tool`、`policy`、`seed`、`auto_start_policy` | 在 armd 上激活沙箱仿真包 |
| `upload_scene_pack`、`upload_tool_pack` | `pack_dir`（位于 `--sandbox-pack-root` 下）或 `inline_files`（相对路径 → UTF-8 文本或 `base64:...`），可选 `pack_id` | 校验并上传场景包或末端包（MJCF + STL/OBJ；不支持 URDF；总计 ≤ 10 MiB，单个网格 ≤ 4 MiB，≤ 16 个网格，XML ≤ 512 KiB）；不需要租约 |
| `real2sim_scan_asset` | `input_mesh`、`output_root`（位于 `--sandbox-pack-root` 下），可选 `asset_id`、`unit`（`auto`/`mm`/`cm`/`m`）、`up_axis`、`mass_kg`、`material`、`semantic_label`、`max_faces`（10000）、`max_hulls`（8）、`collision`（`auto`/`coacd`/`convex_hull`）、`preserve_texture` | 网格或点云 → MuJoCo 资产目录（`visual.obj`、凸包碰撞体、`asset.json`）；需要 `real2sim` extra，否则返回 `UNSUPPORTED` |
| `real2sim_build_scene` | `output_dir`、`scene_spec` 或 `capture_bundle`，可选 `scene_id`、`asset_library_dir` | 把 SceneSpec 或 CaptureBundle 编译为 MuJoCo 场景包并校验 |
| `real2sim_inspect_bundle` | `bundle_path`，可选 `bev_output_path`（`--read-only` 下禁用）、`grid_step_m`（0.05） | 检查 `--sandbox-pack-root` 下的 CaptureBundle JSON（物体、标定帧、`table_check`、`robot_mount`、内参），可选拼接俯视度量 BEV PNG；不需要租约 |
| `real2sim_verify_scene` | `pack_dir`、`duration_s`（2.0）、`table_z`（0.0），可选 `render_dir` | 无界面 MuJoCo 稳定性检查（NaN/Inf、位移、速度、穿透桌面） |
| `policy_runtime_status` | — | 读取 armd 板载策略运行时的能力和实时执行状态；不需要租约 |
| `run_onboard_policy` | `policy_id`、`mode`（`shadow`/`live_sim`，默认 `shadow`）、`max_seconds`（10.0，≤ 300），可选 `fps` | 在 armd 上以 `shadow` 或 `live_sim` 模式运行已上传的策略 |
| `stop_onboard_policy` | — | 停止 armd 上正在运行的板载策略（`/api/v1/action/policy/stop`）；需要本 MCP 服务器持有控制租约（其他客户端持有控制时返回 `NO_LEASE`；不能停止其他客户端的运行） |

`save_pose` 会写入设备（位姿文件），默认已注册；`set_keepout` 和 `set_collision_guard` 默认隐藏，仅在传入 `--allow-safety-config` 时暴露。
需要能力的工具在 armd 版本较旧时返回 `UNSUPPORTED`，提示 "Update rebot-armd"。
`recover` 不会清除急停或 armd 标为不可恢复的故障（包括 `COLLISION` 故障），因此不需要 `--allow-clear-fault`。
`save_pose`、`set_keepout` 和 `set_collision_guard` 会写入设备，用户提出时才使用。

操作员 PIN：armd 强制 PIN 时，用 `--operator-pin` 或 `$REBOT_OPERATOR_PIN` 传给服务器（命令行参数会出现在
进程列表中）。服务器按需解锁；没有任何工具能解锁、上锁或显示 PIN。未提供时，仅限操作员的工具（`detect`、
`save_pose` 等）返回 `OPERATOR_REQUIRED`。连接 `http://192.168.42.1` 时还需 `--allow-insecure-auth`
（或 `REBOT_ALLOW_INSECURE_OPERATOR_AUTH=1`）；在设备上（`127.0.0.1`）不需要。

碰撞保护：开启后，接触会使 armd 停住机械臂并保持位置。运行中的动作以 `COLLISION` 失败，期间运动指令被 `COLLISION_HOLD` 拒绝，接触消失后机械臂自行恢复。一分钟内多次触发后，armd 锁定 `COLLISION` 故障，需要人在驾驶舱中清除。保护默认关闭，阈值是未标定的占位值（未在真机上实测）。两个示例模板用 `wait_until_clear()` 等待后重试该步骤一次。

表中的限制（速度 ≤ 0.15 m/s、步长 ≤ 0.30 m、旋转 ≤ 90 deg）由服务器的输入 schema 在调用到达 armd
之前检查；armd 另有自己的限制。

租约与安全规则：

- **模式优先级**：`--read-only` > `--sim-only` > `--allow-real-arm`。
  - `--read-only`：只注册 18 个不需要租约的工具（从不获取控制租约；包括 `detect` 推理触发、`grasp_dry_run` 和 `e_stop`，并非全部是只读查询）；启动、延迟加载和重连时都不获取租约；覆盖 `--allow-clear-fault`、`--allow-preempt`、`--allow-safety-config`、`--sim-only` 和 `--allow-real-arm`。
  - `--sim-only`：即使同时给出 `--allow-real-arm`，除非 `safety_describe.device.follower` 为 `mock` 或 `sim`，也拒绝运动、力矩、租约获取/抢占、配置写入（包括 `save_pose`）以及 `upload_sandbox_pack`/`activate_sandbox`。
  - 默认（不带 `--allow-real-arm`）：只有 `safety_describe.device.follower` 为 `mock` 或 `sim` 时才允许运动、获取租约和写入工具；真实或未知 follower 只能使用只读工具和 `e_stop`，不发出任何租约调用，并在启动、延迟加载、重连和工具调用时重新核对。`sandbox_mode`（`"wasm"` / `"sim"`）从不作为 follower 身份使用。
- 启动时服务器尝试以非 force 方式获取租约（`--read-only`、`--no-auto-lease` 或 follower 检查拒绝时跳过）。如果 Web 驾驶舱或其他客户端持有租约，服务器继续运行但
  不持有租约，执行器工具返回 `LEASE_BUSY`；每次执行器调用会重试一次非 force 获取。服务器不会自行发送
  `force=true`。
- 服务器持有租约期间，150 ms 心跳维持租约；驾驶舱的非 force 重试不会接管。
- 如果驾驶舱抢占（其确认按钮），工具返回 `LEASE_LOST`。服务器不会重新获取；只有通过 `take_control`
  才能恢复控制。
- **默认情况下 agent 不能从驾驶舱抢占控制、清除故障或修改安全配置**：`take_control` 没有 `force` 参数，
  `clear_fault` 不在工具列表中，`set_keepout` 与 `set_collision_guard` 默认隐藏（只读）。急停或故障后，错误提示会让 agent 请人在 Web 驾驶舱中清除。
  - `--allow-preempt` 增加 `take_control(force=true)`。服务器指令要求 agent 只在用户明确确认后使用。
    在 armd 冷却期内返回 `PREEMPT_COOLDOWN` 和 `remaining_ms`。
  - `--allow-clear-fault` 增加 `clear_fault` 工具。
  - `--allow-safety-config` 增加 `set_keepout` 和 `set_collision_guard` 工具。
- 驾驶舱在第一次控制输入时取得租约（打开页面时不取得），仅在力矩关闭时于 30 秒无输入后释放。没有驾驶舱持有租约时，
  `take_control` 无需 `force` 即可成功。力矩开启的驾驶舱会一直持有租约：用户在驾驶舱中关闭力矩（空闲 30 秒后释放租约），
  或服务器以 `--allow-preempt` 启动。服务器持有租约时，驾驶舱进入观察者模式并显示持有者（`--client-id` 标签）。
- `release_control` 之后，或使用 `--no-auto-lease` 时，工具返回 `NO_LEASE`，直到调用 `take_control`。
- 同一时间只运行一个运动工具；第二个调用返回 `BUSY`。`stop` 和 `e_stop` 随时可执行。
  MCP 客户端取消运动调用时，服务器发送 `stop`。
- 退出时会话释放租约；发生异常（包括 Ctrl-C）时 `safe_exit="error"` 先停靠机械臂。进程被强制结束时，
  由 armd 的租约看门狗处理（见[机械臂控制](#机械臂控制)）。

错误以 `isError` 结果返回，文本为 JSON `{code, message, hint, safety_state}`；错误码包括
`PERMISSION_DENIED`、`LEASE_BUSY`、`LEASE_LOST`、`NO_LEASE`、`ESTOP_ACTIVE`、`FAULT_ACTIVE`、`NOT_ARMED`、
`TORQUE_OFF_WOULD_DROP`、`ENABLE_FAILED`、`J7_FEEDBACK_STALE`、`CAN_TX_STALLED`、
`WORKSPACE_VIOLATION`、`IK_UNREACHABLE`、`IK_BRANCH_FLIP`、`MOTION_BUSY`、`MOTION_TIMEOUT`
（已发送 stop）、`TRACKING_STALL`、`STOPPED`、`SUPERSEDED`、`BUSY`、`CAMERA_UNAVAILABLE`、
`SNAPSHOT_TIMEOUT`、`DETECTOR_UNAVAILABLE`、`UNSUPPORTED`、`EXECUTOR_UNSUPPORTED`、
`OPERATOR_REQUIRED`、`INVALID_PIN`、`CONFIG_BUSY`，抓取相关的 `LIFT_TORQUE`、`INSUFFICIENT_EVIDENCE`、
`BUDGET_EXHAUSTED`、`TARGET_DISPLACED`、`NOT_HOLDING`、`DROPPED`、`GRASP_TIMEOUT`，序列相关的 `SEQUENCE_NOT_FOUND`、`SEQUENCE_REF_MISSING`、
`DATA_STALE`、`CALIBRATION_CHANGED`、`PLAN_STALE`、`IN_USE`、`RECORDER_BUSY`、`RECORDER_NOT_OWNER`。

快照等待相机流上的下一个 IDR 帧（默认超时 6 s），用 PyAV 解码；没有 PyAV 时用 `ffmpeg`。
检测框坐标按图像归一化；只有检测器输入与视频流宽高比相同时才正确（未在设备上验证）。

---

## 手眼标定

### 正运动学（B601-DM）

`rebot_companion.kinematics` 有两个模型，都在 URDF 基座坐标系下（x 向前、y 向左、z 向上，单位米 / 弧度）：

- 完整 FK，`tcp_pose(q)` / `tcp_pose_from_joints(positions)` / `calibration.gripper_pose(positions)`：
  `reBot-DevArm_gripper.urdf`（rebot-armd `assets/`，副本在 `tests/fixtures/`）中的 URDF 链
  `base_link` → `joint1`..`joint6` → `end_joint` → `end_link`。返回 SE(3) TCP 位姿，x 轴 = 工具轴。
  手眼标定使用此 FK，因此样本中 J5、J6 可以取任意值。测试将其与独立的 URDF 解析器对比：< 0.1 mm、< 0.01 deg。
- URDF joint5 = 腕部摆动（在停靠位、电机 J1..J5 = 0、J6 = pi/2 时轴竖直；+0.2 rad 使 TCP 沿 -y 移动约 36 mm），
  joint6 = 工具滚转（绕工具轴；TCP 位置不变）。Web 驾驶舱界面使用相同的标注（J5 腕摆，J6 滚转）。
- 电机 → URDF 映射：armd 下标 0..3 → URDF joint1..joint4，`model = (motor - offset) / sign`（Web
  `toModel` / `CFG.cart.sign` / `CFG.cart.off`，默认 sign `1,1,1,1`、offset `0`；与 Web 的
  `?iksign=` / `?ikoff=` 覆盖参数相同；向导接受 `--iksign` / `--ikoff`）。下标 4 → joint5，1:1；下标 5 →
  joint6，URDF joint6 = 电机 − pi/2（`kinematics.JointMap`，默认 `B601DM_JOINT_MAP`；`JointMap.from_schema`
  读取 armd `GET /api/v1/observation/schema` 中的 `model_joint_map`，MCP 服务和手眼标定向导使用它）。依据：
  2026-11-12 静置位姿（电机 J6 = pi/2）下的真机照片，夹爪左右张合、相机支架（end_link +z）在上方，URDF FK
  在 joint6 = 0 时得到这一姿态。下标 6（夹爪）不参与 FK。
- 平面 FK/IK，`fk(q)` / `solve_ik(target, prev)`：逐行移植自 rebot-armd Web 驾驶舱（`src/api/index.html`，
  `IK.fk` / `IK.solve`），J1 偏航 + J2/J3/J4 俯仰链，J5 = 0。测试将其与用 node 运行 JS 代码得到的值对比
  （`tools/gen_web_fixtures.mjs`）。J5 = 0 时其 TCP 位置与完整 FK 相差 < 0.2 mm（Web 常数有舍入，
  忽略了 joint1 的 -0.084 mm x 偏移）。
- `solve_ik(target, prev)` 是 Web 中的解析位置 + 俯仰 IK。
- `ik.B601IkAdapter` 由解析 IK 求 J1–J4（默认工具朝下），J5 = 0，J6 = armd home（pi/2）或当前值
  （`j6=None`），J7 = 夹爪。armd 拒绝其他长度的目标。

### 方法与假设

| `method` | 安装方式 | 假设 | 使用 | 结果 |
|---|---|---|---|---|
| `point`（默认） | eye_to_hand | 标记中心与 TCP 重合 | 仅位置 | `T_cam_to_base`（Horn 闭式解，与 Web `solveRigid` 相同） |
| `axxb` | eye_to_hand | 标记刚性固定在夹爪上，偏移未知 | 完整位姿 | `T_cam_to_base` + `T_marker_to_gripper` |
| `axxb` | eye_in_hand | 相机在夹爪上，标记固定在场景中 | 完整位姿 | `T_cam_to_gripper` + `T_marker_to_base` |

- `axxb` = Park & Martin：旋转用旋转对数的最小二乘，平移用堆叠线性最小二乘，使用所有样本对。
  测试中其结果与 `cv2.calibrateHandEye(..., CALIB_HAND_EYE_PARK)` 一致。
- `axxb` 需要绕至少两个不平行轴的相对旋转。对这台机械臂，样本之间要同时改变 J1 偏航和腕部俯仰
  （>= 15 deg）；J5 摆动和 J6 滚转可以增加更多旋转轴。只绕一个轴旋转，或旋转 < 5 deg，会抛出 `CalibrationError`。
- 残差：`point` 报告每个样本的 3D 点误差；`axxb` 报告每个样本在相机坐标系下的标记位置（m）和旋转（deg）
  预测误差。RMSE 和最大误差会打印并保存。RMSE 超过 10 mm 时向导会给出警告。
- 设备返回的标记姿态分辨率为 0.01 deg（`r_deg`，2 位小数）。`point` 不使用姿态。
- 精度取决于相机内参和设备上的 `MARKER_SIZE`。先标定内参（[相机内参](#相机内参)）。

### 向导

```bash
# eye-to-hand，标记中心在 TCP 上（默认）
uv run python examples/02_hand_eye_calib.py --arm-url http://<armd-host>:8765 --marker-id 0
# 标记在夹爪上任意位置
uv run python examples/02_hand_eye_calib.py --method axxb --arm-url http://<armd-host>:8765
# 重新求解从 Web 驾驶舱导出的样本
uv run python examples/02_hand_eye_calib.py --from-web-export rebot_hand_eye_2026-11-01T10-00-00.json
```

用手摆放机械臂（力矩关闭）或用遥操作，保持静止后按 Enter。每次采集会检查机械臂没有运动
（|v| <= 0.02 rad/s，`--vel-threshold`，检测后再检查一次），触发一次检测，选取标记 id，用 FK 计算
TCP 位姿，拒绝与已有样本距离小于 10 mm 的样本，并追加到 `calib_samples.json`（`--resume` 继续上次会话）。
TCP 为当前末端的 TCP：取 armd observation schema 中的 `active_tool.tcp_offset_m`（原装夹爪为零）；偏移与已有样本
不同的采集会被拒绝。
`s` 求解并打印残差表，`d` 求解并写入 `calibration.json`。

### 标定文件格式

`save_to_file()` 写入的格式是 Web 驾驶舱导出格式的超集，因此两边的文件都可以用
`HandEyeCalibration.load_result()`（返回 `HandEyeResult(setup, transform)`）和
`HandEyeCalibration.load_samples()`（返回可重新求解的样本）加载。

- `HandEyeResult.cam_to_base(joints)`：eye_to_hand 返回 `T_cam_to_base`；eye_in_hand 返回
  `T_base_gripper(joints) @ T_cam_to_gripper`，其中 `joints` 是拍摄图像时的 armd 关节位置。
  流水线在触发前读取关节位置，如果检测期间机械臂移动，本次循环失败。
- `HandEyeCalibration.load_from_file()` 对 eye_to_hand 文件返回 `T_cam_to_base`，对 eye_in_hand 文件
  抛出 `ValueError`（其变换是 `T_cam_to_gripper`）。
- 没有 `mode` / `setup` 的旧版 SDK 文件会被 `load_result()` 拒绝。

```jsonc
{
  "version": 1, "kind": "hand_eye_calibration",
  "setup": "eye_to_hand",                    // 或 "eye_in_hand"
  "method": "point_registration_horn",       // 或 "axxb_park_martin"
  "assumption": "...", "units": {"length": "m", "angle": "deg"}, "created": "...", "marker_id": 0,
  "result": {
    "T_cam_to_base": [[...4x4...]],          // eye_in_hand 为 "T_cam_to_gripper"；p_target = T @ p_cam
    "translation_m": [x, y, z], "euler_rpy_deg": [roll, pitch, yaw],
    "euler_convention": "R = Rz(yaw) Ry(pitch) Rx(roll)",
    "rmse_m": 0.0012, "max_error_m": 0.0021, "residuals_m": [...], "samples": 9, "solved_at": "...",
    "rot_residuals_deg": [...], "rot_rmse_deg": 0.3,          // 仅 axxb
    "T_marker_to_gripper": [[...]]                            // 仅 axxb（eye_in_hand 为 "T_marker_to_base"）
  },
  "samples": [{"joints": [...], "p_base": [...], "p_cam": [...], "R_cam": [[...]], "rpy_cam_deg": [...],
               "marker_id": 0, "T_base_gripper": [[...]], "T_cam_marker": [[...]], "tcp_pitch": 0.5, "ts": "..."}],
  "transform": {"translation": [...], "euler_deg": [...], "matrix": [[...]]}   // 旧版 SDK 字段
}
```

示例中的数值仅作说明。没有 `R_cam` 的 Web 样本只有位置，只能用 `method="point"` 求解；其夹爪旋转由
`joints` 经 FK 重新计算。

---

## 夹爪标定

`rebot-gripper-calib` 在真机上测量夹爪参数，供 armd 抓取使用（需要带夹爪标定接口的 rebot-armd）。机械臂本体不动，夹爪低速运动。手指不要放在夹爪之间；Ctrl+C 停止；未经确认不写入任何数据。

```bash
REBOT_HOST=192.168.42.1 rebot-gripper-calib            # --points 6（默认），--dry-run 只测量不写入
```

1. 显示已保存的标定和 `observation.gripper_zero`。
2. 零位检查：夹爪慢速合拢到机械限位，显示相对 `closed_rad` 的偏差，询问是否保存。
3. 开口表：夹爪从张开到闭合依次停在各个位置，每处输入卡尺量得的夹爪尖端开口（mm）（`s` 跳过该点，`q` 中止）。
4. 检查开口是否单调，显示拟合残差（超过 2 mm 时警告）、最大开口和建议的 `max_grasp_width_m`（最大开口 − 0.015 m），询问是否保存。

armd 用保存的开口表做按宽度预张口（`pre_open: auto`），并据此收紧 `TOO_WIDE` 的上限。

## 相机内参

检测器的默认内参是占位值（640x360 下 fx = fy = 600、cx = 320、cy = 180，无畸变）。
`tools/calibrate_intrinsics.py` 用 OpenCV 估计 K 和畸变参数：

```bash
uv sync --extra calib
# 实时：从 rtsp://192.168.42.1:8554/live0 取帧，标定板静止且视角新颖时自动采集
uv run python tools/calibrate_intrinsics.py --host 192.168.42.1 --board checkerboard --cols 9 --rows 6 --square 0.025
# ChArUco 标定板
uv run python tools/calibrate_intrinsics.py --board charuco --cols 7 --rows 5 --square 0.04 --marker 0.03 --dict DICT_4X4_50
# 离线：用保存的帧重新计算
uv run python tools/calibrate_intrinsics.py --images intrinsics_frames/20261109-101500
```

1. 平整打印标定板，测量方格尺寸。`--cols/--rows` 为内角点数（棋盘格）或方格数（ChArUco）。
2. 在整个画面内移动标定板，远近都要有，各方向倾斜；标定板静止 5 帧且与之前的视角不同时，工具采集一帧
   （默认 20 个视角，`--target`；帧会保存以便离线重算）。
3. 工具打印重投影 RMS，并按推理分辨率（`--infer-size`，默认 640x360）写出 `aruco-intrinsics.conf`，包含
   `CAMERA_WIDTH CAMERA_HEIGHT FX FY CX CY K1 K2 P1 P2 K3`（OpenCV 顺序）。
4. 使用 `rebot-vision` 时：将这些值以小写键（`fx fy cx cy k1 k2 p1 p2 k3`）写入
   `/userdata/rebot-teleop/vision.json` 并重启应用（`/etc/init.d/K92rebot-teleop restart`）。
   使用相机自带的 aruco-detector 时：将这些键合并到 `/etc/aruco-detector.conf` 并重启它；
   畸变参数需要 aruco-detector >= 0.1.1，该文件在升级时保留。JSON 回复中带 `"undistorted": true/false`。

分辨率假设：标定在 1280x720 的 RTSP 流上进行，检测器在同一传感器的 640x360 画面上推理。工具假设两者
视场相同（无裁剪），按宽高比例缩放 fx、fy、cx、cy（像素中心约定）。这一点未在设备上验证；请用卷尺
核对一次实测的标记距离。

---

## 录制 LeRobot 数据集

`rebot-record` 在上位机上把遥操作或脚本驱动的 episode 录成
[LeRobot](https://github.com/huggingface/lerobot) 数据集（格式 `codebase_version` v3.0，与
`lerobot` 0.6.1 写出的一致；细节见 [`docs/lerobot_dataset.md`](docs/lerobot_dataset.md)）。
需要 `record` extra（PyAV、pyarrow），不需要安装 lerobot。

```bash
uv sync --extra record
uv run rebot-record --armd 192.168.16.1 --camera 192.168.16.1 \
  --repo-id user/pick_cup --task "pick the cup" --episodes 5 --episode-s 30
```

每个 episode：回车开始；再按回车提前结束（否则到 `--episode-s` 自动结束）；随后回车保存、`d`
丢弃、`q` 保存并退出。`--no-prompt` 连续录制（`--reset-s` 设置 episode 间隔）。数据集默认写到
`~/.cache/huggingface/lerobot/<repo-id>`，可用 `--root` 指定；目录必须是新的。

| 特征 | 来源 |
|---|---|
| `observation.state`（7） | armd `positions`（关节 1..6 + 夹爪，rad） |
| `action`（7） | armd `commanded_positions`（旧版 armd 没有该字段时用 `positions`） |
| `observation.velocity`、`observation.effort`（7） | `velocities`、`torques`，加 `--extras velocity,effort` |
| `observation.images.recamera` | reCamera H.264 流，解码后重新编码（PyAV 带 libsvtav1 时用它，否则 h264；`g=2`、`crf=30`） |

录制器不占控制租约：它只读 armd 的观测 WebSocket（`/api/v1/ws?obs_hz=2*fps`），遥操作应用或程序
可以同时持有租约。对齐用每条消息在主机上的接收时间（`time.monotonic()`）：第 `k` 行的采样时刻是
`T0 + k/fps`，取该时刻之前收到的最新观测和最新解码帧。armd 自带的时间戳和相机消息尾部的毫秒时间戳
属于其他时钟，按 episode 写入 `meta/rebot_episodes.jsonl`，同时记录观测和相机样本的延迟。相机链路和
网络延迟没有补偿。

Python API：`LeRobotRecorder(root, repo_id, fps=30, camera_url=..., armd_host=..., task=...)`，
方法 `start_episode()`、`stop_episode()`、`save()`、`discard()`；`start_episode(sample=False)` 加
`add_frame(state, action, image)` 可按固定 `fps` 录制脚本步骤。

已验证（`tests/test_lerobot_recorder.py`，合成观测 + libx264 生成的 Annex-B 帧，经同一条 PyAV 解码路径）：
文件布局、索引、时间戳、统计量和任务元数据；每行对应一帧 mp4；对 fake armd 的无租约录制；回车控制的
CLI。`LeRobotDataset(repo_id, root=...)` 能加载结果并读出图像、动作和任务：lerobot 0.6.1（PyAV
解码）和 0.7.0（torchcodec 解码），Linux aarch64。该测试在 `REBOT_LEROBOT_PYTHON` 指向装有
`lerobot[dataset]` 的 Python 时运行，否则跳过。尚未在真实 armd 和 reCamera 上运行。

**在仿真器中。** armd 的 `sim` 从动臂和 `rebot-sim` 的仿真腕部相机（见 [rebot-armd](https://github.com/Seeed-Solution/rebot-armd) 的 `docs/simulation.zh-CN.md`）可代替机械臂和 reCamera：仿真器在 `ws://127.0.0.1:8001/` 以 reCamera 格式输出 H.264 视频流，armd 监听 `127.0.0.1:8765`。在 rebot-armd 仓库中：

```bash
cd sim/mujoco && uv run rebot-sim --camera --objects cube,cup --seed 3   # 终端 1
ARMD_DETECTOR_URL=http://127.0.0.1:8090 cargo run --bin armd -- --follower sim \
  --config kits/recamera-b601dm/profile/rebot-b601dm.json --log-dir off --blackbox-dir off   # 终端 2
```

`/userdata` 不存在时把 `ARMD_POSES`、`ARMD_KEEPOUT`、`ARMD_GRASP_SETUP` 设为可写路径。然后用 `--armd 127.0.0.1 --camera 127.0.0.1` 录制。仿真相机默认 15 fps（`rebot-sim --fps`，1..30）；录制器为 30 fps 时每隔一行重复一帧相机画面。在 spark 上运行（Linux aarch64，2026-11-11，rebot-armd b3ff997）：`--no-prompt` 录制一段 3 s 的 episode，得到 91 行、1280x720 的 `observation.images.recamera` 视频，迟到 tick 0 次，相机帧重复 45 次。rebot-armd 的 `sim/mujoco/tests/test_camera.py` 也用 rebot-companion 的 `snapshot` 解码器解码该视频流。

---

## 示教：序列与设备端录制

需要 armd 提供能力 `teach`（version 1）。设备上保存三类关节空间数据，彼此用稳定 id 引用（名称只用于显示）：

| 对象 | 内容 | 设备上的存储 |
|---|---|---|
| 点位（Pose） | 一个命名的关节构型 | `poses.json`（新增 `id`） |
| 序列（Sequence） | 有序步骤：`pose`、`gripper`、`wait`、`replay`（最多 200 步） | `sequences.json` |
| 轨迹（Episode） | 实测关节采样，带 armd 单调时钟时间戳，每次录制一个文件 | `episodes/<id>.parquet` + `<id>.json` 附属文件 |

被序列引用的点位或轨迹不能删除（`IN_USE`）。关节零点改变后，armd 把已示教的点位和已录制的轨迹标记为过期，
运行时拒绝（`DATA_STALE`），除非传入 `allow_stale`。

```python
from rebot import Arm
from rebot.teach import gripper_step, pose_step, wait_step

with Arm() as arm:
    arm.save_sequence("pick_demo", [
        pose_step("scan", speed_scale=0.3),   # 保存时点位名称换成 pose_id
        gripper_step("open"),
        wait_step(1.0),
        pose_step("bin_a", speed_scale=0.3),
    ])
    arm.create_dataset("pick")                # 录制需要已存在的数据集（否则 DATASET_NOT_FOUND）
    res = arm.run_sequence("pick_demo", repeat=3, record={"dataset": "pick", "task": "pick the cup"})
    print(res.steps)                          # [{repeat_index, step_index, step_type, phase, t_s}, ...]
    print(res.episodes)                       # 这次运行录下的轨迹 id

    with arm.record(dataset="pick", task="wave") as rec:   # 正常退出时保存，异常时丢弃
        arm.move_to_pose("wave_1", speed_scale=0.3)
    print(rec.episode_id, len(arm.episodes(dataset="pick")))
```

`run_sequence` 是一个 armd 动作（kind `sequence`）：任一步骤失败、停止、碰撞、故障、急停或租约丢失都会结束整次运行，
等待步骤中也一样。它抛出 `ActionFailed`，`result.failed_step` 给出出错的步骤。SDK 最长等待
`2 * expected_duration_s + 5`（armd 给出的上限），不受单个动作 60 s 上限限制。带 `record` 时由这次运行持有录制器，
每次重复保存一条轨迹；中止的那次重复的轨迹被丢弃。`arm.record()` 由本程序持有录制器；已有其他录制时返回 `RECORDER_BUSY`。

`rebot-dataset`（需要 `record` extra，不需要 lerobot）在设备与 PC 之间传送轨迹：

```bash
# 设备数据集 -> LeRobot v3.0 数据集（state/action，rad）
uv run rebot-dataset export --host 192.168.42.1 --dataset pick --out ./pick_v1 --fps 30
# PC 上的 LeRobot 数据集 -> 设备轨迹（可回放，可作为 replay 步骤）
uv run rebot-dataset push --host 192.168.42.1 --dataset-dir ./pick_v1 --episodes 0,2 [--dry-run]
```

- armd 启用操作员 PIN 时，轨迹导入仅限操作员：`push` 读取 `REBOT_OPERATOR_PIN`（或 `--operator-pin`）或
  `REBOT_OPERATOR_TOKEN`（`--operator-token`）；通过 `http://192.168.42.1` 连接时加 `--allow-insecure-auth`
  （或 `REBOT_ALLOW_INSECURE_OPERATOR_AUTH=1`）。未提供凭据时每条轨迹报告 `OPERATOR_REQUIRED`。

- `export` 在实测采样之间线性插值，把每条轨迹重采样到 `--fps`。采样间隔超过 2 个帧周期时把轨迹拆成多段
  （`--on-gap refuse` 则停止导出）；不足 2 帧的段被丢弃并列在 `skipped` 中。outcome 为 `aborted` 的轨迹默认跳过
  （`--include-aborted` 导出）。写入器与 `rebot-record` 相同。`meta/rebot.json` 按输出 episode 记录：设备轨迹 id、
  分段、关节零点偏置与版本、profile id、armd 版本、来源、任务、过期标记。
- `push` 读取 `meta/info.json` 的 `unit_mode`（`rad`、`deg`、`so101_norm`；`--units` 可覆盖）和录制时的
  `normalization_bounds`，换算成 rad，把特征名与 armd 的 `joint_names` 对应（同名不同序时重新排列；其他名称需要
  `--assume-armd-order`），在本地检查软限位，再 POST `/api/v1/episodes/import`（multipart：`parquet` + `sidecar`）。
  armd 再次校验，不通过时返回 `IMPORT_INVALID` 和 `reason`。导出时记录的关节零点会一并发送。

已验证（`tests/test_teach_sdk.py`、`tests/test_dataset_cli.py`，实现了 teach 协议的 fake armd）：每个 SDK 调用、
步骤顺序与进度、等待中停止、租约丢失、`DATA_STALE`、每次重复一条轨迹、中止重复的丢弃、导出往返、间隔拆分/拒绝、
push 的单位换算与关节重排。导出的数据集可用 lerobot 0.6.1 和 0.7.0 的 `LeRobotDataset` 加载（设置
`REBOT_LEROBOT_PYTHON` 时运行）。尚未在支持 teach 的真实 armd 上运行。

租约 client id（驾驶舱显示持有者）：`rebot.Arm` 在设置了 `REBOT_APP_NAME` 时为 `rebot-app-<name>`，否则
`rebot-<pid>`；`rebot-policy` 为 `rebot-policy-<pid>`；`rebot-teleop-leader` 为 `rebot-teleop-<pid>`；`rebot-mcp` 为
`rebot-mcp`（`--client-id`）。

---

## 运行学习策略

`rebot-policy` 在上位机（学习策略用 GPU 主机）上运行策略，通过 armd 的 servo 流驱动机械臂。armd 的
servo 保护（限速、领先量上限、受阻保持）、碰撞保护和故障处理与其他客户端相同。

```bash
# 脚本策略，不需要 torch：回放录制的 episode，或在单个关节上做小幅正弦运动
uv run --extra policy rebot-policy --armd 127.0.0.1 --policy replay:$HOME/.cache/huggingface/lerobot/user/pick_cup:0
uv run --extra policy rebot-policy --armd 127.0.0.1 --policy sine:1:0.05:4 --max-seconds 20
# LeRobot 策略（lerobot-train 保存的本地目录或 Hub repo id），真实机械臂；
# torch + lerobot 仅为本次运行加入，使用 Python 3.12 环境
uv run --python 3.12 --extra policy --with 'lerobot[dataset]>=0.6.1,<0.8' rebot-policy \
  --armd 192.168.16.1 --camera 192.168.16.1 --policy outputs/train/act/checkpoints/last/pretrained_model \
  --fps 30 --max-seconds 60 --task "pick the cup" --i-am-at-the-arm --log run.jsonl
```

torch 和 lerobot（0.6.1 或 0.7.0，Python >= 3.12，数 GB）不是 rebot-companion 的依赖。可以像上面那样用
`uv run --with` 按次加入（在本仓库内 `--python 3.12` 会让项目环境改用 Python 3.12），也可以把
rebot-companion 安装到已装有 lerobot 的 Python 环境（例如训练环境）。运行器只在使用学习策略时导入它们。

| 选项 | 含义 |
|---|---|
| `--policy` | LeRobot 预训练目录或 Hub repo id；`onnx:<policy_dir>`（或包含 `policy.json` + `model.onnx` 的目录，格式 `rebot-onnx-policy/v1`，需要 `--extra onnx`；在 SO-ARM101 上 `policy.json` 必须写明 `"unit_mode"`（浏览器 WASM 缺省时按 `"rad"`），或显式传 `--action-units`/`--state-units` 并加 `--override-unit-mode`）；`replay:<数据集根目录>:<episode>`（该 episode 的 `action` 列）；`sine:<关节>:<振幅 rad>:<周期 s>`（关节 1..7 或关节名，振幅 <= 0.5 rad）；可加 `scripted:` 前缀；其他 `<词>:` 前缀会被拒绝（不当作 Hub repo id 查找）。运行时输出学习策略来自本地目录还是 Hub |
| `--fps` | 每秒策略步数。默认：`replay` 取数据集 fps；学习策略取其 `train_config.json` 中的 fps（`env.fps`、`dataset.fps`，否则读训练数据集的 `meta/info.json`，路径为 `dataset.root` 或 `$HF_LEROBOT_HOME/<dataset.repo_id>`），都找不到时必须传 `--fps`；`sine` 为 30。传入的 `--fps` 与其不同时输出警告 |
| `--servo-hz` | servo 帧率（默认 50，即 armd 控制频率） |
| `--max-seconds` | 运行时长（默认 60） |
| `--max-steps` | 运行这么多个策略步后停止（默认不限） |
| `--action-units`、`--state-units` | 策略动作 / 观测的单位：`auto`（默认，从数据集/策略的 `meta/info.json` 或 `policy.json` 读取 `unit_mode`，读不到时用 `rad`；在 SO-ARM101 上，没有 `unit_mode` 的 `policy.json` 直接拒绝，除非用 `--override-unit-mode` 显式给出单位）、`rad`、`so101_norm` 或 `deg` |
| `--override-unit-mode` | 允许显式的 `--action-units` 或 `--state-units` 覆盖与之冲突的策略元数据 `unit_mode` |
| `--task` | 传给策略的任务文本（语言条件策略） |
| `--device` | torch 设备（默认有 CUDA 时用 `cuda`，否则 `cpu`） |
| `--no-park` | 结束时保持位置，不停靠 |
| `--stall-s`、`--max-frame-age`、`--max-obs-age` | 策略超过该时长没有给出目标（默认 1 s）、最新相机帧超过该时长（默认 0.5 s），或最新 armd 观测超过该时长（默认 max(0.1 s, 3 个观测周期)，观测频率取请求的 50 Hz、`timing.control_hz` 和启动时实测频率中的最小值；每个 servo 帧和策略步前检查）时停止 |
| `--log` | 每步一行 JSON（观测延迟、相机延迟、推理 ms、步延迟、动作、状态），最后一行为汇总 |
| `--i-am-at-the-arm` | armd 的 follower（`GET /api/v1/safety/describe` 的 `device.follower`）不是 `mock` 或 `sim`、或无法读取时必须加 |

schema 没有给出有限且 min < max 的关节限位，或策略动作维度与机械臂自由度不符（B601-DM 为 7，SO-ARM101 为 6）时，
运行器在获取租约前拒绝运行。动态夹爪关节（`schema.gripper_joint`）自动不受领先量裁剪限制。

观测与 `rebot-record` 写入的一行相同：`observation.state` = armd `positions`（换算为 `--state-units`，float32）；策略有
`observation.velocity` / `observation.effort` 输入时取 `velocities` / `torques`；策略唯一的图像输入
（例如 `observation.images.recamera`）= 最新解码的 reCamera 帧，RGB uint8，用 PyAV 缩放到策略输入的
高和宽（录制器编码前用同一个 PyAV 调用缩放）。动作是关节目标，即录制时的 `commanded_positions`（从 `--action-units` 换算回 armd 弧度）。
学习策略用 lerobot 的 `PreTrainedConfig.from_pretrained`、`get_policy_class(type).from_pretrained`
和保存的前/后处理器（`make_pre_post_processors`）加载，每步调用 `predict_action`（每步一个动作；ACT
类策略返回其动作块中的下一个动作）。有多个相机或其他输入的策略会被拒绝。

`rebot-onnx-policy/v1` 策略包（`--policy onnx:<dir>`）在 `policy.json` 中支持可选的 `"chunking"` 段：
`chunk_size`（`1..=128` 整数，`chunk_size * action_dim <= 1024`）、`replan_every`（`1..=chunk_size`
整数，默认等于 `chunk_size`）以及可选的 `temporal_ensemble_k`（`0.0..=100.0` 内的有限 `f32`）。当
`chunk_size > 1` 时，开环时域 `replan_every * (1000 / fps) <= 1000 ms` 在 manifest 解析（声明 `fps` 时）、
导出以及运行器启动（按实际 `--fps`）均强制校验（`chunk_size == 1` 豁免）。模型输出必须展平为
`[1, K*D]`（`outputs.action.shape` 仅接受 `[1, K*D]` 或 `[K*D]`，按行优先排列），未展平的 `[K, D]` 与
`[1, K, D]` 会在解析与导出阶段被拒绝。PC 运行器将单步（`chunk_size == 1`）与分块（`chunk_size > 1`）manifest
策略统一经锁外 `plan_chunk_step` 与发布前的单次 `commit_gate(now)`（单次单调时钟读数）执行：计算
`commit_period = floor((now - origin) / period)`，对 `chunk_size > 1` 跳过已提交/已过或缺失的槽位；
校验新鲜源观测年龄（关节 `clamp(round(2000/fps), 50, 200)` ms，视觉/embedding 截止时间 `+ 0 ms`）与缓存源年龄
（`limit + replan_every * period`）；检测目标身份按 `track_id` 或 `label` + 框 `IoU >= 0.5`（不含 `frame_id`）
匹配；设置 `temporal_ensemble_k` 时按最早优先、权重 `exp(-k * age)`（最早为 `1`）加权平均；超期或来源不匹配时
清空整个块环并跳过本拍（不中止运行，下一周期强制重规划）；在停止/急停、故障、租约/epoch/模式变化或视觉
`Hold`/`Stop` 时清空整个块环。与机载 `armd` 的差异：PC 端相机流无检测器 `model_generation`，停止与租约事件来自
SDK 会话，且 PC 加载不强制 `armd` 机载的 `4 MiB` / `8 MiB + 4 KiB` 包体积上限。不含 `"chunking"` 时单步行为不变。

**残差强化学习策略包（`policy.json` 中的 `"residual"`）。** 关节空间残差策略包由两个 `.rmlp` 模型（基策略 + 残差）组成，要求
`action_space: "joint_positions"` 与 `chunk_size == 1`。`"residual"` 必填字段：`model_file`（包内安全相对 `.rmlp` 路径，不得与基模型或
`policy.json` 互为别名）、`scale`（有限 `f32 >= 0`，标量或长度为 `action_dim` 的数组）、`max_residual`（有限 `f32 > 0`，标量或长度为
`action_dim` 的数组）、`input_includes_base_action`（布尔值；为 `true` 时残差输入宽度为 `base_in + action_dim`，否则为 `base_in`），
以及可选的仅输出端 `normalization`（`action_mean`、`action_std`）。打包命令：

```bash
rebot-scene export-rmlp <policy_dir> --residual <residual.onnx|residual.rmlp> \
  --scale 0.5 --max-residual 0.1 [--input-includes-base-action]
```

基策略 + 残差合并预算硬上限为 2M 参数 / 4M MACs（超限返回 `POLICY_TOO_LARGE`），超过 SG2002 上线参考阈值（100k 参数 / 100k MACs）时发出警告。
发布门禁摘要按 `policy.json` -> 基模型 -> 残差模型三项顺序计算（非残差包的双项摘要不变）。运行时 `RmlpPolicy` / `rebot-policy` 与 `armd` 一致：
基模型推理 -> 残差模型推理（`scale == 0` 仍执行校验）-> 独立反归一化 -> 在 `f32` 中计算
`base + clamp(scale * residual, -max_residual, +max_residual)`，在限幅前校验有限性，异常即以 `NON_FINITE` 停止。
`ActionStatus.policy_stats["residual_enabled"]` 报告本次运行是否启用残差分支（默认 `False`）。

时序：策略步按 `--fps` 运行；推理在工作线程中执行，主循环最多等到截止时间或 `--stall-s`，之后停止、停靠并
释放租约（不返回的调用被放弃；预热调用最长 120 s）。发送线程按 `--servo-hz` 发送 servo 帧：每个新目标在一个策略周期内
从上一个实际发送的帧（裁剪后；首帧前为实测位置）线性插值到达，之后保持。策略结束时（回放结束、`--max-steps`）继续发送，直到最后一段到达目标后再保持一个策略周期，然后停止。保持期间仍检查相机帧新鲜度（`camera_stale`）；保持期间到达 `--max-seconds` 时以 `max_seconds` 结束。
每帧按关节裁剪到关节限位与（关节 1..6）实测位置 ± 0.95 ×
`servo_max_lead_rad`（armd schema，默认 0.2 rad）；汇总按关节统计被裁剪的帧数，并统计 armd 报告的
`observation.motion_limit` 原因。迟到超过一个周期的步会被计数，调度从该步重新开始（不会连续补发）。
学习策略在开始发送前先做一次预热推理。`--max-seconds` 是从开始发送算起的绝对截止时间，发送线程在每帧前
检查，推理变慢不会延长运行。时序参数必须是有限值且 > 0。

停止条件：关节实测位置超出限位过多以致交集为空、armd 观测过旧或格式错误（不是 7 个有限值位置）、急停、Fault、碰撞保持、servo `blocked` 保持、力矩关闭、租约丢失、servo 被拒（如
`MOTION_BUSY`）、连接断开、策略停滞、相机帧过旧、动作非有限值或长度不对、策略异常、回放的 episode
结束、`--max-steps`、`--max-seconds`、Ctrl+C 或 SIGTERM。之后结束 servo 流，机械臂保持（`motion/stop`）并停靠
（`unload`），`--no-park` 时不停靠；Fault、急停、碰撞保持或租约丢失后不停靠（汇总写明原因）。请求停止后不再发送 servo 帧；每次 socket 发送最长 1 s。停止 2 s 后（`sender_join_s`，至少为发送超时的 1.5 倍）发送线程仍未结束时，运行器
发送无需租约的 REST 急停且不停靠。准备阶段（上力矩、预热）在已发送上力矩命令后按 Ctrl+C，同样停止并停靠；在此之前只释放租约。停止开始后，再次 Ctrl+C / SIGTERM 会被忽略（输出提示），直到停止、急停和停靠完成。运行器不会
清除故障。退出码：`max_seconds`、`max_steps` 或回放结束为 0，Ctrl+C 为 130，其余为 1。Python API：
`PolicyRunner(ArmdClient(url), parse_policy(spec), camera).run()` 返回 `RunResult`；一个运行器只能运行一次，上一次运行因停滞或截止时间放弃的推理尚未返回时，该策略对象会被拒绝。

已验证（`tests/test_policy_runner.py`，fake armd）：servo 帧按顺序以约 50 Hz 到达且无丢帧；策略步之间的插值；
领先量裁剪（帧与实测位置的距离在领先量内）和关节限位裁剪；故障、急停、碰撞保持、受阻保持、租约被抢占、
servo 被拒、策略停滞、错误动作和策略异常时停止；结束时停靠与 `--no-park`；非 mock follower 的操作员标志；
回放往返（录制器数据集 -> 通过 fake armd 回放 -> 第二次录制观测到相同轨迹）；通过 HTTP 的 CLI。一个随机
初始化的 ACT 策略（lerobot 0.7.0，按录制器的合成特征构建：7 关节状态与动作、一个 64x48 相机）以 reCamera
格式的 H.264 WebSocket 流为图像输入运行 10 步；该测试在 lerobot 可导入或
`REBOT_LEROBOT_PYTHON` 指向装有 `lerobot[dataset]`、PyAV、pyarrow 和 scipy 的 Python 时运行，否则跳过。
相同的 lerobot 调用在 0.6.1 中也存在（读过源码，未运行）。

在仿真器中（环境搭建同[录制 LeRobot 数据集](#录制-lerobot-数据集)；armd 报告的从动臂为 `sim`，因此不需要 `--i-am-at-the-arm`；图像策略加 `--camera 127.0.0.1`）：在 spark 上（2026-11-11，rebot-armd b3ff997），对从仿真器录制的 3 s episode 运行 `--policy replay:<dataset>:0`，执行 91 步、154 个 servo 帧，迟到 0 次，结束后收纳；`--policy sine:1:0.05:4 --max-seconds 5` 执行 150 步、250 个 servo 帧，迟到 0 次，以 `max_seconds` 停止。尚未在真实 armd 上运行，未在仿真器中运行学习策略，也未运行训练过的策略。

---

## 仿真场景与自定义末端 (`rebot-scene`)

仿真场景与自定义末端执行器放在 `rebot_companion/scenes/`，运行期按需加载到 `rebot-sim`，不进入纯标准库
的 `rebot/` 核心包，也不打入 reCamera 设备端固件包：

- **两级资产加载（Tier-0 / Tier-1）**：内置场景（如 `coffee_kiosk`）默认使用原生 MuJoCo 几何体
  （`world.xml`），离线直接可跑；可选的 Tier-1 精细模型或纹理按需缓存到
  `$REBOT_SCENE_CACHE`（默认 `~/.cache/rebot/scenes/<scene_id>/`），文件名与校验遵循
  `solution-assets` 规范（`<stem>-<md5前8位>.<ext>`、`.part` 原子写入和 SHA-256 校验）。
- **自定义夹爪、ONNX 策略与浏览器 WASM 沙箱**：通过 `rebot-sim --scene ... --tool ...` 或热切换接口 `rebot-scene load`（`POST /sim/scene`）可加载本地目录或独立 XML。若需让 Agent 在接入实体机械臂/RK 之前先于浏览器 WASM 预览并迭代场景与策略，可通过 `rebot-scene upload` 上传场景/夹爪/`rebot-onnx-policy/v1` 策略至 `armd`，再用 `rebot-scene activate` 在 `mode="wasm"`（`?sim=wasm`）与 `mode="sim"` 之间切换。虚拟 I/O 工具支持 `/sim/io` 与 `/api/v1/sandbox/io`。详见 [`docs/agent_sandbox_workflow.md`](docs/agent_sandbox_workflow.md)。

```bash
rebot-scene list                                  # 列出内置场景（coffee_kiosk, pcb_suction）与末端预设
rebot-scene info pcb_suction                      # 查看任务阶段、参考位姿、禁入区与资产状态
rebot-scene init ./my_scene --kind scene          # 生成自定义场景模板 (scene.json + world.xml)
rebot-scene init ./my_gripper --kind tool         # 生成自定义夹爪模板 (tool.json + tool.xml)
rebot-scene init ./my_policy --kind policy --host 127.0.0.1:8080  # 生成 ONNX 策略模板；joint_names 从 armd 读取（或 --joint-names j1,...）
rebot-scene validate ./my_policy
rebot-scene upload ./my_policy --armd-url http://127.0.0.1:8080   # armd 启用操作员 PIN 时：--operator-pin / $REBOT_OPERATOR_PIN
rebot-scene activate --mode wasm --scene pcb_suction --tool suction --policy my_policy
rebot-scene status --armd-url http://127.0.0.1:8080
rebot-scene load --scene coffee_kiosk --tool wide_cup_gripper
rebot-scene io --set vacuum=true                  # 控制吸盘等虚拟 I/O
rebot-scene asset-hash mesh.stl --prefix rebot/scenes
```

---

## 示例

| 脚本 | 内容 | 是否驱动机械臂 |
|---|---|---|
| `examples/01_atomic_api_demo.py` | reCamera 触发和 armd 状态；`--move` 执行开力矩、回 home、微动 J1、卸载 | 仅在 `--move` 时 |
| `examples/02_hand_eye_calib.py` | 交互式手眼标定向导（见上文） | 否（由人摆放机械臂） |
| `examples/03_agent_orchestrator.py` | 阶段 1 工具调用模式：JSON schema 工具定义和分发函数 | 仅 `plan_and_execute_pick`，且需要 `--calib` |
| `examples/scenes/coffee_kiosk/coffee_kiosk_fsm.py` | 四阶段咖啡亭流程（纯 `rebot.Arm`；`--no-vision` 可对比固定位姿与视觉抓取） | 是（仿真 `armd --follower sim` 或实体臂低速试跑） |
| `examples/scenes/coffee_kiosk/train_and_eval_demo.py` | 多种子 `coffee_kiosk` 分阶段评测与可选 LeRobot v3.0 数据集录制（`--record-dir`） | 是，除非 `--dry-run` |
| `examples/scenes/pcb_suction/pcb_suction_fsm.py` | 三阶段 PCB 真空吸取测试/下料流程（跨越隔断墙，使用 `rebot.Arm` 与虚拟真空 I/O） | 是（仿真 `armd --follower sim` 或实体臂低速试跑） |
| `examples/04_hardened_pick_place.py` | 阶段 2 通过 `B601IkAdapter` 执行抓放循环 | 是，除非 `--dry-run` |

```bash
uv run python examples/01_atomic_api_demo.py --url http://192.168.42.1:8090 --arm-url http://<armd-host>:8765
uv run python examples/03_agent_orchestrator.py --calib calibration.json   # 没有标定文件时用 --dry-run
uv run python examples/04_hardened_pick_place.py --dry-run   # 检测 + 工作空间检查，机械臂不动
uv run python examples/04_hardened_pick_place.py --calib calibration.json --cycles 1
```

示例 03 和 04 的标定处理：用 `HandEyeCalibration.load_result()` 加载文件，因此 eye_to_hand 和
eye_in_hand 文件都可用。没有标定文件时，两个示例使用一个占位变换，它不是标定结果：示例 03 会标明
其位置不真实，并在未设置 `--dry-run` 时拒绝执行 `plan_and_execute_pick`；示例 04 在未设置 `--dry-run`
时报错退出。

流水线结果：没有 IK 求解器的循环（dry run）以 `success=False`、`stage="dry_run"` 结束；
`stage="completed"` 表示机械臂完成了整个循环。循环步骤：原地张开夹爪，接近（+80 mm）并在夹爪张开状态下
到达抓取位，闭合夹爪，抬起，放置，张开夹爪，然后执行 `finish_action`（默认 `unload`）。夹爪是 armd
7 关节向量的下标 6：`ik.GRIPPER_OPEN = -5.7`（张开）.. `ik.GRIPPER_CLOSED = 0.0`（闭合）；armd 的夹爪
关节限位为 -5.75 .. 0.10。在任何运动之前，流水线拒绝距基座超过 `PipelineConfig.max_allowed_distance`
（默认 0.80 m）或低于 z = -0.05 m 的目标。

---

## 安全

本 SDK 和 MCP 服务器会驱动真实的机械臂。软件限制能降低风险，但不能让人在机械臂旁边变得安全。

- 机械臂有力矩时，人、手和散落物品不要进入其可达范围。随时能使用 Web 驾驶舱或其他急停手段；
  `ArmdClient.e_stop()` 和 MCP 的 `e_stop` 工具不需要租约。
- Web 驾驶舱有 **Stop** 按钮（键盘 Escape）和 **E-stop** 按钮（键盘空格）。Stop 发送
  `/api/v1/motion/stop`，与 `Arm.stop()` 和 MCP 的 `stop` 工具相同：运动结束，机械臂保持力矩停在原位，
  不锁存。E-stop 锁存，需在 Web 驾驶舱清除。
- 限制由 rebot-armd 执行。在其源码（commit `5aba3d5`）中：关节位置和速度限位；工作空间检查（地面、
  盒体和可达范围边界），超出的目标和笛卡尔路径以 `WORKSPACE_VIOLATION` 拒绝；笛卡尔速度上限（线速度
  ≤ 0.15 m/s，角速度 ≤ 1.0 rad/s）；有力矩时心跳停止，租约看门狗停靠机械臂（或原地锁定并锁存故障）。
  具体数值取决于 armd 版本和配置，请在你的 armd 上核对。
- 本 SDK 另有客户端检查：MCP 输入限制（见工具表）、伺服步长检查（0.35 rad）、流水线距离检查、
  以及会话在出错时的安全退出。
- 新代码先用低速、小步长和 dry run（示例 03 和 04 的 `--dry-run`）。
- 不要用占位或未验证的手眼标定执行运动。
- `--allow-preempt`、`--allow-clear-fault` 和 `--allow-safety-config` 允许 agent 从驾驶舱前的人手中抢占控制、清除故障，以及修改禁入区/碰撞保护配置。默认关闭。

---

## 开发

```bash
uv sync --all-extras
uv run ruff check && uv run ruff format --check
uv run pytest -q
node tools/gen_web_fixtures.mjs ../rebot-armd-public/src/api/index.html   # 重新生成 JS 参考值
```

测试使用进程内的模拟对象（armd：`tests/fake_armd.py`）和录制的数据，不需要硬件。CI
（`.github/workflows/ci.yml`）在 Python 3.10、3.11、3.12 和 3.13 上安装全部 extras 运行 ruff 和 pytest，
并在 Python 3.8 上只安装 pytest 和 websockets 运行 `rebot` 的测试。`tests/test_integration_armd.py`
仅在 `ARMD_BIN` 指向 armd 可执行文件时运行。
另见 [CONTRIBUTING.md](./CONTRIBUTING.md) 和 [SECURITY.md](./SECURITY.md)（英文）。

---

## 致谢

- **[Model Context Protocol (MCP)](https://modelcontextprotocol.io)**：连接 AI Agent 与物理工具的开放协议标准；
- **[rebot-armd](https://github.com/Seeed-Solution/rebot-armd)**：带 LeRobot Parquet 录制的 Rust 机械臂守护进程；
- **[Seeed Studio](https://www.seeedstudio.com/)**：reCamera SG2002 边缘视觉传感器与 reBot B601-DM 机械臂平台；
- **[OpenCV](https://opencv.org/)**：相机标定与计算机视觉算法库。

---

## 许可证

MIT，见 [LICENSE](./LICENSE)。Copyright (c) 2026 Seeed Studio & Contributors。

`tests/fixtures/reBot-DevArm_gripper.urdf` 派生自 [reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm)
的 URDF，该项目采用 CERN Open Hardware Licence Version 2 - Weakly Reciprocal（CERN-OHL-W-2.0）。
