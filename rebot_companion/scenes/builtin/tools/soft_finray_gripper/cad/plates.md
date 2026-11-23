# 方案 A 打印盘清单（reBot 柔性手指底座加装）

来源模型：`rebot_new_gripper(1).step`
目标机型：Bambu Lab P1S（0.4 mm 喷嘴，256×256 热床）

## 盘 1：`plate1_soft_gripper_mount_x2`（必打，刚性件）

- **零件**：`Soft_Gripper_Mount` ×2（零件号 `332000196`，左右对称同款）
- **朝向选择**：背面（4 颗 M3 沉头安装面）朝下贴床（`-Y_up`）
  - 贴床面积 933.1 mm²，>60° 严重悬垂 0.0 mm²，**免支撑**
  - 否决朝向：`+Z_up`（>60° 悬垂 526.8 mm²）、`+Y_up`（贴床仅 29.6 mm²）、`±X_up`（严重悬垂 493~1104 mm²）
- **床面位置**：XY `[86.5, 169.5] × [111.25, 144.75]`，高 42.04 mm，两件间距 25 mm
- **支撑 / 孤岛检查**：无支撑，逐层孤岛 = **0**
- **预估耗时 / 耗材**：**51 分钟**（3070 s），**19.19 g**（建议 PLA / PETG / ABS）
- **文件**：
  - `plate1_soft_gripper_mount_x2.bbs.3mf` (`md5: 534a957aadc0446216827a2047176300`) — Bambu Studio 原生项目文件
  - `plate1_soft_gripper_mount_x2.gcode.3mf` (`md5: d8377d522d303071b6d6791884977702`) — 已切片（P1S PLA 0.16mm，可直接开打）
  - `plate1_soft_gripper_mount_x2.stl` (`md5: ef77e1141f5ae27b711555b23e510bc0`) — 单色备用 STL

## 盘 2：`plate2_soft_gripper_finger_x2`（可选，柔性件，如无成品手指时打印）

- **零件**：`Soft_Gripper_Finger` ×2（零件号 `332000195`，Fin Ray 鳍条柔性手指）
- **朝向选择**：侧卧（`+Z_up`），让 Fin Ray 斜肋垂直逐层生长，保证横向柔性与层间强度
- **床面位置**：XY `[85.5, 170.5] × [84.26, 171.74]`，高 28.50 mm，两件间距 25 mm
- **支撑 / 孤岛检查**：已为两件开启 `@support`（tree auto），逐层孤岛 = **0**
- **耗材注意**：须使用 **TPU 95A**（请用 Bambu Studio 打开 `.bbs.3mf` 将耗材切为 TPU 95A 后切片，不要直接用 PLA 预设打印；外挂料架直喂，不要走 AMS）
- **参考重量**：约 45.7 g（含支撑，PLA 密度参考值）
- **文件**：
  - `plate2_soft_gripper_finger_x2.bbs.3mf` (`md5: 774a11672a2401b2315139b4845f4c70`)
  - `plate2_soft_gripper_finger_x2.stl` (`md5: e76ade3d4844023e1027c9d47afd8750`)
