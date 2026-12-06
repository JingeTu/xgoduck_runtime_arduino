# XGO-Duck 头部人脸追踪设计

- 日期：2026-12-06
- 状态：待评审（已过一轮 builder check）
- 范围：`xgoduck_runtime_arduino` App 侧
- 实机：<duck>（<duck-ip>），App 0.3.9

> 评审后修订：0.3.9 的实际摄像头预览走 9528 media service，不是 `python/camera.py`；追踪改为复用该服务取帧，不再独占相机。另补充了 handback、policy head 风up、head 命令封锁、降级状态等安全细节。

## 1. 背景与目标

让 XGO-Duck 用装在眼睛里的 USB 摄像头追踪用户的脸：用户在前方移动时，头部 yaw/pitch 跟随，让人脸保持在画面中心附近。**只做头部跟随，不做身体转向或走动跟随**（后续阶段）。

目标：

- 在板端 CPU 实时运行，不依赖 H / 1080Ti。
- 不影响 50 Hz 步态策略和腿部控制。
- 追踪可开关，默认关闭。
- 丢脸、模式切换、跌倒、相机断开时安全回退。
- 为后续“认人 / 表情 / 注意力”留出异步接口（可放 H），但不进闭环。

非目标：

- 身体或步态跟随。
- v1 不在走路时追踪（只站立；走路时暂停并回退，后续版本再开放）。
- 人脸身份识别、情绪识别、多人优先级。
- 追踪时同时独占摄像头（改为复用 media service，预览可共存）。
- 用 policy 的 head 通道做闭环。

反目标：

- 不能因为追踪让机器人产生未预期的大幅动作。
- 不能阻塞或显著拖慢 50 Hz 控制循环。
- 不能覆盖腿部或嘴部关节。

## 2. 实测约束（2026-12-06）

| 项目 | 实测 |
| --- | --- |
| 相机 | Depstech USB `0c45:636b`，`/dev/video0`，640×480 MJPG，实际约 15 fps |
| 相机安装 | 眼睛内，随头部转动；画面方向正常 |
| 实际预览路径 | 9527 `/api/media/*` → `python/media_proxy.py` → 9528 media service（`python/voice_media.py` 的 `MediaBench` + `tools/device-test/server.py`，用 `v4l2-ctl` 采集） |
| `python/camera.py` | 只被 `tools/test-camera.py` 使用，不是 0.3.9 App 的实时预览 |
| AI chat 取图 | `USBVision.capture` 直接调用同一个 `bench.camera_start()`，读 `bench.jpeg` |
| 板端 | QRB2210 4×A53，3.6 GB RAM；无 NPU；GPU 不参与 |
| 控制循环 | 50 Hz；policy 推理 mean 2.9 ms；feedback ~100 Hz |
| CPU 现状 | `main.py` ~50–60%，`voice_process.py` ~100%；4 核，约 37% idle |
| OpenCV | App venv 的 cv2 4.13.0，**没有 dnn 模块** |
| YuNet | 完整 OpenCV 4.13 wheel 临时验证：256×256 约 45 ms/帧，320×320 约 44–61 ms/帧，480×480 约 96 ms/帧 |
| 检测效果 | 用户只露下半张脸时，256 输入置信度 0.74，框约 42×34 px |
| head 关节 | ID30 neck pitch、ID31 head pitch、ID32 yaw、ID33 roll；ID34 mouth |
| 训练范围 | head_yaw ±1.4 rad（±80°），head_pitch ±1.1 rad，head_roll ±0.31 rad |
| Policy head 通道 | yaw +0.5 rad → 实际约 28°，约 2 s（约 12°/s），偏慢 |

**安全事件（2026-12-06）**：通过 policy 的 head 通道下发 `head1=+0.5 rad` 后，policy 输出了极端动作：ID30 从约 25° 跳到 -131°，ID32 yaw 到 50°，机身 pitch 41.7°、roll 25.5°。立即切到 `hold`，角度回到 ID30 27°、ID32 -0.3°，recovery 无异常、无 fault。**结论：policy 的 head 通道不能用于追踪，必须直接覆盖头部关节。**

## 3. 方案对比与决策

### 3.1 相机位置

- **A. 眼睛/头部（已安装，选中）**：视线即相机视线，近处无视差；视场约 60–75°，人走出画面会丢，需要回中/搜索；线缆过颈。
- B. 身体固定 + 头部指向：画面稳定、视野宽；但相机不在眼睛，近距离有视差。否决。

### 3.2 头部控制路径

- A. Policy head 通道（`controller.command(head=...)`）：现有接口，但慢（约 12°/s），大命令会触发 policy 的 out-of-distribution 动作（见安全事件）。**否决。**
- **B. 直接覆盖头部关节（选中）**：在 50 Hz 控制循环里，策略算完 target 后替换 ID30–33，保留腿和嘴；限位 + 斜率限制。响应快，与步态解耦。
- C. 绕过 controller 直接写 MCU：会和 controller 抢总线。否决。

### 3.3 检测器

- **A. YuNet + 完整 OpenCV（选中）**：256×256，约 45 ms/帧，鲁棒，`cv2.FaceDetectorYN` API 简单；代价是增加 `opencv-python-headless` 依赖（约 32 MB wheel / 90 MB 安装）。
- B. ONNX Runtime + 自定义 YuNet/BlazeFace 后处理：不加依赖，但后处理代码多、易错；作为依赖不可用时的 fallback。
- C. Haar cascade：零依赖，但 320×240 约 56 ms，只适合正脸；实测未检出侧脸。否决。
- D. 板载 `ncnn-yolo` 服务：非官方配置，实测 YOLO 帧率不够，且多一个服务。否决。
- E. H / 1080Ti：网络往返和抖动不适合闭环；只用于异步语义任务。

### 3.4 计算位置

- **本机 CPU（选中）**。不启用 GPU/NPU；弱 GPU 不参与。
- H：后续可选，低频异步。

## 4. 架构

```text
[9528 media service]  v4l2-ctl 640×480 MJPG ~15 fps
  /api/camera/start, /api/camera/frame (latest JPEG)
        ▲ HTTP (X-Device-Test: 1)
        │
[face_track worker process]
  poll frame → cv2.imdecode → resize 256×256 → YuNet
  → 最大/最近人脸框 + 5 个关键点
  → JSON line: {ts, found, box, score, detect_ms, fps}
        │ stdout pipe
        ▼
[main.py / face_tracker reader thread]
  → HeadTracker 状态: bearing_yaw_deg, bearing_pitch_deg, found, ts
        ▼
[Controller.run @50 Hz]
  policy inference（腿+头）→ target[MOTOR_IDS]
  if tracking active & mode safe:
      target[ID30..ID33] = 闭环头部目标（限位、斜率限制）
  腿和嘴不动
        ▼
[STM32 / servos]
```

用独立 worker 进程的理由：把 DNN 计算和 HTTP/JPEG 解码隔离在 50 Hz 策略/GIL 之外；worker 崩溃或 media service 失败不影响运动控制。worker 只输出小段 JSON，不传帧。

**不新增摄像头 owner**：0.3.9 的 media service 已经是相机 owner。追踪 worker 通过 9528 的 `/api/camera/start` 和 `/api/camera/frame` 取帧；不打开 `/dev/video0`。因此网页预览、AI chat 的 `USBVision.capture` 和追踪可以共存，不需要 409，也不需要修改 `python/camera.py`（它是 dead code）。

### 4.1 相机/帧源协调

- worker 启动时调用 `POST http://127.0.0.1:9528/api/camera/start`（带 `X-Device-Test: 1`），然后以约 15 Hz 轮询 `GET /api/camera/frame`。`/api/camera/frame` 会刷新 `last_view`，media service 的 20 s 空闲释放不会在追踪期间触发。
- `/api/camera/frame` 返回最新 JPEG；worker 用 `cv2.imdecode` 解码。若返回 503：
  - 先读取 `/api/status` 的 `camera.running`；
  - 若相机被用户停止，worker 重试一次 `camera/start`；仍失败则暂停追踪并上报 `camera stopped`，不静默抢相机。
- 预览的 `camera/stop` 或 media service 重启会停止相机；worker 检测到连续失败后暂停追踪，handback 回 policy，并在状态里显示原因。用户重新开启追踪时再启动。
- media service 的 `camera_start` 是幂等的；预览、chat 取图和追踪共用同一路采集，不打开第二个 `/dev/video0`。
- 不修改 `python/camera.py` / `camera_capture.py`（只被测试工具使用）；`media_proxy.py` 不需要加 409。
- 注意：media service 在 `voice_process.py` 里；如果 voice 进程重启，相机停止，追踪必须能检测并暂停。

### 4.2 检测 worker

- 帧源：9528 `/api/camera/frame`，JSON/JPEG；使用 `requests`（已在 requirements）或 `httpx`。
- 检测：`cv2.FaceDetectorYN`，模型 `python/models/face_detection_yunet_2023mar.onnx`（227 KB，MIT），输入 256×256（可配置 320）；score 0.6，NMS 0.3，top_k 5000。
- 选择：取面积最大的脸；若与上次目标接近，优先保持（迟滞）；忽略小于 24 px 或 score < 0.6 的框。
- 输出：每帧一行 JSON：`{"ts": ..., "found": true, "box": [x, y, w, h], "score": ..., "detect_ms": ..., "fps": ...}`；未找到输出 `found: false`。
- 启动：`sys.executable -u python/face_track_worker.py`；设置 `OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`；worker 内 `cv2.setNumThreads(2)`。
- 生命周期：API 开启时启动，关闭/异常/App 退出时终止；主进程 reader 线程读 stdout；超时或退出则禁用追踪并记录 `last_error`。

### 4.3 追踪控制（controller）

在 `Controller.run` 的 target 计算之后、`_send_motion_locked` 之前：

```python
if tracker.active and mode == 'policy' and not suspended():
    apply_head_tracking(target, fb.angles, tracker.bearing)
```

- 方位角：worker 给出人脸中心相对画面中心的误差；控制器用闭环形式：
  - `yaw_target = measured_yaw + sign_yaw * bearing_yaw`
  - `pitch_target = measured_pitch + sign_pitch * bearing_pitch`
  - 相机安装 offset 在“实测角 + 误差”中抵消。
- pitch 分配：相机俯仰约等于 neck pitch（ID30）与 head pitch（ID31）之和。把 delta 分配到两轴（初始 50/50，可配置），各自限位。
- yaw：ID32；roll（ID33）保持中性、不动。
- 限位（初始保守，实机标定后放宽）：yaw ±60°（训练上限 ±80°）；pitch 总计 [-20°, +45°]；分别限位。
- 斜率：最大 90°/s（50 Hz 下 1.8°/tick），可配置。
- 死区：误差 < 1.5° 不更新，避免抖动。
- 丢脸状态机：
  - `TRACKING`：0.3 s 内有脸，持续更新。
  - `HOLD`：0.3–0.8 s 无脸，保持最后目标。
  - `RETURN`：> 0.8 s，用 1.5 s 缓慢回中。
  - `IDLE`：回中后不动。
  - 可选 `SEARCH`（v1 不做）：2 s 后缓慢 ±20° 扫描。
- **Handback（必须）**：追踪关闭、暂停、worker 崩溃、模式切换、fall/recovery、低电量、相机停止等所有退出路径，都不能在一个 20 ms tick 内把头部从追踪角度跳回 policy/home。控制器进入 `HANDOFF` 状态：以 `max_slew_dps` 朝“当前模式下的正常 target”收敛（policy 输出 / hold 的 default pose / fall 的 getup target），进入死区后清除覆盖。fall/recovery 时目标切到 getup policy，ramp 仍然限速但尽快完成；不因为 handback 影响恢复。追踪重新开启时，从实测角继续，取消 handback。
- **policy head 防风up**：追踪期间 `policy.infer` 的 head 切片（`action[5:9]`、`_act_filt[5:9]`、`prev_action[5:9]`）置 0，避免 policy 在后台积累一个大的 head 动作，handback 时突然释放。实测头角仍在 obs 的关节位置里，policy 能看到。policy 的 head 输出被覆盖，不影响腿。
- **所有外部 head 命令在追踪期间拒绝**（不只 voice/MCP）：`/api/command` 的 head、cockpit 的 head_left/head_right/head_center、gamepad head、`MotionAccess` 的 head action、voice/MCP `SetHead`。统一在 `Controller.command` 入口检查：tracking active 且 `head is not None` 时抛 `ValueError('face tracking owns the head; disable face tracking first')`。追踪内部走专用方法，不经过该入口。
- 安全让位（任一成立即 `suspended`，并 handback）：
  - `mode != 'policy'`
  - `roller_mode`
  - `degraded_stand_hold` / `policy_missing` / getup policy active
  - `arm_pending`
  - `recovery` 非正常 walk / fall / getup
  - `sitstand`、`pick`、`roulade`、`kick`、`action_preparation`
  - `fault_hold`、`bridge_recovery`、stall `retreat`/`disarmed`
  - battery 非 `normal`
  - head 舵机 ID30–33 反馈缺失/过期（`fb.mask`、`feedback_age_ms`、`control_ready`、`full_robot_ready`）
  - **仅站立**（已确认）：`twist != [0, 0, 0]` 时暂停并 handback；走路策略继续，只是头部不再追踪。
- 每 tick 重新检查上述条件，不能只在 enable 时检查。
- policy observation：追踪期间把 head 观测置 `[0, 0, 0, 0]`，避免把大 head 命令喂给 policy。
- 启用前置条件：`mode=policy`、`twist == [0, 0, 0]`、直立稳定、`full_robot_ready`、无 fault、head 反馈新鲜；否则拒绝启用并给出原因。

### 4.4 API / 状态

- `POST /api/face-track`：`{"enabled": true|false}`。
- `GET /api/status` 增加 `face_tracking`：
  `{enabled, state, suspended_reason, face_found, score, box, fps, detection_ms, bearing_yaw_deg, bearing_pitch_deg, target_yaw_deg, target_pitch_deg, last_error}`。
- 可选 cockpit 按钮；v1 先用 API，后续接 UI。
- 追踪开启时，所有 head 命令返回 400/错误信息；不需要改媒体预览的 409（预览可共存）。

## 5. 依赖与部署

- `python/requirements.txt` 增加 `opencv-python-headless==4.13.0.92`（aarch64 manylinux wheel，约 32 MB；安装后约 90 MB）。它会 shadow 现在无 dnn 的 cv2；venv 的 site-packages 优先于 `/usr/local`。
- 需要验证：完整 wheel 下 media service 的预览仍正常（media service 用 `v4l2-ctl`，不依赖 cv2，风险低）；App 其他 cv2 使用不受影响。
- 模型：`python/models/face_detection_yunet_2023mar.onnx`（227 KB），附 MIT LICENSE / 来源说明。
- 板端当前约 2.6 GB free；依赖增加可接受。安装/构建时间会增加。
- 若依赖不可接受：fallback 到 ONNX Runtime + YuNet 后处理（`onnxruntime` 已在 requirements），或 BlazeFace；不改控制架构。
- 部署到板子：按现有 App 更新流程重建 venv / 重启 App；不需要改 STM32。
- 本地 runtime 仓库当前有未提交改动；实现应在单独分支 / worktree 进行，避免和现有工作混在一起。

## 6. 标定

- 相机水平/垂直 FOV：用已知目标测，或用厂商值做初值；闭环对绝对 FOV 不敏感，可先用线性增益。
- yaw/pitch 符号：小角度直接覆盖后观察画面移动方向；存 `sign_yaw`、`sign_pitch`。
- pitch 分配权重：初始 0.5/0.5；保证两轴都不撞限位，且相机光轴俯仰符合预期。
- 机械限位：支撑机器人，小步进测试 yaw/pitch 实际可达范围；存配置。
- 配置：`data/face-track.json`，字段含 `enabled`、limits、`max_slew_dps`、`deadband_deg`、`lost_hold_s`、`return_s`、`score_threshold`、`min_face_px`、`detect_size`、`sign_yaw`、`sign_pitch`、`pitch_split`。启动时校验，缺失用默认值。

## 7. 测试与验收

单元测试：

- bearing / 角度换算、限位、斜率、死区、丢脸状态机、多脸选择、配置校验。
- handback：从极限角度关闭追踪，目标按斜率回到 policy target，不跳变。
- 合成 box / 角度序列喂 controller 的 apply 函数，不依赖相机。

实机：

- 检测：≥ 12 fps，`detect_ms` ≤ 80 ms；`/api/status` 的 `inference_hz` 保持约 48–50，`loop_missed` 无显著增加。
- 行为：0.5–1.5 m，慢速左右/上下移动，人脸保持在画面中央 ±10% 宽度内；滞后 < 0.5 s；无振荡。
- 丢脸：遮挡后 0.8 s 回中；恢复后重新跟踪。
- 相机：预览开/关、chat 取图、media service 重启、用户按 Stop camera、相机拔插；追踪暂停/恢复，不抢相机、不崩。
- 安全：关闭追踪、切 mode、fall/recovery、worker crash、低电量、head 反馈丢失；头部 handback 限速，腿不动。
- 走路门控：站立时启用追踪，然后给 twist 开始走路；追踪应暂停、handback，走路策略继续，不因追踪中断。
- 命令封锁：tracking 开启时，web `/api/command` head、cockpit、gamepad、voice/MCP `SetHead` 都返回明确错误；关闭后可恢复。
- 回归：追踪关闭时，走路、sit/stand、pick、roulade、kick、voice `SetHead`、相机预览不受影响。

## 8. 风险与未决

- 头部直接覆盖对 policy 平衡的影响：头部质量小，慢速限幅应可接受；需实测。若影响大，降低 slew 或只在站立时启用。
- 相机 15 fps + 45 ms 检测：闭环带宽有限；慢速跟随可以，快速移动会滞后。后续可换 30 fps 相机/供电 hub，或 320 输入提高小脸检测但增加耗时。
- 视场窄：人走出画面会丢；v1 回中，后续可选扫描或宽角镜头。
- 完整 OpenCV 依赖与 App 构建：需验证安装、体积、现有预览；若不兼容，改用 onnxruntime fallback。
- media service 由 `voice_process.py` 持有；voice 进程重启/崩溃会让相机停止。追踪必须检测并暂停，不能假设相机一直在。
- 相机 / hub 降速问题（见 `docs/usb-camera.md`）：断连后可能降到 12 Mbps / 160×120 / 5 fps；追踪需检测低帧率并报错，不要静默。
- 多人场景：v1 只取最大/最近的脸，不认人。
- policy head 通道事故：明确禁止用于追踪；代码评审时检查没有回退到该路径。

## 9. 留给实现者 / 待用户确认

- **已确认**：v1 仅站立不动时追踪；`twist == [0,0,0]` 才启用，走路时暂停并 handback。走路时追踪留到后续版本，需要额外的平衡测试。
- 具体 FOV、符号、pitch 分配、限位、增益的实际值（实机标定）。
- worker 用进程还是线程（本文推荐进程；若实测 GIL/延迟无问题，可简化）。
- cockpit 开关的 UI 细节。
- 是否支持 hold 模式下的头部追踪（v1 只 policy）。
- H 异步语义接口（后续）。
