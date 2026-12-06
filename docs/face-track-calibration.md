# 头部人脸追踪：上板校准记录

日期：2026-12-06
实机：<duck>（<duck-ip>），App 0.3.9

## 当前有效参数

| 参数 | 值 | 说明 |
| --- | ---: | --- |
| `sign_yaw` | -1 | 实测左右方向与直觉相反 |
| `sign_pitch` | -1 | 正 pitch 抬头；脸在下方时需要负增量 |
| `max_slew_dps`（yaw） | 45 | 60 在约 12 fps、50–100 ms 视觉延迟下出现左右极限环 |
| `pitch_slew_dps`（pitch） | 90 | 抬头单独加速；yaw 仍保持 45 防摆 |
| `deadband_deg` | 4 | 配合 45°/s 抑制抖动 |
| `lost_hold_s` / `lost_return_s` | 0.6 / 1.5 | 短暂丢检不立刻回中 |
| `return_time_s` | 1.5 | 丢脸回中时间 |
| `pitch_split` | 0.5 | neck/head pitch 各承担一半 |
| yaw / pitch 限位 | ±60° / 0–45° | 45° 上限曾顶到；可按机械实测放宽 |
| `hfov` / `vfov` | 70° / 54° | 初步值，未做完整内参标定 |
| `detect_size` | 192 | 脸在画面里较大；192 比 256 明显快 |
| `score_threshold` / `nms` | 0.55 / 0.3 | |
| `min_face_px` | 24 | 帧坐标 |

## 已观测结果

- 45°/s + 4° 死区下，连续 12 次采样全部检出人脸，`error_x` 稳定在约 ±0.03～0.12，头 yaw 不再来回摆。
- 检测耗时约 40–100 ms（192 输入，含 HTTP 取帧 + JPEG 解码 + YuNet），约 12–13 fps。
- 90°/s pitch 下，从检测到脸到头 pitch 到位约 0.5 s；从 home 31°/19° 到 49°/25°。
- 脸不在中位视野时不会主动搜索：实测有一次约 2.8 s 才首次检出，随后抬头。若需要更快的“抬头捕获”，需要加启用后的抬头/扫视搜索。
- 当前相机 640×480 MJPG，实际约 15 fps。

## 已知问题 / 未完成

1. **`data/face-track.json` 在 App 启动时被清成 0 字节**。板端目前是在 `python/main.py` 里强制写入上述标定值；worker 使用容错加载 + 环境变量覆盖。持久化路径需要修。
2. **板端代码是手工移植到实际 0.3.9 上的**：板子的 `controller.py` 比本地仓库基线新（含 `_roller_pose`、stall recovery 等）。本地 `feat/face-tracking` 分支基于旧基线；合并前应先把板端 0.3.9 源码同步回仓库，再 rebase/重放功能。
3. **不是开机自启动**：App 会自启，但 `FaceTracker` 默认 disabled，每次启动后需调用
   `POST /api/face-track {"enabled": true}`，且要求 policy、站立稳定、head 反馈正常。
4. 启动时 App 可能会进入 policy；站立支撑不足会触发 stall/getup。上板测试时应先扶稳/放正。
5. 头部 pitch 45° 上限在本次测试中经常顶到；想覆盖更高的脸位，需要放宽限位或加搜索，并做机械验证。

## 参考配置

```json
{
  "sign_yaw": -1.0,
  "sign_pitch": -1.0,
  "max_slew_dps": 45.0,
  "pitch_slew_dps": 90.0,
  "deadband_deg": 4.0,
  "lost_hold_s": 0.6,
  "lost_return_s": 1.5,
  "detect_size": 192,
  "score_threshold": 0.55
}
```
