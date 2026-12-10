# MuJoCo 窗口、点云楼梯和 Go2 碰撞验收

## A · 工厂窗口

本机 WSLg，RTX 5060 Ti，1024 × 768，两个版本采用同一 CAD 装配、相机和 32 个空障碍物槽位。表中无帧率上限、物理暂停，用于测量窗口本身的渲染能力。命令为 `python tools/profile_gui_render.py factory 0 10 gpu_optimized nophys`。旧版关阴影时用 `TOGGLES=noshadow`，新版开阴影时用 `TOGGLES=shadow`。换帧 p95 是 95% 的 `glfw.swap_buffers` 调用在该时间内返回。

| 版本 | 阴影 | 空槽位送入绘制 | 实际 FPS | 换帧 p95（ms） |
|---|---|---|---:|---:|
| 基线 1b6503b | 开 | 32 | 17.1 | 66.76 |
| 基线 1b6503b | 关 | 32 | 42.8 | 26.84 |
| A | 开 | 0 | 74.7 | 14.76 |
| A | 关 | 0 | 128.0 | 9.19 |

窗口默认上限为 30 FPS。打开物理和 GPU 雷达后，以此上限运行 8 秒得到 **29.9 FPS、RTF 1.000**，换帧 p95 为 6.89 ms。旧版两档各测 8 秒，新版无上限两档各测 10 秒。带 CUDA 的全量 pytest 通过 230 项，colcon 汇总 61 项通过。
