# MuJoCo 窗口、点云楼梯和 Go2 碰撞验收

## A · 工厂窗口

本机 WSLg，RTX 5060 Ti，1024 × 768，两个版本采用同一 CAD 装配、相机和 32 个空障碍物槽位。表中无帧率上限、物理暂停，用于测量窗口本身的渲染能力。命令为 `python tools/profile_gui_render.py factory 0 10 gpu_optimized nophys`。旧版关阴影时用 `TOGGLES=noshadow`，新版开阴影时用 `TOGGLES=shadow`。换帧 p95 是 95% 的 `glfw.swap_buffers` 调用在该时间内返回。A、B 的历史数据使用当时脚本中的 Python `monotonic` / `perf_counter` 时基。C 的最终稳态验收使用 `CLOCK_MONOTONIC_RAW`。

| 版本 | 阴影 | 空槽位送入绘制 | 实际 FPS | 换帧 p95（ms） |
|---|---|---|---:|---:|
| 基线 1b6503b | 开 | 32 | 17.1 | 66.76 |
| 基线 1b6503b | 关 | 32 | 42.8 | 26.84 |
| A | 开 | 0 | 74.7 | 14.76 |
| A | 关 | 0 | 128.0 | 9.19 |

窗口默认上限为 30 FPS。打开物理和 GPU 雷达后，以此上限运行 8 秒得到 **29.9 FPS、RTF 1.000**，换帧 p95 为 6.89 ms。旧版两档各测 8 秒，新版无上限两档各测 10 秒。带 CUDA 的全量 pytest 通过 230 项，colcon 汇总 61 项通过。

## 工厂厂房屋顶楼梯

当前工厂楼梯在东北厂房南侧，末段向北跨过原建筑南边 `y=23` m。梯前参考点为 (54.79, 12.55, 0) m，接缝中心为 (59.23, 23, 12) m。三个 25 级梯段各升高 4 m，转角平台贯通相邻梯道。步面和可见墙体使用焊接网格；碰撞由同尺寸的踏步、平台和实心墙体提供。屋顶上的支撑来自原厂房 `northeast_building`。可用 `python tools/build_stairs_world.py --verify-placement` 复核原始 STL 接缝，用 `python tools/verify_stairs_walk.py factory_with_stairs` 复测地面到屋顶的行走。[MuJoCo 实景](factory-roof-stairs.png)

使用已部署的 terrain 策略和 full 碰撞配置从原点出发，Go2 在 137.690 仿真秒内连续踩过 75 级，在原建筑屋顶边缘内侧 2.13 m 停稳，末速度 0.0097 m/s。停车后至少三只足端连续承重超过 1 s，末态四只足端均在原屋面承重。独立楼梯走完 25 级，在 3.984 m 平台停稳，两条路线均无自碰。[两条路线、逐级接触与终点承重记录](roof-stairs-walk.json)

## B · 初版点云楼梯与带梯工厂

`GroundMap.pcd` 的 246,682 点用于提取楼面和踏面，`GlobalMap.pcd` 裁剪后用 123,501 点检查墙体。原点处两层楼面拟合标高为 −0.526 m 和 3.458 m。将下层移至 0 m 后，上层为 3.984 m。俯视坐标显示楼梯由三跑和两个转角平台连接。两侧回波支持连续墙板，点云分辨率不足以辨认独立扶手。[俯视图](stairs-plan.png) · [侧剖面图](stairs-section.png) · [原始范围、平台尺寸与拟合数据](stairs-measurement.json)

| 梯段（原始地图方向） | 级数 | 踏深（m） | 级高（m） | 踏面宽（m） | 末端平台高（m） |
|---|---:|---:|---:|---:|---:|
| 1，近 −Y | 8 | 0.2965 | 0.1591 | 2.055 | 1.273 |
| 2，近 +X | 9 | 0.2952 | 0.1622 | 2.147 | 2.733 |
| 3，近 +Y | 8 | 0.2982 | 0.1564 | 2.065 | 3.984 |

按楼梯局部坐标轴计，两处转角平台的点云采样范围为 2.030 × 2.607 m、2.310 × 2.403 m，上层走廊的可见部分为 6.607 × 2.851 m。建模时把平台边缘与踏步接齐，三个通行矩形依次为 2.061 × 2.323 m、2.042 × 2.454 m、6.665 × 2.561 m，板厚取 0.12 m。墙板厚度取 0.06 m。

阶段 B 初版的两张场景共用 3 个视觉及雷达网格（408 个三角形）和 34 个凸碰撞盒。工厂入口为 **(29.713, 9.984) m**，第一跑上行单位向量为 **(+0.99925, +0.03867)**。整体投影覆盖 x=26.787…34.443 m、y=8.893…15.894 m，距最近储罐 `(29, 27)` 外壁 7.252 m。以 `python tools/build_stairs_world.py --verify-placement` 对安装前的原工厂 STL 发射 6,391 条俯视射线，全部落在地面，最大标高误差为 0.00000018 m。

Go2 使用 terrain 控制器和原碰撞体从模型原点出发，两次均有全部 25 级踏步的足部接触，在上层平台四脚着地、零速停留 1 s。独立楼梯用时 33.250 仿真秒，峰值接触数 4。带梯工厂用时 66.425 仿真秒，峰值接触数 6。两次均无摔倒或自碰。[路线、足印及各平台到达时间](stairs-walk.json)

可在工作区加载 `scripts/env.sh` 和 `install/setup.bash` 后运行 `python tools/measure_stairs_pcd.py`、`python tools/build_stairs_world.py --verify-placement` 和 `python tools/verify_stairs_walk.py --help` 复核测量、生成资产和走行路线。

阶段 B 的全量 pytest（含 CUDA）通过 233 项，colcon 通过 62 项。开启物理与 `gpu_optimized` 雷达，阴影默认关闭，1024 × 768 窗口解除帧率上限各测 8 s。普通工厂为 115.3 FPS，换帧 p95 为 9.04 ms；带梯工厂为 119.2 FPS，换帧 p95 为 9.26 ms。两次 RTF 均为 1.000。

## C · 机身、四肢和负载碰撞

启动参数 `collision_profile:=full` 按连杆局部坐标拟合外壳，新增碰撞体质量为零。足端保持原有半径 17.5 mm 的球和接触参数。`collision_profile:=sparse` 可复现原代理形状。两档都使用机器人掩码 `2/1`，与世界、障碍物的 `1/1` 交互。空心支架按外包盒参与碰撞，穿过支架孔洞的物体可能提前接触。阶段 B 的两次实走使用当时的上游碰撞配置，阶段 C 的表格使用各自独立装配后的模型。

默认 CAD 装配有 34 个自动生成的碰撞盒。合并外壳在 `base` 系的范围为 x=[−0.1320, 0.3320] m、y=[−0.0970, 0.0970] m、z=[−0.0968, 0.0889] m。载荷各盒的最高点为 z=0.2074 m，倾斜安装的部件在自身坐标中拟合盒子。原装模型文件的 SHA256 与仓库清单一致。新增部件的缩放、姿态、显式护罩、推断质量和质心都通过装配测试。[碰撞回归](../../../tests/test_robot_collision.py)

### 同路线策略对照

表内依次为结果、耗时（仿真秒）、峰值接触数。到达后由同一判据验收，要求距目标小于 0.25 m、支撑面高差小于 0.04 m、机身线速小于 0.15 m/s，且至少三个原脚球接触。13 次均未摔倒，自碰撞峰值均为 0。[各路线逐项记录和终点接触力](collision-walk.json)

| 世界 | 策略 | sparse（结果 / 秒 / 峰值） | full（结果 / 秒 / 峰值） |
|---|---|---|---|
| 平地 | default | 通过 / 6.284 / 4 | 到达，1 个脚球着地 / 6.220 / 10 |
| 平地 | terrain | 通过 / 6.250 / 4 | 通过 / 6.080 / 12 |
| 双层建筑 | default | 卡首级 / 24.060 / 5 | 卡首级 / 25.020 / 17 |
| 双层建筑 | terrain | 通过 / 28.355 / 4 | 到达，2 个脚球着地 / 27.470 / 15 |
| 点云楼梯 | default | 卡首级 / 21.680 / 6 | 卡首级 / 21.900 / 15 |
| 点云楼梯 | terrain | 通过 / 33.250 / 4 | 通过 / 33.245 / 18 |
| 带梯工厂 | terrain | 见阶段 B 的上游形状实走 | 通过 / 64.510 / 19 |

平地 `default/full` 的终点误差为 0.089 m、线速 0.0017 m/s。四只小腿外壳碰撞盒共承受 145.81 N 法向力，唯一接触的左前脚球承受 3.33 N。双层建筑 `terrain/full` 已到达 1.8 m 平台，终点误差 0.071 m、线速 0.0182 m/s，三只小腿外壳碰撞盒共承受 82.07 N。两项均因原脚球接触数不足未通过。相同路线的 `sparse` 均以四个脚球着地通过。两张实测楼梯的 `terrain/full` 都有全部 25 级的足部接触，且在上层平台停稳。

### 复现

在已构建的工作区加载 `scripts/env.sh`、`install/setup.bash`。策略验收使用独立的部署权重和默认 home，跟踪同一组路点，前进速度指令上限 0.83 m/s。独立楼梯和工厂共用带刚体变换的楼梯路线。测试脚本只向控制器发送机体速度指令，记录真实接触，并在目标位置发出零速指令 1 仿真秒。[实走脚本](../../../tools/verify_stairs_walk.py)

```bash
for profile in sparse full; do
  for controller in default terrain; do
    python tools/verify_stairs_walk.py flat building two_floor_stairs \
      --controller "$controller" --collision-profile "$profile"
  done
done
python tools/verify_stairs_walk.py factory_with_stairs --controller terrain --collision-profile full
```

按档位复测计时，可在性能脚本前设置 `COLLISION_PROFILE=sparse` 或 `COLLISION_PROFILE=full`。单步用 `python tools/profile_physics_tick.py factory terrain gpu_optimized 16 2200 0.5`，窗口吞吐用 `python tools/profile_gui_render.py factory 0 8 gpu_optimized nophys`。默认启动窗口的命令见[工作区 README](../../../README.md#点云楼梯和两个工厂入口)。

### 工厂单步与渲染开销

RTX 5060 Ti，`terrain`、`gpu_optimized`、40 ms 批处理，每种碰撞配置串行测 3 轮。每轮丢弃开始的 200 个物理步，统计随后 2,000 个物理步。下表列出三轮均值的中位数。单步预算为 5 ms。`sparse/full` 在同一原始单调墙钟上交替测量，基线一列为渲染优化前、沿用原脚本时基的单轮参考。

| 每个物理步的工作（ms） | 基线 | sparse | full |
|---|---:|---:|---:|
| `mj_step` | 0.070 | 0.070 | 0.078 |
| 更新姿态和接触 `mj_forward` | 0.057 | 0.051 | 0.061 |
| 定时雷达批处理分摊 | 0.192 | 0.191 | 0.180 |
| 含策略、传感器、状态复制的完整循环 | 0.565 | 0.575 | 0.555 |

`mj_step` 增加 0.008 ms，占 5 ms 预算的 0.16%。整轮均值在 `sparse` 为 0.539–0.579 ms，在 `full` 为 0.551–0.578 ms。两档送入窗口的 scene 均为 42 个图元，进入雷达可见组的几何体均为 69 个。工厂单窗口不限帧、物理暂停、阴影关闭时，`sparse/full` 分别为 136.7/134.2 FPS，换帧 p95 为 7.87/8.15 ms，`mjr_render` 平均为 0.29/0.31 ms。计时存在波动，几何计数确认新增 34 个盒均未进入绘制或射线集合。带梯工厂开物理和 GPU 雷达、默认 30 FPS 上限，单个 MuJoCo 窗口实测 30.0 FPS、RTF 1.000。

`full` 在启动时多编译一次场景，以读取应用 MJCF 的默认类、网格缩放与姿态后的顶点。普通工厂 + CAD 装配 + CPU 雷达，单线程 OpenBLAS 的三次进程内热启动中位数为 `sparse` 97.2 ms、`full` 203.2 ms（装配阶段计时）。新增质量为零，保留四肢和机身原惯量。

三个 ROS 包均已构建。最终全量 pytest（含真实 CUDA 后端）252 项通过，colcon 62 项通过、零跳过。pytest 保留环境中已有的 SciPy/NumPy 版本提示及 ROS xacro 的 Python 兼容提示。

### ROS、MuJoCo 与 RViz 同时运行

在域 143 启动已安装的两个入口，使用 `controller:=terrain gui:=true rviz:=true lidar_backend:=gpu_optimized`。确认 RViz 已接入、`/livox/points` 收到 `livox_frame` 坐标系的非空米制点云后预热 8 s，再观察 20 s。帧率由 MuJoCo 窗口实际换帧数计算。RTF 同时根据物理线程的固定步数和 DDS 收到的 `/clock` 核对。两种计时均以原始单调墙钟为基准。

首次长窗验收中，带梯工厂开阴影的物理 RTF 为 0.904，关阴影为 0.976。普通工厂分别为 0.981 和 0.995。实测 Humble 的 10 ms 定时器在被延迟 81.9 ms 后只触发一次。原来每次回调仅推进一步，错过唤醒便会少走物理时间。本机 WSL 的 Python `monotonic` 在一段 19.021 s 的原始墙钟区间只前进 17.924 s。最终物理与窗口调度采用同一原始单调钟，固定步按绝对到期时间结算。单次唤醒最多补四步，一步预算用尽即交还 ROS 执行器。恢复、重置和超过 250 ms 的长停顿均重新对时。窗口跳过过期帧。

最终实测如下。点云频率按接收端墙钟计，四次均校验了非空 `livox_frame`，并确认 RViz 与仿真节点正常退出。

| 已安装的默认世界 | 阴影 | MuJoCo FPS | 换帧 p95（ms） | 物理 RTF | `/clock` RTF | 点云 Hz |
|---|---|---:|---:|---:|---:|---:|
| 普通工厂 | 关 | 29.95 | 14.66 | 1.000 | 1.000 | 10.00 |
| 普通工厂 | 开 | 29.95 | 22.34 | 1.001 | 1.001 | 10.05 |
| 带梯工厂 | 关 | 30.00 | 16.41 | 1.000 | 1.000 | 10.00 |
| 带梯工厂 | 开 | 29.75 | 26.73 | 1.000 | 1.000 | 10.00 |

## 文件索引

| 交付 | 文件 |
|---|---|
| 窗口与槽位过滤 | `src/go2_mujoco_sim/go2_mujoco_sim/render_window.py`、`tests/test_camera_controls.py`、`tests/test_viewer_budget.py`、`tools/profile_gui_render.py` |
| ROS 参数与入口 | `src/go2_mujoco_sim/go2_mujoco_sim/node.py`、`src/go2_mujoco_sim/config/simulation.yaml`、`src/go2_mujoco_sim/launch/{only_robot,only_robot_withstair}.launch.py`、`src/go2_mujoco_sim/go2_mujoco_sim/ros_interface.py`、`tests/test_ros_interface.py`、`tests/test_state_messages.py`、`tests/test_wall_pacing.py` |
| 测量、世界与资源 | `tools/measure_stairs_pcd.py`、`tools/build_stairs_world.py`、`src/go2_mujoco_description/worlds/{two_floor_stairs,factory_with_stairs}.xml`、`src/go2_mujoco_description/worlds/meshes/stairs_{steps,sides,landings}.obj`、`tests/test_two_floor_stairs.py` |
| 装配碰撞与策略 | `src/go2_mujoco_sim/go2_mujoco_sim/{core,robot_collision}.py`、`tests/test_robot_collision.py`、`tools/verify_stairs_walk.py`、`tools/profile_physics_tick.py`、`tools/lidar_benchmark.py` |
| 操作说明与验收数据 | `README.md`、`docs/{ARCHITECTURE,HANDOFF,ROS_INTERFACES}.md`、`docs/reports/lidar-batching/README.md`、本目录的 Markdown、测量图及 JSON |
