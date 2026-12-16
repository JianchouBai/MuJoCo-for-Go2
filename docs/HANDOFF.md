# 交接

2026-12-15 在工厂装配模型上接入两个独立 ROS 进程 `gas_sensor`、`wind_sensor`，测量使用 `compute_base` 上的三个实际站点。GasTrace 主工作区按顺序运行 `./run_mujoco.sh spawn_group:=f4` 和 `./run_gaden.sh`。初装或切换分支需构建 `olfaction_msgs`、`gaden_player` 和 `go2_mujoco_sim`，播放器要有 `/gaden_player/playback_step`。读取接口与单位见 [ROS 接口](ROS_INTERFACES.md#气体和风速风向)。端侧策略仍使用原有 GADEN 服务查询。

在 RTX 5060 Ti 上执行 `GO2_TEST_GPU=1 python -m pytest -q tests`，296 项通过。`colcon test --packages-select gaden_player` 的 3 项测试通过。使用 `factory_with_stairs`、`terrain`、`gpu_optimized` 无窗口运行，验证了等待回放、连续 18 组同时间戳数据、暂停、重置、恢复、回放离线和重新连接。重置后首组时间为 0.150 仿真秒。

2026-12-09 起，部署目标为 x86_64 WSL2。清理旧部署用例后，在本机 RTX 5060 Ti 上运行 `GO2_TEST_GPU=1 python -m pytest -q tests`，198 项全部通过。

安装和启动见 [README](../README.md)。2026-11-27 的 Jetson 验收目录为 `/home/bjc/WorkSpace/ws_mujoco`。本地 `main` 已快进合入 `feature/go2-sim` 的实现提交 `f2f2025`。正式目录使用独立重建的 `.venv`、通过哈希校验的基础和地形策略资产，以及在该目录构建的三个 ROS 包。

用户已在正式目录验证运行。2026-11-27 已移除 Go2 仿真和相机调试工作树，保留已合入 main 的本地分支 `feature/go2-sim` 和 `feature/camera-drag`。历史录包、地图与运行日志现位于正式目录的 `.runtime/`，两份开发评审记录位于 `.superpowers/retired/`。迁移时按 SHA-256 校验了 389 个文件。清理后从正式目录加载 building 场景和 terrain 策略，物理推进 0.1 秒后取得 11,864 个雷达回波；对归档录包离线复核了 400 对扫描。

2026-11-27 在正式目录复验，三个包的安装前缀均位于该目录。pytest 通过 123 项，colcon 汇总 60 项、0 错误、0 失败、1 跳过。用域 89 在本机启动双层建筑和地形策略（无窗口），从另一进程收到 10 对同时间戳的 Livox 和 PointCloud2 扫描。按仿真时间计，点云 10.01 Hz、IMU 200 Hz、时钟 100 Hz，停止后仿真节点正常退出。

## 点云楼梯工厂

`only_robot.launch.py` 默认普通工厂，`only_robot_withstair.launch.py` 默认带梯工厂，`two_floor_stairs` 用于单独复测楼梯。两入口默认 `collision_profile:=full`，原形状对照可选 `sparse`。在实测楼梯上选择 `controller:=terrain`。全包络下，小腿外壳也可能承担地面反力，以脚球接触数判停时要查看实际承重。测量图、几何尺寸、安装位置、走行结果和窗口性能见[验收记录](reports/mujoco-improvements/README.md)。

## x86_64 多位姿 GPU 雷达

本次交付位于独立 worktree `ws_mujoco-lidar-batch`、分支 `perf/mid360-multipose`，基于 `e76fbd1`。ROS 继续默认使用 `gpu`，离线 API 继续默认使用 `cpu`。RTX 5060 Ti 实测选用 `lidar_backend:=gpu_optimized lidar_batch_ms:=40 sensor_mode:=timed`。项目内 `optimized_lidar.py` 管理固定与运动几何体和设备缓冲，`optimized_kernels.py` 复用固定资产的几何函数。中途重置会丢弃待算段并使静态位姿缓存失效。

构建后按 [README](../README.md) 启动；在已加载环境中运行 `GO2_TEST_GPU=1 python -m pytest -q tests`。窗口对照可用 `python tools/lidar_benchmark.py .runtime/recheck --world factory --case E --launch-arg lidar_batch_ms:=40` 复跑。每轮选新的输出目录，程序启动并关闭专属本地 ROS 域中的实例。长稳测试另加 `--seconds 1800 --warmup 10 --audit-timed`，会逐帧核对两路消息、束序和发射时间。桌面测试、与历史 Jetson 数据的适用范围及当时的回归结果见[本轮报告](reports/lidar-batching/README.md)。

本机工厂 headless 连续 30 分钟实收 17,966 对点云，9.981 Hz 墙钟、RTF 0.9981、IMU 200 Hz 仿真频率。扫描缺失和重复均为零，进程树 RSS 在 658.789–658.805 MiB 之间。GUI 单独测得 8.887 Hz、RTF 0.891。该次 x86 pytest 记录为 167 项通过、4 项旧部署测试失败，colcon 60 项通过。原始分钟统计见[长稳记录](reports/lidar-batching/soak.json)。

## Jetson 上的 GPU 雷达和 CPU 物理

以下为 2026-11-30 的 Jetson 历史测量。该次 ROS 测试使用 `lidar_backend:=gpu`，设备为 Orin 的 `cuda:0`。GPU 计算 MID360 对场景和机身的射线交点，CPU 执行原生 MuJoCo 动力学、碰撞、策略推理和消息组装。Python 离线 API 保留 CPU 默认值。当时使用 Warp 1.11.0 和 MuJoCo-LiDAR v0.3.5 的 Warp 模块。实现位于 `gpu_lidar.py`、`lidar.py`、`core.py`，ROS 入口见 `node.py`、`only_robot.launch.py`、`simulation.yaml`。

运行 `GO2_TEST_GPU=1 python -m pytest -q tests` 得到 138 项通过。三个场景均以同一轨迹和发射时刻比较 CPU/GPU 回波。对特殊后置安装的 45° 向下射线，原 CPU 批量查询遗漏壳体顶面。MuJoCo 单束参考与 GPU 都测得距壳体 0.019799 m，GPU 正确屏蔽该束。工厂真实 ROS launch 收到 10 对 Livox/PointCloud2 扫描，平均每帧 8,348 点，IMU 为 200 Hz 仿真频率。

工厂站立，timed 模式每仿真秒发射 20 万束，扫描频率 10 Hz，RViz 关闭。预热后每轮测量 15 个墙钟秒。下表中的 GPU 占用取自 tegrastats 的整机 GR3D 活跃度，实时率为仿真时间与墙钟时间的比值。每种 GPU 雷达配置测两轮，列出两轮各自均值构成的范围。

| 雷达 / MuJoCo 窗口 | GPU 平均占用 | 点云墙钟 Hz | 实时率 |
| --- | ---: | ---: | ---: |
| GPU / 无窗口 | 24.3–25.8% | 7.30–7.69 | 0.731–0.769 |
| GPU / NVIDIA OpenGL | 62.1–64.4% | 4.35–4.37 | 0.438–0.440 |
| GPU / Mesa llvmpipe | 24.1–28.3% | 6.15–6.19 | 0.617–0.626 |
| CPU / 无窗口（单轮对照） | 0.0% | 6.85 | 0.685 |

原生与软件窗口均在现有 X11 桌面 `:0`，分辨率 1024×768。软件窗口测试仅对子进程设置 Mesa 环境，确认 OpenGL renderer 为 llvmpipe，同时 CUDA 雷达使用 Orin。原始报告存于当时的验收工作区 `.superpowers/gpu-lidar/bench-kalkzeca/` 和 `.superpowers/gpu-lidar/cpu-window-kluq7_gt/`。

单独统计两个查看器在预热后 15 秒内完成的 GLFW 缓冲交换。NVIDIA 窗口提交 396 帧（26.4 FPS），llvmpipe 窗口提交 4 帧（0.27 FPS）。两次补测均在实际窗口内读取 renderer，使用原有按绘制耗时调节刷新周期的逻辑。数据见 `.superpowers/gpu-lidar/fps-whxul_et/summary.json`。

## GasTrace 工厂场景

2026-11-27 在正式工作区的 `main` 检出中加入 `world:=factory`。场景位于 `src/go2_mujoco_description/worlds/factory.xml`。原始 STL 的提交和 SHA-256 见 [资产记录](../third_party/NOTICE.md)。保留原工厂的米制平移和 Go2 在原点的完整 `home`。网格用于显示和 MID360 射线，42 个厂房、棚架、支柱及罐体代理另加场内地面和两侧墙供接触计算。在 MuJoCo 3.9.0 中，工厂的多组 MJCF replicate 会使编译后 home.ctrl 归零，因此按实际位置显式列出几何。加载器支持通过 ROS 包定位场景网格。场景选择位于 `node.py` 和 `only_robot.launch.py`，网格解析在 `core.py`。

三个包构建成功。工厂回归覆盖完整 home、从含同名损坏 STL 的目录加载、旧场景相对网格路径、三处 STL 射线距离和真实 Go2 接触。Go2 从 (0, 0) 向 (3, 0) m 行走，8.8 仿真秒后停在 (2.918, 0.033) m，再次 reset 恢复初始状态。正式 ROS launch 在域 92 打开 MuJoCo 窗口，收到 10 对同时间戳点云，平均每帧 8,378 点，按仿真时间点云 10.01 Hz、IMU 200 Hz。pause、reset、resume 均成功，进程正常退出。此次验收覆盖工厂几何、运动和传感器，F4 气体回放与导航地图配准属于单独功能。

工厂改动的最终回归结果为 pytest 133 项通过，colcon 汇总 60 项、0 错误、0 失败、1 跳过。

## MuJoCo 窗口相机

正式目录已合入 `feature/camera-drag`。窗口实现见 `render_window.py`，鼠标事件回归见 `tests/test_camera_controls.py`，操作见 [README](../README.md#MuJoCo-窗口视角)。X11 快速拖动采用按事件顺序保存的光标坐标，避免按下时读取到拖动终点。

2026-11-27 在正式目录构建 `go2_mujoco_sim`，pytest 通过 129 项，colcon 汇总 60 项、0 错误、0 失败、1 跳过。在独立 X11 显示中向 GLFW 窗口发出左键、右键、滚轮、F 的真实输入。一次排队的左拖将方位从 130° 改到 100.70°，右拖移动了焦点，滚轮把距离从 4.00 m 缩到 3.50 m，F 恢复跟随并保持该距离。另用正式 launch 启动 building 和 terrain，暂停物理后拖动画面发生变化。恢复后收到 10 对点云，按仿真时间计，点云 10.01 Hz、IMU 200 Hz。仿真正常退出。

## 仿真平台阶段记录

Phase 0 和平地 Phase 1 的实际证据见 [可行性](reports/phase0.md) 与 [步态、DDS 和图形验收](reports/phase1.md)。首次运行暴露上游 CPU float64 当作 float32 以及 ORT 原生断言；已用显式 float32 回波和同一权重的 OpenCV CPU 实现。静态安装位姿为仿真假设。平地策略存在侧漂，单姿态扫描适用于 RViz。批准设计记录在 docs/superpowers/specs，执行计划在 docs/superpowers/plans。

Phase 2 已新增三轴 cmd_vel，六种正负动作、零速度停止和指令超时均在域 166 上实跑。见 [三轴验收](reports/phase2.md)。关键源码 commands.py、node.py，验收入口 tools/verify_commands.py。

Phase 3 完整传感器已通过 10/20 Hz、SI/g、替换 IMU 帧和 TF 发布权切换、录包与实际回放。原始 bag 位于正式目录的 `.runtime/slam-route`，启动及线格式见 README、docs/ROS_INTERFACES.md 和 [实测报告](reports/phase3.md)。默认 timed；sensor_mode:=snapshot 可复现 Phase 1。渲染器使用只读 GLFW 显示。后续外部 SLAM 在独立回环域依次验证，同一份输入不含定位反馈。

Phase 4 已经分别通过 GLIM、FAST-LIO2、Funny 的建图及地图保存，并冷启动 Funny 验证已有地图定位。仿真侧提供按需启用的 26 B 原生点云适配器，以适配本机 Funny 的逐点时间解包行为。复现命令、定位误差与短路线范围见 [算法实测](reports/phase4.md)。评审触发了独立修复 0a8e166，timed 模式遇到零回波时跳过发布，与 Driver2 一致。

Phase 5 已建成 building，在实际动力学上完成默认策略的平地、坡上行、楼梯上行和下行测试，其中楼梯上行超时。外部导航闭环接入已有 DDDMR 及原生 Funny 已保存地图，默认策略达到平地目标并停车；[验收报告](reports/phase5.md)记录两次超时原因、参数和最终真值误差。地形复现 tools/terrain.py，平地动作入口 tools/nav/run_flat.py。

Phase 6 已在平地 20 Hz、headless 工况采集仿真单跑、Funny 定位与 DDDMR 共跑的两段 15 秒 Orin 进程树指标与 tegrastats。原始运行产物在 .runtime/perf-sim 和 .runtime/dddmr-c/performance。500 次真实策略观测的 CPU 推理和传感器扩展注册入口见[性能报告](reports/phase6.md)。

已部署可选 Go2 RL Lab 预训练地形控制器，450 维历史、12 动作、5 ms/四步分频，和默认 4 ms 模式共用数据流。相同路线实测上下 30 级均停稳。见[地形策略原始记录](reports/phase5/terrain-policy.jsonl)。下载脚本会核对原始 ONNX 及导出 YAML。

最后一次串行复核使用正式安装路径。三个包构建成功；colcon 汇总 60 项、0 错误、0 失败、1 跳过；任务 venv 的完整 pytest 为 123 项通过。pytest 输出系统 SciPy 对 venv NumPy 1.26.4 的支持范围警告，以及 Humble xacro 的 Python 3.11 迁移提示。生产地形策略使用 OpenCV，导航外参工具使用系统 Python。已在完整双层建筑中核对默认策略的 GUI/RViz 图与 20 对扫描，并关闭任务仿真/上层算法进程。打开双窗口时可因桌面换帧阻塞而降低绘制频率。屏幕截图见 docs/reports/phase5，余下应用级验证为跨楼层自主导航和气体场/溯源程序。
