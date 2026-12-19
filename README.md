# Go2 MuJoCo 仿真工作空间

在 x86_64 WSL2 Ubuntu 22.04 和 ROS 2 Humble 上运行 Unitree Go2 和 MID360。正常启动时 NVIDIA GPU 计算雷达射线与机身遮挡，CPU 执行 MuJoCo 动力学、接触求解和 ONNX 控制策略。可选择平地、双层建筑、GasTrace 工厂或实测双层楼梯。首次部署请按 [WSL2 安装指南](docs/WSL2.md) 配置环境并构建工作区。

## 部署与启动

### 本机启动优化版仿真

在已部署的 WSL2 主机上，从 GasTrace 的仿真子模块启动工厂场景。窗口以 30 FPS 为上限独立刷新，MID360 使用 40 ms 批处理并保留运动畸变。按 `Ctrl+C` 退出。

```bash
cd ~/WorkSpace/ws_GasTrace/simulators/ws_mujoco && \
  source scripts/env.sh && \
  source install/setup.bash && \
  ros2 launch go2_mujoco_sim only_robot.launch.py \
    world:=factory gui:=true gui_fps:=30 rviz:=false \
    lidar_backend:=gpu_optimized lidar_batch_ms:=40 sensor_mode:=timed
```

默认装配使用宇树带拓展坞的整机 CAD，机头的倾斜支架承载 MID-360。需要原版机身与简化雷达时，加上 `robot_model:=stock`。两个模型都默认使用 `collision_profile:=full`，让机身和四肢外壳与环境接触。要对照原版的小球碰撞体，启动时改为 `collision_profile:=sparse`。

### 点云楼梯和两个工厂入口

首次使用地形策略时，从仿真子模块运行 `python3 tools/terrain_policy/fetch.py` 下载约 6.2 MiB 的模型。加载仿真环境后，从下面三条命令中选一条。第一条打开普通工厂，第二条打开通往厂房屋顶的楼梯，第三条用于在独立楼梯旁测试。

```bash
ros2 launch go2_mujoco_sim only_robot.launch.py controller:=terrain gui:=true rviz:=true lidar_backend:=gpu_optimized
ros2 launch go2_mujoco_sim only_robot_withstair.launch.py controller:=terrain gui:=true rviz:=true lidar_backend:=gpu_optimized
ros2 launch go2_mujoco_sim only_robot.launch.py world:=two_floor_stairs controller:=terrain gui:=true rviz:=true lidar_backend:=gpu_optimized
```

通过 ROS 启动 `flat`、`building` 和 `factory` 时，Go2 默认从 GasTrace 初始位置 (60, −20, 0.32) m 出发，朝向为 π 弧度。`two_floor_stairs` 和 `factory_with_stairs` 默认使用场景原点的站姿。各场景均可显式指定 `spawn_x`、`spawn_y`、`spawn_z` 和 `spawn_yaw`，重置时返回指定位置。

工厂的楼梯贴在六个储罐东侧厂房的南边。Go2 从地面沿三跑折返，每跑 25 级，经 4 m 和 8 m 的平台，到 12 m 处直接踏上原建筑屋面。单级高 0.16 m、深 0.296 m，梯道净宽 2.06 m。侧墙沿梯段和转角连续，入口与屋顶出口敞开。[工厂楼梯实景](docs/reports/mujoco-improvements/factory-roof-stairs.png)

要在梯口朝向第一跑启动，可在第二条命令后追加 `spawn_x:=54.79 spawn_y:=10.5 spawn_yaw:=1.5708`。独立的 `two_floor_stairs` 保留原点云的 8、9、8 级和 **3.984 m** 楼层高差。[点云测量与实走记录](docs/reports/mujoco-improvements/README.md)

复测可运行 `python tools/measure_stairs_pcd.py --output /tmp/go2-stairs`。脚本从工作区的 `Resource/Map/3th_to_4th_floor` 读取点云。若数据另存，可用 `--input` 指定含 `GroundMap.pcd` 和 `GlobalMap.pcd` 的目录。

使用 `controller:=terrain` 时，机器狗在平地行走会根据机身俯仰调整前后腿的关节目标，抑制持续抬头。平地站稳后，控制器也会调平左右侧倾。进入坡道或前后脚跨在不同台阶时，调平修正会平滑退出，让地形策略调整机身姿态。

### 其他启动方式

在已构建的仓库根目录加载环境，然后启动平地场景和 RViz。

```bash
source scripts/env.sh
source install/setup.bash
# 可选：在本机独立运行仿真时，给所有参与的终端设置相同的隔离环境
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=165
ros2 launch go2_mujoco_sim only_robot.launch.py world:=flat lidar:=mid360 \
    controller:=default use_sim_time:=true gui:=true rviz:=true
```

各终端已使用同一 ROS 域时，可以省略示例中的 `export`。Humble 默认域号为 0。跨机器接入 RViz 或 SLAM 时，两端域号要一致，并在两端取消 `ROS_LOCALHOST_ONLY=1`。如果当前终端已经执行过这行，运行 `unset ROS_LOCALHOST_ONLY ROS_DOMAIN_ID` 可恢复默认设置；随后重新启动相关节点。

将 world:=flat 改为 world:=building 可进入双层建筑。默认站立，`demo_forward:=true` 运行五个仿真秒的直行演示。无窗口启动使用 `gui:=false rviz:=false`，物理、策略和射线继续运行。其他终端可调用暂停、恢复、重置服务。

使用 GasTrace 工厂时，在已加载工作区环境的终端执行以下命令。

```bash
ros2 launch go2_mujoco_sim only_robot.launch.py world:=factory gui:=true
```

工厂 F 的 13 个气源由 `pmfs_env` 和 `gaden_player` 回放。数据根目录为 `src/pmfs_env/pmfs_env/scenarios/F/`。Git 忽略以下三个数据目录，换机时须一起复制并保留相对软链接。

- `gas_simulations/` 下的 `F4` 和 12 个 `F80_test_*` 目录各含第 0–1800 帧。
- `wind/` 下的 `wind_iteration_0` 至 `wind_iteration_99` 与 `F/OccupancyGrid3D.csv` 由所有气源共用。旧路径 `gas_simulations/F4/wind` 指向公共风场。
- `test_288/` 保留实验清单、起点、地图和生成配置。可在该目录执行 `sha256sum --quiet -c SHA256SUMS`，通过相对软链接校验公共数据及 12 组快照。

数据就位后，在本工作区根目录构建并启动。

```bash
source /opt/ros/humble/setup.bash
colcon build --base-paths src --packages-up-to go2_mujoco_sim --symlink-install
source scripts/env.sh
source install/local_setup.bash
ros2 launch go2_mujoco_sim robot_with_gas.launch.py gui:=true environment_sensors:=true
```

组合入口和单独的播放器都可追加 `simulation:=open_01 initial_iteration:=240`。可选 `F4`、`open_01` 至 `open_04`、`short_detour_01` 至 `short_detour_04`、`near_source_01` 至 `near_source_04`。默认值见 [gaden_player_launch.py](src/pmfs_env/pmfs_env/launch/gaden_player_launch.py)。

回放从仿真时间零点的 `initial_iteration` 帧开始，按 MuJoCo 时钟每 0.5 秒推进一帧。F4 默认循环 0–1799，测试集循环 0–1800。设置 `allow_looping:=false` 后，两者都在第 1800 帧结束时退出播放器。其他终端可在相同 ROS 域内通过 `/odor_value` 和 `/wind_value` 查询指定坐标的气体浓度和风速。

### 双气体与单风速仪分开启动

在 GasTrace 主工作区根目录，终端一运行 `./run_gaden.sh simulation:=F4`，终端二运行 `./run_mujoco.sh spawn_group:=f4 environment_sensors:=true`。两个终端须使用同一 ROS 域。切换气源只需重启播放器，机器人位置和仿真时间会保留。要从指定帧开始，请先启动播放器再从仿真零时刻启动机器狗。分开启动时请勿同时使用组合入口。

独立使用本仓库时，两个终端先在 ws_mujoco 下分别执行 `source scripts/env.sh` 和 `source install/local_setup.bash`，然后分别运行下面的命令。

```bash
# 终端一
ros2 launch go2_mujoco_sim only_robot.launch.py world:=factory environment_sensors:=true gui:=true
# 终端二
ros2 launch pmfs_env gaden_player_launch.py scenario:=F simulation:=F4 use_sim_time:=true \
  playback_frame_period_s:=0.5 marker_frame:=gaden_f4
```

本仓库的两个 `only_robot` 入口默认关闭环境传感器，开启时加 `environment_sensors:=true`。只有 `factory` 和 `factory_with_stairs` 的 `assembly` 模型启用这些测点。等待回放加载后，在同一 ROS 域、已加载环境的终端执行 `python tools/verify_environment_sensors.py --timeout 45`，核对三路读数、时间戳、静态外参和 0.5 m 间距。[传感器接口和风向定义](docs/ROS_INTERFACES.md#气体和风速风向)

默认 `lidar_backend:=gpu`。启动日志会显示实际计算雷达的设备。需要在 CPU 上复现原来的点云时，在同一命令末尾加 `lidar_backend:=cpu`。两种模式使用相同的扫描表、安装位姿、时间戳和 ROS 话题。

在本机 x86_64 WSL2 / RTX 5060 Ti 上，推荐为需要运动畸变的 MID360 显式选择批处理后端。默认 40 ms 窗口，每个物理步仍记录雷达、机身及运动物体位姿，帧边界提前结算。启动日志可核对后端和实际 CUDA 设备。

```bash
ros2 launch go2_mujoco_sim only_robot.launch.py world:=factory controller:=default \
    lidar_backend:=gpu_optimized lidar_batch_ms:=40 sensor_mode:=timed gui:=false rviz:=false
```

`lidar_batch_ms` 为正整数，单位是仿真毫秒，只作用于优化后端的 timed 扫描。可按本机负载测 4、20、40、100 ms。工厂 headless 连续 30 分钟实收 9.981 Hz、RTF 0.9981，17,966 对点云完整配对。各场景的墙钟频率、抖动、逐点一致性和资源用量见[本机对照报告](docs/reports/lidar-batching/README.md)。

离线 Python 工具直接构造 `Simulation(...)` 时沿用 CPU 默认值。在这类工具中显式传入 `lidar_backend="gpu"` 可使用与 ROS 默认启动相同的雷达实现。

工厂的 MID360 扫描原始 STL，墙体、厂房、棚架和储罐各自有独立的碰撞几何。[工厂场景](src/go2_mujoco_description/worlds/factory.xml)

```bash
ros2 service call /go2_mujoco_sim/pause std_srvs/srv/Trigger '{}'
ros2 service call /go2_mujoco_sim/reset std_srvs/srv/Trigger '{}'
ros2 service call /go2_mujoco_sim/resume std_srvs/srv/Trigger '{}'
```

### MuJoCo 窗口视角

启动时设置 `gui:=true`，将鼠标指针放在 **Go2 MuJoCo** 窗口内。独立点云楼梯以全景打开，其他内置场景起初跟随机器狗。`gui_fps` 单独设置窗口目标刷新率，默认 30 FPS。阴影默认关闭；可用 `gui_shadows:=true` 启动时开启。窗口显示最新物理状态，暂停后也可操作相机。早期工厂场景在 15 FPS 档实测 RTF 0.999、点云 9.980 Hz。[四档 GUI 实测](docs/reports/lidar-batching/README.md#gui-渲染解耦)

| 操作 | 效果 |
| --- | --- |
| 在空白处按住左键拖动 | 绕当前焦点旋转。跟随时可以从不同角度观察机器狗。 |
| 按住右键拖动 | 在画面内平移。松手后焦点留在选定位置，可以继续绕此处旋转。 |
| 向上 / 向下滚动滚轮 | 拉近 / 拉远。 |
| 按 `S` | 切换窗口阴影。 |
| 按 `F` | 重新跟随机器狗，保留当前角度和距离。 |

### 在工厂窗口放置临时障碍物

1. 点击窗口左上角的正方体或圆柱体图标。将鼠标移到工厂地面，半透明预览显示落点。按 `Esc` 可取消。
2. 左键点击放置一个物体。点选物体后会显示为黄色，按住左键拖动可沿地面移动。再次点击形状图标可继续添加。
3. 选中物体后点击垃圾桶图标或按 `Delete` 删除。关闭仿真窗口会清空本次放置的物体。

半透明预览只作定位。点击地面确认后，物体固定在该位置，Go2 会与它碰撞，MID360 也能扫到它。拖动或删除后，后续发射的激光束会使用新位置；已经发出的回波保留原来的采样位置。方块边长为 0.50 m，圆柱直径为 0.50 m、高 0.80 m，每种最多同时放置 16 个。重置机器人会保留当前布置，关闭仿真后清空。

要同时观察工厂场景和点云，启动时加上 `gui:=true rviz:=true`。在 Go2 前方约 1～2 m 处放置物体，可在 RViz 的 `/livox/points` 上看到对应表面。`timed` 模式还会在 `/livox/lidar` 上发布同一帧 Livox 回波。

## 验证

```bash
python -m pytest -q tests
GO2_TEST_GPU=1 python -m pytest -q tests/test_gpu_lidar.py
colcon test --base-paths src --packages-select go2_mujoco_sim
colcon test-result --verbose
```

初期 XYZ 服务验收使用单独启动的平地实例，设置 `sensor_mode:=snapshot` 并保持站立；完整传感器使用默认 `sensor_mode:=timed`。探针会暂停、重置该实例并恢复，验证实际 DDS 数据及墙面几何。

```bash
python tools/verify_phase1.py  # snapshot 模式
python tools/verify_sensors.py  # timed 模式
```

[系统架构](docs/ARCHITECTURE.md) · [ROS 接口与上层接入](docs/ROS_INTERFACES.md) · [第三方资产和许可](third_party/NOTICE.md) · [交接状态](docs/HANDOFF.md)

[GLIM、FAST-LIO2 及 Funny 建图与已有地图定位](docs/reports/phase4.md)提供单命令录包、串行回放和轨迹误差复核方法。

[地形通过性和 DDDMR 平地目标闭环](docs/reports/phase5.md)包括上、下楼梯的独立结果和导航复现入口。

按 [WSL2 工厂性能复测](docs/WSL2.md#工厂性能复测) 可测量本机的点云墙钟频率、RTF 和 GPU 占用。扩展传感器时可参考[站点回调示例](docs/reports/phase6.md#新增传感器)。

复现历史 SLAM 和导航联调需要分别安装 ws_glim、ws_fastlio、ws_funnyslam、ws_NavTest02。仿真器可独立于这些工作空间启动。

在双层建筑中使用地形策略，可启动 `ros2 launch go2_mujoco_sim only_robot.launch.py world:=building controller:=terrain gui:=true rviz:=true`。
