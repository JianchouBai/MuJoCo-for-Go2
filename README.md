# Go2 MuJoCo 仿真工作空间

在 Jetson AGX Orin / Ubuntu 22.04 / ROS 2 Humble 上运行 Unitree Go2 和 MID360。正常启动时 GPU 计算雷达射线与机身遮挡，CPU 执行 MuJoCo 动力学、接触求解和 ONNX 控制策略。可选择平地、双层建筑或 GasTrace 工厂场景。

Windows + NVIDIA RTX 用户请按 [WSL2 安装和工厂性能对照](docs/WSL2.md) 操作。下方部署脚本适用于 Jetson ARM64。

## 部署与启动

### 本机启动优化版仿真

在这台已部署的 WSL2 主机上，从本仓库根目录打开 Bash 终端，运行以下命令即可打开工厂场景。窗口以 15 FPS 为目标独立刷新，MID360 使用 40 ms 批处理并保留运动畸变。按 `Ctrl+C` 退出。

```bash
source scripts/env.sh && \
  source install/setup.bash && \
  ros2 launch go2_mujoco_sim only_robot.launch.py \
    world:=factory gui:=true gui_fps:=15 rviz:=false \
    lidar_backend:=gpu_optimized lidar_batch_ms:=40 sensor_mode:=timed
```

默认装配使用宇树带拓展坞的整机 CAD，机头的倾斜支架承载 MID-360。需要原版机身与简化雷达时，加上 `robot_model:=stock`。

### 首次部署与其他启动方式

从本仓库根目录运行。首次部署需要联网。也可用已锁定版本的上游检出和 wheel 目录离线部署，使用 `bash scripts/deploy_arm64.sh --help` 查看参数。 [第三方资产和许可](third_party/NOTICE.md)

```bash
bash scripts/deploy_arm64.sh
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -y --rosdistro humble
colcon build --base-paths src --packages-up-to go2_mujoco_sim --symlink-install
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

工厂 F4 的气体和风场由本工作区的 `pmfs_env` 和 `gaden_player` 提供。首次部署时，先将本地 F4 回放数据放到 `src/pmfs_env/pmfs_env/scenarios/F/gas_simulations/F4/`，其中包含 `iteration_*` 和 `wind/wind_iteration_*`。这组约 5.4 GiB 的数据需要单独提供，Git 忽略此目录。然后在本工作区根目录构建并启动：

```bash
source /opt/ros/humble/setup.bash
colcon build --base-paths src --packages-up-to go2_mujoco_sim --symlink-install
source scripts/env.sh
source install/local_setup.bash
ros2 launch go2_mujoco_sim robot_with_gas.launch.py gui:=true
```

组合入口按 MuJoCo 仿真时钟每 0.5 秒推进一帧。其他终端可在相同 ROS 域内通过 `/odor_value` 和 `/wind_value` 查询指定坐标的气体浓度和风速。

默认 `lidar_backend:=gpu`。启动日志会显示实际计算雷达的设备。需要在 CPU 上复现原来的点云时，在同一命令末尾加 `lidar_backend:=cpu`。两种模式使用相同的扫描表、安装位姿、时间戳和 ROS 话题。

在本机 x86_64 WSL2 / RTX 5060 Ti 上，推荐为需要运动畸变的 MID360 显式选择批处理后端。默认 40 ms 窗口，每个物理步仍记录雷达、机身及运动物体位姿，帧边界提前结算。启动日志可核对后端和实际 CUDA 设备。

```bash
ros2 launch go2_mujoco_sim only_robot.launch.py world:=factory controller:=default \
    lidar_backend:=gpu_optimized lidar_batch_ms:=40 sensor_mode:=timed gui:=false rviz:=false
```

`lidar_batch_ms` 为正整数，单位是仿真毫秒，只作用于优化后端的 timed 扫描。可按本机负载测 4、20、40、100 ms。工厂 headless 连续 30 分钟实收 9.981 Hz、RTF 0.9981，17,966 对点云完整配对。各场景的墙钟频率、抖动、逐点一致性和资源用量见[本机对照报告](docs/reports/lidar-batching/README.md)。

离线 Python 工具直接构造 `Simulation(...)` 时沿用 CPU 默认值。在这类工具中显式传入 `lidar_backend="gpu"` 可使用与 ROS 默认启动相同的雷达实现。

[工厂场景](src/go2_mujoco_description/worlds/factory.xml)保留 Go2 在世界原点的 `home` 站姿。MID360 扫描原始 STL，墙体、厂房、棚架和储罐各自有独立的碰撞几何。

```bash
ros2 service call /go2_mujoco_sim/pause std_srvs/srv/Trigger '{}'
ros2 service call /go2_mujoco_sim/reset std_srvs/srv/Trigger '{}'
ros2 service call /go2_mujoco_sim/resume std_srvs/srv/Trigger '{}'
```

### MuJoCo 窗口视角

启动时设置 `gui:=true`，将鼠标指针放在 **Go2 MuJoCo** 窗口内。相机起初跟随机器狗。`gui_fps` 单独设置窗口目标刷新率，默认 15。窗口显示最新物理状态，暂停后也可操作相机。工厂场景在本机默认刷新率下实测 RTF 0.999、点云 9.980 Hz。[四档 GUI 实测](docs/reports/lidar-batching/README.md#gui-渲染解耦)

| 操作 | 效果 |
| --- | --- |
| 按住左键拖动 | 绕当前焦点旋转。跟随时可以从不同角度观察机器狗。 |
| 按住右键拖动 | 在画面内平移。松手后焦点留在选定位置，可以继续绕此处旋转。 |
| 向上 / 向下滚动滚轮 | 拉近 / 拉远。 |
| 按 `F` | 重新跟随机器狗，保留当前角度和距离。 |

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

[系统架构](docs/ARCHITECTURE.md) · [ROS 接口与上层接入](docs/ROS_INTERFACES.md) · [环境与上游实测](docs/reports/phase0.md) · [交接状态](docs/HANDOFF.md)

[GLIM、FAST-LIO2 及 Funny 建图与已有地图定位](docs/reports/phase4.md)提供单命令录包、串行回放和轨迹误差复核方法。

[地形通过性和 DDDMR 平地目标闭环](docs/reports/phase5.md)包括上、下楼梯的独立结果和导航复现入口。

[Orin 性能与传感器扩展](docs/reports/phase6.md)给出单跑及导航共跑的 RTF、资源占用、点频和站点回调示例。

本机上层联调复用分别安装的 ws_glim、ws_fastlio、ws_funnyslam、ws_NavTest02。隔离和测量工具使用系统已有的 bubblewrap 0.6.1、SciPy 1.8、psutil 5.9、PyYAML 5.4 及 Jetson tegrastats。仿真器可独立于这些 SLAM 与导航工作空间启动。

要在楼梯上使用已验收的地形策略，先运行 `python3 tools/terrain_policy/fetch.py`（额外约 6.2 MiB），然后启动 `ros2 launch go2_mujoco_sim only_robot.launch.py world:=building controller:=terrain gui:=true rviz:=true`。
