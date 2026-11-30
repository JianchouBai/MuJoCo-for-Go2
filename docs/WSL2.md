# 在 WSL2 和 RTX 5060 Ti 上运行工厂仿真

目标环境为 Windows、WSL2 Ubuntu 22.04 x86_64、Python 3.10 和 ROS 2 Humble。桌面依赖与 Jetson 侧使用相同版本。下列性能基线来自 Jetson AGX Orin，RTX 5060 Ti 的实际帧率需要在目标电脑测量。

## 准备 WSL2

在 Windows 安装支持 RTX 5060 Ti 的最新 NVIDIA 驱动。CUDA 通过 Windows 驱动提供给 WSL2，避免在 Ubuntu 内安装 Linux 显卡驱动。在 PowerShell 执行以下命令。若尚无 Ubuntu 22.04，可用 `wsl --install -d Ubuntu-22.04` 新增发行版。检查列表中该发行版的 VERSION 为 2。[NVIDIA WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) · [Microsoft WSLg 指南](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gui-apps)

```powershell
wsl --update
wsl -l -v
wsl -d Ubuntu-22.04
```

以下命令在 WSL 的 Ubuntu 中执行。先按 ROS 官方说明安装 Humble Desktop 和开发工具。用 `nvidia-smi` 确认 WSL 能看到 RTX 5060 Ti，若命令不在 PATH，可使用 `/usr/lib/wsl/lib/nvidia-smi`。[ROS 2 Humble 安装说明](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)

## 首次安装

```bash
sudo apt update
sudo apt install git python3-venv python3-psutil ros-dev-tools mesa-utils
cd ~
git clone https://github.com/JianchouBai/MuJoCo-for-Go2.git
cd ~/MuJoCo-for-Go2
source /opt/ros/humble/setup.bash
# 首次使用 rosdep 且尚未初始化时，先执行 sudo rosdep init
rosdep update
rosdep install --from-paths src --ignore-src -r -y --rosdistro humble

/usr/bin/python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --require-hashes -r requirements/bootstrap-pip.lock
.venv/bin/python -m pip install --ignore-installed --only-binary=:all: --require-hashes -r requirements/deploy-x86_64.lock
python3 scripts/prepare_assets.py
colcon build --base-paths src --packages-up-to go2_mujoco_sim --symlink-install
```

工厂 STL 已随仓库提供。`prepare_assets.py` 会下载固定版本的 Go2 模型、策略、扫描表和雷达模块，并校验 SHA-256。

## 先无窗口，再开启 WSLg 窗口

在两个 WSL 终端中都加载同一个工作区和 ROS 域。

```bash
cd ~/MuJoCo-for-Go2
source scripts/env.sh
source install/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=86
```

终端 A 先启动无窗口工厂。启动日志应包含 `MID360 gpu`、RTX 设备名称和 `MuJoCo physics CPU`。这样能在绘图之前验证 CUDA 路径。

```bash
ros2 launch go2_mujoco_sim simulation.launch.py world:=factory gui:=false rviz:=false
```

终端 B 等待第一帧，预热后测量 15 个墙钟秒。结果保存在打印出的目录中。

```bash
ros2 topic hz /livox/points      # 看到输出后按 Ctrl+C，仿真继续运行
sleep 5
result=$(mktemp -d /tmp/go2-headless-XXXXXX)
python tools/performance.py observe "$result" --seconds 15
echo "$result/report.json"
```

在终端 A 用 Ctrl+C 停止这一轮。检查 WSLg 实际的 OpenGL 渲染器，再开启工厂窗口。记录 renderer 一行，`llvmpipe` 表示软件绘图，`D3D12 (NVIDIA ...)` 表示 WSLg 使用相应显卡。CUDA 雷达的设备另见仿真启动日志。

```bash
glxinfo -B
ros2 launch go2_mujoco_sim simulation.launch.py world:=factory gui:=true rviz:=false
```

在终端 B 按同样方法预热，用新的 `mktemp -d /tmp/go2-window-XXXXXX` 结果目录重复测量。两轮均保持站立、20 万束/仿真秒、10 Hz、RViz 关闭。比较报告中的 `rtf`（1.0 代表实时）及 `topics["/livox/points"]["wall_hz"]`（现实每秒收到的帧数）。Jetson 工厂无窗口基线为 7.30–7.69 Hz，开启原生 GPU 窗口为 4.35–4.37 Hz。WSL 上缺少 Jetson 的 tegrastats 时，报告的 GPU 占用字段为空，仍可比较上述两项。若要单独检查工厂几何开销，再在无窗口配置中只把 `world:=factory` 改为 `world:=flat`。[Jetson 测量记录](HANDOFF.md#jetson-上的-gpu-雷达和-cpu-物理)
