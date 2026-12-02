# AGX Orin 运行性能与扩展入口

Humble 本机回环，headless，平地，雷达 20 Hz、每仿真秒发射 200,000 束。使用原始策略的 OpenCV DNN CPU 后端、MuJoCo CPU 射线和真实 DDS。每种工况测量约 15 个墙钟秒。两次均在线 8 个 CPU 核，tegrastats 每秒采样；GPU 数值为整机负载。CPU 的 100% 表示占满一个核心；RSS 为组内进程相加，可能重复计共享页。集成窗同时包含目标运动和到站后的驻留。

| 指标 | 仿真单跑 | 仿真 + Funny 已有地图定位 + DDDMR 全局、局部导航 |
|---|---:|---:|
| RTF | 1.002 | 1.000 |
| CPU 平均 / 峰值 | 74.8% / 76.0% | 255.2% / 366.1% |
| 进程组峰值 RSS | 357.3 MiB | 926.4 MiB |
| GPU 平均 / 峰值 | 0.8% / 11% | 0.8% / 11% |
| 点云墙钟频率 | 20.00 Hz | 19.99 Hz |
| 有效回波 / 仿真秒 | 48,085 | 54,590 |
| IMU / 状态 / 时钟（仿真 Hz） | 200 / 50 / 100 | 200 / 50 / 100 |

单跑统计 launch 和仿真进程树；共跑包含导航、定位、输入适配和验收进程树。500 次运动观测的热态单次策略推理，中位 0.209 ms、P95 0.251 ms、最大 0.424 ms。占用空间：独立 venv 201.2 MiB、固定模型与射线资产 34.1 MiB，构建及安装约 7.1 MiB。另选地形策略时增加约 6.2 MiB。这两个窗口 CPU 雷达可达实时，继续使用 CPU。密集建筑、GUI 渲染和更长地图需要分别按实际帧大小和场景负载重新取样。[实测汇总、free、df 和 du](phase6/orin.json)

```bash
source scripts/env.sh
source install/setup.bash
python tools/performance.py policy --samples 500
# 与实测相同的平地静止、20 Hz、headless 单跑与进程范围
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=170 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
ros2 launch go2_mujoco_sim only_robot.launch.py world:=flat scan_hz:=20 gui:=false rviz:=false &
sim_launch_pid=$!
python tools/performance.py observe .runtime/perf-new --seconds 15 --root-pid "$sim_launch_pid"
kill -INT "$sim_launch_pid"
wait "$sim_launch_pid"
# 使用本次场景已建好的原生 Funny 地图
python tools/nav/run_flat.py .runtime/my-funny .runtime/nav-perf-new --performance
```

## 新增传感器

Simulation 实例暴露 extensions.register。传入已编译的 MuJoCo 站点名、整数频率和回调。回调获得物理步完成后的仿真纳秒、世界位置和站点到世界的行优先旋转矩阵。新传感器不创建自己的物理实例。更新频率上限为物理步频，非整除的期限落到随后的首个物理步。重置回调可清除累积状态。

```python
def read_wind(sample):
    field.sample(sample.position, sample.rotation, sample.stamp_ns)

simulation.extensions.register('mid360_imu', 30, read_wind, on_reset=field.reset)
```

示例中的 field 由应用提供。可通过相同接口接入气体、风场或相机采样器；耗时计算自行排队，避免阻塞主循环。本次没有实现气体扩散物理模型或气体溯源算法验证。

## 双窗口回归

在双层建筑同时打开 MuJoCo 与 RViz 时，追踪日志显示，MuJoCo 单窗换帧约 5–8 ms，双窗时部分 glfw.swap_buffers 调用可达 0.96 s。为主循环保留至少上次绘制时间五倍的间隔，窗口事件仍持续处理。修正后在双窗口完整订阅 20 对扫描，10.00 Hz、每帧平均 12,156 个有效回波；IMU 200 Hz、关节和里程计 50 Hz，时钟 99.9 Hz，均按仿真时间。关闭 MuJoCo 窗口后两个进程正常退出。桌面呈现较慢时，窗口刷新频率会降低。这项双窗验收与上表无窗口 RTF 的工况不同。[MuJoCo 窗口](phase5/building-go2.png) · [RViz 窗口](phase5/building-rviz.png)
