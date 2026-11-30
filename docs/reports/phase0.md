# Phase 0 可行性与上游实测

2026-11-27，Jetson AGX Orin Developer Kit，初始分区可用 16,516,493,312 B，物理内存 29 GiB、可用 23 GiB，在线 CPU 0–7。Ubuntu 22.04.5 LTS、aarch64、glibc 2.35、Python 3.10.12、nvidia-l4t-core 36.3.0-20240719161631。该 BSP 对应 JetPack 6.0，机器没有 nvidia-jetpack 元包。Humble rclpy、sensor_msgs 类型支持、colcon、RViz 11.2.20、tegrastats 已安装。干净系统 site 的 NumPy 为 1.21.5，用户 site 为 1.26.4；两种条件均实测导入 rclpy 和 PointCloud2。系统缺 ensurepip，可通过 venv --without-pip 加外部 pip 的目标解释器模式安装。 [NVIDIA 版本说明](https://developer.nvidia.com/embedded/jetpack-sdk-60)

## 二进制、资产与真实运行

MuJoCo 3.9.0 和 ORT 1.19.2 有 CPython 3.10 的 manylinux aarch64 轮子，实际下载约 6.8 MB 和 11.5 MB。MuJoCo-LiDAR v0.3.5 固定于 e6b879df4b96daaed30ef10fe02650d29048fa9b。CPU 代码需要支持 normal 参数的 mj_multiRay，原元数据 mujoco>=3.2 不能确保兼容。Go2 ONNX 文件大小 772,647 字节，SHA-256 为 8f080e154475621caa89c4959c22f3f6521baca0121620666dc6894c3f122510。源码 MIT；16 个网格与 Menagerie 的 Unitree BSD-3-Clause 版逐个匹配。上游 Git 可获取权重，原训练作者和独立的再分发许可尚未查到，部署按哈希从来源取文件。 [源码与锁](https://github.com/discoverse-dev/MuJoCo-LiDAR/tree/e6b879df4b96daaed30ef10fe02650d29048fa9b) · [模型许可](https://github.com/google-deepmind/mujoco_menagerie/blob/ca7031c3b93adb5543c2dad8746286c6f2ff5ddd/unitree_go2/LICENSE)

| 试验 | 本机结果 |
|---|---|
| 原版 Go2 ROS 控制器加载，ORT 1.19.2、CPUExecutionProvider | 退出 134，出现向 CPU 8、9、10 绑定失败及 std::vector 索引断言。沙箱内与已允许回环 DDS 的主机均复现。 |
| 同一权重，绕开 ROS，ORT 1.19.2 显式 1 线程 | 在创建 session 时仍中止。ORT 1.23.2 单线程对照也在原生库中止。单设线程数不足以修复，尚未确认断言的底层原因。 |
| 独立 venv 中保持上游 ROS 控制/发布方法、模型与 CPU 射线，OpenCV DNN 4.11.0 CPU 解释同一 ONNX | 单回环 ROS 域 164，零指令站立 750 步/3.0 s，最低 0.2674 m，末高 0.2757 m，平面漂移 0.0041 m。原示例前进 1 m/s 指令运行 3.0 s，终点 (2.5498, -0.3634, 0.2806) m，最低 0.2649 m。各收到 30 帧。OpenCV 系统版 4.7.0 也验证了同一权重的 48→12 单次前向。 |
| 原版 PointCloud2 经 DDS 实收 | 首帧 width=24000、point_step=12、row_step=288000、len(data)=576000，CPU XYZ dtype=float64。站立末帧 23,129 条有效回波，剩余未命中被原实现写成原点。 |
| 资源与吞吐 | 3 s 仿真含订阅回调与收尾，站立墙钟 4.357 s，前进 4.401 s。这个诊断测量包含额外开销，只代表上游示例。临时核心 venv 约 62 MiB，完整 Git 审计检出约 357 MiB。 |

诊断用的 [上游探针](../../tools/upstream_probe.py) 需 source Humble，把固定检出的 src、examples 加入 PYTHONPATH，在回环域使用 --stand 或默认的直行序列。--cv 在进程内仅替换 ONNX 推理适配器。原版导入需要额外装 onnxruntime 和 etils[epath]；本机原生断言会结束该探针进程，请作为独立进程运行。程序测试上游同一加载、控制、雷达与 ROS 发布函数；这里未测试上游 viewer 的窗口生命周期。

## 本机消费者和硬件参照

只读核对 ws_NavTest02 的 rosbag2_2026_10_02-12_40_29 元数据和每路最早 1000 条消息。录制时长 254.19 s。LiDAR、IMU 和转换点云均为 livox_frame，首批时间戳严格递增。相邻时间中位数 50.005、4.872、50.004 ms，IMU 加速度模长中位数 0.9943。真实设备采用 g、rad/s；标准 ROS Imu 应为 m/s²、rad/s。各 profile 的转换和 TF 应分别配置。

| 消费者 | 实际契约 |
|---|---|
| ws_glim 的 livox_mid360_ground | /livox/points 和 /livox/imu，SensorDataQoS，IMU depth=1000；acc_scale=9.80665，SI 模拟输入应设为 1 或选择仿真端的 g 兼容 profile。读取 t UINT32 ns、intensity、line，非全局快门。viewer 可发 map→odom→base 与 imu→lidar，仿真启动前明确权属。本地 config_ros.yaml 和 config_sensors.yaml 位于 src/glim_ros2/config/livox_mid360_ground。 |
| ws_fastlio | config/mid360.yaml 使用 /livox/lidar CustomMsg（reliable 深度20）及 /livox/imu（reliable 深度10），20 Hz、四线，逐点 offset_time ns、line/tag 参与过滤，等待 IMU 覆盖扫描末端。输出 /Odometry 和 camera_init→body。 |
| ws_funnyslam 与 ws_NavTest02 | 默认 MID360 profile 选择 Livox_Avia 消费 CustomMsg，IMU 和雷达 best effort 深度1。静止初始化超过200条 IMU，使用环号，要求 IMU 包围扫描时域。定位发布 /funny_odom 与 map→base_link。独立 profile 13°，NavTest02 楼梯使用 +30° 安装补偿。 |
| ws_NavTest02 导航 | SCAN 读取 /livox/points 与 /funny_odom，按采集时刻 TF 和显式安装外参计算；独立输出 /scan_native/cmd_vel。DDDMR 全局障碍层默认 /livox/non_ground，另一个入口预览 /glim_nav/cmd_vel_preview。Twist 输出重映射到仿真端，不启动绑定 eth0 的真机桥。 |
| 实机驱动/转换 | NavTest02、FAST-LIO 的现场 CustomMsg profile 为 20 Hz，Funny 的独立配置为 10 Hz。转换器在 /livox/points 发布 22 B 小端 x/y/z float32、t uint32 相对 ns、intensity float32、tag/line uint8。实机 CustomMsg、IMU reliable，转出的 PC2 best effort；另有可靠的 /livox/points/rviz。 |

本机引用以 WorkSpace 为根。ws_NavTest02/src/livox_to_pointcloud2/include/livox_to_pointcloud2/livox_converter.hpp，ws_fastlio/src/FAST_LIO_ROS2/src/laserMapping.cpp，ws_funnyslam/src/funny_lidar_slam/config/localization/config_mid_360.yaml，ws_NavTest02/docs/ARCHITECTURE.md。上游 Driver2 和本地不同版本的直接 PointCloud2 路径须逐字段核对；本项目的完整 PC2 目标是现有 CustomMsg 转换器的格式。

## 后续参考与适用边界

Livox 标称 360° × −7° 至 +52°，首回波 200,000 点/s，近盲区 0.1 m，典型 10 Hz，IMU 200 Hz。40 m/70 m 量程取决于反射率和光照。上游扫描表 800,000×2 个角度，无独立时间数据，示例 24,000 束/帧，单姿态。模型默认 LiDAR 安装近乎倒置，且控制策略机身 IMU 与 MID360 内置 IMU 位置不同。 [Livox 产品规格](https://www.livoxtech.com/mid-360/specs) · [Driver2 定义及发布](https://github.com/Livox-SDK/livox_ros_driver2/blob/21445540f0d100dc86a7e6df312dd70bbdb4afdf/src/lddc.cpp)

Go2 RL Lab 6c95d9f 的 MuJoCo 部署支持 CPU，另一公开 ONNX 为 10×45 观测、5 ms 物理步长与四步分频，选择它需要独立适配。rl_sar 有不同腿序、观测历史与控制状态机，可参考其组织。mujoco_ros2_control 有 Humble、Jammy arm64 0.1.4 安装候选。首期保留一个物理循环、固定原策略，无需引入训练依赖。 [Go2 RL Lab](https://github.com/wty-yy/go2_rl_lab/tree/6c95d9feef4814c25eb6536e61bb38e1d1d718d4) · [备选权重](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/d1f19f0a486e171c327d8c3da2d31dba294e6586) · [rl_sar](https://github.com/fan-ziqi/rl_sar/tree/376d42c9b128f963ab08579762d5a216a976ce39) · [Humble 控制插件](https://control.ros.org/humble/doc/mujoco_ros2_control/doc/index.html)
