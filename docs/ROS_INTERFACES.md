# ROS 接口与上层接入

## 单姿态兼容模式（sensor_mode:=snapshot）

| 接口 | 类型 | 时序、坐标与 QoS |
|---|---|---|
| /livox/points | sensor_msgs/msg/PointCloud2 | 10 Hz 仿真时间，livox_frame。Phase 1 为小端 XYZ float32，每点 12 B，可靠发布。 |
| /clock | rosgraph_msgs/msg/Clock | 名义 100 Hz，4 ms 物理步造成 8/12 ms 间隔交替。QoS best effort。重置重新从零计时。 |
| /tf_static | tf2_msgs/msg/TFMessage | transient local，base_link→livox_frame，取自实际模型站点。 |
| /go2_mujoco_sim/pause、resume、reset | std_srvs/srv/Trigger | reset 保留暂停状态，清除累计时间和控制历史。 |

`params_file:=` 指定 ROS YAML，可设置 lidar_backend、point_rate、scan_hz、min_range、max_range、mount_xyz、mount_rpy。启动时可显式传入 `lidar_backend:=gpu`（默认）或 `lidar_backend:=cpu` 覆盖文件配置。该参数在启动时生效，timed 和 snapshot 均可使用。launch 另提供 world、lidar、controller、gui、rviz、use_sim_time、demo_forward、assets 和 python。本节的兼容模式采用单姿态扫描。常规启动默认使用下文的完整传感器接口。

RViz 默认以机身 `base_link` 为 Fixed Frame，从 Go2 后上方向前看。它通过 `base_link → livox_frame` 安装 TF 显示点云，抵消了默认装配中雷达向下的 30° 安装角。机器人自身在坡道上的俯仰仍会反映在画面中。

两个机器人启动入口接受相同的参数。普通入口默认 `world:=factory`，带梯入口默认 `world:=factory_with_stairs`。两者都可传入 `world:=two_floor_stairs` 单独验证楼梯。窗口上限 `gui_fps:=30`，启动阴影 `gui_shadows:=false`，按 `S` 可切换。`collision_profile` 是启动时读取的只读字符串，默认 `full`，可选 `sparse`。两种配置都允许机器人接触地形和编辑器里的方块、圆柱体，并屏蔽机器人自身各连杆之间的接触。

仿真按固定的 4 ms（`default`）或 5 ms（`terrain`）步长逐步发布。ROS 定时器偶尔延迟时按实际经过的墙钟时间补步，每次回调最多处理四步，传感器时间戳仍来自仿真时间。暂停期间不累计步数，恢复和重置会重新对齐墙钟。

## 对接本机 SLAM 和导航

实机订阅与历史录包见 [Phase 0 实测](reports/phase0.md)。GLIM 的采集输入需要带 t 的扫描云与 IMU，FAST-LIO2 与 Funny 的 Avia 输入使用 Livox CustomMsg 和 IMU。Funny 原生 MID360 输入使用 26 B PointCloud2 和 IMU。仅使用 Phase 1 的 XYZ 适合 RViz 和几何检查。实测适配器已按各 profile 核对加速度单位、逐点时间、外参和 TF 发布权。[建图及定位](reports/phase4.md)和[导航](reports/phase5.md)记录了原始程序的启动命令、地图和误差。

- GLIM 的现有 g 配置要么选择仿真实机兼容 IMU，要么使用独立配置副本将 acc_scale 改成 1。显式设置 base、lidar、imu frame，指定谁发传感器外参。真值 odom 使用独立话题。
- FAST-LIO2 与 Funny 的实时同步均要求 IMU 覆盖一帧扫描末端。单个首点 header、逐点时间范围与时间单位必须匹配，且 tag/line 需通过消费者滤点条件。
- NavTest02 的独立 SCAN 和 Web 两种启动入口使用不同速度话题。将目标规划器输出重映射给仿真实例，并在独立回环域运行。保留导航所需的 /funny_odom、地面/非地面分割和 SLAM 的 TF 所有权。

## Phase 2 速度输入

`/cmd_vel` 接受 reliable、depth 10 的 geometry_msgs/msg/Twist。linear.x、linear.y 与 angular.z 分别表示本体系前向、左向和逆时针偏航。YAML 参数 max_vx/max_vy/max_wz 默认为 1.0 m/s、0.6 m/s 和 1.0 rad/s，command_timeout_sec 默认为 0.5 个仿真秒。非有限输入、超时和暂停均将指令清零。基座相对脚下支撑面的净高度低于 0.15 m 或倾斜超过 60° 时锁止并记录 ROS 日志，重置服务解除。示例在选定的仿真域内按 20 Hz 连续发布，Ctrl-C 后会超时停车。

```bash
ros2 topic pub -r 20 /cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.4, y: 0.0}, angular: {z: 0.0}}'
```

暂停/重置边界清除当时已收到的指令；Twist 不携带来源时间戳，可靠传输中在边界后才到达的消息按新接收处理。服务前后保持同一 DDS 订阅。

## 完整传感器接口（默认）

时序扫描周期内若所有射线都没有有效回波，节点沿用 Livox Driver2 的行为，跳过该周期的两路点云发布。实收帧率取决于场景、安装姿态和量程。扫描图案、IMU、关节状态和仿真时钟继续按各自周期更新。

`sensor_mode:=timed` 将 /livox/points 改为完整 22 B 格式，另发 /livox/lidar，类型为 livox_ros_driver2/msg/CustomMsg。两路可靠、同一 header 和首点时刻 timebase，t 与 offset_time 均为从首点起算的 uint32 纳秒。PC2 顺序为 x/y/z(float32)、t(uint32)、intensity(float32)、tag/line(uint8)。`sensor_mode:=snapshot` 保留平地基础 XYZ 验收路径。scan_hz 可选 10 或 20，point_rate、range_noise_std、sensor_seed 在 YAML 配置。

/livox/imu 用 sensor_msgs/msg/Imu、可靠 QoS、200 Hz，默认 imu_link；rad/s、m/s²，旋转未知。imu_accel_unit:=g 用于兼容原设备，默认偏置/噪声为零，gyro_bias/accel_bias 和 *_noise_std 各 3 轴、统一 SI 单位配置。静态基链为 base_link→livox_frame→imu_link，第二段为 MID360 内置芯片相对光学原点 (0.011,0.02329,-0.04412) m。选择与雷达同名的 IMU 帧要求两站点重合且方向一致。

/joint_states 含 12 个模型关节的角度、角速度和作用力矩；/ground_truth/odom 提供 ground_truth/odom 系中的 base_link 位姿以及本体系速度。两者 50 Hz。可选 publish_ground_truth_tf:=true 会将真值发布为 ground_truth/odom→ground_truth/base_link，默认关闭。由外部 RSP 管理安装外参时设置 publish_sensor_tf:=false 并给 xacro 使用相同安装参数，保证每条 TF 只有一个所有者。

地形策略通过 controller:=terrain 选择。其 5 ms 物理步可直接覆盖每个 200 Hz IMU 时刻；雷达的发射时刻相对实际射线位姿的离散误差小于 5 ms。默认策略的相应上界为 4 ms。首次需运行 `python3 tools/terrain_policy/fetch.py`。
