# Go2 背部装配、MID-360、双气体探头与风速风向仪

ROS 启动器默认选择 `robot_model:=assembly`，机身与四肢使用 `../cad_skin/` 下按 13 个连杆配准的整机 CAD 网格，拓展坞双导轨由附件提供。可用 `robot_model:=stock` 切回原来的机身和雷达代理几何。两个模型使用同一套 Go2 关节、控制器和场景。

`assets.xml` 登记网格和纹理，`attachment.xml` 定义固定安装关系和测点。位置以米表示，四元数顺序为 `w x y z`。机身在 MuJoCo 中名为 `base`，对应 ROS 的 `base_link`。模型有两条安装路径。

- 机身 → 下层背部支架 → 雷达相机支架 → 30° 倾斜安装面 → MID-360 → 点云测量站点。航插朝机尾上方。
- 机身 → 双导轨 → 算力底座 `compute_base` → 左右气体探头和中间风速风向仪。传感器板朝机尾。

Livox 用户手册第 12 页和第 19 页将测量原点定义在安装底面上方 47 mm 的中心线上，+X 指向航插的反方向，+Z 沿扫描轴。该站点与安装面的相对四元数为单位四元数，倾角由上一级安装面提供。雷达程序在每一物理步使用测量站点的世界位姿，点坐标以米表达在 `livox_frame`。内置 IMU 沿用以该系表达的芯片偏移。四肢、机身、支架、底座和三个传感器网格参加点云遮挡检测。雷达自身外壳属于显示组 2，扫描射线可以离开光学窗口。

几何来自宇树带拓展坞的整机 CAD、项目中的两件 STEP 支架与算力底座，以及 [Livox 官方 MID-360 STEP 和用户手册](https://www.livoxtech.com/cn/mid-360/downloads)。机身配准使用前后髋轴，CAD 与仿真模型的髋部定位残差最大约 0.52 mm。下支架与上支架贴合面按高出导轨顶面 10.64 mm 摆放，该高度待实机复测。

## 三个传感器相对 compute_base 的外参

下表两列位置均以 `compute_base` 为参考系，单位为米。安装原点取各自底板下表面中心。安装坐标轴和测点坐标轴均为 X 前、Y 左、Z 上，四元数为 `1 0 0 0`。斜杆倾角已经包含在网格里。

| OBJ | 固定刚体 | 安装原点 XYZ | 测点 site | 测点 XYZ |
| --- | --- | --- | --- | --- |
| Gas_Left.obj | gas_left_mount | −0.12600046, +0.0805, 0.00400020 | gas_left | −0.12600046, +0.250, 0.34516023 |
| Wind_Sensor.obj | wind_mount | −0.12600046, 0, 0.00400020 | wind | −0.12600046, 0, 0.34515924 |
| Gas_Right.obj | gas_right_mount | −0.12600046, −0.0805, 0.00400020 | gas_right | −0.12600046, −0.250, 0.34516023 |

`compute_base` 在 `base_link` 中的位置是 `(-0.018955359, 0, 0.085592937)` m，坐标轴同向。左右气体测点取圆柱中心，间距为 500 mm，探头外缘总宽 560 mm。风测点取换能器与顶盖间的几何中心，箭头指向机头。实际进气口位置、风向零位和来风定义需按实机校准。

`Simulation.extensions.register` 可按 `site` 名读取世界位姿和仿真时间。对应的固定关节见 `../urdf/go2_assembly.xacro`。使用外部 `robot_state_publisher` 时设置 `publish_sensor_tf:=false`，避免重复发布。工厂场景启用 `environment_sensors:=true` 后，三个测点通过独立的气体和风速仪节点查询 F4 回放，测量话题为 `/gas/left`、`/gas/right` 和 `/wind`。

三个附件质量设为零。碰撞配置 `full` 分别用底板、支杆和探头的简化形状参与接触，`sparse` 移除这些碰撞体。研究负载动力学时需补充实测质量、质心与惯量。

## 从 CAD 重新导入

使用 Go2_Wind 的 500 mm 版 `OBJ_parts` 导出，源文件校验值见 [sensor_sources.sha256](sensor_sources.sha256)。在 ws_mujoco 根目录执行以下命令，路径替换为包含三个原始 OBJ 及同名 MTL 的目录。

```bash
source scripts/env.sh
python tools/import_payload_sensors.py /path/to/Go2_Wind/OBJ_parts
```

转换程序将原始坐标 `(x, y, z)` 映射为各底板局部坐标 `(z + 0.186031, x - seat_y, y - 0.4367802143)`，其中 `seat_y` 为表中的安装原点 Y。每个文件合并为单个网格，避免 MuJoCo 3.9 只读取首个子对象。原始 MTL 漫反射颜色通过共享的 `sensor_palette.png` 保存。三个网格分别包含 10,876、86,371、10,876 个三角面（按上表顺序）。
