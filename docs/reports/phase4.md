# 三维建图和已有地图定位

在 Orin 的 Humble 回环域 168，将同一份 20 秒的仿真录包分别送入本机已安装的三个原始程序。算法只接收雷达、IMU、安装 TF 和时钟，真值在回放后独立读取。回放速度为 0.65 倍。轨迹使用估计 header 时间戳，插值真值基座位置和姿态，应用基座到芯片的杆臂，按首帧对齐后计算位置 RMSE。短路线共有约 1.97 m 的芯片行程。

| 算法及输入 | 持续追踪 | 3D 位置 RMSE | 输出 |
|---|---:|---:|---|
| GLIM GPU、22 B PointCloud2 | 370 个估计，18.47 s | 1.17 mm | 磁盘原生地图 1 个子图、369 帧、非空点/法向/协方差与因子图。此短窗收到 370 帧已配准点云，在线 map 话题未发图。 |
| FAST-LIO2、CustomMsg | 397 个估计，19.80 s | 12.23 mm | /map_save 成功；PCD 17,924 点。 |
| Funny 建图、CustomMsg | 378 个估计，18.87 s | 43.26 mm | /save_map 成功；PCD 5,284 点。 |
| Funny 载入上述地图定位 | 378 个估计，18.87 s | 12.09 mm | 冷启动从同一地图初始位置持续追踪。 |
| Funny 建图、原生 MID360 PointCloud2 | 378 个估计，18.87 s | 32.81 mm | /save_map 成功；PCD 5,138 点。 |
| Funny 载入原生点云路径生成的地图 | 378 个估计，18.87 s | 16.09 mm | 终点 6.73 mm。直接在保存的地图坐标下比较定位和同时间建图轨迹，不做二次对齐，RMSE 33.70 mm，航向 RMSE 0.252°。 |

Funny 本机版本的 CustomMsg 解包将 line/tag 写入内部 time 的中间字节。逐点检查 1,053,399 个回波，时间绝对改变量中位 5.506 ms，最大 15.726 ms。外部适配器将仿真的 22 B 格式转换至原驱动的 26 B MID360 布局，随后走 Funny 的原生点云分支。全包复核位置、强度、标签、线号与时间，最大时间差 0 ns。上述两组 Funny 结果分别保留。比较使用默认安装外参并在同路线回放，不代表跨楼层重新定位或长期漂移精度。GLIM 与 FAST-LIO2 在本机验证了在线里程计与建图，冷启动已有地图定位由 Funny 验证。

GLIM 正常结束并写出原生地图。FAST-LIO2 和 Funny 首先通过保存服务写出可重新读取的 PCD，然后由测试结束本次进程组。两者编译期写入路径使用只读根文件系统和任务目录的私有绑定挂载，运行前后对照 1,273 个原始文件的大小和修改时间均一致。地图与完整 CSV 留在任务目录 .runtime；版本库保留[逐项误差及点云计数](phase4/trajectory.json)。

## 复现

从任务工作树加载环境后执行。每次使用新的地图输出目录，Funny 定位使用刚建图的同一目录。可先用现有 .runtime/slam-route，或生成自己的录包。

```bash
source scripts/env.sh
source install/setup.bash
python tools/slam/record_route.py .runtime/my-route --world flat
python tools/slam/replay.py fastlio .runtime/my-route .runtime/my-fastlio
python tools/slam/replay.py glim .runtime/my-route .runtime/my-glim --backend gpu
python tools/slam/replay.py funny-mapping .runtime/my-route .runtime/my-funny --native-points
python tools/slam/replay.py funny-localization .runtime/my-route .runtime/my-funny --native-points
PYTHONNOUSERSITE=1 /usr/bin/python3 tools/slam/trajectory.py .runtime/my-route \
  .runtime/my-funny/funny-localization/trajectory.csv \
  --map-reference .runtime/my-funny/funny-mapping/trajectory.csv
```
