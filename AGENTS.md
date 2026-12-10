# ws_mujoco 开发约定

本仓库是独立的 Humble ROS 工作空间。在任务工作树根目录构建、测试和启动。先读取 docs/ARCHITECTURE.md 和 docs/HANDOFF.md。构建与 ROS 图、GUI 和机器人资源验证分别串行执行。

本机为 x86_64 WSL2 Ubuntu 22.04，使用 RTX 5060 Ti。按 [WSL2 安装指南](docs/WSL2.md) 在仓库的独立 Python 3.10 venv 中安装 `requirements/deploy-x86_64.lock` 锁定的依赖。ROS 默认使用 GPU 雷达、CPU 物理及策略推理，可通过 lidar_backend:=cpu 运行 CPU 射线参考实现。运行真实控制器时不启动任何真机命令桥。外部资产精确固定版本和哈希，安装脚本只写任务环境。修改传感器时验证时钟、字节布局、坐标与真实消费端兼容性，记录测试使用的单位、话题和帧。
