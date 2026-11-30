# MuJoCo 窗口鼠标视角 Implementation Plan

使用 superpowers:subagent-driven-development 和 superpowers:test-driven-development 执行。
目标是在 Go2 的现有 GLFW 窗口操作相机。实现使用 Python GLFW 和 MuJoCo 3.9.0，事件由现有窗口线程处理。[设计](../specs/2026-11-27-camera-drag-design.md)

## Global Constraints

鼠标左键环绕、右键自由平移、滚轮缩放、F 恢复跟随 base；保留窗口关闭、暂停期间的交互和现有绘制预算。

## Review Focus

检查初次按下的参考坐标、仅点击和拖动后松手、自由模式平移能跨帧保持、缩放方向与逻辑窗口高度、恢复跟随后的方向和距离。

### Task 1: GLFW 相机操作

- [x] 在 `tests/test_camera_controls.py` 通过 GLFW 窗口接口投递输入，用原生 MuJoCo 相机和最小模型断言实际角度、焦点、距离与跟随目标；覆盖无按键移动和无有效窗口高度。运行新测试并记录首次预期失败。
- [x] 编辑 `src/go2_mujoco_sim/go2_mujoco_sim/render_window.py`，把同一窗口的按键、鼠标按钮、光标、滚轮接入相机。左键绕当前焦点转动，右键首次有效移动时进入自由相机并在屏幕平面平移，滚轮向上拉近，F 恢复对 base 的跟随。拖动相对位移按逻辑窗口高度归一化，松键后移动鼠标不会移动相机。
- [x] 运行 `python -m pytest -q tests/test_camera_controls.py tests/test_viewer_budget.py` 和完整 `python -m pytest -q tests`，提交实现和测试。
- [x] 由主 Agent 更新 README 和 HANDOFF、独立构建并运行正式启动入口，验证真实 GLFW 输入及 ROS 传感器，独立评审后集成到正式目录。
