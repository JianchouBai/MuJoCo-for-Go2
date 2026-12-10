# ws_mujoco 场景重构、渲染性能与真实碰撞优化任务说明（Codex Prompt）

请在 `/home/bjc-go2/WorkSpace/ws_mujoco` 中完成下列改造。动手前先阅读 `AGENTS.md`、`docs/ARCHITECTURE.md`、`docs/HANDOFF.md`，遵守仓库约定：构建、测试、ROS 图/GUI 验证**分别串行**执行；修改传感器相关内容时记录单位、话题和坐标系。

## 0. 工作方式（必须遵守）

1. **先建快照**：工作区目前有大量已修改和未提交文件（`render_window.py`、`node.py`、`core.py`、障碍物编辑相关新文件等）。开工前在独立分支或 worktree 中把当前状态提交为基线 commit（提交信息写明“baseline before codex_improve_mujoco”），再开始修改。
2. **分三阶段，每阶段独立 commit，前一阶段测试全绿才能进入下一阶段**：
   - **阶段 A（渲染，低风险）**：任务 3（隐藏未用障碍物槽位）、任务 4（阴影默认关闭+开关）、任务 5（`gui_fps` 默认 30）。
   - **阶段 B（场景）**：任务 1（点云楼梯 + Mesh 化）、任务 2（两个 launch 入口 + 带楼梯工厂）。
   - **阶段 C（物理，高风险）**：任务 6（机器狗真实碰撞包络 + 自动适配）。
3. **不允许新增 pip 依赖**（依赖按 `requirements/*.lock` 锁定，且本机 venv 没有 `trimesh`/`numpy-stl`）。生成 mesh 只用 numpy 和标准库自己写 OBJ/STL。
4. 如果某项无法在当前环境验证（例如沙箱没有 `DISPLAY` 或 CUDA），**如实写“未实测”及原因，禁止编造数字**。GUI 与 GPU 实测需要访问 WSLg 与 CUDA，必要时说明需要用户在本机复测。
5. 已提供的测量脚本（均为本次问题定位时使用，可直接复用或扩展）：
   - `tools/profile_gui_render.py`：真实窗口分项计时。用法 `python tools/profile_gui_render.py <world> <fps上限,0=不限> <秒数> <cpu|gpu|gpu_optimized> [nophys]`；环境变量 `TOGGLES=noshadow,noskybox,...`、`CAP=<障碍物槽位数>`。
   - `tools/profile_physics_tick.py`：无窗口的物理步分项计时。
   - `tools/ab_primitives_render.py`：图元 vs mesh 渲染开销 A/B。

---

## 一、背景与已实测结论（无需重复排查）

环境：x86_64 WSL2 Ubuntu 22.04、RTX 5060 Ti、WSLg + Mesa 23.2.1 D3D12、MuJoCo 3.9.0。

1. 物理和 GPU 雷达不是瓶颈：`terrain` + `gpu_optimized` 每个 5 ms 物理步约 0.49 ms，开窗口时物理线程仍保持 RTF 1.000。
2. 帧率低完全来自 MuJoCo 窗口渲染，耗时集中在 `glfw.swap_buffers`（原 `spiral_stairs` 约 310 ms/帧，约 2.9 FPS）。
3. 根因：WSLg 的 Mesa D3D12 下，MuJoCo 内置图元（`box`/`cylinder`/`capsule`）每个有 **1–3 ms 固定开销**，与细分精度无关；`mesh` 几乎无开销（约 0.01 ms，机器狗 43 万面 CAD 也不慢）。150 个同类图元实测：box 152 ms、cylinder 286 ms、capsule 446 ms，对应 mesh 为 11.5 ms。
4. 障碍物编辑功能（`gui:=true`）预建 16 个 box 和 16 个 cylinder 槽位，未使用时停在 z>10000 m，但仍被绘制。
5. **`factory` 世界实测基线**（窗口 1024×768，不含物理）：默认配置（阴影开、32 槽位）**16.7 FPS**；关阴影 **39 FPS**；关阴影且隐藏槽位 **131 FPS**。所以“隐藏槽位”和“关阴影”两项都需要，且要分别验收。
6. 机器狗碰撞现状：上游 `.assets/models/unitree_go2/go2_mjx.xml` 只有 23 个小球碰撞体；机身仅 3 个约 5 cm 小球，`assembly` 顶部载荷没有碰撞体。注意上游碰撞体使用 MuJoCo 默认 `contype=1 conaffinity=1`，因此非相邻连杆之间**目前允许自碰撞**。

---

## 二、阶段 A：渲染（任务 3、4、5）

### 任务 3：不渲染未使用的障碍物槽位（必须解决）

- 文件：`render_window.py`，必要时配合 `physical_obstacles.py`、`obstacle_geometry.py`。
- 保留 `physical_obstacles.py` 的槽位池（物理和雷达不变；雷达在构造时按 group 建 BVH，**不要在运行时改槽位的 `geom_group`**）。
- 在 `SimulationWindow.render()` 里，`mjv_updateScene` 之后，从 `self._scene.geoms[:ngeom]` 中过滤掉“属于 `physical_obstacles.geom_ids` 但不在当前已放置 `self._obstacle_ids` 中”的 geom，压缩数组并更新 `scene.ngeom` 与 `self._base_geoms`。
- 已放置障碍物必须照常渲染、选中高亮（`highlight_obstacle_geom`）、点击拾取、拖拽、删除；物理与雷达行为不变。
- 验收：
  - 单测：未放置障碍物时，送入 `mjr_render` 前的 scene 中不含任何槽位 geom；放置 N 个后只含这 N 个。
  - `tests/test_physical_obstacles.py`、`test_obstacle_lidar.py`、`test_camera_controls.py`、`test_viewer_budget.py` 全部通过。

### 任务 4：窗口默认关闭阴影，并提供开关

- 文件：`render_window.py`、`node.py`、`only_robot.launch.py`、`only_robot_withstair.launch.py`（两个 launch 都要加）、`config/simulation.yaml`。
- `SimulationWindow` 新增参数 `shadows: bool = False`，初始化时设置 `scene.flags[mjRND_SHADOW]`（该标志会在帧间保持，已实测）。
- 新增只读 ROS 参数 `gui_shadows`（bool，默认 false），加入 `node.py` 默认参数表、`simulation.yaml`、两个 launch 的 `OPTIONAL_PARAMS`，启动时可 `gui_shadows:=true`。
- 窗口快捷键 `S` 实时切换阴影（不得与现有 `ESC`/`DELETE`/`BACKSPACE`/`F` 冲突）。

### 任务 5：默认 `gui_fps` 提高到 30

- 文件：`node.py` 的默认值，`SimulationWindow` 的默认值，`README.md`、`docs/` 中涉及默认值或示例的位置（`README.md` 现有示例里写了 `gui_fps:=15`，需更新）。
- 仍可用 `gui_fps:=<int>` 覆盖，保留正整数校验；更新受影响测试。
- 注意：`gui_fps` 只是上限，不保证帧率。

### 阶段 A 验收

- 用 `tools/profile_gui_render.py` 在 `factory` 上对比改造前后，要求：默认配置（阴影关、槽位隐藏）持续 **≥30 FPS**（参考基线 131 FPS）；`gui_shadows:=true` 时 **≥20 FPS**；记录两种配置下 `swap_buffers` 的 p95。
- 不依赖显示的硬指标：用 `mjv_updateScene` 统计 `scene.geoms`，确认不含未激活槽位。
- 阶段 A 通过后单独 commit。

---

## 三、阶段 B：场景（任务 1、2）

### 任务 1：读取点云实测楼梯，建立二层楼梯场景（替换旋转楼梯）并 Mesh 化

**1.1 点云测量**（写成可复现脚本放 `tools/`，如 `tools/measure_stairs_pcd.py`）

- 数据目录：`/home/bjc-go2/WorkSpace/Resource/Map/3th_to_4th_floor/`。
  - `GroundMap.pcd`：246,682 点，binary `x y z intensity`（float32），**主要用它**，地面和梯段分离清晰。
  - `GlobalMap.pcd`：229,980 点，覆盖整栋楼（z 最高约 29.8 m，y 跨度约 60 m），必须先裁剪到楼梯感兴趣区域，不得直接用全图拟合。
  - 请按 PCD 头部解析字段，不要硬编码偏移。
- 初步线索（粗粒度切片，**未验证，不是结论**）：
  - 下层地面约 z≈-0.51 m，上层地面约 z≈+3.49 m，总升高约 4.0 m。
  - 梯段看起来更像一条沿 +x 的直跑段：y≈-6.5…-3.9（宽约 2.6 m），x 约 -2.9…+3.8，z 约 0.3→2.4，之后转到上层平台；是否存在折返、休息平台以及护栏，必须由数据确认。
- 必须输出并记录：
  - 下层/上层楼面高度、总升高、各梯段走向与范围、梯宽、踏步数、**踏面深度、踢面高度**、休息平台/上层平台的位置与尺寸，以及点云里能看到的护栏/墙体。
  - 一张俯视图和一张侧视剖面图（PNG，放 `docs/reports/`），并保存测量结果 JSON。
  - 如果测量结果与上述线索严重不符（例如不是一条主梯段、总升高明显不是约 4 m），在总结里明确指出并说明建模取舍，不要硬套。
- 建模时把**下层地面平移到 z=0**，与工厂地面一致。

**1.2 楼梯场景生成与 Mesh 化**

- 按测量值生成两层场景。独立世界命名为 **`two_floor_stairs`**，同步更新 `node.py` 的 `world_path` 白名单、launch 参数说明、测试和文档。
- **删除原旋转楼梯**：`spiral_stairs.xml`、`tests/test_spiral_stairs.py`、`docs/reports/spiral-stairs.png`，并清理 README/docs/launch 中对 `spiral_stairs` 的引用。
- 渲染/碰撞分离（沿用 `factory.xml` 的做法）：
  - **视觉 + 雷达层**：楼梯结构（各梯段、平台、上层楼板、护栏、立柱/墙体）按材质合并成少量 mesh（如 3–4 个），`group="1"`、`contype="0" conaffinity="0"`，`inertia="shell"`（与 `factory.xml` 一致，避免非封闭网格体积检查失败）。窗口里不应再出现楼梯图元。三角面数要克制，因为 MID-360 的 BVH 会处理它们。
  - **物理碰撞层**：用 `box`/`capsule`/`cylinder` 等凸体贴合 mesh 表面，`group="3"`、`contype="1" conaffinity="1"`（窗口不绘制，雷达不扫）。
  - mesh 文件放 `src/go2_mujoco_description/worlds/meshes/`，在 XML 里用 `package://go2_mujoco_description/worlds/meshes/...` 引用（`core.py` 支持该写法；`CMakeLists.txt` 已安装整个 `worlds` 目录）。
  - **生成脚本和生成的 mesh 都要提交**（如 `tools/build_stairs_world.py`）。
- 关键限制：
  - `core.py` 用 `ET` 读取 world 后再 `MjSpec.from_string` 编译，**没有基准目录，不支持 world 内嵌 `<include>`**，也不能用相对路径引用 mesh。要么由生成脚本直接输出完整的世界 XML，要么给 `core.py` 增加 include 解析（须带测试）。
  - 工厂里使用 `<replicate>` 会使 MuJoCo 3.9 编译后的 `home.ctrl` 归零（见 `docs/HANDOFF.md`）。新世界请显式列出几何，不用 replicate，并像 `tests/test_factory.py` 那样断言 `qpos`/`ctrl` 与 flat 一致。
- 验收：
  - 视觉 mesh 与碰撞代理**表面一致**：在一批采样点上分别用 group 1 和 group 3 的 `mj_ray` 取高度，差值不超过约 3 mm。
  - CPU、GPU、`gpu_optimized` 三种后端的 MID-360 点云都能看到楼梯各级踏面；`terrain_clearance` 在各踏面读数正确；脚部与踏面有接触力。
  - **动态验收**：`terrain` 控制器在 `two_floor_stairs` 中实际从下层走到上层平台（给出路线、用时、是否摔倒）。如果走不上去，**如实报告并给出原因（如踢面高度超出策略能力），不得为了通过而擅自改低踢面**。
  - `scene.geoms` 中不应有楼梯相关的大量图元。

### 任务 2：两个 launch 入口 + 油罐旁带楼梯的工厂

- `only_robot.launch.py`：默认 `world` 改为 `factory`（无楼梯）；仍可 `world:=flat|building|...` 覆盖。
- `only_robot_withstair.launch.py`：当前与 `only_robot.launch.py` **逐字节相同，这是有意为之，便于在其上单独修改**。保持为独立文件，不改成 include；仅把默认 `world` 改为 `factory_with_stairs`，其余参数、事件处理与 `only_robot.launch.py` 保持一致。因此阶段 A 的参数改动（如 `gui_shadows`）要同步写进两份。请加一条测试，确保两份文件的 `OPTIONAL_PARAMS` 和 `generate_launch_description` 的参数集合保持一致，仅 `world` 默认值不同。
- 现有测试（`test_ros_interface.py`、`test_state_messages.py`）会加载 `only_robot.launch.py` 并使用 `sensor_overrides`、`generate_launch_description`，这两个名字不得改动或删除。
- 新增世界 `factory_with_stairs`（`src/go2_mujoco_description/worlds/factory_with_stairs.xml`），在 `factory.xml`（`Factory.stl` + group 3 代理体）基础上加入任务 1 的楼梯（视觉 mesh 与 group 3 碰撞体），注册到 `node.py` 的 `world_path`。`factory` 和 `flat` 的 `home` 保持一致，**`factory_with_stairs` 同样保持与 flat 一致的 `home`**，不要为楼梯移动出生点。
- 放置位置（已按世界坐标核对，`factory` body 位于 `(-93, -82, 0)`）：
  - 北侧油罐群共 6 个，半径 4 m，中心为 `(29,27)`、`(43,27)`、`(29,41)`、`(43,41)`、`(29,55)`、`(43,55)`，罐间过道宽约 6 m；南侧另有 2 个罐在 `(53,-56)`、`(67,-56)`。
  - **不要放在罐群西侧**：`east_west_span`（z 3–6 m，覆盖 x≈-47…19、y≈42…45）和其立柱在那里收尾，剩余空隙只有约 6 m，而楼梯上平台高约 4 m；东侧被 `northeast_building`（x≈53…81、y≈23…39）占据。
  - **推荐的候选区域**：罐群南侧空地，大致 x∈[20,48]、y∈[-10,22]，机器狗从 `(0,0)` 出发需走约 25–40 m。这是按代理盒推算的，**尚未用 `Factory.stl` 验证**。请用 `mj_ray` 对 STL 做俯视采样，确认楼梯足迹（含上层平台垂直投影）下无建筑、罐体、棚架或立柱，再最终选定。
  - 楼梯入口朝向开阔地，且不得堵住现有“罐间过道保持畅通”的测试（`tests/test_factory.py`）。
  - 在总结中写明最终世界坐标、朝向、与相邻罐体的间距。
- 验收：
  - 两个入口默认加载的世界正确，安装后能被 `ros2 launch` 找到（`go2_mujoco_sim` 是 ament_cmake 包，`CMakeLists.txt` 已安装整个 `launch`、`config` 目录，无 `setup.py`）。
  - 楼梯足迹与现有工厂几何无重叠，入口无遮挡。
  - 带楼梯工厂中，`terrain` 控制器能完成登梯（同任务 1 的动态验收）。

### 阶段 B 验收与 README/docs

- 更新 `README.md`、`docs/ARCHITECTURE.md`、`docs/HANDOFF.md`、`docs/ROS_INTERFACES.md` 中关于世界列表、默认 world、launch 入口和楼梯参数的描述。
- 在 `factory` 和 `factory_with_stairs` 上重新测量 FPS，要求仍然 ≥30 FPS（默认配置）。
- 阶段 B 通过后单独 commit。

---

## 四、阶段 C：机器狗真实碰撞（任务 6，风险最高，最后做）

- 文件：`payload.py`、`core.py`，可新增 `robot_collision.py`。**不得修改 `.assets/models/unitree_go2/go2_mjx.xml`**，在装配阶段通过 XML 或 `MjSpec` 注入。
- 碰撞体全部放 `group="3"`（不绘制、雷达不扫），**必须显式 `mass="0"`**（未指定质量的 geom 会按密度 1000 加质量并改变惯量）。
- **覆盖范围**：
  - 机身 `base`：贴合 CAD 外壳（`base` 坐标系约 x∈[-0.132,0.332]、y∈[-0.097,0.097]、z∈[-0.097,0.089]），取代稀疏的 3 个小球。
  - 顶部载荷（`go2_payload` 子树：`back_bracket`、`lidar_camera_bracket`、`mid360`、`dock_rails`、`compute_base`），高度到约 z=0.199 m。
  - 四条腿（hip/thigh/calf）贴合连杆外形。
  - 四个脚球（`FL`/`FR`/`RL`/`RR`，半径 0.0175、位置 `(-0.002,0,-0.213)`、`condim=3`、`solimp="0.9 .95 0.023"`）**尺寸、位置、摩擦参数一律不变**。
  - `robot_model=assembly` 与 `stock` 都要可用。
- **自动适配加装模型**：装配阶段扫描机器人（含 `go2_payload` 任意深度子 body）：
  - 已有显式碰撞体的 body（含脚球）保留，不覆盖。
  - 挂有视觉 mesh、没有显式碰撞体的 body，读取每个视觉 mesh 的顶点（计入 geom 的 `pos`/`quat`/scale），在 body 局部坐标系中逐 mesh 生成紧贴的 AABB `box`，自动加为 `group=3`、`mass=0` 的碰撞 geom，命名 `col_*`。
  - **已知取舍（写入文档）**：按 mesh 包围盒生成的碰撞体会把空心支架、支架空隙“填实”，这是可接受的保守近似。
  - 机身和四肢优先由同一套拟合逻辑驱动。
- **`collision_profile` 开关**：新增参数 `collision_profile: sparse|full`（默认 `full`）。`sparse` 即原有上游碰撞体，作为回退，也便于做 A/B 回归。
- **禁止自碰撞**：
  - 现状是上游碰撞体 `contype=conaffinity=1`，非相邻连杆间允许自碰撞；本任务要求机器人各碰撞体之间**不碰撞**，与世界/障碍物**碰撞**。
  - 推荐机器人碰撞体 `contype=2 conaffinity=1`，世界和障碍物保持 `contype=1 conaffinity=1`（MuJoCo 规则：`(ct1&ca2)||(ct2&ca1)`）。这只允许改 `contype`/`conaffinity`，**不得改尺寸和摩擦**。
  - 世界里自定义的碰撞体掩码若与此冲突要一并检查（如 `physical_obstacles.py` 的槽位和 `factory`/`building` 的碰撞体）。
- **质量/惯量/命名不得破坏**：
  - `tests/test_payload_assembly.py::test_payload_preserves_actuation_and_stock_body_inertia` 全部通过；
  - `cad_*` 视觉 geom 的名称、材质、`contype=0 conaffinity=0` 不变，`test_approved_cad_meshes_match_ros_links_and_materials` 通过。
- **策略回归（重点）**：更大的腿部/机身包络可能卡住台阶边缘，进而影响 RL 策略表现。分别用 `profile=sparse` 与 `profile=full`、`default` 与 `terrain` 两种控制器，在 `flat`、`building`、`two_floor_stairs`（或 `factory_with_stairs`）上做同一条路线，记录：是否完成、用时、是否摔倒、峰值接触数。`full` 相对 `sparse` 若明显退化，要在报告里指出并给出原因，不要悄悄调参数掩盖。
- 性能要求：渲染和雷达增量 0 ms；物理步增量可忽略，RTF 保持 1.000。

阶段 C 通过后单独 commit。

---

## 五、测试与验收清单（须串行执行）

1. **新增/更新单元测试**覆盖：任务 1（楼梯高度/梯宽/踏面探测、三后端雷达、mesh 与碰撞一致性、无大量可见图元）、任务 2（两个入口默认 world、launch 参数一致、楼梯足迹无重叠、home 与 flat 一致）、任务 3（槽位过滤）、任务 4（阴影默认关、参数与快捷键）、任务 5（默认 30）、任务 6（身体各部位与障碍物接触、站立/行走/爬梯零自碰撞、自动加装模型生成 `group=3`/`mass=0` 碰撞体、`sparse` 与 `full` 开关）。
2. **构建与全量测试**：`source scripts/env.sh && colcon build`；完整 `pytest`；GPU 相关用 `GO2_TEST_GPU=1`（若环境不支持，说明未跑）。
3. **真实启动与帧率实测**（需要 WSLg）：
   - `ros2 launch go2_mujoco_sim only_robot.launch.py controller:=terrain gui:=true rviz:=true lidar_backend:=gpu_optimized`（无楼梯工厂）
   - `ros2 launch go2_mujoco_sim only_robot_withstair.launch.py controller:=terrain gui:=true rviz:=true lidar_backend:=gpu_optimized`（带楼梯工厂）
   - 记录改造前后 FPS（含默认关阴影与 `gui_shadows:=true`）、物理 RTF、单步耗时；结束后清理所有 ROS/GUI 进程。
4. **交付总结**：文件清单；点云测得的楼梯尺寸与最终建模参数；楼梯放置坐标、朝向和与相邻罐体的间距；各阶段测试结果；改造前后 FPS 对比表；策略回归对比表；未能实测的项目及原因。
