# Go2 RL Lab 地形策略

该可选策略来自 Tianyang Wu 等作者发布的 `go2-mixed-moe-cts` 第 82,500 次迭代。发布仓库 `wty-yy/go2_rl_gym_data` 固定在 `d1f19f0a486e171c327d8c3da2d31dba294e6586`。该版本模型卡标注 MIT。请保留作者署名与许可证。 [原作者模型卡](https://huggingface.co/wty-yy/go2_rl_gym_data/blob/d1f19f0a486e171c327d8c3da2d31dba294e6586/README.md) · [原始导出文件](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/d1f19f0a486e171c327d8c3da2d31dba294e6586/go2_rl_lab/2026-10-13_15-35-09_mixed1.3.2resume_82.5k_0.6929/exported)

| 本地文件 | 字节 | SHA256 |
|---|---:|---|
| `policy.onnx` | 6,442,642 | `6ad8e4672301be9d2e3c610b2c9a79cf2833993fd0a6b253622e96faab1a8f95` |
| `config.yaml` | 77,869 | `c811883b5f96cde90fdc330df7d474d37b1540bbfefe19ba733c95f60c7e5474` |

在任务工作树执行 `python3 tools/terrain_policy/fetch.py` 安装至 `.assets/go2_rl_lab`，或用 `--source /path/to/exported` 从现有导出文件安装。使用 `--verify-only` 可离线核验。从来源取得的原始 ONNX 和导出配置逐字节保留。训练检查点和 TorchScript 未纳入这套部署。

部署参考源码为 `wty-yy/go2_rl_lab` 提交 `6c95d9feef4814c25eb6536e61bb38e1d1d718d4`。其根许可证列有 Tianyang Wu 的 MIT 条款，以及 Unitree RL Lab 和 RSL-RL 的继承许可证。部署示例中的 `deploy/deploy_mujoco/config.yaml` 列有四足机器人关节顺序、站立角、执行器参数、物理步长和策略分频。安装目录中同名的 `config.yaml` 是模型发布方的导出元数据。 [部署配置](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/deploy/deploy_mujoco/config.yaml) · [部署参考实现](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/deploy/deploy_mujoco/deploy_go2.py) · [来源许可证](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/LICENSE)
