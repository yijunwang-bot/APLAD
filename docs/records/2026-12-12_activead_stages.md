# ActiveAD 两阶段复现记录

2026-12-12，在独立仓库 APLAD 的 `codex/activead-selection-stages` 分支实现。冷启动与逐轮更新独立提交。操作入口、接口和论文对照见[组合指南](../usage/05_combine_selection_stages.md)、[冷启动](../methods/activead/initial.md)和[逐轮更新](../methods/activead/incremental.md)。

| 核对项 | 实际结果 |
| --- | --- |
| 本地基线 | `main` 起点 `2bd2129`，开发前工作区干净 |
| 服务器基线 | 只读比较 `/mnt/sdc/wyj/APLAD` 的 src、configs、examples、tests。三项 Windows 换行差异经 LF 归一化后内容一致，其余对应文件原始 SHA-256 一致 |
| 数据处理环境 | 服务器 Linux x86_64，宿主系统 Python 3.12.3；读取 VAD 索引用现有 `/mnt/sdc/miniconda3/envs/sparsedrive/bin/python -B` 和 NumPy 1.23.5、nuScenes devkit |
| 本地计算环境 | Windows，`D:/Anaconda3/python.exe` 3.13.5，`PYTHONPATH` 指向本仓库 src |
| 单元测试 | 运行 `python -B -m unittest discover -s tests -q`，37 项通过。涵盖分层配额、轨迹评分、逐帧校验、跨轮输入与原有随机基线 |
| 真实数据组合 | 28,130 帧、700 个官方训练场景，27,430 帧有有效未来步；Ego-Diversity 首轮新增 70 个，随机对照下一轮新增 70 个，累计 140 个 |
| 合成组合 | 随机初始化 2 个，ActiveAD 对另外 5 个打分，新增 07、05。分数与手算一致 |
| 模型范围 | CPU 选样，沿用已有依赖。真实逐轮 VAD 训练、原生预测导出、规划性能评测仍待接入 |
| 同步范围 | 服务器只读，导出程序通过标准输入执行，结果写在本机。代码和 Markdown 本次在本地交付 |

### 数据来源与产物

- 原始 `v1.0-trainval/scene.json` SHA-256 为 `bdc3211bfbfda652d5e9dab73c45c7132925ca84f869bf45e8e14edeafb1d20b`。
- `vad_nuscenes_infos_temporal_train.pkl` SHA-256 为 `29a41cdbf710a3788e054a33bcf788e9f3c2d51c3029f6c5b3123952172093a2`。源路径见冷启动说明。
- `D:/projects/L4_E2E/wyj/APLAD/runtime/results/activead_20261212/` 保存真实训练场景清单 `train_manifest.json`、初始 70 个场景 `round_000.json`、随机对照 `control_random_round_001.json` 和合成实验 `demo/`。
- `D:/projects/L4_E2E/wyj/APLAD/runtime/validation/activead_stages_20261212/verification.json` 保存产物文件哈希、分组计数、合成排名及本地链接检查结果。
