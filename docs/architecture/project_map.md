# APLAD 项目目录与代码导览

从本地 `D:/projects/APLAD` 开始。先问三个问题：谁负责预测？谁决定买哪些标注？谁把清单交给训练程序？这三件事分别由驾驶模型、选样方法和实验脚本负责。[服务器目录](../usage/07_server_code_locations.md)保留部署时的旧路径，不能直接套用本地新目录。

## 一、根目录

| 目录 | 读它的理由 |
| --- | --- |
| `external/` | 上游源码，按驾驶模型和主动学习对照方法分开。不在这里实现论文改动。 |
| `integrations/` | [sources.json](../../integrations/sources.json) 记录来源、提交号和本地路径；[.gitmodules](../../.gitmodules) 管理 Git 子模块。服务器路径按实际部署记录。 |
| `src/` | 我们写的 Python 包：论文方法、对照适配、公共实验框架。 |
| `tools/` | 读真实数据、调用外部模型、准备训练、评估、检查结果。不是每个工具都会训练。 |
| `configs/` | 实验参数和机器路径。配置文件不是实验结果。 |
| `examples/` | 可重复的小输入，供教学、调试和回归测试。 |
| `tests/` | 检查选样、预算、权限、损失、梯度和数据隔离等行为。 |
| `docs/` | 研究设计、方法说明、实验过程和结果。 |

## 二、external：谁做预测，谁挑样本

### external/models

| 子目录 | 内容 |
| --- | --- |
| `vad/` | VAD 是向量化端到端驾驶模型。我们使用 VAD v1 的 Tiny 配置，在 nuScenes 上研究检测、建图、运动预测和自车规划。先看 `projects/configs/VAD/VAD_tiny_e2e.py`，再看 `projects/mmdet3d_plugin/` 和 `tools/train.py`。 |
| `transfuser/` | 原版 CARLA 2022 实现，用相机与激光雷达做驾驶决策。不是 NAVSIM 的 TransFuser，后者由 `tools/navsim/` 通过独立 NAVSIM 源码路径调用。 |

### external/baselines

| 子目录 | 方法及选样依据 | 我们的入口 |
| --- | --- | --- |
| `vaal/` | Variational Adversarial Active Learning，变分对抗主动学习。VAE 编码图像，判别器估计其像不像已标注数据。优先挑得分低的样本。 | [图像推理](../../tools/vaal/score_scenes.py) → [场景聚合](../../src/baselines/vaal.py) |
| `coreset/` | CoreSet 关注覆盖范围。给每个场景一个特征向量，贪心版本每次选离最近已选中心最远的候选。 | [贪心选择](../../src/baselines/coreset.py) 或 [求解器结果校验](../../src/baselines/coreset_solution.py) |
| `activeft/` | ActiveFT 用预训练特征做冷启动选样，在尚未训练目标驾驶模型时寻找有代表性的子集。 | [调用上游优化器](../../tools/activeft/select_scenes.py) → [索引转场景 ID](../../src/baselines/activeft.py) |

**VAAL 举例**：同一帧两个相机得分 0.2、0.4，帧均分为 0.3。若第二帧均分为 0.5，场景均分为 0.4。另一个场景得分 0.7，预算只够选一个时优先选 0.4。实际按配置的全部视角聚合。得分不是规划误差，也不是碰撞概率。推理工具需要已有 VAE 和判别器权重，选样适配不负责训练这两个网络。[详细说明](../methods/vaal/incremental.md)

## 三、src：论文、对照和实验框架

### src/aplad：论文方法

| 文件 | 功能 |
| --- | --- |
| [navsim_initial.py](../../src/aplad/navsim_initial.py) | NAVSIM 先导冷启动：按自车运动分层，用速度分位点抽样。不是完整新版冷启动协议。 |
| [partial/scoring.py](../../src/aplad/partial/scoring.py) | 根据已对齐的预测计算任务不确定性等分数。输入由外部提供，不在此运行驾驶模型。 |
| [partial/allocation.py](../../src/aplad/partial/allocation.py) | 旧版按 D、M 配额分配，每个场景最多一个辅助任务。 |
| [partial/training.py](../../src/aplad/partial/training.py) | 保存共同 M0、历史监督和 D/M 权限。保留规划 P，辅助损失只接收有权限的子批次。支持同一样本 D+M。 |
| [partial/diagnostics.py](../../src/aplad/partial/diagnostics.py) | 先冻结盲选清单，再对照各实验分支的损失，避免先看标签再选。 |

旧版分配器和新版训练权限不是同一层。能训练 D+M 不等于旧分配器已经能买 D+M。完整 A/B 估值与重训闭环仍需真实模型验收。

### src/baselines：对照方法的场景适配

- `activead/`：按论文实现，未直接引入作者完整工程。[`ego_diversity.py`](../../src/baselines/activead/ego_diversity.py) 做冷启动；[`incremental.py`](../../src/baselines/activead/incremental.py) 用预测计算 DE、SC、AU 排名。
- `random_sampling.py`：固定种子的随机对照。其余 `vaal.py`、`coreset*.py`、`activeft.py` 对应上表。它们主要回答“选哪个场景”，APLAD 还要回答“这个场景买哪种标注”。

### src/framework：公共规则

- `datasets/`：`nuscenes.py` 检查场景清单；`navsim_admission.py` 按日志隔离用途、限制锚点数、校验审计记录。准入不自动启动训练。
- `models/`：定义适配接口与所需依赖。VAD、CARLA TransFuser 的通用训练入口仍未实现，真实实验看 tools。
- `strategies/`：`base.py` 定义通用接口，`round_inputs.py` 检查输入来源，`navsim_masks.py` 生成旧对照组权限。
- `cli.py` 解析命令，`config.py` 读取配置，`runner.py` 写计划，`initialization.py` 和 `rounds.py` 分别处理首轮和追加选样。保留 `python -m aplad` 入口。
- `partial_cli.py` 与 `partial_demo.py` 负责离线命令及合成演示，不属于论文算法。

## 四、tools：真实实验在哪里

| 子目录 | 入口与用途 |
| --- | --- |
| `nuscenes/` | `export_activead_manifest.py` 从数据集导出场景清单。 |
| `vaal/`、`activeft/` | 分别做权重推理和特征选样，输出给对照方法使用。 |
| `vad_partial/` | 旧六组看 `experiment.py → train.py → evaluate.py`；新版权限看 `partial_v2.py`；原生复现看 `launch_activead_native.py`。 |
| `vad_partial/scenario_analysis/` | 复查不同场景的约束、梯度和损失，不是训练入口。 |
| `navsim/` | `cold_start.py` 和 `compare.py` 是先导实验；`workbook_*.py` 做数据、模型和损失验收。 |
| `navsim/partial17/` | 旧 17 轮对照的权限、训练与指标脚本，不是新版主实验。 |

## 五、configs、examples、tests

- `configs/datasets/` 定义数据版本，`models/` 记录模型版本，`machines/` 指定环境和路径，`strategies/` 选择算法，`experiments/` 组合协议。新版 NAVSIM review 配置是审核清单，不是可直接启动的训练配置。
- `examples/nuscenes_scene_manifest.json` 是小型场景清单。`activead/` 放预测，`activeft/` 放选中索引，`coreset/` 放特征向量，`vaal/` 放判别器分数。它们都是合成输入。另一个 `navsim_admission.json` 是针对已审计日志的数量策略，不含传感器数据。
- `tests/` 按功能命名。例如 `test_vaal.py` 检查分数排序，`test_partial_training.py` 检查任务权限，`test_navsim_admission.py` 检查数量与隔离。通过单元测试不代表已复现论文。

**第一次上手**：在根目录用 PowerShell 跑下面两行，先看 VAAL 如何用小数据选样，不需要 GPU。

```powershell
$env:PYTHONPATH = 'src'
python -B -m unittest discover -s tests -p test_vaal.py -v
```

接着读 [VAAL 测试](../../tests/test_vaal.py) → [场景排序](../../src/baselines/vaal.py) → [任务权限](../../src/aplad/partial/training.py) → [VAD 实际接入](../../tools/vad_partial/partial_v2.py)。这样能看到从选样到监督的区别。

## 六、docs：去哪找研究资料

`architecture/` 看架构，`usage/` 看操作，`datasets/` 看数据，`integrations/` 看模型接入，`methods/` 看方法。 `design/` 存研究设计，`paper/` 存论文稿，`records/` 存实验记录及审计数据，`专利/` 存专利材料，`.obsidian/` 是编辑器配置。历史记录保留当时的路径和命令。
