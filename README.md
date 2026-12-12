# APLAD

端到端驾驶主动学习实验框架。第一版围绕 **VAD v1 + nuScenes + 场景级随机采样**，仅实现配置校验与实验计划生成，不包含模型训练、推理、评测或依赖安装。

VAD 官方 `main` 和 TransFuser 官方 `2022` 分支已做源码级接入，分别位于 `external/vad`、`external/transfuser`，确切版本固定于 `integrations/sources.json` 和 Git 子模块。VAD 配置选择原版 VAD v1；TransFuser 需要 CARLA 路线数据，尚未开放实验执行。两份模型均未安装依赖、编译或训练，接口边界见 `integrations/`。

GitHub 首次获取完整代码：

```shell
git clone --recurse-submodules https://github.com/yijunwang-bot/APLAD.git
```

已有克隆补齐源码：`git submodule update --init --recursive`。普通 clone 不自动下载子模块。external 下未注册的内容继续被忽略；服务器使用不含 `.git` 和 Markdown 的文件部署，不执行上述 Git 命令。

组织原则和后续扩展边界见 [架构约定](docs/architecture.md)：参考 Evo-Sim 的组件分工，保持外部源码、模型适配、数据契约、选样策略和运行产物分离。当前 TransFuser 为 CARLA 官方版，不等同于 NAVSIM 的同名模型适配。

## 第一版可以做什么

- 用 Python 标准库组合模型、数据集、策略、机器和实验 JSON 配置，无需安装第三方包。
- 按场景随机选择初始训练数据，以及后续各轮新增数据；固定种子、排序候选，保证同一输入可复现。
- 明确区分 train/val/test，同一场景只能出现一次；只从 train 中已有标注的场景模拟主动学习。
- 保存配置、数据清单快照、版本信息和每轮选择。拒绝覆盖已有实验目录，预算不足直接报错。

示例全部为虚构 ID，不代表已下载或处理真实 nuScenes。初始 round_000 选择 2 个场景，之后两轮各增加 2 个，总共生成 3 轮计划。随机选择不依赖模型输出，因此可以预先生成各轮选择。

## 不安装依赖的使用方法

在 PowerShell 中：

```powershell
Set-Location D:/projects/APLAD
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONDONTWRITEBYTECODE = '1'
python -m aplad validate --config configs/experiments/vad_nuscenes_random_demo.json --manifest examples/nuscenes_scene_manifest.json
python -m unittest discover -s tests -v
```

生成计划（输出路径必须不存在）：

```powershell
python -m aplad plan --config configs/experiments/vad_nuscenes_random_demo.json --manifest examples/nuscenes_scene_manifest.json --output D:/projects/L4_E2E/wyj/APLAD/runtime/results/demo_001
```

`plan` 不启动任何模型进程，不创建 Conda 环境。`pyproject.toml` 为后续打包准备，本次不需要执行 pip install。管理层支持 Python 3.8+，各论文模型使用独立解释器。

## 目录与扩展位置

| 路径 | 职责 |
| --- | --- |
| configs/models | 模型版本、原生配置与初始权重 |
| configs/datasets | 数据版本、选样单位和原生 infos 位置 |
| configs/strategies | 主动学习方法配置 |
| configs/machines | 模型解释器、代码、数据、运行产物路径 |
| configs/experiments | 组合以上组件，并指定种子、轮数、预算 |
| src/aplad/models | ModelAdapter 接口及 VAD 接入边界 |
| src/aplad/datasets | 场景索引校验与数据集逻辑 |
| src/aplad/strategies | AcquisitionStrategy 接口、随机采样和策略注册表 |
| src/aplad/runner.py | 各轮计划与记录写出 |
| integrations | 外部模型接入约定 |
| tests | 可复现性、隔离、预算等关键检查 |

组件配置路径相对于实验 JSON 所在目录。机器配置不执行命令，输出位置由 CLI 显式指定。私人机器配置使用 `*.local.json`，默认不提交。

新增选样方法：实现 AcquisitionStrategy.select，并加入 STRATEGIES 注册表，同时为配置校验加入对应能力检查。新增模型：实现 ModelAdapter，加入 MODELS 注册表，并明确支持的数据集组合；不在管理进程中导入 torch/mmcv。

## 数据与结果契约

manifest 每条代表一个完整 scene，scene_token 全局唯一，并有 split、annotation_status。使用真实数据时应固定官方划分与数据版本，检查标定、时间上下文及标签。场景之间长度不同，本版预算单位明确为“场景数”，不等同于帧数或标注时间。

每轮 `selection.json` 保存 selected_ids（新增）、labeled_ids（累计）、pool_ids（剩余）。已有标注在离线模拟中只对选中部分开放；真实标注任务的提交、等待、返回流程尚未实现。

输出保存 resolved_config.json、manifest_snapshot.json、provenance.json、summary.json 和 round_NNN/selection.json。状态 `planned_not_trained` 只表示计划生成，不能作为模型运行通过的证据。

## 下一阶段

1. 固定 VAD v1 仓库提交、原生配置和预训练权重，核对独立 Conda 环境。
2. 读取真实 nuScenes 场景，生成官方划分的 manifest。
3. 实现并验证 scene_token 到 VAD 原生 infos 的子集导出，保持场景时序元数据。
4. 接入独立进程训练与评测，记录运行状态、权重与指标；再实现中断恢复。
5. 加入不确定性/多样性所需的预测和特征产物，支持逐轮选样。

当前 VAD 的训练、评测、原生数据导出和特征提取接口会显式抛出 NotImplementedError，不会假装成功。未实现训练恢复、真实数据准备或跨模型公平性自动校验。

源码位于 D:/projects/APLAD，运行产物位于 D:/projects/L4_E2E/wyj/APLAD/runtime。服务器未部署；后续同步排除所有 Markdown，服务器每次编译另行授权。
