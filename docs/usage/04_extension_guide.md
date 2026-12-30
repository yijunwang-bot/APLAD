# 后续怎样增加模型、数据集和主动学习方法

这份说明用于定位开发入口，不表示下面所有能力已经实现。增加功能时先在本地开发、核对服务器相关基线，再按授权同步；模型环境安装、服务器编译和训练应另行明确范围。

## 1. 增加选样方法

要单独替换冷启动或逐轮更新，先读[两阶段组合指南](05_combine_selection_stages.md)。以下接口仍用于原有随机实验计划。

目前接口位于 `src/framework/strategies/base.py`：

```python
select(pool_ids, labeled_ids, budget, seed, artifacts=None)
```

输入分别为候选清单、已选清单、本轮预算、种子、可选的模型产物。返回不重复的新增 ID。

开发步骤：实现新类 → 加入 `src/framework/runner.py` 的 `STRATEGIES` 注册表 → 新建方法 JSON → 更新 config.py 的支持检查 → 检查预算、去重和可复现性。

不确定性或多样性方法需要先定义 artifacts 的格式及其来源。runner.make_plan 当前提前生成全部随机轮次，没有逐轮调用模型；因此不能只新增一个评分函数就声称模型驱动的主动学习闭环已经接通。

## 2. 增加模型

接口位于 `src/framework/models/base.py`，包括：

- requirements：说明环境、数据和能力要求。
- export_training_subset：将已选 ID 转成模型能读取的原生标注子集。
- train：启动该模型独立环境中的训练。
- evaluate：在固定数据上评测。
- acquire_artifacts：提取选样需要的预测、特征或不确定性信息。

开发时放在 models 下，注册到 MODELS；同时增加配置、固定官方源码版本、明确数据兼容性，再修改配置校验。当前 VAD 和 TransFuser 只完成源码与接口边界，后四个方法都尚未实现。

管理层不导入所有模型的 torch/mmcv 等依赖。后续通过明确的解释器和参数列表启动独立进程，文件产物作为交接，避免模型版本互相冲突。

## 3. 增加数据集

当前数据读取和可选池逻辑位于 datasets/nuscenes.py，runner.py 也直接引用它。新增数据集时需补充数据适配分发，不能仅在 JSON 中换一个名字。

先确定选样单位是场景、连续片段还是路线；再明确数据 ID、划分、标注可用性、预算单位、坐标和时间信息。最后实现到模型原生格式的导出。

TransFuser 官方 2022 实现依赖 CARLA 路线数据，与 nuScenes 场景不同；NAVSIM TransFuser 也应作为单独后端版本登记。

## 4. 源码与文档位置

| 内容 | 位置 |
| --- | --- |
| 官方模型 | external 下的固定版本子模块，默认不直接修改 |
| 适配实现 | src/framework/models |
| 配置 | configs，按 model/dataset/strategy/machine/experiment 分开 |
| 源版本锁 | integrations/sources.json |
| 新增使用说明 | docs/usage |
| 模型说明 | docs/integrations |
| 数据说明 | docs/datasets |
| 开发记录 | docs/records |

修改源码锁时同时核对子模块提交；不要只修改 JSON 就声称源码已经切到新版本。提交源码和本地文档时不加入数据、权重和运行产物；服务器部署排除 Markdown 与 Git 元数据。
