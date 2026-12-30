# 用 CoreSet 逐轮增加场景

CoreSet 希望已经选中的样本尽量覆盖整个训练池。这里的“特征向量”是一串描述场景的数字。数值越接近，表示这两个场景在当前模型的特征空间中越相似。从上一轮的已选场景出发，每次加入距离现有集合最远的候选场景，直到用完本轮预算。这一步可接在 ActiveFT、ActiveAD、随机采样或你自己的冷启动之后。[原论文](https://arxiv.org/abs/1708.00489)

## 运行手算示例

在 APLAD 根目录执行。先用 ActiveFT 的合成索引生成初始清单，再把同一份清单交给 CoreSet。

```powershell
$env:PYTHONPATH = "$PWD/src"
$run = "D:/projects/L4_E2E/wyj/APLAD/runtime/results/coreset_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
$manifest = "examples/nuscenes_scene_manifest.json"
python -B -m aplad initialize --manifest $manifest --strategy configs/strategies/activeft.json --budget 2 --seed 42 --artifacts examples/activeft/synthetic_selection.json --output "$run/round_000.json"
python -B -m aplad advance --manifest $manifest --previous "$run/round_000.json" --strategy configs/strategies/coreset.json --budget 2 --artifacts examples/coreset/synthetic_embeddings.json --output "$run/round_001.json"
```

示例把每个场景放在一条数轴上。初始选择 01 和 04 的位置是 0 和 10。候选 05 位于 22，离最近的 04 有 12，是第一步选中的场景。候选 06 位于 20，原先离最近的场景有 10，加入 05 后这个距离缩短到 2。位于 5 的候选 03 此时距离最近的场景有 5，成为第二步的选择。输出的 `selected_ids` 依次为 `demo-train-05`、`demo-train-03`，`selection_trace` 可查到各自被选中时的距离。把这份输出交给任意已注册的更新方法即可继续下一轮。[示例特征文件](../../../examples/coreset/synthetic_embeddings.json)

## 为真实实验准备特征

ActiveAD 论文的 CoreSet 对照使用 VAD 轨迹规划头之前的特征。可以从本轮权重导出每帧同一层的向量，再按事先定好的规则汇总为每个场景一个向量，例如在同一场景内对关键帧求均值。汇总方式是接入驾驶场景时的实验选择，须记录特征层、取用的帧和汇总规则。本次的合成示例只验证选样和轮次交接。[ActiveAD 对照实验设置](https://openaccess.thecvf.com/content/CVPR2026/papers/Lu_ActiveAD_Planning-Oriented_Active_Learning_for_End-to-End_Autonomous_Driving_CVPR_2026_paper.pdf#page=5)

一轮一个 JSON，字段按示例组织。真实特征用 `source_type=model_inference`，`checkpoint_id` 记录生成特征的权重标识，`aggregation` 记录汇总约定。填写当前数据版本、将要运行的轮次和前一轮的累计 `labeled_ids`。`scene_embeddings` 覆盖所有可选训练场景，包含已选集合与剩余集合。用相同权重和特征层生成所有向量，所有行的维度一致，每一维都是有限数。这样才能在同一特征空间内计算候选到各已选场景的距离。进入下一轮时用该轮权重生成新文件。

## 对应的上游版本

作者源码保存在 `external/baselines/coreset/`。其 `coreset/full_solver_gurobi.py` 包含 Gurobi 整数规划实验，使用固定的样本数、预算与输入文件名。仓库中另一个 `forward_greedy_facility.py` 优化最近距离的总和。作者为单独使用 k-center 贪心的读者提供了另一份参考实现。[固定的作者仓库](https://github.com/ozansener/active_learning_coreset/tree/5b9d49197138671ccccce5fe2346a562866068cd) · [作者列出的贪心参考](https://github.com/google/active-learning/blob/master/sampling_methods/kcenter_greedy.py)

APLAD 的 `solver=kcenter_greedy` 是对论文贪心步骤的标准库实现，用欧氏距离，距离并列时选 token 字典序最小的场景。每次选中后更新剩余场景到最近中心的距离。输出保存求解器名称、距离度量和选取过程，方便在论文实验中区分贪心方案和上游整数规划实验。[APLAD 策略代码](../../../src/baselines/coreset.py)

### 已有作者 Gurobi 求解结果时

可把同一条 `advance` 命令的策略换成 `configs/strategies/coreset_gurobi.json`，再把 `--artifacts` 指向本轮的求解结果 JSON。保留示例中的六个共有字段，真实求解产物写 `source_type=solver_output`。另外给出 `aggregation`、`upstream_commit`、`row_scene_tokens` 和 `solution_text`。行号从零开始，`row_scene_tokens` 必须保留求解器输入矩阵的实际顺序。`solution_text` 可以是完整的 .sol 文件文本，其中每个输入行应有一个对应的 `y_i` 中心指示变量。APLAD 提取累计中心，检查旧中心是否全部保留，再输出新增加的场景。该入口只消费已求好的结果。[作者输出解析脚本](https://github.com/ozansener/active_learning_coreset/blob/5b9d49197138671ccccce5fe2346a562866068cd/coreset/gurobi_solution_parser.py)
