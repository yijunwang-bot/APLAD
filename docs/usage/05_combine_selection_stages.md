# 把冷启动和逐轮更新组合成一次实验

**冷启动**决定第一次标注哪些场景。**逐轮更新**在已有标注的基础上，再决定这一轮增加哪些场景。两步可以用不同方法。比如研究自己的更新方法时，可固定同一份 ActiveAD 冷启动结果，把同一个文件分别交给两种更新方法。

| 要替换什么 | 命令 | 已实现的策略文件（位于 `configs/strategies/`） |
| --- | --- | --- |
| 第一批样本 | `initialize` | `random.json`、`activead_ego_diversity.json`、`activeft.json` |
| 后续一轮样本 | `advance` | `random.json`、`activead_incremental.json`、`coreset.json`、`coreset_gurobi.json`、`vaal.json` |

### 三种方法怎样接在一起

下面是一组接口验证。ActiveFT 接收手写的官方格式索引，CoreSet 对手算特征执行贪心选样，VAAL 接收手写的图像判别概率。每条命令读取同一个场景清单，把上一轮输出交给下一轮。

```powershell
Set-Location D:/projects/APLAD
$env:PYTHONPATH = "$PWD/src"
$out = "D:/projects/L4_E2E/wyj/APLAD/runtime/results/baselines_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
$pool = "examples/nuscenes_scene_manifest.json"
python -B -m aplad initialize --manifest $pool --strategy configs/strategies/activeft.json --artifacts examples/activeft/synthetic_selection.json --seed 42 --budget 2 --output "$out/round_000.json"
python -B -m aplad advance --manifest $pool --strategy configs/strategies/coreset.json --artifacts examples/coreset/synthetic_embeddings.json --previous "$out/round_000.json" --budget 2 --output "$out/round_001.json"
python -B -m aplad advance --manifest $pool --strategy configs/strategies/vaal.json --artifacts examples/vaal/synthetic_scores.json --previous "$out/round_001.json" --budget 1 --output "$out/round_002.json"
```

要比较自己的逐轮更新方法和 CoreSet，让两条命令都读取同一份 `round_000.json`，分别传入各自的策略和本轮输入，保存成两个文件。比较两种冷启动时，替换第一条命令的策略；后续依赖模型的特征或分数也要针对各自选出的初始集准备。真实实验的输入格式见 [ActiveFT](../methods/activeft/initial.md)、[CoreSet](../methods/coreset/incremental.md) 和 [VAAL](../methods/vaal/incremental.md)。

### 用五个候选场景跑通交接

以下 PowerShell 命令从 APLAD 根目录运行，只需要 Python 标准库。第一步从七个虚构训练场景随机抽取两个。第二步用五个剩余场景的人工预测验证 ActiveAD 的更新规则。

```powershell
Set-Location D:/projects/APLAD
$env:PYTHONPATH = "$PWD/src"
$out = "D:/projects/L4_E2E/wyj/APLAD/runtime/results/demo_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
$pool = "examples/nuscenes_scene_manifest.json"
python -B -m aplad initialize --manifest $pool --strategy configs/strategies/random.json --budget 2 --seed 42 --output "$out/round_000.json"
python -B -m aplad advance --manifest $pool --previous "$out/round_000.json" --strategy configs/strategies/activead_incremental.json --predictions examples/activead/synthetic_round_001_predictions.json --budget 2 --output "$out/round_001.json"
```

预期初始选中 `demo-train-06` 和 `demo-train-01`，更新后新增 `demo-train-07` 和 `demo-train-05`。打开第二个 JSON，`selected_ids` 是这次新增的 2 个，`labeled_ids` 是累计 4 个，`pool_ids` 是剩余 3 个。离线实验用“已标注”表示已进入本轮预算。文件本身记录场景 ID。

### 在真实场景上反向组合

这组命令复用本机已经导出的真实训练清单。其他机器可以按[冷启动说明](../methods/activead/initial.md)生成清单。

```powershell
$pool = "D:/projects/L4_E2E/wyj/APLAD/runtime/results/activead_20261212/train_manifest.json"
$out = "D:/projects/L4_E2E/wyj/APLAD/runtime/results/compare_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
python -B -m aplad initialize --manifest $pool --strategy configs/strategies/activead_ego_diversity.json --budget 70 --output "$out/round_000.json"
python -B -m aplad advance --manifest $pool --previous "$out/round_000.json" --strategy configs/strategies/random.json --budget 70 --seed 42 --output "$out/random_round_001.json"
```

要比较另一种更新方法，继续传入同一个 `round_000.json`，给输出取另一个名字。进行真正的第 2 轮更新时才把 `--previous` 指向第 1 轮结果。ActiveAD 更新需要本轮模型在剩余池上的预测。样例中的五个预测只适用于上一节的随机初始集合。

### 以后把你自己的方法接在哪里

| 你的方法负责 | 加在哪 | 需要实现什么 |
| --- | --- | --- |
| 冷启动 | 在 `src/baselines/` 下放自己的算法，在 `src/framework/initialization.py` 的 `INITIALIZERS` 登记 | 输入合格的训练场景、预算、策略配置、种子，返回新增 ID 和本方法的统计 |
| 逐轮更新 | 在同一策略目录下放自己的算法，在 `src/framework/rounds.py` 的 `UPDATE_STRATEGIES` 登记 | 从当前剩余池里选本轮新增 ID，并返回可检查的结果，例如每个候选场景的分数 |

为新方法增加一份策略 JSON，`name` 与相应登记表里的名称一致。实验命令一次替换一份 `--strategy`。用独立实现生成第一轮时，输出 JSON 只需给出从 0 开始的 `round`、无重复的 `labeled_ids` 和 `pool_ids`。后两者必须无交集且合起来等于清单中可选的训练场景，建议同时记录 `dataset_version`。后续更新直接读取这份文件。

做论文对比时，记录每轮预算、候选池、冷启动清单、模型训练配置、权重标识与选样输出。比较两个更新方法时共享初始清单与首轮权重。两条路径选出不同场景之后，各自用自己的累计集合训练下一轮模型。真实 VAD 预测的输入约定见[逐轮更新说明](../methods/activead/incremental.md)。
