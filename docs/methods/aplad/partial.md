# APLAD 部分标注：从盲选到三臂诊断

对应研究方案 v1.0 第 3–9、11–12 节。此模块用于冷启动后的每一轮，所有场景保留自车规划 P，每个场景最多增加车辆检测 D 或静态地图 M 之一。它产生任务权限清单，独立于只返回场景 ID 的旧选样器。

## 1. 先跑一个可复现的例子

在 Windows PowerShell 中执行。只需要 Python 3.8+ 标准库。输出目录必须尚不存在；再次运行请换新目录。

```powershell
cd D:\projects\APLAD
$env:PYTHONPATH = 'src'
$run = 'D:\projects\L4_E2E\wyj\temp\partial_demo_01'
python -B -m framework.partial_cli demo $run --seed 42
Get-Content "$run\report.json" -TotalCount 12
```

演示使用两个共享参数、标量规划和两个二分类头。每项任务用 4 个带噪预测生成硬标签，每个标签从同一初态虚拟更新；另用 4 个独立噪声探针，在更新前后成对复用。它只用于核对计算流程，不能解释为 TransFuser、NAVSIM 或 VAD 实验结果。

| 输出 | 含义 |
| --- | --- |
| `rows.json` | 评分输入，无 D/M 真值 |
| `plan.json` | 冻结的候选分数、种子、配额及 `selected`。未选中仍有 P |
| `losses.json` | 每个目标在不同背景下的 P、P+D、P+M 三路独立诊断损失 |
| `report.json` | 真实更新相对 P 的变化、随机对照、同样本理想分配和相关性 |

## 2. 不重复计算响应，切换预算和策略

```powershell
python -B -m framework.partial_cli select "$run\rows.json" "$run\low.json" --det 32 --maps 32 --mode joint --seed 42
python -B -m framework.partial_cli analyze "$run\low.json" "$run\losses.json" "$run\low_report.json"
```

`--mode` 默认 joint，最大化固定配额下总分。全覆盖按 M−D 分差排序；低预算利用分差排序后地图在左、检测在右的性质，枚举切分位置，用堆求两侧最优值。只支持两项等单位成本，不把标签份数换算成人工工时。

RR、RA、AR、AA 是场景与任务两步对照。首字母 R 随机选场景、A 选两项最高分较大的场景；第二字母 R 随机分配、A 在已选场景上按分差分配。`--criterion` 可选 `score`（默认双分支）、`planning_score`、`cognitive_score`、`h`（初始不确定性）。已有其他方法选出的子集时，先在全池算分，再对子集调用 `allocation.allocate({id: (D分数, M分数)}, det, map_count, seed=42)`，避免重算排名。

## 3. 接入一轮真实数据的约定

`rows.json` 示例，真实 ID 用日志名和 token 唯一定位。同一轮整体输入，不分批排名。

```json
{
  "log_a:token_a": {
    "ade": 0.7,
    "D": {"uncertainty": 0.12, "planning": [0.01, -0.02], "cognitive": [0.04, 0.03]},
    "M": {"uncertainty": 0.05, "planning": [0.03, 0.01], "cognitive": [0.01, -0.01]}
  }
}
```

- `scoring.ade` 接收同坐标、同时间且已剔除无效点的两条 XY 轨迹。`aligned_uncertainty` 接收 [采样次数, 对齐位置数, 类别数] 的概率，用平均预测的熵减各次熵的均值。检测用存在性二分类的均值，无锚框时标记 `empty_detection=true`；地图用固定有效区域的第 90 百分位。
- `planning` 和 `cognitive` 同下标对应同一次假设更新。分别填对照减处理的规划误差和分歧值。虚拟更新省略共同规划步骤。原始响应、均值、负值比例和均方根均保留。零值排名为零，正值用平均秩除以总数。ADE 按场景排，规划均方根按所有场景任务对排，初始分歧和认知均方根分别在各任务内排。两支各用响应秩乘以 (1+当前状态秩)/2，再取平均。高分只代表敏感。
- `diagnostics.freeze` 先保存决策，再允许诊断副本揭示 D/M。`measure(plan, run_arm, repeats=32)` 调用 `run_arm(scene_id, arm, background_seed)`，返回独立诊断集 V 的平均规划损失。每次必须重置模型、优化器、增强和随机状态。示例每批目标加 31 个背景，全部用 P，仅目标按臂补标签，两任务标注比例固定 0.5。128×3 + 32×2×3 = 576 步，V 有 512 个样本。诊断真值禁止回流选样和训练。
- `losses.json` 形如 `{"log_a:token_a":[{"P":0.65,"D":0.62,"M":0.645}]}`。每个目标首组用于收益分析，其余只看严格方向翻转（平局不算翻转）。允许诊断子集，保留原决策且按子集实际配额比较。需至少一份选中标注。`selected_mean` 为选中项平均收益 P−处理，正值为改善。`gap_spearman` 看 M−D 评分差与收益差排序是否一致，常数时为 null。`magnitude_spearman` 对照 V 上绝对收益。`random_tail` 为 500 次同配额随机分配达到或超过当前收益的加一修正比例。`best_in_sample` 与 `worst_in_sample` 用同一批收益事后选取，只描述短期空间，不能作为泛化结论。

## 4. 下一步验收

目前真实模型需另行接入 NAVSIM 版 TransFuser 的对象匹配、静态地图掩码、随机前向、共享参数非原地更新、真实优化器和独立评测。先按驾驶日志隔离数据，验证隐藏标签替换不改变梯度、零步长响应为零、仅更新隔离任务头不改变规划。再冻结 128 场景分配，比较真实标签虚拟更新与未知标签假设更新。正式训练、多轮 PDMS、变成本分配尚未实现。
