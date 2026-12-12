# 配置和数据清单怎么写

## 1. 一次实验由哪些文件组成

当前演示入口：

```text
configs/experiments/vad_nuscenes_random_demo.json
    ├─ ../models/vad.json
    ├─ ../datasets/nuscenes_demo.json
    ├─ ../strategies/random.json
    └─ ../machines/local.json
```

实验文件内这四个路径相对于实验文件所在目录解析，不是相对于终端所在目录。CLI 的 --config、--manifest、--output 则按终端当前目录解释相对路径，也可以使用绝对路径。

## 2. 实验配置字段

```json
{
  "name": "vad_nuscenes_random_demo",
  "model": "../models/vad.json",
  "dataset": "../datasets/nuscenes_demo.json",
  "strategy": "../strategies/random.json",
  "machine": "../machines/local.json",
  "seed": 42,
  "active_learning": {
    "initial_budget": 2,
    "budget_per_round": 2,
    "acquisition_rounds": 2
  },
  "training": {
    "initialization": "same_pretrained_checkpoint"
  }
}
```

| 字段 | 含义 | 当前要求 |
| --- | --- | --- |
| name | 本次实验名称 | 用来辨认配置，不自动作为结果路径 |
| model | 模型组件文件 | 当前计划逻辑只接受 vad |
| dataset | 数据组件文件 | 当前只接受 nuscenes、scene 选样单位 |
| strategy | 选样方法组件文件 | 实验计划支持 random 和只生成第 0 轮的 activead_ego_diversity |
| machine | 机器路径配置 | 记录 Python、代码、数据和运行目录，不自动执行 |
| seed | 随机种子，即控制随机过程的整数 | 同样的候选池与种子可得到相同选择 |
| initial_budget | 初始选择多少个场景 | 正整数 |
| budget_per_round | 每次后续选样增加多少个场景 | 非负整数 |
| acquisition_rounds | 初始轮之后再做几次选样 | 非负整数 |
| initialization | 未来训练的初始化规则 | 当前只接受 same_pretrained_checkpoint |

当前没有执行训练，initialization 只是已约定的实验语义，不会加载权重。

总轮数 = acquisition_rounds + 1。总预算 = initial_budget + acquisition_rounds × budget_per_round。

例如当前总预算为 2 + 2 × 2 = 6 个场景：

| 轮次 | 本轮新增 | 累计已选 |
| --- | ---: | ---: |
| round_000 | 2 | 2 |
| round_001 | 2 | 4 |
| round_002 | 2 | 6 |

每轮使用 seed + 轮次作为种子，且从剩余池中选择，不重复选择已选场景。随机采样不需要模型输出，因此可以提前生成全部轮次。总预算超过可选池时直接报错，不自动缩小预算。

## 3. 各组件负责什么

| 目录 | 主要字段与职责 |
| --- | --- |
| configs/models | 模型名、上游提交、原生配置、权重和接入状态 |
| configs/datasets | 数据集名称、版本、选样单位、原生标注位置 |
| configs/strategies | 随机采样、ActiveAD 冷启动和逐轮更新的策略文件 |
| configs/machines | 解释器、上游仓库、数据根目录、运行目录等机器路径 |

VAD 的 native_config 指向官方子模块中的 `projects/configs/VAD/VAD_tiny_e2e.py`；source_lock 指向项目根目录下的 `integrations/sources.json`。这些是元数据约定，当前 CLI 不会据此启动官方模型。

模型组件里 native_config 为上游仓库相对路径，不能按 APLAD 配置文件的目录拼接。机器组件中 model Python 为 null 表示尚未配置模型运行环境，不能据此声称环境已经就绪。

TransFuser 虽有 configs/models/transfuser.json 和已注册适配器，但当前加载器会拒绝将它与 nuScenes 演示组合运行。它需要另行实现 CARLA 路线数据适配。

## 4. manifest：给选样方法看的场景清单

manifest 是“数据目录的索引清单”，不是图片、点云或 VAD 原生 PKL。本版每条记录对应一个完整场景。

```json
{
  "schema_version": 1,
  "dataset": "nuscenes",
  "version": "synthetic-demo",
  "scenes": [
    {
      "scene_token": "example-train-scene",
      "split": "train",
      "annotation_status": "available"
    },
    {
      "scene_token": "example-val-scene",
      "split": "val",
      "annotation_status": "available"
    }
  ]
}
```

此片段只解释结构；它的训练场景数不足以执行默认预算，请用仓库自带的完整演示文件运行。

| 字段 | 要求 |
| --- | --- |
| schema_version | 当前为 1 |
| dataset | 当前为 nuscenes |
| version | 必须与数据组件中的 version 完全一致 |
| scene_token | 唯一、非空字符串；真实数据使用 nuScenes 的真实 token |
| split | train、val 或 test |
| annotation_status | available 或 unavailable |

只有 train 且 annotation_status=available 的记录进入可选池。val/test 不参与选样；available 表示离线模拟中已有答案可用，不表示模型已经读过这些标签。unavailable 不会进入当前离线模拟池；真实标注申请和等待流程还未实现。

校验器检查唯一性和字段，但不会自动证明划分符合官方列表。真实实验必须从官方场景划分生成清单，并自行核对，不能把任意场景标成 train。

## 5. 怎样从演示转向自己的实验

1. 新建实验 JSON，不覆盖公共 demo；相对组件路径继续遵守同一解析规则。
2. 为真实 nuScenes 新建数据组件，version 写为真实版本，例如 v1.0-trainval。
3. 准备对应 manifest，version 一致、token 真实、划分固定。
4. 根据训练场景数量设置预算；输出路径放在 wyj/APLAD/runtime 下。
5. 先执行 validate，再执行 plan。

真实 nuScenes 场景清单现在可用专门的导出工具生成。ActiveAD 冷启动的单轮实验配置省略 seed 和 training，后续轮次独立运行。分阶段实验的命令见[组合指南](05_combine_selection_stages.md)。从场景清单生成 VAD 原生训练子集仍待接入，详见 [nuScenes 说明](../datasets/nuscenes.md)。
