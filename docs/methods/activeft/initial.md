# 用 ActiveFT 选择首批场景

ActiveFT 用一个向量表示一个样本。它在整批向量上优化一组代表点，再为每个代表点匹配一个不同的真实样本。APLAD 以完整驾驶场景作为样本。这个阶段输出的 `labeled_ids` 和 `pool_ids` 可直接交给下一轮的 ActiveAD、随机策略或其他已注册方法。[作者论文](https://arxiv.org/abs/2303.14382)

## 先用合成索引验证交接

在 APLAD 根目录运行以下 PowerShell 命令。输出文件需要使用新路径。

```powershell
$env:PYTHONPATH = "$PWD/src"
$run = "D:/projects/L4_E2E/wyj/APLAD/runtime/results/activeft_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -B -m aplad initialize --manifest examples/nuscenes_scene_manifest.json --strategy configs/strategies/activeft.json --budget 2 --seed 42 --artifacts examples/activeft/synthetic_selection.json --output "$run/round_000.json"
```

特征矩阵的行按场景 token 升序排列。例子有七行，索引从 0 开始，`[0, 3]` 对应 `demo-train-01` 和 `demo-train-04`。这两个索引是手工设置的。输出中的 `source_type=synthetic` 会保留这个来源。

## 在已有模型环境中生成真实选择

官方实现固定在 `external/baselines/activeft/`。适配工具对特征逐行做 L2 归一化，直接调用作者整池选择函数 `data_selection/sample_tools/ActiveFT_CIFAR.py::optimize_dist`。该函数接受任意行数、维度的场景特征矩阵。随机初始化、温度 0.07、Adam 学习率 0.001、平衡权重 1 和 300 步采用上游默认值。工具把预算直接作为整数传给该函数。[固定版本的官方源码](https://github.com/yichen928/ActiveFT/blob/0687b0090147e26eed36b29c87d3e0028156db47/data_selection/sample_tools/ActiveFT_CIFAR.py)

准备一个 JSON，保存 `schema_version=1`、与场景清单相同的 `dataset_version`、`feature_id` 和 `scene_features`。后者是以真实训练场景 token 为键的字典，每个值是一行固定维、非零、有限的数字，例如 `[0.12, -0.37, 0.08]`。每个可选训练场景必须有一行。用 `feature_id` 标记编码器、权重、相机与关键帧的聚合规则。APLAD 在这个入口消费已经聚合好的场景特征；本次没有提取真实图像特征。

下面两个命令供以后运行。第一条需要已有 PyTorch、NumPy 和 CUDA 的独立环境，会启动官方代表点优化。第二条只用 Python 标准库，把选择结果变成第 0 轮清单。将路径替换为本机输入、输出位置，并在仓库根目录设置 `PYTHONPATH` 指向 `src`。

```text
python -B tools/activeft/select_scenes.py --manifest train_manifest.json --features scene_features.json --budget 70 --seed 42 --output activeft_selection.json
python -B -m aplad initialize --manifest train_manifest.json --strategy configs/strategies/activeft.json --budget 70 --seed 42 --artifacts activeft_selection.json --output round_000.json
```

工具把输入矩阵的行顺序、特征摘要 SHA-256、随机种子、预算、上游提交和所选的零基行号一同写入产物。管理层核对数据版本、完整候选池、行顺序及索引，再返回场景 ID。训练目录与输出路径按机器放在 `wyj/APLAD/runtime/` 下。

原作者使用的默认图像特征来自 DINO 预训练的 DeiT-Small。ActiveAD 的驾驶实验采用预训练 ResNet-50，并一次选完整预算。比如先用 ActiveFT 选 70 个场景、再用另一种方法增加场景，这是一组可独立报告的组合实验。实际复现时应记录所用特征和预算。[作者说明](https://github.com/yichen928/ActiveFT) · [ActiveAD 的基线设置](https://openaccess.thecvf.com/content/CVPR2026/papers/Lu_ActiveAD_Planning-Oriented_Active_Learning_for_End-to-End_Autonomous_Driving_CVPR_2026_paper.pdf#page=5)
