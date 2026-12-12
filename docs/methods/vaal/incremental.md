# 用 VAAL 选择下一轮场景

VAAL 用两个小网络估计一张图片和当前已标注数据有多相似。第一个网络叫变分自编码器（VAE），它把图片压缩为一组数字。第二个网络叫判别器，它接收这组数字的均值向量 `mu`，输出一个介于 0 和 1 之间的分数 `p_labeled`。训练判别器时，已标注样本的目标是 1，未标注样本的目标是 0。选样时优先考虑分数**低**的样本。作者的实现对图片选样。[论文](https://openaccess.thecvf.com/content_ICCV_2019/papers/Sinha_Variational_Adversarial_Active_Learning_ICCV_2019_paper.pdf) · [判别器训练](https://github.com/sinhasam/vaal/blob/67263f32665990a9408430a86df5b6ecd96a812d/solver.py#L120-L131) · [作者选样代码](https://github.com/sinhasam/vaal/blob/67263f32665990a9408430a86df5b6ecd96a812d/sampler.py#L17-L30)

在 APLAD 中，一次送去标注的是一个完整场景。我们约定先对**同一关键帧的各相机分数**取算术平均，再对**同一场景内各关键帧**取算术平均。按场景均分从小到大排序，同分按场景 token 字典序排列。这个聚合规则是 APLAD 对多相机场景的适配。[策略实现](../../../src/aplad/strategies/vaal.py)

## 从手算结果跑通一轮

在 APLAD 根目录执行以下 PowerShell 命令。示例第一步用 ActiveFT 选择 01、04，第二步用 CoreSet 新增 05、03，第三步用 VAAL 从 02、06、07 里选 1 个。三步都使用仓库内的合成输入，仅需 Python 标准库。

```powershell
$env:PYTHONPATH = "$PWD/src"
$run = "D:/projects/L4_E2E/wyj/APLAD/runtime/results/vaal_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
$manifest = "examples/nuscenes_scene_manifest.json"
python -B -m aplad initialize --manifest $manifest --strategy configs/strategies/activeft.json --budget 2 --seed 42 --artifacts examples/activeft/synthetic_selection.json --output "$run/round_000.json"
python -B -m aplad advance --manifest $manifest --previous "$run/round_000.json" --strategy configs/strategies/coreset.json --budget 2 --artifacts examples/coreset/synthetic_embeddings.json --output "$run/round_001.json"
python -B -m aplad advance --manifest $manifest --previous "$run/round_001.json" --strategy configs/strategies/vaal.json --budget 1 --artifacts examples/vaal/synthetic_scores.json --output "$run/round_002.json"
```

06 的第一帧有三路相机得 0，三路得 0.2，帧均分是 0.1。第二帧六路相机都得 0.3，所以场景均分是 (0.1 + 0.3) / 2 = **0.2**。07 是 0.4，02 是 0.5，结果 `selected_ids` 应为 `["demo-train-06"]`。输出的 `ranking` 可查看全部候选场景的均分、帧数和取帧范围。[手算输入](../../../examples/vaal/synthetic_scores.json)

## 接入真实实验

1. 准备与**本轮已标注集合**匹配的一对 VAAL 权重。两份文件分别是官方结构的 VAE 和判别器各自的纯 PyTorch `state_dict`。它们应在该轮已标注和未标注图像上训练。VAD 规划权重用于另一套网络。每轮更新已标注集合后，需要与新划分对应的 VAAL 权重及其训练记录。[作者训练入口](https://github.com/sinhasam/vaal/blob/67263f32665990a9408430a86df5b6ecd96a812d/main.py#L82-L103)
2. 准备训练元数据 JSON。填写 `schema_version=1`、`dataset_version`、`round`（将要选的轮号）、`labeled_ids`（训练这对权重时的累计已标注场景）、`checkpoint_id`（这对权重的标识）、`latent_dim`、`vae_sha256`、`discriminator_sha256`、`views` 和 `preprocessing`。摘要是原始权重文件的 64 位小写十六进制 SHA-256。将训练时使用的相机名及顺序填进 `views`，并在策略配置中使用同一列表。[默认六相机配置](../../../configs/strategies/vaal.json)
3. 确认权重所用的输入协议。当前工具支持 RGB、双线性缩放到 32×32、像素除以 255、逐通道减均值并除以标准差。例如 `{"resize":[32,32],"interpolation":"bilinear","mean":[0.5,0.5,0.5],"std":[0.5,0.5,0.5]}`。请填写对应训练实验的均值和标准差。评分阶段固定变换。官方网络编码层的尺寸与这里的 32×32 输入相配。[网络定义](https://github.com/sinhasam/vaal/blob/67263f32665990a9408430a86df5b6ecd96a812d/model.py#L14-L36)
4. 准备独立的图像索引 JSON。顶层为 `views` 和 `images`。`images` 按“剩余场景 token → 关键帧 sample_token → 相机名 → 文件路径”组织。相对路径以索引文件所在目录为基准。新版清单使用 `sample_tokens` 覆盖全部关键帧，包括场景末帧；对应排名中 `frame_scope=all_manifest_sample_tokens`。兼容旧清单时，按 `prediction_frames` 的键核对，结果记录为 `legacy_prediction_frames`。旧清单通常缺少零个有效未来步的最后一帧，比较两种方法时请核对它们实际使用的帧范围。
5. 在已有 PyTorch 和 Pillow 的模型环境中生成分数。把以下本地路径变量替换为真实输入。缺少训练元数据或权重时，可以继续使用上面的手算示例验证选号。

```powershell
python -B tools/vaal/score_scenes.py --manifest $manifest --previous "$run/round_001.json" --images $imageIndex --checkpoint-meta $trainingMeta --vae-weights $vaeWeights --discriminator-weights $discriminatorWeights --device cpu --output "$run/vaal_real_scores.json"
python -B -m aplad advance --manifest $manifest --previous "$run/round_001.json" --strategy configs/strategies/vaal.json --budget 1 --artifacts "$run/vaal_real_scores.json" --output "$run/round_002_real.json"
```

真实命令中的 `$manifest`、上一轮文件和 `$run` 都应指向同一个真实实验。桥接工具校验固定版本的官方 `model.py`，校验权重摘要，按 `weights_only=True` 加载到相应网络，再以 `eval()` 和 `torch.no_grad()` 读取潜变量均值及判别器分数。输出记录 `source_type=model_inference`，并把两份权重的 SHA-256 附在 `checkpoint_id` 后。管理层只读取生成的分数 JSON，可以在日常 Python 环境执行。[评分桥接工具](../../../tools/vaal/score_scenes.py)

当前已用手算分数验证选样方向、帧与相机覆盖，并用模拟预测回调验证图像与分数的对应关系。真实模型分数和规划性能需要准备本轮权重后分别验证。
