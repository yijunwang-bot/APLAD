# ActiveAD 第一部分 · 冷启动

目标是在 VAD 训练前决定哪些场景先进入标注预算。一个场景是一整段驾驶记录。先按白天或夜间、晴或雨分成四组，再在每组内按驾驶指令分成直行、左转、右转、超车四类。每层按“组内场景数的 γ 次方”分配名额。默认 γ 为 0.5，例如 100 个和 25 个场景的两组按 10 比 5 分名额。组内按平均速度排序并等间隔选取。[论文第 4.1 节、算法 1 与表 4](https://openaccess.thecvf.com/content/CVPR2026/papers/Lu_ActiveAD_Planning-Oriented_Active_Learning_for_End-to-End_Autonomous_Driving_CVPR_2026_paper.pdf)

### 数据如何变成场景清单

- `tools/nuscenes/export_activead_manifest.py` 读取官方 `scene.json` 和 VAD 训练索引。用 devkit 的官方训练场景名核对划分，逐场景核对帧数、时间顺序、首尾和前后帧连接。
- 环境来自场景描述中的夜间词与降雨词，未命中分别归为白天、无雨。输出清单的 `metadata` 保存确切的匹配表达式。速度按相邻关键帧的平面位移总和除以实际经过时间计算。
- VAD 每帧指令的三位依次为右、左、直行。左右指令都至少出现 4 次归超车，随后单向超过 4 次归对应转向，其余归直行。这里的“超车”是按指令组合得到的类别。[VAD 转换源码](https://github.com/hustvl/VAD/blob/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8/tools/data_converter/vad_nuscenes_converter.py)
- 名额按两层顺序用最大余数法取整，达到容量的组先分满。余数相同时按环境 DS、DR、NS、NR 和行为 L、R、O、S 的次序分。组内取等宽排名区间的中点，车速相同时按场景 token 排序。这些细节是本实现的约定。作者公开仓库只列有 README，未取得作者选中的场景 ID。[作者仓库](https://github.com/Thinklab-SJTU/ActiveAD)

### 从服务器重新导出到本地

在本机 APLAD 根目录运行下面的 PowerShell 命令。SSH 使用本机已配置的服务器别名。已有的服务器环境提供 NumPy 与 nuScenes devkit，导出器在 CPU 上读取两份已有文件。输出只包含场景级摘要。

```powershell
$out = "D:/projects/L4_E2E/wyj/APLAD/runtime/results/export_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
$exporter = Get-Content -Raw -Encoding UTF8 tools/nuscenes/export_activead_manifest.py
$json = $exporter | ssh SGMW--E2E--8A100 '/mnt/sdc/miniconda3/envs/sparsedrive/bin/python -B - --scene-table /mnt/sdc/datasets/nuscenes/v1.0-trainval/scene.json --train-infos /mnt/sdc/data5/hurenze/zhouyinghan/E2E_MDP/VAD/data/nuscenes/vad_nuscenes_infos_temporal_train.pkl'
if ($LASTEXITCODE -ne 0) { throw '导出失败，请检查 SSH 的错误信息' }
[IO.File]::WriteAllLines("$out/train_manifest.json", [string[]]$json, [Text.UTF8Encoding]::new($false))
$env:PYTHONPATH = "$PWD/src"
python -B -m aplad initialize --manifest "$out/train_manifest.json" --strategy configs/strategies/activead_ego_diversity.json --budget 70 --output "$out/round_000.json"
```

如果要保留完整配置快照，也可执行 `python -B -m aplad plan --config configs/experiments/activead_nuscenes_initial.json --manifest "$out/train_manifest.json" --output "$out/plan"`。这份实验配置只生成第 0 轮。

### 本次真实数据核验

训练清单覆盖官方 700 个场景、28,130 个关键帧。初始预算为 70 个完整场景。下表的行为顺序为直行、右转、左转、超车。天气顺序为白天晴、白天雨、夜间晴、夜间雨。

| 场景数 | 论文表 4 | 本次运行 |
| --- | --- | --- |
| 候选池按天气 | 491 / 125 / 71 / 13 | 491 / 125 / 71 / 13 |
| 候选池按行为 | 423 / 132 / 112 / 33 | 423 / 132 / 112 / 33 |
| 初始 70 个按天气 | 34 / 17 / 13 / 6 | 34 / 17 / 13 / 6 |
| 初始 70 个按行为 | 27 / 17 / 16 / 10 | 29 / 17 / 15 / 9 |

最后一行有差异。论文给出边际数量，作者的各叶子整数配额和具体场景身份仍未知。保留默认规则与这组差异供后续比较。[论文表 4](https://openaccess.thecvf.com/content/CVPR2026/papers/Lu_ActiveAD_Planning-Oriented_Active_Learning_for_End-to-End_Autonomous_Driving_CVPR_2026_paper.pdf#page=7)
