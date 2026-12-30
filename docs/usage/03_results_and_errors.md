# 输出怎么看、报错怎么处理

## 1. 一次 plan 会产生什么

```text
某次输出目录/
├─ resolved_config.json
├─ manifest_snapshot.json
├─ provenance.json
├─ summary.json
├─ round_000/selection.json
├─ round_001/selection.json
└─ round_002/selection.json
```

| 文件 | 内容 |
| --- | --- |
| resolved_config.json | 已展开组件的完整配置，记录这次实际使用的参数 |
| manifest_snapshot.json | 本次输入的数据清单快照 |
| provenance.json | 框架版本、Python 版本、可查询到的 Git 提交、清单哈希和模型接入要求 |
| summary.json | 状态及总轮数 |
| round_NNN/selection.json | 本轮新增、累计已选和剩余候选清单 |

哈希可以理解成内容指纹，用于发现数据清单内容变化，不代表逐张图片已验证。

## 2. selection.json 字段

```json
{
  "round": 0,
  "seed": 42,
  "selected_ids": ["demo-train-06", "demo-train-01"],
  "labeled_ids": ["demo-train-01", "demo-train-06"],
  "pool_ids": ["demo-train-02", "demo-train-03", "demo-train-04", "demo-train-05", "demo-train-07"],
  "status": "planned_not_trained"
}
```

这只是字段示意，具体 ID 以实际运行产物为准。

- selected_ids：本轮新选中哪些场景，保留采样返回顺序。
- labeled_ids：截至本轮累计选中的场景，按 ID 排序；这里模拟已获得标注，不会真的提交标注任务。
- pool_ids：剩余可选训练场景，不包含验证和测试场景。
- seed：本轮使用的随机种子。
- planned_not_trained：只有计划，没有模型训练。

不要把 labeled_ids 当作 VAD 可直接读取的训练文件。还需要把这些场景映射到官方 infos 中对应的帧，导出原生标注子集。

## 3. 常见报错

| 现象 | 原因与处理 |
| --- | --- |
| No module named aplad | 当前终端未设置 PYTHONPATH。先进入项目根目录，再按快速开始设置 |
| --config 或 --manifest 文件不存在 | 检查拼写和当前目录；不确定时使用绝对路径 |
| Manifest version differs from configured dataset version | manifest 与数据组件的 version 不一致 |
| Total scene budget exceeds eligible training pool | 总预算超过 train 且有标注的场景数量；检查预算和清单 |
| scene_token must be a unique nonempty string | token 重复、为空或类型不正确 |
| Expected nuScenes manifest schema_version=1 | 清单类型、dataset 或格式版本不正确 |
| Only the VAD / nuScenes combination ... | 当前只开放 VAD/nuScenes 计划；不能只改模型名称就运行其他模型 |
| 输出目录已存在 / File exists / WinError 183 | plan 禁止覆盖已有实验，换一个新输出路径 |
| NotImplementedError | 调用了尚未接通的模型接口，不是需要反复重装依赖 |
| external/models/vad 或 external/models/transfuser 为空 | Git 克隆未初始化子模块；本地 Git 克隆运行 submodule update。服务器由文件同步补齐 |

当前写结果流程不是完整事务：若运行中断，可能留下部分文件。不要将部分输出当成完成实验；检查 summary 和命令退出状态，使用新的结果目录重跑。自动断点恢复尚未实现。

## 4. 三种状态不能混淆

| 状态 | 能证明什么 |
| --- | --- |
| validated | 当前配置和清单能生成有效计划 |
| planned_not_trained | 计划已写出，包含各轮选择 |
| source_only | 官方源码已接入，但模型运行能力尚未接通 |

这几个状态均不能证明真实模型能训练、精度正确或车辆能安全行驶。

## 5. 运行产物保存规则

本地写入 `D:/projects/L4_E2E/wyj/APLAD/runtime/`，服务器写入 `/mnt/sdc/wyj/APLAD/runtime/`；根据用途分 results、validation、tmp、archive。不要把实验输出、权重或数据加入源码 Git 提交。
