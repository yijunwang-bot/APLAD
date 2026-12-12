# APLAD 文档导航

APLAD 是端到端驾驶主动学习实验框架。可以按 nuScenes 场景做随机选样、在真实训练集运行 ActiveAD 冷启动，以及从一轮预测计算增量选样排名。VAD 和 TransFuser 官方源码已固定版本。当前的模型训练、原生预测导出与评测仍待接入。

## 建议阅读顺序

第一次使用先读 [快速开始](usage/01_quickstart.md)，按步骤完成配置校验和示例计划生成；再读 [配置说明](usage/02_configuration.md) 和 [结果与常见问题](usage/03_results_and_errors.md)。

## 按类别查找

| 类别 | 文档 | 内容 |
| --- | --- | --- |
| 使用指南 | [快速开始](usage/01_quickstart.md) | 本地和服务器命令，不安装依赖也可检查框架 |
| 使用指南 | [配置说明](usage/02_configuration.md) | 组件配置、预算、随机种子、数据清单 |
| 使用指南 | [结果与常见问题](usage/03_results_and_errors.md) | 输出解释、错误处理、当前功能边界 |
| 使用指南 | [开发扩展](usage/04_extension_guide.md) | 如何增加模型、数据集与选样方法 |
| 使用指南 | [组合冷启动和逐轮更新](usage/05_combine_selection_stages.md) | 跑通两种交叉组合，替换自己的方法 |
| 主动学习方法 | [ActiveAD 冷启动](methods/activead/initial.md) | 场景清单、分组、取样及论文表 4 的实测对照 |
| 主动学习方法 | [ActiveFT 冷启动](methods/activeft/initial.md) | 将官方选择器的特征行索引映射为初始场景 |
| 主动学习方法 | [CoreSet 逐轮更新](methods/coreset/incremental.md) | 从同一轮场景特征中选出当前集合覆盖较差的场景 |
| 主动学习方法 | [VAAL 逐轮更新](methods/vaal/incremental.md) | 汇总各相机图像的判别概率并选择下一批场景 |
| 主动学习方法 | [ActiveAD 逐轮更新](methods/activead/incremental.md) | 三项分数、预测输入、验证边界 |
| 架构 | [架构约定](architecture/overview.md) | 模块分工、数据交接、环境隔离 |
| 数据集 | [nuScenes 数据说明](datasets/nuscenes.md) | 服务器数据位置、已做检查、接入前剩余工作 |
| 模型接入 | [VAD](integrations/vad.md) | 固定版本、原生配置与接入边界 |
| 模型接入 | [TransFuser](integrations/transfuser.md) | CARLA 版本与 NAVSIM 的区别、接入边界 |
| 开发记录 | [首版框架](records/2026-12-12_scaffold.md) | 首次搭建的历史记录 |
| 开发记录 | [TransFuser 接入](records/2026-12-12_transfuser_source.md) | 源码接入与首次服务器部署 |
| 开发记录 | [VAD 接入](records/2026-12-12_vad_source.md) | 固定源码、服务器核验与 GitHub 更新 |
| 开发记录 | [文档整理](records/2026-12-12_documentation.md) | 本次分类与使用指南核对 |
| 开发记录 | [ActiveAD 两阶段](records/2026-12-12_activead_stages.md) | 数据基线、实测结果、运行产物位置 |
| 开发记录 | [三种官方基线](records/2026-12-12_official_baselines.md) | 源码位置、集成边界、组合验证结果 |

## 文档目录规则

```text
docs/
├─ README.md                  文档总入口，也是仓库项目介绍
├─ usage/                     面向使用者的操作指南
├─ architecture/              架构设计与接口约定
├─ datasets/                  数据说明与检查结论
├─ methods/                   按主动学习方法和阶段组织
├─ integrations/              各模型的接入说明
└─ records/                   按日期保存的开发与验证记录
```

APLAD 自己维护的 Markdown 统一放在 docs 下，新增说明按类别归档。外部子模块 external 内的官方 Markdown 保留原样，避免修改上游源码。integrations/sources.json 是机器可读的源码版本锁，继续留在原位置；它不是文档。

文档只保存在本地和明确授权更新的 GitHub 仓库，不同步服务器。开发记录描述当时状态，当前能力以使用指南和实际代码为准。本次整理尚未推送 GitHub。

## 项目位置与源码获取

- 本地代码：D:/projects/APLAD。
- 服务器代码：/mnt/sdc/wyj/APLAD。
- 本地运行产物：D:/projects/L4_E2E/wyj/APLAD/runtime。
- 服务器运行产物：/mnt/sdc/wyj/APLAD/runtime。

从 GitHub 获取时，应在目标目录不存在时执行：

```shell
git clone --recurse-submodules https://github.com/yijunwang-bot/APLAD.git
```

已有 Git 克隆可在检出所需 APLAD 提交后用 `git submodule update --init --recursive` 补齐 external 中固定版本的模型和选样方法。服务器采用文件部署。
