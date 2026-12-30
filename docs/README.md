# APLAD 文档导航

APLAD 是端到端驾驶主动学习实验框架。可以按 nuScenes 场景做随机选样、在真实训练集运行 ActiveAD 冷启动，以及从一轮预测计算增量选样排名。VAD 和 TransFuser 官方源码已固定版本。NAVSIM 版 TransFuser 已有独立的冷启动与留出集评测入口。

## 建议阅读顺序

第一次使用先读 [快速开始](usage/01_quickstart.md)，按步骤完成配置校验和示例计划生成；再读 [配置说明](usage/02_configuration.md) 和 [结果与常见问题](usage/03_results_and_errors.md)。

## 按类别查找

| 类别 | 文档 | 内容 |
| --- | --- | --- |
| 入门 | [项目目录与代码导览](architecture/project_map.md) | 每个目录做什么、VAAL 等对照方法、从哪里开始读代码 |
| 研究资料 | [研究动机与双分支标注方法](design/Preimagination/APLAD_研究动机与双分支标注方法.md) | 从 CausalAD 迁入的 Preimagination 研究方案、参考论文、图片与历史版本，保留原目录结构 |
| 使用指南 | [快速开始](usage/01_quickstart.md) | 本地和服务器命令，不安装依赖也可检查框架 |
| 使用指南 | [各服务器代码位置](usage/07_server_code_locations.md) | APLAD 主目录、实验脚本、上游模型、数据与权重路径 |
| 使用指南 | [配置说明](usage/02_configuration.md) | 组件配置、预算、随机种子、数据清单 |
| 使用指南 | [结果与常见问题](usage/03_results_and_errors.md) | 输出解释、错误处理、当前功能边界 |
| 使用指南 | [开发扩展](usage/04_extension_guide.md) | 如何增加模型、数据集与选样方法 |
| 使用指南 | [组合冷启动和逐轮更新](usage/05_combine_selection_stages.md) | 跑通两种交叉组合，替换自己的方法 |
| 使用指南 | [VAD-Tiny 部分标注启动与停止](usage/06_vad_partial_trainval_launch_stop.md) | 5/11 号环境、两卡排队、断点续跑、评估及安全停止 |
| 使用指南 | [APLAD 实验工作约定](usage/aplad-experiments/SKILL.md) | 文档归档、本地同步、共享 GPU 和专用 Conda 环境 |
| 主动学习方法 | [APLAD 部分标注](methods/aplad/partial.md) | 双分支盲选、固定配额、低预算与三臂诊断（合成示例） |
| 主动学习方法 | [ActiveAD 冷启动](methods/activead/initial.md) | 场景清单、分组、取样及论文表 4 的实测对照 |
| 主动学习方法 | [ActiveFT 冷启动](methods/activeft/initial.md) | 将官方选择器的特征行索引映射为初始场景 |
| 主动学习方法 | [CoreSet 逐轮更新](methods/coreset/incremental.md) | 从同一轮场景特征中选出当前集合覆盖较差的场景 |
| 主动学习方法 | [VAAL 逐轮更新](methods/vaal/incremental.md) | 汇总各相机图像的判别概率并选择下一批场景 |
| 主动学习方法 | [ActiveAD 逐轮更新](methods/activead/incremental.md) | 三项分数、预测输入、验证边界 |
| 架构 | [架构约定](architecture/overview.md) | 模块分工、数据交接、环境隔离 |
| 数据集 | [nuScenes 数据说明](datasets/nuscenes.md) | 服务器数据位置、已做检查、接入前剩余工作 |
| 模型接入 | [VAD](integrations/vad.md) | 固定版本、原生配置与接入边界 |
| 模型接入 | [TransFuser](integrations/transfuser.md) | CARLA 版本与 NAVSIM 的区别、接入边界 |
| 模型接入 | [NAVSIM TransFuser 冷启动](integrations/navsim_transfuser.md) | 真实三相机和点云、静态地图与权重重载 |
| 实验记录 | [NAVSIM TransFuser M0](records/2026-12-12_navsim_transfuser_m0.md) | 49 个训练窗口、16 个留出窗口、CPU 先导结果 |
| 实验记录 | [NAVSIM TransFuser 六组对照](records/2026-12-12_navsim_transfuser_d1_100.md) | 100 个新增窗口、权限隔离、留出复评与原始预测检查 |
| 实验记录 | [全监督与仅规划差异排查](records/2026-12-12_navsim_transfuser_training_diagnosis.md) | 验证集审计、独立 48 窗口、检测分项与训练方式对照 |
| 实验记录 | [三组部分标注 17 轮](records/2026-12-13_navsim_transfuser_partial17.md) | 随机一种、仅检测、仅语义，与全标及仅规划比较 |
| 实验记录 | [5 号 TransFuser 累计训练 17 轮](records/2026-12-12_navsim_transfuser_replay17.md) | 三组标注与损失对照，完整历史回放，9303 个独立验证样本 |
| 开发记录 | [首版框架](records/2026-12-12_scaffold.md) | 首次搭建的历史记录 |
| 开发记录 | [TransFuser 接入](records/2026-12-12_transfuser_source.md) | 源码接入与首次服务器部署 |
| 开发记录 | [VAD 接入](records/2026-12-12_vad_source.md) | 固定源码、服务器核验与 GitHub 更新 |
| 开发记录 | [文档整理](records/2026-12-12_documentation.md) | 本次分类与使用指南核对 |
| 开发记录 | [ActiveAD 两阶段](records/2026-12-12_activead_stages.md) | 数据基线、实测结果、运行产物位置 |
| 开发记录 | [三种官方基线](records/2026-12-12_official_baselines.md) | 源码位置、集成边界、组合验证结果 |
| 实验记录 | [VAD-Tiny 部分标注对照](records/2026-12-12_vad_tiny_partial_labels_mini.md) | 六组最终结果、分场景误差、逐帧碰撞及监督校验 |
| 实验记录 | [VAD-Tiny 正式集冷启动与六组对照](records/2026-12-13_vad_tiny_trainval_partial_50ep.md) | 11 号原始 trainval 重建、M0、50 轮对照与分阶段评估 |
| 阶段分析 | [VAD-Tiny 部分标注现有结果](records/2026-12-17_vad_tiny_partial_results_interim.md) | 已核验的12份评分、规划与感知退化、结论边界及后续优先级 |
| 最终分析 | [VAD-Tiny 正式集六组最终结果](records/2026-12-25_vad_partial_final_analysis.md) | 31份完整评分、350轮审计、80项配对比较及结论边界 |
| 实验总账 | [部分标注已做实验清单](records/2026-12-25_partial_label_experiment_inventory.md) | 七次正式训练、31份评估、验证测试、失败重跑、历史实验和未做项目 |
| 规划主表 | [以规划为主的评估结果](records/2026-12-25_vad_planning_primary_results.md) | 规划L2、碰撞率主表，full/plan配对差值及辅助任务代价附表 |
| 场景分析 | [六组真值交互类型分层](records/2026-12-27_vad_scenario_interaction_analysis.md) | 96留出场景、六类交互、强弱交互分组、场景配对区间及阈值敏感性 |
| 损失诊断 | [全标注与仅规划的损失和梯度](records/2026-12-27_vad_loss_gradient_diagnosis.md) | 24个梯度探针、过滤反事实及约束归零机制；只读诊断已完成 |
| 留出评估 | [新增日志隔离场景复评](records/2026-12-25_vad_new_log_disjoint_holdout.md) | 六组固定50轮权重；96场景清单已冻结，标签准备和评分待完成 |
| 冷启动复现 | [ActiveAD VAD-Tiny独立20轮](records/2026-12-25_activead_vadtiny_coldstart_reproduction.md) | 初始10%场景，独立配置已核验；待空闲授权卡短测、训练和评分 |
| 冷启动复现 | [ActiveAD VAD-Tiny原生路径前置复现](records/2026-12-29_activead_native_priority.md) | 主实验前置任务，原生loss/DDP、20轮和选样差异记录，5号2080Ti启动检查 |
| 规范核对 | [新版日程验收对照](records/2026-12-29_workbook_revision_acceptance.md) | 12月29日更新版D/M主表、可选F依赖、真实证据与未通过门槛；不改用户工作簿 |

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
