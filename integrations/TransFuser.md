# TransFuser 源码接入

使用官方 https://github.com/autonomousvision/transfuser 的 `2022` 分支，对应 PAMI 2023 版本；不是 CVPR 2021 分支，也不是 carla_garage/TransFuser++。确切提交固定在 sources.json。

本地源码为 D:/projects/APLAD/external/transfuser，主仓库忽略 external，避免把上游完整仓库混入 APLAD 提交。服务器为 /mnt/sdc/wyj/APLAD/external/transfuser，仅部署文件，不在服务器初始化或操作 Git。

2026-12-12 更新：GitHub 通过显式注册的 Git 子模块跟踪 `external/transfuser` 的固定提交；external 下未注册的内容仍被忽略。首次获取两份模型源码使用 `git clone --recurse-submodules`，已有克隆使用 `git submodule update --init --recursive`。本地略去 figures、results 展示/结果目录；模型、训练、评测和场景源码保持上游版本。

本次仅复制源码并提供 ModelAdapter 接口和模型配置，不安装依赖、不下载 CARLA/数据/权重、不执行上游 setup_carla.sh、训练脚本或编译。服务器传输排除所有 .md、.git、缓存与模型产物；LICENSE 保留。

该模型原生使用 CARLA 路线数据。当前 APLAD 的 nuScenes 场景清单不能直接用于 TransFuser；Bench2Drive 数据也不能仅凭来自 CARLA 就认定与本分支兼容。因此当前配置校验仍只允许 VAD/nuScenes 生成计划。TransFuserAdapter 在注册表中可查询 requirements，但 train/evaluate 等接口显式拒绝执行。

下一步先实现路线级数据适配和划分，核对传感器、监督字段、CARLA 版本、独立环境，再开放完整实验配置。不要把原版 TransFuser 强行配置为 nuScenes 模型。
