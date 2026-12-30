# VAD 接入边界

外部来源：https://github.com/hustvl/VAD ，本版目标为原版 VAD v1，不默认使用 VADv2。

官方源码已固定为 `1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8`，本地 `external/models/vad`，服务器 `/mnt/sdc/wyj/APLAD/external/vad`。GitHub 通过子模块记录源码位置与版本；首次克隆使用 `git clone --recurse-submodules`，已有克隆使用 `git submodule update --init --recursive`。子模块不自动追随 main 更新，以父仓库记录的提交为准。

配置默认指向现存的 `projects/configs/VAD/VAD_tiny_e2e.py`，仅为未来接入确定入口，并非本次执行训练。官方仓库同时包含 VADv2 文件，不代表 APLAD 已切换到 VADv2。本地稀疏检出只略去展示素材 assets；服务器额外排除所有 Markdown、Git 元数据与缓存，保留 LICENSE 和实际源码。

当前状态为 source_only：源码、原生配置和依赖清单已在，但未安装 Python 包、未准备权重，也没有实现原生 infos 子集导出、训练、推理和评测。已有服务器 VAD PKL 仍是只读候选来源，未复制或修改。

不把 VAD 源码复制进管理层。模型代码路径、Python 路径和数据路径由机器配置提供，具体提交、原生配置、权重由模型配置固定。未来以参数列表启动独立进程，避免 shell 拼接和导入冲突。

训练前必须完成 scene_token 到原生 infos 的可靠映射，按完整 scene 筛选，同时保留模型所需的前后帧、时间戳、标定、位姿及元数据。仅写 scene ID 清单并不能让 VAD 自动按清单训练。

评测使用固定验证集，不使用验证或测试标签做选样。最终测试与调参分开。每轮训练预算、初始化策略、随机种子和指标定义固定；性能差异不能仅归因于选样方法。

主动学习中“不确定性”需定义为明确的模型输出与计算方法，不默认把最高置信度当作规划质量。随机基线无需采集模型产物。
