---
name: aplad-experiments
description: 用于 APLAD 主动学习项目的本地开发、文档归档，以及 SGMW、4、5、11 号服务器的实验启动、评估、监控和收尾。涉及 VAD、NAVSIM、标注对照、环境隔离或本地到服务器同步时使用。
---

# APLAD 实验工作约定

## 文档与代码

- 本地项目根目录为 `D:/projects/APLAD`。项目自写 Markdown 统一在 `docs/` 维护一份正文，从 `docs/README.md` 查找并更新入口。实验记录放 `docs/records/`，用日期和实验主题命名；使用说明放 `docs/usage/`，算法说明按方法放 `docs/methods/`。其他类别沿用现有导航。第三方源码的文档和历史 Git 工作树按原归属保留。
- 这份技能的正文位于 `docs/usage/aplad-experiments/SKILL.md`，本机 Codex 技能目录用目录链接指向该处。运行目录保存脚本、配置快照、日志、JSON、权重和缓存。记录中引用它们的路径，避免把 Markdown 草稿留在运行目录。
- **先在本地改好，再同步服务器。** 涉及已有服务器代码时，先只读比较相关文件，把服务器上需要保留的修改合到本地。在本地修改并做适合该任务的检查，再按本次授权将所需代码和配置定向同步到 `/mnt/sdc/wyj/APLAD` 或指定实验目录，核对相对路径和文件内容。同步排除 Markdown，保护两端已有修改。需要修复服务器运行错误时，同样回到本地改源文件。临时实验使用本地 `D:/projects/L4_E2E/wyj/temp/<实验名>` 和服务器 `/mnt/sdc/wyj/temp/<实验名>`。

## 5、11 号 VAD 独立启动

- 使用 APLAD 自带的 `external/models/vad`，不从 Evo-Sim、HipAD 或旧实验目录导入模型和算子。5 号（`miaomingze_evo_5号`）代码根为 `/data7/miaomingze/APLAD_layout_20261230`；11 号（`11th_mmz_evo`）为 `/data3/miaomingze/APLAD_layout_20261230`。在对应根目录执行 `bash tools/vad_partial/launch.sh "$NODE" "$RUN_ROOT" check`，其中 NODE 为 5 或 11，RUN_ROOT 是对应机器的独立 `aplad_run_<实验名>` 目录。具体入口见 [服务器代码位置](../07_server_code_locations.md)。
- 两机使用 `/root/miniconda3/envs/runtime-hipad-env/bin/python`，环境名不代表模型。共享环境的 `easy-install.pth` 会加入 Evo-Sim 和 HipAD 算子路径，11 号还存在 `hipad_repo.pth`。不要改共享环境、删除这些文件或更改已有任务。仅设置 `PYTHONPATH` 和 `PYTHONNOUSERSITE=1` 不足以隔离。
- 启动前用同一解释器和实际启动环境检查主进程及新 Python 子进程，覆盖分布式 rank、训练、评估和监控。检查 `sys.path` 中的真实路径（包括符号链接）、`importlib.util.find_spec("evo_core")`、已加载模块的 `__file__`，以及 VAD 插件是否来自当前部署的 `external/models/vad`。核对数据和索引的真实路径。记录解释器、代码根、运行目录和检查结果。
- **未通过隔离检查时不启动新任务。** 在 APLAD 专用启动流程中隔离旧搜索路径，确保子进程重设 `PYTHONPATH` 后仍生效，再重复检查。禁止只在一次交互式 Python 中过滤路径后就认定正式启动已隔离。旧实验继续使用原有脚本，不在运行中切换。
- 5、11 号新版 `launch.sh` 已自动隔离：通过 `tools/vad_partial/isolation/sitecustomize.py` 在每个 Python 进程启动时过滤旧路径。`paths.py` 为任务子进程保留该入口。启动前检查父子进程，失败即停止。`check` 必须看到两次 `VAD_CHECK_OK` 和 `ISOLATION_OK child`、`ISOLATION_OK parent`。两机均已通过，验证了 VAD 配置及准备、训练、评估和部分标注模块导入，不代表已运行完整训练或分布式任务。

## 共享 GPU 和 Conda

- **遵守分配，不抢卡。** 有预约或调度器时按其分配使用。在共享裸机上，用 `nvidia-smi` 同看显存、利用率和计算 PID，启动前再次核实可用卡，并用 `CUDA_VISIBLE_DEVICES` 绑定。单次 0% 利用率、剩余显存或进程属于 root 都不足以判断卡已空闲。占用或归属有疑问时先等或协调。只使用本轮有实际工作且可用的卡，不预占、不干预他人进程。只有用户要求排队时才设置后台等待任务，遵守同一分配规则。
- **让人能从进程表认出实验。** 在 SGMW 宿主机用专用环境 `APL_wyj` 启动训练与评估。当前环境目录为 `/mnt/sdc/wyj/conda/envs/APL_wyj`。在启动 shell 中加载 Conda，设置 `CONDA_ENVS_PATH=/mnt/sdc/wyj/conda/envs` 并激活 `APL_wyj`，用 `"$CONDA_PREFIX/bin/python"` 的绝对路径启动工作进程。核对实际 `sys.executable`，在运行记录里保存组名、卡号、PID 和工作目录。可用 `ps -eo pid,args | grep '[A]PL_wyj/bin/python'` 结合 `nvidia-smi` 查归属。
- **把算力用于有效样本。** 用代表性训练数据短测稳定阶段的有效训练帧/秒或样本/秒，同时看 GPU 利用率、峰值显存和等数据的时间。在容量允许时试更大的每卡实际批量；若在等数据，优先排查解码、缓存和读取进程数。在正确且稳定的配置中选实际吞吐高的，给显存波动留余量。避免用占位进程、额外无关计算或单一显存百分比当作“用满”的指标。
- 改批量要保住实验含义。VAD 涉及时序注意力和逐样本标注开关，先用少量真实帧核对同一权重按单样本和多样本计算的结果、场景隔离及标签权限。六组对照用相同数据、预算、批量、更新步数和验证集。尾批按实际帧数计入，记录最终批量、读取进程数及吞吐。验证入口只支持单帧时保持其时序口径。

## 停止与实验记录

- 用户要求停跑时，按本次运行目录和 PID 核对并停止本次训练、评估、缓存准备和后台队列，确认 GPU 已释放、没有待启动任务。用户说“下次再跑”就记录断点，等新的启动指令。
- 实验记录写明数据划分、起始权重及校验值、运行环境、实际配置、已验证结果和未完成事项。中途停止时记下各组最后完成的步骤、错误和下次入口；只有在同口径验证完成后才比较各组效果。


需要定期清理临时文件
