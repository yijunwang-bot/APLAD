# APLAD 各服务器代码位置

本地开发主目录：`D:/projects/APLAD`。先改本地，再按实验定向同步。

## 新版部署与启动（2026-12-30）

下表是新代码目录。原目录保留供既有实验使用，不在运行中切换脚本。新版是文件部署，不是服务器上的 Git 工作树。各机均有 `src/aplad`、`src/framework`、`src/baselines`、`tools`、`configs`、`tests` 和 `examples`。模型依赖按机器部署，不能假定所有机器都有全部上游模型。

| 服务器 | 新代码根目录 | 已验证入口 |
| --- | --- | --- |
| SGMW | `/mnt/sdc/wyj/APLAD/releases/layout_20261230` | `tools/navsim/launch.sh` 的冷启动及对照帮助、通用计划校验；五个上游子模块的源码 |
| 4 号 | `/data7/miaomingze/APLAD_layout_20261230` | `tools/navsim/launch_workbook.sh`，独立 `external/models/navsim`，版本 `0f61ed7a33afe75fec31337f6182311d00a94715`，不再从 Evo-Sim 加载 |
| 5 号 | `/data7/miaomingze/APLAD_layout_20261230` | `tools/vad_partial/launch.sh`，VAD 配置加载、原生预检和采样器审计 |
| 11 号 | `/data3/miaomingze/APLAD_layout_20261230` | `tools/vad_partial/launch.sh`，VAD 配置和部分标注接口导入 |

在各机新代码根目录运行下列对应命令。以下是检查命令，不会启动训练：

```bash
# SGMW
export RUN_ROOT=/mnt/sdc/wyj/temp/navsim_tf_m0_20261212
export NAVSIM_ROOT=/mnt/sdc/hmf/navsim NUPLAN_PARENT=/mnt/sdc/hmf/vla1.0/vla10
export APL_ENVS=/mnt/sdc/wyj/conda/navsim/envs
bash tools/navsim/launch.sh --help
bash tools/navsim/launch.sh compare --help
# 4
bash tools/navsim/launch_workbook.sh check
bash tools/navsim/launch_workbook.sh inventory --help
# 5
bash tools/vad_partial/launch.sh 5 /data7/miaomingze/aplad_run_check_20261230 check
# 11
bash tools/vad_partial/launch.sh 11 /data3/miaomingze/aplad_run_check_20261230 check
```

5、11 号的 `launch.sh` 在 Python 启动时过滤共享环境注入的 Evo-Sim 和 HipAD 路径，并在任务开始前检查父子进程。两机 `check` 均已验证 `evo_core` 不可见、VAD 插件来自本次部署、训练和评估模块能导入。未启动训练。不要绕过入口直接运行脚本，也不要修改共享环境的 .pth 文件。详见[实验启动约定](aplad-experiments/SKILL.md)。

正式运行要另建 `aplad_run_<实验名>`，放在本机 `/data7/miaomingze`（5 号）或 `/data3/miaomingze`（11 号）下。不要在上面的检查目录启动训练。VAD 入口会进入运行目录，使用绝对路径调用源码，并限制 CPU 为 0–9。准备独立的 `inputs/`、`data/nuscenes/`、`logs/`、`checks/`，按协议提供权重和索引。只读数据可链接，不要把可写输出指向旧实验。SGMW 新实验也要另设 RUN_ROOT。

- 新版权限检查：`bash tools/vad_partial/launch.sh 11 "$RUN_ROOT" preflight --request "$RUN_ROOT/request.json"`。只验证输入、M0 和断点协议，不训练。
- 旧六组训练入口：`bash tools/vad_partial/launch.sh 5 "$RUN_ROOT" job "$JOB" "$GPU" train.py --group "$GROUP" --batch "$BATCH" --workers "$WORKERS"`。仅限已有对应数据和协议的实验。启动前重新确认授权和空闲卡，不能沿用历史 PID 或卡号。
- 5 号原生复现：同一独立运行目录依次使用 `native-prepare`、`native-audit`。仅在确认资源和授权之后使用 `native-start`，确认唯一训练日志已生成后才能用 `native-watch`。归档按运行目录名隔离。旧队列脚本不作为新入口。
- 4 号验收：`launch_workbook.sh` 支持 `inventory`、`parity`、`sensors`、`decode`、`inputs`；数据准入用 `PYTHONPATH=src /root/miniconda3/envs/runtime-navsim-env/bin/python -B -m aplad admit-navsim --help`。

实测：4 号以原有审计记录生成 1000 个规划锚点；5 号只读复用已有数据，核对 2813 帧、70 个训练场景，4 个进程各 704 步，未更新参数。两台 VAD 服务器的 Linux 监控及 GPU 策略测试通过。未启动新训练，未替换旧任务。

## 历史部署

以下目录和入口是旧部署的只读核对记录，不代表与本地新版一致。

**找框架去 SGMW，找 NAVSIM 验收去 4 号，找 VAD 原生复现去 5 号，找新版部分标注去 11 号。** 服务器上的实验副本不一定有完整的 APLAD 包。

## 1. APLAD 代码与运行入口

| 服务器 / SSH 别名 | 代码目录 | 在该目录下找什么 |
| --- | --- | --- |
| SGMW / `SGMW--E2E--8A100` | `/mnt/sdc/wyj/APLAD` | 框架 `src/aplad/`、先导实验 `tools/navsim/cold_start.py`、`partial_training.py`、`training.py`，上游 `external/vad/` 和 `external/transfuser/` |
| 4 号 / `miaomingze_evo_4号` | `/data7/miaomingze/aplad_workbook_2080ti_20261228` | NAVSIM 审计与验收脚本直接在根目录：`workbook_pool_inventory.py`、`workbook_sensor_audit.py`、`workbook_decode_audit.py`、`workbook_targets.py`、`workbook_loss.py`、`workbook_gpu_probe.py`、`check_workbook_gpu_losses.py` |
| 5 号 / `miaomingze_evo_5号` | `/data7/miaomingze/vad_tiny_trainval_partial_50ep_20261213` | 六组对照 `train.py`、`evaluate.py`、`supervision.py`；原生复现 `prepare_activead_native.py`、`launch_activead_native.py`、`watch_activead_native.py`、`evaluate_activead_native.py` |
| 11 号 / `11th_mmz_evo` | `/data3/miaomingze/vad_tiny_trainval_partial_50ep_20261213` | 六组对照 `train.py`、`evaluate.py`；新版权限与断点 `partial_v2.py`、`partial_v2_start.py`、`partial_v2_runtime.py`；验收 `check_partial_v2_real.py`、`check_partial_v2_inputs.py`；旧冷启动 `activead_coldstart.py` |

本地与服务器的映射：

- 本地 `tools/navsim/workbook_*.py` 对应 4 号实验根目录下同名文件。
- 本地 `tools/vad_partial/*.py` 对应 5、11 号实验根目录下的同名脚本。两机不是同一份部署：5 号有原生复现入口，11 号有新版 `partial_v2*` 和部分 `src/aplad/strategies/`。此处记录的是服务器旧布局，不是本地重组后的路径。
- [数据准入模块](../../src/framework/datasets/navsim_admission.py) 和 [使用说明](navsim_admission.md) 属于本地新功能。SGMW 的 `src/aplad/datasets/` 未见该模块，不能直接假定服务器已支持 `admit-navsim`。

## 2. 模型、数据和运行产物

| 服务器 | 上游模型 / 环境 | 数据、权重、日志 |
| --- | --- | --- |
| SGMW | NAVSIM 先导记录使用 `/mnt/sdc/hmf/navsim`；VAD 环境 `/mnt/sdc/wyj/conda/envs/APL_wyj`，NAVSIM 独立环境根 `/mnt/sdc/wyj/conda/navsim/envs` | 先导运行目录 `/mnt/sdc/wyj/temp/navsim_tf_m0_20261212`、`navsim_tf_d1_100_20261212`、`navsim_tf_diagnose_20261212`，后两项同在 `/mnt/sdc/wyj/temp/` |
| 4 号 | NAVSIM 源码 `/data8/miaomingze/Evo-Sim/extern/navsim`；解释器 `/root/miniconda3/envs/runtime-navsim-env/bin/python` | 原始数据 `/data7/miaomingze/navsim_local_shards/shard_004/dataset`；验收日志在实验根目录的 `logs/` |
| 5、11 号 | 各自实验根目录的 `external/vad/`；解释器 `/root/miniconda3/envs/runtime-hipad-env/bin/python`，环境名不代表模型是 HiPAD | 各自根目录的 `inputs/`、`runs/`、`logs/`；旧六组 M0 为 `runs/m0/epoch_50.pth`。11 号原始 nuScenes 数据按实验记录在 `/data_NAS/datasets/nuscenes` |

5 号原生 ActiveAD 复现的运行目录是上述 VAD 根目录下的 `activead_native_attempt_20261229/`，配置为 `native_config.py`，训练输出在 `train/`，归档权重在 `/data8/miaomingze/activead_native_attempt_20261229/checkpoints`。11 号的 `activead_coldstart_20ep_20261225/` 是另一轮实验，不能混用。

4 号的 NAVSIM 上游源码仍放在旧仓库的子目录，但 APLAD 验收入口是独立脚本。SGMW 的 `external/transfuser` 是 CARLA 版本，不是 NAVSIM 版本。

## 3. 旧 Evo-Sim 代码，仅用于追溯

以下工作树已在线核对，分支均为 `partial_label`，历史实验代码位于各根目录下的 `experiments/partial_task_supervision/`。不作为新的 APLAD 启动入口。

| 服务器 | 旧工作树 | 核对时 HEAD |
| --- | --- | --- |
| 5 号 | `/data5/miaomingze/Evo-Sim-partial_label` | `91f0b3c4` |
| 6 号 / `miaomingze_evo_6号` | `/data7/miaomingze/Evo-Sim-partial_label` | `91f0b3c4` |
| 7 号 / `7th_mmz_evo` | `/data9/miaomingze/Evo-Sim-partial_label` | `7d0ffc43c` |
| 11 号 | `/data3/miaomingze/Evo-Sim-partial_label` | `768d2de2` |

7 号另有 `/data9/miaomingze/Evo-Sim/experiments/partial_task_supervision`，不要和专用工作树混淆。带 `_server4`、`_server5` 等后缀的盘是跨机挂载视图，不重复计为部署。

0 号、603、8 号、10 号本次 SSH 未连通，不能确认当前部署。0 号旧仓库历史记录为 `/home/mmz/projects/Evo-Sim`，不是已核验的 APLAD 路径。

相关记录：[4 号 NAVSIM 验收](../records/2026-12-28_workbook_2080ti_start.md) · [5 号原生复现](../records/2026-12-29_activead_native_priority.md) · [5/11 号 VAD 启停说明](06_vad_partial_trainval_launch_stop.md) · [SGMW 先导](../integrations/navsim_transfuser.md)
