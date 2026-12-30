# VAD-Tiny 部分标注实验：启动、停止与续跑

**以下是旧实验的历史说明。** 新部署请用[新版启动入口](07_server_code_locations.md)，不要在旧运行目录替换脚本或复用历史 PID。

**最新状态：2026-12-22 用户在暂停后明确继续，已恢复。** det 卡 7/PID 39332、random 卡 6/PID 39543，从完整 25/14 轮断点续跑；2080 Ti 卡 2/PID 40597 承担 map 第 30 轮完整评估。旧队列未启动。2080 Ti 三帧短测已通过，但全场景稳定性尚待验证；训练 batch 不变。以下停止状态和其他 PID 均为历史，操作前核验最新台账。

**最新状态：2026-12-22 用户要求暂停，本次训练、CPU 评分与 2080 Ti 短测均已停止，目标进程组无剩余成员，无待启动队列。** 完整断点 det=25、random=14；正式评分 12/31。下方恢复状态、PID 和启动命令均为历史示例，必须等用户重新要求恢复并核验资源后执行。2080 Ti 只开放给评估，实际短测未完成，不能当作已验证可用。

**最新状态：2026-12-22 用户明确要求续跑。** det 在 5 号卡 1/PID 25380 从 25 轮恢复；random 在卡 6/PID 25507 从 14 轮恢复。7 号被占用未使用，旧队列未重启。batch=5、workers=8；未改用 2080 Ti。下方停止提示与旧 PID 为历史，执行启动/停止操作前必须重新核对实际进程和最新台账。

**最新状态：2026-12-17 用户再次要求停止，活动训练、评估及队列均已停止。** det 保留第 25 轮、random 保留第 14 轮完整断点；正式评分完成 12/31，整体实验未完成。未经用户明确恢复，不执行下方历史启动命令。以下较早的“正在运行/已恢复”段落均为历史，最新状态以此及实验记录为准。

**当前状态：2026-12-17 目标已恢复，核验后续跑。** det 在卡 7/PID 79711 从第 24 轮恢复，random 在卡 6/PID 81615 从第 13 轮恢复，卡 1/PID 81808 重做中断的 map 第 20 轮评估。旧队列未重启。以下旧 PID 和先后状态仅作操作历史，停止或恢复前应查最新启动台账，切勿重复启动。完整实验与最终分析未完成。

更新：2026-12-14。适用于本次正式 nuScenes trainval 六组对照，不适用于旧 mini 实验。实验事实与结果见[实验记录](../records/2026-12-13_vad_tiny_trainval_partial_50ep.md)。本地代码集中在 `tools/vad_partial/`，先本地修改再定向同步服务器，不修改第三方源码和共享环境。

## 1. 环境与目录

`runtime-hipad-env` 只是现有 Conda 环境名，实际模型为 **VAD-Tiny**，配置为 `external/vad/projects/configs/VAD/VAD_tiny_e2e.py`，不是 HiPAD 模型。两台机器使用 Python 3.8、PyTorch 1.13.0+cu117、MMCV 1.7.0、MMDetection 2.28.2、MMDetection3D 1.0.0rc6。

| 位置 | 本次运行目录 | 允许卡号 |
| --- | --- | --- |
| 11 号 | `/data3/miaomingze/vad_tiny_trainval_partial_50ep_20261213` | 1、3、5 |
| 5 号 | `/data7/miaomingze/vad_tiny_trainval_partial_50ep_20261213` | **1、6、7**，最新卡号更正；7 号被占用时只运行 1、6 |

以下命令在对应服务器的 Bash 中运行。先进入对应目录，再激活环境：

```bash
# 11 号，二选一，不要连续执行两个 cd
cd /data3/miaomingze/vad_tiny_trainval_partial_50ep_20261213
# 5 号
# cd /data7/miaomingze/vad_tiny_trainval_partial_50ep_20261213

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/miniconda3/envs/runtime-hipad-env
PY="$CONDA_PREFIX/bin/python"
"$PY" -c 'import sys, torch; print(sys.executable); print(torch.__version__)'
```

训练全部从同一 M0 第 50 轮开始，共用 70 个新增场景、2,800 帧，batch=5、workers=8、50 epoch。全部保留规划监督。`full` 额外包含检测、地图和运动预测；`det`、`map`、`motion` 分别只启用对应辅助监督；`random` 按固定场景清单随机分配一种辅助任务。

## 2. 启动前检查

```bash
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
ps -eo pid,pgid,etime,args | grep '[t]rain.py\|[e]valuate.py'
tail -n 10 logs/launches.jsonl
```

有计算进程就不能用，瞬时 0% 或剩余显存多都不代表空闲。`launch.py` 会再检查两次，按当前机器运行目录限制卡号并核对实际 GPU UUID；忙卡直接拒绝，不后台等卡、不抢卡。不要修改白名单绕过限制，不要直接运行 `train.py` 绕过设备核验。日志与目录锁不是进程存活证据，必须同时查实际 PID。

## 3. 5 号两卡训练与排队

2026-12-15 接力结果：motion 已完整训练 50 轮并退出，队列已将 random 恢复至 6 号卡，PID 48849，日志 `logs/queued_random_20261215_172743.log`，恢复步数 `10 5600`。队列 PID 72592 已完成调度并退出，不要再次重启队列或手动重复启动 random。下方等待与旧 PID 说明保留作历史操作范例，当前状态以真实进程、启动记录和状态文件为准。

2026-12-15 最新实际状态：7 号卡释放后，det 已恢复到 7 号卡（PID 72294）；map 在 1 号、motion 在 6 号，当前三组运行。队列已登记 det 启动事件，不会再在 1 号重复启动；剩余 random 等待 motion 完成后在 6 号接力。当前队列 PID 为 72592，下方 PID 16041 属历史示例，停止前必须重新查询实际 PID。

后续卡号更正：允许 1/6/7；检查时 7 号仍有其他计算进程，因此暂保持下述两卡运行和队列。7 号确实空闲后才能安排第三组，必须先协调现有队列，避免同组在两张卡重复启动。下方不使用 7 号的限制描述的是当前排队配置，不是否定最新授权。

最新要求：最多两个训练主进程。1 号卡先 map 后 det；6 号卡先 motion 后 random。det 已停到第 13 轮完整断点，random 已停到第 10 轮。已启动轻量队列 PID 16041，日志 `logs/two_card_queue.log`，状态 `checks/two_card_queue.json`。启动前核验原进程退出且前序完整 50 轮，后继卡被他人占用时继续等待，不预占卡。前序异常退出则标记失败，不自动冒险启动后继。

```bash
cat checks/two_card_queue.json
tail -n 10 logs/two_card_queue.log
ps -p 16041 -o pid,stat,pcpu,args
```

不要在队列等待或已启动同组任务时手动重复启动。以下仅为禁用队列后的手动恢复示例。

**这是启动/恢复命令示例，不要在对应组已经运行时再次执行。** 组名与卡号是两回事；组目录固定，恢复时可以换到另一张允许且空闲的卡。

```bash
# 检测组：仅在建图结束、1 号卡空闲且没有队列启动同组时使用。
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 \
  "$PY" -B launch.py train_det_resume 1 train.py --group det --batch 5 --workers 8

# 建图组：1 号卡
"$PY" -B launch.py train_map_resume 1 train.py --group map --batch 5 --workers 8

# 轨迹预测组：6 号卡
"$PY" -B launch.py train_motion_resume 6 train.py --group motion --batch 5 --workers 8
```

随机组不是取消实验，默认由队列在 motion 完成后于 6 号卡恢复；仅在禁用队列且该卡确实空闲后手动执行：

```bash
"$PY" -B launch.py train_random_resume 6 train.py --group random --batch 5 --workers 8
```

不要一次在同一张卡启动多个组，不要重新使用 0、7 号卡。M0 权重在 `runs/m0/epoch_50.pth`，SHA-256 应为 `6bcfbe36024b6c359bcc1ccf41b03be7d299006dd8c1fe8827afb3513d2a1852`。

队列重启：仅当旧队列 PID 确认不存在，且状态文件仍是本次同一前序任务时，在正确目录和 Conda 环境中执行：

```bash
nohup "$PY" -Bu two_card_queue.py >> logs/two_card_queue.log 2>&1 < /dev/null &
```

停止整个实验前，必须先停止队列，防止训练停止后有后继自动启动。核对最新队列 PID、命令与目录后，单独向队列主进程发送 TERM；它不应带走正在训练的前序任务。下面 PID 为本次初始值，执行前务必重新查验：

```bash
ps -p 16041 -o pid,stat,args
readlink /proc/16041/cwd
# 确认是本次 two_card_queue.py 后才执行
kill -TERM 16041
ps -p 16041 -o pid,stat,args
```

然后按第 5 节逐组停止实际训练/评估进程。重启队列保留状态文件，不删除状态以强行重放。队列只在服务器轮询，每分钟一次，不占 GPU；它是额外轻量 CPU 管理进程，不是第三个训练进程。

## 4. 11 号训练与评估命令

M0、全标注和仅规划的 50 轮训练已经完成，**当前不要重新启动这些训练命令**。下列训练命令仅供原任务确认退出、确有恢复需求时参考：

```bash
"$PY" -B launch.py train_full_resume 1 train.py --group full --batch 5 --workers 8
"$PY" -B launch.py train_plan_resume 5 train.py --group plan --batch 5 --workers 8
```

正式评估：M0 第 50 轮一次，六组分别评估第 5、10、20、30、50 轮，共 31 份。推理使用完整官方验证集 6,019 帧，规划有效 5,119 帧。按需替换下面的组名和轮次，已完成的推理/评分不要重复运行。

```bash
# GPU 推理；先确认所选卡空闲，且检查点和 audit_XX.json 已同步完整
"$PY" -B launch.py infer_full_50 1 evaluate.py infer --group full --epoch 50

# 等上一步进程退出且 inference.json 完整产生后，才运行 CPU 评分
"$PY" -B launch.py score_full_50 cpu evaluate.py score --group full --epoch 50
```

推理产物在 `eval/<group>/<epoch>/`：`per_frame.json`、`results_nusc.pkl`、`inference.json`。正式评分结束才有 `summary.json`。仅有推理文件不代表检测/地图评分完成。CPU 评分每次只运行一份，避免多个完整数据集评估同时挤占内存。

5 号权重复制到 11 号评估时，要同时复制对应 `audit_XX.json` 和来源信息，核对权重 SHA-256；不能借用其他组或轮次的审计。当前部分训练现场仍在 5 号，11 号副本不能当作训练实时状态。

## 5. 如何停止一个任务

适用于通过 `launch.py` 启动的训练、评估及缓存任务。启动器为每个任务新建进程会话，因此其 PGID 应等于主 PID。**不要使用全局 `pkill python`、`killall python` 或按显存 PID 批量停止。** 容器里 `nvidia-smi` 显示的宿主 PID 可能不同，优先用启动记录里的容器 PID，并核验目录和命令。

先读取本次启动记录、确认要停止的组和最新 PID：

```bash
tail -n 20 logs/launches.jsonl
ps -eo pid,pgid,etime,args | grep '[t]rain.py\|[e]valuate.py\|[i]o_cache.py'
```

下面以 `PID=82719` 为示例，**必须用刚查到的目标主 PID 替换，旧 PID 可能失效或被复用**。先进入本次正确运行目录，再执行检查：

```bash
PID=82719
ps -p "$PID" -o pid,pgid,stat,etime,args
readlink "/proc/$PID/cwd"
# 训练任务可检查其组目录下 progress.json、resume.pth，评估任务没有训练断点。
head -n 5 runs/det/progress.json
ls -lh runs/det/resume.pth
```

确认命令中的组名、进程目录和目标一致后，停止整个目标进程组，让其数据读取子进程一并退出：

```bash
PGID=$(ps -o pgid= -p "$PID" | tr -d ' ')
if [ "$PGID" = "$PID" ] && [ "$(readlink "/proc/$PID/cwd")" = "$(pwd -P)" ]; then
    kill -TERM -- "-$PGID"
else
    echo "身份或进程组不符，未停止；请重新核验"
fi
```

等待后核验，不能以命令返回成功代替退出确认：

```bash
sleep 15
ps -p "$PID" -o pid,pgid,stat,args
ps -eo pid,pgid,stat,args | awk -v g="$PGID" '$2 == g'
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
```

若仍存活，先读日志和进程状态。磁盘等待或慢退出不是重启依据；不要直接叠加第二份任务。不要因卡上后来出现他人的进程就把它一起停止。强制 KILL 不是日常命令，确有必要也必须再次核对本次进程身份，不能误杀共享任务。

## 6. 断点恢复规则

- 训练每个完整 epoch 校验通过后写 `runs/<group>/resume.pth`、`progress.json`、`audit_XX.json`，恢复包含模型、优化器和已完成步数。
- TERM 不会额外保存半轮训练；最近完整轮之后的部分更新会丢弃，下一次从完整断点重跑，不能记成额外完成轮次。
- 原主进程及其读取进程确认退出后，重新执行第 3 节对应组的命令即可自动恢复。只改变日志任务名，不改变 `--group` 和训练配置；启动器自动新建带时间的日志。
- 恢复后在日志查找 `resumed epoch` 和 `Resumed`，核对 `iter = 已完成轮数 × 560`。例如检测组从第 2 轮恢复应为 `Resumed 2 1120`。
- 不删除 `.lock` 来“解锁”，不删已有断点、协议或审计绕过校验；进程退出后系统会释放文件锁。
- 停止整个实验时，逐项检查本次 `logs/launches.jsonl` 中仍存活的训练、评估、缓存进程，按上述方法分别停止并核验。不要停止其他目录的任务。

## 7. 日志、进度和注意事项

```bash
tail -n 10 logs/launches.jsonl
tail -n 1 runs/det/timings.jsonl runs/map/timings.jsonl runs/motion/timings.jsonl
head -n 5 runs/random/progress.json
df -h .
```

`timings.jsonl` 表示正在推进的步数，`progress.json` 表示已校验完成的轮次，两者不能混淆。部分轮的时间不能据此承诺最终工期。5 号与 11 号时钟约差 4 分钟，记录要带服务器名。

所有组训练结束和 31 份同口径评分齐全、源训练审计收齐后，才可在汇总目录运行 `report.py --final`。现阶段不能将单份评分、后台进程或“已启动”称为实验完成。不同 GPU 架构及单训练种子的限制必须保留在最终分析中。
