# NAVSIM TransFuser：APLAD 冷启动先导

## 范围

这是独立的 NAVSIM 训练入口 `tools/navsim/cold_start.py`，与 `external/models/transfuser` 的 CARLA 版本分开。旧的 nuScenes 计划命令不能直接调用本入口。当前支持双 ResNet-34、原始分辨率的三相机拼图与激光雷达、车辆检测、静态地图、4 秒轨迹联合训练。仅用于小规模 CPU 试验，缓存读入内存。已有 GPU 作业时不会自动排队或改用 GPU。

- 初始选样在 `src/aplad/navsim_initial.py`。先按 navtrain 允许的日志、token、有效路线、足够历史和未来帧、锚帧三相机与点云存在性过滤。按日志隔离留出集，日志内连续窗口不重叠。候选由日志名和锚帧 token 定位。
- 以自车信息分组。窗口内最低速度 ≤0.5 m/s 优先归低速或停车；否则净转角绝对值 ≥15° 归转向，其余归直行。每个非空组先分一份，剩余按组容量平方根和最大余数分配，组内取速度分位中点。这是 APLAD 的先导规则，阈值可调整。
- `tools/navsim/pool.py` 建索引，`cold_start.py prepare` 使用官方特征和目标生成器。先筛掉所有 box 渲染图层，再构造地图与模型，地图四类为背景、道路、人行道、中心线。检测由自带车辆目标生成器提供。每个训练样本购买两项辅助标注。
- `training.py` 在模型构造期间临时关闭 timm 在线预训练下载，图像和激光雷达分支均随机初始化；保持官方模型和联合损失，AdamW，梯度范数裁剪到 5。保存的是含 `model`、`metadata` 的 PyTorch 权重字典，不能直接当作七类地图的原生 Lightning 检查点或精确续训快照。下一阶段从相同结构严格载入并统一新建优化器。

## 在 SGMW 复用

源码基线为 /mnt/sdc/hmf/navsim，另从 /mnt/sdc/hmf/vla1.0/vla10 解析 nuplan，先查这两个路径的数据和版本。新建实验需要在自己的 RUN_ROOT 下建 home、tmp、cache、config、maps 文件夹，将四个城市目录和 nuplan-maps-v1.0.json 链接到 maps，锁文件只写入自己的 maps 目录。当前独立的 Python 3.10 前缀由本机 vla 运行文件复制得到，保留原 VAD 的 Python 3.7 环境；用绝对路径激活，避免两个同名环境混淆。离线克隆未能从 Conda 包缓存恢复全部包，补齐后验证的是 Python 进程和模型链路，未验证 pip 等其他脚本的前缀。

```bash
cd /mnt/sdc/wyj/APLAD
export RUN_ROOT=/mnt/sdc/wyj/temp/navsim_tf_m0_20261212
export NAVSIM_ROOT=/mnt/sdc/hmf/navsim
export NUPLAN_PARENT=/mnt/sdc/hmf/vla1.0/vla10
export APL_ENVS=/mnt/sdc/wyj/conda/navsim/envs
export CPU_THREADS=6
nice -n 10 bash tools/navsim/launch.sh evaluate --out "$RUN_ROOT/pilot" --batch 7
```

新一轮复现必须使用不存在的输出目录，勿覆盖已有实验。第一步生成候选和张量缓存，第二步训练并严格重载验证。

```bash
out="$RUN_ROOT/reproduction_01"
nice -n 10 bash tools/navsim/launch.sh prepare --out "$out" --seed 42 --logs 36 --val-logs 5 --fraction 0.1 --val-count 16
nice -n 10 bash tools/navsim/launch.sh train --out "$out" --seed 42 --batch 7 --epochs 3 --lr 0.0001
```

每次验证使用 manifest.json 中相同的留出样本。ADE 为未来 8 个等间隔轨迹点的二维位置误差平均，FDE 为第 4 秒的终点误差；不等同于 navtest PDMS。训练只在 navtrain 内部划分，不能使用留出样本作选样或更新训练。后续 D1–D3 需避开 manifest 的全部 train_logs 和 val_logs。
