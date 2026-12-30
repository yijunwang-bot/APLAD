# 快速开始：第一次使用 APLAD

## 1. 先认识当前能做的事情

当前流程是“读取实验配置 → 读取场景清单 → 随机选择场景 → 保存每轮选择”。运行演示不需要图片、GPU、PyTorch、nuScenes SDK，也不需要安装 APLAD。

| 功能 | 当前状态 |
| --- | --- |
| 配置和数据清单校验 | 可用 |
| VAD + nuScenes 场景级随机选样计划 | 可用 |
| 官方 VAD、TransFuser 源码 | 已下载并固定版本 |
| 真正训练、预测或评测模型 | 未接入 |
| 把已选场景转换成 VAD 训练标注 | 未实现 |
| TransFuser 路线级选样实验 | 未实现 |

因此，命令成功表示框架的计划逻辑通过，不能理解为模型已经训练成功。

## 2. Windows 本地使用

打开 PowerShell，逐步执行。

### 2.1 进入项目并指定 Python 查找路径

```powershell
Set-Location D:/projects/APLAD
python --version
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONDONTWRITEBYTECODE = '1'
```

管理框架声明 Python 3.8 以上；本地已用 Python 3.13.5 检查。PYTHONPATH 告诉 Python 到 src 中寻找 aplad 包；这只影响当前终端，不需要 pip install。PYTHONDONTWRITEBYTECODE 用来避免产生字节码缓存。

### 2.2 查看命令帮助

```powershell
python -m aplad --help
```

当前只有 `validate` 和 `plan` 两个子命令，没有 `train` 命令。

### 2.3 先校验，不写实验结果

```powershell
python -m aplad validate --config configs/experiments/vad_nuscenes_random_demo.json --manifest examples/nuscenes_scene_manifest.json
```

应输出：

```json
{"status": "validated", "rounds": 3, "labeled_scenes": [2, 4, 6]}
```

这意味着预算足够，计划包含三轮，累计场景数为 2、4、6。它使用虚构场景 ID，不读取真实 nuScenes。

### 2.4 生成第一份演示计划

```powershell
$runId = 'demo_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$output = "D:/projects/L4_E2E/wyj/APLAD/runtime/results/$runId"
python -m aplad plan --config configs/experiments/vad_nuscenes_random_demo.json --manifest examples/nuscenes_scene_manifest.json --output $output
```

应输出：

```json
{"status": "planned_not_trained", "rounds": 3, "labeled_scenes": [2, 4, 6]}
```

输出目录必须是新路径。上述时间戳用来减少重名；重跑时换一个目录，不删除旧实验来绕过保护。

### 2.5 查看每轮选了什么

```powershell
Get-Content "$output/round_000/selection.json"
Get-Content "$output/round_001/selection.json"
Get-Content "$output/summary.json"
```

字段解释见 [结果与常见问题](03_results_and_errors.md)。

## 3. Linux 服务器使用

先通过你已配置的 SSH 连接服务器，再在服务器终端执行。无需进入模型容器，也无需激活模型 Conda 环境。

```bash
cd /mnt/sdc/wyj/APLAD/releases/layout_20261230
python3 --version
export PYTHONPATH="$PWD/src"
export PYTHONDONTWRITEBYTECODE=1

python3 -B -m aplad validate \
  --config configs/experiments/vad_nuscenes_random_demo.json \
  --manifest examples/nuscenes_scene_manifest.json
```

服务器已用系统 Python 3.12.3 验证管理框架。生成计划的命令：

```bash
run_id="demo_$(date +%Y%m%d_%H%M%S_%N)"
python3 -B -m aplad plan \
  --config configs/experiments/vad_nuscenes_random_demo.json \
  --manifest examples/nuscenes_scene_manifest.json \
  --output "/mnt/sdc/wyj/APLAD/runtime/results/$run_id"
```

这仍是演示数据，只改变结果保存位置。示例配置引用的机器组件是 local.json，当前机器字段仅记录进配置快照，不决定执行位置；`--output` 才是本次写入位置。正式服务器实验应复制一份实验配置并将 machine 改为 `../machines/sgmw.json`，不要覆盖公共演示文件。

服务器没有 Git 元数据；provenance.json 中的 git_commit 为 null 不代表模型训练失败，它只表示无法从该目录获得 Git 提交。服务器源码版本以部署清单中的提交和文件校验值为准。plan 当前需要可找到 git 可执行程序来完成这次查询；查询不执行提交或其他 Git 写操作。

## 4. 检查框架自身

在项目根目录、设置好 PYTHONPATH 后：

```powershell
python -m unittest discover -s tests -v
```

服务器对应：

```bash
python3 -B -m unittest discover -s tests -v
```

目前有 10 项检查，包括数据隔离、随机选样可复现、预算超限、配置与源码锁一致性。这些检查不导入官方模型、不调用 GPU、不训练。

下一步读 [配置说明](02_configuration.md)，再决定是否准备真实数据清单。仅写好真实清单还不能直接训练模型。
