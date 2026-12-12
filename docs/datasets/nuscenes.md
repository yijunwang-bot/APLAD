# nuScenes 数据与 VAD 标注

## 1. 服务器上实际有什么

检查日期：2026-12-12。原始数据位置：`/mnt/sdc/datasets/nuscenes`。

| 项目 | 已确认结果 |
| --- | --- |
| 版本目录 | v1.0-trainval |
| 场景 | 850 |
| 关键帧 | 34,149 |
| 元数据表 | 13 个 JSON 可解析 |
| 传感器记录 | 2,631,083 条引用，逐项检查文件存在且非空 |
| 地图 | 四张引用地图与四区域扩展文件存在 |
| CAN bus | 7,832 个 JSON 文件；15 个 trainval 场景缺少 pose，与官方已知例外一致 |

上述是当日的文件存在性和元数据检查，不是全部传感器内容的解码或哈希校验，也不能保证此后文件未发生变化。

## 2. 现有 VAD 转换标注

只读候选位置：

```text
/mnt/sdc/data5/hurenze/zhouyinghan/E2E_MDP/VAD/data/nuscenes/
├─ vad_nuscenes_infos_temporal_train.pkl
└─ vad_nuscenes_infos_temporal_val.pkl
```

| 集合 | 帧数 | 场景数 | 检查的相机路径 |
| --- | ---: | ---: | ---: |
| train | 28,130 | 700 | 168,780 |
| val | 6,019 | 150 | 36,114 |

两份 PKL 能读取，场景均属于原始元数据，训练与验证场景无交集，检查的相机路径都存在。自车未来轨迹、导航指令、周围目标轨迹、场景/时间信息等关键字段存在。尚未重新执行官方转换器核对全部数值，也未核对源文件生成版本与目标训练配置是否完全匹配。

不要改动或覆盖其他人的候选标注。后续复用应先确认来源、版本和使用约定，再在自己的运行目录建立经过核验的副本或引用。

## 3. APLAD 的演示还没有读取这些真实文件

`examples/nuscenes_scene_manifest.json` 使用虚构的 demo 场景 ID，数据版本为 synthetic-demo。validate 和 plan 目前只读这份 JSON，不自动读取服务器原始数据或上述 PKL。

要真正接入需要完成：

1. 按官方划分导出真实场景 manifest，数据版本与组件配置一致。
2. 建立选中 scene_token 到 PKL 帧记录的映射。
3. 按完整场景导出本轮原生标注子集，保持时序、标定和位姿字段。
4. 检查对应的模型环境、权重和训练参数，再接通训练评测。

第 1 步已经由 ActiveAD 数据导出工具实现，并用官方训练划分验证过。第 2、3 步涉及原生训练子集导出，仍待接入。生成真实场景清单的命令见 [ActiveAD 冷启动](../methods/activead/initial.md)。

## 4. 避免使用失效链接

检查时 `/mnt/sdc/L4_E2E/sparsedrive/data` 和 `/mnt/sdc/datasets/nuscenes/nuscenes` 是失效链接。当前应引用实际数据根目录。此前检查没有修复这些链接；修改需另行确定使用范围。
