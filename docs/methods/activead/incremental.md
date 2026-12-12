# ActiveAD 第二部分 · 逐轮更新

第一批选好后，论文用累计已标注的场景重新训练 VAD-Tiny，让它在剩余场景上做预测。每次根据三个分数增加 70 个场景，累计预算依次为 70、140、210。APLAD 的 `advance` 从“已有本轮预测”这一步接手，能接受任意冷启动方法交出的场景清单。[论文第 4.2、4.3、5.1 节](https://openaccess.thecvf.com/content/CVPR2026/papers/Lu_ActiveAD_Planning-Oriented_Active_Learning_for_End-to-End_Autonomous_Driving_CVPR_2026_paper.pdf)

| 分数 | 直观含义 | 计算 |
| --- | --- | --- |
| DE，位移误差 | 模型规划的路线离记录中的自车路线有多远 | 在各有效未来时刻计算两条路线的平面距离，取平均值 |
| SC，软碰撞 | 按双方的预测路线行驶，两车会有多近 | 保留检测置信度至少 0.5 的目标，每个时刻取最近距离 d，把 exp(−d) 按时间求和 |
| AU，周围目标的不确定性 | 离自车很近的目标，未来是左转还是直行，模型有多拿不准 | 对当前距离 d 不超过 3 米的目标，计算各运动模式概率的熵，再乘 exp(3−d) 并对目标求和 |

熵在概率均匀分散时更大。两种走法各占 50% 时，对应的不确定性高于模型把全部概率押在一种走法的情况。每项在当轮整个候选池中分别做最小最大归一化，即把最低值映到 0，最高值映到 1。最终按 `DE + alpha × SC + beta × AU` 从高到低选，论文默认两个权重均为 1。[论文公式 3–6](https://openaccess.thecvf.com/content/CVPR2026/papers/Lu_ActiveAD_Planning-Oriented_Active_Learning_for_End-to-End_Autonomous_Driving_CVPR_2026_paper.pdf#page=4)

### 预测文件怎么准备

一份文件对应一轮。顶层记录 `schema_version=1`、`dataset_version`、将要选择的 `round`、生成预测时模型对应的累计 `labeled_ids`、模型权重标识 `checkpoint_id`、`source_type` 和 `predictions`。`source_type` 取 `model_inference` 或 `synthetic`。覆盖上一轮剩余池的每个场景。轮次、已选集合或覆盖范围有误时，程序会报错。权重标识与来源类型由预测生产方提供，保存实验时应记录真实权重的提交或哈希以及它使用的训练集。

每个场景包含多帧。每帧的坐标用米，原点是该帧自车，所有位置在同一坐标系、同一组未来时刻下对齐。

真实模型导出时，每帧还需给出 nuScenes 的 `sample_token`。数据导出器根据 `gt_ego_fut_masks` 在清单的 `prediction_frames` 中登记每帧有效的未来步数，忽略没有有效未来步的帧。读入真实预测时会检查帧的归属、唯一性、覆盖范围和轨迹长度。本次训练集共有 27,430 个起始帧有有效未来轨迹。

| 字段 | 内容 |
| --- | --- |
| `ego_prediction` | 按实际导航指令选中的自车预测位置序列 |
| `ego_recorded` | 用已有自车位姿还原的记录位置，仅保留有效未来步 |
| `agents[].current_position` 和 `confidence` | 目标当前预测中心和检测置信度 |
| `agents[].trajectory` | 该目标的一条预测位置序列，导出时固定并记录选取模式的规则，例如取最大概率模式 |
| `agents[].mode_probabilities` | 同一目标所有预测运动模式的概率，和为 1 |

有多个有效起始帧时，本实现先算每帧三项分数，再对同一场景的有效帧等权平均。没有合格目标时对应的 SC 或 AU 取 0，某项分数在全池相同时该项归一化为 0，总分相同按场景 token 排序。这些聚合与边界处理都是本实现的约定。

**VAD 的导出边界。** VAD v1 的自车输出是逐步位移，需要按导航指令选分支后沿时间累加。周车未来位移累加后还要加上当前中心。普通检测结果中的 `scores_3d` 是检测置信度。计算 AU 还需要从预测头取 `all_traj_cls_scores`，与检测框沿相同的筛选索引对齐，并按模型的分数定义转换为模式概率。未标注池的评分只用自车行驶记录与模型预测，需避开上游用周车真值计算评估指标的分支。[固定版本 VAD 推理入口](https://github.com/hustvl/VAD/blob/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8/projects/mmdet3d_plugin/VAD/VAD.py) · [预测头](https://github.com/hustvl/VAD/blob/1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8/projects/mmdet3d_plugin/VAD/VAD_head.py)

### 已验证到哪一步

用可手算的[预测示例](../../../examples/activead/synthetic_round_001_predictions.json)执行了一次更新。五个候选场景总分依次为 07 的 3、05 的约 1.868、04 的 1、03 的 0.5、02 的 0。预算为 2 时选中 07 和 05。输出保留了各候选场景的原始分、归一化分、总分和本轮来源。

真实场景首轮清单已经生成。真实的模型驱动第 1 轮还需要用这批场景训练得到的 VAD 权重，以及对剩余 630 个场景的预测。当前模型适配器仍未接通这条导出链。论文的规划误差与碰撞率要在训练后另行评测。[两阶段运行命令](../../usage/05_combine_selection_stages.md)
