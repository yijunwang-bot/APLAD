# ActiveFT、CoreSet 和 VAAL 接入记录

从本地 APLAD 主分支 `536c612` 建立 `codex/composable-official-baselines`，按下面的顺序接入并分别提交。作者源码以 Git 子模块放在 `external/`，完整提交号、URL 和入口记在 [源码锁](../../integrations/sources.json)。APLAD 策略在 `src/aplad/strategies/`，配置在 `configs/strategies/`。

| 阶段 | 源码与运行入口 | 合成样例核对 |
| --- | --- | --- |
| ActiveFT 冷启动 | `external/activeft`，独立工具可调用固定版本的官方 `optimize_dist`。管理层校验特征行与场景对应关系 | 7 个可选场景，输入人工索引 0、3，得到 01、04 |
| CoreSet 更新 | `external/coreset`，APLAD 实现贪心 k-center，同时支持上游 Gurobi 的 .sol 结果导入 | 以 01、04 为初始中心，贪心依次选 05、03，到最近中心的距离为 12、5 |
| VAAL 更新 | `external/vaal`，独立工具可加载同轮 VAE 与判别器权重。管理层按场景汇总图像概率 | 在剩余 02、06、07 中选 06，概率从低到高为 0.20、0.40、0.50 |

本机用 `D:/Anaconda3/python.exe`（Python 3.13.5）运行管理命令，57 项单元测试通过。合成数据验证了三步的串联、索引方向、去重、轮次和候选池一致性。ActiveFT 官方优化与 VAAL 真实权重推理仍需对应的模型环境和真实数据，模型训练、求解器运行和 nuScenes 性能比较均留待实验阶段。

准备前只读核对了服务器 `/mnt/sdc/wyj/APLAD`。部署的源码锁与原有两项子模块配置仍对应上一版，服务器的管理入口对应 `4f77b31`。本地继续保留后续 ActiveAD 提交。本次新增代码、分类文档和独立提交在本机交付，服务器部署及 GitHub 更新未执行。

三轮 CLI 结果保存在 `D:/projects/L4_E2E/wyj/APLAD/runtime/validation/baseline_strategies_20261212/`。运行顺序和把某一步换成自定义方法的示例见[组合使用指南](../usage/05_combine_selection_stages.md)。
