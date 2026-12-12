# VAD 官方源码接入、部署与 GitHub 更新

## 范围与基线

- 用户要求：将官方 VAD 源码接入本地 APLAD、同步服务器，并将 VAD 和此前 TransFuser 接入一并更新 GitHub；不安装依赖、不跑训练。
- 本地项目为用户指定的独立仓库 D:/projects/APLAD，服务器 /mnt/sdc/wyj/APLAD。不涉及 L4_E2E 业务代码或 wuling_git。
- 开发前按实际内容核对服务器 2112 个非 Markdown、非运行产物文件，与本地完全一致，无需取回合并。
- 基线清单保存在 D:/projects/L4_E2E/wyj/APLAD/runtime/validation/20261212_vad_source/server_baseline.json。
- 服务器系统 Python 3.12.3、Linux x86_64；本次只使用宿主系统 Python 的标准库验证 APLAD，不进入模型 Conda 环境、不使用 GPU。

## 实现

- 功能分支 codex/vad-source；VAD 官方 main 固定为 1688c4b1c3a9e2e7873ca9700ff8058170c0e3c8。
- 本地 external/vad，服务器 external/vad；保留官方代码，稀疏检出只略去 assets 展示图片。上游同时包含 VADv2，不把它设为当前使用版本。
- APLAD 的 VAD v1 配置选择实际存在的 projects/configs/VAD/VAD_tiny_e2e.py，并记录源版本锁、服务器代码位置及 source_only 状态。
- 两份官方源码通过 Git 子模块向 GitHub 记录固定版本，避免忽略 external 后远端没有获取源码的入口。未注册的 external 内容继续忽略。
- 模型训练、评测、选样推理、原生 infos 子集导出接口仍显式不可执行；已有真实数据和 PKL 不变。
- 补充锁文件与子模块路径/仓库一致性检查，以及 VAD 接入状态检查。测试只读取配置，不导入上游模型代码。

## 同步与验证

- 服务器上传仅包含新增/变化源码与配置，排除全部 .md、.git、缓存和运行产物。Markdown 仅存在本地及本次明确授权更新的 GitHub 仓库，不传服务器。
- 上传前重新比对服务器基线；原有待更新文件备份到 /mnt/sdc/wyj/APLAD/runtime/archive/，包及暂存放 runtime/tmp/，不清理其他文件。
- 本地与服务器执行标准库单元测试和 demo validate，不安装或执行官方模型。最终结果与上传清单保存在本地 runtime/validation/20261212_vad_source 下；以实际 JSON 记录为准。
- 本次 GitHub 推送已获用户明确授权，保留原历史并包含前次未推送的 TransFuser 接入提交；不强制推送。
- 未安装依赖、未创建 Conda、未准备权重、未编译、未转换数据、未训练或推理；未修复既有数据链接。

## 补充架构参考

- 按用户补充指示只读查看本地 Evo-Sim 的目录、子模块、角色与配置组织。
- 新增 docs/architecture.md，明确 APLAD 的模型/数据/选样/运行产物分工以及未来标注交付边界；不复制 Evo-Sim 业务代码或引入依赖。
- 明确 Evo-Sim 的 NAVSIM TransFuser 路径与本次官方 CARLA 2022 版本不同，本次保持既定版本。
