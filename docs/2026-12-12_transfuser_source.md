# APLAD 部署与 TransFuser 源码接入

- 新建服务器目录 /mnt/sdc/wyj/APLAD；部署前确认目录不存在，没有可合并的服务器 APLAD 基线。
- 本地开发位置 D:/projects/APLAD，功能分支 codex/transfuser-source；保留原 L4_E2E 业务目录。
- 官方 TransFuser 2022 源码版本固定于 integrations/sources.json，源码位于 external/transfuser（主仓库忽略），不安装为 Python 包。
- 模型注册表新增 TransFuserAdapter；新增模型配置、服务器机器配置、源版本锁及接口边界测试。
- TransFuser 属于 CARLA 数据体系，目前不与 nuScenes 清单混用；训练、评测和选样推理尚未接入，调用将显式报错。
- 本地 7 项标准库测试通过。服务器仅用系统 Python 运行管理框架的同组测试和 validate，不导入模型、不占用 GPU、不触发编译。
- 本次无依赖安装、无 Conda 创建、无训练、无 CARLA 下载、无服务器编译。
- 本地中转和核验产物：D:/projects/L4_E2E/wyj/APLAD/runtime；服务器：/mnt/sdc/wyj/APLAD/runtime。
- 传输排除所有 .md、.git 和缓存；现有服务器文档不修改不删除。部署后逐文件 SHA256 核对。
- 未自动推送本次新提交；前次 GitHub 上传不作为本次新增代码推送授权。
