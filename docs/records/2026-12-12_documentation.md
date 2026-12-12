# 文档分类与使用指南

- 用户要求：编写项目使用说明，并为 Markdown 提供独立、按类别组织的目录。
- 本次只改本地 APLAD 文档；不涉及服务器业务源码基线，不同步服务器 Markdown。
- 功能分支：codex/docs-usage。APLAD 自维护的 Markdown 从根目录、integrations 和 docs 根部归档到 docs/usage、architecture、datasets、integrations、records。
- docs/README.md 作为统一导航和项目说明；根目录原 README 迁入此处，不保留另一个重复正文。
- 使用指南覆盖 Windows/服务器快速开始、真实 CLI 参数、配置与路径解析、预算、manifest、结果与常见错误，以及开发扩展位置。
- 修正原 README 中“服务器未部署”的旧描述；历史任务记录保留当时事实，当前能力以使用指南为准。
- external 中官方 Markdown 保持上游原样；integrations/sources.json 留在原位置，不改源版本锁和运行代码。
- 核对范围：自维护 Markdown 链接、文档分类位置、CLI help/validate/plan；生成演示产物只写入本地 wyj/APLAD/runtime/validation。
- 不安装依赖、不运行模型、不编译、不训练。本次未获新推送要求，不自动推送 GitHub；文档仅本地保存。

## 实际核对

- 13 份自维护 Markdown 全部位于 docs；外部子模块未修改。
- 18 个相对链接均可解析，未发现断链。
- 本地 --help、validate、plan 命令通过，示例累计选择场景数为 2、4、6；只生成演示计划。
- 核对报告与计划产物：D:/projects/L4_E2E/wyj/APLAD/runtime/validation/docs_usage_20261212_120559_957579/。
