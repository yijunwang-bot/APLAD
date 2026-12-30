# APLAD 独立数据准入

在 APLAD 根目录用 PowerShell 运行。只需要 Python 和已完成的审计 JSON，无需 Evo-Sim、模型环境或 GPU。输出文件必须是新路径。

```powershell
$env:PYTHONPATH = "src"
$d = "docs/records/data/2026-12-28_navsim_workbook"
python -m aplad admit-navsim --inventory "$d/pool_inventory_official_tokens.json" --sensors "$d/sensor_audit_official_tokens.json" --decode "$d/decode_audit_official_tokens.json" --policy examples/navsim_admission.json --output "$env:TEMP/aplad-admission-$([guid]::NewGuid()).json"
python -m unittest discover -s tests -p test_navsim_admission.py
```

示例只验证数量控制，不是正式划分。每个用途配置互斥的日志名和精确锚点数。固定种子在各用途内抽样，容量不足直接报错。输出包含三个输入文件的 SHA256、策略、锚点和完整时序窗口。同一用途内窗口可以重叠，跨日志共享任何帧都会拒绝。

实际验证：20 个日志的 5000 个已审计锚点中，冷启动 80、校准 20、候选 920、诊断更新和评估各 40、独立验证 80。示例按冷启动与候选合计 1000 个规划训练锚点，六种用途合计 1180 个锚点，窗口去重后 5027 帧。4 项单元测试通过，未启动训练。

此入口只检查传感器及地图包审计，不证明 D/M 可购，不分配辅助标签，不替代 N08–N10 冷启动分层。正式训练前需按目标模型重新确认输入契约和标注可用性，并将 navsim_admission.verify_inputs 接到数据集索引构建之后、采样器补齐之前。当前训练脚本尚未自动执行该检查。
