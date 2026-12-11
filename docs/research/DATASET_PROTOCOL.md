# EmoBank 数据与隔离协议

原始 EmoBank 10062 条；清洗后有标签候选 1860 条、固定无标签池 6000 条，合计有效文本组 7860。预算为 250、500、1000，每预算 3 seeds × 5 folds。清洗冻结文件在服务器 `01_EmoBank/data/emobank_protocol_v2_clean`，预算文件 SHA256 在 `manifests/emobank/reproducibility_manifest.json`。标签归一到 [0,1]；报告 MAE 乘 4 还原原量纲。

`src/hdtm/budget_protocol.py` 冻结每折外层留出、训练 ID 和无标签 ID，并在评价时校验 OOF ID 与外层留出完全相同。无标签池、教师预测和融合目标使用相同冻结 ID 顺序；教师融合入口会检查这一点。TEST 不参与当前模型选择。旧协议只作为历史归档，新协议为 `emobank_protocol_v2_clean`。具体清洗和去重算法以现有 `tools/` 中生成脚本与冻结文件为准；本轮未重新生成数据。
