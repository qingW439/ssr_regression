# HDT-M 正式研究版本（research/wq-formal）

本分支是 WQ 项目第一创新点（连续伪监督多维情绪回归，HDT-M）的正式冻结版本。

## 基线
- 起点 commit：`f37f94b`（research/m1-clean-rebuild）
- 数据协议：新协议（服务器目录 `data/emobank_protocol_v2_clean`）
- UVR 初始化：`pretrained/roberta-base-uvr-clean`（英文 RoBERTa 初始化）
- 有效评价单元：586（内部 270 + 外部 256 + 统一编码器 60）

## 新增归档（原为服务器未提交文件）
- `src/matched/`：统一编码器 backbone + Mean Teacher + RankUp+RDA-UVR + SSR-RCUS-UVR
- `tools/matched_results.py`：验收门控结果读取
- `tools/render_final_tables.py`：表格渲染
- `tools/queue/`：60 单元队列脚本（实际执行版本）
- `reports/formal/`：小型正式汇总结果与验收清单

## 注意
- 大权重、原始数据、OOF parquet 不入库（见 `.gitignore`）。
- 队列脚本保留实际执行路径 `/root/autodl-tmp/rankup_project`，归档到 `tools/queue/` 时仅做位置映射。
- 本分支不改动任何模型逻辑；`src/matched/` 与服务器实际运行源码逐字节一致（见 `FORMAL_CODE_SHA256.txt`）。

## 运行
见 `FORMAL_REPRODUCTION_MANIFEST.md`。
