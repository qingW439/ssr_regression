<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# EmoBank 数据与隔离协议

## 1. 来源与规模
EmoBank 官方语料：train 8062、dev 1000、test 1000 条，共 10062 条。正式协议只从 TRAIN 构造标签候选与无标签池；DEV 用于文本去重检查，TEST 只读取 ID/文本用于重叠检查，**TEST 标签从未读取**。

## 2. 清洗流程
1. Unicode NFKC；
2. 去掉 zero-width 字符；
3. 连续空白折叠为单空格；
4. casefold；
5. 以规范化文本的 SHA256 分组去重。

统计（`data/emobank_protocol_v2_clean/CLEANING_REPORT.json`）：
- 原始 train 8062 → 规范化唯一文本 7950；
- 90 个重复组；其中标签冲突组 71 个、183 行被移除；
- 与 DEV 文本重叠 13 组、与 TEST 文本重叠 7 组，均移除；
- 剩余有效文本组 **7860**。

## 3. 标签候选与无标签池
- 有标签候选池 **1860** 条；
- 固定无标签池 **6000** 条，随机种子 20261201；
- 6000 无标签 ID 与 1860 标签候选 ID、文本均不相交；
- 6000 无标签池在三个预算、三个 seed、五个 fold 中完全相同；
- 预算 250/500/1000 在每个 seed 内嵌套（250 ⊂ 500 ⊂ 1000）。

## 4. 划分与隔离
每个预算/seed 有 5 折；每折外层留出（outer holdout）只用于评价，学生训练时完全不可见。外层留出之外的训练标签再分成 4 个教师 group；教师 j 用其余 group 训练、预测本 group。这样教师与学生在每折内都不接触外层留出。
- `BudgetProtocol.validate()` 会检查：标签数/唯一性、fold manifest 与外层留出一致、4 个教师 group 不重叠且覆盖外层训练集、无标签池与标签/外层留出不相交。
- `unlabeled_ids.npy` 的顺序是冻结的；教师、融合、学生都按该顺序对齐，融合入口会显式比较 `u_ids`。

## 5. 标签尺度
原始 1–5 量表线性归一到 [0,1]；所有损失在归一化空间计算；报告 MAE 乘 4。CCC/Pearson/SRCC/R² 不受该线性缩放影响（R² 也不变）。

## 6. 文件身份
- `data/emobank_protocol_v2_clean/PROTOCOL.json`：name=`clean_v1_20261202`，budgets=[250,500,1000]，seeds=[0,1,2]，folds=5，teacher_groups=4，unlabeled_count=6000，candidate_count=1860，test_labels_read=false。
- `HASHES.json`：逐文件 SHA256；`DATASET_MANIFEST.json`：源文件/标签/无标签/seed order 的哈希。
- 源 train CSV SHA256：`126a16acc31fd53572d2cbcbecfc2b02547e5f833a029a59958d52f67c4674be`；dev：`e8c39e896b067a3afcd4ef25686eb8f7ad10bccf8c2afe98847111aa40560d9c`；test：`c86aa6be37892962e98158429e31d4bc213d1f622e3f374418e1c0b817931f97`。

## 7. 脚本与边界
数据冻结文件在 `01_EmoBank/data/emobank_protocol_v2_clean/`；实际 clean_v1 构建源码已归档在 `tools/data/build_clean_protocol.py`、`tools/data/make_train_only.py`、`tools/data/dryrun_clean_counts.py`（2026-12-12 从 `/tmp` 恢复，脚本哈希见 `tools/data/README.md`）；旧 `make_lb250.py`/`make_lb1000_protocol.py` 等属于旧协议，已移出正式分支。正式资产验证入口为 `tools/audit_clean_artifacts.py`。本轮未重新生成数据，只验证读取路径与冻结身份。旧协议仅作历史归档，正式文档只使用“旧协议/新协议（clean_v1）”命名。

当前独立构建入口为 `tools/data/prepare_emobank.py`。显式指定原始 CSV、DEV/TEST、工作区和输出目录；`--check` 仅验证输入、冻结参数及路径，正式数据目录禁止作为输出。本轮未重新生成数据。
