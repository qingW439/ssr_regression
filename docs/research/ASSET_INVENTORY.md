<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# 正式资产位置与身份

## 1. 服务器目录
- 根：`/root/autodl-tmp/rankup_project/`
- 01_EmoBank：数据、UVR、教师、正式单元、结果、清单
- 02_MixedEmotions：第二数据集，暂停；`candidates/inews` 为早于本轮任务的外部候选克隆，未用于训练
- 03_Tourism：旅游文本资料
- 04_Shared：共享预训练/环境/仓库
- 05_History：旧协议、外部原架构、关闭路线、失败/隔离、旧工作树
- 06_Management：状态、清单、验收、incident、收尾记录

## 2. 正式范围与数量
- 历史 540：主对比 360 + 机制 135 + P-CE 45；2026-12-13 新增 30 个学生单元后，当前有效 570。
- 当前权重：935 个权重文件，覆盖 489 个单元；90 个单元有权重缺口但有 result/OOF；0 个单元完全缺失；两个恢复单元保存 base+readout。
- 180 份分布教师预测 + 45 份融合；500 标签点教师 60 份；SRV-SLSTM 45 个物理单元（历史）。
- 4090D（westb:18174）保留 250 标签 60 个消融/扩展权重，原位不动。

## 3. 数据与初始化
- 数据：`01_EmoBank/data/emobank_protocol_v2_clean/`（PROTOCOL/HASHES/DATASET_MANIFEST/labeled/folds/unlabeled_pool/unlabeled_ids）
- UVR：`01_EmoBank/pretrained/roberta-base-uvr-clean/`（`model.safetensors` SHA256 见 UVR 文档）
- 原始 RoBERTa：`01_EmoBank/pretrained/roberta-base/`

## 4. 单元路径
逻辑路径：`01_EmoBank/experiments/{main,ablation,extension}/<model>/lb<b>/seed<s>/fold<f>`，指向 `01_EmoBank/matched/formal/...`（Supervised/MT/RankUp/RCUS/SRV）或 `01_EmoBank/m1_clean_final/formal/.../students/...`（HPL/HS/HDTM/HU/THS/HDTD/PCE/外部 AAN）。所有路径以 `experiment_ledger.csv` 的 `result_path` 为准。

## 5. 权重格式
- RoBERTa 回归/直方图：`base.pth` + `readout.pth`；Mean Teacher 另有 `teacher.pth`。
- AAN：三个 `pair_01.pt`/`pair_02.pt`/`pair_12.pt`。
- P-CE：预训练编码器 `pretrain/pce_s*_f*.pth`，学生仍为 `base.pth`/`readout.pth`。
- 每单元 `result.json` + `oof_predictions.parquet`。

## 6. 仓库位置
- 结果：`reports/emobank/`
- 清单：`manifests/emobank/`（ASSET_MANIFEST 3635 行、FORMAL_EXPERIMENT_MANIFEST 570、asset_dependencies 570、reproducibility_manifest、archive_state、DELETE_MANIFEST、LINK_REPAIR_20261211、UVR_INIT_MANIFEST）
- 文档：`docs/research/`、`docs/emobank/methods/`、`docs/emobank/ablations/`
- 代码：`src/`、`tools/`
- 环境：`requirements.txt`、`env/requirements-rankup.txt`

## 7. 链接与缺口
- 2026-12-11 修复：105 个旧路径链接重指，1 个自指环境链接退役，1 个 lcrankup 历史断链退役；2 个缺失单元链接移除并登记期望路径；修复后非预期失效链接 0。
- 恢复后 0 个正式单元缺失；ASSET_MANIFEST 3635 行，恢复单元状态为 recovered_by_retraining。

## 8. 安全清理
- 8 个 smoke/failed-run 文件删除（3.73 GiB）；40 个点教师重复权重硬链接去重（18.66 GiB）；共释放约 21.8 GiB；正式资产 0 受影响。
- 727 个 review 候选未批量删除；其余候选保持原位。

## 9. 服务器 vs 仓库
服务器保存权重/数据/教师/OOF/环境；仓库保存代码、配置、文档、指标 CSV/JSON、清单和哈希。Git 不包含权重字节。
