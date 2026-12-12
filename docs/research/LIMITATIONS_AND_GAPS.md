<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# 归档缺口与适用边界

## 1. 两个已恢复单元
`supervised_mlp_b250_s0_f0`、`rcus_uvr_b250_s0_f0` 已于 2026-12-11 在独立 staging 中用当前路径修复版本恢复重训，产物标记 `RECOVERED_BY_RETRAINING`，不是原始权重恢复。单折 MAE 分别为 0.190833/0.218359；按 seed 合并后的 3-seed 汇总为 0.174793/0.194983，与历史值完全一致（差 0.0）。历史 24 行表保留，不覆盖。

## 2. 权重缺口
- HPL-UVR 250/500 共 30 个本机 checkpoint 缺失（OOF/result 在）；
- 250 标签 H-U/P-CE/T-HS/HDT-D 共 60 个 base/readout 权重在 4090D，本机无；
- 分布教师逐折模型权重未定位（180 预测 + 45 融合完整）；
- 250 点教师权重未找到；500 点教师 60 份归档。

## 3. 复现缺口
- clean UVR 原始源码已恢复；配方、数据顺序、基础权重及现有 UVR 权重哈希吻合，但缺少当时执行命令和源码摘要，身份链为 `SOURCE_RECOVERED_PROVENANCE_PARTIAL`。当前入口仅做 CPU 检查，未重训，不能声称现有权重可逐字节重建。
- `training_cost.csv` 只有 66 个单元有 queue log 耗时；472 个只有 steps/batch/lr；教师/UVR/Readout 耗时未记录，不能填造。
- 训练代码经过路径/import 修复（wq_paths）；两个恢复单元已在独立 staging 中做端到端 GPU 验证后才纳入正式资产，其他单元未重新 GPU 验证。

## 4. 指标口径
- AAN 无独立 Base，`readout_comparison.csv` 中为 N/A；
- 两个 250 历史单元的 Base/Final 在 `historical_readout_250.csv`，不混入当前表；
- 九模型历史表的 SRV 行是从 45 个归档 OOF 重算，不是原始九模型表；原始 24 行八模型表保留在 `historical_main_24.csv`；
- 没有正式统计检验，不使用显著性表述。

## 5. 路径与历史
- 105 个旧链接已重指；1 个自指环境链接、1 个 lcrankup 断链退役；两个缺失单元链接已在恢复后重建；当前非预期失效链接 0。
- 4090D 资产未迁移；第二数据集未训练；`02_MixedEmotions/candidates/inews` 是早于本轮任务的外部候选克隆，未参与任何 EmoBank 结果。

## 6. 方法边界
HDT-M 在 250/500 最低、1000 非最低；H-U/T-HS/P-CE 在部分预算更好；AAN 采用 pairwise word2vec 而非 RoBERTa+UVR。任何“全面最优”“官方结果”“显著提升”的表述都不被当前证据支持。

## 7. 当前状态
`EMOBANK_COMPLETED_WITH_KNOWN_ARCHIVE_GAPS`；540/540，最终 Tag `wq-m1-emobank-final-20261211` 已创建。
