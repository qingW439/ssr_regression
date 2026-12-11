<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# 归档缺口与适用边界

## 1. 两个误删正式单元
`supervised_mlp_b250_s0_f0`、`rcus_uvr_b250_s0_f0` 的 result/OOF/权重均未找回；4090、4090D、legacy/recovery 均无副本，旧命名 `rcus_s0_f0`/`sup6_s0_f0` 的指标与历史值不符，不能冒充。当前 250 两模型 14/15；历史 15/15 汇总保留。恢复只能 GPU 重训，且必须标记为恢复产物。

## 2. 权重缺口
- HPL-UVR 250/500 共 30 个本机 checkpoint 缺失（OOF/result 在）；
- 250 标签 H-U/P-CE/T-HS/HDT-D 共 60 个 base/readout 权重在 4090D，本机无；
- 分布教师逐折模型权重未定位（180 预测 + 45 融合完整）；
- 250 点教师权重未找到；500 点教师 60 份归档。

## 3. 复现缺口
- clean UVR 从原始 RoBERTa 重建的入口未找到；现有权重可验证、可复用，但不能声称“从零重建完全一致”。
- `training_cost.csv` 只有 66 个单元有 queue log 耗时；472 个只有 steps/batch/lr；教师/UVR/Readout 耗时未记录，不能填造。
- 训练代码经过路径/import 修复（wq_paths），未在本轮用 GPU 重新验证端到端训练；恢复两单元时应在独立目录验证后再纳入正式资产。

## 4. 指标口径
- AAN 无独立 Base，`readout_comparison.csv` 中为 N/A；
- 两个 250 历史单元的 Base/Final 在 `historical_readout_250.csv`，不混入当前表；
- 九模型历史表的 SRV 行是从 45 个归档 OOF 重算，不是原始九模型表；原始 24 行八模型表保留在 `historical_main_24.csv`；
- 没有正式统计检验，不使用显著性表述。

## 5. 路径与历史
- 105 个旧链接已重指；1 个自指环境链接、1 个 lcrankup 断链退役；2 个缺失单元链接移除并登记期望路径；当前非预期失效链接 0。
- 4090D 资产未迁移；第二数据集未训练；`02_MixedEmotions/candidates/inews` 是早于本轮任务的外部候选克隆，未参与任何 EmoBank 结果。

## 6. 方法边界
HDT-M 在 250/500 最低、1000 非最低；H-U/T-HS/P-CE 在部分预算更好；AAN 采用 pairwise word2vec 而非 RoBERTa+UVR。任何“全面最优”“官方结果”“显著提升”的表述都不被当前证据支持。

## 7. 当前状态
`EMOBANK_CPU_ARCHIVE_PASS_PENDING_2_UNIT_RECOVERY`；两个单元恢复并验收后才可标记 540/540，才可创建最终 EmoBank 完成 Tag。
