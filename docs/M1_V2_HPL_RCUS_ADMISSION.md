# HPL / RCUS 三维连续回归准入审计

日期：2026-12-01
范围：只审计代码、目标函数与协议兼容性；**不移植、不删除、不启动训练**。

## 1. HPL（Heteroscedastic Pseudo-Labels）

现有实现：`src/baselines/train_hpl.py`。

| 审计项 | 结论 |
|---|---|
| 原论文任务 | 半监督回归；弱/强视图一致性 + 异方差不确定性学习（STS 等连续目标） |
| 现有输出 | 共享编码器 + 3 维回归头，输出 `(B,3)`；已按 EmoBank V/A/D 三维改造 |
| 无标签机制 | 弱视图=原文，强视图=token masking；`exp(-u)/2 * (pred_strong-pred_weak)^2`；不确定性头输入 `[err,pred]` 且 detach |
| 有标签机制 | 双层优化：内层只在回归头走一步，外层更新不确定性头；`loss_unc = MSE(fc_adapted(feat_unc), y_unc) - lambda2*mean(u)` |
| 与 V2 数据兼容 | 是。只需换成 V2 的 6000 无标签池、嵌套标签和 5 折；目标仍是三维连续值 |
| 是否需要改结构 | 不需要。现有 3 维头、masking、higher bilevel 均为官方机制 |
| 需要改的工程项 | 初始化改为 `resolve_init`；数据/输出改为 `BudgetProtocol(protocol='v2')` 与 `m1_v2_final` 命名空间；补 provenance metadata |
| 核心机制是否保留 | 可以完整保留；不得为了适配而改成普通一致性正则 |
| 准入判断 | **ADMISSIBLE_CONDITIONAL**：算法适用，完成 v2 工程移植后可进入正式对比 |

风险：`higher` 双层更新对显存/时间是额外开销；强视图 masking 的随机种子必须固定；移植时不得改变 `lambda2`、inner/outer 频率和不确定性头结构。

## 2. RCUS（Ranking-based Uncertainty / SSR-RCUS-3D）

现有实现：`src/baselines/train_rcus.py` + `src/baselines/rcus_loss.py`。

| 审计项 | 结论 |
|---|---|
| 原论文任务 | 半监督回归的排序一致性/不确定性机制 |
| 现有输出 | U1 编码器 + 3 维回归头 + 每维 scalar ranking head；`forward` 返回 `(pred, feat)` |
| 目标形式 | `L1(pred,y) + w_u*Lu + w_r*Lr`；含 labeled ranking、mixup ranking、pseudo rank、confidence mask |
| 与 V2 数据兼容 | 是。排序标签来自同一 V/A/D 连续值；无标签池与五折可直接复用 |
| 是否需要改结构 | 不需要。三维 ranking head 与现有实现一致 |
| 需要改的工程项 | 同 HPL：v2 init、BudgetProtocol、metadata、输出命名空间；固定 ranking/mixup 超参 |
| 核心机制是否保留 | 可以完整保留；不得退化为仅 L1 或仅伪标签 |
| 准入判断 | **ADMISSIBLE_CONDITIONAL**：算法适用，完成 v2 工程移植后可进入正式对比 |

## 3. 当前状态与建议

- HPL/RCUS 仍硬编码已删除的 `pretrained/roberta-base-simcse` 和 v1 提交路径；当前**不可运行**。
- 两者都不需要修改模型结构或目标函数，只需要协议适配层。
- 建议顺序：先完成 HDT-M/P-CE/H-S/RankUp 的 V2 主结果；若论文需要 HPL/RCUS，再按同一 45 单元协议移植，并保证与主模型使用同一 6000 池、同一折、同一评价。
- 在正式移植并通过 CPU/GPU 验收前，**不进入 500 匹配队列，也不进入论文主表**。
