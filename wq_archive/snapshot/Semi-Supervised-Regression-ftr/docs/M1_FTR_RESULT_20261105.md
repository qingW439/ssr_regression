# FTR（Frozen Two-stage Residual）seed0/fold0 pilot：NO-GO（2026-11-06）

## 0. 结论

**FTR = NO-GO。** 把 21 维无标签 zero-shot 情感 profile 作为**冻结的闭式 ridge 残差**
（编码器与 96 步读出完全不动，残差只用 400 条训练标签拟合）仍然不能给匹配纯监督控制
带来增益：

- Student Final Macro-MAE：`ftr` **0.152238** vs `none` **0.150793**，**恶化 +0.001445**；
- Student Final Macro-CCC：`ftr` **0.472957** vs `none` **0.482822**，**下降 −0.009866**
  （配对 bootstrap 95% CI `[−0.01640, −0.00308]`，下界 < 0）；
- 相对行置换负控制 `shuf` 同样全面更差：ΔMAE **+0.001235**
  （CI `[+0.000315, +0.002200]`，**显著更差**）、ΔCCC **−0.010980**
  （CI `[−0.01632, −0.00553]`）；
- 冻结的零假设检查 P4/P5 通过（无维度 R² < −0.10，SD ratio 未下降超过 0.03），
  但 P1/P2/P3 全部失败。

因此按预注册停止：不做 seeds 1/2，不做五折，不扫 alpha / PCA-k / side-lr，
不改成联合训练。ZSPA 报告里提出的“frozen closed-form residual”这一注入方式被本次
有界 pilot 明确否决。

## 1. 候选与匹配控制（预注册于运行前）

| 项 | 内容 |
|---|---|
| 信息源 | RESEARCH_0010 的 21 维 label-free zero-shot profile（24 形容词 × 3 模板、`roberta-base` MLM；PCA-12 白化 + 9 个 pole 聚合；仅在无标签语料上拟合） |
| 训练信号 | 网络**不接收任何辅助梯度**；残差 `r = y − base_pred` 由闭式 ridge 在 400 条训练标签上拟合 |
| `none`（匹配控制） | 同一 base.pth、同一 96 步纯监督读出（L1, lr 5e-6, wd 0.01, bs 16, clip 1.0, 固定顺序/种子），残差 = 0 |
| `ftr` | base + 真实 21 维 side 的闭式 ridge 残差 |
| `shuf`（负控制） | 同一 side 矩阵，行在 400 训练内、100 折外内分别置换（seed 20261105），同容量/同 alpha 网格/同标签 |
| 交叉拟合 | 400 条内部 5 折：每折用 320 条训练、80 条出折，得到 **400 条 OOF base 预测**；残差只在这 400 条 OOF 残差上拟合；alpha 由 400 条内部 5 折 CV 从固定网格 `{0.1,1,10,100,1000}` 选择 |
| 外层评价 | 500 条中固定 fold0 的 100 条折外；折外标签只在预测冻结后计算指标 |

`ftr` 与 `shuf` 共用**同一个** outer 96 步读出（残差为闭式，不改网络），因此比较不含
优化器/种子噪声。`none` 的 Student Final 指标与 RESEARCH_0010 ZSPA ctrl **逐位一致**
（MAE 0.150793、CCC 0.482822、R² 0.341357），确认匹配控制可复现。

## 2. 结果（Student Final，100 条折外，1–5 尺度）

| arm | Macro-MAE | Pearson | Macro-CCC | Macro-R² |
|---|---:|---:|---:|---:|
| `none` | **0.150793** | **0.587577** | **0.482822** | 0.341357 |
| `ftr` | 0.152238 | 0.579466 | 0.472957 | 0.335269 |
| `shuf` | 0.151003 | 0.587491 | 0.483936 | **0.344883** |

Student Raw 三臂完全相同（`none` = `ftr` = `shuf`：0.150793 / 0.587577 / 0.482822 /
0.341357），因为候选只改闭式残差、不进入训练；这满足“不得用 Final 改善声称训练端增益”
的纪律约束，也说明本候选本来就不承诺训练端 M1 增益。

### 2.1 配对差值（负 = 前者更好）

| 对比 | ΔMAE [95% CI] | ΔCCC [95% CI] | ΔR² |
|---|---:|---:|---:|
| `ftr − none` | **+0.001445** [−0.001541, +0.004485] | **−0.009866** [−0.016402, −0.003076] | −0.006088 |
| `ftr − shuf` | **+0.001235** [+0.000315, +0.002200] | **−0.010980** [−0.016319, −0.005530] | −0.009614 |
| `shuf − none` | +0.000210 [—] | +0.001114 [—] | +0.003525 |

### 2.2 逐维（Student Final：MAE / CCC / R²）

| 维度 | `none` | `ftr` | `shuf` |
|---|---|---|---|
| V | 0.18241 / 0.67745 / 0.56658 | 0.18359 / 0.67150 / 0.56129 | 0.18188 / 0.67781 / 0.56740 |
| A | 0.13379 / 0.41323 / 0.23181 | 0.13653 / 0.39285 / 0.20827 | 0.13511 / 0.41197 / 0.22725 |
| D | 0.13617 / 0.35779 / 0.22569 | 0.13660 / 0.35452 / 0.23624 | 0.13601 / 0.36203 / 0.23999 |

A 维退化最大（ΔCCC −0.02038、ΔMAE +0.00274）；V/D 也小幅变差。SD ratio 三臂接近
（V 0.5776 vs 0.5838；A 0.5450 vs 0.5549；D 0.4262 vs 0.4352），因此退化不是“方差被放大”，
而是残差把 A 维的均值/排序同时推坏。

## 3. 机制读数：为什么闭式残差也不行

1. **残差本身几乎没有可学信号。** 400 条 OOF 残差上，alpha CV MSE 从 0.1 到最优 100
   只下降 **4.1%**（`4.803e-5 → 4.607e-5`），曲线近乎平坦；被选中的 alpha=100 对应
   ridge 权重范数仅 **0.00301**，折外残差 std 仅 **0.00189**（0–1 尺度）。
2. **小幅残差是净噪声，不是纠偏。** 它把 V 的 mean bias 从 −0.00525 翻到 +0.00419，
   A 从 +0.00195 翻到 +0.00445，D 从 −0.00724 变成 −0.00227；方向对了但幅度过冲，
   而 A 的 CCC 因此下降 0.020。L1 的 median 解本来就不需要这种均值纠偏。
3. **真实 side 还不如随机 side。** `shuf` 的残差范数更小（0.00058），几乎等价于不动，
   甚至因轻微正则化使 CCC +0.0011、R² +0.0035；`ftr` 的“结构化”方向则显著更差。
   这说明 zero-shot profile 在**这个已充分适配的读出**上没有可线性提取的增量，
   与 ZSPA 的结论一致：在 label-free SimCSE 特征上 Gate 0 的 −0.0042 MAE / +0.0447 CCC
   不能迁移到 96 步任务微调后的表示。
4. **A/D 仍是瓶颈。** 与 ZSL/ORDRANK/LexRank/ZSPA 相同，A 维的弱信号使任何全局
   residual 都先伤害 A；这不是换注入方式能解决的。

## 4. 预注册判据核对

| 判据 | 要求 | 实测 | 结果 |
|---|---|---|---|
| P1 | `ftr − none` ΔMAE ≤ −0.0020 | +0.001445 | fail |
| P2 | `ftr − none` ΔCCC ≥ +0.0050 | −0.009866 | fail |
| P3 | `ftr − shuf` ΔMAE ≤ −0.0010 或 ΔCCC ≥ +0.0030 | +0.001235 / −0.010980 | fail |
| P4 | 无维度 Final R² < −0.10 | V 0.561 / A 0.208 / D 0.236 | pass |
| P5 | 无维度 SD ratio 比控制低 > 0.03 | 最大下降 0.0099（A） | pass |

**Gate 1 = NO-GO。** 停止规则已执行：未跑 seeds 1/2、未跑五折、未扫 alpha/PCA-k/
side-lr、未改联合训练。

## 5. 纪律与边界

- 只读 `lb500_s0/train_lb.parquet` 的 400 条折内标签（外层 fold0），以及同一 400 条内部
  5 折；100 条折外标签只在所有预测冻结后计算指标。未读 DEV、未读官方 TEST。
- side 特征由 RESEARCH_0010 产生，构造时不含 VAD 标签；本次未重新拟合其 PCA/词表/模板。
- 未覆盖任何历史模型、基线、预测或 checkpoint；新工作树 `Semi-Supervised-Regression-ftr`，
  分支 `m1/ftr`，起点 `8cd2a34`。未保存新的 500 MB checkpoint（磁盘仅 ~3.5 GB 空闲）。
- Supervisor 持有 `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`；Worker 未重复获取，
  GPU 命令直接运行。
- 已向 `Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl` **追加**
  `R20261106-RESEARCH0011-FTR-PILOT`（含 id/时间/命令/配置哈希/状态/退出码/指标/产物）。

## 6. 资产（绝对路径）

- 预注册：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-ftr/docs/M1_FTR_PREREG_20261105.md`
  （sha256 `2c236a50…`）
- 指标：`.../Semi-Supervised-Regression-ftr/outputs/ftr/seed0_fold0/ftr_metrics.json`
- 预测：`.../outputs/ftr/seed0_fold0/oof_predictions.parquet`（含 raw 与三臂 final）
- 隔离审计：`.../outputs/ftr/seed0_fold0/label_isolation.json`
- 运行配置：`.../outputs/ftr/seed0_fold0/run_config.json`
- 日志：`.../outputs/ftr/logs/ftr_pilot.log`
- 代码：`.../scripts/vad_research/train_ftr_fold.py`（sha256 `f91da43b…`）、
  `.../scripts/vad_research/append_history_ftr.py`
- 总账：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`

## 7. 下一步（不在本候选内执行）

FTR 关闭了“冻结读出 + 闭式残差”这一注入形式。结合 ZSPA（联合 side branch）、ZSL（绝对弱目标）、
ORDRANK（弱排序）、LexRank（外部词典）、ASC/CxT（文本邻接/上下文）的失败，可以更有把握地说：
**在当前 96 步 UVR-SimCSE 读出上，zero-shot/词典/语料几何类无标签信号没有可迁移的 MAE/CCC 增量。**
若继续 M1，应引入真正独立的标签或模态（或导师层面的创新点重定义），而不是在同一信息源上
更换残差/分支/权重；本次不提出新的扫描。
