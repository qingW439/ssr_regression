# M1 AMTM 预注册：Affect-Masked Token Modeling（2026-11-06）

> 本文件在 **Gate 0 运行之前** 写入并哈希冻结。Gate 0 / Gate 1 的阈值、掩码词表构造规则、
> 梯度预算与停止规则之后不得根据结果修改。若需修订，另起文件并同时报告新旧两套判据。

## 0. 候选与一句话假设

**AMTM（Affect-Masked Token Modeling，情感词掩码建模）**

> 在匹配的 96 步纯监督读出过程中，额外要求编码器从上下文中恢复被掩码的**情感承载词**
> （而不是任意词），用无标签文本提供一个 token 级、与回归目标不同源的训练信号；
> 该信号应迫使编码器保留/强化情感词的条件语义，从而改善 V/A/D 回归，尤其是 V 维。

这是对**训练信号**的改变，不是继续扫 ARC 权重/学习率，也不是重复以下已否决路线：

- 不是 DAPT：DAPT 是对全部 token 的通用 MLM 预训练，本候选只掩码情感词，且与回归联合训练；
- 不是 RMSC：RMSC 是原句/替换句之间的**预测一致性**，本候选是**恢复被掩码词**的 token 级 CE；
- 不是 ZSL / LexRank / ORDRANK：那些把词典或零样本分数当作回归/排序**目标**；本候选只把
  NRC-VAD 当作**掩码位置选择器**，模型预测的是词本身，不是 VAD 分数；
- 不是 P0/JACF/ACLDP/RankUp：没有伪标签、没有 teacher、没有 pair 排序；
- 不是 ASC/CxT/DAWS：不使用文档顺序、邻句上下文或邻句标签；
- 不是 FGRC/VAT/LRC/NCCT：不做特征/输出平滑、邻接图对比或 mixup 一致性；
- 不是 ZSPA/FTR/CPPL：不注入侧特征、不训练 writer 头、不做闭式残差。

## 1. 数据与信息边界

| 项 | 规定 |
|---|---|
| 有标签 | 仅 seed0 fold0 的 400 条训练标签；100 条折外标签只在预测冻结后算指标 |
| 无标签 | `lb500_s0/s1/s2` 三个 `train_ulb.parquet` 的**交集 6657 条**；与 ASC 使用的语料一致 |
| 折外语料 | 100 条折外文本**不进入** MLM 语料；DEV/TEST 不读取 |
| 外部知识 | 本地 `data/nrc_vad/NRC-VAD_{valence,arousal,dominance}_English.tsv`，只用于选择掩码词，不作为目标 |
| 初始化 | 固定 `outputs/simcse_e0/seed0_fold0/base.pth`（UVR-SimCSE 1600 步基座，所有臂共享） |
| 评价 | 100 条折外样本，1–5 原尺度；主判据 Student Raw；Student Final（既有 VRR）只报告 |

**标签隔离**：400 条训练标签用于 L1；100 条折外标签只在训练结束后计算指标；无标签文本不含折外 id；
不读取 `dev_gold.parquet` / `test_gold.parquet`。

## 2. 掩码词表（Gate 0 前固定）

1. 读取 NRC-VAD 三个维度的 TSV，取词交集，得到每个词的 `(v,a,d) ∈ [0,1]^3`。
2. 词表候选：小写词，且 `tokenizer(" " + word, add_special_tokens=False)` 恰好为 **1 个 token**。
   为覆盖句首大写，匹配时同时接受 `word`、`word.capitalize()`、`word.upper()` 三种写法
   （三者各自也是单 token）；它们都映射回同一个基础小写词，不增加新的情感知识。
3. 保留 `max_d |score_d − 0.5| ≥ 0.20` 的词（0.20 对应 1–5 尺度上的 0.8，属于明确的情感偏离）。
4. 句子级：用 RoBERTa fast tokenizer 的 offset/token 对齐，找出句子中命中词表的 token；
   若超过 4 个，只保留 `max_d |score_d − 0.5|` 最大的 4 个（每句掩码上限 4）。
5. 没有命中词的句子不进入 MLM 语料（但仍计入覆盖率分母）。

**随机对照（rand）**：对每条进入 MLM 语料的句子，掩码**同样数量**的位置，位置从该句的
非 special token 中均匀抽取，并**排除** AMTM 选中的情感词位置；随机位置由 `sha256(id)` 派生的
固定种子决定，因此每条句子的随机掩码模式固定。这样两臂的句子集合、每句掩码数、优化器、
λ、步数完全一致，唯一差别是“掩哪些 token”。

## 3. 训练信号

模型 = `RobertaVADRegressor`（encoder + 768→768→3 回归头）+ `RobertaLMHead`（从
`pretrained/roberta-base` 初始化，decoder 权重与当前 encoder 的词嵌入绑定）。

每个训练步：

```
L = L1(reg(x_lb), y_lb) + λ * CE(lm_head(encoder(x_ulb_masked)), labels_masked)
```

- 有标签 batch=16，无标签 batch=16，96 步，AdamW，lr=5e-6，wd=0.01，clip=1.0；
- 三个臂的**有标签数据顺序、回归前向的 dropout 种子、初始化、优化器超参完全一致**；
  每步开始重设 `torch.manual_seed(2000 + 1000*fold + step)`，保证回归前向的 dropout 一致；
- `ctrl`：λ=0，不计算 MLM 前向；
- `amtm`：情感词掩码，λ 由 §4 G0.4 的梯度校准一次性确定；
- `rand`：随机位置掩码，使用与 `amtm` **相同的 λ**，不重新校准；
- 不保存新 checkpoint 到历史目录；所有输出写入独立 worktree 的 `outputs/amtm/`。

**λ 校准（预注册，不是扫描）**：在第一个有标签 batch 和第一个无标签 batch 上，分别计算
`g_sup = ||∇ L1 ||`、`g_aux = ||∇ CE ||`（λ=1，全部可训练参数）。若 `g_aux/g_sup ∉ [0.01, 10]`，
G0.4 失败，候选 NO-GO，不训练。否则固定 `λ = 0.05 * g_sup / g_aux`（目标 5% 辅助梯度预算），
三个臂共用该 λ。

## 4. Gate 0（离线，无优化器步）

任一失败即 **NO-GO**；不进入 pilot，不调阈值、词表、掩码率或 λ。

| 编号 | 判据 |
|---|---|
| G0.1 覆盖率 | 6657 条中至少 **50%** 的句子有 ≥1 个可掩码情感词；覆盖句子的平均掩码数 ≥1.0 |
| G0.2 操纵有效性 | 选中 token 的平均 `max_d |score_d−0.5|` ≥ **0.20**；随机位置的平均值 ≤ **0.12**；选中词的不同词型数 ≥ **200** |
| G0.3 可学习性 | 在固定 500 条覆盖句子（`sha256(id)` 排序取前 500）上，基座 + 从 roberta-base 初始化的 LM head 的 masked-token **top-5 accuracy ∈ [0.05, 0.95]**；同时报告 top-1 |
| G0.4 梯度预算 | λ=1 时 `g_aux/g_sup ∈ [0.01, 10]`；报告两个梯度范数与校准后的 λ |

Gate 0 输出：`outputs/amtm/gate0/gate0.json`、`run_config.json`、`gate0.log`。

## 5. Gate 1（seed0/fold0 有界 pilot）

只跑 3 个臂（ctrl / amtm / rand），100 条折外。主判据为 **Student Raw**；Student Final（VRR）
只报告，不能挽救 Raw 失败。配对 Bootstrap（B=10000，按折外样本重采样）报告 95% CI，
但在 n=100 不作为硬门槛（与既有 pilot 一致）。

| 编号 | 判据（全部满足才 GO_CANDIDATE） |
|---|---|
| P1 | `amtm − ctrl` 的 Macro-MAE ≤ **−0.0020** |
| P2 | `amtm − ctrl` 的 Macro-CCC ≥ **+0.0050** |
| P3 | 特异性：`amtm − rand` 的 Macro-MAE ≤ **−0.0010** 或 Macro-CCC ≥ **+0.0030** |
| P4 | amtm 的逐维 OOF R² 均 ≥ **−0.10** |
| P5 | amtm 相对 ctrl 的逐维 SD ratio 下降均 ≤ **0.03** |

任一项失败 => **NO-GO**。不跑 seeds 1/2、不跑五折、不扫描 λ / 掩码上限 / 词表阈值 / lr /
层数 / 池化方式。若 GO_CANDIDATE，只记录为候选，最终准入仍需独立的三种子 × 五折 V2 协议。

## 6. 预期与风险（结果前写明）

- **预期**：AMTM 相对 ctrl 在 V 维改善最明显（情感词线索），A/D 可能较小；若有效，
  CCC 与 R² 应同时不降，MAE 改善至少 0.002。
- **主要风险 1**：96 步太短，token 级辅助信号只能轻微改变编码器，效果被噪声淹没。
- **主要风险 2**：情感词掩码可能把编码器拉向“词级情感分类”，损害句子级连续回归；
  若 amtm 不如 rand，说明掩码位置的选择没有独立价值。
- **主要风险 3**：NRC-VAD 词表覆盖偏 V 维，A/D 可能无改善；这会在逐维结果中如实报告。
- **负控制解释**：若 rand 与 amtm 同向改善，说明收益来自“额外 MLM 正则/计算”而非情感词选择，
  按 P3 判 NO-GO；若两者都变差，说明 96 步联合训练本身不兼容，按 P1/P2 判 NO-GO。

## 7. 产物与记录

- 代码：`scripts/vad_research/amtm_gate0.py`、`train_amtm_fold.py`、`amtm_summarize.py`、
  `append_history_amtm.py`
- Gate 0：`outputs/amtm/gate0/{gate0.json,run_config.json,gate0.log}`
- Pilot：`outputs/amtm/seed0_fold0/{ctrl,amtm,rand}/{oof_predictions.parquet,amtm_metrics.json,run_config.json}`
- 汇总：`outputs/amtm/amtm_summary.json`
- 远端总账追加：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
- 结果文档：`docs/M1_AMTM_RESULT_20261106.md`

## 8. 纪律

- 不覆盖任何历史模型、基线、预测或 checkpoint；新 worktree `Semi-Supervised-Regression-amtm`，分支 `m1/amtm`。
- GPU 命令直接运行，不重复获取 Supervisor 已持有的
  `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`。
- 不读取 DEV/TEST；不把折外标签用于训练、掩码选择或 λ 校准。
- 若 Gate 0 或 Gate 1 明确失败，立即停止并记录原因，不继续该候选。
