# RAPA 预注册：Retrieval-based Affect-Preserving Augmentation（2026-11-11）

**任务**：`RESEARCH_0023`，candidate = RAPA。
**阶段**：research / seed0 fold0 有界 pilot。
**状态**：本文件在 RAPA 任何 1600 步优化器步与 fold0 折外指标计算之前冻结；Gate 0 只使用
400 条 fold-train 文本/标签，未读 fold0 标签、未读 DEV/TEST。

## 1. 来源问题

失败账本与既有候选的共同结论是：

- B2（UVR-SimCSE + 纯监督 L1）的预测在尾部压缩，D 的 Pearson/CCC 最低；任何**在编码器上
  追加无标签正则/伪标签/排序/图平滑**的方案（ARC、Noisy Student、CPMD、DRILL/DDA、QPA、
  RGD、RARU、ACC、MRR、CDCH、UG-DRO）都没有形成稳定增益；
- UFA 的直接结论是：**可用的无标签收益更可能来自“增加有效标签信息”或“更好的初始化”，
  而不是再给监督表示加正则**；
- APA（MLM 生成的 Affect-Preserving Augmentation）是唯一点估计为正的增强类候选
  （ΔMAE −0.00213，ΔCCC +0.01626），但置信区间跨 0，且 D 维退化；其增强句来自生成器，
  不是真实语料。

RAPA 因此测试一个尚未检验的信息源/训练信号：**把无标签语料中的真实句子，按 UVR 相似度
检索出来，并用外部 NRC-VAD 词表过滤为“情绪 profile 保持”的样本；这些真实句子继承其
源标注句的 VAD 标签，作为额外的有标签训练样本。** 不使用任何模型伪标签，不更新编码器
以外的结构，不做推理期检索。

## 2. 候选定义

对 400 条 fold0 训练句中的每一条 \(x_i\)：

1. 在 7,562 条无标签句的冻结 UVR-SimCSE 表示中，取 cosine 最高的 100 条候选；
2. 只保留 cosine ∈ [0.30, 0.98]、文本不完全相同、且 NRC-VAD 句级 profile 满足
   \(\max_d |p_d(x_i)-p_d(x_j)| \le 0.05\) 的候选；
3. 按 profile 偏差 \(d_{\max}\) 升序、cosine 降序，最多取 2 条；
4. 这些真实无标签句继承 \(x_i\) 的 V/A/D 标签，加入训练集；
5. 负控制 `rand`：对每条被接受的 RAPA 样本，按源句词数所在 decile 从无标签池随机抽一条
   等长文本，**不做** NRC profile 过滤，继承同一源标签；数量与 RAPA 完全一致。

Gate 0（训练折，无 fold0 标签）已经产生：**602 条 RAPA 样本，覆盖 400 条源句中的 329 条
（82.25%），每条被覆盖源句平均 1.83 条；dmax 均值 0.0251，最大 0.0493；cosine 均值 0.415**。
随机控制的 dmax 均值 0.174。Gate 0 通过预注册的“覆盖率 ≥0.60 且 dmax 均值 ≤0.03”。

## 3. 为什么不是已有候选的重复

| 已有工作 | 与 RAPA 的区别 |
|---|---|
| APA | APA 用 DAPT-MLM **生成**改写句；RAPA 用无标签池中的**真实句子**，并靠 UVR 检索 + NRC 过滤保证情绪 profile 接近。 |
| RARU | RARU 在**推理期**对邻居标签做加权平均；RAPA 在**训练期**把检索到的真实无标签句作为额外有标签样本。 |
| CPMD / mixup | RAPA 不合成特征点、不对特征做线性混合。 |
| Noisy Student / QPA | RAPA 不使用模型伪标签、不做全局分位数扩展；标签来自**人标的源句**。 |
| ACC / MRR | RAPA 不改输出校准/图正则，而是改变训练集的唯一句数量与覆盖。 |
| UG-DRO | RAPA 不按无标签组重加权同一批 400 条标签；它增加真实文本样本。 |

## 4. 数据与隔离

| 项 | 规定 |
|---|---|
| 有标签 | `lb500_s0/train_lb.parquet` 500 条；fold0 留出 100 条，folds1–4 共 400 条用于训练 |
| 折外 | 100 条 fold0；标签只在预测冻结后计算指标 |
| 无标签 | `lb500_s0/train_ulb.parquet` 7,562 条；只读 `id/text`，无 VAD |
| 检索特征 | 冻结 `pretrained/roberta-base-simcse` mean-pool、L2 归一化（MRR 已缓存） |
| NRC | `data/nrc_vad/NRC-VAD_{valence,arousal,dominance}_English.tsv`；只做过滤器，不进入回归特征 |
| DEV/TEST | 不读 |
| fold0 文本 | 不进入检索池、不进入增强、不进入训练；无标签池与 500 条有标签 id 交集为 0 |
| 选择 | 不看 fold0 标签选任何超参；不跑 seeds1/2、不跑其他 fold |

## 5. 训练配方（所有臂完全相同）

- 初始化：`pretrained/roberta-base-simcse`；
- 架构：`RobertaVADRegressor`（RoBERTa + dropout 0.1 + Linear(768,768) + GELU + Linear(768,3)）；
- base：1600 步，bs64，lr1e-4，wd0.01，clip1.0，L1，数据顺序 seed `31000+100*data_seed+fold`；
- readout：96 步纯监督 L1，bs16，lr5e-6，wd0.01，clip1.0，数据顺序 seed `17000+fold`；
- 无 early stopping、无一致性项、无伪标签、无 ARC、无学习率/权重扫描；
- 所有臂都从同一 UVR 初始化、同 seed、同数据顺序种子开始；只有训练集不同。

### 5.1 臂

| 臂 | 训练集 | 说明 |
|---|---|---|
| `orig` | 400 原始句 | 匹配纯监督 Control（同脚本、同初始化、同 1600+96 预算） |
| `rapa` | 400 原始 + 602 检索增强 | 候选 |
| `rand` | 400 原始 + 602 等长随机句 | 负控制：同等数量/长度/继承标签，但无情绪保持检索 |

## 6. 预注册判据（不按结果修改）

主指标：100 条 fold0 折外上的 macro MAE（V/A/D 等权，×4 到 1–5 尺度）。

`GO_CANDIDATE` 当且仅当 **rapa vs orig** 满足：

1. `delta_mae <= -0.0020`；或
2. `delta_pearson >= +0.0050` 且 `min_per_dim_r2 >= -0.10`；

并且：

3. 护栏：`rapa macro MAE <= 0.1518646 + 0.0020`（即不得比冻结 B2 fold0 更差超过 0.002）；
4. 负控制：`rapa vs rand` 的 `delta_mae <= -0.0010` 或 `delta_ccc >= +0.0030`；否则即使
   胜 orig，也不能归因于“情绪保持的真实文本检索”，判 NO-GO。

同时报告：逐维 MAE/Pearson/CCC/R²、SD ratio、bias、配对 bootstrap 95% CI（B=10000）、
符号检验、`rand vs orig`、增强样本统计。

**解释规则（预先固定）**：

- 若 rapa 胜 orig 但 rand 也同样胜 orig，且 rapa vs rand 未过第 4 条 → 增益来自“更多数据/
  更多步数”，不是 RAPA 机制，判 NO-GO；
- 若只有 D 或 V/A 单维改善、其他维退化超阈值 → 按准入附加硬性要求判 NO-GO；
- 若 rapa 的 SD ratio 上升但 Pearson/R² 不升 → 判“仅放大方差”；
- 不因结果回调 cosine 范围、max_accepted、profile_tol、步数、学习率或判据。

## 7. 停止规则

无论正负，本轮只跑 seed0 fold0 三臂；不跑 seeds1/2、不跑五折、不扫检索参数/生成器/
训练超参，不做“只修 D”的事后挑选。若 NO-GO，关闭“真实无标签句标签传播增强”这一实现。

## 8. 预期失败模式

- 检索到的真实句只是话题相近，NRC profile 接近但 VAD 不一致，继承标签引入噪声；
- 额外 602 条样本主要起正则作用，rand 也同样受益；
- D 维对句法/施事敏感，检索句改变 D 的语用线索；
- 1600 步下 602 条额外样本降低了每条原句的重复次数，收益只是“少过拟合”。

## 9. 产物

本地：`work/m1_failure/RAPA_PREREG_20261111.md`、`RAPA_20261111.md`、
`RAPA_metrics.json`、`RAPA_run_config.json`、`RAPA_predictions.parquet`。

远端：`outputs/rankup_m1/rapa_fold0/`（gate0、aug jsonl、三臂 base/readout、metrics、RUN_DONE）。

run_history：追加 `R20261111-RESEARCH0023-RAPA` 到
`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`。
