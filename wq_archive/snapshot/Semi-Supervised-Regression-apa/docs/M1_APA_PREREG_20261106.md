# M1 预注册：APA（Affect-Preserving Augmentation，情绪保持式有标签增强）

## 2026-11-06 冻结于 APA Gate 0 / pilot 之前

> 本文件在正式 Gate 0 与任何 APA 优化器步之前写入并提交。阈值、臂定义与停止规则
> 在写入后不得根据 pilot 结果修改。若需修订，必须另起文件并标注“事后修订”，
> 同时报告旧、新两套判据下的结论。

## 0. 背景与动机（全部来自既有记录）

1. 项目当前唯一通过 L3+L4 的半监督组件是 **UVR-SimCSE**：在 6657 条无标签句上做
   SimCSE，再做 1600 步纯监督拟合 + 96 步读出；三种子五折 OOF 相对 E1 的
   ΔMAE = −0.00593、ΔCCC = +0.0479（`work/repo_docs/COMP1_SIMCSE_GO.md`）。
2. 之后 14 个候选几乎都在 **冻结 base.pth 的 96 步读出阶段** 增加伪标签、排序、一致性、
   对比、词表、侧特征或 token 级辅助项，全部 NO-GO。诊断结论是：在 UVR 特征上继续换
   无标签正则，先验成功率很低；应优先引入**真正独立的信息源**或**改变监督训练信号本身**
   （`work/m1_diag2/M1_DIAG2_20261105.md` §4、§9）。
3. 本项目从未测试过 **用无标签文本生成“情绪保持”的有标签增强样本**。已有的 RMSC 是
   在无标签句上做一致性，不是增强 400 条标签；views Gate A 只否定了**规则式情绪变化
   视图**，并明确允许先检验“情绪保持增强”；AMTM 是把掩码词预测当辅助损失，不是
   生成增强数据。
4. 当前 1600 步 / bs64 的监督拟合在 400 条标签上等价于约 256 个 epoch，存在明显的
   过拟合空间；若能在不改变标签语义的前提下增加**唯一**训练句的多样性，MAE/CCC
   有可能改善。这是本候选的直接动机。

## 1. 候选定义

**APA = 用无标签语料适配过的 MLM 生成“情绪保持”的改写句，给 400 条训练标签做数据增强，
再跑与基线完全相同的 1600 步监督拟合 + 96 步纯监督读出。**

- 生成器：`pretrained/roberta-base-dapt` 的编码器（DAPT 只在 6657 条无标签句上做过
  MLM，见 `COMP1_CAND1_DAPT.md`）+ `pretrained/roberta-base` 的 MLM 头；解码器权重
  与当前编码器词嵌入绑定。生成器只读，不再训练。
- 掩码位置：每句最多 2 个词；候选词必须
  (a) 是 `[A-Za-z][A-Za-z'\-]*`、长度 ≥3；(b) 不在 sklearn `ENGLISH_STOP_WORDS`；
  (c) 不在否定词表（not/no/never/n't/without/...）；(d) 在 RoBERTa 中恰好是 1 个 token。
  **情绪词允许被掩码**，由下面的独立词表过滤器决定改写是否保留情绪。
- 生成：每个掩码位置从 MLM 的 **top-20** 中按 temperature=1.0 均匀采样；每句最多
  **6 次尝试**，最多接受 **4 条**改写。
- 接受规则（独立于 EmoBank 标签与 base 模型）：用 NRC-VAD v2 英文词表计算句子的
  三维词表 profile（句内所有命中词的 V/A/D 均值；无命中记 0.5）。记
  `dmax = max_d |profile_d(gen) − profile_d(orig)|`；仅接受 `dmax ≤ 0.05` 且
  `gen != orig` 的改写。该规则只使用外部词表，不使用任何 VAD 标签、base 预测或
  holdout 文本。
- 负控制 `rand`：对每条被接受的 APA 改写，构造一条**同位置、同掩码数**的随机替换句；
  替换词从生成器词表中随机抽取（字母词、长度≥3、非特殊 token），**不做** NRC profile
  过滤。`rand` 与 `apa` 使用完全相同的数据量、步数、优化器与数据顺序种子。
- 训练数据：`ctrl` = 400 条原始训练句；`apa` = 400 条原始句 + 全部被接受的 APA 改写；
  `rand` = 400 条原始句 + 与 APA 等量的随机替换句。所有增强句继承其原始句的 V/A/D 标签。
- 监督拟合：`pretrained/roberta-base-simcse` 初始化，1600 步，bs=64，lr=1e-4，
  wd=0.01，clip=1.0，L1，数据顺序生成器 `31000 + 100*data_seed + fold`；无 early stopping。
- 读出：与所有对照臂共用 `train_oof_fold.py --init-ckpt <arm>/base.pth --p1-epochs 0
  --jacf-steps 96 --lambda-u 0`，只用 400 条原始标签；Student Raw 与 Student Final
  （既有 VRR 后处理）都报告。

## 2. 为什么是新候选（与既有工作不重叠）

| 既有工作 | 与 APA 的区别 |
|---|---|
| UVR-SimCSE（GO） | 只改初始化；APA 改的是**有标签训练集**，在相同初始化/预算下增加唯一句。 |
| RMSC / FGRC / VAT / C2 REPCON | 在无标签句上做一致性/平滑，不增加有标签样本；APA 不用无标签句的预测做目标。 |
| JACF / P0 / ACLDP / RankUp / ORDRANK | 伪标签、教师、排序或弱标签进入回归目标；APA 的增强句继承**原始人标 VAD**，无伪标签。 |
| AMTM / DAPT | 把 MLM 当编码器辅助目标；APA 把 MLM 当**生成器**，辅助项不进入训练损失。 |
| views Gate A | 规则式否定/时态视图不可验证；APA 不手写情绪变化规则，且用独立 NRC profile 过滤保留情绪的改写。 |
| CxT / ASC / DAWS | 使用文档上下文或邻接标签；APA 只改写目标句本身，不使用上下文/邻居标签。 |
| ZSPA / FTR / LexRank | 外部词表/零样本分数进入特征或目标；APA 只用 NRC-VAD **过滤**生成句，不把词表分数喂给回归器。 |

一句话：**信息源 = 无标签语料适配的生成器 + 外部词表过滤器；训练信号 = 情绪保持的
有标签数据增强。** 这是本项目尚未测试过的组合。

## 3. 假设（可证伪）

- H1（生成可行性）：在 400 条训练句上，按上述规则能对 ≥60% 的句子生成至少 1 条
  被接受的改写，且改写相对原句有实质差异（SimCSE cosine 均值 ≤0.98），同时冻结
  base 的 VAD 预测基本不变（macro MAE ≤0.05、Pearson ≥0.90）。
- H2（主假设）：在 seed0/fold0 的 100 条折外样本上，`apa` 相对匹配纯监督 `ctrl`
  的 Student Raw Macro-MAE 改善 ≥0.0020、Macro-CCC 改善 ≥0.0050，且配对 bootstrap
  支持。
- H3（机制归因）：`apa` 相对 `rand` 至少有 ΔMAE ≤−0.0010 或 ΔCCC ≥+0.0030；否则
  任何增益不能归因于“情绪保持的连贯改写”，判 NO-GO。

## 4. Gate 0（离线；只用 400 条训练标签做诊断，不读 holdout 标签）

在**任何 APA 优化器步**之前执行，全部满足才进入 pilot：

- **G0.1 覆盖**：400 条训练句中，至少 1 条被接受改写的比例 ≥ **0.60**；被覆盖句的
  平均接受改写数 ≥ **1.0**。
- **G0.2 情绪保持（独立词表）**：所有被接受改写的 `dmax ≤ 0.05`（按构造），且
  `dmax` 均值 ≤ **0.03**。
- **G0.3 预测稳定性（诊断，不作为过滤器）**：冻结 `base.pth` 对原句/改写的
  VAD 预测，Macro MAE ≤ **0.05**（1–5 尺度），逐维 Pearson ≥ **0.90**。
- **G0.4 多样性**：原句/改写 SimCSE cosine 均值 ∈ **[0.80, 0.98]**，且 cosine <0.95
  的比例 ≥ **0.20**。
- **G0.5 流畅性**：DAPT MLM 在改写句上的平均 loss ≤ 原句 loss + **0.50**。
- **G0.6 隔离**：生成/过滤只读 400 条训练文本、6657 条无标签文本、NRC-VAD；
  不读 holdout 标签、不读 DEV/TEST；`rand` 不使用任何标签。

任一失败 → **NO-GO，不训练**；不通过调整 top-k、temperature、尝试次数、profile
阈值或掩码规则来“救活”候选。

## 5. Pilot（仅 seed0 / fold0）

三臂，全部从同一 `roberta-base-simcse` 初始化、同一 400 条原始标签、同一 1600 步
预算、同一数据顺序种子：

| 臂 | 训练集 | 说明 |
|---|---|---|
| `ctrl` | 400 条原始训练句 | 匹配纯监督控制；直接使用冻结的历史 `base.pth`（sha256 43db126e…），不重训 |
| `apa` | 400 原始 + 全部被接受改写 | 候选；增强句继承原始标签 |
| `rand` | 400 原始 + 与 APA 等量随机替换句 | 负控制；同位置/同掩码数/同数据量，不做情绪过滤 |

每臂随后跑同一 96 步纯监督读出（λ_u=0），得到 Student Raw（raw_*）与
Student Final（vrr_*）。另报告 1600 步 base 自身的 holdout MAE（诊断）。

**预注册判定（五项全满足才 GO_CANDIDATE，任一失败即 NO-GO）：**

- P1：`dMAE(apa − ctrl) ≤ −0.0020`，且 100 条折外样本配对 bootstrap 95% CI 上界 <0。
- P2：`dCCC(apa − ctrl) ≥ +0.0050`，且配对 bootstrap 95% CI 下界 >0。
- P3：`apa` 相对 `rand` 的 `dMAE ≤ −0.0010` **或** `dCCC ≥ +0.0030`（至少一项）。
- P4：`apa` 逐维 OOF R² 均 ≥ −0.10。
- P5：`apa` 相对 `ctrl` 的逐维 SD ratio 下降不超过 0.03。
- Bootstrap：按 100 条折外样本配对重采样，B=10000，seed=20261106。

**停止规则**：Gate 0 任一失败 → 立即 NO-GO，不训练 ctrl/apa/rand。Pilot 任一 P 失败 →
立即 NO-GO；不跑 seeds 1/2、不跑五折、不扫 top-k/temperature/尝试次数/profile 阈值/
掩码数/学习率/步数；不因结果回调阈值。

## 6. 泄漏与资产纪律

- 只读 `lb500_s0/train_lb.parquet` 中 fold0 的 400 条训练文本与标签；
  100 条折外标签只用于写出 OOF 行与评估，绝不进入生成器、过滤器、增强数据或训练。
- 不读 `dev_gold.parquet`、不读 TEST、不读隐藏无标签标签。
- 生成器只读 `roberta-base-dapt` 与 `roberta-base`；NRC-VAD 只读外部词表 TSV。
- 新 worktree `Semi-Supervised-Regression-apa`，分支 `m1/apa`，从 `8cd2a34` 起；
  不覆盖任何历史模型、基线、预测或 checkpoint。历史 `base.pth` 只读。
- 所有产物写在新 worktree 的 `outputs/apa/` 下。
- 远端 GPU：Supervisor 持有 `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`，
  Worker 不重复获取 flock，直接运行受保护命令。
- 每次实际执行（Gate 0、pilot）都追加
  `Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`。

## 7. 探索性筛查披露（在本预注册之前完成，仅用于候选选择）

在写本文件之前，曾用 200 条训练句做过一次**不训练**的 APA 探针（`probe_apa2.py`）：
raw 覆盖 0.8775、接受覆盖 0.6650、SimCSE cosine 均值 0.9009、冻结 base 稳定性
macro MAE 0.00744 / Pearson 0.981–0.991、生成句 MLM loss 10.564 vs 原句 10.734。
这些数字只用于判断“是否值得写正式预注册”，**不是** pilot 结果；本文件的 Gate 0
阈值（0.60 覆盖、0.05 稳定性、0.50 流畅性等）按可用性下限预先设定，不按上述数字
回调。正式 Gate 0 会在 400 条上重跑并以此为准。

## 8. 预期与风险

- 若 H2 成立，增益应主要来自 MAE/CCC 同时改善，而不是仅放大方差；逐维报告 V/A/D。
- 主要风险：改写过于接近原句（cosine 太高）→ 等价于重复数据，P3 不成立；
  或随机替换同样带来正则化收益 → P3 不成立。两种都按预注册判 NO-GO。
- 本候选不声称能超过 E0\*；pilot 仅相对匹配控制与负控制判定是否值得进入 seeds 1/2
  与五折。
