# RESEARCH_0002 预注册：DAWS（Document-Anchored Weak Supervision）

> 写入时间：2026-11-05 21:20 (Asia/Shanghai)，在 Gate 0 任何计算之前冻结。
> 工作树：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-daws`（新分支 `m1/daws`，从 `8cd2a34` 起）。
> 本文件冻结后不按结果修改判据；若需修订必须另起文件并同时报告旧/新判据。

## 1. 假设与信息源

**假设 H1：** EmoBank 的样本 ID 含有文档标识与字符跨度（`<doc>_<start>_<end>`）。同一文档内
相邻跨度的句子在情感状态上局部连续。因此，**同一文档内已标注训练句的人标 VAD 可以迁移为
邻近无标签句的弱目标**；把这些弱目标加入 96 步训练分支，应比匹配的纯监督 Control 更好地恢复
局部情感分辨率（CCC / SD-ratio 改善），且 MAE 不劣化超过预注册界。

**信息源（与已有路线不同）：**

- 文档归属 + 字符跨度顺序（语料自带的元数据），以及该折自己的 400 条训练标签；
- **不是**学生/teacher 的预测（区别于 P0/JACF/PLQ/ACLDP/SimRegMatch）；
- **不是**特征空间 kNN 图（区别于 FGRC/NCCT/BC）；
- **不是**词典/外部知识（区别于 LAWS）；
- **不是**成对排序/ARC（区别于 RankUp/RRC）；
- **不是**表示预训练（区别于 DAPT/SimCSE/RPCT）。

**机制：** 标签传播只沿"同一文档、字符跨度相近"这一外部结构进行，因此弱目标携带的是
**人标在文档局部的情感连续性**，而不是学生自身的归纳偏差。它增加的是无标签样本的有效监督
密度，而不是再换一个无标签正则项。

## 2. 数据与协议

| 项 | 规定 |
|---|---|
| 种子/折 | seed0 / fold0（单折有界 pilot） |
| 标注 | 该折 400 条训练标签；**不使用**该折 100 条 holdout 的任何标签来构造弱目标或调参 |
| 无标签 | `lb500_s0/train_ulb.parquet` 的 7562 条 `id,text`，无 VAD 标签 |
| 划分 | `Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json` |
| 编码器/基座 | `pretrained/roberta-base-simcse`（UVR-SimCSE）；`outputs/simcse_e0/seed0_fold0/base.pth` |
| 训练 | 96 步，lr 5e-6，bs 16，weight decay 0.01，clip 1.0，与既有 `sup96` 完全一致 |
| 评价 | 仅 fold0 的 100 条 holdout 文本；指标为 1–5 原尺度（×4），逐维 + 宏平均 |
| DEV/TEST | **不读取** |

## 3. 弱目标构造（固定规则，不调参）

对样本 ID 解析：`doc = id` 去掉最后两个 `_` 字段；`start,end` 为最后两个整数。

对无标签句 `u` 与 400 条训练标签句 `v`（同一 `doc`）：

- 若两跨度重叠，`gap=0`；否则 `gap = max(0, max(v.start-u.end, u.start-v.end))`；
- 取 `gap` 最小的 `v*`（并列时取 `start` 较小者，再并列取 `id` 字典序较小者）；
- 仅当 `gap <= 512` 字符时赋予弱目标 `y_{v*}`，置信度 `c = exp(-gap/512)`；
- 否则该无标签句不参与辅助损失。

**不扫描** 512、邻域数、置信度公式或辅助权重。Gate 0 只是检验这条固定规则的信号强度。

## 4. Gate 0（离线，不训练；先于任何 GPU 命令）

在 400 条训练标签上做 **leave-one-out**：对每个训练句 `i`，用同一文档内最近的**另一条**
训练句 `j`（同一 `gap<=512` 规则）的标签作为 `i` 的弱预测。计算逐维 Pearson、Spearman、
MAE（1–5 尺度），以及覆盖率。

**负控制：** 在覆盖样本内整体置换弱预测与真值的配对（固定种子 `20261105`，1000 次置换），
得到逐维 Pearson 的零分布。

**Gate 0 通过条件（全部满足）：**

1. 覆盖率 ≥ 50%（400 条训练标签中至少 200 条有同文档邻居）；
2. 至少 2/3 个维度上真实 Pearson `r >= 0.30`；
3. 在这些维度上，真实 `r` 比置换零分布的均值高至少 `0.10`；
4. 至少 2/3 个维度上，弱预测 MAE 小于"用其余 399 条标签的全局均值"的 MAE。

**不满足 → 立即 NO-GO，不启动 GPU 训练。** 理由：弱目标与真实 VAD 的相关若低于 0.30，
其噪声方差大于信号方差；把它作为辅助回归目标只会污染表示。该下限沿用 LAWS 的预注册下限，
不是为本轮结果回调的阈值。

## 5. Gate 1（仅当 Gate 0 通过；有界 seed0/fold0 pilot）

三条臂，全部从**同一个** `base.pth`、同一 96 步、同一优化器/种子/数据顺序出发：

| 臂 | 损失 | 说明 |
|---|---|---|
| C0 `sup96_dawsctrl` | 监督 L1 | 用同一新脚本重跑的匹配纯监督 Control（λ_doc=0） |
| C1 `daws` | 监督 L1 + λ_doc · 置信度加权弱 L1 | 候选 |
| C2 `daws_shuf` | 同 C1，但弱目标在覆盖的无标签句之间整体置换（种子 20261105） | 负控制，保持覆盖率/边际/权重 |

**λ_doc 一次性校准（不扫描）：** 在 step 0，分别计算当前 batch 的监督 L1 梯度范数
`||g_sup||` 与未缩放弱 L1 梯度范数 `||g_doc||`，令
`λ_doc = clip(0.2 * ||g_sup|| / ||g_doc||, 0.05, 1.0)`。
若该 batch 没有覆盖样本，则按固定种子重采样至至少 1 条覆盖样本再校准；校准后固定，不再改变。
C2 使用与 C1 **相同的 λ_doc**，只置换弱目标配对。

**评价：** Student Raw（训练端）与 Student Final（脚本既有 VRRC 后处理）都报告；主判据用
Student Raw。逐维 V/A/D 全部报告，含 SD-ratio。

**Gate 1 通过条件（全部满足）：**

1. `ΔMAE = MAE(C1) - MAE(C0) <= +0.0020`；
2. `ΔCCC = CCC(C1) - CCC(C0) >= +0.0050`；
3. 负控制不复制增益：`ΔCCC(C2 vs C0) < +0.0050`，或 `CCC(C1) - CCC(C2) >= +0.0050`
   且 `MAE(C1) <= MAE(C2) + 0.0020`；
4. 逐维无严重退化：任一维 R² 不得低于 −0.10。

**不满足 → NO-GO，停止该候选**，不扫 λ、不换 gap、不换邻域数、不换编码器再试。

## 6. 归因与解释边界

- 若 C1 优于 C0 且 C2 不优于 C0：增益可归因于"文档邻接的人标迁移"，不是随机正则或额外计算。
- 若 C1 与 C2 同向改善：说明增益来自额外的无标签 L1 正则/覆盖样本，而非文档结构；判 NO-GO。
- 单折结果只能产生 `GO_CANDIDATE`（进入独立三种子五折 V2 复核），不能宣称 M1 成立。
- 本候选只改变无标签信息源，不改变 E0*、不改历史模型/基线、不读 DEV/TEST。

## 7. 预执行修订 1（Gate 0 任何指标计算之前，2026-11-05 21:22）

数据检查发现 8062 条 TRAIN 样本中有 **956 条** ID 不是 `<doc>_<start>_<end>` 形式，而是
`SemEval_<n>`（n 为句子序号，不是字符偏移）。字符跨度与句子序号不是同一单位，混用会改变
`gap<=512` 的含义。因此在**尚未计算任何 Gate 0 指标之前**固定以下处理：

- 只有成功解析为 `<doc>_<start>_<end>` 的样本参与弱目标构造；
- `SemEval_<n>` 及其他无法解析的 ID **一律不参与** Gate 0 和 Gate 1 的弱目标（保守排除，不做单位换算）；
- Gate 0 报告被排除的 labeled/unlabeled 数量；覆盖率的分母仍为 400 条训练标签（不是仅可解析的标签）。

该修订不改变阈值、不改变信息源、不读取任何 holdout/DEV/TEST；它只修复 ID 单位不一致。

## 8. 产物与记录

- 代码：`scripts/vad_research/gate_daws.py`、`scripts/vad_research/train_daws_fold.py`、`run_daws_pilot.sh`
- Gate 0：`outputs/daws/daws_gate0.json`
- Pilot：`outputs/daws/seed0_fold0/{sup96_dawsctrl,daws,daws_shuf}/...`
- 汇总：`outputs/daws/daws_summary.json`
- `run_history.jsonl` 追加：id、时间、命令/配置哈希、状态、退出码、指标、产物路径。
- 结果 JSON：`work/worker_result_RESEARCH_0002.json`（仅在实际实验完成且远端记录写入后写 NO-GO/GO_CANDIDATE）。
