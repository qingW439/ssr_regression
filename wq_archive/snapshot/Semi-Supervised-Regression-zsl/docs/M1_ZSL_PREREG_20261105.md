# RESEARCH_0007 预注册：ZSL（Zero-shot Semantic Labeler）

> 写入时间：2026-11-05 22:35 (Asia/Shanghai)，在任何 ZSL 相似度/相关性计算与任何 GPU 训练之前冻结。
> 本候选只跑一次 seed0/fold0；不扫描 λ、prompt、词表或步数。判据一旦写入不得按结果回调。

## 1. 假设

现有无标签信号失败的方式可以归为两类：(a) 是 500 条标注或学生自身预测的函数
（JACF/P0/DAWS/RankUp/ACLDP），(b) 只是在 UVR 特征上再加一个几何正则，且该几何
已经被 SimCSE 优化到极小值（RPCT/LRC/NCCT/VAT/ASC）。因此本轮换一个**真正独立于
标注、也独立于学生 VAD 头的信息源**：

用**冻结的本地 `roberta-base` MLM + 一组固定的情感形容词种子词**，对无标签文本做
zero-shot 完形填空打分，得到三维弱 VAD 分数；再用 400 条**训练折内**标签拟合一个
3×3 仿射校准，把弱分数映射到 VAD 尺度；最后在匹配的 96 步纯监督读出上增加
`λ·MSE(f(x_ulb), weak(x_ulb))`。

- 信息源：6657 条无标签文本 + 24 个固定形容词 + `pretrained/roberta-base` 的 MLM 头。
  **不使用任何无标签 VAD 标签、不使用学生 VAD 头生成的伪标签、不使用 DEV/TEST。**
- 预期：若 prompt 弱标签真的携带三维情感信息，它应在 96 步微调中起到“情感语义锚”的
  作用，减少纯 L1 微调造成的 V 维语义漂移，改善 MACRO-MAE 与 CCC，而不只是放大方差。
- 机理：弱标签来自与 EmoBank 标注无关的**预训练语言先验**；它不是学生的函数，
  因此不会像闭式自训练那样可证明地退化为恒等，也不会像 RMSC 那样在已验证的编辑上
  梯度趋近 0。

**与已被否决路线的区别（必须逐条写清）：**

| 路线 | 与本候选的区别 |
|---|---|
| LAWS | LAWS 用无标签语料 PMI 共现 + 种子词**归纳词典**；ZSL 不估计共现，直接用 MLM 的 `P(形容词 | 上下文)` 做 zero-shot 打分。LAWS Gate 0 的 PMI 词典 \|ρ\|≤0.094，本候选须独立通过 ≥0.30。 |
| JACF/P0/ACLDP | 那些伪标签是 500 标注/学生预测的函数；ZSL 弱标签由冻结 MLM 与固定词表产生，不经过 VAD 头。 |
| RankUp/ARC | 不打 pair 排序，不训练 ARC 头，不扫 arc_weight。 |
| RMSC | 不做文本编辑、不要求预测不变性；ZSL 是**弱监督回归目标**，不是 consistency。 |
| ASC/NCCT/CxT | 不用文档顺序、不用图/邻居，也不把上下文拼进输入。 |
| VAT/LRC | 不是在特征或输出上加局部平滑；ZSL 注入的是外部语义目标的绝对水平。 |
| DAPT | DAPT 是无标签 MLM 继续预训练；ZSL 不更新 MLM，只把 MLM 的 zero-shot 判断作为弱目标。 |
| VCC/AMCR/FVICReg | 不构造负例、不做 margin、不做方差-协方差正则。 |

## 2. 固定词表与 prompt（先于 Gate 0 冻结）

每个维度 8 个高极词、8 个低极词；运行时只保留在 RoBERTa 中**单 token** 的词，
并要求每极至少 4 个词，否则该维判为不可用。

- V high: good, happy, pleasant, nice, great, wonderful, positive, enjoyable
- V low: bad, sad, unpleasant, awful, terrible, horrible, negative, boring
- A high: excited, energetic, active, alert, intense, lively, aroused, stimulated
- A low: calm, quiet, still, sleepy, dull, peaceful, relaxed, tired
- D high: strong, dominant, confident, powerful, certain, assertive, superior, bold
- D low: weak, submissive, uncertain, powerless, hesitant, passive, inferior, afraid

三个模板，逐模板在 6657 条无标签文本上 z-score 后取平均：

1. `"{text} The writer sounds <mask>."`
2. `"{text} Overall, it feels <mask>."`
3. `"{text} The emotion is <mask>."`

单模板分数 = `mean_w∈high log P(w | mask) − mean_w∈low log P(w | mask)`。
MLM 固定为 `pretrained/roberta-base`（`RobertaForMaskedLM`），不更新。

## 3. 匹配纯监督 Control

- 编码器：`Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth`
  （UVR-SimCSE 1600 步基座；SHA256 在 Gate 0 记录）。
- Control `ctrl`：同 base、同 96 步、`lr=5e-6`、`bs=16`、`wd=0.01`、`clip=1.0`、
  同 seed/数据顺序、`λ_u=0`。为隔离“额外无标签前向”的计算效应，ctrl 仍执行同样的
  无标签前向与 aux loss 计算，但乘以 0（dummy unlabeled forward）。
- 处理 `zsl`：完全相同的 base/步数/优化器/数据顺序，只增加仿射校准后的弱目标 MSE。
- 负控制 `shuf`：同一批弱分数，**行随机置换**（文本与弱分数对应关系被打乱），
  其余（λ 校准流程、步数、数据顺序、计算量）完全相同。

## 4. Gate 0（离线；不训练；只读 fold0 的 400 条训练标签）

- **G1 信号强度**：在 400 条训练折内标签上，弱分数与真实 VAD 的 Spearman
  `|ρ| ≥ 0.30` 至少在 **2/3** 个维度成立。
- **G2 特异性**：真实词表的 macro `|ρ|` 比“维度互换”控制（V 用 A 词表、A 用 D 词表、
  D 用 V 词表）的 macro `|ρ|` 高至少 **0.05**，且真实 macro `|ρ| ≥ 0.30`。
- **G3 非 no-op**：在 step 0、λ=1 时，弱目标 MSE 对共享参数的梯度范数与监督 L1 梯度
  范数之比必须在 **[0.01, 10]** 内。低于 0.01 表示模型已几乎满足弱目标（no-op），
  高于 10 表示弱目标会主导优化。

任一项失败 → **立即 NO-GO，不启动 GPU pilot**，不换词表/模板/阈值再试。

## 5. Gate 1（仅当 Gate 0 通过；有界 seed0/fold0 pilot）

- 只跑 `ctrl`、`zsl`、`shuf` 三臂，各 96 步；不跑 seeds 1/2、不跑五折。
- `λ` 只在 step 0 用固定 labeled/unlabeled batch 校准到“aux 梯度 = 10% 监督梯度”，
  随后冻结；三臂各自按同一规则校准，不扫描。
- 主判据（Student Raw，100 条折外 OOF）：
  1. `ΔMAE(zsl − ctrl) ≤ −0.0020`；
  2. `ΔCCC(zsl − ctrl) ≥ +0.0050`；
  3. 配对 bootstrap（按折外样本重采样，B=10000）的 `ΔMAE` 95% CI 上界 < 0，
     `ΔCCC` 95% CI 下界 > 0；
  4. 任一维 R² 不低于 −0.10；
  5. 特异性：`zsl` 相对 `shuf` 至少 `ΔMAE ≤ −0.0010` 或 `ΔCCC ≥ +0.0030`。
- 同时报告 Student Final（既有 VRR 后处理）与逐维 V/A/D、SD ratio、mean bias。
  Student Final 不得用于替代 Student Raw 的失败。
- 任一项不满足 → **NO-GO**，不追加 seed/折/超参。

## 6. 纪律

- 不读 DEV / 官方 TEST；不用外层 100 条折外标签选择任何东西；折外标签只用于最终 OOF 指标。
- 不使用无标签 VAD 标签（不存在、也不读取）。
- 不覆盖任何历史模型/权重/预测；新 worktree 为
  `Semi-Supervised-Regression-zsl`，分支 `m1/zsl`，起点 `8cd2a34`。
- 只保存预测 parquet / JSON / 日志，不保存新的 500 MB checkpoint（磁盘仅约 3.6 GB 空闲）。
- 每次运行追加 `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`。
- Supervisor 已持有 `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`；Worker 不重复获取，
  GPU 命令直接运行（当前 4090 空闲）。

## 7. 复现与哈希

- Gate 0：`scripts/vad_research/zsl_gate0.py`，命令
  `/root/autodl-tmp/rankup_project/envs/rankup/bin/python -u scripts/vad_research/zsl_gate0.py --device cuda`
- Pilot：`scripts/vad_research/train_zsl_fold.py --arm {ctrl,zsl,shuf} --out-dir outputs/zsl/seed0_fold0/<arm>`
- 汇总：`scripts/vad_research/zsl_summarize.py`
- 所有脚本与预注册的 SHA256 写入 Gate 0 JSON、pilot metrics JSON 与 run_history。
