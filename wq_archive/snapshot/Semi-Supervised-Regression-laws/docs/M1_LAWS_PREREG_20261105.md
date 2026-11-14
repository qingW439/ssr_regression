# RESEARCH_0001 预注册：LAWS（Lexicon-Anchored Weak Supervision）

> 写入时间：2026-11-05 21:30 (Asia/Shanghai)，在 Gate-0 执行前已于脚本 `probe_lexicon.py`
> 的 docstring 中固定判据；本文件是执行后 5 分钟内补写的正式预注册记录，脚本 SHA256 见 §5。
> 本候选只跑一次，不扫描超参。

## 1. 假设

现有所有无标签信号（JACF 伪标签、RankUp ARC、NCCT 邻居对比、FGRC 特征几何、RDA 分布对齐、
LRC mixup、RPCT 继续 SimCSE、VICReg）都失败，共同原因是它们要么是 500 条标注的函数，
要么只是重新分配方差。**LAWS 换一个与标注、与学生模型都无关的信息源**：

用 7562 条**无标签文本本身**的语料共现统计，加上一组**先验情感种子词**（非 EmoBank 标签），
归纳一个三维（V/A/D）弱情感词典；再把该词典对无标签句子的打分作为**辅助回归目标**，
在匹配的 96 步训练分支上约束编码器。

- 信息源：无标签语料的词共现 + 固定种子词表（外部先验知识），**不使用任何 VAD 标签**。
- 预期：若该词典真的携带 VAD 信息，辅助目标应改善 CCC / SD-ratio，且 MAE 不劣于匹配控制。
- 机理：词级情感证据独立于 500 条句级标注；把它注入无标签文本，等价于给无标签池提供
  “不经过学生自身预测”的弱标签，从而绕开“伪标签=标注函数”的死结。

## 2. 匹配纯监督 Control

- 编码器：`pretrained/roberta-base-simcse`（UVR-SimCSE，组件一已冻结）。
- 控制：同一 fold0、同一 `base.pth`、同 96 步、`λ_u=0` 的纯监督续训（= 已有 `sup96`）。
- 候选：完全相同的 base / 步数 / 优化器，只增加无标签词典辅助项 `λ_lex=0.1`（单一值，不扫描）。
- 评价：seed0 fold0 的 100 条折外样本；不读 DEV/TEST。
- 负控制：把种子词到 V/A/D 轴的映射整体置换（`CONTROL_SEEDS`），其余完全相同。

## 3. 预注册判据

### Gate 0（离线，不训练；本轮实际执行的门）

在 seed0 的 400 条**训练折内**标签上，词典打分与 VAD 的 Spearman ρ 必须满足：

1. 至少 2/3 个维度 `|ρ| ≥ 0.30`；
2. 同一维度上，真实种子表比置换负控制的 `|ρ|` 至少高 `0.10`。

**不满足 → 立即 NO-GO，不启动任何 GPU 训练。**
理由：辅助弱目标若与真实 VAD 的相关低于 0.30，其噪声方差大于信号方差，
注入训练只可能压缩/污染表示；这是弱监督可用性的常规下限，不是为本轮结果回调的阈值。

### Gate 1（仅当 Gate 0 通过）

96 步分支相对匹配控制：`ΔMAE ≤ +0.002` 且 `ΔCCC ≥ +0.005`，负控制不得同向改善。

## 4. 纪律

- 不读 DEV/TEST；不用折外标签选择任何东西。
- 不覆盖历史模型/基线；新工作树 `Semi-Supervised-Regression-laws`，分支 `m1/laws`。
- Gate 0 失败即停止，不换 PMI 窗口/种子词/打分公式再试（避免变成无终点扫描）。

## 5. 复现与哈希

- 脚本：`scripts/vad_research/probe_lexicon.py`（SHA256 见 `outputs/laws/laws_gate0.json` 同级记录）
- 命令：`$PY scripts/vad_research/probe_lexicon.py`
- 结果：`outputs/laws/laws_gate0.json`
- 控制参照：`outputs/simcse_e0/seed0_fold0/sup96/oof_predictions.parquet`

## 6. 结果（执行后追加，判据未改）

Gate 0 **失败**：真实种子表的 |Spearman ρ| 最大仅 **0.094**（V），A=0.066、D=0.057；
置换负控制同量级（V=0.036、A=0.072、D=0.049）。覆盖率 91.4%，不是覆盖不足导致。
未启动 96 步训练。判定 **NO-GO**。
