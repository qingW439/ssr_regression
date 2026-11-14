# M1 候选预注册：ASC（Adjacent-Sentence Contrastive）

**冻结时间：2026-11-05 22:00 (+08:00)，在 ASC 的任何训练之前。**
本文件在 gate 0 与 seed0/fold0 pilot 之前写入；之后不得根据结果修改阈值、臂或预算。
修订必须另起文件并注明“事后修订”，同时报告旧、新判据下的结论。

## 0. 背景与候选来源

已有最强纯监督参照 E0* 的三种子 OOF Macro-MAE 为 0.17641；当前组件一为
UVR-SimCSE（6657 条无标签文本上的 dropout 正例对比适配，三种子 OOF Macro-MAE 0.17105）。
RankUp/ARC（pairwise ranking）、CxT（把相邻文本拼进输入）、DAWS（相邻句标签弱监督）、
LAWS（PMI 词典）、VCC/FVICReg（更复杂对比/负例）、E-DAPT（MLM）都已 NO-GO。
本轮只测试一个新候选，**不再扫 ARC 权重、学习率、layer decay 或上下文窗口**。

## 1. 假设

EmoBank 文档内的相邻句在话语层面共享话题/情绪走向；把“同一文档内相邻句”作为
对比学习的正例，可以让编码器学到 dropout-SimCSE 没有的**跨句局部话语信息**，
从而在 400 条标注的回归读出上改善 V/A/D，而不是只做同句扰动不变性。

可证伪点：若相邻句并不比随机跨文档句更接近（gate 0 的 VAD/表示局部性不成立），
或该信号在匹配 96 步纯监督读出上不能转化为 Student Raw 的 MAE/CCC 增益，则候选 NO-GO。

## 2. 信息源与训练信号（与已否决路线的区别）

| 项 | ASC |
|---|---|
| 信息源 | 6657 条无标签 train 句的**文档内相邻顺序**（三个 seed 无标签池交集；`corpus_sha256=b079749f...`） |
| 训练信号 | 第二阶段 InfoNCE：正例 = 同文档相邻句对，负例 = batch 内其它句；不含任何标签、伪标签、教师或 VAD 先验 |
| 与 SimCSE 的区别 | SimCSE 正例 = 同一句的两个 dropout 视图；ASC 正例 = **两个不同句子**，信号来自文档顺序 |
| 与 ARC 的区别 | ARC 用句对回归/排序标签或伪排序；ASC 只用无标签文本的邻接关系，不训练 ranking head |
| 与 CxT 的区别 | CxT 把相邻文本拼进输入（推理时也拼接）；ASC 只在表示学习阶段用相邻句作正例，下游输入仍是目标句 |
| 与 DAWS 的区别 | DAWS 用相邻句的 VAD 标签做弱目标（覆盖 30.5%，失败）；ASC **不使用任何相邻句标签** |
| 与 VAT 的区别 | VAT 在特征空间做随机方向平滑；ASC 沿文档邻接方向构造跨句正例 |

## 3. 数据边界

- 标签：仅 seed0 fold0 的 400 条 train_lb 用于监督读出；100 条 holdout 标签**只**用于写 OOF 预测与指标。
- 无标签语料：6657 条 `train_ulb` 交集；**holdout 文本不进入对比语料**。
- 不读 DEV/TEST；不用 DEV/TEST 做任何选择；不覆盖历史模型、基线或预测。
- 负控制只改变正例配对，不改变语料、步数、batch、温度或监督读出。

## 4. 起点与臂

所有臂从同一个冻结监督基座开始：
`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth`
（sha256 `43db126e1887f1505c42a9637ca5ed002e9591a8ac9e12b0675ae6f0e53eb3b0`，1600 步，lr 1e-4，
bs 64，seed0 fold0）。这样三臂的差异只来自第二轮无标签信号，而不是基座差异。

| 臂 | 第二阶段（无标签） | 监督读出 |
|---|---|---|
| C0 `ctrl` | 无（λ_u=0） | 96 步，lr 5e-6，bs 16，L1，固定 seed/顺序 |
| A1 `adj` | 相邻句正例 InfoNCE，1 epoch，lr 1e-5，bs 64 对，τ=0.05，wd 0.01 | 与 C0 完全相同的 96 步 |
| A2 `rand` | 随机跨文档句正例，其余与 A1 完全相同（配对 seed 20261105） | 与 C0 完全相同的 96 步 |

固定、不再搜索：1 epoch、lr 1e-5、τ=0.05、bs 64 对、max_len 128、AdamW wd 0.01、grad clip 1.0。
只跑 seed0/fold0 一次；不跑 seeds 1/2、不跑五折、不调任何超参。

## 5. Gate 0（离线/表示诊断；不通过则不启动 GPU 训练）

在 400 条 train 标签与 6657 条无标签语料上计算，全部只用于 gate，不用于训练：

- **G1 覆盖率**：6657 条无标签句中，至少有一个同文档相邻句的比例 ≥ 0.85。
- **G2 VAD 局部性**：对 400 条 train 标签，取同文档最近的已标注句对（相邻已标注对），
  与等量随机跨文档句对比较逐维 `mean |ΔVAD|`。要求：
  1. 至少 2/3 维满足 `random_mean - adj_mean > 0`；
  2. 三维平均的 `random_mean - adj_mean > 0.001`；
  3. 没有任何一维出现 `adj_mean - random_mean > 0.010` 的严重反向。
- **G3 表示局部性**：用冻结 base 的 mean-pool + L2 特征，比较相邻无标签句对与随机跨文档句对的
  平均 cosine。要求 `cos_adj - cos_rand ≥ 0.010` 且配对 bootstrap 95% CI 下界 > 0。

G1/G2/G3 全部通过才进入 pilot；任一失败即 `NO-GO`，不启动 GPU 训练。

## 6. Gate 1（有界 seed0/fold0 pilot）

主判据（Student Raw，A1 相对匹配纯监督 C0）：

1. `ΔMAE = MAE_adj - MAE_ctrl ≤ -0.0020`；
2. `ΔCCC = CCC_adj - CCC_ctrl ≥ +0.0050`；
3. 按 holdout 样本配对的 bootstrap（B=10000，固定 seed）：
   `ΔMAE` 的 95% CI 上界 < 0，且 `ΔCCC` 的 95% CI 下界 > 0；
4. A1 逐维 OOF R² 没有一维 < -0.10。

特异性判据（排除“多训一轮”本身）：

5. A1 相对负控制 A2：`ΔMAE ≤ -0.0010` 或 `ΔCCC ≥ +0.0030`。

同时报告 Student Final（既有 VRR 后处理），但 **Student Final 不能挽救 Student Raw 的失败**。
五项全过才记为 `GO_CANDIDATE`（仅代表通过单 seed0/fold0 筛查，不声称完整 M1 GO）；
任一失败即 `NO-GO`，立即停止，不扩展到其它 seed/fold，也不改权重再试。

## 7. 预算与产物

- Gate 0：≤ 5 分钟（含冻结特征编码），不训练。
- Pilot：3 臂 ×（1 epoch 对比 + 96 步监督）；单卡 RTX 4090，预计 ≤ 20 分钟。
- 产物目录：`outputs/asc/`；每臂 `asc_metrics.json`、`oof_predictions.parquet`、
  `encoder_after_contrastive.pth`（A1/A2）、`base_after_sup.pth`。
- 汇总：`outputs/asc/asc_gate0.json`、`outputs/asc/asc_summary.json`。
- 运行记录：追加到
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  （append-only，含 id/时间/命令或配置哈希/状态/退出码/指标/产物）。
- GPU 锁：Supervisor 持有 `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`；
  Worker 不重复获取该锁，直接运行受保护的 GPU 命令。

## 8. 停止规则

- Gate 0 失败：停止，写 NO-GO，不训练。
- Gate 1 失败：停止，写 NO-GO，不跑其它 seed/fold。
- 出现 NaN、OOM、预测退化（任一维 R² < -0.10）或训练预算超限：停止并记录 ERROR/NO-GO 原因。
- 不读 DEV/TEST；不覆盖任何历史模型、基线、预测或 run_history 行。
