# M1 预注册：JSR（Joint SimCSE Rehearsal，联合 SimCSE 复诵）
## 2026-11-06 冻结于任何 JSR 结果之前

> 本文件在 Gate 0 / pilot 之前写入。阈值、臂定义与停止规则在写入后不得根据结果修改。
> 若需修订，必须另起文件并标注“事后修订”，同时报告旧、新两套判据下的结论。

## 0. 背景与动机（全部来自既有记录）

1. 组件一 **UVR-SimCSE** 是本项目目前唯一通过 L3+L4 准入的半监督组件：在 6657 条无标签句上做
   无监督 SimCSE（同句两次 dropout 为正例，in-batch 其它句为负例，τ=0.05），再做 1600 步纯监督
   拟合 + 96 步读出；三种子五折 OOF 相对 E1 的 ΔMAE = **−0.00593**、ΔCCC = **+0.0479**
   (`work/repo_docs/COMP1_SIMCSE_GO.md`)。
2. 但 SimCSE 是**两阶段**的：对比项只在预训练阶段存在，1600 步监督拟合期间不再出现。监督拟合
   只用 400 条标签、lr=1e-4、1600 步，足以显著改变编码器；若它侵蚀了 SimCSE 建立的句级几何，
   组件一的收益会在拟合阶段被部分遗忘。
3. 之后 13 个候选（LAWS/DAWS/CxT/ASC/RMSC/ZSL/LexRank/ORDRANK/ZSPA/FTR/CPPL/AMTM 等）几乎全部
   把无标签项加在 **96 步读出阶段或冻结 base.pth 之上**，无一通过。唯一 GO 出现在**表示层**。
   因此本候选不改变无标签信息源（仍是 6657 条无标签句），而是改变**训练信号的放置与组合**：
   在监督拟合期间持续复诵组件一已验证的对比信号。

## 1. 候选定义

**JSR = 1600 步监督拟合 + λ_c · InfoNCE(同句两次 dropout 视图)**，无标签句不提供任何回归目标、
伪标签、教师、排序或词表目标。

- 编码器初始化：`pretrained/roberta-base-simcse`（组件一权重，SHA256 记录于 run_config）。
- 监督数据：`lb500_s0/train_lb.parquet` 中 fold0 的 **400** 条训练句，L1，bs=64，lr=1e-4，
  wd=0.01，clip=1.0，1600 步，数据顺序生成器 `torch.Generator().manual_seed(31000+0)`，与
  `audit_sup_recipe_fold.py` 完全一致。
- 无标签数据：三个 seed 的 `train_ulb` 交集（**6657** 条，与组件一 SimCSE 语料逐字相同，
  构造方式 `sorted(set(s0)&set(s1)&set(s2))`）。不读取 DEV/TEST；不含任何 fold0 折外标签。
- 对比项：同一无标签 batch（64 条）前向两次（dropout 两次），mean-pool + L2 normalize，
  τ=0.05，双向 cross-entropy 平均；与 `run_simcse.py` 的实现一致。
- λ_c：由 Gate 0 的梯度预算冻结为 `λ_c = 0.05 · ||g_sup,enc|| / ||g_aux,enc||`（在第 0 步、
  单 batch 上测量，之后不再调整）。JSR 的回归目标仍只有 400 条标签（λ_u=0）。
- 96 步读出：与所有对照臂共用 `train_oof_fold.py --jacf-steps 96 --lambda-u 0`，
  从各臂自己的 1600 步 checkpoint 初始化。

## 2. 为什么是新候选（与既有 13 个不重叠）

| 既有工作 | 与本候选的区别 |
|---|---|
| COMP1 SimCSE（GO） | 两阶段：对比项在预训练，监督拟合期间关闭。JSR 在监督拟合期间**同时**优化对比项。 |
| C2 REPCON / 双视角 ACLDP | 在 96 步读出阶段做**输出空间**的 dropout 一致性，无对比目标、无 1600 步阶段。 |
| RankUp / ARC | 用 ARC 排序 pair 目标（含伪排序、stop-grad teacher），曾崩塌。JSR 无排序、无伪标签、无教师。 |
| P0/JACF/ACLDP/Selective-ACLDP | 用教师/kNN 伪标签构造**回归目标**。JSR 的辅助项不产生任何 VAD 目标。 |
| DAPT / RMSC / AMTM | token 级 MLM / 掩码重建。JSR 是句级 instance discrimination。 |
| ASC | 正例是文档相邻句。JSR 正例是**同一句的 dropout 视图**，负例是 in-batch 其它句。 |
| ZSL/LexRank/ORDRANK/ZSPA/FTR | 外部词表或零样本分数进入目标/侧特征。JSR 完全不使用外部词表。 |
| CPPL | 使用 writer 视角标签做辅助目标。JSR 不使用任何额外标签。 |

一句话：**信息源相同，训练信号的位置与组合方式全新**（监督拟合期的表示层复诵），
且这是唯一有 GO 证据的信号族。

## 3. 假设（可证伪）

H1（机制前提）：1600 步纯监督拟合会使 SimCSE 的句级邻域几何发生实质漂移（可由无标签数据
直接测量）。若几何几乎原封不动（邻域重叠过高），复诵没有空间，立即 NO-GO。
H2（主假设）：在监督拟合期以 5% 梯度预算复诵 SimCSE，可保留该几何，使 seed0/fold0
Student Raw 的 OOF Macro-MAE 相对匹配纯监督控制改善 ≥0.0020、CCC 改善 ≥0.0050，
且优于“正例被打乱”的负控制。
H3（机制归因）：若 JSR 与打乱正例的负控制无差异，则任何增益不来自“同句实例复诵”，判 NO-GO。

## 4. Gate 0（离线，只用 400 条训练标签作为诊断，不用折外标签）

在**任何优化器步**之前执行：

- **G0.1 漂移空间（room，无标签）**：在 2000 条无标签句（按 id 排序后前 2000 条）上，
  分别用 SimCSE 编码器与 1600 步 `base.pth` 取 eval 模式 mean-pool 句向量（L2 归一化），计算
  cosine 空间的 **NN-overlap@10**（两句向量空间共享的 10 近邻比例）与**线性 CKA**。
  要求 `NN-overlap@10 ≤ 0.85` **且** `CKA ≤ 0.95`；否则几何几乎未被监督拟合改变，
  复诵无空间 → **NO-GO，不训练**。（同时描述性报告两种编码器上 dropout 双视图平均余弦。）
- **G0.2 梯度预算**：λ=1 时，单 batch 上 `ratio = ||g_aux,enc|| / ||g_sup,enc||`；
  要求 `0.01 ≤ ratio ≤ 10`。否则辅助项过弱或压倒监督 → **NO-GO，不训练**。
  通过时冻结 `λ_c = 0.05 / ratio`。
- **G0.3 梯度冲突**：`cos(g_sup,enc, g_aux,enc) ≥ −0.30`。否则两项方向对立，
  重演 RankUp 式冲突 → **NO-GO，不训练**。

三项全部通过才进入 pilot。Gate 0 只做前向/反向各一次，不更新参数，不写任何模型。

## 5. Pilot（仅 seed0 / fold0）

三臂，全部从同一 SimCSE 初始化、同一 400 条标签、同一数据顺序、同一 1600 步预算：

| 臂 | 定义 |
|---|---|
| `ctrl` | 匹配纯监督控制：λ_c = 0（应逐位复现既有 `base.pth`，SHA256 记录） |
| `jsr` | λ_c（Gate 0 冻结），正例 = 同句第二 dropout 视图 |
| `shuf` | 负控制：同 λ_c、同 loss/计算量，但第二视图按固定置换与**其它句**配对（实例身份被破坏） |

每臂随后跑同一 96 步纯监督读出（λ_u=0），得到 Student Raw（读出 head 直接输出）与
Student Final（既有 VRR/kNN 后处理）。另报告 1600 步 base 自身的 holdout MAE（诊断）。

**预注册判定（五项全满足才 GO_CANDIDATE，任一失败即 NO-GO）：**

- P1：`dMAE(jsr − ctrl) ≤ −0.0020`，且配对 bootstrap 95% CI 上界 < 0。
- P2：`dCCC(jsr − ctrl) ≥ +0.0050`，且配对 bootstrap 95% CI 下界 > 0。
- P3：`jsr` 相对 `shuf` 的 `dMAE ≤ −0.0010` 或 `dCCC ≥ +0.0030`（至少一项）。
- P4：jsr 逐维 OOF R² 均 ≥ −0.10。
- P5：jsr 相对 ctrl 的逐维 SD ratio 下降不超过 0.03。
- Bootstrap：按 100 条折外样本配对重采样，B=10000，seed=20261106。

**停止规则**：Gate 0 任一失败 → 立即 NO-GO，不训练、不跑 ctrl/jsr/shuf。
Pilot 任一 P 失败 → 立即 NO-GO；不跑 seeds 1/2、不跑五折、不扫 λ_c / τ / 步数 / 层数 /
学习率 / mask 比例；不因结果回调阈值。

## 6. 泄漏与资产纪律

- 只读 `train_lb.parquet`（500 条，其中 400 用于拟合）与 `train_ulb.parquet`（仅 id/text）；
  100 条折外标签只用于写出 OOF 行与评估，绝不进入模型/优化器/λ 选择。
- 不读 `dev_gold.parquet`、不读 TEST、不读任何隐藏无标签标签。
- 新 worktree `Semi-Supervised-Regression-jsr`，分支 `m1/jsr`，从 `8cd2a34` 起；
  不覆盖任何历史模型、基线、预测或 checkpoint。
- 所有产物写在新 worktree 的 `outputs/jsr/` 下；历史 `simcse_e0` 只读。
- 远端 GPU：Supervisor 持有 `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`，
  Worker 不重复获取 flock，直接运行受保护命令。
- 每次实际执行（Gate 0、pilot）都追加
  `Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`。

## 7. 预期与风险

- 若 H2 成立，增益应主要出现在 A/D（组件一增益最大的是 V，但 V 已较高；复诵更可能保住
  A/D 的几何）。若只在 V 改善而 A/D 退化，按 P4/P5 与逐维报告如实判 NO-GO。
- 主要风险：5% 梯度预算可能只是轻微正则化，效果落在噪声内；或 shuf 负控制同样无害，
  使 P3 不成立。两种都按预注册判 NO-GO，不追加调参。
- 本候选不声称能超过 E0\*；pilot 仅相对匹配控制与负控制判定是否值得进入 seeds 1/2 与五折。
