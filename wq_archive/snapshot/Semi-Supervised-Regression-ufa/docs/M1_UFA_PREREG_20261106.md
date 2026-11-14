# M1 UFA 预注册：Unlabeled Feature Anchoring（冻结于 2026-11-06，任何 UFA 指标产生之前）

## 0. 一句话假设

1600 步纯监督拟合在 400 条标签上严重过拟合（fold0 train macro-MAE 0.0070 vs holdout 0.0380，均为
归一化尺度），同时把 label-free SimCSE 的表示几乎整体转走：在 2000 条无标签句上，
`cos(z_SimCSE, z_base.pth)` 均值仅 **0.150**，pooled 特征范数从 **17.36 塌到 5.40**。
**UFA 假设：在 1600 步监督拟合期间，用 6657 条无标签句把编码器的 pooled 表示锚定到其冻结的
SimCSE 表示，可以保留可泛化的 label-free 几何，从而降低 OOF MAE / 提高 CCC；锚定过强则会欠拟合。**
本候选只检验这一个假设，不做 λ / lr / steps 扫描。

## 1. 与既有路线的区别（预注册时写定）

- 不是 ARC/RankUp/ORDRANK：无排序、无 pair logits、无 pseudo-rank。
- 不是 P0/JACF/ACLDP/CPPL/BC：无 teacher、无伪标签、无 kNN 标签迁移。
- 不是 DAPT/AMTM/JSR/ASC：无 MLM、无 token 重建、无对比 InfoNCE、无相邻句正样本。
- 不是 LAWS/LexRank/ZSL/ZSPA/FTR：不使用 NRC-VAD 或任何外部词表。
- 不是 GCLSS/谱方法/FGRC：不是图上的调和延拓，也不是“预测差–特征差”的关系一致性；
  UFA 是**逐句表示锚定**（representation anchoring / anti-drift regularizer），约束的是编码器对
  每条无标签句子的**绝对** pooled 表示，不含预测、不含成对关系、不含标签。
- 不是 APA：不生成、不增广文本，不改变训练集大小。
- 不是 REPCON/RMSC/VAT：不是输出一致性/平滑性；UFA 的约束对象是**输入表示**与一个**冻结参考**的对应关系。
- 不是 variance calibration / 全局 γ：不缩放预测，不改变输出方差。

## 2. 数据与标签隔离

| 项 | 规定 |
|---|---|
| 标注预算 | lb=500，seed0；只用该 seed 的 400 条 fold-train 标签 |
| 划分 | `Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json`，fold 0，holdout 100 条 |
| 无标签 | 三个 seed 的 `train_ulb` 交集，6657 条，id 集合 sha256 `b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05` |
| 参考表示 z0 | 冻结 `pretrained/roberta-base-simcse` 对 6657 条无标签句的 mean-pooled 表示；不含任何 EmoBank 标签 |
| 禁止 | 不读 DEV、不读 TEST；holdout 标签只用于最终指标；不用 holdout 文本/标签做锚定、选型或早停 |

## 3. 方法（全部超参在运行前冻结）

- 初始化：`pretrained/roberta-base-simcse`（component-1 的 GO 资产），三个 arm 完全相同。
- 监督目标：L1，1600 步，batch 64，AdamW lr 1e-4，wd 0.01，clip 1.0；
  数据顺序 generator seed `31000 + 100*data_seed + fold`（与 APA/comp2 一致）。
- 无标签流：6657 条按 batch 64 循环，generator seed `51000`；三个 arm 使用同一顺序（ctrl 不 forward）。
- 锚定项：`L_anchor = mean_i (1 - cos(z_u_i, z0_u_i))`，z_u 为当前编码器对无标签 batch 的 mean-pooled
  表示（可导），z0 为冻结参考（常数）。`L = L1 + λ * L_anchor`。
- **λ = 0.05**。依据：在历史 `base.pth` 末端状态上，λ=1 时锚定项对编码器的梯度范数是监督 L1 的
  4.80 倍；λ=0.05 对应 **≈24%** 的编码器梯度预算（Gate 0 复核），在初始化时为 0、随漂移平滑增长，
  不会在起点主导。该 λ 不按 pilot 结果调整。
- `ctrl`：同架构、同初始化、同 1600 步、同 readout，`λ=0`，不做任何无标签 forward（匹配纯监督 Control）。
- `shuf`（负控制）：同 λ、同 loss、同 batch、同计算量，但 z0 按固定置换 π 跨句打乱
  （π = `numpy.random.default_rng(777).permutation(6657)`，强制无不动点）。逐句对应信息被破坏，
  但参考表示的边缘分布与锚定损失量级保持不变。
- Readout：三个 arm 完全相同——在 400 条 fold-train 标签上再做 96 步纯监督 L1，lr 5e-6，batch 16，
  generator seed `17000 + fold`；随后套用既有的 VRR 推理后处理（kNN 校准 + ulb 统计 + eval_scale 1.2）。
  报告 **Student Raw**（`raw_*`，训练端判据）与 **Student Final**（`vrr_*`，仅报告）。

## 4. Gate 0（离线，无优化器步；全部通过才进入 pilot）

- **G0.1 参考完整性**：z0 形状 (6657,768)、全有限；id 顺序与重新读取的交集完全一致；语料 sha256 匹配；
  z0 的 mean pairwise cosine 记录在案（实测 ≈0.085，用于证明参考非退化）。
- **G0.2 梯度预算**：在历史 `base.pth` 状态上计算 `r = λ * ||g_anchor,enc|| / ||g_sup,enc||`（λ=0.05）；
  要求 `r ∈ [0.05, 0.50]`。若 r < 0.05，锚定项可忽略；若 r > 0.50，锚定在末端主导（欠拟合风险），
  两者都按预注册 NO-GO，不允许改 λ 重试。
- **G0.3 负控制匹配**：置换 π 无不动点；在 `base.pth` 状态上 `|L_anchor(shuf) - L_anchor(ufa)| / L_anchor(ufa) ≤ 0.05`，
  即负控制与候选的锚定损失量级匹配、只破坏对应关系。
- **G0.4 标签隔离**：Gate 0 只在 400 条 fold-train 标签上取一个监督梯度用于 G0.2；不读 holdout 标签/文本，
  不读 DEV/TEST；z0 不含标签。

任一失败 → 立即 NO-GO，不训练任何 arm，不写模型。

## 5. Pilot（seed0 / fold0，n=100，Student Raw 为主）

固定判据（不按结果回调）：

- **P1（MAE）**：`ufa - ctrl` 的 macro dMAE ≤ **-0.0020**，且 paired bootstrap（按 holdout 样本重采样，
  B=10000）95% CI 上界 **< 0**。
- **P2（CCC）**：`ufa - ctrl` 的 macro dCCC ≥ **+0.0050**，且 95% CI 下界 **> 0**。
- **P3（机制）**：`ufa - shuf` 的 dMAE ≤ **-0.0010** 或 dCCC ≥ **+0.0030**。
- **P4（逐维）**：V/A/D 任一维 R² ≥ -0.10。
- **P5（离散度）**：V/A/D 任一维 SD-ratio 相对 ctrl 的下降 ≤ 0.03。

**五项全部通过 = GO_CANDIDATE；任一失败 = NO-GO。** 不跑 seeds 1/2，不跑五折，不做 λ/步数/学习率/
置换种子的补救或扫描。Student Final（vrr）与逐维指标全部报告，但不得用 Student Final 的改善声称训练端增益。

## 6. 功效声明（预注册）

n=100 的 paired bootstrap 对 0.002 MAE 的检验功效很低：APA 的 95% CI 半宽约 0.0064。因此本 pilot 是
**筛选（screen）而非确证**；一个 GO_CANDIDATE 只表示“方向与机制支持、值得进入 seed1/2 与五折确证”，
不等于通过 ADMISSION_V2 §4 的最终 M1。反之，若 P1 的 CI 明显跨 0 但点估计为负，仍按预注册判 NO-GO，
并在结果文档中明确记录“not promoted due to underpowered pilot”，不得改判为 GO。

## 7. 产物与历史

- 新工作树：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-ufa`，分支 `m1/ufa`（从 8cd2a34）。
- 只写新目录 `outputs/ufa/`；不覆盖任何历史 checkpoint / prediction / baseline。
- 每次实验（Gate 0、pilot、finalize）向
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  追加一条 JSON（flock 保护），含 id、时间、命令/配置哈希、状态、退出码、指标、产物绝对路径。
- 远端 GPU 命令在 Supervisor 已持有的 `supervisor_gpu.lock` 保护下直接运行；Worker 不重复获取该锁。
- 本文件与脚本先提交，再产生任何 UFA 指标；结果文档另写 `docs/M1_UFA_RESULT_20261106.md`。
