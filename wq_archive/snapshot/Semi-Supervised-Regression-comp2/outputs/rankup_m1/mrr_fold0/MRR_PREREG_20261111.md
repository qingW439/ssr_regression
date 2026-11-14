# MRR 预注册：Manifold-Regularized Readout（2026-11-11）

**任务**：`RESEARCH_0022`，candidate = MRR。
**阶段**：research / seed0 fold0 有界 pilot。
**状态**：本设计在任何 fold0 折外指标计算之前冻结；之后不得按结果修改 λ、k、图、优化器或判据。

## 1. 要解决的真实问题

失败账本与最近三次闭环给出同一个模式：

- B2（UVR-SimCSE + 纯监督 L1，1600 步）的预测方差被压缩（SD ratio ≈ 0.46–0.58），
  尾部低真值被高估、高真值被低估；D 的 Pearson 最低；
- 任何把无标签目标反传到**编码器**的方案（ARC、Noisy Student、CPMD、DRILL/DDA、QPA、
  RGD、GCR、CDCH、UG-DRO）都出现负迁移或崩溃；
- 输出阶段的**标量校准**（ACC/FIX1）在折间尺度迁移上失败，且上限只有噪声级
  （ΔMAE ≈ −0.0013，CI 跨 0）；
- UVR 表示本身是真实的增益来源，但“在 UVR 特征上再做无标签正则”此前主要是在
  **编码器**上做，代价是破坏回归几何。

因此本候选只改**读出阶段**：冻结 B2 编码器与已训练头，只在 B2 的 768 维隐藏表示上
学习一个低容量、线性、残差式读出；无标签语料只通过一个 **kNN 图上的预测平滑先验**
进入，不造伪标签、不反传编码器、不使用任何无标签 VAD。

## 2. 假设

**H1（主假设）**：在 B2 的隐藏表示上，匹配纯监督残差读出（λ=0）之上再加入无标签
UVR 图的预测平滑项（λ>0），能在 fold0 折外降低 macro MAE（≤ −0.0020）或提高
macro Pearson（≥ +0.0050），且逐维 R² 不出现严重退化。

**H0（竞争解释）**：图平滑项没有增量；任何相对 B2 的变化都来自有标签残差拟合，
或图项只是把预测进一步压向局部均值。若 H0 成立，则关闭“冻结编码器 + 图正则读出”
这一族，不再换图/核/λ 名称重复。

**机制边界**：MRR 不使用无标签文本的伪 VAD，也不更新编码器；它检验的是
“无标签语料提供的**局部几何**能否在读出阶段稳定修正 B2 的残差”，而不是
“无标签语料能否提供新标签”。

## 3. 数据与隔离

| 项 | 规定 |
|---|---|
| 有标签 | `data/emobank_processed/lb500_s0/train_lb.parquet`，500 条 |
| 训练折 | folds 1–4，共 400 条；只用其标签 |
| 折外 | fold0，100 条；标签只在预测冻结后计算指标 |
| 无标签 | `lb500_s0/train_ulb.parquet`，7,562 条；只用 text/id，无 VAD |
| 图节点 | 400 条训练标签 + 7,562 条无标签；**不含 fold0 折外文本** |
| DEV/TEST | 不读 |
| 选择 | 不看 fold0 标签选任何超参；不跑 seeds 1/2，不跑其他 fold |

## 4. 表示与图（固定，不扫参）

### 4.1 B2 隐藏表示

对每个 fold \(f\in\{0,\dots,4\}\)，加载
`outputs/simcse_e0/seed0_fold{f}/base.pth`（1600 步 B2 base），在 eval 模式下取

\[
z_f(x)=\mathrm{GELU}(W_0\,\mathrm{meanpool}(\mathrm{RoBERTa}_f(x))+b_0),
\]

即 B2 头 `head[0]` 后、最终线性层前的 768 维激活；B2 预测为 \(p_f=\mathrm{head}_2(z_f)\)。
已用 fold0 前 5 条样本验证：该式与 `sup_predictions.parquet` 的 `p_*` 最大差 1.2e-7。

每个 fold 的 \(z\) 用**该 fold 模型在 7,562 条无标签文本上的均值/标准差**做逐维
z-score（只使用无标签特征，不使用标签）；这样五个 fold 模型的隐藏尺度可比。

### 4.2 图

- 节点特征：冻结 `pretrained/roberta-base-simcse` 的 mean-pool、L2 归一化向量；
- 节点：400 条训练标签 + 7,562 条无标签；
- 边：余弦相似度 \(k=10\) 的 kNN，二值权重，对称化；
- 归一化拉普拉斯 \(\mathcal L=I-D^{-1/2}WD^{-1/2}\)；
- 图损失 \(G(P)=\frac{1}{n}\mathrm{tr}(P^\top \mathcal L P)\)，\(P\in\mathbb R^{n\times3}\) 为修正后预测；
- \(k=10\) 固定，不扫描。

## 5. 读出（唯一变量）

B2 的最终线性层保持冻结。新学一个残差

\[
r(x)=W z(x)+b,\qquad \hat p(x)=\mathrm{clip}(p_{B2}(x)+r(x),0,1),
\]

其中 \(W\in\mathbb R^{3\times768}\)，\(b\in\mathbb R^3\)，初始化 \(W=0,b=0\)，因此 step 0
逐位等于 B2。

目标：

\[
L=\frac{1}{400}\sum_{i\in\text{fold }1\!-\!4}\|r(x_i)-(y_i-p_{B2}(x_i))\|_1
+\lambda\,G(P)+\frac{\mu}{2}\|W\|_2^2,
\]

- \(P\) 由 400 个训练节点 + 7,562 个无标签节点的 \(p_{B2}+r\) 拼接；
- 无标签节点只用 fold0 模型的 \(z,p\)（无标签，不涉及 fold0 标签）；
- \(\lambda=0.1\)，\(\mu=10^{-4}\)，固定；
- 全批量 Adam，1500 步，lr=0.01，无 early stopping、无 dropout、无数据顺序随机性；
- 只在 400 条训练标签上计算监督项；fold0 折外标签不进入任何拟合。

### 5.1 臂

| 臂 | 说明 |
|---|---|
| C0 | B2 base 原预测，不训练 |
| C1 | 匹配纯监督 Control：同 \(z\)、同残差头、同初始化/步数/优化器，\(\lambda=0\) |
| C2 | 候选：\(\lambda=0.1\)，400 训练节点 + 7,562 无标签节点图 |
| C3 | 负控制：同一 \(\lambda=0.1\)，但把图的节点顺序随机置换（保度、毁局部几何） |
| C4 | 无标签消融：只用 400 个训练节点的图（无无标签节点），\(\lambda=0.1\) |

主比较是 **C2 vs C1**（隔离图项）；C2 vs C0 与 C3/C4 是解释性诊断。

## 6. 预注册判据（不按结果修改）

主指标：macro MAE（V/A/D 等权，×4 到 1–5 尺度）。

`GO_CANDIDATE` 当且仅当 **C2 vs C1** 满足：

1. `delta_mae <= -0.0020`；或
2. `delta_pearson >= +0.0050` 且 `min_per_dim_r2 >= -0.10`；

并且满足非劣于 B2 的护栏：

3. `C2 macro MAE <= C0 macro MAE + 0.0020`。

否则 `NO-GO`。护栏 3 防止“只赢过匹配控制、却输给 B2”的伪候选；它不改变主判据
的方向，只是在主判据通过时增加一个必要的可用性条件。同时报告：逐维 MAE/Pearson/
CCC/R²、SD ratio、bias、配对 bootstrap 95% CI（B=10000）、符号检验、C0/C3/C4 对照。

**解释规则（预先固定）**：

- 若 C2 通过但 C3 也通过且幅度相近 → 图项不是几何信息，结论降级为“非几何正则”；
- 若 C2 通过但 C4 与 C2 相近 → 增益不依赖无标签池，不能声称无标签增量；
- 若 C2 只在某一维改善且其他维退化超阈值 → 按 §4 附加硬性要求判 NO-GO；
- 不因结果回调 λ、k、图类型、优化器步数或判据。

## 7. 停止规则

无论 C2 正负，本轮只跑 seed0 fold0：不跑 seeds 1/2、不跑五折、不扫 λ/k/图/优化器、
不换残差头形式、不做“只修 D”或“只修 A”的事后挑选。若 NO-GO，关闭
“冻结编码器 + 图正则读出”这一族，下一候选必须换独立信息源或独立阶段。

## 8. 预期失败模式

- 跨 fold 的隐藏表示仍有尺度差，400 条 OOF 残差不能迁移到 fold0；
- 图平滑把预测进一步压向局部均值，SD ratio 更低、MAE 更差；
- 无标签图与有标签残差无关，C2≈C1；
- 残差头只学到一个全局偏置/斜率，图项被监督项淹没。

## 9. 产物

本地：`work/m1_failure/MRR_PREREG_20261111.md`、`MRR_20261111.md`、
`MRR_metrics.json`、`MRR_run_config.json`、`MRR_predictions.parquet`、
`MRR_graph_diag.json`。

远端：`outputs/rankup_m1/mrr_fold0/`（脚本、特征、图、预测、指标、RUN_DONE）。

run_history：追加 `R20261111-RESEARCH0022-MRR` 到
`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`。

预注册配置哈希在特征提取后、fold0 指标计算前写入 `MRR_run_config.json`；本文件不因结果修改。
