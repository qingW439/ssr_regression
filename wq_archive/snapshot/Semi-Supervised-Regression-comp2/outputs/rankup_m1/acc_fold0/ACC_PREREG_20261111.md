# ACC 预注册：Atypicality-Conditional Calibration（2026-11-11）

**任务**：`RESEARCH_0021`，candidate = ACC。
**阶段**：research / seed0 fold0 有界 pilot。
**状态**：本设计在任何 fold0 折外指标计算之前固定；Gate 0 只使用 folds 1–4 的训练标签与无标签文本，不看 fold0 折外标签。

## 1. 要解决的真实问题

M1 失败账本反复指向同一个问题：B2 的 VAD 预测在尾部被压缩，D/A 的 Pearson 最低，低真值被高估、高真值被低估。此前的无标签方案（ARC 排序、Noisy Student、CPMD、DRILL/DDA、QPA、RARU/CPMD 检索、UFA、SNCP、CDCH）要么改变了编码器的回归几何，要么把伪标签的全局偏差再蒸馏一遍；其中输出阶段的全局校准与检索均值都没有稳定增益。

本候选只改**输出/决策阶段**，不改编码器，不引入伪标签梯度：

- 用**无标签语料**估计每个文本的“非典型性”（atypicality），而不是给它造标签；
- 用 400 条折内标签的 OOF 预测拟合一个**低容量、逐维、条件于非典型性**的校准；
- 假设 B2 的压缩在非典型文本上更强，因此密度条件校准可以把尾部拉回，而不牺牲中心样本。

## 2. 假设

**H1（主假设）**：在 B2 的折外预测上，条件压缩斜率随文本非典型性变化；对非典型文本做逐维线性展开（slope > 1 或等价的密度交互）能降低 macro MAE。

**H0（竞争解释）**：B2 的压缩是全局的、与文本密度无关；密度只是一个无信息的样本属性，任何校准增益都应能被密度置换消掉。

**机制边界**：ACC 不使用无标签文本的伪 VAD，只使用无标签文本在冻结 UVR-SimCSE 空间中的密度。因此它检验的是“无标签语料能否提供关于**在哪里**压缩的辅助信息”，而不是“无标签语料能否提供标签”。

## 3. 方法（固定，不扫参）

### 3.1 无标签密度

- 编码器：冻结的 `pretrained/roberta-base-simcse`，mean-pool，L2 归一化；不训练、不更新。
- 无标签语料：`lb500_s0/train_ulb.parquet`，7,562 条；与 500 条有标签文本 id 无交集。
- 对每个有标签文本 \(x_i\)，取与无标签池余弦距离最近的 \(k=50\) 条，定义
  \[
  \delta_i=\frac{1}{50}\sum_{j\in \mathcal N_{50}(x_i)} \left(1-\cos(h_i,h_j)\right).
  \]
  \(\delta_i\) 越大表示文本在无标签语料中越“非典型”。
- 在 500 条有标签文本上 z-score 得 \(z_i\)。密度计算不使用任何 VAD 标签。

### 3.2 逐维校准器

对每个维度 \(d\in\{V,A,D\}\)，在 400 条折内训练样本的 B2 OOF 预测上拟合

\[
\hat y_d = a_d + b_d p_d + c_d z + e_d\,(p_d z),
\]

其中 \(p_d\) 是 B2 的折外预测，\(z\) 是密度 z-score。输出裁剪到 \([0,1]\)。

**为什么用 folds 1–4 的 OOF 而不是 fold0 模型在 400 条训练样本上的 in-sample 预测**：in-sample 预测的 MAE 只有 0.028，校准器会拟合到严重的过拟合残差；folds 1–4 的每条预测都来自未见过该样本的 B2 模型，是合法的折外校准数据。它们都是 fold0 的 400 条训练样本，不含 fold0 折外标签。

### 3.3 对照

**匹配纯监督 Control = 同一 B2 base 的 fold0 折外预测，不做任何校准。** B2 配方：UVR-SimCSE、seed0、1600 步、bs64、lr1e-4、wd0.01、L1；与历史 B2 base 逐位一致（fold0 MAE 0.151865）。

### 3.4 负控制

- 把密度 \(z\) 在 500 条文本上随机置换 100 次（固定 seed 20261111），每次重新拟合同样的校准器并评估；
- 若 ACC 的增益在密度置换后仍存在，则增益不是来自无标签密度；
- 若 ACC 的 MAE 落在置换零分布内，则 H1 不成立。

## 4. 判据（预注册，不按结果修改）

主指标：macro MAE（V/A/D 等权，×4 到 1–5 尺度）。

`GO_CANDIDATE` 当且仅当：

1. `delta_mae = candidate - control <= -0.0020`；或
2. `delta_pearson >= +0.0050` 且 `min_per_dim_r2 >= -0.10`。

否则 `NO-GO`。同时报告：逐维 MAE/Pearson/CCC/R²、配对 bootstrap 95% CI、符号检验、密度置换零分布。**不因为结果回调阈值，不扫 k、正则化、裁剪范围、校准器形式。**

## 5. 范围与隔离

- 只评估 seed0 fold0 的 100 条折外样本；不跑 seeds 1/2，不跑五折。
- 不读 DEV/TEST；fold0 折外标签只在预测冻结后计算指标。
- 不训练新编码器，不改 B2 权重；候选只改输出校准。
- 所有远端 GPU 命令在 Supervisor 持锁下运行；不重复加锁。
- run_history 追加到 `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`。

## 6. 预期失败模式

- 密度与压缩无关，校准器学到的只是折间尺度差；
- 折间 OOF 到 fold0 的校准不可迁移；
- 校准展开 V/A 的方差但破坏 MAE；
- D 的小幅改善不足以抵消 V/A 的退化。

## 7. 预注册哈希

运行配置与输入文件哈希见 `work/m1_failure/ACC_run_config.json`。
