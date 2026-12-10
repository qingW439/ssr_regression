# CANDIDATE METHOD STATUS（2026-12-10 更新）

## GaussianMatch — CORE_ALGORITHM_VERIFIED / ADAPTATION_PENDING

- 论文：GaussianMatch: Semi-Supervised Regression with Pseudo-Label Filtering via Multi-View Gaussian Consistency, CVPR 2026, pp.31985–31994（Wang 等）。
- 官方补充材料已下载并提取全文（`gm_supp.txt`，8 页，23,952 字符）。
- 官方仓库 `github.com/pywin/GaussianMatch` 仍为空占位，但**补充材料已包含完整公式与伪代码**，足以独立实现。

### 已核验核心算法（Eq 1–10 + Algorithm 1）
1. 对未标注样本 u_j 生成 K 个弱增强视图，预测 q_j^(k)。
2. 均值 μ_j = (1/K)Σ q_j^(k)（Eq 1）。
3. 原始标准差 σ_j = sqrt((1/K)Σ(q_j^(k)−μ_j)²)（Eq 2）。
4. 自适应方差平滑（Algorithm 1 L7–13）：
   - t≤t_w：β_t = β̄_w；
   - 否则 γ(t)=(t−t_w)/(t_total−t_w)，β_t = max(β̄_w(1−γ(t)), β_min)；
   - 贝叶斯平滑标准差 σ̂_j = sqrt((β_t + ½Σ(q_j^(k)−μ_j)²)/(α0 + K/2 −1))。
5. 高斯相似度 S_j^(k) = exp(−(q_j^(k)−μ_j)²/(2σ̂_j²))（Eq 3）。
6. 掩码 M(u_j)=1 当且仅当 min_k S_j^(k) ≥ τ（Eq 4）。

等价判据（Eq 9–10）：ρ = sqrt(−2 ln τ)，|q_j^(k)−μ_j| ≤ ρ σ̂_j ∀k。

### 已核验训练设置（Appendix D / Table 1 / Table 3–4）
- 损失：MAE；无标签一致性权重 **λ_u = 15**。
- 高斯阈值 **τ = 0.95**（0.90–0.95 最佳）。
- 贝叶斯参数 **β0 = 2e-2**、**α0 = 2**；β warmup **3,000 iterations**。
- 多视图 **K = 8**（K=4/8/16 相近；8 最佳）。
- MixUp（MixMatch 扩展：弱标注 + 弱无标注 + 强无标注）。
- 文本编码器 BERT-Small；**102,400 迭代**、batch 8、AdamW、wd 5e-4、layer decay 0.75、lr 1e-5、max_len 512、预训练。
- 掩码率收敛约 14%。

### 本文适配（待实现，明确记录差异）
- 编码器：RoBERTa-base + 正式 UVR（替换 BERT-Small）。
- 输出：V/A/D 三维（GCF 逐维计算；伪标签为三维均值 μ；掩码默认取各维 AND，可配置）。
- 文本弱增强：token mask/dropout（低概率），强增强：较高概率 mask（原论文为图像增强，文本需适配并记录）。
- 迭代：3200（原 102400）；warmup 按比例缩放 t_w ≈ round(3000/102400×3200) ≈ 94 步（不机械套用 3000）。
- λ_u=15 依据原论文；若三维归一化尺度差异导致量级失衡，将按标签尺度做**等比缩放并记录**，不依据 OOF 调参。
- Readout：96 步 L1（与统一协议一致）。

## SRV-SLSTM — SOURCE_FOUND / IMPLEMENTABLE_WITH_SUBSTITUTIONS

- 论文：Semi-supervised dimensional sentiment analysis with variational autoencoder，Wu et al., Knowledge-Based Systems 2019, 165:30–39，DOI 10.1016/j.knosys.2018.11.018。
- **作者源码已找到**：https://github.com/wuch15/SRV-DSA（`emobank.ipynb` 已全文读取）。
- 实际结构（notebook 证据）：
  - 词向量 300d（GoogleNews word2vec）+ POS `Embedding(47,50)` → concat(350)；
  - **2 层 BiLSTM(100)** → Dropout → **Dense(3)**（V/A/D）；
  - VAE 分支：`LSTM(100)` → concat `[h, outer]` → `z_mean`/`z_log_sigma` → 重参数化 → LSTM 解码器 → 重构输入；
  - 损失：掩码 MAE（仅标注）+ 重构 CE + KL；权重 `[0.5*(1/labeled_ratio), 1.0]`。
- 完整性问题：notebook 缺 `batch_size/latent_dim/epsilon_std/xx/x_train3` 及自定义层 `RecurrentSequential/LSTMDecoderCell` → **不能直接运行**；仓库许可证未知（克隆 TLS 失败）。
- 服务器资产：**GloVe 840B 300d 全文可用**（`third_party/glove/`，替代 GoogleNews word2vec）；**无 POS tagger**（nltk/spacy 未装，需安装或去 POS）。
- 结论：**IMPLEMENTABLE_WITH_DOCUMENTED_SUBSTITUTIONS / ADAPTATION_PENDING**；按任务先完成 CPU 准入分析，不启动 45 个正式单元。
