# SRV-SLSTM IMPLEMENTATION & CPU ADMISSION

> 2026-12-10 20:45。独立 PyTorch 实现（不复制作者源码，许可证未知）。

## 1. 补齐的原始定义（核实/决策）

| 项 | 决策 | 依据 |
|---|---|---|
| `z_log_sigma` | **log 方差**（log σ²） | 原 KL 公式 `-0.5(1+log σ²−μ²−σ²)` 与采样 `exp(·/2)` 一致 |
| `xx` / `x_train3` | `xx`=词 id 序列；`x_train3`=标注掩码（1 标注/0 无标注） | 原 `myloss = mean(x_train3*|pred−y|)` |
| `RecurrentSequential`/`LSTMDecoderCell` | 条件 LSTM 解码器：`z → h0,c0`，输入=词+POS 拼接嵌入（teacher forcing），`Linear(100,V)` | 原 `decoder(z)` → `TimeDistributed(Dense(vocab,softmax))` |
| `batch_size` | 16 | 原未定义；与统一协议一致，记录 |
| `latent_dim` | 32 | 原未定义；合理预冻结值，记录 |
| `epsilon_std` | 1.0（标准重参数化） | 原未定义；标准 VAE 设置 |
| 重构目标 | 词 id 序列（非 pad 位置）CE | 原 `categorical_crossentropy(x, x_decoded_mean)`；用 class-index CE 避免稠密 one-hot |
| `labeled_ratio` / 权重 | `labeled_ratio = n_labeled/3200`；`sup_weight = 0.5/labeled_ratio` | 原 `loss_weights=[0.5*(1/labeled_ratio),1.0]`；按预算适配并记录 |

## 2. 实现

- `src/matched/train_srv_slstm.py`：
  - 词嵌入 GloVe-840B 300d（替代 GoogleNews word2vec）+ POS `Embedding(43,50)` → concat 350；
  - **2 层 BiLSTM(100)** → Dropout(0.5) → **Dense(3)**；
  - **VAE**：LSTM(100) → concat[h, outer] → `z_mean`/`z_logvar` → 重参数化 → 条件 LSTM 解码器 → 词表 logits；
  - 损失：`sup_w * 掩码MAE(标注) + CE(重构,非pad) + KL`；
  - RMSprop lr=1e-3；3200 步；batch 16；maxlen 70；readout 96 步 L1（lr 1e-4）。
- `tools/build_srv_vocab.py`：由全部 labeled parquet + 6000 无标签池构建词表（min_count=2，11,470 词），GloVe 300d 填充，OOV=U(−0.1,0.1)，PADDING=0。

## 3. CPU 准入清单（已通过）

- [x] GloVe 词向量加载（11,470×300）
- [x] NLTK POS 标注（43 标签）
- [x] 文本/POS 对齐 + padding/OOV
- [x] VAD 三维输出（base/readout 均 3 维）
- [x] VAE 潜变量采样 + 条件解码 + 重构
- [x] CE + KL 计算（训练损失有限）
- [x] 标注样本 MAE 掩码（sup_weight=8.0@250）
- [x] 无标签样本 mask=0，不参与真实标签监督
- [x] 标注+无标签联合 batch
- [x] 各分支梯度（backward 成功、clip）
- [x] 短程 CPU 训练（2 步）
- [x] OOF/result.json/权重保存接口

## 3.5 针对性核查（2026-12-10 20:56，已修正并通过）

1. **sup_w 数学关系**：原式 `0.5*(1/labeled_ratio)*mean_all(mask*|p−y|)`。由于 `mean_all(mask*|p−y|) = labeled_ratio * MAE_labeled`（labeled_ratio 抵消），等价监督项为 **`0.5*MAE_labeled`**。本实现掩码 MAE 按 labeled 归一化，故 **`sup_w=0.5`**（此前 `0.5/labeled_ratio` 重复计入了稀释因子，已修正）。
2. **情绪条件机制**：`hcat = concat(vctx, outer)` → `z_mean/z_logvar`，故无标签重构 CE 的梯度确实回传到 emotion head。梯度测试：`head.weight.grad_norm = 1.7e-4`（非零），`z_mean = 1.9e-3`，`dec_out = 0.177`。
3. **词表泄漏修正**：改为**每折仅用 `tr` + 无标签池**构建词表（min_count=2），不再使用含外层留出的并集；GloVe 向量按词从并集矩阵索引（向量本身不含标签）。base.pth 由 22MB 降至 16MB，印证词表变小。
4. **数值尺度**：2 步烟测 base 1.72/readout 1.23 属随机初始化量级；正式 3200 步 OOF 目标 ~0.15–0.25（1–5×4 尺度），GPU 准入时核验。

## 4. 状态

**IMPLEMENTED / CPU_ADMISSION_PASSED**。待主队列 135 单元完成后：
1. GPU 显存/成本检查；
2. 短程 GPU 准入（数值稳定、VAE/CE/KL/掩码分支）；
3. 通过后执行 250/500/1000 × 3 seeds × 5 folds 共 45 单元。
