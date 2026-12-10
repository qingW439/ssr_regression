# SRV-SLSTM ADMISSION & FEASIBILITY

> 2026-12-10 20:30。基于作者仓库 `github.com/wuch15/SRV-DSA` 的 `emobank.ipynb` 实际内容（已全文读取）。

## 1. 作者源码实际结构（emobank.ipynb）

- 数据：`emobank_right.json`，每条 = [words, POS tags, [V,A,D]]。
- 词向量：GoogleNews-vectors-negative300（300d word2vec）；OOV 用 U(-0.1,0.1) 随机初始化；PADDING=0。
- POS：`pos_dict`，`Embedding(47, 50)`，dropout 0.5。
- 主回归网络：
  - `Embedding(vocab, 300, weights=word2vec)` → Dropout 0.5；
  - POS `Embedding(47,50)` → Dropout 0.5；
  - concat(word 300, POS 50) = 350；
  - **Bidirectional(LSTM(100, return_sequences=True))** → **Bidirectional(LSTM(100))**（2 层 BiLSTM）→ Dropout 0.5 → **Dense(3)** = `outer`（V/A/D）。
- VAE 分支：
  - `h = LSTM(100)(merged)`；
  - `h_merge = concat([h, outer])`；
  - `z_mean = Dense(latent_dim)`、`z_log_sigma = Dense(latent_dim)`；
  - 重参数化 `z = z_mean + exp(z_log_sigma/2) * ε`（ε~N(0,ε_std)）；
  - `RecurrentSequential` + `LSTMDecoderCell(100)` 解码 → `TimeDistributed(Dense(vocab, softmax))` 重构输入。
- 损失：
  - 监督：`myloss = mean(mask * |pred − y|)`（mask=1 仅标注样本）→ 掩码 MAE；
  - VAE：`xent_loss(重构 CE) + kl_loss(-0.5·mean(1+z_log_sigma−z_mean²−exp(z_log_sigma)))`；
  - 权重：`loss_weights=[0.5*(1/labeled_ratio), 1.0]`（labeled_ratio=0.2 时监督权重 2.5）。
- 优化器 rmsprop；50 epochs；early stopping patience 10。

## 2. 源码完整性 / 许可证

- **notebook 不完整**：`batch_size`、`latent_dim`、`epsilon_std`、`xx`、`x_train3`、`train_item0` 未定义；`RecurrentSequential`、`LSTMDecoderCell`、`metrics` 为未提供的自定义/旧版 Keras 组件。**不能直接运行**。
- 仓库克隆因 TLS 失败，未看到 LICENSE 文件 → **许可证状态未知**。
- 按任务要求：不复制/重发布源码，依据论文与公开算法**独立实现**，记录来源。

## 3. 服务器资产可用性（实测）

| 需要 | 现状 |
|---|---|
| 词向量 300d | GoogleNews word2vec **无**；**GloVe 840B.300d 全文在 `third_party/glove/glove.840B.300d.txt`（5.3GB）**，可作 300d 替代并记录 |
| POS tagger | nltk/spacy **未安装**；可 pip 安装 nltk + averaged_perceptron_tagger，或丢弃 POS 分支并记录 |
| 框架 | torch 2.4.1（VAE 解码器可用 LSTM 自行实现） |
| 数据协议 | 新协议 `BudgetProtocol`（250/500/1000，3 seeds×5 folds）可直接复用 |

## 4. 可行性结论

**IMPLEMENTABLE_WITH_DOCUMENTED_SUBSTITUTIONS / ADAPTATION_PENDING**

- 核心网络（2 层 BiLSTM + POS/词向量拼接 + VAE 分支 + 掩码 MAE）**定义完整，可实现**。
- 需替换/补充并明确记录：
  1. 词向量：GoogleNews word2vec → **GloVe 840B 300d**（同为 300d；记录来源差异）。
  2. POS：安装 nltk 词性标注，或去掉 POS 分支（记录）。
  3. 解码器：自实现 LSTM decoder（替代旧 Keras `RecurrentSequential/LSTMDecoderCell`）。
  4. 训练：50 epochs/随机 90-10 → **3200 步 + BudgetProtocol 5 折**；batch 16；损失权重按 labeled_ratio 适配。
- 许可证未知 → 独立实现，不复制源码。

## 5. 本轮处置

- 按任务：**先完成 CPU 侧准入与可行性分析，不启动 45 个正式单元**。
- 待主队列 135 单元完成并出正式表后，再决定是否补 SRV-SLSTM（需先安装 nltk 或确认去 POS 方案）。
