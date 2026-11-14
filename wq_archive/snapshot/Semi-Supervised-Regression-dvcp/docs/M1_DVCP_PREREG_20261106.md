# M1 DVCP 预注册：Dual-View Corpus Pooling（2026-11-06 03:50 +08:00 冻结）

> 本文件在 DVCP 的任何 Gate-0 统计或 GPU 训练之前写入并提交。之后不得根据结果修改
> 阈值、特征定义、训练配方或停止规则。修订必须另起文件并标注“事后修订”。
>
> 任务：RESEARCH_0019。只执行这一个新候选；不读 DEV/TEST；不覆盖任何历史模型、
> 基线、预测或 checkpoint；不重新扫 ARC 权重/学习率。

## 0. 候选一句话

把标准 attention-mask mean-pool 的 SimCSE 句向量与一个**只用 6,657 条无标签
EmoBank 句子估计的 token-IDF 加权 pooling 视图**拼接起来，作为同一个回归头的
两视图输入；匹配纯监督 Control 把第二个视图替换为 mean 视图的副本（架构、容量、
初始化、数据顺序、步数完全相同），负控制把 IDF 权重在已观测词表上随机置换。

## 1. 假设与机制

Mean pooling 把 affect-bearing 的实词与高频功能词按相同权重平均，功能词会稀释
句级 VAD 信号。无标签语料的 document frequency 给出一个**与 VAD 标签无关**的
token 显著性先验：低频实词权重高、高频功能词权重低。把 IDF 加权 pooling 作为
第二个视图拼接，回归头可以学习“mean 视图 + 内容词视图”的线性组合；如果该视图
不含额外信息，头可以把它忽略，因此机制上比“把正则项加到 encoder 上”更保守。

预注册的可检验预测：

1. `dvc` 的 Student Raw Macro-MAE 比 `ctrl` 至少低 **0.0020**；
2. `dvc` 的 Student Raw Macro-CCC 比 `ctrl` 至少高 **0.0050**，且配对 bootstrap
   95% CI 下界 > 0；
3. 该增益不能由“任意非均匀权重”解释：`dvc` 必须优于频率置换负控制 `perm`；
4. 该增益不能由“只用 400 条有标签文本也能估出的 IDF”解释：`dvc` 必须优于
   `lbidf`（仅用 400 条 fit 文本估计 IDF 的同一双视图模型）。

只有 1–4 全部满足，才认为“无标签语料的频率结构”提供了增量。

## 2. 与已否决路线的边界

DVCP **不是**：

- ARC/RankUp/ORDRANK：没有排序、pair、pseudo-rank 或 ranking loss；
- JACF/P0/ACLDP/CPPL/PLQ/自训练：没有 teacher、pseudo-label、label transfer；
- LAWS/ZSL/LexRank/FTR/ZSPA：没有外部词典、seed words、zero-shot 形容词探针；
- DAWS/CxT/ASC：没有文档上下文、相邻句输入或文档标签迁移；
- AMTM/JSR/DAPT/FSCV：没有 MLM、masked-token 目标、对比学习或第二预训练阶段；
- UFA：没有在监督训练中锚定/正则化 encoder 表示；
- VCC/ASC/LRC/VAT/RMSC：没有图、平滑、mixup、输出一致性或 VAD 条件负样本；
- UG-DRO：没有 group DRO、没有 loss 重加权、没有聚类；
- semi-supervised PCA truncation / variance calibration / CCC post-calibration：
  没有 PCA 截断、没有事后方差校准、没有 CCC 校准层；
- APA/RMSC：没有生成或改写有标签文本。

DVCP 的新信息源是**无标签语料的 token document-frequency 表**；新训练信号是
**第二个 token 加权 pooling 视图**。它不改变 L1 目标，不增加无标签前向传播，
不改变 encoder 的监督适配方式。

## 3. 数据与隔离

- 有标签：`/root/autodl-tmp/rankup_project/data/emobank_processed/lb500_s0/train_lb.parquet`，
  500 条；fold0 的 400 条 fit / 100 条 holdout 由冻结 manifest
  `Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json` 决定。
- 无标签语料：`lb500_s{0,1,2}/train_ulb.parquet` 的 id 交集，排序后 6,657 条；
  id 字符串拼接的 sha256 必须等于
  `b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05`。
- IDF 只读 `id`/`text` 列；不读任何 VAD 列，不读 holdout 文本，不读 DEV/TEST。
- Gate-0 的 ridge 探针只使用 400 条 fit 标签；100 条 holdout 标签只在所有预测
  冻结后用于评分。
- 训练脚本不做无标签前向传播；IDF 是预先算好的固定权重表。

## 4. IDF 的精确定义（冻结）

Tokenizer：`pretrained/roberta-base-simcse` 的 fast tokenizer，`truncation=True,
max_length=128, padding=False`。

对 6,657 条无标签文本：

- `df[t]` = 包含 token id `t` 至少一次的句子数（special token 不计）；
- `idf[t] = ln((N+1)/(df[t]+1)) + 1`，`N = 6657`；
- occurrence mean `m = sum_t df[t]*idf[t] / sum_t df[t]`（只对 `df[t]>=1` 的 t）；
- 权重 `w_ulb[t] = clip(idf[t]/m, 0.25, 4.0)`；special token 和未观测 token 权重 1.0。

仅用 400 条 fit 文本的 `lbidf` 用同一公式，`N=400`，`df_lb[t]` 来自这 400 条；
未在 400 条中出现的 token 权重 1.0，再按 400 条的 occurrence mean 归一化并同样
clip 到 [0.25, 4.0]。

频率置换负控制 `perm`：取 `w_ulb` 在已观测非 special token 集合上的值，用
`numpy.random.default_rng(20261109)` 随机置换后赋回同一集合；special token 仍为
1.0。必须验证置换前后排序后的权重多重集完全一致。

Pooling：

- `s_t` = encoder 最后一层 hidden state，`m_t` = attention mask；
- mean 视图 `p_mean = sum_t s_t m_t / sum_t m_t`；
- IDF 视图 `p_view = sum_t s_t m_t w[input_id_t] / sum_t m_t w[input_id_t]`；
- 双视图输入 `[p_mean ; p_view]`，维度 1536。

## 5. 模型与训练配方（冻结，四臂完全相同）

- encoder 初始化：`pretrained/roberta-base-simcse`；
- head：`Linear(1536,768) -> GELU -> Linear(768,3)`，dropout 0.1；
- 四个 arm 的参数量、初始化顺序、batch 顺序、步数完全相同：
  - `ctrl`：`p_view = p_mean`（第二视图是 mean 的副本，等价于 λ_u=0 / 不使用无标签统计）；
  - `dvc`：`p_view = p_idf_ulb`（6,657 条无标签语料 IDF）；
  - `lbidf`：`p_view = p_idf_lb`（仅 400 条 fit 文本 IDF，语料规模特异性控制）；
  - `perm`：`p_view = p_idf_perm`（频率置换负控制）。
- base：1600 步，AdamW lr 1e-4，weight decay 0.01，batch 64，clip 1.0，
  seed 0，DataLoader seed 31000；
- readout：96 步纯监督 L1，AdamW lr 5e-6，batch 16，clip 1.0，DataLoader seed 17000；
- Student Raw = readout 后直接预测；Student Final = 既有 VRR 后处理，仅报告，
  不用于 gate，也不得用 Final 的改善声称训练端增益；
- 不写 478 MB base checkpoint；只记录 model-state hash、预测和统计。

## 6. Gate 0（offline，无 optimizer step）

在 400 条 fit 文本上做固定 5-fold 内部 CV（`KFold(shuffle=True,
random_state=20261109)`）。每折只在训练部分 fit `StandardScaler`，用
`RidgeCV(alphas=np.logspace(-2,3,11))`，在验证部分预测；合并 400 条 OOF，
按 ×4 原始尺度计算 Macro-MAE/CCC/R²。特征集：

- `mean`：768 维 mean pooling；
- `dual_dvc`：`[mean ; idf_ulb]`；
- `dual_lbidf`：`[mean ; idf_lb]`；
- `dual_perm`：`[mean ; idf_perm]`；
- `idf_only`：768 维 IDF pooling（只报告）。

所有检查必须通过，否则 **NO-GO，不启动任何 GPU 训练**：

- **G0.1 语料完整性**：6,657 条、ids sha256 匹配、fit 400 / holdout 100、
  unlabeled 与 labelled 无重叠、文本均为字符串。
- **G0.2 视图 sanity**：所有权重有限且 ∈[0.25,4.0]；special=1.0；`perm` 与
  `dvc` 的权重多重集一致；400 条 fit 上平均 `sum(w)/n_tokens ∈ [0.55,0.95]`；
  `cos(p_mean, p_idf_ulb)` 的均值 ∈ [0.80,0.995]。
- **G0.3 标签隔离**：IDF 只由 text 估计；Gate-0 探针只用 400 条 fit 标签；
  未读 holdout/DEV/TEST。
- **G0.4 判别信号**：`dual_dvc` OOF Macro-MAE ≤ `mean` OOF Macro-MAE + 0.0010，
  且 `dual_dvc` OOF Macro-MAE ≤ `dual_perm` OOF Macro-MAE − 0.0005。
- **G0.5 语料规模必要性**：`dual_dvc` OOF Macro-MAE ≤ `dual_lbidf` OOF Macro-MAE
  + 0.0005，或 `dual_dvc` OOF Macro-CCC ≥ `dual_lbidf` OOF Macro-CCC + 0.0030。

## 7. Gate 1（seed0 / fold0 有界 pilot）

评分：100 条 fold0 holdout，Student Raw Macro 指标；配对 bootstrap 按 holdout
样本重采样，B=10000，seed 20261106。

- **P1**：`dvc − ctrl` 的 Raw Macro-MAE ≤ **−0.0020**（点估计；CI 必须报告）。
- **P2**：`dvc − ctrl` 的 Raw Macro-CCC ≥ **+0.0050**，且 95% CI 下界 > 0。
- **P3**：`dvc − perm` 的 Raw Macro-MAE ≤ −0.0010 **或** Raw Macro-CCC ≥ +0.0030。
- **P4**：`dvc − lbidf` 的 Raw Macro-MAE ≤ −0.0010 **或** Raw Macro-CCC ≥ +0.0030。
- **P5**：`dvc` 任一维 Raw R² ≥ −0.10；任一维 SD-ratio 相对 `ctrl` 的下降 ≤ 0.03。
- **P6**：`dvc` Raw Macro-R² ≥ `ctrl` Raw Macro-R² − 0.0100。

P1–P6 全部通过 => `GO_CANDIDATE`；否则 `NO-GO`。不做 seeds 1/2、不做五折、
不调 IDF 温度/clip/权重、不调 lr/步数/batch/pooling 方式。Gate 1 失败后不“救”。

## 8. 停止与资源规则

- Gate 0 失败：立即停止，不启动 GPU 训练，记录 NO-GO 原因。
- Gate 1 失败：立即停止，不再跑其他折/种子/变体。
- 当前 Supervisor 持有 `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`；
  Worker 不重复获取该锁，直接运行受保护的 GPU 命令。
- `/root/autodl-tmp` 只剩约 1 GB：不写 478 MB checkpoint；若 free < 300 MB 立即停止。
- 每次 Gate-0/训练/汇总都追加
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`，
  含 id、时间、命令/config hash、状态、退出码、指标、产物绝对路径。

## 9. 产物

- 预注册：`docs/M1_DVCP_PREREG_20261106.md`（本文件）
- IDF：`outputs/dvcp/idf/idf.npz`、`outputs/dvcp/idf/idf_stats.json`
- Gate 0：`outputs/dvcp/gate0/gate0.json`、`outputs/dvcp/gate0/gate0_features.npz`
- Pilot：`outputs/dvcp/seed0_fold0/{ctrl,dvc,lbidf,perm}/...`
- 汇总：`outputs/dvcp/dvcp_summary.json`
- 结果：`docs/M1_DVCP_RESULT_20261106.md`
- 历史：`Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`

## 10. 已知限制（预注册时写明）

- 100 条 holdout 的配对 bootstrap 对 0.002 MAE / 0.005 CCC 的效应检验功效有限；
  因此 Gate 1 是**有界 pilot 的证据门槛**，不是最终 M1 判定。
- DVCP 只改变 readout 的输入视图，不改变 L1 目标；如果 IDF 视图与 mean 高度
  冗余（Gate 0 G0.2 的 cosine 上限）或 ridge 探针无增量（G0.4/G0.5），候选在
  Gate 0 即被关闭。
- 本候选不声称对 DEV/TEST 有效；不读 DEV/TEST。
