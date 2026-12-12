<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# AAN

## 1. 方法来源
原方法：Zhu et al., ACL 2019, Adversarial Attention Modeling for Multi-dimensional Emotion Regression（仓库记录链接 `https://aclanthology.org/P19-1045/`）。公开参考实现仅为 notebook `sriyash421/Adversarial-Attention`（2D、V/A、非官方）。**正式 45 个 AAN 单元实际使用的是 `src/external/aan_pairwise.py` 的 pairwise word2vec 适配，而不是 `src/baselines/train_aan.py` 的 RoBERTa 版本。**

## 2. 原始方法核心机制
原论文用私有/共享注意力与对抗判别器学习维度间的共享-私有表示，避免不同情绪维度互相干扰；判别器用 Wasserstein 批评器，权重裁剪。

## 3. 当前三维 VAD 适配
把二维 V/A 扩展成三维 V/A/D 的三个两两模型（V-A、V-D、A-D）。每个 pair 独立训练，预测时某维取包含该维的两个 pair 的均值。该适配不是官方代码，也没有使用 RoBERTa/UVR。

## 4. 实际网络结构
冻结 300 维 word2vec → 两个私有 LSTM attention + 一个共享 LSTM attention → 每个注意力序列送入 BiLSTM(150×2) 的 FeatureExtraction（mean 与 last 拼接后 tanh，600 维）→ 每个 pair 两个 1200→1 ReLU 回归器 → 600→1 tanh 判别器。

## 5. 实际损失函数及权重
回归：`MSE([v1,v2], [y_i,y_j])`；判别器：Wasserstein `mean(q2-q1)`，判别器权重裁剪到 ±0.01；注意力对抗：`mean(r1-r2)` 反向更新注意力。使用独立 Adam/RMSprop 优化器。

## 6. 冻结训练配置
| 项目 | 值 |
|---|---|
| pairs | V-A, V-D, A-D |
| word2vec | 300d，冻结 |
| epochs | 10 |
| batch size | 64 |
| 每个 pair 步数 | 3200 |
| clip | 0.01 |
| lr | attn 1e-5 / feat 8e-6 / reg 4e-6 / disc 4e-6 |
| 聚合 | 每维取包含它的两个 pair 的均值 |

## 7. 训练入口与实际命令
```bash
export PROJECT=/root/autodl-tmp/rankup_project
export REPRO="$PROJECT/06_Management/repro_runs/20261212"
export REPRO_OUT="$REPRO/out"
# 先按 docs/research/REPRODUCIBILITY.md 建立 $REPRO/01_EmoBank staging 链接
export SSR_ASSETS="$REPRO/01_EmoBank"
export WQ_PROJECT_ROOT="$REPRO"
export WQ_DATASET=emobank
export PY="$PROJECT/04_Shared/environments/envs/rankup/bin/python"
cd "$PROJECT/04_Shared/repositories/wq_m1"
```

```bash
export EXT_OUT_ROOT="$REPRO_OUT/external"
$PY src/external/aan_pairwise.py --budget 500 --seed 0 --fold 0 \
  --epochs 10 --batch-size 64 --steps 3200
```

## 8. 数据、初始化与教师依赖
只依赖有标签训练集；无无标签池、无教师、无 UVR。数据读取仍走 `BudgetProtocol` 的 clean_v1 标签与折划分。

## 9. 权重格式与输出
每单元三个 pair 权重 `pair_01.pt`、`pair_02.pt`、`pair_12.pt`（各约 2.2 MB），加 `result.json`/`oof_predictions.parquet`；正式单元位于 `m1_clean_final/external/formal/aan/`。

## 10. 三预算及分维度结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.193973 ± 0.003043 | 0.077859 ± 0.030438 | 15/15 |
| 500 | 0.195866 ± 0.005959 | 0.107288 ± 0.025542 | 15/15 |
| 1000 | 0.190277 ± 0.002810 | 0.129653 ± 0.022286 | 15/15 |

500 预算分维度：
| 维度 | MAE (500) | CCC (500) | Pearson (500) | SRCC (500) |
|---|---:|---:|---:|---:|
| V | 0.231512 | 0.198119 | 0.343518 | 0.425328 |
| A | 0.198106 | 0.074030 | 0.141717 | 0.171424 |
| D | 0.157979 | 0.049714 | 0.099385 | 0.092407 |

500 预算：Readout MAE 0.195866；Base 阶段 N/A。

## 11. 与官方实现 / 原始方法的差异
原论文为 2D V/A、作者未发布完整代码；本实现是 3D 三对 pairwise、冻结 word2vec、无 WGAN-GP。`src/baselines/train_aan.py` 是另一套 RoBERTa+UVR 私有/共享注意力重实现，保留在仓库中但**没有产生这 45 个正式单元**。

## 12. 复现限制
不能把本结果写成“AAN 官方 RoBERTa+UVR 结果”；AAN 也没有独立 Base 阶段，`readout_comparison.csv` 中其 Base 为 N/A。

## 13. 备注
如果论文需要“同一 RoBERTa 骨干下的 AAN 对照”，应明确标注为另一条实现（`train_aan.py`），不能与本正式 AAN 混用。
