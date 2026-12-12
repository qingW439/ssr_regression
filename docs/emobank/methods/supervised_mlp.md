<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# Supervised-MLP

## 1. 方法来源
本地有监督基线；不对应独立外部论文。实现入口 `src/baselines/train_m1_clean.py`（`--arm off`），骨干 `RobertaVADRegressor` 位于 `scripts/vad_research/train_roberta_vad_supervised.py:129`。

## 2. 原始方法核心机制
本基线只使用有标签数据做三维连续回归，用来回答“不做任何半监督/教师机制时，UVR 初始化的 RoBERTa 能到什么水平”。

## 3. 当前三维 VAD 适配
RoBERTa-base 经 clean UVR 初始化，attention-mask 均值池化后接 dropout 和两层回归头，输出三维 [0,1] 连续值；没有无标签损失、教师或伪目标。

## 4. 实际网络结构
RoBERTa encoder（UVR-clean）→ mask-aware mean pooling → dropout 0.1 → Linear(h,h) → GELU → Linear(h,3)。Readout 复制同一模型，在训练标签上再做 96 步 L1 微调。

## 5. 实际损失函数及权重
主阶段 L1：`L = mean |f(x)-y|`；Readout 仍为 L1。没有无标签项。

## 6. 冻结训练配置
| 项目 | 值 |
|---|---|
| arm | off |
| 主阶段步数 | 3200 |
| batch size | 16 |
| 学习率 | 1e-5 |
| weight decay | 5e-4 |
| layer decay | 0.75 |
| Readout | 96 步，lr 5e-6，wd 0.01 |
| targets | `/dev/null`（off arm 不读取） |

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
$PY src/baselines/train_m1_clean.py --arm off --budget 500 --seed 0 --fold 0 \
  --save-base 0 --targets /dev/null --out-dir "$REPRO/01_EmoBank/matched/formal/lb500/supervised_mlp/supervised_mlp_b500_s0_f0"
```

## 8. 数据、初始化与教师依赖
依赖 clean_v1 标签与 `01_EmoBank/pretrained/roberta-base-uvr-clean`；不使用教师、无标签池或融合目标。

## 9. 权重格式与输出
每单元 `readout.pth`；250 恢复单元同时保存 `base.pth`；同时保存 `result.json` 与 `oof_predictions.parquet`。

## 10. 三预算及分维度结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.174793 ± 0.003301 | 0.371905 ± 0.030092 | 15/15（250 为恢复重训） |
| 500 | 0.175637 ± 0.009520 | 0.428564 ± 0.052990 | 15/15 |
| 1000 | 0.173438 ± 0.002891 | 0.474384 ± 0.019793 | 15/15 |

500 预算分维度：
| 维度 | MAE (500) | CCC (500) | Pearson (500) | SRCC (500) |
|---|---:|---:|---:|---:|
| V | 0.181061 | 0.660607 | 0.713273 | 0.710130 |
| A | 0.183885 | 0.399206 | 0.446800 | 0.384900 |
| D | 0.161966 | 0.225880 | 0.267275 | 0.220601 |

500 预算：Base MAE 0.212082 → Readout MAE 0.175637。

## 11. 与官方实现 / 原始方法的差异
这是本地基线，不涉及官方实现差异；其价值是给出同一 UVR/同一数据协议下的监督上界参照。

## 12. 复现限制
250 的 s0/f0 已以 RECOVERED_BY_RETRAINING 恢复；单折 MAE 0.190833，3-seed 汇总 0.174793 与历史一致。

## 13. 备注
本模型没有独立论文来源，论文写作中应描述为“本项目监督基线”，不能写成外部方法。
