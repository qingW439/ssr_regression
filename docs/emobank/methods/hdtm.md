<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# HDT-M

## 1. 方法来源
本项目第一创新点，内部方法；完整方法见 `docs/research/HDTM_METHOD.md`。入口 `src/hdtm/train_hdt.py --arm hdtm`。

## 2. 原始方法核心机制
用四个分布教师融合出连续伪目标，再把该连续值重构成高斯分布作为无标签目标，让学生同时学习标签分布与教师融合的连续结构。

## 3. 当前三维 VAD 适配
RoBERTa+UVR → HistHead；标签端高斯 CE；无标签端 `gaussian_target(q_value)` 的 CE；`q_value` 来自四教师概率平均后的修正解码。

## 4. 实际网络结构
`HistVAD`（`src/hdtm/train_hdt.py:53`）：RoBERTa → mask pooling → dropout → HistHead（h→h GELU→3×20）；Base 与 96 步 Readout 结构相同。

## 5. 实际损失函数及权重
`L = CE(t(y), log p_s) + lam * CE(gaussian_target(q_value), log p_u)`，`lam=0.25`；无标签目标只依赖融合连续值，不使用融合概率作为硬目标（那是 HDT-D）。

## 6. 冻结训练配置
| 项目 | 值 |
|---|---|
| 主阶段步数 | 3200 |
| batch size | 16 |
| lr / wd / layer decay | 1e-5 / 5e-4 / 0.75 |
| lam | 0.25 |
| fused target | 四教师 `u_probs` 均值 → 修正解码 `u_value` |
| Readout | 96 步，lr 5e-6，wd 0.01 |
| n_params | 125,282,364（result.json） |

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
$PY src/hdtm/train_hdt.py --arm hdtm --budget 500 --seed 0 --fold 0 \
  --fused "$REPRO_OUT/fused/B_s0_f0.npz" \
  --out-dir "$REPRO_OUT/students/hdtm_s0_f0"
```

## 8. 数据、初始化与教师依赖
clean_v1 标签 + 6000 无标签文本 + UVR + 四分布教师融合目标；四个教师按 budget/seed/fold 独立。

## 9. 权重格式与输出
每单元 `base.pth` + `readout.pth`；250/500/1000 的 45 个正式单元权重均在，位置见 `experiment_ledger.csv`。

## 10. 三预算及分维度结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.172207 ± 0.002410 | 0.394035 ± 0.031542 | 15/15 |
| 500 | 0.168127 ± 0.005982 | 0.476704 ± 0.036915 | 15/15 |
| 1000 | 0.170125 ± 0.002283 | 0.501079 ± 0.011463 | 15/15 |

500 预算分维度：
| 维度 | MAE (500) | CCC (500) | Pearson (500) | SRCC (500) |
|---|---:|---:|---:|---:|
| V | 0.168634 | 0.715841 | 0.753406 | 0.737567 |
| A | 0.178980 | 0.427815 | 0.482388 | 0.408531 |
| D | 0.156767 | 0.286457 | 0.330916 | 0.284842 |

500 预算：Base MAE 0.209921 → Readout MAE 0.168127。

## 11. 与官方实现 / 原始方法的差异
内部方法，无官方实现；与 H-S 的差异是多了无标签高斯伪目标，与 HDT-D 的差异是无标签端用连续值重构而不是直接用融合概率。

## 12. 复现限制
依赖四教师融合产物；分布教师逐折权重缺失，但 180 份预测 + 45 份融合产物完整，可复现当前训练目标。

## 13. 备注
HDT-M 在 250/500 主对比中 MAE 最低；1000 预算 HPL-UVR 更低。详见 `EXPERIMENT_RESULTS.md`。

Readout 使用高斯直方图 CE 对全模型进行 96 步监督继续微调。
