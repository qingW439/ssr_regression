<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# HPL-UVR

## 1. 方法来源
原方法：Sun et al., NeurIPS 2025, Heteroscedastic Pseudo Labels；官方代码 https://github.com/sxq11/Heteroscedastic-Pseudo-Labels。适配入口 `src/baselines/train_hpl.py`。

## 2. 原始方法核心机制
用异方差不确定性学习器为无标签伪标签逐样本、逐维加权，并通过双层优化让不确定性适配当前回归头，降低错误伪标签的影响。

## 3. 当前三维 VAD 适配
RoBERTa+UVR 回归器 + 轻量不确定性学习器；弱视图为干净文本，强视图为 15% token mask；内层用标签 MSE 与无标签异方差项更新头，外层用带标签数据与不确定性正则更新学习器。

## 4. 实际网络结构
`HPLModel`（`src/baselines/train_hpl.py:80`）：RoBERTa → mask pooling → dropout → Linear-GELU-Linear(3)。`UncertaintyLearner`（:64）：6→128→3，输入为 `[error, prediction]`，Xavier 初始化。

## 5. 实际损失函数及权重
内层 `MSE(pred_lb,y_lb) + w_ulb * mean(exp(-u)/2 * (pred_s-pred_w)^2)`；外层 `MSE(pred_unc,y_unc) - lambda2 * mean(u)`；`w_ulb=1.0`，`lambda2=1.0`，`inner_every=5`，`mask_p=0.15`。

## 6. 冻结训练配置
| 项目 | 值 |
|---|---|
| 主阶段步数 | 3200 |
| batch size | 16 |
| encoder lr / wd / layer decay | 1e-5 / 5e-4 / 0.75 |
| fc_lr / unc_lr | 1e-4 / 1e-4 |
| w_ulb / lambda2 | 1.0 / 1.0 |
| mask probability | 0.15 |
| inner_every | 5 |
| Readout | 96 步，lr 5e-6，wd 0.01 |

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
$PY src/baselines/train_hpl.py --budget 1000 --seed 0 --fold 0 \
  --out-dir "$REPRO_OUT/students/hpl_s0_f0"
```

## 8. 数据、初始化与教师依赖
clean_v1 标签 + 6000 无标签文本 + UVR；不需要教师或融合目标。

## 9. 权重格式与输出
每单元 `base.pth` + `readout.pth`；250/500 的 30 个本机 checkpoint 缺失（OOF/result 在），因此这两档不能直接推理。

## 10. 三预算及分维度结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.173358 ± 0.003488 | 0.376789 ± 0.041894 | 15/15 |
| 500 | 0.169235 ± 0.006902 | 0.458255 ± 0.037974 | 15/15 |
| 1000 | 0.165657 ± 0.002712 | 0.501632 ± 0.011862 | 15/15 |

500 预算分维度：
| 维度 | MAE (500) | CCC (500) | Pearson (500) | SRCC (500) |
|---|---:|---:|---:|---:|
| V | 0.170768 | 0.684910 | 0.741292 | 0.745170 |
| A | 0.178616 | 0.428997 | 0.488121 | 0.416384 |
| D | 0.158322 | 0.260856 | 0.311842 | 0.263650 |

500 预算：Base MAE 0.207367 → Readout MAE 0.169235。

## 11. 与官方实现 / 原始方法的差异
原论文用于图像/分类式半监督；这里改为三维文本回归，骨干为 RoBERTa+UVR，强视图为 token mask，外层仍保留官方双层结构。

## 12. 复现限制
250/500 权重缺口是当前最实质的推理限制；1000 的三档结果与权重均完整。

## 13. 备注
无。
