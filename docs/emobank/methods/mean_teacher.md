<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# Mean Teacher

## 1. 方法来源
原方法：Tarvainen & Valpola, NeurIPS 2017, https://arxiv.org/abs/1703.01780。当前适配入口 `src/matched/train_mean_teacher.py`。

## 2. 原始方法核心机制
用学生权重的指数滑动平均（EMA）作为教师，在无标签文本上对学生加扰动后的预测与教师干净预测做一致性约束，从而利用无标签数据。

## 3. 当前三维 VAD 适配
学生与教师都是 UVR 初始化的 RoBERTa 三维回归器；教师不反传，只做 EMA。无标签弱视图为原文本，强视图为 15% token 随机 mask。

## 4. 实际网络结构
RoBERTa encoder → mask-aware mean pooling → dropout → 回归头（h→h→3，GELU）；教师是同一模型的 EMA 副本；Readout 从教师权重复制后在训练标签上做 L1 微调。

## 5. 实际损失函数及权重
`L = L1(f_s(x_l), y_l) + cons_weight * warmup(t) * MSE(f_s(x_u^strong), f_t(x_u^weak))`，其中 `cons_weight=0.1`，`warmup(t)=min(t/1280,1)`，EMA decay 0.99。

## 6. 冻结训练配置
| 项目 | 值 |
|---|---|
| 主阶段步数 | 3200 |
| batch size | 16 |
| lr / wd / layer decay | 1e-5 / 5e-4 / 0.75 |
| EMA decay | 0.99 |
| consistency weight | 0.1 |
| warmup | 1280 步 |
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
$PY src/matched/train_mean_teacher.py --budget 500 --seed 0 --fold 0 --save-base 0
```

## 8. 数据、初始化与教师依赖
clean_v1 标签 + 6000 无标签文本 + UVR；无教师 checkpoint（教师由学生 EMA 在线产生）。

## 9. 权重格式与输出
每单元 `base.pth`（学生）、`teacher.pth`（EMA 教师）、`readout.pth`；500 预算同时保留三份，250/1000 部分单元只保留 readout/base，具体见资产清单。

## 10. 三预算及分维度结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.174869 ± 0.005413 | 0.375629 ± 0.043380 | 15/15 |
| 500 | 0.174758 ± 0.007635 | 0.435339 ± 0.045192 | 15/15 |
| 1000 | 0.172913 ± 0.003333 | 0.478878 ± 0.016862 | 15/15 |

500 预算分维度：
| 维度 | MAE (500) | CCC (500) | Pearson (500) | SRCC (500) |
|---|---:|---:|---:|---:|
| V | 0.181760 | 0.660251 | 0.711643 | 0.702862 |
| A | 0.181795 | 0.417878 | 0.468601 | 0.409675 |
| D | 0.160720 | 0.227889 | 0.271406 | 0.227749 |

500 预算：Base MAE 0.212470 → Readout MAE 0.174758。

## 11. 与官方实现 / 原始方法的差异
原论文面向分类；这里改为连续三维回归，一致性用 MSE 而非 KL，强视图用 token mask 而非图像增强。

## 12. 复现限制
EMA 教师是训练副产物，不是独立预训练教师；当前资产清单中的“教师”缺口指的是分布教师，不包括本模型的 EMA 权重。

## 13. 备注
无。
