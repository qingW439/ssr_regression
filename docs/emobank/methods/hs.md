<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# H-S

## 1. 方法来源
本项目内部直方图监督学生基线；入口 `src/baselines/train_hist.py --arm hs`。无外部论文。

## 2. 原始方法核心机制
把连续标签表示成 20 bin 的分布，用交叉熵监督，再用修正解码回连续值；用来隔离“分布表示 + 直方图头”本身的贡献。

## 3. 当前三维 VAD 适配
RoBERTa+UVR → HistHead（3×20 logits）；标签通过高斯 bin mass（σ=1/20，边界反射）构造目标分布；推理用 `decode_corrected`。

## 4. 实际网络结构
`HistVAD`（`src/baselines/train_hist.py:52`）：RoBERTa → mask pooling → dropout → HistHead（h→h GELU→3×20）。

## 5. 实际损失函数及权重
`L = CE(t(y), log_softmax(logits))`，`t` 为高斯 bin mass；无无标签项（H-S）。Readout 为 96 步高斯直方图 CE 全模型监督继续微调。

## 6. 冻结训练配置
| 项目 | 值 |
|---|---|
| bins | 20 |
| 主阶段步数 | 3200 |
| batch size | 16 |
| lr / wd / layer decay | 1e-5 / 5e-4 / 0.75 |
| lambda_u | 0.25（H-S 未使用） |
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
$PY src/baselines/train_hist.py --arm hs --budget 500 --seed 0 --fold 0 \
  --out-dir "$REPRO_OUT/students/hs_s0_f0"
```

## 8. 数据、初始化与教师依赖
clean_v1 标签 + UVR；H-S 不使用无标签数据或教师。

## 9. 权重格式与输出
每单元 `base.pth` + `readout.pth`；另有 `diagnostic_median/raw` 指标保存在 result.json 中但不作为正式结果。

## 10. 三预算及分维度结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.175297 ± 0.003501 | 0.394016 ± 0.049049 | 15/15 |
| 500 | 0.171400 ± 0.006602 | 0.478308 ± 0.038040 | 15/15 |
| 1000 | 0.171826 ± 0.001715 | 0.498063 ± 0.011854 | 15/15 |

500 预算分维度：
| 维度 | MAE (500) | CCC (500) | Pearson (500) | SRCC (500) |
|---|---:|---:|---:|---:|
| V | 0.171440 | 0.720813 | 0.744160 | 0.730738 |
| A | 0.181757 | 0.434542 | 0.474726 | 0.400836 |
| D | 0.161004 | 0.279570 | 0.311665 | 0.268935 |

500 预算：Base MAE 0.214685 → Readout MAE 0.171400。

## 11. 与官方实现 / 原始方法的差异
无外部官方实现；它是 HDT-M 的监督消融基线，不是论文方法。

## 12. 复现限制
不能把 H-S 当作外部基线；其 250 的 15 个单元结果完整。

## 13. 备注
无。
