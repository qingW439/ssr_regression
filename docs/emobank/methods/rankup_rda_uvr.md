<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# RankUp+RDA-UVR

## 1. 方法来源
原方法：Huang et al., NeurIPS 2024, https://proceedings.nips.cc/paper_files/paper/2024/hash/c26a8494fe31695db965ae8b7244b7c1-Abstract-Conference.html；官方代码 https://github.com/pm25/semi-supervised-regression。适配入口 `src/matched/train_rankuprda_uvr.py`。

## 2. 原始方法核心机制
RankUp 用辅助排序分类利用无标签样本的相对顺序；RDA 用回归分布对齐修正无标签回归目标，降低伪标签分布偏移。

## 3. 当前三维 VAD 适配
把连续 V/A/D 转成逐维成对排序标签（高于/低于），在 RoBERTa+UVR 回归器上增加 3×2 ARC 排序头；无标签端用弱/强视图的排序置信度筛选，并用 RDA 修正连续目标。

## 4. 实际网络结构
`RobertaVADArc`（`src/matched/backbone.py:39`）：RoBERTa → mask-aware mean pooling → dropout → 回归头 Linear-GELU-Linear(3) 与排序头 Linear(6)。

## 5. 实际损失函数及权重
`L = L1 + arc_ratio * (CE_pair_labeled + arc_ulb * CE_pair_unlabeled_conf) + ulb_ratio * warm(t) * MSE(reg_unlabeled, RDA_refined)`；arc_ratio=0.2，arc_ulb=1.0，ulb_ratio=1.0，warmup=1280，cutoff=0.95。

## 6. 冻结训练配置
| 项目 | 值 |
|---|---|
| 主阶段步数 | 3200 |
| batch size | 16 |
| lr / wd / layer decay | 1e-5 / 5e-4 / 0.75 |
| arc_ratio / arc_ulb / ulb_ratio | 0.2 / 1.0 / 1.0 |
| rda_iter | 1024 |
| warmup / cutoff | 1280 / 0.95 |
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
$PY src/matched/train_rankuprda_uvr.py --budget 500 --seed 0 --fold 0 --save-base 0
```

## 8. 数据、初始化与教师依赖
clean_v1 标签 + 6000 无标签文本 + UVR；不需要预训练教师或融合目标。

## 9. 权重格式与输出
每单元 `base.pth` + `readout.pth`；250 预算只有 readout（base 未保存），资产清单记录 weight_count=1。

## 10. 三预算及分维度结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.177437 ± 0.001977 | 0.450819 ± 0.037676 | 15/15 |
| 500 | 0.174486 ± 0.006104 | 0.498780 ± 0.036649 | 15/15 |
| 1000 | 0.174143 ± 0.004353 | 0.506796 ± 0.017215 | 15/15 |

500 预算分维度：
| 维度 | MAE (500) | CCC (500) | Pearson (500) | SRCC (500) |
|---|---:|---:|---:|---:|
| V | 0.174125 | 0.726803 | 0.744728 | 0.739603 |
| A | 0.186053 | 0.472842 | 0.494755 | 0.419327 |
| D | 0.163280 | 0.296695 | 0.321216 | 0.278623 |

500 预算：Base MAE 0.223770 → Readout MAE 0.174486。

## 11. 与官方实现 / 原始方法的差异
原论文的排序/RDA 机制保留，但骨干换成 RoBERTa+UVR，输入改为三维连续回归；这不是官方代码的逐行复现。

## 12. 复现限制
与原论文的数据集、骨干和超参不同，不能把本结果称为官方 RankUp 结果；本机无独立教师依赖。

## 13. 备注
无。
