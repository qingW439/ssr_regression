<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# SSR-RCUS-UVR

## 1. 方法来源
原方法：AAAI 2026 SSR-RCUS，仓库记录链接 https://ojs.aaai.org/index.php/AAAI/article/download/39487/43448；官方代码 https://github.com/changchunli/SSR-RCUS。适配入口 `src/matched/train_rcus_uvr.py`。

## 2. 原始方法核心机制
利用邻近无标签样本的排序关系（RCUS）做一致性/排序约束，并用 MixUp 在排序头空间构造更平滑的成对监督。

## 3. 当前三维 VAD 适配
在 RoBERTa+UVR 的回归器与排序头上，对无标签弱/强视图的排序置信度做筛选；对特征和排序 logits 做 MixUp，分别计算有标签与无标签成对 CE。

## 4. 实际网络结构
`RobertaVADArc`（`src/matched/backbone.py:39`）：RoBERTa → mask pooling → 回归头(3) + 排序头(3×2)；MixUp 在 pooled feature 与 arc logits 上同步插值。

## 5. 实际损失函数及权重
`L = L1 + arc_lb * CE_pair_labeled(mixup) + arc_ulb * CE_pair_unlabeled(masked, mixup)`；arc_lb=0.05，arc_ulb=1.0，alpha=0.5（Beta），cutoff=0.95。

## 6. 冻结训练配置
| 项目 | 值 |
|---|---|
| 主阶段步数 | 3200 |
| batch size | **8**（与其他模型不同） |
| lr / wd / layer decay | 1e-5 / 5e-4 / 0.75 |
| arc_lb / arc_ulb | 0.05 / 1.0 |
| alpha / cutoff | 0.5 / 0.95 |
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
$PY src/matched/train_rcus_uvr.py --budget 500 --seed 0 --fold 0 --save-base 0
```

## 8. 数据、初始化与教师依赖
clean_v1 标签 + 6000 无标签文本 + UVR；不需要教师或融合目标。

## 9. 权重格式与输出
每单元 `readout.pth`；250 恢复单元同时保存 `base.pth`；250 的 s0/f0 已以 RECOVERED_BY_RETRAINING 恢复。

## 10. 三预算及分维度结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.194983 ± 0.005276 | 0.428512 ± 0.025210 | 15/15（250 为恢复重训） |
| 500 | 0.197185 ± 0.009296 | 0.455066 ± 0.037565 | 15/15 |
| 1000 | 0.191251 ± 0.002257 | 0.482073 ± 0.008653 | 15/15 |

500 预算分维度：
| 维度 | MAE (500) | CCC (500) | Pearson (500) | SRCC (500) |
|---|---:|---:|---:|---:|
| V | 0.202717 | 0.684949 | 0.691482 | 0.678112 |
| A | 0.202694 | 0.407942 | 0.433740 | 0.378578 |
| D | 0.186143 | 0.272308 | 0.284979 | 0.247207 |

500 预算：Base MAE 0.247633 → Readout MAE 0.197185。

## 11. 与官方实现 / 原始方法的差异
原论文的 RCUS 排序思想保留，但骨干、数据与三维回归头均重写；batch=8 并非与其它模型等算力。

## 12. 复现限制
250 预算缺一个单元；batch 差异使跨模型训练成本不能直接按 step 数比较。

## 13. 备注
无。
