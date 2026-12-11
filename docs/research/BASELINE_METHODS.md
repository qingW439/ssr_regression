<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# 正式八模型来源与适配

## 1. 总原则
八个模型都在同一 clean_v1 数据、同一预算/seed/fold 上训练；但“同一协议”不等于“同一骨干/同一算力”。除 AAN 外，七个模型都以 `roberta-base-uvr-clean` 为编码器。AAN 的正式 45 个单元实际是 pairwise word2vec 适配，**不是** RoBERTa+UVR；这一点在 `docs/emobank/methods/aan.md` 中单独说明。

## 2. 来源与适配
| 模型 | 来源 | 当前实现 | 适配/差异 |
|---|---|---|---|
| Supervised-MLP | 本地基线 | `src/baselines/train_m1_clean.py --arm off` | 仅 L1 有监督 |
| AAN | ACL 2019 AAN；公开 notebook | `src/external/aan_pairwise.py` | 3 对 pairwise、冻结 word2vec、3D 聚合；非官方代码 |
| Mean Teacher | Tarvainen & Valpola 2017 | `src/matched/train_mean_teacher.py` | EMA 教师 + 一致性 |
| RankUp+RDA-UVR | Huang et al. NeurIPS 2024 | `src/matched/train_rankuprda_uvr.py` | RoBERTa+UVR、排序头、RDA |
| HPL-UVR | Sun et al. NeurIPS 2025 | `src/baselines/train_hpl.py` | 异方差双层 |
| SSR-RCUS-UVR | AAAI 2026 | `src/matched/train_rcus_uvr.py` | RoBERTa+UVR、排序 MixUp |
| H-S | 本项目内部 | `src/baselines/train_hist.py --arm hs` | 直方图监督 |
| HDT-M | 本项目第一创新点 | `src/hdtm/train_hdt.py --arm hdtm` | 四教师融合 + 高斯重构 |

## 3. 公平性与局限
- 七个模型共享 UVR，AAN 不共享；因此 AAN 与其它模型的差异同时包含“方法”和“骨干”两个因素。
- 主训练步数大多 3200；SSR-RCUS 的 batch=8，其它为 16；HPL 有内层/外层两套学习率；AAN 为 10 epochs × 3 pairs。不能宣称严格等算力。
- 所有模型都使用同一外层留出与同一 OOF 评价；没有模型在 TEST 上调参。
- 外部方法的适配版本不能写成官方论文结果；论文表中应标注“reimplementation/adaptation”。

## 4. 入口清单
完整命令见各模型页和 `REPRODUCIBILITY.md`。统一路径设置：
```bash
export SSR_ASSETS=/root/autodl-tmp/rankup_project/01_EmoBank
export WQ_PROJECT_ROOT=/root/autodl-tmp/rankup_project
export WQ_DATASET=emobank
```
AAN 还需要 `EXT_OUT_ROOT=$SSR_ASSETS/m1_clean_final/external/formal`。
