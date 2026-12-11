# 正式实验结果

依据：`reports/emobank/main_comparison.csv`（当前 22 个完整模型×预算组合）、`historical_main_24.csv`（原始完整运行时 24 条）、`seed_results.csv` 和 `fold_results.csv`。

两个误删单元使 250 标签的 Supervised-MLP 与 SSR-RCUS-UVR 当前只有 14/15；其历史 3-seed 汇总只在历史表中。

| 模型 | 250 MAE | 500 MAE | 1000 MAE |
|---|---:|---:|---:|
| Supervised-MLP | 0.174793 | 0.175637 | 0.173438 |
| AAN | 0.193973 | 0.195866 | 0.190277 |
| Mean Teacher | 0.174869 | 0.174758 | 0.172913 |
| RankUp+RDA-UVR | 0.177437 | 0.174486 | 0.174143 |
| HPL-UVR | 0.173358 | 0.169235 | 0.165657 |
| SSR-RCUS-UVR | 0.194983 | 0.197185 | 0.191251 |
| H-S | 0.175297 | 0.171400 | 0.171826 |
| HDT-M | 0.172207 | 0.168127 | 0.170125 |

HDT-M 在 250/500 主对比中最低 MAE；1000 标签 HPL-UVR 低于 HDT-M。HDT-M 三预算均低于 H-S。内部变体在部分预算更低。没有正式统计检验，不作显著性结论。V/A/D 和其他指标见 CSV 原精度。
