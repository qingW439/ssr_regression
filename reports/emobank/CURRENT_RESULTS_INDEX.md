# 当前有效 EmoBank 结果索引（2026-12-13）

本索引定义论文、PPT 和后续报告应读取的当前结果。历史冻结文件仍保留，但不得作为当前 T-HS 结果使用。

## 状态

- 当前正式学生评价单元：**570 个唯一单元**
- 54 项新增/修复训练：**54/54 完成，0 失败、0 未完成**
- 历史冻结：原 540 单元、原 24 行主表、原 15 行机制消融、原 3 行扩展
- 当前 Git 提交：`06b6495`（结果提交）；训练执行代码：`907b785`
- 当前阶段 Tag：`wq-m1-emobank-570-20261213`

## 1. 八模型三预算主对比

文件：`reports/emobank/main_comparison.csv`（24 行；每 seed 合并五折 OOF，再汇总三个 seed）

| 模型 | 250 Macro-MAE | 500 Macro-MAE | 1000 Macro-MAE |
|---|---:|---:|---:|
| Supervised-MLP | 0.174793 | 0.175637 | 0.173438 |
| AAN | 0.193973 | 0.195866 | 0.190277 |
| Mean Teacher | 0.174869 | 0.174758 | 0.172913 |
| RankUp+RDA-UVR | 0.177437 | 0.174486 | 0.174143 |
| HPL-UVR | 0.173358 | 0.169235 | **0.165657** |
| SSR-RCUS-UVR | 0.194983 | 0.197185 | 0.191251 |
| H-S | 0.175297 | 0.171400 | 0.171826 |
| **HDT-M** | **0.172207** | **0.168127** | 0.170125 |

主表同时包含 CCC、Pearson、SRCC、R²、V/A/D 分维度和标准差。

## 2. 当前 T-HS 1000 标签结果

文件：`reports/emobank/ablation_20261213/t_hs_1000_repair.csv`

| 版本 | Macro-MAE | Macro-CCC | 状态 |
|---|---:|---:|---|
| 修复前 | 0.169592 | 0.504519 | 历史归档 |
| **修复后（当前有效）** | **0.169824** | **0.503577** | 9 个受影响 fold 重训，6 个保留 |

逐单元修复前后见 `t_hs_1000_paired_units.csv`。论文/PPT 引用 T-HS 1000 结果时必须使用修复后数值。

## 3. 500 标签核心机制消融

文件：`reports/emobank/ablation_20261213/core.csv`

| 模型 | A | B | C | Macro-MAE | Macro-CCC |
|---|---|---|---|---|---|
| H-S | × | × | × | 0.171400 | 0.478308 |
| HDT-D | ✓ | × | × | 0.168553 | 0.477069 |
| HDT-M w/o Correction | ✓ | ✓ | × | 0.168146 | 0.476824 |
| HDT-M Full | ✓ | ✓ | ✓ | 0.168127 | 0.476704 |

去校正与完整 HDT-M 在当前 500 标签、三个 seed 下非常接近，未观察到边界校正的明确独立收益。没有事先定义统计等价界值，也没有开展正式等价性检验，因此不能写成“已证明统计等价”。

## 4. 500 标签教师融合消融

文件：`reports/emobank/ablation_20261213/fusion.csv`

| 模型 | 教师数 | Macro-MAE | Macro-CCC |
|---|---:|---:|---:|
| HDT-M Single Teacher | 1 | 0.170526 | 0.484630 |
| HDT-M Multi-Teacher | 4 | 0.168127 | 0.476704 |

四教师策略 Macro-MAE 更低；单教师策略 Macro-CCC 更高。二者不是全面优劣关系，也不能表述为等算力条件下教师数量的因果贡献。

## 5. 机制替换实验

文件：`reports/emobank/ablation_20261213/replacement.csv`

| 模型 | Macro-MAE | Macro-CCC |
|---|---:|---:|
| Supervised-MLP | 0.175637 | 0.428564 |
| H-S | 0.171400 | 0.478308 |
| H-U | 0.169474 | 0.441946 |
| T-HS | 0.168995 | 0.471142 |
| HDT-D | 0.168553 | 0.477069 |
| HDT-M | 0.168127 | 0.476704 |

## 6. P-CE 初始化扩展

文件：`reports/emobank/extension_results.csv`（3 行，250/500/1000）

P-CE 仍作为初始化扩展保留，不纳入主对比八模型排名。

## 7. 逐 seed、分维度和配对差异

- `reports/emobank/ablation_20261213/per_seed.csv`
- `reports/emobank/ablation_20261213/paired_seed_differences.csv`
- `reports/emobank/ablation_20261213/t_hs_1000_paired_units.csv`
- `reports/emobank/seed_results.csv`
- `reports/emobank/dimension_results.csv`

所有指标先按 seed 合并五折 OOF，再计算；不直接平均 15 个相关折，也不把它们当作 15 个独立样本。

## 8. 历史冻结文件

以下文件保持历史身份，不作为当前 T-HS 结果：

- `reports/emobank/experiment_ledger_540_frozen.csv`
- `manifests/emobank/FORMAL_EXPERIMENT_MANIFEST_540_frozen.csv`
- `manifests/emobank/asset_dependencies_540_frozen.csv`
- `manifests/emobank/ASSET_MANIFEST_540_frozen.csv`
- `reports/emobank/ablation_results.csv`（原 15 行历史机制消融）
- 修复前 T-HS：Macro-MAE 0.169592，Macro-CCC 0.504519

当前有效账本：

- `reports/emobank/experiment_ledger.csv`（570 行）
- `manifests/emobank/FORMAL_EXPERIMENT_MANIFEST.csv`（570 行）
- `manifests/emobank/asset_dependencies.csv`（570 行）
- `manifests/emobank/ASSET_MANIFEST.csv`（3635 行）
