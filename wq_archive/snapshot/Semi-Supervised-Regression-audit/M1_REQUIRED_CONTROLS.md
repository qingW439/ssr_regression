# M1 必要监督对照清单

本清单只列真实缺少、会改变归因的对照。历史失败候选不要求全部重跑。

## A. 官方配方（3200+96, lr1e-5, bs16, layer decay 0.75）

| 对照 | 已有 | 缺口 | 用途 |
|---|---|---|---|
| B0 Raw 纯监督 | 1 折 | **缺 4 折** | 同配方 raw 下界 |
| B1 Raw+ARC | 1 折 | **缺 4 折** | ARC 在 raw 上的效应 |
| B2 UVR 纯监督 | 5 折 | 完整 | 官方配方 UVR 下界 |
| B3 UVR+ARC | 2 折 | **缺 3 折** | ARC 在 UVR 上的效应 |
| B4 UVR labeled-only ARC | 无 | **缺 5 折** | 隔离无标签排序的独立贡献 |

在这五个对照完成前，不能宣布官方配方的 RankUp 组件一 GO。

## B. 1600 配方（1600+96, lr1e-4, bs64）

| 对照 | 已有 | 缺口 | 用途 |
|---|---|---|---|
| B0 Raw 纯监督 | 5 折 | 完整 | raw 下界 |
| B2 UVR 纯监督 | 5 折（3 seeds） | 完整 | UVR 下界 |
| B1 Raw+ARC | 1 折 | 缺 4 折 | ARC effect on raw |
| B3 UVR+ARC | 1 折 | 缺 4 折 | ARC effect on UVR |
| B4 UVR labeled-only ARC | 1 折 | 缺 4 折 | 无标签排序独立贡献 |

该配方下 B1/B3 已崩塌；补跑只用于解释“崩塌是否配方导致”，不作为组件一 GO 的依据。

## C. 计算匹配对照

| 对照 | 说明 |
|---|---|
| Dummy unlabeled forward | B3 每步多两次无标签前向；需要与 B2 加相同 dummy forward、但不加 ARC loss 的对照，隔离“额外计算/随机性”效应 |
| Equal wall-clock / equal labeled updates | 报告两种口径；不能只给新方法更多 labeled updates |
| No-ARC but same ARC head + random pairs | 隔离 ARC 分类器容量与随机 pair 的影响 |

## D. 负控制

| 控制 | 说明 |
|---|---|
| Shuffled pair targets | 打乱无标签 pair 方向，ARC 应失效 |
| Random unlabeled pairing | 随机配对代替语义/模型 pair，检验是否只是正则 |
| Unlabeled ARC weight = 0 | 已有 B4 设计，但官方配方 B4 缺失 |
| Labeled-only ARC with same compute | B4 + dummy unlabeled forward |

## E. 评价与选择控制

- 所有 run 必须使用同一 `fold_manifest` 与 `train_ids_sha256`/`holdout_ids_sha256`。
- 必须保留逐样本 OOF 预测，统一用 `raw_*` vs `y_*` 计算 MAE/Pearson/CCC/R²。
- 不允许 DEV 选 checkpoint；所有正式 run 固定 final step 或预先定义的 TRAIN 内规则。
- 三种子五折前，先完成 seed0 五折；不得用 1–2 折声称五折结论。
- 严格校准诊断需要 inner-fold checkpoint；若无法保留，明确标记 UNKNOWN，不得用外层 holdout 拟合校准器。

## F. 当前最小补跑顺序

1. 官方 B3 剩余 3 折（先完成 5 折）。
2. 官方 B4 5 折。
3. 官方 B0/B1 剩余 4 折。
4. Dummy unlabeled forward 与 shuffled-pair 负控制（至少 1 折）。
5. 只有在以上匹配对照完成后，才允许对新组件做 seed0 五折。

## G. 预算与安全

- 单 GPU 互斥；每日最多 12 GPU 小时。
- 磁盘低于 5 GB 自动暂停。
- 认证/Supervisor 未恢复前，不声称跨会话自动研究。

## H. 2026-11-05 优先级调整（用户批准）

官方配方缺失折数不再作为新候选的前置阻塞。

| 优先级 | 对照 | 触发条件 |
|---|---|---|
| P0 | Strong 配方 B2 UVR 纯监督（已有五折） | 每个新候选直接复用 |
| P0 | Strong 配方 B0 Raw 纯监督（已有五折） | 每个新候选直接复用 |
| P0 | Strong 配方下新候选 vs B2 的 seed0 五折 | 新候选初筛 |
| P0 | 新候选关闭无标签信号/关闭新组件的消融 | 初筛有正向信号后 |
| P1 | Dummy unlabeled forward、shuffled-pair 负控制 | 初筛有正向信号后 |
| P1 | 新候选三种子五折 | seed0 五折通过后 |
| P2 | 官方 B3 剩余折、官方 B4 五折、官方 B0/B1 剩余折 | 仅当结论必须依赖官方配方 |
| P2 | RankUp-3D/HPL/RCUS 历史补齐 | 不用于新协议归因 |
| P3 | 严格 inner-fold 校准 | 最终论文需要时，保留 inner checkpoint 后执行 |

结论：**不得因官方配方 B3 只有两折而阻塞 Strong 配方的新组件研究。** 但任何官方配方结论仍只能按两折探索性证据表述。
