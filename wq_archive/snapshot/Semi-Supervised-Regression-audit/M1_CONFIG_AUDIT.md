# M1 实验配置一致性强制审计

审计时间：2026-11-05
审计工作树：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-audit`（分支 `m1/audit`）
数据来源：真实 `run_config.json`、`label_isolation.json`、训练日志、预测文件、checkpoint、源码；不以 Markdown 报告为唯一依据。

## 0. 执行摘要

**结论：当前不存在一套贯穿 B0–B4、RankUp 官方配方和冻结 UVR 基线的完全匹配比较。** 现有实验可分成四个不同配方族：

1. **UVR strong 配方**：1600 步、lr 1e-4、bs 64 + 96 步读出。
2. **RankUp 官方适配配方**：3200 步、lr 1e-5、bs 16、layer decay 0.75 + 96 步读出。
3. **RankUp-3D 历史配方**：BERT-4、25 epochs×63 步、batch 8、DEV 选 checkpoint。
4. **HPL / RCUS 等历史配方**：160 步或 BERT-4/25 epochs，DEV 选模型。

不同配方族之间的性能数字不能直接归因于方法。尤其：

- B0/B2 的 1600 步 lr1e-4 与 RankUp 官方 3200 步 lr1e-5 不能直接比较；
- B2 官方配方五折 MAE 0.18087 已低于冻结 UVR seed0 0.16762，官方配方本身欠拟合；
- B3 官方配方只有 2 折，不能作为五折结论；
- RankUp-3D 历史结果使用 BERT-4 和 DEV 选模型，不能与 RoBERTa OOF 直接比较。

## 1. 环境与资产

| 项 | 值 |
|---|---|
| GPU | NVIDIA RTX 4090 |
| CUDA / PyTorch / Transformers | 12.1 / 2.4.1+cu121 / 4.46.3 |
| Python | 3.10.22 |
| Raw encoder SHA256 | `5bde1d28…` |
| UVR encoder SHA256 | `5f42264f…` |
| Tokenizer | vocab 相同；文件 SHA 不同（raw `847bbe…`，UVR `d48323…`） |
| lb500_s0 / ulb / dev SHA | `c7c67afd…` / `2d85de90…` / `e8c39e89…` |
| p0 / p0_s1 / p0_s2 manifest SHA | `83ced6c6…` / `6c1ef80d…` / `67cc11e4…` |
| AMP | 所有本轮 run 均为 False |
| TF32 | UNKNOWN（代码未显式设置） |
| 精度 | fp32 |
| 随机性 | `set_seed` 设置 Python/NumPy/Torch/CUDA，cudnn deterministic=True |

## 2. 主要 run 配置摘要

完整字段见 `M1_RUN_CONFIG_MATRIX.csv`；缺失字段全部标记 UNKNOWN。

| run | 编码器 | 配方 | 折 | 标签更新 | 无标签更新 | ARC/辅助 | checkpoint |
|---|---|---|---|---|---:|---:|---|---|
| B0_raw_1600 | Raw | 1600+96, lr1e-4, bs64 | 0–4 | 1696 | 0 | 无 | final |
| B2_uvr_1600 | UVR | 1600+96, lr1e-4, bs64 | 0–4（3 seeds） | 1696 | 0 | 无 | final |
| B1_raw_arc_matched | Raw | 1600+96, lr1e-4, bs64 | 0 | 1696 | 1600 | ARC .2/1.0 | final |
| B3_uvr_arc_matched | UVR | 1600+96, lr1e-4, bs64 | 0 | 1696 | 1600 | ARC .2/1.0 | final |
| B4_uvr_labeled_arc | UVR | 1600+96, lr1e-4, bs64 | 0 | 1696 | 0 | 仅 labeled ARC | final |
| B3_w002 | UVR | 1600+96, lr1e-4, bs64 | 0 | 1696 | 1600 | ARC .02/1.0 | final |
| B0_raw_official | Raw | 3200+96, lr1e-5, bs16, decay .75 | 0 | 3296 | 0 | 无 | final |
| B1_raw_arc_official | Raw | 3200+96, lr1e-5, bs16, decay .75 | 0 | 3296 | 3200 | ARC .2/1.0 | final |
| B2_uvr_official | UVR | 3200+96, lr1e-5, bs16, decay .75 | 0–4 | 3296 | 0 | 无 | final |
| B3_uvr_arc_official | UVR | 3200+96, lr1e-5, bs16, decay .75 | 0–1 | 3296 | 3200 | ARC .2/1.0 | final |
| B3_rrc_official | UVR | 官方 + RRC | 0 | 3296 | 3200 | ARC + RRC .1 | final |
| RankUp3D_hist | BERT-4 | 25×63, batch8, lr1e-5 | dev split | 1575 | 1575 | ARC | DEV 最优 |
| RCUS3D_r1 | BERT-4 | 25×63, batch8 | dev split | 1575 | 1575 | ARC + mixup | DEV 最优 |
| HPL_A1 | Raw RoBERTa | 160 步, lr5e-6 | 单折 | 160 | 160 | HPL | DEV 最优 |
| DAPT_seed0 | DAPT | 1600+96, lr1e-4 | 0–4 | 1696 | 0 | 无 | final |

## 3. 关键配置差异

### 3.1 B0/B2 与 RankUp 官方配方不一致

| 项 | B0/B2 1600 | RankUp official |
|---|---|---|
| 有标签更新 | 1600 + 96 | 3200 + 96 |
| lr | 1e-4 | 1e-5 |
| batch | 64 | 16 |
| layer decay | 1.0 | 0.75 |
| weight decay | 0.01 | 5e-4 |
| ARC | 无 | 0.2 / 1.0 |

因此 `B0_raw_1600 vs B3_uvr_arc_official` 是 **NOT_COMPARABLE**；任何“官方配方 RankUp 超过 UVR”的说法都需要同配方 B2，而 B2 官方配方本身为 0.18087，低于冻结 UVR。

### 3.2 B3 的折覆盖不足

- B2 官方配方：5/5 折。
- B3 官方配方：2/5 折（fold0/1）。
- B1 官方配方：1 折。
- B3 匹配 1600：1 折。
- B1/B3 fold0 的 Pearson/MAE 不能作为五折结论。

### 3.3 历史 RankUp-3D 不可比

`RankUp3D_hist` / `RCUS3D_r1`：

- 编码器 BERT-4，不是 RoBERTa/UVR；
- batch 8、25 epochs、DEV 选 checkpoint；
- 评价是 DEV，不是 lb500 五折 OOF；
- 标签范围 1–5，MAE 不乘 4；
- 与 `B3_uvr_arc_official` 存在多重差异，**NOT_COMPARABLE**。

## 4. 可比性矩阵摘要

完整见 `M1_COMPARABILITY_MATRIX.csv`。

| 比较 | 判定 | 原因 |
|---|---|---|
| B0 vs B1（匹配 1600） | PARTIALLY_MATCHED | B1 仅 fold0；B0 5 折 |
| B2 vs B3（匹配 1600） | PARTIALLY_MATCHED | B3 仅 fold0 |
| B1 vs B3（匹配 1600） | PARTIALLY_MATCHED | 同 fold0；编码器是处理变量 |
| Raw vs UVR（1600） | MATCHED（同折） | 同配方/数据/头；编码器是处理变量 |
| B2 vs B3（官方） | PARTIALLY_MATCHED | B2 5 折，B3 2 折 |
| B0/B1 官方 | PARTIALLY_MATCHED | 均仅 fold0 |
| B2 1600 vs B2 官方 | NOT_COMPARABLE | lr/步数/bs/decay 全不同 |
| B3 匹配 vs B3 RRC 官方 | NOT_COMPARABLE | 配方 + 损失同时改变 |
| RankUp3D 历史 vs 新 RankUp | NOT_COMPARABLE | BERT-4/DEV/不同预算 |
| B3 vs B4（匹配 1600） | MATCHED（设计） | 同 UVR/ARC，仅有无无标签排序；但 B3 多前向计算 |
| 最终 M1 vs RankUp/UVR | NOT_YET_AVAILABLE | 无最终模型 |

## 5. 明确回答

### 5.1 当前最强监督基线与 RankUp 的配置是否一致？

**不一致。** B0/B2 的 1600 步 lr1e-4 配方与 RankUp 官方 3200 步 lr1e-5/layer decay 配方不同；官方配方下的 B0 只有 1 折、B1 只有 1 折、B3 只有 2 折。B2 官方五折虽完整，但其 MAE 0.18087 已低于冻结 UVR 0.16762，不能充当“强基线”。

### 5.2 当前 UVR 与 RankUp + UVR 的配置是否一致？

**只在 1600 步匹配配方下一致，且仅 fold0。** 官方配方下 B2 5 折、B3 2 折，样本覆盖不一致；B3 的 2 折结果不能与 B2 五折直接做完整比较。

### 5.3 哪些已有结论可以保留？

- 冻结 UVR 三种子五折基线（MAE 0.171056、Pearson 0.516559、CCC 0.411882、R² 0.280541）保留。
- B2 官方配方五折 MAE 0.18087 保留，作为“官方短预算配方欠拟合”的事实。
- ARC 实现审计：pair 方向/相等标签/stop-grad/归一化未发现程序错误；保留。
- ARC 训练动态：覆盖率 0→13–14%，中期 unlabeled ARC 梯度远大于回归梯度；保留。
- 所有标记为 NO-GO 的候选结论保留，但限定在其实际配方/fold 范围内。

### 5.4 哪些性能比较需要撤回或重新验证？

- **B3 官方 vs B2 官方** 的“Pearson/CCC 大幅改善”只能作为 2 折观察，不能作为五折结论；需补 B3 五折且与 B2 五折同折配对。
- **B1/B3 匹配 1600** 的 fold0 结果不得外推为五折。
- **B3 匹配 1600 vs B2 1600** 的崩塌是配方/优化问题，不能直接宣告 RankUp 对所有三维回归无效。
- **RankUp3D_hist vs 新 RankUp+UVR** 的任何比较应撤回（BERT-4/DEV/预算不同）。
- **RRC、ARC 权重 0.02、官方 B3 fold0** 等不得作为组件一成功证据。
- **B0/B1 官方** 只有 fold0，不得与 B2 五折做完整方法比较。

### 5.5 后续如何保证严格匹配？

使用 `M1_CORE_PROTOCOL.yaml`：

- 每个配方必须自带 B0/B2 纯监督、B1/B3 RankUp、B4 labeled-only ARC 对照；
- 所有对照共享数据、manifest、fold ID、encoder、head、优化器、更新次数、checkpoint 选择；
- 新组件只能在同配方内与 B3 比较；跨配方只能报告，不得归因；
- 没有匹配对照，不启动新候选的正式五折；
- 结果必须报告每维 V/A/D MAE/Pearson 与 Macro-MAE/Pearson/CCC/R²；
- 禁止用 DEV 或外层 holdout 选 checkpoint/超参。

## 6. 缺失的关键对照

详见 `M1_REQUIRED_CONTROLS.md`。最小补跑集：

1. 官方配方 B1（raw+ARC）五折；
2. 官方配方 B3（UVR+ARC）剩余 3 折；
3. 官方配方 B4（UVR labeled-only ARC）五折；
4. 1600 配方 B3 的五折（若仍要解释崩塌）；
5. 与 B3 等无标签前向计算的 dummy control（隔离“额外计算”效应）；
6. shuffled-pair ARC 负控制；
7. 严格 inner-fold 校准诊断（需要保留 inner checkpoint）。

## 7. 资产

- `M1_RUN_CONFIG_MATRIX.csv`
- `M1_COMPARABILITY_MATRIX.csv`
- `M1_CORE_PROTOCOL.yaml`
- `M1_REQUIRED_CONTROLS.md`
- 审计 worktree：`Semi-Supervised-Regression-audit`，分支 `m1/audit`
- 未修改、删除或覆盖任何历史权重、预测、Git 分支。
