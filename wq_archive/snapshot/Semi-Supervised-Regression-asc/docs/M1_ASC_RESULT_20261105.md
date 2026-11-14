# M1 ASC（Adjacent-Sentence Contrastive）seed0/fold0 结果：NO-GO

**执行时间：2026-11-05 22:00–22:08 (+08:00)**
**任务：RESEARCH_0005。预注册：`docs/M1_ASC_PREREG_20261105.md`（sha256 `aa9fe2a0…`，训练前冻结）。**

## 0. 结论

ASC 在预注册的 seed0/fold0 有界 pilot 上 **NO-GO**：

- 相邻句 InfoNCE 的 Student Raw Macro-MAE 为 **0.15561**，比匹配纯监督 C0 的 **0.15059** 恶化 **+0.00502**；
- Macro-CCC 为 **0.49727**，比 C0 的 **0.50015** 低 **0.00289**；
- 配对 bootstrap 的 ΔMAE 95% CI 为 **[-0.00162, +0.01160]**，ΔCCC 为 **[-0.04248, +0.03364]**，均跨 0；
- 负控制 rand 的 MAE 反而更好（**0.14974**），CCC 更差（**0.47376**）；相邻句没有表现出可转化为 MAE 增益的特异性。

因此按预注册规则立即停止：不跑 seeds 1/2，不跑五折，不扫描 lr / 温度 / 权重 / epoch。

## 1. Gate 0（离线/表示诊断，通过）

| 检查 | 结果 |
|---|---|
| G1 覆盖率（6657 条无标签语料） | **0.8825** ≥ 0.85，通过 |
| G2 VAD 局部性 | 2/3 维正向，macro diff **+0.00494**，最大反向 **0.00299**，通过 |
| G3 表示局部性 | adjacent − random cosine **+0.01059**，95% CI **[0.00945, 0.01171]**，通过 |

Gate 0 说明文档邻接在 VAD 与冻结表示上确实有弱信号，因此允许进入 GPU pilot。
注意：6657 条语料中有 5876 条 ID 可解析出文档/字符 span；相邻 pair 只在可解析子集上构造（5741 对）。

## 2. Pilot（三臂，均从同一冻结 UVR base 出发）

| 臂 | 第二阶段 | Student Raw MAE | Pearson | CCC | R² |
|---|---|---|---:|---:|---:|
| C0 ctrl | 无（λ_u=0） | **0.15059** | 0.59323 | **0.50015** | **0.35140** |
| A1 adj | 相邻句 InfoNCE，1 epoch | 0.15561 | 0.58064 | 0.49727 | 0.32065 |
| A2 rand | 随机跨文档句 InfoNCE | **0.14974** | 0.58545 | 0.47376 | 0.34016 |

Student Final（既有 VRR 后处理，仅报告）：

| 臂 | Final MAE | Final CCC | Final R² |
|---|---:|---:|---:|
| C0 ctrl | **0.15181** | **0.52827** | **0.35542** |
| A1 adj | 0.15796 | 0.52260 | 0.30704 |
| A2 rand | 0.14980 | 0.50322 | 0.34832 |

A1 相对 C0：ΔMAE **+0.00502**，ΔCCC **−0.00289**，ΔR² **−0.03075**。
逐维 R² 无严重退化（V 0.515 / A 0.235 / D 0.212），但 MAE 在 V 维恶化最大（+0.01118）。

## 3. 判定与停止原因

预注册 Gate 1 六项检查：

| 检查 | 是否通过 |
|---|---|
| ΔMAE ≤ −0.0020 | 否（+0.00502） |
| ΔCCC ≥ +0.0050 | 否（−0.00289） |
| bootstrap ΔMAE CI 上界 < 0 | 否 |
| bootstrap ΔCCC CI 下界 > 0 | 否 |
| 逐维 R² 无 < −0.10 | 是 |
| A1 相对 A2 有特异性 | 是（CCC +0.02351；但 MAE 更差 +0.00587） |

前四项主判据失败，**NO-GO**。A1 相对 A2 的 CCC 优势不能挽救 MAE/CCC 主判据，且 A2 的 MAE 比 C0 还好，说明“多训一轮对比”本身或随机配对带来的变化大于邻接信号。

## 4. 解释与边界

- 机制上，邻接 InfoNCE 确实学到了一些文档局部结构（contrastive loss 4.07 → 2.94；Gate 0 表示局部性显著），但在 400 条标注的 96 步读出预算下，这种表示变化没有转化为 V/A/D 回归的 MAE/CCC 增益，反而在 V 维引入偏移。
- 该 NO-GO **只**针对预注册形式：1 epoch、lr 1e-5、τ=0.05、bs 64 对、相邻句正例、96 步纯监督读出、seed0/fold0。
- 未读取 DEV/TEST；holdout 文本不在对比语料中；holdout 标签只用于写 OOF 预测和指标。
- 6657 条语料中 781 条无可解析 span 的 ID 未参与 pair 构造；覆盖率按全语料计算，因此 G1 的 0.8825 已把这一损失计入。

## 5. 资产与记录

- 工作树：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-asc`
- 分支：`m1/asc`（从 `8cd2a34` 新建）
- Gate 0：`outputs/asc/asc_gate0.json`
- Pilot 汇总：`outputs/asc/asc_summary.json`
- 三臂预测：`outputs/asc/seed0_fold0/{ctrl,adj,rand}/oof_predictions.parquet`
- 代码：`scripts/vad_research/{asc_gate0,train_asc_fold,asc_summarize}.py`
- run_history：
  - `R20261105-RESEARCH0005-ASC-GATE0`
  - `R20261105-RESEARCH0005-ASC-PILOT`
  - 追加到 `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`（9 → 11 行，append-only）
- GPU 锁：Supervisor 持有 `supervisor_gpu.lock`；Worker 未重复获取，直接运行 GPU 命令。
