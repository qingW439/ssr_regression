# M1 APA（Affect-Preserving Augmentation）seed0/fold0 结果：NO-GO

**执行时间：2026-11-06 01:48–02:04 (+08:00)**
**任务：RESEARCH_0015。预注册：`docs/M1_APA_PREREG_20261106.md`（sha256 `678c0a34…`，Gate 0 前冻结）。**

## 0. 结论

APA 在预注册的 seed0/fold0 pilot 上 **NO-GO**：

- Student Raw 的点估计方向是正的：Macro-MAE **0.148052** vs 匹配纯监督控制 **0.150185**
  （Δ = **−0.002133**），Macro-CCC **0.508616** vs **0.492355**（Δ = **+0.016261**），
  R² **0.358499** vs **0.345243**（Δ = **+0.013255**）。
- 但预注册 P1/P2 还要求配对 bootstrap 支持，两个 95% CI 都跨 0：
  ΔMAE CI **[−0.008587, +0.004247]**，ΔCCC CI **[−0.016544, +0.041174]**。
- 逐维存在明确的 **D 维代价**：D MAE 0.141315 vs 0.136160（+0.005155），
  D CCC 0.349766 vs 0.363818（−0.014052），D R² 0.189920 vs 0.231386（−0.041466）；
  V/A 改善，D 退化，属于维度换手，不是三维一致改善。
- 负控制 `rand` 相对 `ctrl` 也有小幅改善（ΔMAE −0.000407，ΔCCC +0.009023），
  说明一部分收益来自“增加唯一训练句/正则化”本身；APA 相对 `rand` 的增量
  （ΔMAE −0.001726，ΔCCC +0.007238）点估计为正，但 CI 仍跨 0。

因此按预注册立即停止：**不跑 seeds 1/2，不跑五折，不扫 top-k / temperature /
尝试次数 / profile 阈值 / 掩码数 / 学习率 / 步数**。APA 的点估计值得记录为
“有希望但未获统计支持”的候选，不能写成 GO。

## 1. Gate 0（离线；400 条训练句，未读 holdout 标签）

生成器：`roberta-base-dapt` 编码器 + `roberta-base` MLM 头（解码器绑定到 DAPT 词嵌入）。
每句最多 2 个掩码词、最多 6 次尝试、最多接受 4 条；用 NRC-VAD 句级 profile
`dmax ≤ 0.05` 过滤。

| 检查 | 门槛 | 实测 | 结果 |
|---|---|---:|---|
| G0.1 覆盖 | ≥0.60 | **0.6600**（264/400） | PASS |
| G0.1 平均接受数/覆盖句 | ≥1.0 | **3.0720** | PASS |
| G0.2 profile 保持 | mean ≤0.03 | **0.025724**（max 0.0500） | PASS |
| G0.3 冻结 base 稳定性 | MAE ≤0.05, Pearson ≥0.90 | **0.007846**；逐维 Pearson **0.9815 / 0.9814 / 0.9761** | PASS |
| G0.4 多样性 | mean cosine ∈[0.80,0.98]，<0.95 比例 ≥0.20 | **0.9060**；**0.5388** | PASS |
| G0.5 流畅性 | gen loss ≤ orig +0.50 | **7.4052 vs 7.4149（Δ −0.0097）** | PASS |

共接受 **811** 条 APA 改写、生成 **811** 条配对的 `rand` 随机替换句。
Gate 0 产物：`outputs/apa/gate0/gate0.json`、`paraphrases.jsonl`、
`random_paraphrases.jsonl`、`run_config.json`、`outputs/apa/logs/apa_gate0.log`。

## 2. Pilot（三臂，1600 步监督 + 96 步纯监督读出）

| 臂 | 训练集 | n | 1600 步 base | 96 步读出 |
|---|---|---:|---|---|
| `ctrl` | 400 原始句 | 400 | 冻结历史 `base.pth`（sha256 `43db126e…`） | 本工作树 `readout_apa.py` |
| `apa` | 400 原始 + 811 APA 改写 | 1211 | 从 SimCSE 重训 | 同上 |
| `rand` | 400 原始 + 811 随机替换句 | 1211 | 从 SimCSE 重训 | 同上 |

所有臂：`roberta-base-simcse` 初始化、1600 步、bs=64、lr=1e-4、wd=0.01、clip=1.0、L1、
数据顺序种子 `31000+100*data_seed+fold`；读出 96 步、bs=16、lr=5e-6、L1、λ_u=0。
`rand` 与 `apa` 的数据量、掩码位置、掩码数量、优化器预算完全相同。

### 2.1 Student Raw（主终点；1–5 尺度，100 条折外）

| 臂 | Macro-MAE | Pearson | Macro-CCC | Macro-R² | SD ratio |
|---|---:|---:|---:|---:|---:|
| `ctrl` | **0.150185** | 0.589633 | 0.492355 | 0.345243 | 0.541973 |
| `apa` | **0.148052** | **0.596374** | **0.508616** | **0.358499** | 0.557601 |
| `rand` | 0.149778 | **0.600435** | 0.501378 | 0.361326 | 0.535671 |

逐维 Student Raw：

| 维 | ctrl MAE / CCC / R² | apa MAE / CCC / R² | rand MAE / CCC / R² |
|---|---|---|---|
| V | 0.182366 / 0.691693 / 0.574543 | **0.173286 / 0.703908 / 0.593408** | 0.177961 / 0.669672 / 0.560509 |
| A | 0.132030 / 0.421554 / 0.229801 | **0.129554 / 0.472174 / 0.292168** | 0.129357 / 0.487911 / 0.316607 |
| D | **0.136160 / 0.363818 / 0.231386** | 0.141315 / 0.349766 / 0.189920 | 0.142015 / 0.346551 / 0.206862 |

### 2.2 Student Final（既有 VRR 后处理，仅报告）

| 臂 | Macro-MAE | Pearson | Macro-CCC | Macro-R² | SD ratio |
|---|---:|---:|---:|---:|---:|
| `ctrl` | **0.151450** | 0.591800 | 0.523760 | 0.353779 | 0.607984 |
| `apa` | **0.149750** | 0.594696 | **0.530876** | 0.361203 | 0.613483 |
| `rand` | 0.150120 | **0.601871** | 0.527850 | **0.370037** | 0.589798 |

Final 的方向与 Raw 一致；按准入规则不能用 Final 的改善声称训练端 M1 成立。

### 2.3 配对 Bootstrap（100 条折外样本，B=10000，seed=20261106）

| 对比 | ΔMAE（均值 [95% CI]） | ΔCCC（均值 [95% CI]） | ΔR² | ΔPearson |
|---|---|---|---:|---:|
| `apa − ctrl` | **−0.002133 [−0.008587, +0.004247]** | **+0.016261 [−0.016544, +0.041174]** | +0.013255 | +0.006741 |
| `apa − rand` | **−0.001726 [−0.008931, +0.005599]** | **+0.007238 [−0.034071, +0.049125]** | −0.002828 | −0.004061 |
| `rand − ctrl` | −0.000407 [−0.007277, +0.006559] | +0.009023 [−0.035189, +0.049675] | +0.016083 | +0.010803 |

## 3. 预注册 Gate 1 检查

| 检查 | 要求 | 实测 | 通过 |
|---|---|---|---|
| P1 | ΔMAE ≤ −0.0020 且 CI 上界 <0 | −0.002133；CI 上界 **+0.004247** | ✗ |
| P2 | ΔCCC ≥ +0.0050 且 CI 下界 >0 | +0.016261；CI 下界 **−0.016544** | ✗ |
| P3 | apa vs rand：ΔMAE ≤−0.0010 或 ΔCCC ≥+0.0030 | −0.001726 / +0.007238 | ✓ |
| P4 | 逐维 R² ≥ −0.10 | apa 最低 D 0.189920 | ✓ |
| P5 | 逐维 SD ratio 下降 ≤0.03 | V 0.6115→0.6109（−0.0006）/ A 0.5756→0.5825（+0.0069）/ D 0.4387→0.4794（+0.0406，上升） | ✓ |

**判定：NO-GO。** P1、P2 的统计支持条件失败；点估计虽越过效应量门槛，但 100 条折外样本
的配对 CI 太宽，不能排除 0。按预注册不降级、不追加 seed/五折。

## 4. 解释与边界

1. **APA 确实改变了训练信号，而不是只改读出。** 在相同 1600 步、相同初始化、相同读出下，
   APA 的 base 在 V/A 上更好；这符合“增加唯一训练句、减少过拟合”的机制。
2. **D 维是明确代价。** 改写主要触及非情绪/低频内容词，D 维（dominance）对句法/施事结构
   更敏感，随机替换与 MLM 改写都可能改变 D 的语用线索；APA 的 D MAE/CCC/R² 都差于 ctrl。
   这不是“严重退化”（R² 仍 >−0.10），但足以否定“三维一致改善”。
3. **负控制也有效。** `rand` 相对 ctrl 的 ΔMAE −0.00041、ΔCCC +0.00902 说明增加唯一句/
   正则化本身就有小幅收益；APA 相对 rand 的增量（ΔMAE −0.00173、ΔCCC +0.00724）方向正确，
   但 CI 跨 0，不能证明“情绪保持的连贯改写”是唯一来源。
4. **样本量限制。** n=100 的折外集对 0.002 MAE 量级的效应没有足够功效；本候选的点估计
   接近门槛，但按预注册不能把“接近”写成“成立”。若未来重启，必须**先**用独立 seed/五折
   做功效分析，并预注册更大的评价集或分层 bootstrap；不得在本轮结果上回调阈值。
5. **实现边界。** ctrl 是从冻结历史 `base.pth` 重新跑的匹配 96 步纯监督读出，MAE
   0.150185；历史 `sup96` 为 0.151035，差 0.00085，属于读出实现/数据顺序差异。
   本报告只用匹配 ctrl 做 P1/P2，不用历史 `sup96` 替换。

## 5. 实现修正记录（均未改变预注册阈值/判据）

- Gate 0 第一次运行在写任何指标前因 numpy `float()` dtype 错误退出；空的
  `outputs/apa/gate0` 目录被删除，修正后重跑。无指标被使用。
- Pilot 第一次在 `rand` 臂因 runner 把 `paraphrases.jsonl` 误传给 rand 而停止；
  `apa` base 已训练，`rand` 未训练。修正为 `random_paraphrases.jsonl` 后继续；
  `apa` base 未重训，`ctrl`/`apa` 未被覆盖。
- 读出最初尝试复用 `train_oof_fold.py`，但该 worktree 版本缺少 `--init-ckpt/--data-seed`
  且依赖不存在的 `ridge_reference`；改为本工作树最小 `readout_apa.py`（纯 L1 96 步，
  与 `--lambda-u 0` 等价），并用同一 400 标签/同一数据顺序。设备不一致错误修正后重跑。
- 这些是实现修正，不构成对预注册假设、阈值或停止规则的修改；失败尝试未产生用于判定的指标。

## 6. 资产与记录

- 工作树：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-apa`
- 分支：`m1/apa`，从 `8cd2a34` 新建；结果文档提交见 `git log`
- 预注册：`docs/M1_APA_PREREG_20261106.md`（sha256 `678c0a34…`）
- Gate 0：`outputs/apa/gate0/gate0.json`（sha256 `016665d9…`）、`paraphrases.jsonl`
  （811 行）、`random_paraphrases.jsonl`（811 行）、`run_config.json`
  （sha256 `195c823b…`）
- Pilot 汇总：`outputs/apa/seed0_fold0/apa_summary.json`（sha256 `bfaa7ebd…`）
- Base checkpoint：
  - ctrl：`outputs/apa/seed0_fold0/ctrl/base.pth`（sha256 `43db126e…`，历史冻结）
  - apa：`outputs/apa/seed0_fold0/apa/base.pth`（sha256 `001d0b6a…`）
  - rand：`outputs/apa/seed0_fold0/rand/base.pth`（sha256 `621fcf2e…`）
- OOF 预测：
  - `outputs/apa/seed0_fold0/ctrl/sup96/oof_predictions.parquet`（sha256 `a276d91d…`）
  - `outputs/apa/seed0_fold0/apa/sup96/oof_predictions.parquet`（sha256 `a994202f…`）
  - `outputs/apa/seed0_fold0/rand/sup96/oof_predictions.parquet`（sha256 `563f9e92…`）
- 代码：`scripts/vad_research/{apa_gate0,train_apa_base,readout_apa,apa_summarize,append_history_apa}.py`
- run_history（append-only）：
  - `R20261106-RESEARCH0015-APA-GATE0`（diagnostic_pass，行 26）
  - `R20261106-RESEARCH0015-APA-PILOT`（no_go，行 27）
- GPU 锁：Supervisor 持有 `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`；
  Worker 未重复获取，直接运行受保护命令。
- 未读 DEV/TEST；未用 holdout 标签生成/过滤/选择任何东西；未覆盖历史模型、基线、
  预测或 checkpoint。

## 7. 状态

`APA = NO-GO_AT_PILOT_CI`；`M1 = NOT_COMPLETED`。
下一步若继续，不应在本候选上扫生成超参；应换一个**独立信息源**，或先在独立数据上
做功效分析再预注册更大的评价集。APA 的点估计保留为“有希望但未获统计支持”的记录。
