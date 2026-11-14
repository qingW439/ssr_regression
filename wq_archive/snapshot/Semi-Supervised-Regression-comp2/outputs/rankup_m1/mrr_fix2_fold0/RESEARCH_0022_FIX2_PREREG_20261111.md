# RESEARCH_0022 / MRR 第 2 次针对性修复：预注册（2026-11-11）

**任务**：`RESEARCH_0022_FIX2`，candidate = `RESEARCH_0022`（MRR, Manifold-Regularized Readout）。
**输入**：`work/m1_failure/RESEARCH_0022_FIX1_metrics.json`、`work/m1_failure/RESEARCH_0022_FIX1_20261111.md`、
`work/m1_failure/RESEARCH_0022_ROOT_CAUSE_20261111.md`、`work/worker_result_RESEARCH_0022_FIX1.json`。
**状态**：本文件在任何 FIX2 fold0 指标计算之前写死；只跑 seed0 fold0 的 CPU 闭式解，不训练编码器。

## 1. 修复假设（H_F2）

FIX1 只把 100 条 fold0 文本加入图（7,962 → 8,062 节点），C2T 相对 C2 只变化
**−0.001289 MAE**（p=0.327），`W_fro` 0.446106 vs 0.446642、三维 bias 几乎不变。
这说明**图节点覆盖不是瓶颈**：即使图项直接覆盖折外点，解也几乎不动。

因此剩下的怀疑点是**图惩罚的目标场**：research/FIX1 惩罚的是绝对预测
`p_all + Za w`，其中 `p_all` 混用了 folds1–4 四个 B2 模型（400 条训练行）与 fold0
模型（7,562 条无标签行）的预测，本身被压缩且带偏置。它在闭式解中产生交叉项

```
- gamma * Za' L p_all,   gamma = 400 * lambda / n
```

该交叉项把修正 `Za w` 往 `-p_all` 方向拉（即“抵消 B2 的压缩预测”），而不是往
B2 残差方向拉。这可以同时解释 C2 的负 bias（约 −0.12，1–5 尺度）、方差失真，
以及 `W_fro` 从 C1 的 0.230 被旋转到 0.447。

**H_F2**：如果上述机制成立，把图惩罚从绝对预测 `p_all + Za w` 改为**只惩罚残差修正
`Za w`**（去掉 `p_all` 交叉项，保留同一个图、同一个 `Za' L Za`），应当：
1. 去掉图项对 B2 水平的破坏性抵消，使 C2R 的 bias/尺度回到 B2 附近；
2. 保留“修正场在 UVR 图上平滑”的先验；
3. 如果 UVR 局部几何真的含有残差条件信号，C2R 应接近甚至超过 C0；若没有，
   C2R 会停在 C0 附近但没有可测增益。

**竞争假设**：图项从来就没有 UVR 几何增量（诊断 R3：随机图 C3 的 MAE 不差于 C2）。
若如此，C2R 只会变成一个更温和的收缩解：MAE 接近 C0，但 `delta_mae` 仍 > −0.0020，
Pearson 与逐维 R² 也不会出现可用增益；随机图 C3R 与 C2R 同量级。

## 2. 只改的一个因素

| 项 | 修复前（research / FIX2 的 C2P 复现） | FIX2 候选（C2R） | 是否改变 |
|---|---|---|---|
| 图惩罚目标 | `(p_all + Za w)' L (p_all + Za w)` | **`(Za w)' L (Za w)`** | **唯一改变** |
| 图节点 | 400 训练标签 + 7,562 无标签 = 7,962 | 完全相同（不含 fold0 文本） | 否 |
| 图构造 | k=10、cosine、binary、symmetric、symmetric-normalized L | 完全相同 | 否 |
| UVR 特征 | `uvr_lb` / `uvr_ulb`，L2 归一化 | 完全相同 | 否 |
| B2 特征/预测 | 冻结 folds0–4 的 z/p，逐 fold 用无标签统计 z-score | 完全相同 | 否 |
| 读出 | 769 维（768+bias），闭式 L2 LapRLS，α=0.1、λ=0.1 | 完全相同 | 否 |
| 训练行/特征 | 400 条 folds1–4 的 B2 OOF z/p | 完全相同 | 否 |
| 折外预测 | `clip(p_hold0 + Z_hold0 W)` | 完全相同 | 否 |
| 对照 | C0=B2、C1=λ=0、C2P=原目标 | 同脚本同 seed 重算 C0/C1/C2P | 否 |
| 负控制 | C3=节点置换随机图（原目标） | C3R=同一 7,962 节点集的置换图，**残差目标** | 仅随目标变化 |
| 数据/seed/fold | seed0、fold0、100 条折外 | 完全相同 | 否 |

**没有**改 λ、α、k、图核、图节点、特征、编码器、训练预算、学习率、读出容量、clip、判据；
**没有**扫任何超参；**没有**读 DEV/TEST；**没有**使用 fold0 标签拟合或选臂。

## 3. 机制差异

修复前（C2P）：

```
J_P(w) = ||Zl w - r||^2 + gamma (p_all + Za w)' L (p_all + Za w) + alpha ||w||^2
A = Zl'Zl + alpha I + gamma Za' L Za
b = Zl'r - gamma Za' L p_all
w = A^{-1} b
```

FIX2（C2R）：

```
J_R(w) = ||Zl w - r||^2 + gamma (Za w)' L (Za w) + alpha ||w||^2
A = Zl'Zl + alpha I + gamma Za' L Za          # 与 C2P 完全相同
b = Zl'r                                       # 去掉 -gamma Za' L p_all
w = A^{-1} b
p_hold = clip(p_hold0 + Z_hold0 w, 0, 1)
```

两式的差**只有** `b` 中的交叉项 `-gamma Za' L p_all`，即“图惩罚是否把 B2 的绝对水平
也当作要平滑的目标”。`p_all` 只出现在这一项；C2R 完全不使用 `p_all` 拟合，因此也不
存在“图 P 场混用五个模型”的通道。`Za' L Za`、`gamma`、图、λ、α、W 维度全部不变。

## 4. 预注册预测（运行前写死）

- **C2P 复现**：应与 research C2 逐位一致（macro MAE 0.268379，差 <1e-6）。
- **C2R 最可能 FAILED**：
  - macro MAE **0.155–0.200**；比 C2P 好 0.07–0.11，但比 C0 差 0.003–0.048；
  - Pearson **0.30–0.58**；bias 从 C2P 的约 −0.12 回到约 0 附近；
  - `min_per_dim_r2` **−0.3 到 +0.2**（不再出现 C2P 的 −1.09）。
- **通过门槛的概率很低**：诊断 R4 的 oracle affine 上限是 C0 0.151865 → 0.149751
  （Δ −0.002113），而 FIX2 严格 gate 要求 C2R ≤ 0.149865，只剩 0.000113 的余量；
  100 条样本的配对 CI 宽约 0.046。C2R 必须几乎精确地落在 oracle 上限才可能 FIXED。
- **随机图 C3R**：预计 MAE 与 C2R 同量级（差 <0.02），Pearson 明显更低；若 C2R 明显
  优于 C3R，才支持“UVR 局部几何”解释。
- **最可能的结论**：C2R 去掉图项的破坏性交叉项后**不再比 C2P 差**，但仍不能比 B2
  好 0.002；MRR 关闭，且失败原因从“图节点覆盖/交叉项”收敛为“UVR 图对 B2 残差没有
  可用条件信号”。

## 5. 判定规则（与 prompt 一致，并保留诊断要求的护栏）

- `control_mae` = C0 B2 的 macro MAE（同脚本、同 seed、同 fold0 B2 checkpoint）。
- `candidate_mae` = C2R（残差目标 λ=0.1）的 macro MAE。
- `delta_mae = candidate_mae - control_mae`；`delta_pearson = C2R Pearson - C0 Pearson`；
  `min_per_dim_r2 = min_VAD R²(C2R)`。
- 字面条款：`delta_mae <= -0.0020` **或** (`delta_pearson >= +0.0050` 且
  `min_per_dim_r2 >= -0.10`)。
- 护栏（诊断 §9.3）：`candidate_mae <= control_mae + 0.0020`。
- `status = FIXED` 仅当字面条款与护栏同时通过；否则 `FAILED`。
- 无论结果如何，保留预测、读出权重（闭式“checkpoint”）、日志、config 和 run_history。

## 6. 计算与隔离

- 纯 CPU 闭式线性代数；没有 GPU 训练命令，不获取 GPU flock（Supervisor 已持锁）。
- 只读冻结的 `mrr_fold0/features/` 与 `MRR_run_config.json`；先验证 24 个输入 SHA-256。
- fold0 标签只在所有 W 冻结、预测落盘后读取用于指标；C0/C1/C2P/C2R/C3R 的预测与指标
  在同一次运行中生成。
- 单 seed、单 fold、100 条折外；不做多 seed/五折，不做事后维度挑选。
- 不重复 FIX1 的“图节点是否包含折外文本”调整；FIX2 固定原 7,962 节点图。

## 7. 与 FIX1 的关系

FIX1 的结论是“图项直接覆盖折外点也没有增益”；FIX2 不再改覆盖，而是改**图项惩罚什么**。
两者是同一候选的两个独立单因素检验：FIX1 检验“覆盖/transduction”，FIX2 检验
“惩罚目标/绝对预测 vs 残差修正”。FIX2 不把 FIX1 的 C2T 当作对照（避免同时改节点与目标）；
主对照仍是同脚本同 seed 的 B2 C0，C2P 是 research 的逐位复现。
