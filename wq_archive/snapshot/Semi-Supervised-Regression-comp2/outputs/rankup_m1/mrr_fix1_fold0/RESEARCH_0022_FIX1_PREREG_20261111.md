# RESEARCH_0022 / MRR 第 1 次针对性修复：预注册（2026-11-11）

**任务**：`RESEARCH_0022_FIX1`，candidate = `RESEARCH_0022`（MRR）。
**输入诊断**：`work/m1_failure/RESEARCH_0022_ROOT_CAUSE_20261111.md`（R1：图正则是 inductive，
fold0 的 100 条折外文本不在图里；图项只能通过 769 维 W 间接影响折外预测）。
**状态**：本文件在运行任何 FIX1 指标之前写死；只跑 seed0 fold0 的 CPU 闭式解，不训练编码器。

## 1. 修复假设（H_F1）

如果 R1 是主因，那么把 fold0 的 100 条**文本**（只用 UVR 特征，不用标签）加入图，让
无标签 UVR 图的平滑项**直接作用在折外预测上**（transductive），应当第一次给图项一个
直接影响 fold0 的通道。若 UVR 局部几何含有可用的条件信号，C2′（transductive λ=0.1）
应比 C1（λ=0 inductive 读出）更接近 C0（B2），并可能缩小与 C0 的 0.1165 差距。

**竞争假设**：图项只是通用压缩/平滑，没有 UVR 几何增量；transduction 只会把 C2 的
压缩搬到折外点，不能产生 C2 相对 C1 之外的可用排序信息。诊断的 R3（随机图 C3 的 MAE
不差于 C2）与 R4（线性输出阶段 oracle affine 上限约 0.002）支持这一竞争假设。

## 2. 只改的一个因素

| 项 | 修复前（research） | FIX1 | 是否改变 |
|---|---|---|---|
| 图节点 | 400 训练标签 + 7,562 无标签 = 7,962 | 400 + 7,562 + **100 条 fold0 文本** = 8,062 | **唯一改变** |
| fold0 标签 | 不进图、不进拟合 | 仍不进图、不进拟合；只在预测冻结后评估 | 否 |
| UVR 特征 | `uvr_lb` / `uvr_ulb`，L2 归一化，cosine | 同一特征；fold0 节点用 `uvr_lb` 对应行 | 否 |
| 图构造 | k=10、binary、symmetric、symmetric-normalized L | 完全相同 | 否 |
| 读出 | 769 维（768+bias），闭式 L2 LapRLS，α=0.1、λ=0.1 | 完全相同（n 随节点数变为 8,062，γ=400λ/n 按同一公式） | 否 |
| 训练行/特征 | 400 条 folds1–4 的 B2 OOF z/p | 完全相同 | 否 |
| 折外预测 | `clip(p_hold0 + Z_hold0 W)` | 完全相同 | 否 |
| 对照 | C0=B2、C1=λ=0 | 同脚本同 seed 重算 C0 指标与 C1 | 否 |
| 负控制 | C3=节点置换随机图 | C3′=同一 8,062 节点集的置换图（同一 seed） | 仅随节点集变化 |
| 数据/seed/fold | seed0、fold0、100 条折外 | 完全相同 | 否 |

**没有**改 λ、α、k、图核、特征、编码器、训练预算、学习率、读出容量、clip、判据；
**没有**扫任何超参；**没有**读 DEV/TEST。

## 3. 机制差异

修复前：图惩罚只覆盖 400+7,562 个节点；折外 100 条不在 `Z_all/P_all` 中，图项只能
通过改变 W 间接影响它们（R1）。

FIX1：`Z_all/P_all` 增加 100 行 fold0 文本的 `z_hold0/p_hold0`（与折外预测同一 fold0
模型、同一标准化空间），图 Laplacian 为 8,062×8,062。闭式解

```
A = Zl'Zl + αI + (400λ/n) Za' L Za
b = Zl'r - (400λ/n) Za' L p_all
w = A^{-1} b,  n = 8062
```

中，`Za' L Za` 与 `Za' L p_all` 现在包含折外行，因此折外预测被邻域直接平滑；但折外
**标签**从未进入 `r`、`A` 或 `b`。这是“图节点是否包含折外文本”的单因素干预。

## 4. 预注册预测（运行前写死）

依据诊断 §8.2：

- 最可能：**FAILED**。macro MAE **0.24–0.28**，Pearson **0.15–0.25**，
  min per-dim R² **−0.9 到 −0.6**；严格门槛 `candidate ≤ 0.149865` 不成立。
- F1 要把 C2 从 0.268 降到 ≤0.149865，需要再改善 ≥0.118（−44%）；C2 相对 C1 的全部
  改善只有 0.119，且是把发散读出压回，不是条件信号。
- 随机图 C3′ 预计与 C2′ 同量级（MAE 差 <0.02），Pearson 接近 0；若 C2′ 明显优于 C3′
  才支持“UVR 局部几何”解释。
- 如果意外通过（严格 gate + 护栏 + 逐维 R²），才允许进入 FIX2；否则关闭 MRR，不跑 FIX2。

## 5. 判定规则（与 prompt 一致，并加诊断要求的护栏）

- `control_mae` = C0 B2 的 macro MAE（同脚本、同 seed、同 fold0 B2 checkpoint）。
- `candidate_mae` = C2′（transductive λ=0.1）的 macro MAE。
- `delta_mae = candidate_mae - control_mae`；`delta_pearson = C2′ Pearson - C0 Pearson`；
  `min_per_dim_r2 = min_VAD R²(C2′)`。
- 字面条款：`delta_mae <= -0.0020` **或** (`delta_pearson >= +0.0050` 且
  `min_per_dim_r2 >= -0.10`)。
- 护栏（诊断 §9.3）：`candidate_mae <= control_mae + 0.0020`。
- `status = FIXED` 仅当字面条款与护栏同时通过；否则 `FAILED`。
- 无论结果如何，保留预测、读出权重（闭式“checkpoint”）、日志、config 和 run_history。

## 6. 计算与隔离

- 纯 CPU 闭式线性代数；没有 GPU 训练命令，不获取 GPU flock（避免与 Supervisor 死锁）。
- 只读冻结的 `mrr_fold0/features/` 与 `MRR_run_config.json`；先验证输入 SHA-256。
- fold0 标签只在所有 W 冻结、预测落盘后读取用于指标；C0/C1/C2′/C3′ 的预测与指标
  在同一次运行中生成。
- 单 seed、单 fold、100 条折外；不做多 seed/五折，不做事后维度挑选。
