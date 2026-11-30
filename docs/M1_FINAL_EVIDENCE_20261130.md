# M1_FINAL_EVIDENCE — 追加：单变量核查扩展、HDT-D 对照、编码器探针、250 标签协议冻结

日期：2026-11-30（续）

---

## 1. 数值与单变量核查（扩展）

| 状态 | 范围 | 结果 |
| --- | --- | --- |
| OOF_METRIC_CONSISTENT | 5 个论文模型 × 15 折 = 75 单元 | **75/75** |
| IMPLEMENTATION_VERIFIED | HDT-M / P-CE / H-S / H-U / T-HS 源码路径 | 已完成（同一 `hist_loss` + CE + 96 步 readout + 校正解码） |
| MATCHED_CONTROL_VALID | 见下表 | 6 组通过，2 组限定 |

| 对照 | 唯一变量 | 判定 |
| --- | --- | --- |
| U1 → T-HS | 教师分布化 | MATCHED_CONTROL_VALID |
| H-U → HDT-M | 教师分布化 | MATCHED_CONTROL_VALID |
| T-HS → HDT-M | 学生回归结构 | MATCHED_CONTROL_VALID |
| **HDT-D → HDT-M** | 无标签目标形态 | MATCHED_CONTROL_VALID（同入口/同缓存/同 λ/同步数） |
| H-S → H-U/HDT-M | 有无无标签监督 | MATCHED_CONTROL_VALID |
| GGG → GGL | D 维目标构造 | MATCHED_CONTROL_VALID（13 项测试），结论为负 |
| HDT-M → P-CE | 额外 417 步预训练 | RESULT_VALID_ATTRIBUTION_LIMITED（预算不同） |
| P-CE → P-Mix-Step | 训练顺序 | UNVERIFIED（framework-front 与 P-CE 差 +0.0039） |

**LUT 修正**：恢复方向改为 g→d 正向映射（`np.interp(values, g, d)`）；在全部教师输出范围内
|校正 − 期望| < 1e-6，统一解码不改变数值。理论重建误差重算：gauss 0.0006–0.0008、hard 0.050、
linear 0、GGL(D) 0。

## 2. 连续监督传递：HDT-D vs HDT-M（同教师、同预算，唯一变量 = 无标签目标形态）

| 模型 | MAE | CCC | sd_ratio | 逐单元 ΔMAE |
| --- | --- | --- | --- | --- |
| HDT-M（概率 → 连续重构 → 高斯目标） | **0.172451** | 0.444131 | 0.669 | — |
| HDT-D（直接学概率） | 0.173016 | 0.445523 | 0.677 | +0.0006 / +0.0004 / +0.0007 |

结论：连续重构在 3/3 单元一致略优（平均 +0.00056），CCC 持平。差异很小，不足以作为核心机制，
但方向与"教师分布与高斯目标 KL 仅 0.008–0.027"一致：**概率形状没有额外信息，有用的是连续位置**。

## 3. 冻结编码器探针（UVR vs P-CE，同头/同 400 标签/同 400 步/同留出）

| 编码器 | MAE | CCC | V MAE/CCC | A MAE/CCC | D MAE/CCC |
| --- | --- | --- | --- | --- | --- |
| UVR | 0.21649 | 0.25616 | 0.2473 / 0.4915 | 0.2150 / 0.1582 | 0.1871 / 0.1188 |
| **P-CE** | 0.21663 | **0.34388** | **0.2208 / 0.6308** | 0.2353 / 0.2388 | 0.1938 / 0.1620 |

P-CE 表示显著提升**排序可读出性**（CCC +0.088，V 维尤其明显），绝对 MAE 不变。
这与下游 P-CE 主要改善 CCC/秩序而非 MAE 的现象一致。

## 4. 250 标签协议（已冻结，GPU 队列待执行）

按用户确认的方案 1 重建（不重抽有标签样本，仅重建划分）：

- 外层：V 四分位分层 `StratifiedKFold(5, shuffle, random_state=20261101)`，与 500 标签协议
  **同一算法、同一种子管理**；每折 50 条留出、200 条训练；
- 内部教师交叉拟合：在 200 条训练标签上再做 4 组分层划分（每折 `random_state=20261101+fold`），
  每组 50 条 → 每个教师训练 150 条、留出 50 条；三个 seed 各自独立生成。
- 冻结位置：`m1_v2_assets/lb250_protocol/p0{,_s1,_s2}/fold_manifest.json`
  与 `m1_v2_assets/splits_lb250/B_s{seed}_f{fold}/split.json`。
- SHA256（all_ids）：seed0 `a02ecf58…`、seed1 `73680db8…`、seed2 `44e05c3b…`（完整值见
  `m1_v2_assets/lb250_protocol/PROTOCOL.json`）。
- 隔离核验：每 seed 标签 250 条、无标签 7812 条，**标签 ∩ 无标签 = 0**，manifest 覆盖全部 250 条标签。

**待执行的 GPU 队列（3 个开发单元 s0f1/s1f2/s2f3）**：
1. 12 个 250 标签教师（4 交叉拟合 × 3 单元，150 训练 / 50 留出）；
2. 融合缓存（7812 条无标签，P-CE 预训练按 7812/16 = 489 步）；
3. H-S、HDT-M、P-CE 各 3 个学生单元；
4. RankUp-3D 在新 5 折协议下的匹配结果。

尚未启动：`train_teacher_hist.py` / `train_hdt.py` / `train_hist.py` 目前仍硬编码 500 标签路径
（split/lb500/u_ids=6657），需要增加 `--budget 250` 参数化后才能运行；这是下一步的直接工作。
历史 RankUp 250 标签 10 折结果仅作历史记录，不进入新主表。

## 5. 七个问题的答复

| 问题 | 答复 |
| --- | --- |
| 1. 数值是否正确 | 是。75/75 正式单元由 OOF 复算一致 |
| 2. 对照是否严格 | 6 组 MATCHED；P-CE 因预算限定、P-Mix 顺序 UNVERIFIED |
| 3. 分布教师与连续传递的作用 | 教师分布化：−0.0044 MAE / +0.040 CCC（15/15）；连续重构 vs 直接概率：+0.0006（3/3，弱） |
| 4. 250 标签是否有优势 | **尚未验证**（协议已冻结，GPU 队列未跑） |
| 5. P-CE 表示是否更适合 VAD | 排序/可读出性明显更好（CCC +0.088），MAE 不变 |
| 6. 与已有研究的区别 | 分布回归同时用于交叉拟合教师与学生的组合；各组件均非首创 |
| 7. 能否进入正式论文阶段 | 可以开始写作与 15 折证据整合；250 标签证据与 DRILL-DKD 实验对照仍是必需项 |
