<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# 教师框架

## 1. 点教师与分布教师的区别
- **点教师**：RoBERTa+UVR 三维回归器，输出一个 (N,3) 连续值；训练 3200 步 L1 + 96 步 Readout，预测 6000 无标签文本与外层留出。它给 H-U 提供连续 `target_raw`。T-HS 使用四个分布教师的普通期望预测均值。
- **分布教师**：同骨干 + 20-bin HistHead，输出 (N,3,20) 概率；四个教师按 budget/seed/fold 独立训练，给 HDT-M/HDT-D 提供 `u_probs`/`u_pred`。

## 2. 教师训练
点教师入口 `tools/train_point_teacher.py`：`--budget --seed --fold --j --out`，3200 步 L1，batch 16，lr 1e-5，wd 5e-4，layer decay 0.75，96 步 Readout。分布教师入口 `src/hdtm/train_teacher_hist.py`：同样的 3200 步 + 96 步 Readout，损失为高斯/线性/hard 目标 CE（正式为 gauss）。

## 3. 四教师划分
`BudgetProtocol.teacher_unit(j)` 把外层留出之外的训练标签分成 4 个互不重叠 group；教师 j 用其余 group 训练，预测本 group holdout 和 6000 无标签文本。四个教师的 holdout 互为补充，最终学生仍只在外层留出上评价。源码：`src/hdtm/budget_protocol.py:158`。

## 4. 输出字段
分布教师 `.npz`：`hold_ids, train_ids, hold_y, hold_pred, hold_pred_corrected, base_hold_pred, query_ids, query_y, query_pred, u_ids, u_pred, u_probs, budget, u_ids_sha256`。其中 `u_probs` 为 (N,3,20)，`u_pred` 为 (N,3)。180 份 = 4 teachers × 3 budgets × 3 seeds × 5 folds。

## 5. 融合
`src/hdtm/make_fused_fold.py` 读取四个 `u_probs`，检查 ID 顺序/形状/有限性/归一化，取平均并归一化，再 `decode_corrected` 得到 `u_value`；同时保存 `u_value_mean`（四个 `u_pred` 的均值，仅诊断）。45 份融合 = 3 budgets × 3 seeds × 5 folds。输出字段：`u_ids, u_probs, u_value, u_value_mean, budget, u_ids_sha256`。

## 6. 预算/seed/fold 依赖
每个学生单元依赖同 budget/seed/fold 的融合文件；每个融合文件依赖四个同 budget/seed/fold 的教师预测。教师文件与融合文件的 ID 顺序必须与 `unlabeled_ids.npy` 一致，融合入口会显式比较。

## 7. 当前保存情况与缺口
- 180 份独立分布教师预测：完整；
- 45 份融合产物：完整；
- 分布教师逐折 **模型权重** 未定位：只有预测和融合，不能从零重训教师到完全相同 checkpoint；
- 点教师 500 标签 60 份逐折归档；250 点教师权重有缺口；
- 不要把“180 份预测”写成“180 份教师模型权重”。

## 8. 复现命令
```bash
export PROJECT=/root/autodl-tmp/rankup_project
export REPRO="$PROJECT/06_Management/repro_runs/20261212"
export REPRO_OUT="$REPRO/out"
# 先按 docs/research/REPRODUCIBILITY.md 建立 staging
export SSR_ASSETS="$REPRO/01_EmoBank"
export WQ_PROJECT_ROOT="$REPRO"
export WQ_DATASET=emobank
export PY="$PROJECT/04_Shared/environments/envs/rankup/bin/python"
# distribution teacher j
$PY src/hdtm/train_teacher_hist.py --budget 500 --seed 0 --fold 0 --j 0 \
  --out "$REPRO_OUT/teachers/B_s0_f0_j0.npz"
# fusion
$PY src/hdtm/make_fused_fold.py --budget 500 --seed 0 --fold 0 \
  --teacher-dir "$REPRO_OUT/teachers" \
  --out "$REPRO_OUT/fused/B_s0_f0.npz"
```
正式资产路径以 `BudgetProtocol.teacher_path()`/`fused_path()` 为准；不要把输出写到 `work/` 之外的正式目录以免覆盖。
