# M1_V2 Complete Interface Audit

日期：2026-12-02
HEAD：`3798550`
状态：**接口审计通过（核心 E1–E6），GPU smoke 门槛未全部通过，正式队列保持暂停。**

## 结果

- 90 个单元：3 budgets × 3 seeds × 5 folds × 2 inits。
- 1170 个独立产物路径（教师、融合、H-U target、P-CE、6 个学生、checkpoint/OOF 目录）。
- 路径重复：**0**。
- H-U target 路径包含 budget/init/seed/fold，f0 与 f1 不再共享文件。
- H-U 故障注入 8/8 拒绝：
  - fold/seed/budget/init 错误
  - fused SHA 错误
  - u_ids 顺序错误
  - target NaN
  - target shape 错误
- 已完成产物审计：**21 个 VALID，0 个 INVALID，519 个 MISSING**。
- 旧 H-U f0 结果（raw/uvr_v2）使用旧 `hu_targets.npz`，已移入
  `m1_v2_final/formal/quarantine/old_hu_path/`，标记 **REQUIRES_RERUN**，未删除。

## 已修复

| 问题 | 根因 | 修复 | 影响 |
|---|---|---|---|
| H-U 调用 `train_hdt.py --arm hu` | 调度器按 HDT 入口分派 H-U | H-S/H-U 改用 `train_hist.py` | 工程调度 |
| `hu_targets.npz` 跨 fold 复用 | 路径不含 seed/fold | 路径改为 `hu_targets_s{seed}_f{fold}.npz` | 工程路径 |
| fusion 无法导入 semilearn | 入口缺 repo root | 加 `sys.path` | 工程 |
| GPU 守卫依赖 `/dev/nvidia0` | 节点缺失但 CUDA 可用 | 改为 `torch.cuda` | 工程 |

未修改模型结构、损失、超参、数据划分或评价方式。

## 门槛状态

| 项目 | 状态 |
|---|---|
| 90 单元路径唯一 | PASS |
| H-U 身份隔离/故障注入 | PASS |
| 现有产物审计 | 21 VALID / 0 INVALID |
| 250/500/1000 正式入口参数化 | 静态/路径 PASS |
| GPU smoke 250/500/1000 全预算 | **未完成**（仅 500 旧 smoke） |
| H-U f0 重跑 | **PENDING** |
| 正式队列 | **PAUSED** |
