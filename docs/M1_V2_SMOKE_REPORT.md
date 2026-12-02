# M1_V2 Smoke Report

日期：2026-12-02
状态：**部分通过，未达到全预算 smoke 门槛。**

## 已通过

- `m1_v2_final/_smoke/`：500 标签 s0f1，Raw + UVR-v2。
- 4 教师、融合、H-S、HDT-M、HDT-D、P-CE 预训练/学生、RankUp 短步数均完成。
- 产物不进入正式表。

## 未完成

- 250 / 1000 标签 smoke。
- H-U 专用 smoke（当前 H-U 通过正式单元 `lb250_s0_f1` 全量训练验证，新 target 路径）。
- 故障注入后的恢复 smoke。

## 现有正式产物审计

- VALID：21
- INVALID：0
- MISSING：519
- 旧 H-U f0 raw/uvr_v2：旧 target 路径，已 quarantine，REQUIRES_RERUN。

## 结论

不能标记 `SMOKE_PASS_ALL_BUDGETS`；正式队列保持暂停。
