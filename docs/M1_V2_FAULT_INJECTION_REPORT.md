# M1_V2 Fault Injection Report

日期：2026-12-02

## H-U target 故障注入（8/8 拒绝）

使用真实 `lb250_s0_f1_raw` target 的临时副本：

| 注入 | 结果 |
|---|---|
| metadata fold 错误 | REJECTED |
| metadata seed 错误 | REJECTED |
| metadata budget 错误 | REJECTED |
| metadata init 错误 | REJECTED |
| fused SHA 错误 | REJECTED |
| u_ids 顺序反转 | REJECTED |
| target NaN | REJECTED |
| target shape 错误 | REJECTED |

## 其他已验证

- 第二个 Supervisor 启动：`another supervisor is active`（锁拒绝）。
- 缺失 RankUp checkpoint：`check_run` 返回 `missing checkpoint`。
- 篡改 RankUp checkpoint budget：`check_run` 拒绝。
- 主控退出：Supervisor 自动保存 `failures/<timestamp>_runner_exit/` 并重启，最多 3 次。

## 未完成

- 90 单元完整故障注入矩阵（每一臂的损坏 OOF 注入）。
- 250/1000 smoke 故障恢复。

结论：H-U 专项故障注入 PASS；完整故障矩阵未完成。
