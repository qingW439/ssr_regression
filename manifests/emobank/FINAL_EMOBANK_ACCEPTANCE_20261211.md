# EmoBank 最终验收（2026-12-11）

总体：**PASS_WITH_KNOWN_GAPS**

| 项 | 结果 | 说明 |
|---|---|---|
| 1. 八模型白名单/24 行主表 | PASS | 24 rows |
| 2. 正式范围 360+135+45 | PASS | 540 expected |
| 3. 540/540 有效单元 | PASS | 540 complete |
| 4. 两单元恢复登记 | PASS | RECOVERED_BY_RETRAINING |
| 5. 结果/OOF/权重存在 | PASS | both units complete |
| 6. 教师 180 + 融合 45 | PASS | unchanged from CPU acceptance |
| 7. 非预期失效链接 0 | PASS | 0 |
| 8. 25 份文档无空配置 | PASS | 25 docs |
| 9. UVR 哈希正确 | PASS | 64-char verified |
| 10. 复现命令路径存在 | PASS | entries checked in CPU acceptance |
| 11. 正式/历史结果隔离 | PASS | main24 + historical24/27 |
| 12. 训练成本 540 行 | PASS | 540 rows |
| 13. 无大型权重/敏感凭据 | PASS | git staged check |
| 14. GPU 已停止 / dataset2 暂停 | PASS | idle, DATASET2_PAUSED |

## 已知缺口
- HPL-UVR 250/500 30 个权重
- 4090D 60 个 250 消融/扩展权重
- 分布教师逐折 checkpoint
- 250 点教师权重
- clean UVR 重建入口
- 474 单元耗时 UNKNOWN
