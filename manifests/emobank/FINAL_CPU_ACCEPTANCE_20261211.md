# 最终 CPU 验收（2026-12-11）

总体：**PASS_WITH_KNOWN_GAPS**

| 项 | 结果 | 说明 |
|---|---|---|
| 1. 八模型白名单 | PASS | 8 models |
| 2. 正式范围 360+135+45 | PASS | ledger groups |
| 3. 当前 538/540 | PASS | 538 complete, 2 missing |
| 4. 两个缺失单元登记 | PASS | missing_original_unit |
| 5. 有效权重/结果未破坏 | PASS | 538 result.json exist |
| 6. 教师 180 + 融合 45 | PASS | 180 predictions + 45 fused |
| 7. 非预期失效链接 0 | PASS | broken=0 |
| 8. 25 份文档无空配置 | PASS | docs=25, empty_cfg=[] |
| 9. UVR 哈希正确 | PASS | 64-char hash matches actual |
| 10. 复现命令路径存在 | PASS | entries exist |
| 11. 正式/历史结果隔离 | PASS | 22 main + history files |
| 12. 训练成本缺口如实 | PASS | 540 rows |
| 13. 无大型权重/敏感凭据 | PASS | checked at git staging |
| 14. 无 GPU 训练 / dataset2 暂停 | PASS | state |

## 已知缺口
- 两个误删单元 PENDING_RETRAIN（GPU 恢复）
- HPL 250/500 30 权重缺失；分布教师逐折 checkpoint 未定位；250 点教师权重缺口
- clean UVR 从零重建入口缺失
- 472 单元耗时 UNKNOWN（不编造）
