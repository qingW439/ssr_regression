# M1_V2 部分产物恢复与 Supervisor 可靠性报告

日期：2026-12-02
HEAD：`3e7c4e7`
状态：**MAINTENANCE；正式队列仍未放行。**

## 1. 本轮实现

- 新增 `tools/v2_stage_recovery.py`：
  - `quarantine()`：把非空无效阶段移动到 `m1_v2_final/formal/quarantine/`，保存原路径、时间、原因、全部文件大小和 SHA256。
  - `ensure_clean()`：先调用真实 status 校验；有效则复用，无效则隔离后重建干净输出。
- `tools/run_v2_formal_core.py` 已接入全部 13 个阶段：
  - 4 个教师、融合、H-U target、H-S、HDT-M、HDT-D、H-U、P-CE 预训练、P-CE 学生、RankUp。
  - 不再因 `FileExistsError` 或半成品文件直接终止；先隔离再重训。
- 教师/融合/H-U target/P-CE 检查失败时会先 quarantine，不会删除或覆盖。
- 存量正式产物未移动、未删除；旧 H-U f0 仍保持在既有 quarantine 目录。

## 2. 1170 阶段故障注入

`tools/test_v2_recovery_matrix.py`：

- 90 单元 × 13 阶段 = **1170/1170**。
- 每阶段创建部分文件/部分目录，调用真实 `quarantine()`。
- 结果：**1170/1170 隔离成功**；原路径清空；quarantine 中保留 manifest 和文件 SHA。
- 有效文件测试：`ensure_clean()` 复用且不隔离。
- 结果文件：`m1_v2_final/RECOVERY_TEST_RESULTS.json`。

注意：该测试验证的是“部分产物隔离 + 清理路径 + 复用判定”机制，不等于 1170 个阶段都完成了真实训练并验收通过。

## 3. Supervisor 测试

`tools/test_v2_supervisor.py`：

| 测试 | 结果 |
|---|---|
| STOP 标志存在 | 不启动队列，正常退出 |
| 重复 Supervisor | 锁拒绝：`another supervisor is active` |
| 未启动正式 runner | 无 `run_m1_v2_all` / `run_v2_formal_core` 进程 |
| GPU 锁 | 保持释放/无人抢占 |

结果：`m1_v2_final/SUPERVISOR_TEST_RESULTS.json`。

未覆盖：代码漂移导致的 BLOCKED、重试上限耗尽后的真实恢复链（此前已实际发生并记录，但未作为独立自动化测试重放）。

## 4. 既有产物

`EXISTING_ARTIFACTS_AUDIT.json`：

- 1170 阶段中 **49 VALID / 0 INVALID / 1121 MISSING**。
- 21 个学生运行有效。
- 2 个旧 H-U f0（raw/uvr_v2）在 `formal/quarantine/old_hu_path/`，**REQUIRES_RERUN**。
- 这些旧结果未删除、未覆盖。

## 5. 未完成，禁止放行

| 门槛 | 状态 |
|---|---|
| 1170 阶段隔离机制 | PASS |
| Supervisor STOP/重复启动 | PASS |
| 1170 阶段真实训练恢复至完成 | **未执行** |
| H-U f0 两个正式单元重跑 | **未执行** |
| 250/500/1000 全矩阵正式运行 | **未启动** |
| E0/C-S/C-U/controls/probe/P-Mix/外部对比 | 未实现 |
| 正式队列恢复 | **禁止** |

`SUPERVISOR_STOP` 保留，Supervisor 保持 MAINTENANCE，GPU 无正式训练进程。

## 6. 代码冻结

- HEAD：`3e7c4e7`
- 工作区：干净
- `FINAL_CODE_SHA256.json`：21 个代码文件 SHA
- 模型结构、损失、超参、数据划分、初始化协议未修改。
