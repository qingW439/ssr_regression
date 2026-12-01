# M1_V2 常驻监督与自动恢复报告

日期：2026-12-02
HEAD：`aa1671a`
状态：**核心队列运行中；Supervisor 常驻；补充实验仍未实现。**

## 1. 当前运行

| 项目 | 实际值 |
|---|---|
| 主控 | `run_m1_v2_all.py --execute --resume --no-prompt` |
| Supervisor | `tools/supervise_m1_v2.py`，PID 6957 |
| GPU | RTX 4090 24 GB，CUDA 可用 |
| GPU 锁 | `locks/gpu0.lock`，已被队列持有 |
| 状态文件 | `m1_v2_final/SUPERVISOR_STATE.json` |
| 监督日志 | `m1_v2_final/SUPERVISOR.log` |
| 实验日志 | `m1_v2_final/AUTONOMOUS_RUN.log` |
| 核心状态 | `m1_v2_final/AUTONOMOUS_RUN_STATE.json` |

截至本报告，`lb250_s0_f0_raw` 已完成教师、融合、H-U target、H-S、HDT-M、HDT-D、H-U，正在 P-CE 学生训练。

## 2. Supervisor 能力

- 每 30 秒检查主控进程、GPU、GPU 锁、日志更新时间和当前单元。
- 通过 PID + `/proc/<pid>/stat` starttime 识别进程，防 PID 复用误判。
- 主控退出时保存失败现场到 `m1_v2_final/failures/<timestamp>_runner_exit/`：
  - 完整日志尾部
  - meta/state
  - Git 状态与 HEAD
  - GPU 状态
  - Traceback 段
- 自动以 `--resume` 重启主控，最多 3 次。
- 失败单元产物不删除、不伪装成功；核心队列按 status 校验复用已完成单元。
- 模型代码 SHA 清单固定；若 `train_hdt.py`、`train_hist.py`、`train_teacher_hist.py`、`pretrain_vad_repr.py`、`dataset_protocol_v2.py`、`budget_protocol.py`、`initialization.py`、`artifact_meta.py`、`hist_loss.py`、RankUp、H-U target、formal core 等发生变化，标记 `BLOCKED_CODE_DRIFT`，禁止自动重启，避免 90 单元使用不同模型代码。
- 重复启动检测：第二个 Supervisor 尝试获取 `locks/supervisor.lock` 会失败；实测返回 `another supervisor is active`。
- 进度超时只标记 `STALL_WARNING`，不杀训练进程。

## 3. 实际诊断案例：H-U 失败

第一次运行在 `lb250_s0_f0_raw` 的 H-U 失败：

```text
train_hdt.py: error: argument --arm: invalid choice: 'hu'
```

根因：正式队列错误地把 H-U 分派给 `train_hdt.py`，而 H-U 属于 `train_hist.py --arm hu`。

修复：`tools/run_v2_formal_core.py` 改为 H-S/H-U 使用 `train_hist.py`，HDT-M/HDT-D 使用 `train_hdt.py`；提交 `5402d95`。
修复后 H-U 已成功完成，队列继续 P-CE。

该错误属于入口调度错误，不改变模型、损失、数据或训练参数。

## 4. 重启与系统服务

- 容器 `systemctl is-system-running` 返回 **offline**，没有可用 systemd。
- 当前使用 `nohup/setsid`，**容器重启后不会自动恢复**；需要重新执行 `tools/start_m1_v2_supervisor.sh` 和 `run_m1_v2_all.sh --resume`。
- 未创建虚假的 systemd 服务。

## 5. Harness 后台接口

当前环境未发现可直接、正式调用的 Harness 后台 Agent CLI/API。因此：

- Supervisor 能持续监控、保存诊断现场、做安全重试与断点恢复。
- **不能声称 Harness 模型本身在后台持续分析代码**。
- 复杂代码修复仍需 Harness 会话介入；Supervisor 不会自动修改模型、损失、数据或训练协议。

## 6. 当前边界

- 核心 E1–E6 队列运行中。
- E0、C-S/C-U、教师数量、Shuffle/Constant、Probe、P-CE-3575、P-Mix 仍未接入，最终只能形成 `M1_V2_PARTIAL`。
- 所有模型代码变更必须走独立提交并重新审计；Supervisor 已启用代码漂移拦截。
