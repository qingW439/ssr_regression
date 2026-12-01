# M1_V2.1 全矩阵执行状态（NOT READY FOR FORMAL）

日期：2026-12-01
HEAD：`6620ba9` + 本轮全队列修复
状态：**未启动正式实验；`M1_V2_COMPLETE` 未达成。**

## 1. 已完成

### 1.1 完整 250/500/1000 核心队列

新增 `tools/run_v2_formal_core.py`：

- 3 budgets × 3 seeds × 5 folds × 2 init = **90 个单元**
- E1–E6 核心模型：H-S、HDT-M、HDT-D、H-U、P-CE、RankUp-3D
- 每单元：4 教师 → 融合 → H-U target → H-S/HDT-M/HDT-D/H-U → P-CE 预训练+学生 → RankUp
- 断点恢复、状态检查、失败隔离、GPU 锁、独立 `formal/` namespace
- dry-run 结果：`units=90 model_runs=540 teacher_runs=360 pce_runs=180 rankup_runs=90`
### 1.2 H-U V2

- `tools/make_hu_targets.py`：四教师 `u_value_mean`，非单教师、非旧 V1 target。
- target 含 `u_ids`、`target_raw`、`fused_sha256`、4 个 `teacher_sha256`、`init_sha256`、metadata。
- `train_hist.py` 与 `lb250_status.py` 校验顺序/shape/范围/哈希。
- 单元测试通过，篡改 fused SHA 被拒绝。

### 1.3 执行侧修复

- `run_v2_500_matched.sh` 增加 Raw P-CE、Raw HDT-D、UVR HDT-D；删除 `/usr/bin/time`。
- RankUp 强制 CUDA、单次最终评价、保存 checkpoint；验收器已接入。
- lazy semilearn 使 2 GiB cgroup 下可导入；CPU e2e 与 15/15 协议验收通过。

## 2. 尚未实现，因此禁止启动正式矩阵

| 项目 | 状态 | 原因 |
|---|---|---|
| E0 监督参照（MLP 160/640/1600 + Ridge） | **BLOCKED** | 尚无 V2 入口与统一状态检查；旧脚本仍指向 v1 数据 |
| C-S / C-U | **BLOCKED** | 模型代码存在，但未接入 V2 全队列/状态检查 |
| 单教师 vs 四教师正式对照 | **BLOCKED** | 单教师目标/融合入口未完成 |
| Shuffle / Constant 负控制 | **BLOCKED** | 无 V2 control target 生成器与训练分支 |
| P-CE 冻结表示探针 | **BLOCKED** | `tools/probe.py` 仍硬编码旧 UVR/v1 数据 |
| P-CE-3575 计算预算对照 | **BLOCKED** | 状态检查仍按 3200 步正式配置，未定义独立 arm |
| P-Mix-Step（Front/Interleaved） | **BLOCKED** | `src/hdtm/train_pmix.py` 仍使用旧路径、旧 UVR、417 步；尚未迁移 V2 |
| P-Mix Front ↔ P-CE 等价性 | **BLOCKED** | 未完成训练目标/参数更新/初始化一致性证明 |
| 正式矩阵冻结与运行 | **BLOCKED** | 上述入口未齐；GPU 缺失；cgroup 2 GiB |

## 3. 资源阻塞

- `/dev/nvidia0` 不存在；`torch.cuda.is_available()==False`。
- cgroup `memory.max=2 GiB`；CPU 已通过 lazy import/线程/fadvise 适配，真实训练建议 ≥8 GiB。
- UVR-v2 未训练，所有 `uvr_v2` 分支按设计拒绝启动。

## 4. 结论

- 核心 E1–E6 的 90 单元队列已具备 **dry-run 计划**，但尚未运行。
- 任务书要求的补充实验（E0、C-S/C-U、教师数量、负控制、探针、P-Mix、P-CE-3575）**尚未完成 V2 工程实现**。
- 因此：
  - `DATASET_OK`：是
  - `INIT_OK`：否（UVR-v2 未训练）
  - `CODE_OK`：仅核心 E1–E6；补充实验否
  - `FORMAL_MATRIX_COMPLETE`：否
  - `AUDIT_OK`：否
  - `REPORT_COMPLETE`：否

**不得启动正式训练，不得标记 M1_V2_COMPLETE。**
下一步应先完成 E0、controls、probe、P-Mix V2 迁移与 Front 等价性测试，再恢复 GPU 准入。
