# PHASE STATUS — 第一创新点正式主对比实验完善（Round 1 更新）

> 2026-12-10 15:05 CST。**未启动任何训练**（GPU 不可用）。本轮完成：预检、复用核验、`--budget` 扩展、缺失任务清单、GPU-ready 队列。

## 0. 预检（实测，2026-12-10 14:57）

| 项 | 结果 |
|---|---|
| 当前主机 GPU | **不可用**：`/dev/nvidia*` 不存在；`nvidia-smi` Permission denied；`torch.cuda=False`（驱动 595.71.05 在 `/proc/driver/nvidia`，容器无设备节点 = AutoDL 无卡模式） |
| 4090D / 第二主机 | **不可达**：`i-2.gpushare.com:49970`（140.210.209.209）与 `i-1.gpushare.com:16875`（122.9.140.87）TCP 均不可达 |
| 磁盘 | 570G，488G used，**83G free**；inode 5% |
| SRV-SLSTM / GaussianMatch | **无实现代码** |
| 正式代码 | `research/wq-formal`@76f0acc；新增 `research/wq-compare`@d2c2b1d（本地） |

## 1. 分阶段结论

| 阶段 | 结论 |
|---|---|
| 一 双主机核验 | **PARTIAL / BLOCKED**（4090 完成；4090D 不可达） |
| 二 存储/环境 | **PASS（存储）/ BLOCKED（GPU）** |
| 三 复用检查 | **PASS**（见 §2） |
| 四 固定协议 + 代码准备 | **PASS**（`--budget` 扩展 + 队列，见 §3） |
| 五 统一编码器 250/1000 | **BLOCKED（GPU）**，缺 120 |
| 六 HPL-UVR 1000 | **BLOCKED（GPU）**，缺 15；250/500 可复用 |
| 七 SRV-SLSTM / GaussianMatch | **BLOCKED**（无代码 + 无 GPU） |
| 八 队列/验收 | **READY**（队列已提交，缺 GPU 无法执行） |
| 九 结果汇总 | **PARTIAL**（可汇总现有 OOF） |
| 十 版本归档 | **PASS（本地）/ push 受限** |

## 2. 复用核验（关键修正）

内部适配模型 `result.json` 确认在新协议 + 正式 UVR + 3200+96：
- `init_weight_sha256 = a4c4cc…`、`u_ids_sha256 = 451ee0…`、`n_train=400/n_hold=100/n_unlabeled=6000`。
- `train_hpl.py` / `train_rcus.py` 均 **3200 步 + 96 步 Readout + UVR 初始化**。

**但**代码对比显示内部与统一编码器实现**不一致**：
- 内部 RCUS：`loss = L1 + w_u*Lu + w_r*Lr`（w_u/w_r/alpha/tau）；matched SSR-RCUS-UVR：`loss = l1 + arc_lb*lsup + arc_ulb*luns`（arc_lb/arc_ulb/alpha/cutoff）。diff 408 行。
- 内部 RankUp：`loss_reg + arc_weight*loss_arc + rrc_weight*rrc`（含 RRC）；matched RankUp+RDA-UVR：RDA 目标 + `arc_ratio*(lsup+arc_ulb*lu)+ulb_ratio*warm*reg_u`。diff 416 行。

**结论**：内部 HPL/RCUS/RankUp **不能直接冒充** 主表的 HPL-UVR / SSR-RCUS-UVR / RankUp+RDA-UVR。主表应以 `src/matched/` 为准补 250/1000；内部适配保留为“适配变体/扩展”。（HPL 例外：`src/matched/` 无 HPL 实现，内部 `train_hpl.py` 是唯一 HPL-UVR，可复用 250/500、补 1000。）

## 3. 代码准备（已提交，GPU-ready）

- 分支 `research/wq-compare`（worktree `ssr_compare`），基线 `76f0acc`。
- `5a52545`：`src/matched/train_{mean_teacher,rankuprda_uvr,rcus_uvr}.py` 增加 `--budget {250,500,1000}`，`BudgetProtocol(a.budget)`，输出 `matched/formal/lb{budget}/...`，`result.json` 的 budget 跟随。
- `d2c2b1d`：`tools/queue/run_compare_250_1000.sh` —— 120（4 模型×2 预算×15）+ 15（HPL 1000），断点续跑、逐单元日志。
- 已验证 `py_compile`、`--help` 含 `--budget`。

## 4. 缺失任务清单

`MISSING_TASKS.csv`：**225 行**
- Phase 5（120）：Supervised-MLP / Mean Teacher / RankUp+RDA-UVR / SSR-RCUS-UVR × {250,1000} × 3 seeds × 5 folds。
- Phase 6（15）：HPL-UVR 1000。
- Phase 7（90）：SRV-SLSTM / GaussianMatch × {250,500,1000}（`BLOCKED_NO_CODE`）。

可复用：matched 500（60）、内部 HPL 250/500（30，HPL 专用）、内部 RCUS/RankUp 作为适配变体（不并入主表主列）。

## 5. 需要决策

1. **GPU**：请关机重开并选 GPU（本容器无法自行启用）。GPU 就绪后执行 `tools/queue/run_compare_250_1000.sh`。
2. **4090D**：请确认 `i-2/i-1.gpushare.com` 是否在线、端口是否变更。
3. **SRV-SLSTM / GaussianMatch**：请提供官方代码/论文/许可证，否则维持 BLOCKED。
4. **内部 RCUS/RankUp 是否作为主表列**：代码机制与 matched 不同，建议主表用 matched 实现，内部实现作为“适配变体”单列或附录。
