# COVERAGE MATRIX — 第一创新点主对比（当前实际）

> 2026-12-10 15:02。基于实际产物；✓=15/15 且有权重+OOF；✗=缺失；△=仅 OOF；BLOCKED=无实现/无 GPU。

## 主对比模型 × 预算

| 模型 | 250 | 500 | 1000 | 说明 |
|---|---|---|---|---|
| Supervised-MLP | ✗ 缺15 | ✓ 15 | ✗ 缺15 | matched 仅 500 |
| AAN | ✓ 15 | ✓ 15 | ✓ 15 | 原架构（word2vec+LSTM+attention），保留 |
| Mean Teacher | ✗ 缺15 | ✓ 15 | ✗ 缺15 | matched 仅 500 |
| RankUp+RDA-UVR | ✗ 缺15 | ✓ 15 | ✗ 缺15 | matched 仅 500 |
| HPL-UVR | ✓ 15（内部 hpl） | ✓ 15（内部 hpl） | ✗ 缺15 | 内部 `train_hpl.py`（UVR+3200+96） |
| SSR-RCUS-UVR | ✗ 缺15 | ✓ 15 | ✗ 缺15 | matched 仅 500 |
| H-S | △ 15（仅OOF） | ✓ 15 | ✓ 15 | 250 缺权重（已知） |
| HDT-M | ✓ 15 | ✓ 15 | ✓ 15 | 正式模型 |
| **SRV-SLSTM** | BLOCKED | BLOCKED | BLOCKED | 无实现代码 |
| **GaussianMatch** | BLOCKED | BLOCKED | BLOCKED | 无实现代码 |

## 缺失单元（225）
- Phase 5（120）：Supervised-MLP / Mean Teacher / RankUp+RDA-UVR / SSR-RCUS-UVR × {250,1000} × 15。
- Phase 6（15）：HPL-UVR 1000。
- Phase 7（90）：SRV-SLSTM / GaussianMatch × 3 预算 × 15。

## 阻塞条件（连续 3 轮）
1. **GPU**：当前主机为 AutoDL 无卡模式（`/dev/nvidia*` 不存在、`torch.cuda=False`、无 GPU 进程）。
2. **4090D**：`i-2.gpushare.com:49970`、`i-1.gpushare.com:16875` 连续 3 轮不可达。
3. **新候选代码**：SRV-SLSTM / GaussianMatch 在服务器无实现。

## 已就绪（GPU 到位即可执行）
- `research/wq-compare`@`1062bd4`：`--budget` 扩展（5a52545）、队列 `tools/queue/run_compare_250_1000.sh`（d2c2b1d）、身份索引/缺失清单（1062bd4）。
- 正式 500 标签 60 单元、内部 HPL 250/500、内部 RankUp-3D、外部 256 单元。

## 备注
- AAN 按原架构保留（任务允许任务专属结构差异）。
- 内部 RCUS/RankUp 与 matched 实现机制不同（diff 408/416 行），不并入主表主列，保留为适配变体。
- 未访问 TEST、未改 HDT-M/数据/UVR/教师、未 force push、未启动任何训练。
