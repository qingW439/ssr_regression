<!-- MANUAL_DOC: 历史索引，生成器不得覆盖 -->
# 从 research/wq-m1 移出的历史文件（2026-12-12）

本轮从正式分支移出 **1861** 个受 Git 跟踪的历史文件/目录。它们仍完整保存在 `archive/wq-compare-20261212`、`wq-m1-emobank-final-20261211` 以及 `archive/wq-history` 中，不表示删除研究资产。

## 分类计数

| 类别 | 文件数 |
|---|---:|
| `archive` | 667 |
| `outputs` | 430 |
| `saved_models` | 225 |
| `scripts` | 130 |
| `tools` | 91 |
| `(root files)` | 67 |
| `docs` | 61 |
| `config` | 58 |
| `experiments` | 51 |
| `repro_records` | 43 |
| `tests` | 11 |
| `tests_vad` | 10 |
| `tests_m0` | 5 |
| `results` | 4 |
| `visualization` | 4 |
| `tests_m1` | 2 |
| `tests_m1_v3` | 2 |

## 恢复方式

- 历史提交：`27a5816`（EmoBank 冻结版本）及其父提交；
- Tag：`archive/wq-compare-20261212`、`wq-m1-emobank-final-20261211`；
- 历史工作树：`04_Shared/repositories/ssr_regression`（`archive/wq-history`）；
- 离线备份：`06_Management/git_backup/ssr_regression-all-20261212.bundle` 与 `ssr_regression-all-unreachable-20261212.bundle`。

## 保留的正式内容

- `src/`：正式八模型、教师、融合、HDT-M、数据协议；
- `scripts/vad_research/train_roberta_vad_supervised.py`、`train_acvr.py`、`scripts/emobank/train_emobank_supervised.py`：正式代码直接导入；
- `tools/`：正式归档、汇总、点教师、数据集构建及验证入口；
- `docs/research/`、`docs/emobank/methods/`、`docs/emobank/ablations/`：25 份正式文档；
- `reports/emobank/`、`manifests/emobank/`：540 单元结果与资产清单；
- `configs/`、`env/`、`tests/`、`requirements.txt`。

## 安全隔离

已移除旧 `tools/queue/harness_supervisor.sh`、`run_srv_queue.sh`、`run_matched_queue.sh`、`tools/run_phase2.py`、`tools/modelwise_supervisor.py` 等自动训练/Supervisor 入口；它们在正式分支中不再可执行，历史源码可从上述 Tag/Bundle 查看。

本轮没有执行这些脚本，也没有启动任何训练。
