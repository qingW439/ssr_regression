# EMOBANK_DATASET_AUDIT_AND_PROTOCOL_V2

日期：2026-12-01
范围：仅 CPU 数据核查、协议重建、调用检查与验收测试；未启动 GPU 训练，未修改 HDT-M/P-CE 机制。

## 0. 结论摘要

| 项目 | 结果 |
| --- | --- |
| 原始来源 | 官方 JULIELab/EmoBank，commit `248ce2a4…`，`emobank.csv` SHA256 `6d9dead0…` |
| 官方数量 | Train 8062 / Dev 1000 / Test 1000（与预期一致，未修改数据） |
| TRAIN 完整性 | ID 唯一、无缺失/空文本；唯一规范化文本 7950；71 个重复文本组且**全部标签冲突**（183 行） |
| DEV 文本重合 | 20 个文本组与 TRAIN 重合（49 个 TRAIN 行）；DEV 标签未被读取 |
| 旧预算 | 250/500/1000 标签集合逐 seed 嵌套；但**标签与无标签存在文本级重合**；外层留出文本进入**原始候选池** 13/14/15 个单元、进入**实际使用池（6657/6657/5394）** 12/14/14 个单元 |
| 旧 6657 池 | 对 250/500 合法（ID 层面），对 1000 **不合法**（442–448 个标签 ID 重合） |
| v2 无标签池 | 6000 条，三预算 × 三 seed 完全一致（ID/文本/顺序） |
| v2 候选池 | 1866 条，嵌套 250 ⊂ 500 ⊂ 1000 |
| v2 验收 | 15 项中 14 项通过；**UVR 项按设计失败**（旧 UVR 语料不满足隔离） |
| 旧 UVR | 已恢复训练脚本/日志/超参/权重哈希；语料 6657 与 DEV/eval 文本重合，v2 **禁止复用** |

## 1. 原始数据来源核查

| 项目 | 证据 |
| --- | --- |
| 仓库 | `https://github.com/JULIELab/EmoBank` |
| 本地源 | `data/emobank_source/EmoBank/corpus/emobank.csv` |
| git commit | `248ce2a43e165a66d31aeaed83cff9641d6654e0` |
| CSV SHA256 | `6d9dead0323aba602f8e4dc3d23930dbcf81810005299abcfac1480e9fa6450f` |
| 归档 | `downloads/emobank-source.tar.gz` SHA256 `29e05ced…` |
| 预处理脚本 | `downloads/prepare_emobank.py`（保留官方 train/dev/test 成员关系） |
| 标注视角 | 官方合并 reader/writer 的 `emobank.csv`；V/A/D 为连续 1–5 |
| 归一化 | `y_norm=(y-1)/4`，未修改任何人工标签 |

官方计数复核为 8062/1000/1000。TEST 文件只做了存在性与 mtime 检查；**没有解析 TEST 行、标签或指标**。

## 2. TRAIN 完整性审查

| 检查 | 结果 |
| --- | --- |
| 行数 / 唯一 ID | 8062 / 8062 |
| 缺失文本 / 空文本 | 0 / 0 |
| 精确重复文本 | 111 行 / 71 组 |
| 规范化重复文本 | 183 行 / 71 组（去重后 7950 个文本组） |
| 重复组标签一致性 | **71/71 组存在冲突标签** |
| 标签范围 | V [1.2,4.6]、A [1.8,4.4]、D [2.0,4.2]，全部有限 |
| 归一化对应 | 全部满足 `(y-1)/4`，误差 <2e-7 |
| 文本长度 | mean 87.2，p50 69，p95 216，max 593 |
| DEV 文本重合 | 20 个文本组（49 个 TRAIN 行） |
| DEV 唯一文本 | 994（DEV 内部也有重复文本） |

**清洗规则（先于任何模型结果确定）**：
1. 按规范化文本分组；
2. 标签冲突的 71 组从“有标签候选”和“无标签池”同时剔除；
3. 与 DEV 文本重合的额外 13 组从两个角色剔除（只读 DEV id/text，不读标签）；
4. 其余 7866 组进入协议：6000 条公共无标签、1866 条有标签候选。

## 3. 旧实验数据审查

所有旧预算均由 `prepare_emobank.py` 从官方 TRAIN 生成：按 ID 排序后 `default_rng(seed)` 打乱，取前 N 条为标签，其余为该预算无标签候选。各预算/seed 的标签+无标签并集均 = 8062。

| 预算 | 标签 | 无标签 | 标签∩无标签(ID) | 标签/无标签文本重合组 | 跨 seed 标签交集 |
| --- | --- | --- | --- | --- | --- |
| 250 | 250 | 7812 | 0 | 5–10 | 1 |
| 500 | 500 | 7562 | 0 | 6–15 | 2 |
| 1000 | 1000 | 7062 | 0 | 13–20 | 15 |

- 同一 seed 内：250 ⊂ 500 ⊂ 1000（标签 ID 集合严格嵌套）。
- 跨 seed：标签集合几乎不重叠（250 仅 1 条、500 仅 2 条、1000 仅 15 条交集）。这表示不同 seed 使用不同标注样本，用于降低单批标注依赖；**同一 seed 内所有模型共享同一划分，跨 seed 重复实验仍是合理的**，不应表述为“跨 seed 不可比较”。
- 旧 250/500 正式实验使用三 seed 无标签交集 **6657**；旧 1000 正式实验使用 **5394**（我们在 1000 协议中构建的池）。
- 6657 对 250/500：6657/6657 存在、标签 ID 交集 0 → ID 层面合法；对 1000：442–448 个标签 ID 重合 → **不合法**。

**折隔离（真实文件检查）**：

| 预算 | 原始候选池泄漏 | 实际使用池泄漏 | 教师训练文本 | 分组划分失败 | 留出⊄标签 |
| --- | --- | --- | --- | --- | --- |
| 250 | 13/15 | **12/15**（6657） | 0/15 | 0 | 0 |
| 500 | 14/15 | **14/15**（6657） | 0/15 | 0 | 0 |
| 1000 | 15/15 | **14/15**（5394） | 0/15 | 0 | 0 |

即：ID 层面训练/评价隔离成立，但**文本层面不成立**——评价文本的重复副本留在无标签池中，可被伪标签/预训练使用。这是旧实验最明确的数据问题。

**旧数据判定**：

| 预算 | 判定 |
| --- | --- |
| 250 | 数据合法；同 seed 内可比；**存在文本隔离问题**；不同 seed 为不同标注样本 |
| 500 | 同上；且旧 6657 池与 250 共用，跨预算差异混入无标签池规模 |
| 1000 | 数据合法；**存在文本隔离问题**；与 250/500 的无标签池不同（5394 vs 6657） |
| 旧 UVR 初始化 | 来源已恢复，但语料不满足隔离（见 §5） |

## 4. 协议 v2（已冻结）

- 目录：`data/emobank_protocol_v2/`
- 公共无标签：**6000 条**，`default_rng(20261201)` 一次性抽样，按 ID 排序；文件仅 `id,text`。
- 有标签候选：**1866 条**；每 seed 固定置换 `default_rng(20261201+seed)`，嵌套取前 250/500/1000。
- 标签文件：`labeled/lb{budget}_s{seed}.parquet`，仅含被选样本；候选全量标签放在 `private/candidate_labels.parquet`，训练入口不得引用。
- 外层 5 折：V 四分位分层，`random_state=20261201+seed`；每折 50/100/200。
- 教师内部 4 组：只在当前外层训练标签内，V 分层，`random_state=20261201+100*seed+fold`。
- 每折训练/评价文本隔离、教师组隔离、候选隐藏标签隔离均已通过真实文件测试。
- `P-CE` 在 v2 下为 `ceil(6000/16)=375` 步（三预算相同）。

关键哈希：
- 无标签 ID 列表：见 `DATASET_MANIFEST.json:unlabeled_ids_sha256`；
- 全部 69 个协议文件：`HASHES.json`；
- 重复生成到临时目录后 `HASHES.json` **逐项相同**（验收测试 15）。

## 5. UVR 来源与隔离

已恢复：

| 项目 | 证据 |
| --- | --- |
| 训练脚本 | `Semi-Supervised-Regression-comp2/scripts/vad_research/run_simcse.py`（commit `8cd2a34`） |
| 训练日志 | `outputs/auto_search/logs/simcse.json`：corpus 6657，1 epoch，bs 64，lr 3e-5，temp 0.05，loss 0.10493 |
| 权重 | `pretrained/roberta-base-simcse/model.safetensors`，SHA256 `5f42264fc2e7dfe7201e4e05fde01b402ee16a10e3eaabcf67116381cddbf499` |
| 语料 | 三 seed `lb500` 无标签 ID 的交集 6657（ID 哈希 `23eba4af…`），不含标签 |

隔离核查：
- UVR 语料与 DEV 文本重合 **20 组**；
- 外层留出文本进入 UVR 语料：250 **12/15**、500 **14/15**、1000 **15/15** 折；
- 1000 中 UVR 语料含 **442/448/448** 个实际标签 ID。

**决定**：v2 **禁止复用**旧 UVR。后续若保留 UVR，必须从官方 `roberta-base` 出发，仅在新冻结的 6000 条池上重训（GPU 未在本次执行），并保留 raw `roberta-base` 监督基线；所有使用 UVR 的模型共享同一份新权重。

## 6. 统一数据入口与缓存绑定

- `src/hdtm/dataset_protocol_v2.py`：`ProtocolV2(budget,seed,fold)`，加载时校验文件 SHA256、无标签 ID 哈希、标签/无标签/DEV 文本隔离。
- `src/hdtm/budget_protocol.py`：新增 `protocol='v2'` 分支；教师、学生、融合、P-CE、RankUp 入口均通过同一 `BudgetProtocol` 解析。
- 所有训练入口新增 `--protocol {v1,v2}`，默认 `v2`；旧结果可用 `--protocol v1` 复现。
- 旧队列脚本已显式固定 `--protocol v1`，不会在无提示下改用 v2 数据。
- v2 训练入口带输出命名空间守卫：若 `--protocol v2` 但输出不在 `m1_v2_final/` 下，直接拒绝启动；
  防止 v2 数据写入旧缓存目录。
- v2 输出命名空间为 `m1_v2_final/`，不会读写旧缓存。
- v2 缓存/输出必须绑定 budget/seed/fold/标签哈希/无标签哈希/文本哈希/初始化哈希/配置哈希；`ProtocolV2.verify_hashes()` 在不匹配时直接拒绝。
- `check_status`/`lb250_status` 支持 `--protocol v2`。

## 7. 验收测试（真实文件，非人工填写）

| # | 测试 | 结果 | 证据 |
| --- | --- | --- | --- |
| 1 | 原始 TRAIN 来源明确 | PASS | commit + CSV SHA + 8062 行 |
| 2 | 清洗规则确定且可复现 | PASS | 重建到临时目录，69 个文件哈希一致 |
| 3 | 标签范围/归一化合法 | PASS | 9 个预算×seed 文件 |
| 4 | ID/重复组管理正确 | PASS | 8062 唯一 ID，71 冲突组，6000 池，1866 候选 |
| 5 | 公共无标签池完全一致 | PASS | 9 个组合的 ID 与文本逐条一致 |
| 6 | 250⊂500⊂1000 嵌套 | PASS | 3 seed 全部成立 |
| 7 | 标签/无标签 ID 与文本隔离 | PASS | 最大文本重合 0 |
| 8 | 外层训练/评价隔离 | PASS | 45 个 fold 的文本组隔离 |
| 9 | 教师数据隔离 | PASS | 4 组划分、互斥、仅用外层训练标签 |
| 10 | 隐藏标签不可被训练代码读取 | PASS | 公共 manifest 无 V/A/D 键；训练代码无 private 路径 |
| 11 | UVR 来源可追踪且 v2 合法 | **FAIL（按设计）** | 语料与 eval/标签重合，已禁止复用 |
| 12 | 所有训练入口解析同一协议 | PASS | 6 个入口 + 9 个路径组合 |
| 13 | 不访问 TEST | PASS | TEST mtime 早于 v2；构建/审计代码无 test_gold |
| 14 | 不覆盖旧数据 | PASS | 旧 parquet mtime 早于 v2 manifest |
| 15 | 重复生成哈希一致 | PASS | 69 个文件逐项一致 |

`data_protocol_ok = true`；唯一未通过项是旧 UVR 的合法性，而 v2 的处理是**禁用旧 UVR**，不是修改数据。

## 8. 旧结果复用判定

| 资产 | 判定 |
| --- | --- |
| 旧 250/500/1000 主表 | 保留为 **legacy v1** 历史证据，不作为 v2 主表；存在文本泄漏与池规模差异 |
| HDT-M vs H-S / P-CE vs HDT-M | 方向性结论可参考；需在 v2 上重跑后才能进入论文主表 |
| HDT-D vs HDT-M | 两者共享同一 v1 缓存/fold，内部配对有效；但数据层泄漏对两者同等存在，v2 需复核 |
| 单教师 vs 多教师 | 组件级结论可参考；v2 复核成本低（3 单元） |
| UVR 相关结果 | **不可复用**；旧 UVR 语料不合法 |
| raw roberta-base 基线 | 可作为 legacy 参考；v2 需重跑 |
| 旧 P-CE 结果 | 依赖旧 UVR/旧池，v2 需重跑 |

## 9. 风险与限制

1. TEST 未被读取，因此无法检查 TRAIN–TEST 文本重复；这是合规限制，不是已通过项。论文需声明。
2. DEV 只做了文本隔离检查；DEV 标签仍保持官方独立评价用途。
3. 旧 UVR 无法在 CPU 上重训；v2 UVR 训练待 GPU 阶段执行。
4. v2 的 6000 池是预先固定规模；若未来发现其与 DEV/TEST 有冲突，将按同一固定规则调整并重新冻结，不按模型结果选择。
5. 旧实验的文本泄漏意味着此前所有涉及无标签池的绝对数值都不能直接作为论文最终证据。

## 10. 复现命令

```bash
# 原始/旧数据审计
python tools/emobank_audit_raw.py
python tools/emobank_audit_legacy.py

# 构建并冻结 v2
python tools/build_emobank_protocol_v2.py
# 重建到临时目录并比对哈希
EMOBANK_V2_OUT=/tmp/v2_repeat python tools/build_emobank_protocol_v2.py

# 15 项验收
python tools/verify_protocol_v2.py

# 统一入口自检
python -c "from budget_protocol import BudgetProtocol; print(BudgetProtocol(250,0,1,protocol='v2').validate())"
```
