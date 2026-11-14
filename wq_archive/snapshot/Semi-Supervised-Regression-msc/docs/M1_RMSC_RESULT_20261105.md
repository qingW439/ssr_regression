# RESEARCH_0006 RMSC：Gate 0 NO-GO（2026-11-05）

## 0. 结论

**RMSC（Round-trip-verified MLM Substitution Consistency）在预注册 Gate 0 失败，判定 NO-GO。**
按冻结规则，未启动 seed0/fold0 pilot，未训练匹配纯监督 Control，未扩展到 seeds 1/2，
未扫描 λ、掩码率、替换数或学习率。

失败点不是覆盖或语义保持，而是**训练信号强度**：

- 85.43% 的无标签句可得到至少一个通过往返验证的替换，平均每句 3.14 个编辑；
- 编辑基本不破坏模型输出：冻结 base 上原句/编辑句 macro Pearson **0.921**，
  逐维平均 |Δ| 的中位数 **0.0063**；
- 正因如此，在 λ=1 时一致性梯度只有监督梯度的 **0.395%**，低于预注册下限 1%；
- 随机词表替换（同位置、同数量）反而有 **1.868%** 的梯度比、13 倍大的 MSE。

也就是说：**往返验证把编辑筛得越“安全”，模型对它们越已经不变，可学的无标签信号越少。**
这是与 RPCT（辅助梯度 0.0164 vs 监督 4.408）和 LRC（辅助损失 1.38e-4）同类的
no-op 失败模式，只是这次在 Gate 0 就被预注册门槛拦截。

## 1. 预注册与执行

| 项 | 值 |
|---|---|
| 预注册 | `docs/M1_RMSC_PREREG_20261105.md`，sha256 `60295d2b…` |
| 工作树 | `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-msc` |
| 分支/起点 | `m1/msc`，从 `8cd2a34` 新建；未覆盖任何历史资产 |
| 无标签语料 | 三个 seed `train_ulb` 交集，6657 句；与 fold0 holdout 交集为 0 |
| 编辑生成 | 本地 `pretrained/roberta-base` MLM；15% 掩码、最多 10 位/句、种子 20261105 |
| 接收规则 | 替换后重新掩码，原词在 top-5 的比例 ≥0.5，且至少 1 个实际改动 |
| 评价隔离 | 未读 DEV/TEST；未用 holdout 标签；preservation 探针只用文本与模型输出 |
| GPU 锁 | Supervisor 持有 `supervisor_gpu.lock`；Worker 未重复获取，直接运行受保护命令 |

执行命令：

```bash
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-msc
/root/autodl-tmp/rankup_project/envs/rankup/bin/python -u \
  scripts/vad_research/msc_gate0.py --device cuda
```

脚本在 NO_GO 时以 `sys.exit(2)` 退出。产物写入
`outputs/msc/msc_gate0.json`、`outputs/msc/substitutions.jsonl`、`outputs/logs/msc_gate0.log`。

## 2. Gate 0 结果

| 检查 | 预注册门槛 | 实测 | 结果 |
|---|---|---:|---|
| G1 覆盖 | ≥0.60 | **0.8543**（5687/6657） | PASS |
| G1 平均编辑数 | ≥1.0 | **3.144** | PASS |
| G2 macro Pearson | ≥0.90 | **0.9214** | PASS |
| G2 逐维平均 \|Δ\| 中位数 | ≤0.05 | **0.00632** | PASS |
| G3 梯度比（λ=1） | 0.01 ≤ r ≤ 10 | **0.00395** | **FAIL** |

逐维语义保持（1000 条被接受句，冻结 base）：

| 维 | mean \|Δ\| | median \|Δ\| | p90 \|Δ\| | Pearson(orig, sub) | ≤0.02 占比 |
|---|---:|---:|---:|---:|---:|
| V | 0.00954 | 0.00428 | 0.02360 | 0.9169 | 87.7% |
| A | 0.00632 | 0.00343 | 0.01413 | 0.9207 | 94.7% |
| D | 0.00518 | 0.00310 | 0.01232 | 0.9266 | 96.3% |

梯度探针（16 labeled + 16 unlabeled pair，eval 模式，无优化步）：

| 臂 | 监督梯度 | 一致性梯度 | 比值 r | 一致性 MSE | 校准 λ=0.10/r |
|---|---:|---:|---:|---:|---:|
| msc（MLM+往返） | 1.1833 | 0.004673 | **0.003949** | **2.39e-5** | 25.32 |
| rnd（随机词表） | 1.1833 | 0.022106 | **0.018681** | 3.13e-4 | 5.35 |

## 3. 解释

1. **不是覆盖问题。** 往返验证在 6657 句上给出了 85.4% 覆盖和每句 3.1 个编辑，
   足以构造大规模无标签 pair。
2. **不是语义破坏问题。** 编辑后冻结模型输出与原句高度相关（0.92），
   97% 以上的 V/A/D 预测变化在 0.05 以内。
3. **是信号问题。** 模型对“语境可接受的词级替换”已经近乎不变；把这种不变性
   再当作训练目标，等于让模型学习它已经满足的约束。λ 校准到 10% 梯度需要
   λ≈25，但辅助 MSE 仅 2.4e-5，和 RPCT/LRC 的 no-op 诊断一致。
4. **随机编辑反而“更有信号”。** 随机词表替换的梯度比是 MLM 编辑的 4.7 倍、
   MSE 是 13 倍。这不是说随机噪声更好，而是说：可验证的语义保持编辑几乎不
   提供新信息；若为了“有信号”而放松验证，就会退回 views gate 已否决的
   不可验证增强。

## 4. 为什么没有跑 pilot

预注册 Gate 0 是硬门槛：G3 失败即 NO-GO，不启动 GPU 训练。事后看到
“λ=25 也能凑到 10% 梯度”并不构成修改门槛的理由；那正是预注册要防止的
按结果回调。若强行训练，预期只是把模型拉向自身在近同义输入上的预测，
更可能压小方差、损害 CCC，而不是提供独立信息。

## 5. 限制

- 本 NO-GO 只针对**预注册的 RMSC 形式**：15% 掩码、top-1 替换、top-5 往返、
  预测 MSE 一致性、96 步、seed0/fold0。
- 它不证明所有文本一致性正则都无效；它证明**往返验证后的 MLM 编辑在这个
  基座上已经近似 no-op**，因此这条具体信息源不应继续投入。
- 未运行匹配 Control，是因为 Gate 0 在训练前就失败；这不是“Control 不存在”
  或“已证明 Control 更差”。Control 的定义与配方已在预注册中固定。
- n=100 的 fold0 pilot 本来也无法分辨 0.002 的 MAE 差异；本轮没有用它做
  任何结论。

## 6. 资产

- 预注册：`docs/M1_RMSC_PREREG_20261105.md`（sha256 `60295d2b…`）
- Gate 0：`outputs/msc/msc_gate0.json`（sha256 `7a7a65bd…`）
- 替换表：`outputs/msc/substitutions.jsonl`（5687 行，sha256 `6a10f062…`）
- 日志：`outputs/logs/msc_gate0.log`
- 代码：`scripts/vad_research/msc_gate0.py`、`train_msc_fold.py`、`msc_summarize.py`
- 总账：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  新增 `R20261105-RESEARCH0006-RMSC-GATE0`
- 未删除或覆盖任何历史模型、基线、预测或结果；未读 DEV/TEST。

## 7. 状态

`RMSC = NO-GO_AT_GATE0`；`M1 = NOT_COMPLETED`。
下一步若继续，应换**真正独立的信息源**（更多标签、外部情感知识、不同模态），
而不是在同一 UVR 基座上继续换一致性/对比损失名称。
