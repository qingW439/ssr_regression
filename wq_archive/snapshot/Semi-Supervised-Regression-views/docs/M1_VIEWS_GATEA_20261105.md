# M1 结构化文本视图 Gate A：停止报告（2026-11-05）

## 0. 结论

**Gate A = NO_GO。** 使用当前环境可用的纯规则文本变化，无法可靠构造“情绪保持”和“情绪变化”两类视图，也无法对变化方向做独立验证。因此没有进入 Gate B/C，没有启动任何 GPU 训练。

这不是模型性能失败，而是**文本变化工具与验证器缺失**导致该候选不可执行：环境中没有 spaCy/NLTK/TextAttack/NLPAug/句向量模型，外网（HuggingFace）不可达，无法下载 parser、paraphraser 或情感验证器。现有规则只覆盖少量句式，且产生明显语法错误/碎片化输入，不能作为无标签训练信号。

## 1. 可用工具审计

```text
spacy=False  nltk=False  textattack=False  nlpaug=False
sentence_transformers=False  peft=False  datasets=False
HuggingFace outbound: timeout
```

本地只有 `roberta-base` / `roberta-base-simcse` / `roberta-base-dapt`。没有句法分析器、回译模型、同义改写器或独立情感方向验证器。

## 2. 规则视图审计（seed0 的 500 条 labeled TRAIN）

| 操作 | 覆盖率 | 问题 |
|---|---:|---|
| tense_past | 34.8% (174/500) | 有语法错误，如 `have has`；部分句子时态改变不自然 |
| tense_present | 17.8% (89/500) | 覆盖率低，语法错误 |
| negate | 100% | 大部分只能加 `It is not true that ...`，会把 `.."`、`Sincerely,` 等碎片也“否定”，不是可靠情绪变化 |
| intensify | 0% | 规则未命中（EmoBank 多用缩写/无系表结构） |
| diminish | 0% | 同上 |

典型错误：

- `I'm grateful ... to have had the vision` → `... to have has the vision`
- `.."` → `It is not true that .."`
- `Sincerely,` → `It is not true that sincerely,`

这些视图既不能保证语义保持，也不能保证情绪方向；直接用于对比或排序会注入噪声。

## 3. 为什么不能绕过 Gate A

任务要求：

1. 区分情绪保持与情绪变化；
2. 对变化方向做独立验证，不能用未经验证的方向构造强制监督；
3. 若无 A/D 方向验证，只能先检验情绪保持增强。

当前环境无法满足任一条：

- 无语义/语法验证器，只有字符级/词重叠代理，不能证明语义保持；
- 无独立情感验证器，且不能给无标签文本读取真实 VAD；
- 规则否定/时态变化的覆盖率与语法质量都不足；
- 用当前 VAD 模型给变换文本打分是循环验证，不能替代方向正确性。

因此按预注册规则在 Gate A 停止，不进入 GPU。

## 4. 文献边界（公式级审查）

- **SDA**（LREC-COLING 2024）已经系统使用离散文本增强（否定、交换、删除等）构造对比正例；其目标是通用句表示，不对三维连续 VAD 方向建模。若我们仅把否定/交换用于 SimCSE，属于已有方法复用。
- **DiffCSE**（NAACL 2022）用 difference prediction 使表示对删除/替换敏感，属于条件对比学习；它不提供 VAD 维度方向，也不解决“哪些变化应保持/改变情绪”的验证问题。
- **SentiCSE**（LREC-COLING 2024）使用情感引导的文本相似度和情感感知对比，依赖情感标签/相似度监督；它不是三维 VAD 连续回归，也不能直接提供 V/A/D 方向。

因此，即使后续恢复该路线，新机制也必须额外提供**可验证的三维连续变化结构**，不能只复用 SDA/DiffCSE/SentiCSE 的增强或 difference 头。

## 5. 资产

- 工作树：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-views`
- 分支：`m1/views`
- 代码：`scripts/vad_research/text_ops.py`、`gate_a_views.py`
- 结果：`outputs/views/gate_a_views.json`
- 未读取 DEV/TEST；未训练 GPU；未修改任何历史权重。

## 6. 状态

`TEXT_VIEW_GATE_A = NO_GO_TOOLING_AND_VALIDITY`；`M1 = NOT_COMPLETED`。

若继续该技术路线，最低前置条件是：可用的句法/回译/改写工具，以及一个**不依赖 EmoBank 标签的独立情感方向验证器**（或其可审计替代）。在这些条件满足前，继续写规则只会制造不可验证的噪声，不应启动完整训练。
