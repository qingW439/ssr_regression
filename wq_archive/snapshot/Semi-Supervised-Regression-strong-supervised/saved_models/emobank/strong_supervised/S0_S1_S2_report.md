# EmoBank 强监督 S0/S1/S2 对照报告

## 协议与实现

- 代码仓库：`qingW439/Semi-Supervised-Regression`，分支 `emobank-strong-supervised`，提交 `6450419194d7f4932bea077371534c5f3517e068`。
- 数据：EmoBank 500 个有标签训练样本、seed 0、1000 个 Dev 样本。没有读取 Test，也没有用 Dev 标签拟合 Ridge 或更新网络参数。
- S0：未经过 EmoBank 微调的四层 BERT-512，经 attention mask 感知的平均池化提取特征；`StandardScaler + Ridge(alpha=1000)`。正则系数固定使用历史值，没有重选。将系数按 `W = coef / scale`、`b = intercept - W @ mean` 折叠进 `Linear(512,3)`，保留原编码与 V/A/D 标签归一化规则 `(gold-1)/4`。
- S1：只训练 BERT 最后一层 Transformer 和线性头，学习率分别为 `1e-6`、`1e-5`。
- S2：训练整个 BERT 和线性头，学习率分别为 `3e-7`、`1e-5`。
- 共同设置：batch 8、最大长度 128、dropout 0.1、25 epoch、AdamW、weight decay `5e-4`、梯度裁剪 1.0、归一化标签上的监督 L1。每轮在原始 1–5 尺度上计算 Dev 指标，按 Macro-MAE 选模型；epoch 0 的 S0 可以保持最佳。

## 验证

CPU `unittest` 六项全部通过；S1 和 S2 的 GPU 单步前向、反向和参数更新均通过。历史 Ridge 预测重放、折叠线性头、完整 BERT 模型在 Dev 上的最大归一化预测误差分别为 `5.96e-8`、`5.96e-8`、`5.96e-8`。历史 S0 Macro-MAE 为 `0.1819347408215205`；重新运行的 epoch 0 为 `0.18193474141756694`。

S1 与 S2 的初始模型状态 SHA256 相同：`85601fb2bed0adaf783f53cb0cbf0ba0836dc561e3075b76b3f0ffe8d420206d`。两组训练数据哈希一致。训练前确认两个结果目录均不存在，历史 Ridge 输入只读。

## Dev 结果

| 方案 | 解冻范围 | Dev 选中 epoch | 最佳 Macro-MAE ↓ | 最佳训练后 epoch / MAE | epoch 25 MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| S0 | 冻结 BERT，Ridge 线性头 | 0 | 0.181935 | — | — |
| S1 | 最后一层 BERT + 线性头 | 0 | 0.181935 | 3 / 0.182142 | 0.185176 |
| S2 | 全部 BERT + 线性头 | 0 | 0.181935 | 3 / 0.182014 | 0.185510 |

三组**按预先规定的 Dev Macro-MAE 选模**最终都选择 epoch 0，因此选中模型的逐维指标相同：

| 维度 | MAE ↓ | RMSE ↓ | Pearson ↑ | CCC ↑ | 预测标准差 | 目标标准差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V | 0.214777 | 0.299996 | 0.486611 | 0.419087 | 0.196357 | 0.339754 |
| A | 0.179146 | 0.229556 | 0.414713 | 0.301666 | 0.109373 | 0.250931 |
| D | 0.151882 | 0.201600 | 0.224893 | 0.165893 | 0.089053 | 0.201807 |

仅作诊断：两组训练后的最低 Macro-MAE 都出现在 epoch 3，但仍高于 S0。S1 在该轮的 V/A/D MAE 为 `0.214875 / 0.178616 / 0.152935`，CCC 为 `0.423527 / 0.308547 / 0.168865`；S2 的 MAE 为 `0.214754 / 0.178382 / 0.152904`，CCC 为 `0.425621 / 0.309720 / 0.170140`。A 维 MAE 和三维 CCC 有小幅改善，但 D 维 MAE 退化使 Macro-MAE 未超过 S0。epoch 25 的训练 L1 继续下降，同时 Dev MAE 更高，说明这一固定协议下继续微调没有改善主要选模指标；单一 seed 不足以判断普遍规律。

## 结论与范围

**S1、S2 均未优于 S0 的 Dev Macro-MAE。** 在本次固定的 500 标签、seed 0、学习率和训练预算下，冻结预训练 BERT 特征加 Ridge 仍是三者中按协议选出的强监督基线。没有据此开展额外的学习率搜索或加入半监督模块，也没有访问 Test。

服务器完整结果（含 epoch 0 和最佳 checkpoint）：

`/hy-tmp/rankup_project/Semi-Supervised-Regression-strong-supervised/saved_models/emobank/strong_supervised/`

完整备份：`/hy-netdisk/rankup_experiments/strong_supervised_lb500_s0_20261021_6450419/`。备份前后均为 21 个文件、约 440 MB，`rsync -anc` 内容校验未列出差异。

本目录保留两组的训练历史 CSV、逐条 Dev 预测、配置与日志副本；`.pth` 模型留在服务器结果目录中。
