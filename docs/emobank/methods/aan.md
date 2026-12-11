# AAN

## 来源与适配

私有/共享注意力与梯度反转判别器的三维 RoBERTa+UVR 重实现。原论文：Zhu et al., ACL 2019, https://aclanthology.org/P19-1045/；参考公开 notebook：https://github.com/sriyash421/Adversarial-Attention。该 notebook 不完整，本实现不是作者官方代码。

当前报告是本仓库 EmoBank 连续 V/A/D 回归实验，不能视为外部论文官方结果。实际训练入口为 `src/baselines/train_aan.py`，编码器和输出头以该源文件为准；共用路径配置在 `src/wq_paths.py`。原论文信息尚未核验的条目保留为归档缺口，不补写猜测。

## 当前网络与损失

RoBERTa 编码器、每维私有注意力、共享注意力、三维回归头及梯度反转判别器；有标签 L1 加辅助维度分类交叉熵，权重取逐单元 config 的 aux_weight。

## 实际冻结配置

以下配置取自现存单元 `/root/autodl-tmp/rankup_project/01_EmoBank/experiments/main/aan/lb250/seed0/fold0/result.json` 的 `result.json`，属于实际运行记录，而非代码默认值；其他预算和折的差异应查 `reports/emobank/experiment_ledger.csv` 指向的逐单元结果。

```json
{}
```

入口参数检查：`python src/baselines/train_aan.py --help`。正式运行需使用对应预算、seed、fold 的冻结数据和目标，输出目录应位于 `01_EmoBank/experiments` 映射的原始工作目录；不要覆盖已保存单元。

## 权重与输出

逐单元 `result.json`、`oof_predictions.parquet` 及权重位于 `01_EmoBank/experiments/main/aan/lb{budget}/seed{seed}/fold{fold}`。精确文件与哈希见 `manifests/emobank/ASSET_MANIFEST.csv`；当前完整性以 `reports/emobank/experiment_ledger.csv` 为准。

## 三预算正式历史结果

| 标签预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.193973 ± 0.003043 | 0.077859 ± 0.030438 | 15/15 当前可重算 |
| 500 | 0.195866 ± 0.005959 | 0.107288 ± 0.025542 | 15/15 当前可重算 |
| 1000 | 0.190277 ± 0.002810 | 0.129653 ± 0.022286 | 15/15 当前可重算 |

五指标及 V/A/D 原精度结果见 `reports/emobank/historical_main_24.csv`；当前可重算组合见 `main_comparison.csv`。不对缺失折插值。

## 复现限制

具体权重可用性按资产清单逐单元检查。

AAN 没有独立 Base 指标。
