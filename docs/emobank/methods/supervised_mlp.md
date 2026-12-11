# Supervised-MLP

## 来源与适配

本地有监督 MLP 回归基线；不对应独立外部论文。

当前报告是本仓库 EmoBank 连续 V/A/D 回归实验，不能视为外部论文官方结果。实际训练入口为 `src/baselines/train_m1_clean.py`，编码器和输出头以该源文件为准；共用路径配置在 `src/wq_paths.py`。原论文信息尚未核验的条目保留为归档缺口，不补写猜测。

## 当前网络与损失

RoBERTa 编码器加三维回归头；有标签 L1，Readout 也为 L1。正式 off arm 不使用无标签损失。

## 实际冻结配置

以下配置取自现存单元 `/root/autodl-tmp/rankup_project/01_EmoBank/experiments/main/supervised_mlp/lb250/seed0/fold1/result.json` 的 `result.json`，属于实际运行记录，而非代码默认值；其他预算和折的差异应查 `reports/emobank/experiment_ledger.csv` 指向的逐单元结果。

```json
{
  "arm": "off",
  "seed": 0,
  "fold": 1,
  "budget": 250,
  "save_base": 0,
  "targets": "/dev/null",
  "steps": 3200,
  "batch_size": 16,
  "lr": 1e-05,
  "weight_decay": 0.0005,
  "layer_decay": 0.75,
  "lambda_u": 0.25,
  "readout_steps": 96,
  "readout_lr": 5e-06,
  "readout_wd": 0.01
}
```

入口参数检查：`python src/baselines/train_m1_clean.py --help`。正式运行需使用对应预算、seed、fold 的冻结数据和目标，输出目录应位于 `01_EmoBank/experiments` 映射的原始工作目录；不要覆盖已保存单元。

## 权重与输出

逐单元 `result.json`、`oof_predictions.parquet` 及权重位于 `01_EmoBank/experiments/main/supervised_mlp/lb{budget}/seed{seed}/fold{fold}`。精确文件与哈希见 `manifests/emobank/ASSET_MANIFEST.csv`；当前完整性以 `reports/emobank/experiment_ledger.csv` 为准。

## 三预算正式历史结果

| 标签预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.174793 ± 0.003301 | 0.371905 ± 0.030092 | 历史结果；当前 14/15 |
| 500 | 0.175637 ± 0.009520 | 0.428564 ± 0.052990 | 15/15 当前可重算 |
| 1000 | 0.173438 ± 0.002891 | 0.474384 ± 0.019793 | 15/15 当前可重算 |

五指标及 V/A/D 原精度结果见 `reports/emobank/historical_main_24.csv`；当前可重算组合见 `main_comparison.csv`。不对缺失折插值。

## 复现限制

250 标签 seed0/fold0 原始结果、OOF 和权重已丢失，保留历史汇总；如需完整重算，只允许标记为恢复重训。
