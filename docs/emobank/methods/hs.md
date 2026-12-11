# H-S

## 来源与适配

直方图监督学生基线；本项目内部机制对照。

当前报告是本仓库 EmoBank 连续 V/A/D 回归实验，不能视为外部论文官方结果。实际训练入口为 `src/baselines/train_hist.py`，编码器和输出头以该源文件为准；共用路径配置在 `src/wq_paths.py`。原论文信息尚未核验的条目保留为归档缺口，不补写猜测。

## 当前网络与损失

UVR 初始化的 RoBERTa、3×20 直方图头；标签高斯分布交叉熵，修正解码。

## 实际冻结配置

以下配置取自现存单元 `/root/autodl-tmp/rankup_project/01_EmoBank/experiments/main/hs/lb250/seed0/fold0/result.json` 的 `result.json`，属于实际运行记录，而非代码默认值；其他预算和折的差异应查 `reports/emobank/experiment_ledger.csv` 指向的逐单元结果。

```json
{
  "budget": 250,
  "arm": "hs",
  "seed": 0,
  "fold": 0,
  "targets": null,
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

入口参数检查：`python src/baselines/train_hist.py --help`。正式运行需使用对应预算、seed、fold 的冻结数据和目标，输出目录应位于 `01_EmoBank/experiments` 映射的原始工作目录；不要覆盖已保存单元。

## 权重与输出

逐单元 `result.json`、`oof_predictions.parquet` 及权重位于 `01_EmoBank/experiments/main/hs/lb{budget}/seed{seed}/fold{fold}`。精确文件与哈希见 `manifests/emobank/ASSET_MANIFEST.csv`；当前完整性以 `reports/emobank/experiment_ledger.csv` 为准。

## 三预算正式历史结果

| 标签预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.175297 ± 0.003501 | 0.394016 ± 0.049049 | 15/15 当前可重算 |
| 500 | 0.171400 ± 0.006602 | 0.478308 ± 0.038040 | 15/15 当前可重算 |
| 1000 | 0.171826 ± 0.001715 | 0.498063 ± 0.011854 | 15/15 当前可重算 |

五指标及 V/A/D 原精度结果见 `reports/emobank/historical_main_24.csv`；当前可重算组合见 `main_comparison.csv`。不对缺失折插值。

## 复现限制

具体权重可用性按资产清单逐单元检查。
