# Mean Teacher

## 来源与适配

EMA 教师及一致性损失的 RoBERTa 三维回归适配。原方法：Tarvainen & Valpola, NeurIPS 2017, https://arxiv.org/abs/1703.01780

当前报告是本仓库 EmoBank 连续 V/A/D 回归实验，不能视为外部论文官方结果。实际训练入口为 `src/matched/train_mean_teacher.py`，编码器和输出头以该源文件为准；共用路径配置在 `src/wq_paths.py`。原论文信息尚未核验的条目保留为归档缺口，不补写猜测。

## 当前网络与损失

RoBERTa 三维回归学生；EMA 权重教师提供一致性目标。有标签 L1 加 warmup 后的无标签 MSE，cons_weight、ema_decay、warmup 取逐单元 config。

## 实际冻结配置

以下配置取自现存单元 `/root/autodl-tmp/rankup_project/01_EmoBank/experiments/main/mean_teacher/lb250/seed0/fold0/result.json` 的 `result.json`，属于实际运行记录，而非代码默认值；其他预算和折的差异应查 `reports/emobank/experiment_ledger.csv` 指向的逐单元结果。

```json
{}
```

入口参数检查：`python src/matched/train_mean_teacher.py --help`。正式运行需使用对应预算、seed、fold 的冻结数据和目标，输出目录应位于 `01_EmoBank/experiments` 映射的原始工作目录；不要覆盖已保存单元。

## 权重与输出

逐单元 `result.json`、`oof_predictions.parquet` 及权重位于 `01_EmoBank/experiments/main/mean_teacher/lb{budget}/seed{seed}/fold{fold}`。精确文件与哈希见 `manifests/emobank/ASSET_MANIFEST.csv`；当前完整性以 `reports/emobank/experiment_ledger.csv` 为准。

## 三预算正式历史结果

| 标签预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.174869 ± 0.005413 | 0.375629 ± 0.043380 | 15/15 当前可重算 |
| 500 | 0.174758 ± 0.007635 | 0.435339 ± 0.045192 | 15/15 当前可重算 |
| 1000 | 0.172913 ± 0.003333 | 0.478878 ± 0.016862 | 15/15 当前可重算 |

五指标及 V/A/D 原精度结果见 `reports/emobank/historical_main_24.csv`；当前可重算组合见 `main_comparison.csv`。不对缺失折插值。

## 复现限制

具体权重可用性按资产清单逐单元检查。
