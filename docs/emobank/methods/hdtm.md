# HDT-M

## 来源与适配

四分布教师融合后的连续伪目标转高斯分布监督；本项目第一创新点。

当前报告是本仓库 EmoBank 连续 V/A/D 回归实验，不能视为外部论文官方结果。实际训练入口为 `src/hdtm/train_hdt.py`，编码器和输出头以该源文件为准；共用路径配置在 `src/wq_paths.py`。原论文信息尚未核验的条目保留为归档缺口，不补写猜测。

## 当前网络与损失

UVR 初始化的 RoBERTa、3×20 直方图头；标签高斯交叉熵与四教师融合连续值重构的高斯伪目标交叉熵相加，无标签系数来自 lam。

## 实际冻结配置

以下配置取自现存单元 `/root/autodl-tmp/rankup_project/01_EmoBank/experiments/main/hdtm/lb250/seed0/fold0/result.json` 的 `result.json`，属于实际运行记录，而非代码默认值；其他预算和折的差异应查 `reports/emobank/experiment_ledger.csv` 指向的逐单元结果。

```json
{
  "budget": 250,
  "arm": "hdtm",
  "seed": 0,
  "fold": 0,
  "fused": "/root/autodl-tmp/rankup_project/m1_clean_final/formal/lb250/init-uvr_clean/target-gauss/fused/B_s0_f0.npz",
  "lam": 0.25,
  "steps": 3200,
  "batch_size": 16,
  "lr": 1e-05,
  "weight_decay": 0.0005,
  "layer_decay": 0.75,
  "readout_steps": 96,
  "readout_lr": 5e-06,
  "readout_wd": 0.01,
  "encoder_init": null
}
```

入口参数检查：`python src/hdtm/train_hdt.py --help`。正式运行需使用对应预算、seed、fold 的冻结数据和目标，输出目录应位于 `01_EmoBank/experiments` 映射的原始工作目录；不要覆盖已保存单元。

## 权重与输出

逐单元 `result.json`、`oof_predictions.parquet` 及权重位于 `01_EmoBank/experiments/main/hdtm/lb{budget}/seed{seed}/fold{fold}`。精确文件与哈希见 `manifests/emobank/ASSET_MANIFEST.csv`；当前完整性以 `reports/emobank/experiment_ledger.csv` 为准。

## 三预算正式历史结果

| 标签预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.172207 ± 0.002410 | 0.394035 ± 0.031542 | 15/15 当前可重算 |
| 500 | 0.168127 ± 0.005982 | 0.476704 ± 0.036915 | 15/15 当前可重算 |
| 1000 | 0.170125 ± 0.002283 | 0.501079 ± 0.011463 | 15/15 当前可重算 |

五指标及 V/A/D 原精度结果见 `reports/emobank/historical_main_24.csv`；当前可重算组合见 `main_comparison.csv`。不对缺失折插值。

## 复现限制

具体权重可用性按资产清单逐单元检查。
