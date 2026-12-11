# HPL-UVR

## 来源与适配

异方差伪标签路线的本地适配。原论文：Sun et al., NeurIPS 2025, https://proceedings.neurips.cc/paper_files/paper/2025/hash/30a129d6b8e4229d1ed6d90a65ee1a76-Abstract-Conference.html；官方代码：https://github.com/sxq11/Heteroscedastic-Pseudo-Labels

当前报告是本仓库 EmoBank 连续 V/A/D 回归实验，不能视为外部论文官方结果。实际训练入口为 `src/baselines/train_hpl.py`，编码器和输出头以该源文件为准；共用路径配置在 `src/wq_paths.py`。原论文信息尚未核验的条目保留为归档缺口，不补写猜测。

## 当前网络与损失

RoBERTa 回归器与不确定性学习器；内层有标签 MSE、无标签异方差一致性项，外层不确定性损失由源码的双层更新实现，Readout 用 L1。

## 实际冻结配置

以下配置取自现存单元 `/root/autodl-tmp/rankup_project/01_EmoBank/experiments/main/hpl_uvr/lb250/seed0/fold0/result.json` 的 `result.json`，属于实际运行记录，而非代码默认值；其他预算和折的差异应查 `reports/emobank/experiment_ledger.csv` 指向的逐单元结果。

```json
{
  "budget": 250,
  "seed": 0,
  "fold": 0,
  "steps": 3200,
  "batch_size": 16,
  "lr": 1e-05,
  "fc_lr": 0.0001,
  "unc_lr": 0.0001,
  "weight_decay": 0.0005,
  "layer_decay": 0.75,
  "w_ulb": 1.0,
  "lambda2": 1.0,
  "mask_p": 0.15,
  "inner_every": 5,
  "readout_steps": 96,
  "readout_lr": 5e-06,
  "readout_wd": 0.01
}
```

入口参数检查：`python src/baselines/train_hpl.py --help`。正式运行需使用对应预算、seed、fold 的冻结数据和目标，输出目录应位于 `01_EmoBank/experiments` 映射的原始工作目录；不要覆盖已保存单元。

## 权重与输出

逐单元 `result.json`、`oof_predictions.parquet` 及权重位于 `01_EmoBank/experiments/main/hpl_uvr/lb{budget}/seed{seed}/fold{fold}`。精确文件与哈希见 `manifests/emobank/ASSET_MANIFEST.csv`；当前完整性以 `reports/emobank/experiment_ledger.csv` 为准。

## 三预算正式历史结果

| 标签预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.173358 ± 0.003488 | 0.376789 ± 0.041894 | 15/15 当前可重算 |
| 500 | 0.169235 ± 0.006902 | 0.458255 ± 0.037974 | 15/15 当前可重算 |
| 1000 | 0.165657 ± 0.002712 | 0.501632 ± 0.011862 | 15/15 当前可重算 |

五指标及 V/A/D 原精度结果见 `reports/emobank/historical_main_24.csv`；当前可重算组合见 `main_comparison.csv`。不对缺失折插值。

## 复现限制

具体权重可用性按资产清单逐单元检查。
HPL-UVR 的 250/500 共 30 个本机 checkpoint 缺失，虽有 OOF 和结果，也不能声称可直接推理。
