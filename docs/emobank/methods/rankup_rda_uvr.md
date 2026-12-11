# RankUp+RDA-UVR

## 来源与适配

辅助排序分类与回归分布对齐的适配。原论文：Huang et al., NeurIPS 2024, https://proceedings.nips.cc/paper_files/paper/2024/hash/c26a8494fe31695db965ae8b7244b7c1-Abstract-Conference.html；官方代码：https://github.com/pm25/semi-supervised-regression

当前报告是本仓库 EmoBank 连续 V/A/D 回归实验，不能视为外部论文官方结果。实际训练入口为 `src/matched/train_rankuprda_uvr.py`，编码器和输出头以该源文件为准；共用路径配置在 `src/wq_paths.py`。原论文信息尚未核验的条目保留为归档缺口，不补写猜测。

## 当前网络与损失

RoBERTa 回归头与辅助排序分类；有标签 L1 加排序分类交叉熵和经 RDA 修正的无标签回归 MSE，权重与阈值取逐单元 config。

## 实际冻结配置

以下配置取自现存单元 `/root/autodl-tmp/rankup_project/01_EmoBank/experiments/main/rankup_rda_uvr/lb250/seed0/fold0/result.json` 的 `result.json`，属于实际运行记录，而非代码默认值；其他预算和折的差异应查 `reports/emobank/experiment_ledger.csv` 指向的逐单元结果。

```json
{}
```

入口参数检查：`python src/matched/train_rankuprda_uvr.py --help`。正式运行需使用对应预算、seed、fold 的冻结数据和目标，输出目录应位于 `01_EmoBank/experiments` 映射的原始工作目录；不要覆盖已保存单元。

## 权重与输出

逐单元 `result.json`、`oof_predictions.parquet` 及权重位于 `01_EmoBank/experiments/main/rankup_rda_uvr/lb{budget}/seed{seed}/fold{fold}`。精确文件与哈希见 `manifests/emobank/ASSET_MANIFEST.csv`；当前完整性以 `reports/emobank/experiment_ledger.csv` 为准。

## 三预算正式历史结果

| 标签预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.177437 ± 0.001977 | 0.450819 ± 0.037676 | 15/15 当前可重算 |
| 500 | 0.174486 ± 0.006104 | 0.498780 ± 0.036649 | 15/15 当前可重算 |
| 1000 | 0.174143 ± 0.004353 | 0.506796 ± 0.017215 | 15/15 当前可重算 |

五指标及 V/A/D 原精度结果见 `reports/emobank/historical_main_24.csv`；当前可重算组合见 `main_comparison.csv`。不对缺失折插值。

## 复现限制

具体权重可用性按资产清单逐单元检查。
