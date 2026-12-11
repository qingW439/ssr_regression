# SSR-RCUS-UVR

## 来源与适配

邻近无标签样本排序关系的本地适配。原论文：AAAI 2026, https://ojs.aaai.org/index.php/AAAI/article/download/39487/43448；官方代码：https://github.com/changchunli/SSR-RCUS

当前报告是本仓库 EmoBank 连续 V/A/D 回归实验，不能视为外部论文官方结果。实际训练入口为 `src/matched/train_rcus_uvr.py`，编码器和输出头以该源文件为准；共用路径配置在 `src/wq_paths.py`。原论文信息尚未核验的条目保留为归档缺口，不补写猜测。

## 当前网络与损失

RoBERTa 回归头与邻近样本排序辅助头；有标签 L1 加有标签/无标签排序项，权重与 cutoff 取逐单元 config。

## 实际冻结配置

以下配置取自现存单元 `/root/autodl-tmp/rankup_project/01_EmoBank/experiments/main/ssr_rcus_uvr/lb250/seed0/fold1/result.json` 的 `result.json`，属于实际运行记录，而非代码默认值；其他预算和折的差异应查 `reports/emobank/experiment_ledger.csv` 指向的逐单元结果。

```json
{}
```

入口参数检查：`python src/matched/train_rcus_uvr.py --help`。正式运行需使用对应预算、seed、fold 的冻结数据和目标，输出目录应位于 `01_EmoBank/experiments` 映射的原始工作目录；不要覆盖已保存单元。

## 权重与输出

逐单元 `result.json`、`oof_predictions.parquet` 及权重位于 `01_EmoBank/experiments/main/ssr_rcus_uvr/lb{budget}/seed{seed}/fold{fold}`。精确文件与哈希见 `manifests/emobank/ASSET_MANIFEST.csv`；当前完整性以 `reports/emobank/experiment_ledger.csv` 为准。

## 三预算正式历史结果

| 标签预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.194983 ± 0.005276 | 0.428512 ± 0.025210 | 历史结果；当前 14/15 |
| 500 | 0.197185 ± 0.009296 | 0.455066 ± 0.037565 | 15/15 当前可重算 |
| 1000 | 0.191251 ± 0.002257 | 0.482073 ± 0.008653 | 15/15 当前可重算 |

五指标及 V/A/D 原精度结果见 `reports/emobank/historical_main_24.csv`；当前可重算组合见 `main_comparison.csv`。不对缺失折插值。

## 复现限制

250 标签 seed0/fold0 原始结果、OOF 和权重已丢失，保留历史汇总；如需完整重算，只允许标记为恢复重训。
