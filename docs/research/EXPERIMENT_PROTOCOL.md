# 冻结实验协议

三个预算 250/500/1000；每预算 3 seeds × 5 folds。指标为 MAE、CCC、Pearson、SRCC、R²，先合并每个 seed 的五折 OOF，再对三个 seed 取均值和样本标准差。MAE 将 [0,1] 误差乘 4。大部分训练主阶段为 3200 步、batch 16，Readout 为 96 步、学习率 5e-6；SSR-RCUS-UVR 的 batch 8。实际逐折超参数保存在 `result.json` 的 `config`，`training_cost.csv` 摘录现有配置。方法专属权重与 warmup 不同，不宣称严格等算力。
