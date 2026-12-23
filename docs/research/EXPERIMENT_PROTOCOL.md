<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# 实验协议

## 1. 共同条件
- 数据：`data/emobank_protocol_v2_clean`，clean_v1，250/500/1000 嵌套预算；
- 划分：每预算 3 seeds × 5 folds；外层留出只评价；
- 主训练：绝大多数 3200 步，AdamW，lr 1e-5，weight decay 5e-4，layer-wise decay 0.75，grad clip 1.0，max_len 128；
- Readout：复制主模型，在训练标签上 96 步全模型监督继续微调（H-S、H-U、HDT-D、HDT-M 用高斯直方图 CE，Supervised-MLP 与 T-HS 用 L1），lr 5e-6，wd 0.01；
- 指标：MAE（×4）、CCC、Pearson、SRCC、R²；先按 seed 合并 5 折 OOF，再对 3 seeds 取 mean±sd(ddof=1)；
- 隔离：外层留出不参与训练；6000 无标签池与标签/外层留出不相交；TEST 标签未读。

## 2. 各模型专属
| 模型 | 主阶段 | batch | 额外配置 |
|---|---|---:|---|
| Supervised-MLP | 3200 | 16 | arm off，无无标签项 |
| AAN | 10 epochs × 3 pairs | 64 | 冻结 300d word2vec；lr attn/feat/reg/disc=1e-5/8e-6/4e-6/4e-6；clip 0.01 |
| Mean Teacher | 3200 | 16 | EMA 0.99，cons 0.1，warmup 1280 |
| RankUp+RDA-UVR | 3200 | 16 | arc_ratio 0.2，arc_ulb 1.0，ulb_ratio 1.0，rda_iter 1024，cutoff 0.95 |
| HPL-UVR | 3200 | 16 | fc_lr/unc_lr 1e-4，w_ulb 1.0，lambda2 1.0，mask_p 0.15，inner_every 5 |
| SSR-RCUS-UVR | 3200 | **8** | arc_lb 0.05，arc_ulb 1.0，alpha 0.5，cutoff 0.95 |
| H-S | 3200 | 16 | bins 20，高斯 CE，无无标签项 |
| HDT-M | 3200 | 16 | bins 20，lam 0.25，四教师融合 |
| H-U | 3200 | 16 | H-S + 点教师连续目标，lam 0.25 |
| T-HS | 3200 | 16 | 连续三输出学生，监督和伪监督均用 L1，伪标签为四个分布教师普通期望的均值，lam 0.25 |
| HDT-D | 3200 | 16 | 融合概率直接监督，lam 0.25 |
| P-CE | 预训练 1 epoch + 3200 | 16 | 融合值伪标签 CE，导出 encoder 后初始化 HDT-M |

## 3. 不算力声明
SSR-RCUS 的 batch=8，AAN 为 10 epochs × 3 pairs，HPL 有内层/外层双学习率，P-CE 多一次预训练；因此不能宣称所有方法严格等算力。`training_cost.csv` 只记录可核实字段，耗时缺失标 UNKNOWN。

## 4. 统计口径
每个 seed 合并 5 折 OOF 后算指标；三个 seed 的 mean±sd 使用样本标准差（ddof=1）。没有正式统计检验，不使用“显著”表述。缺少单元不插值、不用历史值补当前单元。

## 5. 路径与入口
统一用 `src/wq_paths.py` 和 `SSR_ASSETS=$PROJECT/01_EmoBank`；AAN 额外 `EXT_OUT_ROOT`。AAN、H-S/H-U、HDT-M/HDT-D 仍部分依赖 `SSR_ASSETS`，不能声称所有入口都已完全接入 wq_paths。
