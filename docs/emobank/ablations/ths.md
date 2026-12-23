<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# T-HS

## 1. 研究问题
考察点回归学生对四分布教师普通期望连续目标的学习效果。

## 2. 改变了什么
学生从 HistVAD 换成 `RobertaVADRegressor`（回归头、L1），无标签目标为四分布教师普通期望预测的均值 `target_raw`，使用 L1。

## 3. 保持一致的部分
UVR 编码器、clean_v1 数据、3200 步主训练、96 步 Readout、优化器与学习率框架一致。

## 4. 教师与学生依赖
四个分布教师逐维计算普通期望，等权平均后取 `target_raw`。学生为连续三输出回归头，监督 L1 + 0.25 × 无标签 L1，读出只用人工标注 L1。

500 标签目标位于 `m1_clean_final/targets/hist/`，250 与未修复的 1000 标签目标分别在其 `lb250/`、`lb1000/` 子目录。1000 标签的 seed 0 折 0/1/2/4、seed 1 折 0/1/2、seed 2 折 2/3 使用 `ablation/teacher_cache_repair_20261212/targets/`。45 个目标与四教师概率重算均值的最大绝对差小于 3×10⁻⁷（归一化量表）。

## 5. 训练配置
| 项目 | 值 |
|---|---|
| 入口 | `src/baselines/train_m1_clean.py --arm raw` |
| lambda_u | 0.25 |
| steps / batch | 3200 / 16 |
| lr / wd / layer decay | 1e-5 / 5e-4 / 0.75 |
| Readout | 全模型 L1，96 步，lr 5e-6，wd 0.01 |

## 6. 训练入口
```bash
export PROJECT=./assets
export SSR_ASSETS="$PROJECT/01_EmoBank"
export PY="$PROJECT/04_Shared/environments/envs/rankup/bin/python"
cd "$PROJECT/04_Shared/repositories/wq_m1"
```

```bash
$PY src/baselines/train_m1_clean.py --arm raw --budget 500 --seed 0 --fold 0 \
  --targets "$SSR_ASSETS/m1_clean_final/targets/hist/B_s0_f0.npz" \
  --out-dir "$REPRO_OUT/students/ths_s0_f0"
```

## 7. 三预算结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.169570 ± 0.002126 | 0.404715 ± 0.027473 | 15/15 |
| 500 | 0.168995 ± 0.006812 | 0.471142 ± 0.045766 | 15/15 |
| 1000 | 0.169824 ± 0.004471 | 0.503577 ± 0.018968 | 15/15 |

按 `reports/emobank/experiment_ledger_570.csv` 的当前 OOF 路径复算，先拼五折再对三种子汇总，标准差采用样本标准差。历史未修复表仅用于追溯。

## 8. 能支持的结论
点回归学生在部分预算的 MAE 低于 HDT-M（250/1000 更低）。

## 9. 不能支持的结论
相较 HDT-M，同时改变学生预测头、损失和目标表示，差异不能归因于单一组件。

## 10. 与 HDT-M 的关系
对照共享 HDT-M 的学生或教师的一部分；具体哪些因素保持不变见第 3 节。H-S 与 HDT-M 的完整说明见 `docs/emobank/methods/`。
