<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# T-HS

## 1. 研究问题
如果学生改成普通回归 MLP、无标签目标用点教师连续值，能否比直方图 HDT-M 更好？

## 2. 改变了什么
学生从 HistVAD 换成 `RobertaVADRegressor`（回归头、L1），无标签目标为点教师 `target_raw` 的 L1；无直方图头、无分布教师、无融合。

## 3. 保持一致的部分
UVR 编码器、clean_v1 数据、3200 步主训练、96 步 Readout、优化器与学习率框架一致。

## 4. 教师与学生依赖
点教师连续值；使用 `m1_clean_final/targets/hist/B_s*_f*.npz` 中的 `target_raw`。

## 5. 训练配置
| 项目 | 值 |
|---|---|
| 入口 | `src/baselines/train_m1_clean.py --arm raw` |
| lambda_u | 0.25 |
| steps / batch | 3200 / 16 |
| lr / wd / layer decay | 1e-5 / 5e-4 / 0.75 |
| Readout | 96 步，lr 5e-6，wd 0.01 |

## 6. 训练入口
```bash
export PROJECT=/root/autodl-tmp/rankup_project
export SSR_ASSETS="$PROJECT/01_EmoBank"
export PY="$PROJECT/04_Shared/environments/envs/rankup/bin/python"
cd "$PROJECT/04_Shared/repositories/wq_m1"
```

```bash
$PY src/baselines/train_m1_clean.py --arm raw --budget 500 --seed 0 --fold 0 \
  --targets "$SSR_ASSETS/m1_clean_final/targets/hist/B_s0_f0.npz" \
  --out-dir "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/students/ths_s0_f0"
```

## 7. 三预算结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.169570 ± 0.002126 | 0.404715 ± 0.027473 | 15/15 |
| 500 | 0.168995 ± 0.006812 | 0.471142 ± 0.045766 | 15/15 |
| 1000 | 0.169592 ± 0.004195 | 0.504519 ± 0.019281 | 15/15 |

原始精度见 `reports/emobank/ablation_results.csv`。

## 8. 能支持的结论
支持“点教师 + 回归学生在部分预算可优于 HDT-M”的观察（250/1000 更低）。

## 9. 不能支持的结论
同时改变学生头、教师类型、目标表示，不能归因为单一组件；500 略差说明优势不稳定。

## 10. 与 HDT-M 的关系
对照共享 HDT-M 的学生或教师的一部分；具体哪些因素保持不变见第 3 节。H-S 与 HDT-M 的完整说明见 `docs/emobank/methods/`。
