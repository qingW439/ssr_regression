<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# H-U

## 1. 研究问题
在直方图学生不变的情况下，把无标签目标从“无”改为点教师的连续值，是否能比 H-S 更好？

## 2. 改变了什么
保留 H-S 的 RoBERTa+UVR、20-bin HistHead、标签高斯 CE；无标签端加入点教师 `target_raw` 的高斯 CE，系数 lambda_u=0.25。

## 3. 保持一致的部分
编码器、直方图头、标签损失、3200 步主训练、96 步 Readout 与 H-S 完全相同。

## 4. 教师与学生依赖
点教师（500 标签逐折 60 份归档；250/1000 点教师权重有缺口，但预测/目标可用于训练）。使用 `m1_clean_final/targets/point/B_s*_f*.npz` 的 `target_raw`。

## 5. 训练配置
| 项目 | 值 |
|---|---|
| 入口 | `src/baselines/train_hist.py --arm hu` |
| lambda_u | 0.25 |
| bins | 20 |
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
$PY src/baselines/train_hist.py --arm hu --budget 500 --seed 0 --fold 0 \
  --targets "$SSR_ASSETS/m1_clean_final/targets/point/B_s0_f0.npz" \
  --out-dir "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/students/hu_s0_f0"
```

## 7. 三预算结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.174273 ± 0.003529 | 0.342348 ± 0.037178 | 15/15 |
| 500 | 0.169474 ± 0.006714 | 0.441946 ± 0.041478 | 15/15 |
| 1000 | 0.168546 ± 0.001833 | 0.486983 ± 0.014125 | 15/15 |

原始精度见 `reports/emobank/ablation_results.csv`。

## 8. 能支持的结论
支持“点教师连续目标在三个预算都能改善 H-S”的描述；250/500/1000 的 MAE 均低于 H-S。

## 9. 不能支持的结论
不能把增益单独归因于“教师”还是“连续目标表示”，因为 H-S 没有无标签项；也不能外推到其他教师。

## 10. 与 HDT-M 的关系
对照共享 HDT-M 的学生或教师的一部分；具体哪些因素保持不变见第 3 节。H-S 与 HDT-M 的完整说明见 `docs/emobank/methods/`。
