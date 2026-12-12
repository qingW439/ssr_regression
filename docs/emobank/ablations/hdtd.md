<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# HDT-D

## 1. 研究问题
四教师融合后，直接把融合概率作为无标签目标，是否比“连续值再高斯重构”更好？

## 2. 改变了什么
保留 HDT-M 的四教师、HistVAD、标签高斯 CE、lam=0.25；无标签端用融合概率 `q_prob` 直接做 CE，不再构造高斯目标。

## 3. 保持一致的部分
教师、学生、编码器、标签损失、训练步数、Readout 与 HDT-M 相同。

## 4. 教师与学生依赖
四个分布教师逐 budget/seed/fold 的 `u_probs` 平均并归一化；融合产物 45 份。

## 5. 训练配置
| 项目 | 值 |
|---|---|
| 入口 | `src/hdtm/train_hdt.py --arm hdtd` |
| lam | 0.25 |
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
$PY src/hdtm/train_hdt.py --arm hdtd --budget 500 --seed 0 --fold 0 \
  --fused "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/fused/B_s0_f0.npz" \
  --out-dir "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/students/hdtd_s0_f0"
```

## 7. 三预算结果
| 预算 | MAE mean ± sd | CCC mean ± sd | 当前资产 |
|---:|---:|---:|---|
| 250 | 0.172482 ± 0.002631 | 0.394073 ± 0.031316 | 15/15 |
| 500 | 0.168553 ± 0.006143 | 0.477069 ± 0.036322 | 15/15 |
| 1000 | 0.170589 ± 0.002383 | 0.503507 ± 0.010790 | 15/15 |

原始精度见 `reports/emobank/ablation_results.csv`。

## 8. 能支持的结论
支持“直接融合概率与连续值再高斯都能工作，HDT-M 略优”的描述；三个预算 HDT-D 都略高于 HDT-M。

## 9. 不能支持的结论
差距很小且无统计检验，不能宣称高斯重构是必要机制；也不能把差异归因于教师。

## 10. 与 HDT-M 的关系
对照共享 HDT-M 的学生或教师的一部分；具体哪些因素保持不变见第 3 节。H-S 与 HDT-M 的完整说明见 `docs/emobank/methods/`。
