<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# HDT-M 完整方法

## 1. 研究问题
三维连续 VAD 回归中，无标签文本缺少连续标签。HDT-M 用四个分布教师的概率融合构造连续伪目标，再把连续值重构成分布，训练一个直方图学生。它要回答：多教师概率融合 + 连续目标重构，能否在低标签预算下优于单教师/无教师基线。

## 2. 输入与输出
输入：一条英文文本（RoBERTa tokenizer，max_len 128）；输出：三维连续值 \hat y ∈ [0,1]^3。训练时每个单元还读取该 budget/seed/fold 的标签、外层留出、6000 条无标签 ID 和四教师融合目标。

## 3. 总体架构
`RobertaVADRegressor`/`HistVAD` 的编码器是 `roberta-base-uvr-clean`；按 attention mask 做均值池化，dropout 0.1，接 `HistHead`：Linear(h,h) → GELU → Linear(h,3×20)，得到每维 20 个 bin logits。Base 与 Readout 共享同一结构；Readout 从 Base 复制后在训练标签上再训练 96 步。

## 4. 连续标签的分布表示
把 [0,1] 分成 K=20 个等宽 bin，中心 c_k=(k+0.5)/K。给定标签 y，构造高斯 bin mass：
- σ = 1/K = 0.05；
- 对每个 bin [l_k,h_k]，mass(c)=Φ((h_k-c)/σ)−Φ((l_k-c)/σ)；
- 边界反射：p_k ∝ mass(y)+mass(−y)+mass(2−y)，再归一化。

这使 y 靠近 0/1 时质量不会越界丢失，而是反射回区间内。源码：`src/hdtm/hist_loss.py:29`（`gaussian_target`）。

## 5. 四教师的构建与训练
每个 budget/seed/fold 有 4 个教师组（`BudgetProtocol.teacher_unit(j)`）：把外层留出之外的训练标签再分成 4 个互不重叠的 group，教师 j 用其余 group 训练，预测本组 holdout 和 6000 无标签文本。教师结构为同一 UVR RoBERTa + 20-bin HistHead；训练 3200 步高斯 CE + 96 步 Readout；输出 `u_probs`（N,3,20）和 `u_pred`（N,3）。源码：`src/hdtm/train_teacher_hist.py:38`、`:158`。

## 6. 教师概率融合
对四个教师的 `u_probs` 逐元素平均：Q = (1/4)Σ_j Q_j，再按最后一维归一化。同时保存四个 `u_pred` 的数值平均 `u_value_mean` 供诊断。融合前检查：ID 顺序与冻结 `unlabeled_ids.npy` 完全一致、形状 (N,3,20)/(N,3)、有限值、概率非负且和为 1。源码：`src/hdtm/make_fused_fold.py:45-59`。

## 7. 边界修正与连续值解码
先算期望 d = Σ_k p_k c_k。由于高斯构造会使 E[c] 略偏离真实 y，代码用 401 点 LUT 反演该偏差：对 g∈[0,1] 预计算 d_g(g)=E[gaussian_target(g)]，再对 d 做分段线性反查得到 \hat y。源码：`decode_corrected`（`hist_loss.py:63`）。融合输出 `q_value = decode_corrected(log Q)`。

## 8. 高斯目标重构
HDT-M 不直接把 Q 当目标，而是把连续 `q_value` 再送入 `gaussian_target`，得到 t_u = gaussian_target(q_value)，作为无标签端的分布目标。这样学生学的是“融合连续值周围的分布”，而不是四个教师概率的平均形状。

## 9. 学生模型训练
学生读取标签 batch 和无标签 batch；标签端 `CE(t(y), log p_s)`；无标签端 `CE(t_u, log p_u)`；总损失 `L = CE_s + lam * CE_u`，lam=0.25。3200 步，AdamW，layer-wise lr decay；梯度裁剪 1.0。源码：`src/hdtm/train_hdt.py:199-206`。

## 10. 完整损失函数
```
L = -(1/B) Σ_i Σ_k t_k(y_i) log p_s,k(x_i)
    - (λ/B) Σ_i Σ_k t_u,k(q_i) log p_u,k(x_i^u),    λ=0.25
```
其中 t(y) 是第 4 节的高斯 bin mass，t_u 是第 8 节对融合连续值的高斯重构。

## 11. Base 与 Readout
Base：主训练 3200 步后的模型，在外层留出上输出 `base_*`。Readout：复制 Base，在训练标签上再做 96 步高斯直方图 CE 全模型监督继续微调（lr 5e-6，wd 0.01），输出正式 `raw_*`（最终指标）。两者都写入 `result.json` 和 `oof_predictions.parquet`；正式主表用 Readout。

## 12. 冻结超参数
| 项目 | 值 |
|---|---|
| 编码器 | `roberta-base-uvr-clean` |
| bins | 20 |
| 主阶段步数 | 3200 |
| batch size | 16 |
| lr / wd / layer decay | 1e-5 / 5e-4 / 0.75 |
| lam | 0.25 |
| Readout | 96 步，lr 5e-6，wd 0.01 |
| max_len | 128 |
| 参数量 | 125,282,364 |

## 13. 训练命令
```bash
export PROJECT=/root/autodl-tmp/rankup_project
export REPRO="$PROJECT/06_Management/repro_runs/20261212"
export REPRO_OUT="$REPRO/out"
# 先按 docs/research/REPRODUCIBILITY.md 建立 staging 链接
export SSR_ASSETS="$REPRO/01_EmoBank"
export WQ_PROJECT_ROOT="$REPRO"
export WQ_DATASET=emobank
export PY="$PROJECT/04_Shared/environments/envs/rankup/bin/python"
cd "$PROJECT/04_Shared/repositories/wq_m1"
$PY src/hdtm/train_hdt.py --arm hdtm --budget 500 --seed 0 --fold 0 \
  --fused "$REPRO_OUT/fused/B_s0_f0.npz" \
  --out-dir "$REPRO_OUT/students/hdtm_s0_f0"
```

## 14. 推理
加载 `readout.pth` 的 `model` state_dict 到同一 `HistVAD`，tokenizer 用 UVR 目录；forward 得到 (B,3,20) logits，`decode_corrected` 得到 (B,3)。不要用 `decode_expectation` 代替正式推理（result.json 里另有 median/expectation 诊断指标）。源码：`train_hdt.py:108-116`。

## 15. 权重与依赖
每单元 `base.pth` + `readout.pth`；依赖 clean_v1 数据、UVR、四教师融合 `.npz`。教师逐折 checkpoint 未定位，但 180 份教师预测 + 45 份融合产物完整，足以复现当前学生训练目标。

## 16. 三预算结果
| 模型 | 250 MAE | 500 MAE | 1000 MAE | 250 CCC | 500 CCC | 1000 CCC | 当前 250 资产 |
|---|---:|---:|---:|---:|---:|---:|---|
| Supervised-MLP | 0.174793 | 0.175637 | 0.173438 | 0.371905 | 0.428564 | 0.474384 | 15/15（250 为恢复重训） |
| AAN | 0.193973 | 0.195866 | 0.190277 | 0.077859 | 0.107288 | 0.129653 | 15/15 |
| Mean Teacher | 0.174869 | 0.174758 | 0.172913 | 0.375629 | 0.435339 | 0.478878 | 15/15 |
| RankUp+RDA-UVR | 0.177437 | 0.174486 | 0.174143 | 0.450819 | 0.498780 | 0.506796 | 15/15 |
| HPL-UVR | 0.173358 | 0.169235 | 0.165657 | 0.376789 | 0.458255 | 0.501632 | 15/15 |
| SSR-RCUS-UVR | 0.194983 | 0.197185 | 0.191251 | 0.428512 | 0.455066 | 0.482073 | 15/15（250 为恢复重训） |
| H-S | 0.175297 | 0.171400 | 0.171826 | 0.394016 | 0.478308 | 0.498063 | 15/15 |
| HDT-M | 0.172207 | 0.168127 | 0.170125 | 0.394035 | 0.476704 | 0.501079 | 15/15 |

500 预算分维度：
| HDT-M | V MAE | A MAE | D MAE |
|---|---:|---:|---:|
| 250 | 0.182256 | 0.178911 | 0.155454 |
| 500 | 0.168634 | 0.178980 | 0.156767 |
| 1000 | 0.169361 | 0.179783 | 0.161229 |

## 17. 源码位置
- 分布/损失/解码：`src/hdtm/hist_loss.py`
- 学生训练：`src/hdtm/train_hdt.py`
- 教师训练：`src/hdtm/train_teacher_hist.py`
- 融合：`src/hdtm/make_fused_fold.py`
- 协议：`src/hdtm/budget_protocol.py`
- 结果聚合：`tools/compare_results.py`

## 18. 已知限制
- 依赖四教师融合产物；教师逐折权重缺失，不能从头重训教师到完全相同的 checkpoint。
- HDT-M 在 1000 预算不是最低（HPL-UVR 更低），不能宣称全面最优。
- 没有正式统计检验；所有“最低/更好”只描述观测 MAE。
