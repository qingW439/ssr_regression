# RESEARCH_0007 ZSL 结果：NO-GO（2026-11-05）

## 0. 结论

**ZSL（Zero-shot Semantic Labeler）在 seed0/fold0 有界 pilot 上 NO-GO。**

- Gate 0 通过：MLM zero-shot 弱标签确实携带真实 VAD 信号，V 维 Spearman ρ = **0.724**，
  D 维 **0.308**，A 维仅 **0.068**；macro |ρ| **0.367**，明显高于维度互换控制 **0.280**。
- 但 Gate 1 失败：相对匹配纯监督 Control，Student Raw
  **ΔMAE = +0.00007**（无改善），**ΔCCC = −0.02158**（配对 bootstrap 95% CI
  [−0.03085, −0.01158]，整体为负），**ΔR² = −0.00884**。
- 负控制 `shuf` 同样退化（ΔCCC −0.03523），ZSL 相对 `shuf` 在 CCC 上有 +0.01364 的
  特异性，说明文本—弱分数的对应关系是真实的；**但真实弱信号以“绝对水平 MSE 目标”
  的方式注入时，仍然压缩预测方差并损害 CCC**。

按预注册规则，不跑 seeds 1/2、不跑五折、不扫描 λ/prompt/词表/校准方式。

## 1. Gate 0（离线，只用 fold0 的 400 条训练标签）

| 项 | V | A | D |
|---|---:|---:|---:|
| Spearman ρ（弱分数 vs 真实 VAD） | **0.7241** | 0.0684 | **0.3082** |
| Pearson r | 0.6747 | 0.0820 | 0.3212 |
| 维度互换控制 ρ | 0.3742 | 0.1273 | 0.3391 |

- macro |ρ| = **0.3669**；维度互换控制 macro |ρ| = **0.2802**；差 **0.0867 ≥ 0.05**。
- 弱目标仿射校准（400 训练标签 ridge）后的训练目标 MAE = **0.0457**；
  无标签目标落在 [0,1] 外的比例 = **0.000**。
- step 0、λ=1 的梯度比 `g_aux/g_sup = 0.1312`，在 [0.01, 10] 内；
  校准到 10% 的 λ = **0.7621**。
- 三模板（`The writer sounds / Overall, it feels / The emotion is`）+ 24 个固定形容词，
  只保留 RoBERTa 单 token 词；MLM 固定 `pretrained/roberta-base`，不更新。

**判定：PASS。** 这是本项目第一次让一个与 500 标签、学生 VAD 头都无关的弱标签通过
0.30 相关性门槛（LAWS 的 PMI 词典仅 0.094）。

**协议说明（透明记录）：** Gate 0 的第一次调用在**尚未计算任何分数/相关性之前**因
`[MASK]` 不是 RoBERTa 的 mask token 而报错退出；随后把模板中的占位符改为 RoBERTa 的
`<mask>`，未改动任何阈值、词表、模板语义或判据，然后重新冻结并运行。失败调用没有
产生任何可用于选择的结果。

## 2. Gate 1（seed0/fold0，96 步，100 条折外 OOF）

### Student Raw（主终点）

| 臂 | MAE | Pearson | CCC | R² | SD ratio V/A/D |
|---|---:|---:|---:|---:|---|
| ctrl（λ_u=0，dummy unlabeled forward） | **0.149418** | **0.600751** | **0.501243** | **0.358950** | 0.601 / 0.571 / 0.445 |
| zsl（弱目标 MSE） | 0.149489 | 0.596447 | 0.479659 | 0.350114 | 0.573 / 0.519 / 0.419 |
| shuf（行置换负控制） | 0.149987 | 0.595105 | 0.466016 | 0.341140 | 0.517 / 0.525 / 0.409 |

### Student Final（既有 VRR 后处理，仅报告）

| 臂 | MAE | Pearson | CCC | R² |
|---|---:|---:|---:|---:|
| ctrl | 0.150375 | 0.600653 | 0.530922 | 0.364831 |
| zsl | **0.149790** | 0.598591 | 0.513118 | 0.362752 |
| shuf | **0.148673** | 0.599471 | 0.501283 | 0.356628 |

Student Final 的 MAE 略好不能救 Student Raw 的 CCC/R² 退化。

### Delta vs matched ctrl（Student Raw）

| 对比 | ΔMAE | ΔCCC | ΔR² | ΔPearson |
|---|---:|---:|---:|---:|
| zsl − ctrl | **+0.000071** | **−0.021584** | −0.008837 | −0.004304 |
| shuf − ctrl | +0.000569 | −0.035227 | −0.017810 | −0.005646 |
| zsl − shuf（特异性） | **−0.000498** | **+0.013643** | +0.008974 | +0.001342 |

配对 bootstrap（按 100 条折外样本重采样，B=10000）：

| 对比 | ΔMAE mean [95% CI] | ΔCCC mean [95% CI] | ΔR² mean [95% CI] |
|---|---|---|---|
| zsl − ctrl | +0.000068 [−0.002075, +0.002394] | **−0.021024 [−0.030850, −0.011580]** | −0.007818 [−0.022401, +0.010339] |
| shuf − ctrl | +0.000565 [−0.003128, +0.004255] | **−0.034918 [−0.049707, −0.021421]** | −0.016759 [−0.035407, +0.003688] |

逐维：

| 维 | zsl ΔMAE | zsl ΔCCC | zsl R² |
|---|---:|---:|---:|
| V | −0.000081 | −0.017119 | 0.566818 |
| A | −0.000434 | −0.029431 | 0.237295 |
| D | +0.000728 | −0.018201 | 0.246227 |

### 预注册 Gate 1 核对

| 判据 | 结果 |
|---|---|
| ΔMAE ≤ −0.0020 | ✗（+0.00007） |
| ΔCCC ≥ +0.0050 | ✗（−0.02158） |
| bootstrap ΔMAE CI 上界 < 0 | ✗ |
| bootstrap ΔCCC CI 下界 > 0 | ✗（CI 整体为负） |
| 任一维 R² ≥ −0.10 | ✓ |
| zsl 相对 shuf 有特异性 | ✓（ΔCCC +0.01364） |

**判定：NO-GO。**

## 3. 失败机制

1. **弱目标本身方差过小。** 仿射校准后的无标签目标 std 为 V **0.0594**、A **0.0127**、
   D **0.0182**，而真实标签 std 为 V 0.0976、A 0.0532、D 0.0567。A/D 的弱分数几乎是常数。
2. **MSE 到低方差目标 → 进一步压缩预测。** ZSL 的 SD ratio 在三维都低于 ctrl
   （V 0.573 vs 0.601、A 0.519 vs 0.571、D 0.419 vs 0.445），CCC 因此下降。
   这与诊断中“强监督基座本来就把幅度压到 γ≈0.5”的事实叠加，方向完全相反。
3. **V 的强信号不足以抵消 A/D 的噪声目标。** V 的 ρ=0.724 是真实的，但 V 目标
   同样低方差；而 A（ρ=0.068）与 D（ρ=0.308）把接近常数的目标注入三维共享头，
   带来净损害。逐维 CCC 三维全负。
4. **相对 `shuf` 的特异性证明弱信号不是纯噪声**：zsl 的 ΔCCC 比 shuf 好 0.0136。
   失败不是“prompt 完全无效”，而是“把 zero-shot 判断当作绝对水平回归目标”这一
   **训练信号形式**错了。

这不是“再调 λ”能解决的问题：λ 已被预注册固定为 10% 梯度比；λ→0 只会退化为 ctrl，
λ 增大只会更强地压缩方差。也不在事后改词表/模板/仿射校准——那会变成对折外结果的
选择性调参。

## 4. 纪律与边界

- 只跑 seed0/fold0；未跑 seeds 1/2、未跑五折、未做 λ/prompt/词表/校准扫描。
- 只读 `lb500_s0/train_lb.parquet` 的 400 条训练折内标签、`train_ulb.parquet` 的文本、
  固定 fold manifest；**未读 DEV、未读官方 TEST、未读 100 条折外标签用于训练/选择**。
- 未覆盖任何历史模型/基线/预测；未保存新的 500 MB checkpoint（磁盘仅约 3.6 GB 空闲）。
- Supervisor 持有 `supervisor_gpu.lock`；Worker 未重复获取，GPU 命令直接运行。

## 5. 资产（绝对路径）

- 预注册：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-zsl/docs/M1_ZSL_PREREG_20261105.md`
  （sha256 `145ef60d…`）
- Gate 0 JSON：`.../outputs/zsl/zsl_gate0.json`（sha256 `2ea92925…`）
- 弱分数：`.../outputs/zsl/weak_scores.parquet`（sha256 `4587ab47…`）
- 汇总：`.../outputs/zsl/zsl_summary.json`（sha256 `f5d48abb…`）
- 三臂预测：`.../outputs/zsl/seed0_fold0/{ctrl,zsl,shuf}/oof_predictions.parquet`
- 三臂指标：`.../outputs/zsl/seed0_fold0/{ctrl,zsl,shuf}/zsl_metrics.json`
- 日志：`.../outputs/zsl/logs/{zsl_gate0,ctrl_full,zsl_full,shuf_full,summary}.log`
- 代码：`.../scripts/vad_research/{zsl_gate0,train_zsl_fold,zsl_summarize,append_history}.py`
- 总账：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`

## 6. 下一步（不在本候选内执行）

本候选的“绝对水平 MSE”形式已关闭。若未来重启 zero-shot 弱监督，必须作为**新的预注册
候选**，且训练信号不能再是低方差目标的绝对水平 MSE；可检验的替代形式包括
（a）只用 V 维、且目标做方差保持的秩/分位映射；（b）把弱分数当**排序**而非水平，
只约束 pair 顺序。两者都必须重新写预注册、重新配负控制，不能从本次结果回调。
