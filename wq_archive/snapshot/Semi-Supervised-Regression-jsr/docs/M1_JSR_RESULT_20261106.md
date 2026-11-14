# JSR（Joint SimCSE Rehearsal）结果：Gate 0 NO-GO（2026-11-06）

## 0. 结论

**JSR 在 Gate 0 停止，未执行任何优化器步，未训练 ctrl/jsr/shuf，未跑 96 步读出，
未跑 seeds 1/2 或五折。** 冻结判据 G0.2 失败：λ=1 时对比项的编码器梯度只有监督项的
**0.2495%**，低于预注册下界 1%。按预注册的停止规则，候选立即 NO-GO。

关键数字（seed0/fold0，仅用 400 条训练标签与 6657 条无标签句，未读 DEV/TEST）：

| 项 | 值 | 判据 | 结果 |
|---|---:|---|---|
| G0.1 NN-overlap@10（SimCSE vs base.pth，2000 无标签句） | **0.1969** | ≤0.85 | 通过（几何确有大幅漂移） |
| G0.1 线性 CKA | **0.2401** | ≤0.95 | 通过 |
| G0.2 `‖g_aux,enc‖/‖g_sup,enc‖`（λ=1） | **0.002495** | ∈[0.01,10] | **失败** |
| G0.3 `cos(g_sup, g_aux)` | **−0.0568** | ≥−0.30 | 通过（无强冲突） |
| 对比项 loss（λ=1） | 0.0001647 | — | 已饱和 |
| 监督 L1（第 0 步） | 0.48016 | — | — |

由此冻结的 `λ_c = 0.05/ratio` 会等于 **20.04**；但 G0.2 未通过，预注册规定不进入 pilot。

## 1. 机制判读（为什么这不是“阈值擦边”）

1. **漂移很大，但方向不是“遗忘实例判别”。** 2000 条无标签句上，SimCSE 编码器与 1600 步
   `base.pth` 的 10 近邻只有 19.7% 重合、线性 CKA 0.240——监督拟合确实重写了句级几何。
   但 dropout 双视图平均余弦从 **0.853（SimCSE）升到 0.982（base.pth）**：监督拟合让编码器
   对 dropout 更不敏感，而不是更不敏感于“哪一句是哪一句”。也就是说，SimCSE 的
   instance-discrimination 目标在 base.pth 上非但没有被遗忘，反而更接近满足。
2. **InfoNCE 已饱和。** SimCSE 句向量的 in-batch 非对角余弦约 0.16，τ=0.05 时对角 logit≈17、
   非对角≈3.2，CE 只有 1.6e-4，梯度 0.013（监督梯度 5.21）。把 λ 调到 20 才能凑到 5% 梯度预算，
   而这正是历史上 RankUp 类辅助项“权重过大→崩塌”的形态（`arc_weight 0.2` 崩塌，
   `0.02` 仍退化），不属于可接受的校准范围。
3. **因此 JSR 的机制前提只成立一半**：几何会漂移（H1 的“漂移”部分成立），但漂移后的编码器
   已经满足对比目标（H1 的“可复诵空间”部分不成立）。在这个 base 上继续复诵没有可用的
   梯度信号，不能以“把 λ 调大”补救，因为那会把一个饱和的辅助项变成主导项。

## 2. 预注册执行核对

| 预注册项 | 执行情况 |
|---|---|
| 先写预注册并冻结 | `docs/M1_JSR_PREREG_20261106.md`，SHA256 `4961e2b0…`，在任何 JSR 结果前提交（commit `e137843`） |
| 匹配纯监督 Control | 已定义（同初始化/400 标签/1600 步/lr/bs/数据顺序，λ_c=0），**未训练**（G0 停止） |
| 负控制 | 已定义（正例=不同句的 dropout 视图），**未训练**（G0 停止） |
| Gate 0 三项全过才 pilot | **未全过** → 未进入 pilot |
| 不扫 λ_c/τ/步数/学习率 | 未扫；G0.2 失败后未做任何补救性重测或调参 |
| 不读 DEV/TEST | 未读；`dev_read=false`、`test_read=false` |
| 不覆盖历史资产 | 新 worktree `Semi-Supervised-Regression-jsr`，分支 `m1/jsr`，从 `8cd2a34` 起；历史 `simcse_e0` 只读 |

## 3. 资产与可复现

- worktree：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-jsr`，分支 `m1/jsr`，
  commit `e137843bdbbd52ef5a94570561c0b5c689d030e5`。
- Gate 0 JSON：`outputs/jsr/gate0/gate0.json`（SHA256 `957bddd0…`）
- Gate 0 日志：`outputs/jsr/logs/jsr_gate0.log`
- 预注册：`docs/M1_JSR_PREREG_20261106.md`（SHA256 `4961e2b0…`）
- Gate 0 脚本：`scripts/vad_research/sfcr_gate0.py`（SHA256 `b9a3aedb…`）
- 复现命令：
  `/root/autodl-tmp/rankup_project/envs/rankup/bin/python -u scripts/vad_research/sfcr_gate0.py --out-dir outputs/jsr/gate0 --device cuda`
- 未训练任何模型，因此**没有**新的 base.pth / 预测文件；`train_jsr_fit.py` 与 `jsr_summarize.py`
  已提交但未执行。
- run_history：`Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`
  追加 `R20261106-RESEARCH0014-JSR-GATE0`，status=`no_go`，exit=0，
  追加后行数 24，SHA256 `b3cccae8…`。

## 4. 设计局限（给后续候选的约束，不是对本候选的事后修改）

1. G0.2 用“λ=1 时的梯度比”同时承担“辅助项是否可用”和“校准后的 λ 是否合理”两件事；
   在**已饱和**的辅助目标上，前者会把一个本可通过校准使用的目标判死，后者又允许 λ 很大。
   两个后续方向（都必须新预注册，不能复用本候选阈值）：
   - 若仍用梯度预算，应直接对**校准后的 λ_c** 设上界（例如 λ_c ≤ 5），而不是对 λ=1 的比值设下界；
   - 或改用**非饱和**的对比信号（例如从 6657 条语料中挖掘 hard negatives，或使用
     SimCSE 以外的视图构造），使 λ≈1 时就有可观的梯度。
2. 本次诊断还提示：`base.pth` 的 dropout 双视图一致性（0.982）高于 SimCSE（0.853），
   因此“用 dropout 一致性做读出期正则”的候选（REPCON 一类）在机制上先天缺少信号；
   后续不应再以 dropout 视图一致性作为主要无标签信号。
3. JSR 的负结果不否定“监督拟合期保留无标签表示”这一大类；它否定的是**在这个已训练的
   SimCSE base 上、用同一个已饱和的 SimCSE 目标**做复诵。

## 5. 判定

`JSR_GATE0 = NO-GO`。未进入 pilot；没有可报告的 Student Raw/Final 或配对 Bootstrap，
因为按预注册不得在 Gate 0 失败后训练。下一步应换**无标签信息源或非饱和训练信号**，
而不是调 JSR 的 λ/τ。
