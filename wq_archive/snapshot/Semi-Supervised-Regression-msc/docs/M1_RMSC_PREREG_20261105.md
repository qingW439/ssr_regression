# M1 候选预注册：RMSC（Round-trip-verified MLM Substitution Consistency）

**任务**：RESEARCH_0006（唯一新候选）
**冻结时间**：2026-11-05 22:20 +08
**工作树**：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-msc`，分支 `m1/msc`，起点 `8cd2a34`
**隔离**：新 worktree；不覆盖、不删除任何历史模型、基线、预测或结果。

> 本文件在 Gate 0 与任何 pilot 训练之前写入。写入后，下列假设、门槛、停止规则不得根据结果修改。
> 若需修订，必须另起文件并同时报告旧、新判据下的结论。

## 0. 背景与要解决的问题

`ADMISSION_V2_PREREGISTERED.md` 规定：M1 必须在匹配纯监督 Control 之上证明
无标签数据带来增量；仅换监督损失或后处理不算。此前的候选（LAWS、DAWS、CxT、
ASC、RankUp/ARC、NCCT、VCC、RPCT、LRC、UVR 插值、层冻结/轨迹基线）都在
seed0/fold0 或更早的 Gate 失败。

诊断结论（`M1_DIAG2_20261105.md`、`M1_GATE3_20261105.md`）：

1. UVR 的优势主要来自初始化/优化条件与非线性局部可读性，不是冻结线性可读性；
2. 微调把有效秩从 ~158 压到 ~13，但秩压缩与性能提升同时发生，保留压缩方向无效；
3. 在 UVR 特征上继续换对比/邻接/伪标签损失已经多次失败；
4. `M1_VIEWS_GATEA_20261105.md` 因缺少**可审计的文本变化验证器**而停止规则化
   否定/时态增强：规则变化无法保证语义保持，也无法独立验证情绪方向。

RMSC 直接针对第 4 点：不手写规则，而是用**本地已有的 RoBERTa MLM** 生成
最小词级替换，并用**往返可逆性（round-trip）**在模型层面验证该替换是语境
可接受的；再把这种替换作为无标签文本上的**预测一致性**训练信号。它不读取
任何无标签 VAD 标签，不使用伪标签，不使用 DEV/TEST。

## 1. 可证伪假设（预注册）

**H1（信号存在）**：在 EmoBank 训练集无标签句上，冻结 RoBERTa MLM 生成的
15% 掩码替换中，有足够比例能通过往返验证（原词仍在替换后上下文的 top-5），
即存在一批语境可接受、非破坏性的词级编辑。

**H2（信号可用）**：以这些编辑构造 `(原句, 编辑句)` 对，在匹配的 96 步
纯监督读出上加入预测一致性项，能够改善 Student Raw 的 OOF Macro-MAE 与
Macro-CCC，且该改善不由“任意噪声扰动”复制。

**H3（特异性）**：同样编辑位置、同样编辑数量的**随机词表替换**负控制
（无语境/无往返验证）在同样校准到 10% 梯度预算时，不能复制 H2 的增益。

若 H1 不成立（Gate 0 失败），或 H2/H3 在 seed0/fold0 不成立（Gate 1 失败），
候选立即 NO-GO；不扩展到 seeds 1/2，不扫 λ、学习率、掩码率或温度。

## 2. 无标签信息源与训练信号（与已否决路线的区别）

| 项 | RMSC |
|---|---|
| 无标签信息源 | 三个 seed 的 `train_ulb` 交集（6657 条）的**文本本身**，经本地 `pretrained/roberta-base` MLM 生成词级替换；不使用任何无标签 VAD 标签、伪标签、教师预测作为标签 |
| 训练信号 | `L1(labeled) + λ · MSE(f(编辑句), sg(f(原句)))`；原句预测为 stop-grad 目标 |
| 与 SimCSE/dropout 的区别 | 正例不是同一句的 dropout 视图，而是**离散词级编辑后的不同 token 序列**；验证器是 MLM 往返，不是恒等 |
| 与 RankUp/ARC 的区别 | 不做 pair 排序、不训练 ARC logits、不设 arc_weight |
| 与 NCCT/图方法的区别 | 不建 kNN 图、不做邻居对比、不假设特征空间邻接可靠 |
| 与 CxT 的区别 | 不把上下文拼进输入；输入始终是单句，仅施加词级替换 |
| 与 LAWS/外部词典的区别 | 不引入外部情感词典或 PMI 词表；只用语料内 MLM |
| 与伪标签/自训练的区别 | 目标不是标签，而是模型对同一语义的**自身预测**；无 hard pseudo-label |
| 与 views 规则增强的区别 | 不手写否定/时态规则；每个编辑都经过独立于 VAD 模型的往返验证 |

## 3. 固定配方（所有臂共用）

- 初始化：`outputs/simcse_e0/seed0_fold0/base.pth`（UVR-SimCSE 1600 步基座，
  sha256 在运行日志中记录）；
- 数据：seed0，fold0；400 条 TRAIN 标签，100 条折外 holdout；标签只用于 L1；
- 监督：96 步，batch 16，lr 5e-6，AdamW，wd 0.01，clip 1.0，L1，max_len 128；
- 每步在 labeled forward 之前用固定 `torch.manual_seed(90000+step)` 重置 RNG，
  保证 ctrl/msc/rnd 的 labeled dropout 掩码逐 step 相同；
- 评价：Student Raw 与既有 VRR（`encode` + `knn_calibrate` + 1.2 放大）两套都报告；
- 无 early stopping、无按 holdout 选步、无 DEV/TEST。

## 4. Gate 0（训练前，必须全部通过）

在 6657 条无标签句上，以固定种子 20261105、15% 掩码、最多 10 个位置/句：

- **G1 覆盖**：至少 60% 的句子得到 ≥1 个通过往返验证的替换；
  被接受句子的平均编辑数 ≥ 1.0；
- **G2 非破坏性**：在 1000 条被接受句的固定子集上，冻结 base 模型的
  原句/编辑句预测 macro Pearson ≥ 0.90，且逐维平均 |Δpred| 的中位数 ≤ 0.05
  （归一化 VAD 尺度）；该检查只用文本与模型输出，不用标签；
- **G3 非 no-op**：用 16 条 labeled + 16 条无标签 pair 做一次前向/反向探针
  （eval 模式、无优化步），在 λ=1 时一致性梯度范数 / 监督梯度范数
  的比值 r 满足 `0.01 ≤ r ≤ 10`。若 r < 0.01，判为 no-op（同 RPCT/LRC 的
  失败模式），立即 NO-GO，不启动训练。

通过后，冻结 `λ_msc = 0.10 / r_msc`，裁剪到 `[0.02, 50]`；随机替换控制
用同一规则得到 `λ_rnd = 0.10 / r_rnd`，也裁剪到 `[0.02, 50]`。此后不再改 λ。

## 5. Gate 1（有界 seed0/fold0 pilot）

三臂，各自独立输出目录：

- `ctrl`：λ=0，同 base、同 96 步、同 labeled 顺序/掩码；
- `msc`：MLM 往返验证替换 + 一致性，λ=λ_msc；
- `rnd`：同位置、同数量的随机词表替换 + 一致性，λ=λ_rnd（负控制）。

**主判据（Student Raw，100 条 OOF）**：

1. `ΔMAE(msc − ctrl) ≤ −0.0020`；
2. `ΔCCC(msc − ctrl) ≥ +0.0050`；
3. msc 任一维 OOF `R² ≥ −0.10`；
4. msc 的 macro `SD_pred/SD_true` 不得比 ctrl 低超过 0.03（防止一致性把预测压成均值）。

**特异性判据**：

5. `msc` 相对 `rnd` 满足 `ΔMAE ≤ −0.0010` **或** `ΔCCC ≥ +0.0030`。

全部满足 → pilot PASS，状态 `GO_CANDIDATE`（仅表示值得进入 seeds 1/2 与五折，
不声称 M1 已完成）。任一不满足 → `NO-GO`，立即停止，不跑其他 fold/seed，
不调 λ、学习率、掩码率、替换数或温度。

**统计报告**：对 100 条 OOF 做配对 Bootstrap（B=10000，按样本重采样）给出
ΔMAE/ΔCCC/ΔR² 的 95% CI。由于 n=100 的 CI 宽度约为 ±0.005，本 pilot 的
CI **只作描述**，不作为晋级硬门槛；最终 M1 判定的 CI 证据必须来自预注册的
三种子五折 OOF。不得用 pilot 的 CI 或 DEV 结果替代最终判定。

## 6. 停止与记录规则

- Gate 0 任一失败：写 Gate 0 结论与原因，不启动 GPU 训练，不探索替代掩码率；
- Gate 1 失败：写 Student Raw/Final、逐维、bootstrap、Student Raw 差值，
  记录 NO-GO 原因；不扩展到 seed1/2；
- 每次实际执行（Gate 0 或 pilot）都追加
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`，
  含 id、时间、命令/配置哈希、状态、退出码、指标、产物路径；
- 不读取 DEV/TEST；holdout 文本不进入无标签编辑语料（运行前断言）；
- 不覆盖历史模型或基线；只写 `Semi-Supervised-Regression-msc` 下的新路径。

## 7. 预期失败模式（预先声明）

1. 一致性项把预测拉向原句的（可能错误的）自身预测，压小方差 → CCC 不升反降；
2. 96 步、400 标签下辅助项有效梯度太小，等价 no-op；
3. MLM 替换改变情绪词（如否定/强度词），引入方向性噪声 → MAE 变差；
4. 随机替换控制与 MLM 替换同样有效 → 增益只是通用平滑，不是新信息。

任一出现，均按预注册规则判 NO-GO 并如实记录。
