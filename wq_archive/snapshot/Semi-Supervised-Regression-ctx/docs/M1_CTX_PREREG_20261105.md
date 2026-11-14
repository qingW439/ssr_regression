# RESEARCH_0003 预注册：CxT（Contextual unlabeled Text）

> 预注册时间：2026-11-05 21:40 (Asia/Shanghai)，在 Gate 0 / GPU pilot 之前写入。
> 本候选只跑一次 seed0/fold0 有界 pilot；不扫描 context 窗口、学习率、损失权重。
> 不读取 DEV / TEST；不用折外标签做任何选择。

## 1. 假设

现有无标签利用方式主要集中在三类：伪标签/教师预测（P0、JACF、PLQ、ACLDP、RankUp ARC）、
特征空间几何（FGRC、NCCT、BC、VCC）、表示预训练（DAPT、SimCSE、RPCT、FVICReg）。
DAWS 已经证明：同文档相邻句子的 **人类 VAD 标签** 迁移噪声过大（coverage 30.5%，
V/A/D Pearson 0.130/0.216/−0.131，三维 MAE 均差于全局均值），因此“邻居标签”不可用。

CxT 换一个信息源：**邻居句子的文本本身**，而不是邻居的标签。具体地，对每个目标句，
把同一文档中、字符跨度最近的 **无标签** 前句和后句作为上下文，与目标句一起送入编码器。
上下文不提供任何 VAD 标签，只提供局部话语/主题/指代信息，帮助消解目标句的情感歧义。

- 信息源：7562 条无标签训练句的文本 + 文档内字符跨度顺序（`<doc>_<start>_<end>`）。
  上下文池**严格只含无标签句**，不含 500 条带标签句，避免把训练标签通过邻居文本间接带入。
- 不使用：ARC/排序、伪标签、教师预测、特征 kNN 图、外部词典、额外预训练、DEV/TEST。
- 预期：若局部上下文能消解 V/A/D 歧义，匹配的 96 步分支在 holdout 上的 Student Raw
  MAE 改善 ≥0.002、CCC 改善 ≥0.005；随机上下文负控制不应复制该改善。
- 机理：目标句单独编码时，指代、转折、否定、篇章情绪走向不可见；把相邻无标签句
  作为额外 token 输入，给共享编码器提供局部语境，而不改变标签或损失函数。

## 2. 上下文构造（预注册，单一配置）

对每个目标句 id（`<doc>_<start>_<end>`）：

1. 在**全部训练文本**（500 labeled + 7562 unlabeled）中按 `doc` 分组、按 `start` 排序，
   定位目标句。
2. 从目标句向左/右扫描，取最近的、属于 **7562 条无标签池** 的句子。
   若与目标句的字符 gap > 512，则该侧无上下文。
3. 输入文本固定为 `target </s> prev </s> next`（缺失侧省略），tokenizer 截断到 128。
   目标句放在最前，保证目标本身不被上下文挤掉；上下文只在剩余 token 预算内进入。
4. `random` 负控制：同样格式和 token 预算，但 prev/next 来自**另一个文档**的随机目标
   （固定 seed 20261105），保留长度/格式/计算量，只破坏文档内相邻关系。
5. `none` 匹配纯监督控制：只用 target，不加任何上下文。

不使用 400 条训练标签的邻居文本作为上下文；上下文池只含 unlabeled。
holdout 的上下文也只从 7562 条无标签池构造，绝不使用 holdout 标签。

## 3. 匹配纯监督 Control

- 编码器初始化：`outputs/simcse_e0/seed0_fold0/base.pth`（UVR-SimCSE，1600 步监督 base）。
- 控制 `none`：同一 base、同 96 步、同 lr 5e-6、同 batch 16、同数据顺序、同 seed，
  只用 target 文本，λ_u=0（纯监督续训）。
- 候选 `real`：除输入加真实上下文外，其余完全相同。
- 负控制 `random`：除上下文来自其他文档外，其余完全相同。
- 评价：seed0 fold0 的 100 条折外样本；Student Raw（训练端）为主，Student Final（VRR）
  同时报告；不读 DEV/TEST。

## 4. Gate 0（离线诊断，GPU 前）

在 400 条训练标签上拟合、100 条 holdout 上评价：冻结 UVR-SimCSE mean-pool 特征 +
ridge（α 只在 400 条训练内 5 折 CV 选择）。比较 target-only、target+prev+next、
target+diff、target+prod、context-only，以及 random-context 对应版本。

**停止规则（只有明确负结果才停）：** 若所有 real-context 变体的 holdout MAE 都比
target-only **差至少 0.0010**，且所有 real-context 变体的 CCC 都比 target-only
**低至少 0.0030**，则 Gate 0 = NO-GO，不启动 GPU pilot。
否则（弱正、混合或不确定）进入 §5 的有界 GPU pilot。

Gate 0 是诊断门，不是最终判据；最终判据是 §5 的匹配 GPU pilot。

## 5. Gate 1（有界 seed0/fold0 GPU pilot，唯一判据）

只跑 `none` / `real` / `random` 三臂，各 96 步。预注册判据（全部满足才 GO_CANDIDATE）：

1. `real − none`：OOF Macro-MAE ≤ **−0.0020**（real 更好）；
2. `real − none`：OOF Macro-CCC ≥ **+0.0050**；
3. `random` 不得复制：`random − none` 的 MAE > −0.0010 或 CCC < +0.0020；
4. 逐维无严重退化：任一维 OOF R² ≥ **−0.10**；
5. 改善必须出现在 **Student Raw**；Student Final 只作为附加报告，不用 Final 的改善
   声称训练端增益；
6. 报告逐维 V/A/D 的 MAE/Pearson/CCC/R²、SD ratio、mean bias，以及覆盖率和上下文长度。

若任一条件不满足 → **NO-GO**，立即停止该候选；不换 context 窗口、不换学习率、
不换损失权重、不补跑 seed1/2。若全部满足 → **GO_CANDIDATE**，只记录有界 pilot 证据，
不声称已完成 V2 三种子五折正式准入。

## 6. 纪律

- 不读 DEV/TEST；不用 holdout 标签做上下文、拟合、早停或选择。
- 不覆盖历史模型/基线；新工作树 `Semi-Supervised-Regression-ctx`，分支 `m1/ctx`，
  从 `8cd2a34` 建立。
- 只跑一个候选、一个配置；Gate 1 失败即停止。
- 每次实验追加 `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`，
  含 id、时间、命令/配置哈希、状态、退出码、指标、产物路径。
- 远端 GPU 命令遵守 Supervisor 持有的 `supervisor_gpu.lock`；Worker 不重复获取该锁。

## 7. 复现与产物

- Gate 0 脚本：`scripts/vad_research/ctx_gate0.py`
- Gate 0 结果：`outputs/ctx/ctx_gate0.json`
- GPU pilot 脚本：`scripts/vad_research/train_ctx_fold.py`
- GPU 结果：`outputs/ctx/seed0_fold0/{none,real,random}/oof_predictions.parquet`、
  `run_config.json`、`label_isolation.json`、`ctx_summary.json`
- 代码/预注册 SHA256 写入 `ctx_summary.json`。
