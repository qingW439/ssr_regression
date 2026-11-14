# UFA（Unlabeled Feature Anchoring）seed0/fold0 pilot：NO-GO（2026-11-06）

## 0. 结论

**UFA 明确 NO-GO，且不是功效不足的 null，而是机制性失败。**

把编码器在 1600 步监督拟合期间锚定到冻结 SimCSE 表示，确实按设计保住了 label-free 几何
（最终 cos(z, z0)=**0.973**，ctrl 为 0.150），也能把 400 条标签拟合到 L1=0.0093；但 base 模型在
fold0 holdout 上的 macro-MAE 从 ctrl 的 **0.1512** 崩到 **0.5903**，R² 从 **+0.347** 变成
**-8.24**，sd_ratio 从 0.49 升到 **2.15**。预注册的 P1/P2/P3/P4 全部失败。

机制读数：**监督拟合期间的编码器漂移不是（仅仅）过拟合，而是 VAD 泛化所必需的。** 锚定把表示
钉在 SimCSE 附近后，400 条标签的拟合被迫全部由 768→768→3 的 head 承担；head 在训练点上拟合到
L1 0.009，但在 holdout 上剧烈外推，预测方差约为真值方差的 2 倍。把锚点换成错误对应（shuf）后
表示仍能部分漂移（cos 0.317），崩得轻一些（MAE 0.213），说明损害不是“锚错了”，而是“强表示锚定
本身”与监督适配冲突；正确的锚定最强、最可实现，因此最差。

## 1. 预注册与执行

- 预注册：`docs/M1_UFA_PREREG_20261106.md`，commit `8ab4eee`，
  sha256 `65043b2490daa38376038bd382f0cd6538e667bb724daebdc52daaf60b859fc9`。
- 数据：lb500 seed0 fold0；400 条 fold-train 标签用于监督，100 条 holdout 只用于指标；
  无标签为三个 seed 的 `train_ulb` 交集 6657 条
  （ids sha256 `b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05`）。
- 参考 z0：冻结 `pretrained/roberta-base-simcse` 的 mean-pooled 表示，**不含任何 EmoBank 标签**。
- 三个 arm 完全同初始化、同 1600 步（batch 64，lr 1e-4，wd 0.01，clip 1.0，L1，数据顺序 seed 31000）、
  同 96 步纯监督 readout（lr 5e-6，bs 16，seed 17000）与同一 VRR 推理后处理。
  - `ctrl`：λ=0，无任何无标签 forward（匹配纯监督 Control）。
  - `ufa`：`L = L1 + 0.05 * mean(1 - cos(z_u, z0_u))`，无标签流 seed 51000。
  - `shuf`：同 λ/loss/计算量，z0 按固定无不动点置换 π 跨句打乱（负控制）。
- 未读 DEV/TEST；未用 holdout 标签/文本做训练、锚定或选型；无伪标签、无 teacher、无词表。

## 2. Gate 0（PASS，离线，无优化器步）

| 检查 | 结果 |
|---|---|
| G0.1 参考完整性（6657×768、id 顺序、语料 hash） | PASS |
| G0.2 梯度预算：λ=0.05 时锚定/监督编码器梯度比 ∈ [0.05,0.50] | PASS，**0.2126** |
| G0.3 负控制：π 无不动点且锚定损失量级匹配（≤5%） | PASS，相对差 **0.0465** |

Gate 0 同时记录了动机诊断：历史 `base.pth` 与 SimCSE 在 2000 条无标签句上的
`cos` 均值 **0.1500**（median 0.1544），特征范数 17.36 → 5.40。Gate 0 sha256：
`099341b07090b3779fc8f996d49e4a11319d3bfec3543bbd974a01c42bc4045d`（history 追加后）。

## 3. Pilot 结果（n=100，Student Raw 为主）

| arm | MAE | Pearson | CCC | R² | sd_ratio | train L1（末16步） | 锚定损失（末16步） | 最终 cos(z,z0) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ctrl | **0.15175** | 0.5843 | **0.48345** | **0.34179** | 0.5302 | 0.00622 | — | 0.150（Gate 0 历史 base） |
| ufa | 0.43622 | 0.3723 | 0.22537 | **-4.41766** | 1.8246 | 0.00931 | 0.02721 | **0.9733** |
| shuf | 0.20701 | 0.4015 | 0.37476 | -0.09992 | 0.8174 | 0.03570 | 0.53428 | 0.3169 |

Student Final（VRR，仅报告）：ctrl 0.15208/0.5885/0.5175/0.3554；ufa 0.44634/0.3732/0.2290/-5.2660；
shuf 0.21636/0.4095/0.3906/-0.2009。VRR 没有改变结论。

**Readout 之前的 base 模型**（同一 100 条 holdout，仅用于机制归因）：

| arm | MAE | CCC | R² | sd_ratio |
|---|---:|---:|---:|---:|
| ctrl | 0.15116 | 0.46945 | 0.34693 | 0.4923 |
| ufa | **0.59031** | 0.15619 | **-8.23640** | **2.1486** |
| shuf | 0.21324 | 0.35189 | -0.18109 | 0.8682 |

即 ufa 的崩塌发生在 base 阶段，不是 96 步 readout 引入的；readout 只是略微缓解（0.590 → 0.436）。

### 预注册判据

| 判据 | 结果 |
|---|---|
| P1：ufa−ctrl dMAE ≤ −0.0020 且 CI 上界 <0 | **FAIL**：dMAE **+0.28447**，95% CI **[+0.21898, +0.35668]** |
| P2：dCCC ≥ +0.0050 且 CI 下界 >0 | **FAIL**：dCCC **−0.25808**，95% CI **[−0.34485, −0.17218]** |
| P3：ufa−shuf dMAE ≤ −0.0010 或 dCCC ≥ +0.0030 | **FAIL**：dMAE **+0.22921**（CI [+0.16439,+0.30183]），dCCC **−0.14939** |
| P4：任一维 R² ≥ −0.10 | **FAIL**：V −1.44 / A −5.47 / D −6.34 |
| P5：任一维 SD-ratio 下降 ≤ 0.03 | PASS（ufa 的 sd_ratio 反而上升） |

`gate1_pass = false`；按预注册停止：**不跑 seeds 1/2，不跑五折，不调 λ/步数/学习率/置换种子**。
本次失败幅度极大（dMAE ≈ 0.28、R² ≈ −4.4），不属于“n=100 功效不足”的情形，预注册中的功效声明不适用。

## 4. 机制归因

1. **锚定按设计生效，但方向错了。** 最终 cos 0.973 说明表示几乎没离开 SimCSE；训练 L1 仍降到 0.0093，
   说明模型确实拟合了 400 条标签。问题在于拟合全部由 head 完成：head 在训练点附近把残差压到很低，
   但离开 400 个点后外推爆炸（holdout sd_ratio 2.15，R² −8.24）。
2. **编码器漂移是必要的，不是过拟合。** 历史 base 与 SimCSE 的 cos 只有 0.150、范数从 17.4 降到 5.4，
   但正是这个漂移让 base 的 holdout MAE 从 SimCSE 线性读出（ridge ≈0.168）降到 0.151。
   UFA 把漂移拿走，就把模型退回到“冻结特征 + 高容量 head”，而 head 在 400 点上比线性 ridge 更容易过拟合。
3. **shuf 的对照说明损害来自“强锚定”而不是“锚错”。** shuf 的锚点不可实现，表示仍漂移到 cos 0.317，
   因此崩得轻（MAE 0.213）；正确的 ufa 锚点最可实现，因此把表示钉得最死、最差。
4. **与既有失败方向的关系。** REPCON/RMSC/VAT 一类“输出平滑”失败，是因为 base 已对输入扰动很平（本候选
   Gate 0 前诊断：pooled 特征 ε=0.1 只改变预测 0.006；输入 embedding ε=0.05 只改变 0.0012）；
   UFA 是**表示锚定**，不是输出平滑，但仍然失败。两类结果共同指向：这个 400 标签/768 维特征/125M
   编码器的设定下，**约束函数或表示都只会削弱监督适配；可用的无标签收益必须来自“增加有效标签信息”
   或“更好的初始化”，而不是正则化。**

## 5. 资产与记录

- 工作树：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-ufa`，分支 `m1/ufa`（从 `8cd2a34`）。
- 预注册/脚本 commit：`8ab4eee`；结果文档另提交。
- 预注册 sha256：`65043b2490daa38376038bd382f0cd6538e667bb724daebdc52daaf60b859fc9`
- Gate 0：`outputs/ufa/gate0/gate0.json`、`z0.npy`（sha256 `82b44f26…`）、`perm.npy`、`stats.json`、
  `outputs/ufa/logs/ufa_gate0.log`
- Pilot：`outputs/ufa/seed0_fold0/ufa_summary.json`、`base_only_holdout.json`、
  `{ctrl,ufa,shuf}/sup96/oof_predictions.parquet`、`outputs/ufa/logs/{train,readout}_*.log`
- 三个新 base checkpoint 的 sha256：
  ctrl `3abb2666…`、ufa `cb7a4677…`、shuf `96f3133b…`。**这三个 478MB checkpoint 在哈希后已删除**，
  因为 `/root/autodl-tmp` 当时已 100% 满（仅剩 569MB）；未删除任何历史模型/基线/预测，OOF、summary、
  log 与哈希全部保留。
- 历史追加：`R20261106-RESEARCH0016-UFA-GATE0`、`...-UFA-PILOT`、`...-UFA-FINALIZE`，写入
  `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`。

## 6. 下一步（不是本轮候选的补救）

- 不要把 UFA 换个 λ 或换成“部分锚定”再试；本轮已说明强锚定方向错误，弱锚定按 Gate 0 的梯度预算
  只会是噪声级改动。
- 后续候选应把“编码器漂移是必要的”当作约束：**不要正则化监督表示**；优先增加有效标签信息
  （更好的 label-preserving augmentation / 更多可用标签）或改进初始化（label-free 表示），
  并继续用匹配纯监督 Control 隔离无标签贡献。
- 若要继续任何“表示保持”类方法，必须先给出一个不削弱监督适配的机制（例如只在训练早期锚定、
  或锚定到监督适配后的参考），并作为新的预注册候选，而不是本轮结果的事后调参。
