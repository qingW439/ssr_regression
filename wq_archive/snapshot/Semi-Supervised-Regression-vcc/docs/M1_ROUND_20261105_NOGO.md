# M1 组件一自主实验记录：VAD 条件化无标签对比（2026-11-05）

## 0. 结论

**本轮未产生新的 M1 模型；M1 仍未完成，未进入 SUCCESS。** 三个候选机制在离线/低成本门槛处被淘汰，因此**没有启动**任何 3 seeds × 5 folds 的正式 GPU 训练，也没有读取 DEV 或官方 TEST。

核心结论：在 500 条标注预算下，**细粒度 VAD 邻近关系不可可靠识别**。普通 SimCSE 确实存在与连续情绪距离不一致的负样本（top-10 中约 18.5% 是 VAD 近邻），但这一比例并不高于原始 RoBERTa（约 19.9%）；500 标签的贝叶斯 ridge teacher 对“是否 VAD 近邻”的 pair AUROC 只有 0.54–0.64，原始 RoBERTa 几何在 SimCSE 难负样本上的尾 precision 等于基率。因此，按“先用可靠邻近关系修正 SimCSE 假负样本”的路线训练，会把不可识别的标签噪声注入表示，不能支持正式实验。

## 1. 协议、基线与环境核对

| 项 | 值 |
|---|---|
| 远程主机 | AutoDL `connect.westc.seetacloud.com:24569`，容器 `autodl-container-10be4ca793-fcf61227` |
| 认证 | 一次性安装专用 ed25519 公钥后，全部命令使用 `BatchMode=yes` 的 `autodl-m1` 别名；密码未写入源码、日志或 Git |
| GPU / 磁盘 | RTX 4090 24564 MiB；`/root/autodl-tmp` 可用约 7.5 GB（93% 使用） |
| Python | `/root/autodl-tmp/rankup_project/envs/rankup/bin/python`，torch 2.4.1+cu121 |
| 基线实验提交 | `8cd2a3498bfde784c2c9793e6acc873dfe446fc9`（UVR-SimCSE，L3+L4 通过） |
| 总账提交 | `a73ac85d1d053d0ec0e70b5216fe111e387bc6d4`（组件一正式成立） |
| 基线指标 | Macro-MAE 0.17105；Pearson 0.5165；CCC 0.4119；R² 0.2806（3 seeds × 5 folds OOF） |
| 独立重算 | 从 `outputs/simcse_e0/seed{0,1,2}_fold{0..4}/sup96/oof_predictions.parquet` 重算：MAE 0.171056、Pearson 0.516559、CCC 0.411882、R² 0.280541；与总账一致 |
| 本轮隔离工作树 | `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-vcc`，分支 `m1/vcc`，起点 `8cd2a34` |
| 数据 | EmoBank 固定 split；仅 train+dev，**未访问官方 TEST** |
| 关键哈希 | SimCSE model `5f42264f…`；lb500_s0 `c7c67afd…`；lb500_s1 `6236c82d…`；lb500_s2 `f2db1e75…`；dev `e8c39e89…` |

本轮没有覆盖、删除或修改 `8cd2a34` / `a73ac85` 对应的基线代码、权重、预测或正式结果。

## 2. 候选一：VCC（VAD 条件化负样本重加权）

### 2.1 机制假设

普通 SimCSE 把同 batch 中除 dropout 正例外的一切样本都当作负例。若两个无标签句在 VAD 空间接近，却被当作负例推开，就形成 false negative。候选机制是：用 TRAIN 内部 400 条标注拟合三维 Bayesian ridge teacher，对无标签 pair 估计“真实 VAD 距离 ≤ ε”的后验概率 π，按维度把负例权重改为 `1−π`，并做 per-anchor 质量守恒归一化，避免通过整体削弱负例来换取表面收益。

### 2.2 离线门槛与结果

门槛在运行前固定为：

- G1：SimCSE 的 hard-negative 中确实存在 VAD 近邻（相对于原始 RoBERTa 有可测的假负样本）。
- G2：500 标签 teacher 的 pair 后验 AUROC 在至少 2/3 个 seed 上三维均 ≥0.80。
- G3：真近邻的平均负权重 ≤0.50，非近邻 ≥0.90（至少 2/3 个 seed）。

实际结果（seed 0，n=24,750 个 fold 内 holdout pair）：

| 维度 | teacher pair AUROC | 真近邻平均权重 | 非近邻平均权重 |
|---|---:|---:|---:|
| V | 0.638 | 0.334 | 0.413 |
| A | 0.561 | 0.232 | 0.261 |
| D | 0.542 | 0.174 | 0.188 |

**G2、G3 均失败。** 权重几乎没有区分度；用这种后验去重加权，等于按噪声改变负例分布。

几何诊断还发现一个必须记录的协议问题：最初使用的 `outputs/audit_e0/features_raw_pool.npz` 并不是原始 RoBERTa 特征（未 L2 归一化，范数约 15，与当前 raw RoBERTa 的 cosine 仅 0.809），而是某个已微调编码器的特征。用它会得到“SimCSE 显著破坏 VAD 几何”的假象。改用真正的原始 RoBERTa 后：

| 编码器 | top-10 中 VAD 近邻比例 | 随机基率 | Spearman(sim, −VAD distance) |
|---|---:|---:|---:|
| UVR-SimCSE | 0.8151 | 0.7562 | 0.0574 |
| 原始 RoBERTa（真） | 0.8012 | 0.7562 | 0.0252 |

SimCSE 并没有比初始化更严重地破坏 VAD 几何；两者对细粒度 VAD 邻域都很弱。**G1 的“相对劣化”解释不成立**，但“存在假负样本”本身仍成立。由于 G2/G3 失败，VCC **NO_GO**，未启动 GPU 训练。

## 3. 候选二：3D-AMCR（三维自适应 margin 对比读出）

### 3.1 机制

借用 AdaCon 的连续标签自适应 margin 思路，在 UVR-SimCSE 冻结特征上训练一个投影头：正例为同一句的两个 dropout 视图，负例按三维 VAD 距离的 ECDF 加 margin；比较 Euclidean 距离、Pareto（逐维最大距离）和随机 margin 三种图。

### 3.2 结果（seed 0，5 folds，闭式 ridge 读出）

| 读出 | Macro-MAE | Pearson | Macro-CCC | Macro-R² |
|---|---:|---:|---:|---:|
| 原始特征 ridge（对照） | **0.16879** | 0.5454 | 0.44585 | **0.30357** |
| Euclidean margin + 拼接 | 0.16899 | 0.5437 | 0.44243 | 0.30103 |
| Pareto margin + 拼接 | 0.16898 | 0.5437 | 0.44247 | 0.30104 |
| Random margin + 拼接 | 0.16876 | 0.5445 | 0.44426 | 0.30233 |
| 仅投影特征 | 0.18824 | 0.5149 | 0.46273 | 0.20353 |

三维 margin 没有超过随机 margin 对照，也没有超过原始 ridge；仅投影特征 MAE 显著变差。**3D-AMCR NO_GO**，不进入全量微调。

## 4. 候选三：FVICReg（负例-free 三维因子化 VICReg）

### 4.1 机制

针对“假负样本关系不可识别”，改用无负例的 VICReg：共享 RoBERTa encoder，三个独立的 768→512→128 投影通道，分别做 invariance / variance / covariance 正则，并加跨通道正交项；在 6657 条无标签文本上训练 1 epoch，不使用任何标签或伪标签。

### 4.2 结果

训练 104 步完成（loss 51.40，无 NaN）。但线性探针直接否定该编码器：

| 特征 | Macro-MAE | Pearson | Macro-CCC | Macro-R² |
|---|---:|---:|---:|---:|
| pooled encoder | 0.32353 | 0.16574 | 0.15934 | −1.24150 |
| 三个通道拼接 | 0.22156 | 0.22395 | 0.20301 | −0.09883 |
| pooled + 通道 | 0.32117 | 0.16770 | 0.16175 | −1.20379 |

表示严重退化。**FVICReg NO_GO**；训练产物仅作为失败归档，不进入任何正式比较。

## 5. 为什么没有启动三种子五折训练

- 候选一的可靠性门槛 G2/G3 失败，训练会直接注入不可识别的 pair 噪声；
- 候选二的 margin 图不优于随机对照；
- 候选三的线性探针已经严重退化。

按任务书“OFFLINE_GATE 不通过则淘汰，不启动完整 GPU 训练”的规则，本轮停止在 GPU 正式训练之前。没有用 DEV 或 TEST 做任何选择；没有降低预注册门槛。

## 6. 资产与复现

- Git 分支：`m1/vcc`（起点 `8cd2a34`）；本轮归档提交见 `git log -1`
- 代码：`scripts/vad_research/vcc_gate.py`、`amcr_probe.py`、`run_fvicreg.py`
- 结果：`outputs/audit_e0/vcc_gate.json`（sha256 `f7736adb…`）、`amcr_probe.json`（sha256 `268c9030…`）
- 特征缓存：`outputs/audit_e0/vcc_gate_features.npz`（sha256 `cd34f94c…`，22 MB，未提交 Git）
- 失败权重：`pretrained/roberta-base-fvicreg-smoke5/`、`-invalid-nan/`、`-v2/`（各约 486 MB，未删除，标记为失败）
- 运行日志：`outputs/auto_search/logs/vcc_gate.log`、`amcr_probe.log`、`fvicreg_full2.log`

复现命令：

```bash
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-vcc
export VCC_REPO=$PWD OMP_NUM_THREADS=8
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
$PY -u scripts/vad_research/vcc_gate.py --device cuda --seeds 0,1,2
$PY -u scripts/vad_research/amcr_probe.py
$PY -u scripts/vad_research/run_fvicreg.py --device cuda --out /root/autodl-tmp/rankup_project/pretrained/roberta-base-fvicreg-v2
```

## 7. 下一步建议

在本协议下继续叠加“更复杂的无标签对比损失”先验成功率很低。若仍要完成 M1 组件一，应优先改变信息条件，而不是继续换损失名称：

1. 将标注预算提高到 1000（现有诊断显示 1000 标签时监督 ridge 已能满足原三项门槛），验证无标签表示是否仍有增量；
2. 换用情感领域预训练编码器或更强的句向量模型，再检验 VAD 邻域是否变得可识别；
3. 若导师允许，将创新点一重定义为“负例-free / 关系不可识别条件下的表示学习”，但必须先做新的可证伪门槛，不能把本轮失败包装成成功。

## 8. 状态

`M1_COMPONENT1 = NO_GO_THIS_ROUND`；`M1 = NOT_COMPLETED`；`M2` 与旅游领域适配未启动。
