# CSC-VAD M1 新颖性审计

**结论：NOVELTY NO-GO。** 本次限定范围排重未发现一篇与所述 CSC-VAD 在数据、三维输出和实现细节上逐项相同的论文；这不是不存在先例的证明。现有方案的唯一新增机制，可分解为已有的平方 ε-insensitive / 集合距离损失、教师学生一致性，以及由标注 TRAIN 残差估计的阈值。已发表工作已经把不确定性集合用于半监督伪监督。当前没有可辩护的独立方法贡献或覆盖保证，因此按预设门槛停止原型实现。若继续研究，应先提出并论证具体超出这些组成部分的机制或可检验理论命题；本审计不替换研究方向，也不改变固定超参数。

## 审计范围与仓库隔离

- 原仓库：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression`，检查时位于 `vad-m1-v3-pseudolabel-calibration`，HEAD 为 `e45575d642b301e0410642054cef6ee0999bdc7d`。原工作区存在 M0 代码与测试修改以及未跟踪的 `docs/`；未更改这些文件或历史 checkpoint、日志。
- 独立工作树：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-m1-csc`，从该 HEAD 以 detached 状态创建；审计文档只写入此工作树。
- 数学核查基于任务中指定的 CSC 机制：TRAIN-only 联合残差校准得到三维轴对齐半径，学生强视图输出到教师弱视图中心的集合距离一致性。没有借用既有报告的路径或哈希作为已核实事实。
- 文献检索只覆盖紧邻机制：平方 ε-insensitive 损失、点一致性、集合伪监督、conformal 半监督学习与回归分布监督；未进行开放式穷举。

## 数学关系

设学生强视图输出为 \(z_{id}\)，停止梯度的教师弱视图输出为 \(t_{id}\)，\(d\in\{V,A,D\}\)，样本数为 \(B\)，半径为 \(r_d\ge0\)。以相同归一化输出尺度定义轴对齐集合 \(C_i=\prod_d[t_{id}-r_d,t_{id}+r_d]\)，其平方坐标距离损失为

\[
L_{\mathrm{CSC}}=\frac{1}{3B}\sum_{i,d}\bigl[\max\{0,|z_{id}-t_{id}|-r_d\}\bigr]^2.
\]

这是对教师中心的**平方 ε-insensitive consistency**，其中各维 \(\epsilon=r_d\)。其半径是在 TRAIN 上估计的，改变阈值来源，不改变损失族。\(r_d=0\) 时逐元素有 \([\max(0,|z-t|)]^2=(z-t)^2\)，因此只要 C1 使用相同视图、stop-gradient、尺度与 `mean-over-batch-and-dimension` reduction，CSC 与点 MSE 一致性在 loss 和学生梯度上严格等价（浮点舍入除外）。在内部及边界 \(|z-t|\le r_d\) 损失与梯度为零；外部学生梯度为 \(2\operatorname{sgn}(z-t)(|z-t|-r_d)/(3B)\)。边界取零次梯度。

校准标签通过 \(r_d\) 向机制注入误差**幅度**信息，但集合中心仍完全来自教师预测。若教师对某维系统性偏移，半径只放宽允许区域，不能指示学生向真实目标的哪一侧移动；集合内部甚至完全不更新。因此 CSC 没有独立于教师预测的无标签目标方向信息。

若联合残差分数为 \(s_j=\max_d |y_{jd}-\hat y_{jd}|/a_d\)，单一分位数 \(q\) 生成 \(r_d=q a_d\)，则三个维度共享阈值，覆盖事件是三维同时落入**轴对齐 box**。共享最大分数并未估计协方差、交叉项或旋转方向；它不等同于 Mahalanobis 椭球或真正的跨维相关结构建模。

## 校准边界

五折 OOF 残差的经验分位数可以作为训练内部的阈值估计，但不能直接称为具有严格有限样本覆盖的 conformal prediction。标准 split conformal 的有限样本边际保证要求固定拟合模型、与拟合集分离且可交换的校准分数，并使用有限样本修正分位数。五个 OOF 模型共享多数拟合样本；简单合并 OOF 分数，再给单一最终教师模型套用半径，所得分数与最终预测规则不具备该标准论证的对应关系。CV+/jackknife+ 的覆盖结果使用专门的跨折预测集构造，不能移植给此处的简单 OOF 分位数。若仅称为「TRAIN-only 经验校准半径」，数学表述是准确的。

## 定向相近原文

| 原文 | 与 CSC 的重合及边界 |
|---|---|
| Smola & Schölkopf, *A Tutorial on Support Vector Regression* ([Statistics and Computing, 2004](https://doi.org/10.1023/B:STCO.0000035301.49549.88)) | ε-insensitive dead zone 是成熟损失族；CSC 使用其平方距离形式做一致性。 |
| Tarvainen & Valpola, *Mean teachers are better role models* ([NeurIPS, 2017 作者原文](https://arxiv.org/abs/1703.01780)) | 学生与停止梯度教师预测的一致性及随机视图已有先例；CSC 改变允许误差区域。 |
| Lienen, Demir & Hüllermeier, *Conformal Credal Self-Supervised Learning* ([COPA/PMLR 204, 2023](https://proceedings.mlr.press/v204/lienen23a.html)) | 已用 conformal 构造集合形式的伪监督并从集合训练；其对象是分类标签上的 credal sets，非三维连续回归 box，且其保证不能归属于 CSC。概念上的集合伪监督已被覆盖。 |
| Lin et al., *Semi-Supervised Counting via Pixel-by-Pixel Density Distribution Modeling* ([IEEE TPAMI, 2025](https://doi.org/10.1109/TPAMI.2025.3532512)) | 已发表的半监督连续量估计采用分布表征和一致性；其分布匹配机制不同于 CSC box 距离，说明回归伪监督不局限于点值。 |
| Barber et al., *Predictive inference with the jackknife+* ([Annals of Statistics 作者原文](https://arxiv.org/abs/1905.02928)) | 跨拟合预测集的有限样本分析需要其特定集合构造，不能替代 CSC 的 OOF 覆盖证明。 |

定向检索还发现 *An Uncertainty-Aware Pseudo-Label Selection Framework using Regularized Conformal Prediction* ([作者预印本](https://arxiv.org/abs/2309.15963))，其 conformal 不确定性集合用于半监督伪标签筛选，进一步压缩宽泛的「校准集合帮助 SSL」主张；由于此处未核实正式发表版本，不将其列作已发表论文。上述相近工作并非 CSC 完全同构的证明；NO-GO 的依据是当前可陈述的差别主要为现有机制的任务化组合，且没有建立额外性质。

## 门槛执行结果

依照任务的事先停止规则，不生成 `M1_CSC_METHOD_SPEC.md`、`M1_CSC_PROTOCOL.json`，不新增 `csc_core.py`、runner、shell 脚本或测试；不运行 OOF、GPU smoke、160-step 训练、C0/C1/M1 seed0，也不访问 DEV/TEST。CPU pytest 与源码 SHA256、训练命令不适用，因为没有冻结或执行原型代码。此处的 **NO-GO 是方法贡献门槛判断，不是 CSC 在 EmoBank 上效果无效的实验证明**。
