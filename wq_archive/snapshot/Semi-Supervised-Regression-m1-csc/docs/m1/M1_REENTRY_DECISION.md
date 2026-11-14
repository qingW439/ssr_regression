# M1 重新立项审查：A / B

**决定（2026-10-29）：A = `NOVELTY_NO_GO`；B = `NOVELTY_NO_GO`。不推荐任一候选进入原型。** 这里判断的是下文可明确写出的最小机制，不声称排除了所有未来变体。仓库没有 A、B 的既有冻结公式；若提议者所指机制不同，必须先提交其公式和信息来源，不能沿用本判断的名称取得准入。

## 记录与证据边界

- CSC-VAD 正式登记为 **`NOVELTY_NO_GO`**。保留 `fd15bc65596fecdd7a05f40d5d922f57988caf10` 及其 [原审计](M1_CSC_NOVELTY_AUDIT.md)，不实施 CSC。该审计指出 CSC 是带 TRAIN 经验半径的平方 ε-insensitive 一致性；半径为零等于点 MSE 一致性，半径仅提供误差幅度，不提供新的目标方向；五折 OOF 经验半径没有自动的有限样本 conformal 保证。
- 本报告写于独立工作树 `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-m1-csc`，其起点为上述 commit。主仓库在检查时为 `e45575d642b301e0410642054cef6ee0999bdc7d`，已有 M0 代码及 `docs/` 未提交改动；本次未改主仓库或历史输出。
- 阅读了既有 [M1 效用失效审计](/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-m1-utility-audit/docs/m1/M1_UTILITY_FAILURE_AUDIT.md)、[首次来源审计](/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-m1-utility-audit/docs/m1/M1_TARGET_UTILITY_VALIDITY.md)、[TRAIN 内验证 V2](/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-m1-validity-v2/docs/m1/M1_TARGET_UTILITY_VALIDITY_V2.md)、[M0 HPL 对照审计](/root/autodl-tmp/rankup_project/Semi-Supervised-Regression/docs/m0/HPL_A0_MATCHED_CONTROL_AUDIT.md)及[核谱准备审计](/root/autodl-tmp/rankup_project/Semi-Supervised-Regression/docs/m0/SPECTRAL_READINESS.md)。还核对了仓库 README 中 RankUp 的 NeurIPS 2024 原文链接。没有发现可引用的统一 RankUp/SSR-RCUS/Mean Teacher/LACT 结果总表；因此不把这些历史运行概括为同协议的因果胜负。
- M1 旧 diagonal/crossdim 的 160-step 权重均匀，是负效用经过动量与非负截断后回退导致；14:20 的非均匀短运行来源不完整。后续锁定来源的 TRAIN 320/80/100 探针中，head-only 余弦对完整 encoder+head Adam 单步风险增量的符号吻合 18/36、合并 Spearman 0.119，判定 `NOT_SUPPORTED`（限所测状态与四批）。这降低了再用教师伪目标或局部代理推断真实收益的先验信心，但不直接否定 A/B。
- M0 审计证明 HPL A0 是与 A1 配对的纯监督 Control，A1 最佳检查点仍为其初始化；P2 是使用不同损失和优化器的强监督参照，**不能**冒充 A/B 的因果 Control。核谱旧结果的参数来源与复现记录不足，不能作 A/B 的有效性先验。此次只读取既有报告，没有读取原始 DEV/TEST、预测文件或指标 JSON。

## 公共符号与判断标准

令归一化 V/A/D 标签与预测属于 \([0,1]^3\)，\(L=\{(x_i,y_i)\}_{i=1}^n\) 是标注 TRAIN，\(U=\{u_a\}_{a=1}^m\) 是无标签 TRAIN；\(f_s\) 是带随机视图的学生输出，\(f_t\) 是停止梯度的弱视图教师输出。仅用 TRAIN 内预锁定的拟合/meta/探针划分提出可证伪假设，不使用 DEV/TEST 调方法。以下公式是名称在**不额外增加机制**时可审查的最小版本，不是实施规格。

### A：三维 label-displacement consistency

定义直接来自原三维回归头的位移 \(D_f(a,b)=f(a)-f(b)\in\mathbb R^3\)，不增加辅助头。标签位移的监督项及无标签位移一致性分别为

\[
L^L_\Delta=\frac{1}{3n^2}\sum_{i,j}\|[f_s(x_i)-f_s(x_j)]-(y_i-y_j)\|_2^2,
\quad
L^U_\Delta=\frac{1}{3m^2}\sum_{a,b}\|[f_s(u_a)-f_s(u_b)]-\operatorname{sg}[f_t(u_a)-f_t(u_b)]\|_2^2.
\]

包含 \(i=j\) 项（值为零）使恒等式精确。若 \(e_a=f_s(u_a)-\operatorname{sg}f_t(u_a)\)，则
\(L^U_\Delta=\frac{2}{3m}\sum_a\|e_a-\bar e\|_2^2\)。同理 \(L^L_\Delta=\frac{2}{3n}\sum_i\|[f_s(x_i)-y_i]-\overline{(f_s-y)}\|_2^2\)。所以 A **不等于**逐点 MSE 一致性：它删去所有样本共享的三维偏移；但它**严格等于**批内中心化的点一致性。标签位移并非额外标签，已由监督 MSE 的同一批 \(y_i\) 决定。无标签项只要求学生复制教师对样本间的相对预测，无法识别教师的共同偏差、尺度失真或错误相对顺序。

逐公式相近工作：[Mean Teacher](https://arxiv.org/abs/1703.01780) 的点项为 \(E\|f_s(u)-f_t(u)\|^2\)，A 对两个样本的预测**差**施加同一个平方一致性，相当于将点误差中心化。[RankUp（NeurIPS 2024）](https://arxiv.org/html/2410.22124) 用 \(\hat p_{ij}=\mathrm{softmax}(r(u_i)-r(u_j))\)，对弱视图伪排序与强视图排序作阈值化交叉熵；它约束顺序符号，A 约束连续三维差值，二者不完全同式，但无标签关系仍来自教师预测。若 A 改用相似度加权邻接对，\(\sum_{a,b}w_{ab}\|f(u_a)-f(u_b)\|^2\) 属于[流形正则化的图平滑项](https://www.jmlr.org/papers/v7/belkin06a.html)；权重和标签位移如何提供真正不同的方向，需要另一个明确机制，不能凭“displacement”命名成立。

**无标签新增信息：** 样本间教师预测位移及样本配对结构，均由当前模型和无标签输入导出；没有新的真实 VAD 位移。它最多改变一致性的不变性（忽略全局偏移），不能从无标签数据恢复绝对标签水平。

**可证伪 TRAIN 假设：** 在预锁定 320 拟合 / 80 meta / 100 探针的 TRAIN 划分中，若教师的成对 V/A/D 位移误差小于其绝对预测误差，A 相对同预算点一致性 C1 应在独立 100 条 TRAIN 探针上降低三维成对位移 MSE，且不增加绝对 V/A/D MSE。先用 80 meta 检查位移优于点预测的前提，100 探针仅作一次锁定后的评价；不能据此改配对、权重或阈值。

**最小因果对照：** 同初始化、标签/无标签顺序、优化器、视图与随机流的纯监督 S；S+\(L^L_\Delta\)；S+\(L^L_\Delta+L^U_\Delta\)；以及匹配 reduction 和预算的 C1。比较第三组对第二组的增量，才隔离无标签位移项；与 C1 比较检验是否超出点一致性。若只有位移 MSE 改善而绝对风险不改善，或 A 不优于 C1 / 增益随批次消失，就不支持目标风险假设。由于最小公式已由中心化点一致性与既有 pairwise learning 覆盖，**判定 `NOVELTY_NO_GO`**；即使实测有效也只能作为已有机制的任务消融。

### B：三维 joint-covariance consistency

对同一无标签 batch 的两种视图，定义 \(\mu_v=m^{-1}\sum_a f_v(u_a)\)、\(C_v=m^{-1}\sum_a(f_v(u_a)-\mu_v)(f_v(u_a)-\mu_v)^\top\in\mathbb R^{3\times3}\)，\(v\in\{s,t\}\)。最小联合协方差一致性为

\[
L^U_{\mathrm{cov}}=\frac{1}{9}\|C_s-\operatorname{sg}(C_t)\|_F^2
=\frac{1}{9}\sum_{d,e\in\{V,A,D\}}(C_s^{de}-C_t^{de})^2.
\]

对角项是每维预测方差，六个对称非对角项涉及 V/A/D 的联合变动。它**不等于**逐点一致性或单纯的逐维方差匹配：任意保留批内均值无关的共同平移、样本置换、某些协方差保持的变换均可使 \(L^U_{\mathrm{cov}}=0\)，即使每个样本的预测不一致。反过来逐点一致为零必使此项为零。若目标只是把所有非对角项压到零，那是另一种去相关正则，不是这里的教师协方差匹配。

逐公式相近工作：[Deep CORAL（ECCV 2016）](https://arxiv.org/abs/1607.01719) 对源/目标表示使用 \(L_{\rm CORAL}=\|C_S-C_T\|_F^2/(4d^2)\)。B 仅把两个域换为强/弱视图，把表示换为 \(d=3\) 的回归输出，常数因子不同而核心矩阵匹配相同。[VICReg（ICLR 2022）](https://arxiv.org/abs/2105.04906) 的 covariance 项为 \(d^{-1}\sum_{i\ne j}C(Z)_{ij}^2\)，目标为去相关；B 的目标是教师非对角协方差，故不与 VICReg 完全同式，却属于成熟的协方差正则族。若把 \(C_t\) 改成标注 TRAIN 的 \(\operatorname{Cov}(y)\)，那又是标签分布对齐而非教师视图一致性；它与 CORAL 及 RankUp 的回归分布对齐（RDA）重合，需要证明标注/无标签分布同质及增量信息，不能作为 B 的未声明创新。

**无标签新增信息：** 无标签输入上的教师预测三维二阶矩与学生随机视图的二阶矩；非对角项刻画**预测**相关，不是未知真实 VAD 的相关，更不是独立监督信号。批协方差还依赖样本组成及大小，易把教师偏差或低方差坍缩传给学生。

**可证伪 TRAIN 假设：** 在预锁定 TRAIN 划分及固定 batch 下，教师的无标签非对角协方差比逐维/点一致性更接近独立 TRAIN 探针的真实 VAD 非对角协方差；B 相对点一致性 C1 与只匹配对角方差的控制，应同时降低探针协方差误差及三维绝对 MSE。80 meta 仅检查前提，100 探针仅评价，不依评价修改公式。

**最小因果对照：** 同初始化、优化器、训练预算、随机流的 S、C1、`diag(C_s)-diag(C_t)` 匹配、完整 \(L^U_{\rm cov}\)；同一监督分支与 reduction。完整 B 若没有超出对角版的探针收益，或只使协方差像教师而绝对风险变差，或结果随 batch 组成翻转，目标风险假设失败。因为核心损失与 CORAL 的协方差矩阵匹配同构，且没有独立标签目标，**判定 `NOVELTY_NO_GO`**。

## 最终准入与导师决策

| 候选 | 新颖性边界 | 可验证假设 | 准入 |
|---|---|---|---|
| A | 三维连续位移不同于 RankUp 的排序符号，但最小无标签项严格化为批内中心化点一致性；监督位移来自已有标签。 | 已给出可证伪 TRAIN 对照，但没有独立新增学习信息或已证明的风险优势。 | `NOVELTY_NO_GO` |
| B | 三维输出非对角项是真实矩阵耦合，但损失与 CORAL 协方差匹配同构。 | 已给出可证伪 TRAIN 对照，但教师二阶矩不能校正目标偏差。 | `NOVELTY_NO_GO` |

**建议停止本轮算法创新搜索。** 先整理 P2 强监督、多种子与协议差别，M0 A0/A1 匹配对照、RankUp/SSR-RCUS/Mean Teacher/核谱/LACT 的现有负结果、以及 M1 TRAIN 探针的来源和失败边界；不要把不同优化器或选模规则的结果合并成方法胜负。需要导师确认论文贡献是否转为：严格同预算的半监督回归负结果与失败机制分析、可复现的 TRAIN 内因果诊断协议，或特定情绪 VAD 数据条件下的实证边界。若论文仍要求新的算法贡献，应先由导师明确可接受的理论或机制差异标准，再另行立项。本次没有修改模型、训练、读取 DEV/TEST 原始数据或启动后续实验。
