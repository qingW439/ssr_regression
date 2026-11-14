# M1 维度效用对真实目标收益的固定 TRAIN 内验证

**结论：NOT_SUPPORTED（限本次预锁定状态与批次）。** 现有 head-only 梯度余弦效用在四个固定批次中，未可靠预测完整 encoder+head、带已保存 Adam 状态的单步更新对留出 100 条 TRAIN 探针的 V/A/D 风险增量。36 个维度对中符号吻合 18 个；九格矩阵的合并 Spearman 为 0.119。固定行置换零对照的批次平均 Spearman 反而更高。这个结论不证明该机制在所有训练阶段或已拟合的不确定网络下必然失效，也不据结果开发新模型或改权重规则。

## 数据隔离与预锁定

独立工作树：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-m1-validity-v2`，分支 `m1-target-validity-v2`。原始仓库已有的 M0 未提交文件、历史 P3B checkpoint 和前次 M1 审计工作树均未改写。原 P3B 的 400/100 TRAIN ID 完整保留；从 400 个排序 ID 用固定 `numpy.default_rng(20261029).permutation` 拆为 320 拟合和 80 meta。拟合/meta/探针的排序 ID SHA256 分别为 `cf61c981bb1c719e622845eadb2420d586bd729c592441f63ed14a39dc1572d7`、`acbb12ef91c157721e7173e68eece4a4320f3bfead85c8998ed3c2e3d904dbc8`、`54d7fcfc5964d5a4e15bfa31d7c13ff2b0cff7428924ea826ec066ee2cdb18cb`。三者计数 320/80/100、两两交集为零，前两者并集等于原 P3B 400 集。固定有标注 TRAIN parquet SHA256 `c7c67afd9c62b71cc7dfd5a31e4958072805f157dc7bf92fa06d52f3ba9fb094`；7562 条无标签 TRAIN parquet SHA256 `2d85de9048c5f2de6f4b15220d81e2d77169fd265e4aa64eb336c2ddf2740bf0`，与三组有标注 ID 无交集。

CPU `selftest` 验证了分割、旧效用矩阵方向/正负、梯度 detach 路径；额外按 ID 过滤读取确认训练入口只返回 320 条拟合标签（范围内的归一化 V/A/D 值），不包含 80/100 标签。训练期没有读取 DEV/TEST，也没有读取 meta/probe 的金标签。80 条 meta 只在参考 checkpoint 固定后用于效用估计，100 条探针仅在四种更新定义及批次锁定后用于最终风险评价。

运行前生成的 [冻结计划](M1_TARGET_UTILITY_VALIDITY_V2_RUN_MANIFEST.json) 记录完整 320/80/100 ID、四个重复的监督 16 条/无标签 64 条/meta 16 条索引、数据与预训练权重哈希、环境版本、训练/更新参数和命令。索引由固定种子 41001–41003 的无放回排列决定，未根据结果筛选。预训练 `roberta-base/model.safetensors` SHA256 `5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81`。当前 `dimensional_utility.py` SHA256 `374747c5b0d2242a2ba3c4a16904de6555edd05c0f8402f62be7b6fe24258e66`。

## 源码、参考训练与单步更新

正式训练和效用模拟代码先提交为 `8e678f9eb0ca5551502fe79593755c29a1fa0e01`，执行前后 `target_utility_validity_v2.py` SHA256 均为 `c02e487b9a470ac1686213b981361e1b119b7780ea16208a2922942b4b842847`。绝对 MSE 的确定性读数程序另提交为 `64f3a5a8d24d3d5a99ce81439d8f2056867a2ce0`，其 SHA256 为 `a988b235bf3ca10acdec12c3be767593dec8974fce9ce186b9575c2d5eabc815`。第二程序只重放同一组预定单步分支；其全部增量收益与首次结果差值在 `1e-8` 容差内一致。两次提交均未修改模型结构、M0/HPL 或现有 M1 代码。

参考模型从**原始预训练 RoBERTa 权重**初始化，未使用历史 500 条模型或来源不完整的 P3B checkpoint。只用 320 条拟合标签训练一次固定的 320 步；监督损失为归一化 V/A/D 均值 MSE，batch 16，dropout 0.1，max length 128，encoder/head 分别用 Adam（均 `lr=5e-6, weight_decay=1e-5`），全模型梯度范数裁剪为 1。种子 0；每个 320 条数据 epoch 的顺序是 `torch.randperm(320, generator=seed(17000+epoch))`。无 meta/probe 提前停止或 checkpoint 选择。参考 checkpoint SHA256 `834ca1c0234c8f26bdc63e5a597015128b18388a51984aebd8ead2ab4c1f86a0`，保存 model state_dict、encoder/head Adam state_dict、Python/NumPy/Torch/CUDA RNG 状态及步数；197 个 encoder 参数状态和 4 个 head 参数状态的 Adam step 均为 320。因此局部模拟使用的是**训练后真实 Adam 动量状态**，不是空状态或 head-only SGD 替身。

每个固定重复批次都从同一 checkpoint、同一 Adam 状态及同一重复 RNG 状态恢复四次。四支依次计算相同监督前向与随机流、同文本 eval/dropout 弱视图及 train/dropout 强视图：`S=L_sup`；`S+k=L_sup+U_k/3`，`k∈{V,A,D}`，`U_k` 是现有 HPL 异方差加权伪标签损失的第 k 维。四支都在 encoder 与 head 上反传、裁剪并执行一次 Adam step，之后恢复初始状态，绝无持续训练。用于这一次验证的 `VADUncertainty` 在固定种子下新初始化并冻结，**没有**用 80/100 标签训练；这使实验检验的是现有无标签损失/效用估计在此监督参考状态的局部预测能力，不能外推为成熟 HPL 不确定网络的全部行为。

同批次的 head-only 效用用原 `virtual_utility_probe` 得到 `N_{k,j}=cos(∇_head U_k, ∇_head L^{80-meta}_j)`，`j,k∈{V,A,D}`。评价量是 `B_{k,j}=MSE_j(100探针, S更新后)-MSE_j(100探针, S+k更新后)`；正值才表示第 k 个无标签项相对纯监督一步改善第 j 维风险。原始差分 M、一阶项、余弦、实际增量和每格 100 条探针 bootstrap 区间均在 [结果 CSV](M1_TARGET_UTILITY_VALIDITY_V2_RESULTS.csv)。[绝对风险 CSV](M1_TARGET_UTILITY_VALIDITY_V2_RISKS.csv) 保存每个重复的四支三维 MSE。

## 结果

四个重复的纯监督分支平均探针 MSE 为 V `0.005313`、A `0.003526`、D `0.002950`。下表每格依次为**平均 head 余弦 / 平均实际增量收益**；收益单位 `10^-6`，正值为有益。行是无标签维，列是探针目标维。

| 无标签项 | V 目标 | A 目标 | D 目标 |
|---|---:|---:|---:|
| V | `-0.112 / -20.324` | `-0.007 / -2.150` | `+0.030 / -0.443` |
| A | `-0.000 / -5.964` | `+0.390 / -13.854` | `-0.010 / -0.205` |
| D | `-0.005 / -6.316` | `-0.006 / -1.788` | `+0.795 / -1.262` |

36 格中实际收益 33 负、3 正；head 余弦 19 正、17 负。符号一致 18/36 = 0.50。四批各自的 9 格 Spearman 为 `0.000, 0.117, 0.100, 0.567`，合并 36 格为 `0.119`；预锁定的无标签维行置换 `[A,D,V]` 零对照，四批分别为 `0.483, 0.350, 0.433, 0.283`。四批平均 Spearman：原估计 `0.196`，对照 `0.388`。四批重采样的 95% 区间：符号一致率 `[0.444,0.556]`；原估计平均 Spearman `[0.029,0.450]`；对照 `[0.312,0.458]`；二者差 `[-0.421,0.129]`。批次数仅 4，差的区间跨零，不能声称对照显著优于机制。

按每格 100 个探针样本的固定 500 次 bootstrap，36 格中 0 格有严格正收益区间、9 格有严格负收益区间，其余跨零。D 目标出现的 3 个小正收益只在第 3 个重复批次（编号 2），没有稳定跨批复现。V、A 目标的 24 格实际收益均为负，而同一效用矩阵仍多次给出正余弦。因此当前分数缺少可用的正收益判别证据；它主要是 head 局部方向信号，不能直接视为完整 Adam 更新的风险收益。

## 解释、边界与停止点

此验证消除了前次 INCONCLUSIVE 的 P3B 历史来源缺口：参考 checkpoint 由本次锁定源码、固定划分和可复核训练命令新建；无标签与 meta/probe 标签边界清楚。它也展示了为何不能用 head-only SGD 差分代替 encoder+head Adam：即便余弦在 A→A 或 D→D 为正，完整更新相对 S 的平均探针风险仍增加。

限制包括：单一监督参考 checkpoint、四个固定 batch、很小的单步风险差、冻结且未经过 HPL 双层训练的不确定网络。探针 bootstrap 反映这 100 条 TRAIN 样本上的区间，不涵盖模型初始化或训练种子的变化；四批区间也不能代表总体训练过程。**NOT_SUPPORTED** 指本次固定条件下不能据该分数判断实际正收益；不推出普遍无效，不自动追加训练、调参或 M1/M2 变体。

[HPL（NeurIPS 2025）](https://papers.neurips.cc/paper_files/paper/2025/file/30a129d6b8e4229d1ed6d90a65ee1a76-Paper-Conference.pdf) 已覆盖异方差伪标签权重与有标注外层双层优化；[Meta-Gradient SSL（AISTATS 2021）](https://proceedings.mlr.press/v130/xiao21a.html) 已覆盖有标注反馈的伪标签优化；[PCGrad（NeurIPS 2020）](https://papers.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html) 已覆盖冲突梯度处理。本次仅验证现有 M1 的 head 梯度方向能否预测完整优化器的 V/A/D 目标收益，不声称方法创新。没有访问 DEV/TEST，没有启动正式 160-step M1 训练。
