# HDT-M 冻结实现

源码：`src/hdtm/train_hdt.py`、`src/hdtm/hist_loss.py`、`src/hdtm/make_fused_fold.py`、`src/hdtm/train_teacher_hist.py` 和 `src/hdtm/budget_protocol.py`。

文本用 `roberta-base-uvr-clean` 初始化的编码器，按 attention mask 均值池化，经过 dropout、线性层、GELU、线性层，得到每维 20 个直方图 logits。标签 y∈[0,1] 转为标准差 1/20 的高斯 bin mass，边界用 -y 与 2-y 反射并归一化。监督损失是目标分布与 log-softmax 的交叉熵：L_s=−mean Σ_k t_k(y) log p_k。

四个分布教师逐预算、seed、fold 对固定 6000 无标签 ID 生成 `u_probs` 和 `u_pred`。融合先对四份 `u_probs` 求平均、归一化，再用 bin 中心期望及由构造本身产生的逆 LUT 修正解码，得到连续 `u_value`；同时保存四位教师 `u_pred` 的数值均值供诊断。融合前逐个核对 ID 顺序、形状、有限性及概率归一化。

HDT-M 对融合的连续 `u_value` 再构造高斯分布，以该分布作为无标签目标；HDT-D 直接用融合概率分布。总损失 `L=L_s+0.25 L_u`。两者使用相同编码器、头、有标签损失、3200 主训练步和 96 步 Readout。Base 与 Readout 输出在逐单元 `result.json` 和 OOF 中；推理用 `decode_corrected`。以上是冻结代码的实现定义，效果证据在 `EXPERIMENT_RESULTS.md`。
