# DVCP（Dual-View Corpus Pooling）Gate-0 结果：NO-GO（2026-11-06）

## 0. 结论

**DVCP 在冻结的 Gate 0 失败，未启动任何 GPU 训练。** 失败点是：

- **G0.2 视图 sanity**：IDF 视图与 mean 视图几乎相同，`cos(p_mean, p_idf) = 0.99711`
  （预注册上限 0.995）；400 条 fit 上的有效权重比 `0.98571`（预注册区间
  [0.55, 0.95]）。
- **G0.4 判别信号**：`dual_dvc` 的 400 条 OOF Macro-MAE 为 **0.201905**，比
  `mean` 的 **0.194333** 差 **+0.007572**（要求 ≤ +0.0010）；`dual_dvc` 与
  `dual_perm` 的差仅 **+1.55e-6**（要求 ≤ −0.0005），即频率置换没有任何影响。

按预注册，Gate 0 失败即停止：没有 ctrl/dvc/lbidf/perm 的 1600+96 训练，没有
matched-control pilot，没有 seeds 1/2，没有五折，没有重新调 IDF clip/温度/权重，
也没有读取 DEV/TEST。**不声称 M1 成立，也不把本结果解释为“IDF 对所有任务无效”。**

## 1. 候选与预注册

- 候选：DVCP（Dual-View Corpus Pooling），RESEARCH_0019。
- 预注册：`docs/M1_DVCP_PREREG_20261106.md`
  （sha256 `6f9a639d1b42e6946dd764c503f9b2e10540da0a508e4c4931ef601b0fd80f38`），
  在任何 Gate-0 统计/训练之前提交（commit `0165c83`）。
- 机制：把 attention-mask mean pooling 与一个只用 6,657 条无标签句子估计的
  token-IDF 加权 pooling 视图拼接，作为同一回归头的 1536 维输入。匹配对照
  `ctrl` 把第二视图替换为 mean 的副本；`lbidf` 用 400 条 fit 文本估计 IDF；
  `perm` 把 IDF 权重在已观测词表上随机置换。

## 2. 数据与隔离

- 有标签：`lb500_s0/train_lb.parquet` 500 条；fold0 400 fit / 100 holdout
  由冻结 manifest 决定。
- 无标签语料：`lb500_s{0,1,2}/train_ulb.parquet` 的 id 交集，6,657 条；
  ids sha256 `b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05`。
- IDF 构造只消费 `id`/`text`：`holdout_text_used_in_idf=false`、
  `dev_read=false`、`test_read=false`。
- Gate-0 ridge 探针只使用 400 条 fit 标签；100 条 holdout 标签未进入本阶段指标。
- 未写任何 478 MB checkpoint；`/root/autodl-tmp` 剩余空间约 0.98 GB。

### 2.1 协议偏差更正（不影响 Gate 0 判定）

`dvcp_idf.py` 复用了共享的 `load_fold()`；该 loader 读取 `train_lb.parquet`
时会加载完整列（含 VAD 列），尽管 IDF 只把 `id`/`text` 传给 `build_weights()`，
且 Gate-0 只把 400 条 fit 的 `V_norm/A_norm/D_norm` 用于 ridge 探针。因此
`idf_stats.json` 里的 `labels_read=false` 应读作“**IDF 没有使用任何 VAD 值**”，
不是“文件从未加载 VAD 列”。没有任何 holdout 标签值进入 Gate-0 指标路径；
IDF 权重与 Gate-0 数值不受影响。该偏差在结果文档中披露，不追溯修改冻结预注册。

## 3. Gate 0 结果（400 条 fit 上的固定 5-fold OOF ridge）

固定 `KFold(shuffle=True, random_state=20261109)`，每折只在训练部分 fit
`StandardScaler`，`RidgeCV(alphas=10^-2..10^3)`；指标按 ×4 原始尺度。

| 特征集 | Macro-MAE | Macro-CCC | Macro-R² | SD-ratio |
|---|---:|---:|---:|---:|
| `mean` (768) | **0.194333** | 0.252400 | 0.105593 | 0.449411 |
| `dual_dvc` (1536) | 0.201905 | **0.258551** | 0.045625 | 0.542999 |
| `dual_lbidf` (1536) | 0.201863 | 0.258614 | 0.045771 | 0.542894 |
| `dual_perm` (1536) | 0.201904 | 0.258228 | 0.045454 | 0.542705 |
| `idf_only` (768) | 0.194421 | 0.252045 | 0.104987 | 0.449650 |

配对 bootstrap（400 条 OOF，B=10000）：

| 对比 | ΔMAE [95% CI] | ΔCCC [95% CI] |
|---|---:|---:|
| `dual_dvc − mean` | **+0.007572** [+0.005598, +0.009616] | +0.006150 [−0.003344, +0.014622] |
| `dual_dvc − dual_perm` | **+0.0000016** [−0.0003206, +0.0003167] | +0.000322 [−0.001572, +0.002230] |
| `dual_dvc − dual_lbidf` | +0.0000424 [−0.0000510, +0.0001353] | −0.0000637 [−0.0005410, +0.0003943] |
| `dual_perm − mean` | +0.007570 [+0.005570, +0.009603] | +0.005828 [−0.003624, +0.014416] |
| `dual_lbidf − mean` | +0.007529 [+0.005544, +0.009564] | +0.006214 [−0.003248, +0.014642] |

Gate 0 checks：

| 检查 | 结果 | 关键量 |
|---|---|---|
| G0.1 语料完整性 | PASS | 6657；ids sha256 匹配；fit 400 / holdout 100 |
| G0.2 视图 sanity | **FAIL** | `cos=0.99711 > 0.995`；`ratio=0.98571 > 0.95` |
| G0.3 标签隔离 | PASS | 只读 text；只用 400 fit 标签做探针 |
| G0.4 判别信号 | **FAIL** | `dvc−mean ΔMAE=+0.00757 > +0.0010`；`dvc−perm ΔMAE=+1.6e-6 > −0.0005` |
| G0.5 语料规模必要性 | PASS（trivially） | `dvc ≈ lbidf`（ΔMAE 4.2e-5），说明 6,657 条语料没有带来超过 400 条文本的频率信息 |

## 4. 失败机制

1. **IDF 权重过度饱和。** 词表 16,112 个已观测 token 中大多数 `df=1`，未截断的
   `idf` 约为 `ln(6658/2)+1 = 9.1`；按 occurrence mean 归一化后，绝大多数实词
   落在 clip 上限附近。最终权重分布为 q05 **1.274**、q50 **1.617**、q95 **1.692**，
   只有极高频功能词被压到 0.26 左右。加权 mean 与普通 mean 的句级 cosine 达到
   **0.9971**，即第二视图几乎是第一视图的副本。
2. **有效 token 数几乎没有下降。** 400 条 fit 上 `sum(w)/n_tokens = 0.9857`，
   远未达到预注册的 [0.55,0.95] 区间；功能词在 BPE token 中的占比不足以把
   有效权重拉低。
3. **拼接视图只增加方差，不增加语义信号。** 1536 维 dual 视图的 RidgeCV 在
   每折都选择最大 `alpha=1000`，仍比 768 维 mean 的 OOF MAE 差 0.00757；
   `idf_only` 与 `mean` 几乎相同（0.194421 vs 0.194333）。这符合“第二块
   特征被强收缩、只贡献噪声”的解释。
4. **频率置换没有任何影响。** `dual_dvc − dual_perm` 的 ΔMAE 为 1.55e-6，
   CI 跨 0；ΔCCC 为 3.2e-4，CI 跨 0。说明 ridge 探针没有利用 IDF 的语义
   频率结构，只利用了“多一块 768 维特征”这一事实。
5. **CCC 的点估计 +0.006 不构成候选。** 它伴随 +0.0076 的 MAE 退化和 R²
   0.106→0.046；按准入 §4 的“单一指标改善即 NO-GO”以及本候选 P1/P2 的
   双目标要求，不能据此晋级。

## 5. 判定

`DVCP = NO-GO`，Gate 0 关闭，未进入 pilot。

- 未训练 `ctrl`/`dvc`/`lbidf`/`perm` 的 1600+96 模型；因此本结果**不是**一个
  训练后的 matched-control 比较，也不能用来声称“无标签数据无增益”。
- 预注册的 matched pure-supervision Control 设计仍然保留在文档中，但按
  Gate-0 停止规则没有执行；历史 ctrl 参照（SimCSE seed0/fold0 1600+96，
  Raw Macro-MAE 0.151035）未被改写或覆盖。
- 没有 seeds 1/2、五折、DEV/TEST 或任何调参。

## 6. 产物（远端绝对路径）

- 预注册：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-dvcp/docs/M1_DVCP_PREREG_20261106.md`
- 结果：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-dvcp/docs/M1_DVCP_RESULT_20261106.md`
- IDF：`.../outputs/dvcp/idf/idf.npz`、`.../idf/idf_stats.json`、`.../idf/run_config.json`
- Gate 0：`.../outputs/dvcp/gate0/gate0.json`、`.../gate0/gate0_features.npz`
- 日志：`.../outputs/dvcp/logs/idf.log`、`.../logs/gate0.log`
- 汇总：`.../outputs/dvcp/dvcp_summary.json`
- 历史：`/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`

## 7. 下一步

不要在这个冻结记录下重跑 DVCP 并调 IDF clip、温度、权重或 pooling 方式；Gate 0
已经表明该 view 与 mean 近乎共线。若未来复用“语料频率”这一信息源，必须另写
预注册，并且先证明一个**与 mean 有实质差异**的视图（例如有效 token 比明显低于
0.95、cosine 明显低于 0.995），再进入优化器实验；否则只是在 768 维特征上再加
一块高收缩的噪声。

更一般地，本轮再次确认：对 400 条标签的 VAD 回归，**在 readout 输入上增加一个
与 mean 高度相关的无标签视图**不足以形成 MAE/CCC 双目标增益。下一候选应改变
无标签信息源或训练信号本身，而不是继续在 readout 表征上叠加弱视图。

## 8. 自动化状态

Supervisor 仍持有 `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`；本轮
Gate 0 的 encoder 前向直接运行，Worker 未重复获取该锁。`dsh headless` 的凭据
状态未在本轮改变；不声称跨会话自动循环已恢复。未读取 DEV/TEST。
