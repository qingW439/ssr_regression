# M1 AMTM Gate 0 结果：NO-GO（2026-11-06）

## 0. 结论

**AMTM（Affect-Masked Token Modeling）在冻结的 Gate 0 判定为 NO-GO，未启动 pilot。**

- G0.1 覆盖率、G0.2 操纵有效性通过；
- **G0.3 可学习性失败**：在 500 条覆盖句子的 1632 个掩码 token 上，`base.pth` + roberta-base
  LM head 的 masked-token **top-1 = 0.000、top-5 = 0.000**；
- **G0.4 梯度预算失败**：λ=1 时辅助 CE 梯度是监督 L1 梯度的 **68.51 倍**，远超冻结的 `[0.01,10]` 区间。

按预注册的硬停止规则：不训练 ctrl/amtm/rand 三臂，不跑 seeds 1/2，不跑五折，不扫描
λ / 掩码上限 / 词表阈值 / lr；不修改 Gate 0 阈值后重试。

## 1. 实际执行

```text
工作树: /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-amtm
分支:   m1/amtm（从 8cd2a34 新建）
命令:   python scripts/vad_research/amtm_gate0.py --out-dir outputs/amtm/gate0 --device cuda
退出码: 0（Gate 0 脚本正常完成；候选判定 NO_GO）
```

Gate 0 只做前向/梯度审计，没有 optimizer step，没有写 checkpoint，没有读取 DEV/TEST。

## 2. Gate 0 指标

| 项 | 实测 | 冻结判据 | 结果 |
|---|---:|---|---|
| 覆盖句子比例 | 6090 / 6657 = **0.9148** | ≥ 0.50 | PASS |
| 覆盖句子平均掩码数 | **3.2417** | ≥ 1.0 | PASS |
| 选中 token 平均 `max_d |score-0.5|` | **0.2976** | ≥ 0.20 | PASS |
| 随机位置平均 `max_d |score-0.5|` | **0.0169** | ≤ 0.12 | PASS |
| 选中词型数 | **4233** | ≥ 200 | PASS |
| masked-token top-1（base.pth） | **0.0000** | 报告 | — |
| masked-token top-5（base.pth） | **0.0000** | ∈ [0.05, 0.95] | **FAIL** |
| λ=1 辅助/监督梯度比 | **68.5066** | ∈ [0.01, 10] | **FAIL** |
| 辅助损失（λ=1） | 13.568 | 报告 | — |
| 校准后 λ（5% 目标） | 0.00072986 | 报告 | 未使用 |

Gate 0 的 `gate0.json`、`run_config.json`、`single_token_affect_vocab.tsv` 与日志均保留在
`outputs/amtm/gate0/` 与 `outputs/amtm/logs/`。

## 3. 为什么 top-5 = 0：只读诊断

为排除“标签错位/掩码实现错误”，另跑了只读诊断 `amtm_lmh_diag.py`：同一批 32 句、119 个
masked token，同一个 roberta-base LM head，只替换 encoder。

| encoder | top-1 | top-5 | CE loss |
|---|---:|---:|---:|
| raw roberta-base | 43/119 = 0.361 | 69/119 = **0.580** | 3.281 |
| roberta-base-simcse | 8/119 = 0.067 | 18/119 = **0.151** | 7.761 |
| base.pth（1600 步监督 UVR 基座） | 0/119 = 0.000 | 0/119 = **0.000** | 13.422 |

`base.pth` 的 top-5 列表在**每一个 masked 位置几乎完全相同**（例如 338/3145/1452/4001/…），
说明 1600 步监督微调后编码器在 mask 位置的表示已高度塌缩，roberta-base 的 LM head 无法从中
恢复 token 身份。这不是掩码偏移或 label 错位；raw 与 SimCSE 在同一实现下分别达到 0.580 与
0.151，证明评估代码本身可用。

因此 AMTM 的失败机制是**基座选择错误**：把 token 级 MLM 目标加在一个已经为句子级回归塌缩的
监督基座上，辅助目标既不可学习，梯度又比监督项大 68.5 倍。继续训练只会破坏回归。

## 4. 词表有效性问题（结果前未预见，如实记录）

冻结规则只要求 NRC-VAD 的 `max_d |score-0.5| ≥ 0.20`，没有排除功能词。实际选中频率最高的词
包括 `be`、`have`、`will`、`one`、`good`、`first`、`like` 等；前几位大量是高频功能词，而不是
内容情感词。覆盖率与“选中 vs 随机”的分数差因此通过，但“情感词掩码”的语义有效性被高估。
这是本候选的设计弱点，不是 Gate 0 阈值问题；不在看到结果后修改词表重跑。

## 5. 判定与下一步

`AMTM_BASE_SUPERVISED = NO-GO`。本轮不把 AMTM 推广为“情感词掩码对所有基座无效”，只判定
**在 `base.pth` 上、按当前词表与 96 步联合训练预算不成立**。

若未来重启该方向，必须作为**新的预注册候选**，至少同时改变两点：

1. 在**标签无关的 SimCSE 编码器**上、在 1600 步监督拟合之前做 AMTM 预训练/联合训练；
2. 词表排除高频功能词（例如用内容词/停用词过滤），并用独立的“情感词 vs 随机内容词”对照
   重新做 Gate 0。

不得把本结果解释为“AMTM 已被证伪”；它只关闭了“在已监督塌缩的 base.pth 上直接加 token 级
掩码目标”这一具体形态。

## 6. 协议与资产

- 未读取 `dev_gold.parquet` / `test_gold.parquet`；100 条折外标签未参与 Gate 0。
- 无标签语料为 lb500_s0/s1/s2 `train_ulb` 交集 **6657** 条，折外 id 重叠 **0**。
- 未覆盖任何历史模型、基线、预测或 checkpoint；本 worktree 独立。
- GPU 命令直接运行，未重复获取 Supervisor 已持有的
  `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`。

| 资产 | 路径 / SHA256 |
|---|---|
| 预注册 | `docs/M1_AMTM_PREREG_20261106.md`，`493a3211c651af0c49122e22ad43433b1cb57d75357459f2f29785c87f61fb98` |
| Gate 0 脚本 | `scripts/vad_research/amtm_gate0.py`，`2311020073b7f410f3b0cb18544ac6aacb7c12f254e2c76d9c4fbf740f86bd68` |
| Gate 0 结果 | `outputs/amtm/gate0/gate0.json`，`697428d435e650b22f27ef42d88e47f9764cae27f4e3ccee4d12145193f48547` |
| Gate 0 配置 | `outputs/amtm/gate0/run_config.json`，`c90e5b154d1e5095fcadc6946315ecf7ffea6ed9ae464aaed727c2e22cc33234` |
| 只读诊断 | `outputs/amtm/gate0/lmh_diag.json`，`5e993d1aee32b499254775068dfaf6a37c11939636eba2c957084e6df93ea825`；日志 `outputs/amtm/logs/amtm_lmh_diag.log` |
| 基座 | `outputs/simcse_e0/seed0_fold0/base.pth`，`43db126e1887f1505c42a9637ca5ed002e9591a8ac9e12b0675ae6f0e53eb3b0` |
| 语料 SHA | `b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05` |
| 远端总账 | `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl` |
| 总账 run_id | `R20261106-RESEARCH0013-AMTM-GATE0` |
| 总账追加后行数 | **23** |
| 总账追加后 SHA256 | `f030012e3b1bfa2cfeaf8253d216d6e95dc471bc036c935bf5c6bbd4b4004fd9` |
| 追加脚本 | `scripts/vad_research/append_history_amtm.py`，`4498c15dc9f318f0d4d1125da18c9eaf11858110d886df8ac9cf57b4bec3b98f` |

## 7. 状态

`AMTM_GATE0 = NO_GO`；`M1 = NOT_COMPLETED`。
