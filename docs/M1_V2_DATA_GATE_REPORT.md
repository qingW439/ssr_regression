# M1_V2_DATA_GATE — CPU 验收与训练入口联调报告

日期：2026-12-01
基线：`690de01`
范围：CPU 数据闸门、入口修复、缓存绑定；**未启动 GPU 训练**（主机 GPU 设备消失，见 §4）。

## 1. 已修复的 P0 代码问题

### 1.1 统一初始化入口

新增 `src/hdtm/initialization.py`：

| kind | 路径 | v2 |
| --- | --- | --- |
| `raw` | `pretrained/roberta-base` | 允许，权重 SHA `5bde1d28…` |
| `uvr_v2` | `pretrained/roberta-base-uvr-v2` + `INIT_MANIFEST.json` | 允许；缺失/哈希/协议不符时拒绝启动 |
| `uvr_legacy` | `pretrained/roberta-base-simcse` | **v2 禁止**，仅 v1 |

- `train_teacher_hist.py`、`train_hdt.py`、`train_hist.py`、`pretrain_vad_repr.py`、RankUp 入口全部改为 `--init` 解析，不再硬编码旧 UVR。
- 旧 UVR 目录未被覆盖。

### 1.2 缓存命名空间

`m1_v2_final/lb{budget}/init-{kind}/target-{target}/{teachers,fused,pretrain,students}`。

- `ProtocolV2.namespace` 修正为项目根目录（此前会落到 `data/m1_v2_final`）。
- 教师、融合、P-CE、学生路径均含 budget/init/target；45 个单元、180 个教师划分的路径集合全部唯一。
- 旧队列显式固定 `--protocol v1`，不会在无提示下使用 v2 数据。
- v2 输出守卫改为真实路径归属判断（`Path.resolve()` 必须位于 `m1_v2_final` 下）。

### 1.3 缓存来源绑定

新增 `src/hdtm/artifact_meta.py`，教师/融合/P-CE/学生 metadata 记录：

`protocol_version, dataset_sha256, budget, seed, fold, init_kind, init_sha256, target, label_ids_sha256, uids_sha256, utexts_sha256, config_sha256, git_commit`；
教师额外记录 `teacher`；融合额外记录 4 个教师文件 SHA 并重算 `u_value`；P-CE 额外记录 fused SHA、步数；学生额外记录 fused/P-CE SHA。

- 融合时逐个验证四个教师的 budget/seed/fold/target/init、标签哈希、无标签哈希。
- 文件/SHA 不符、缓存损坏、元数据缺失时 `lb250_status.py` 拒绝；加载链不一致时训练入口 `SystemExit`。

### 1.4 数据入口与冻结保护

- 新增 `train_only.csv`（8062 行，SHA `126a16ac…`）；构建/审计优先读取它，不再反复解析含 TEST 的完整 CSV。
- 文本规范化统一为 `dataset_protocol_v2.normalize_text`（NFKC + 零宽移除 + 空白折叠 + casefold）。
- v2 构建脚本拒绝覆盖已冻结目录；重建测试只允许 `EMOBANK_V2_OUT=/tmp/...`。
- 审计输出统一写入 `data/emobank_protocol_v2/audit/`。
- 旧数据资产快照 `audit/OLD_ASSETS_HASHES.json`；验收测试逐文件比对 SHA，不再用 mtime。

### 1.5 验收程序加强

`verify_protocol_v2.py` 现在：

1. 实际读取官方源文件 SHA 并核对 git HEAD，而非只看 manifest；
2. 使用统一 NFKC 规范化；
3. 隐藏标签做真实数据访问测试（标签 ID ⊆ 候选池；训练路径不含 private）；
4. 旧资产用冻结 SHA 比对；
5. 输出目录用真实路径判断；
6. 训练入口检查实际解析的路径与数据加载，而非仅源码字符串。

## 2. CPU 数据闸门结果

`DATA_GATE_REPORT.json`：

| 标志 | 结果 |
| --- | --- |
| DATA_PROTOCOL_VALID | true |
| INITIALIZATION_VALID | true |
| CACHE_BINDING_VALID | true |
| TRAINING_ENTRY_VALID | true |
| GPU_AVAILABLE | **false** |
| UVR_V2_READY | **false** |

证据：
- 45 个外层单元、180 个教师划分全部加载；
- 6000 无标签池跨 9 个预算×seed 组合逐条一致；
- 路径唯一性：teacher 180、fused 45、P-CE 45、student 180；
- raw 初始化权重 SHA `5bde1d28…`；uvr_v2 缺失时训练入口拒绝；
- uvr_legacy 在 v2 下拒绝；
- 篡改 budget / 无标签哈希的 metadata 被拒绝；
- 不完整教师缓存被 `lb250_status` 判定失败。

`verify_protocol_v2.py`：15 项中 14 项 PASS；UVR 项仍按设计 FAIL（旧 UVR 语料不合法，且新 UVR 尚未训练）。

## 3. 旧数据泄漏统计口径修正

| 池 | 250 | 500 | 1000 |
| --- | --- | --- | --- |
| 原始无标签候选（7812/7562/7062） | 13/15 | 14/15 | 15/15 |
| 实际使用池（6657 / 6657 / 5394） | **12/15** | **14/15** | **14/15** |

因此报告中“13/14/15”指的是原始候选池；实际实验池的泄漏折数为 **12/14/14**。
旧结果仍保留为 legacy v1，不进入 v2 主表。

跨 seed 的标签集合交集很小是正常的；同一 seed 下所有模型使用同一划分，跨 seed 重复实验仍是合理的，不再表述为“跨 seed 不可比较”。

## 4. GPU 阻塞（本轮无法执行的部分）

当前主机容器已无 GPU 设备：

```
/dev/nvidia0: No such file or directory
nvidia-smi: Permission denied (file is 0 bytes)
torch.cuda.is_available() == False
```

因此以下任务**未执行、无结果**：

- 新 UVR-v2 训练（6000 池，SimCSE 1 epoch）；
- 500 标签 smoke test；
- H-S-Raw / H-S-UVR / HDT-M-Raw / HDT-M-UVR / P-CE 三单元匹配实验。

已准备好、可直接在 GPU 恢复后运行的脚本：

```bash
# 1) 新 UVR-v2（严格全局锁，仅 6000 池）
python tools/train_uvr_v2.py

# 2) 入口 smoke（短步数，独立 _smoke 命名空间）
bash tools/run_v2_smoke.sh

# 3) 500 标签匹配开发
bash tools/run_v2_500_matched.sh
```

在 GPU 恢复前，不启动任何正式实验队列。

## 5. 下一步（GPU 恢复后）

1. 运行 `train_uvr_v2.py`，核对 `INIT_MANIFEST.json` 与 6000 池隔离；
2. 将 `UVR_AUDIT.json` 更新为 uvr_v2 合法，重跑 `verify_protocol_v2.py` 使第 11 项 PASS；
3. 运行 smoke，确认 8 个入口真实生效的 init/数据/缓存/输出；
4. 运行 500 匹配实验，先回答 UVR 自身收益，再决定是否进入 250/1000 正式队列。
