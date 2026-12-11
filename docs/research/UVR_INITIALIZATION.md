<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# UVR 初始化

## 1. 实际权重与身份
正式初始化目录：`01_EmoBank/pretrained/roberta-base-uvr-clean/`。
- 基模型：RoBERTa-base；
- 权重文件：`model.safetensors`；
- 实际 SHA256：`a4c4cca789ed8f960e610aa7b75c98cc7517fd335e1dac56945ecc7aae80306c`（64 位）；
- 该值与 `INIT_MANIFEST.json`、`manifests/emobank/UVR_INIT_MANIFEST.json` 以及队列脚本中的 frozen hash 一致。
- 构建记录 commit：`3f9355bc246e053481f49c1f6ec4f723d2363e08`。

## 2. 训练数据与目标
- 只使用固定 6000 条无标签文本（`unlabeled_ids.npy` / `unlabeled_pool.parquet`）；
- 无监督 SimCSE NT-Xent；
- 1 epoch，batch 64，lr 3e-5，温度 0.05，max_len 128，AdamW weight decay 0.01，grad clip 1.0；
- 94 次 optimizer updates，seed 20261105；
- 未使用标签、DEV 或 TEST；
- `INIT_MANIFEST.json` 记录 `access_ids_sha256`、`access_text_sha256`、`access_trace_sha256` 和 mean loss。

## 3. 源码与协议差异
仓库中能找到的 UVR 训练源码只有 `tools/train_uvr_v2.py`（已逐字归档为 `docs/history/train_uvr_v2_3f9355.py`）。它是 **v2 协议**：硬编码 `/root/.../data/emobank_protocol_v2`、输出 `roberta-base-uvr-v2`、manifest protocol=`v2`，并依赖旧路径的 `dataset_protocol_v2.py` / `initialization.py`。它不是 clean_v1 的可执行重建脚本。

本轮检索了 git 历史、归档脚本、`05_History` 和训练日志，**没有找到 clean_v1 的 UVR 构建入口**。因此：
- 现有 clean UVR 权重及 SHA256 可验证、可直接复用；
- 从原始 RoBERTa 重新构建“完全相同的 clean UVR”的复现链存在缺口；
- 不编造训练入口，也不重新训练 UVR。

## 4. 复现命令（只验证与加载，不重训）
```bash
export PROJECT=/root/autodl-tmp/rankup_project
U="$PROJECT/01_EmoBank/pretrained/roberta-base-uvr-clean"
sha256sum "$U/model.safetensors"
python - <<'PY'
import json, os
p='/root/autodl-tmp/rankup_project/01_EmoBank/pretrained/roberta-base-uvr-clean/INIT_MANIFEST.json'
d=json.load(open(p)); print(d['protocol'], d['weight_sha256'], d['git_commit'])
PY
```
学生/基线通过 `src/wq_paths.py` 的 `PRETRAINED_ROOT` 或 `SSR_ASSETS/pretrained` 加载该目录；AAN pairwise 不使用 UVR。

## 5. 影响
依赖该初始化的七个正式模型（Supervised、Mean Teacher、RankUp、HPL、SSR-RCUS、H-S、HDT-M，以及变体）都可以用现有 UVR 复现训练与推理；但“从零重建 UVR”不可复现。该缺口已在 `LIMITATIONS_AND_GAPS.md` 与 `archive_gaps.csv` 中记录。
