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

## 3. 源码恢复与身份链
2026-12-12 从 `/tmp/train_uvr_clean.py` 按原始字节保存至 `tools/data/train_uvr_clean.py`，SHA256 `691a9ad47e3cdae5c27d6a4a621544b01a69680c1867986e6d32fa3b5d6d6f7d`。文件时间、大小和恢复时间见 `manifests/emobank/UVR_SOURCE_RECOVERY.json`。旧 `tools/train_uvr_v2.py` 属 v2 协议，仍保留历史身份。

当前入口 `tools/data/train_uvr.py` 仅适配路径和参数，使用相同的 SimCSE 训练逻辑；它是新入口，不是当时执行命令的证据。`manifests/emobank/UVR_PROVENANCE.json` 核实了 6000 个 ID 顺序及文本哈希、基础模型和现有 UVR 权重 SHA256、manifest 与训练日志字段。历史记录缺少当时执行命令与源码 SHA256，因此结论为 `SOURCE_RECOVERED_PROVENANCE_PARTIAL`。未为核验身份重新训练 UVR。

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
依赖该初始化的七个正式模型（Supervised、Mean Teacher、RankUp、HPL、SSR-RCUS、H-S、HDT-M，以及变体）都可以用现有 UVR 复现训练与推理；但不能证明新入口能逐字节生成现有 UVR 权重。该身份链缺口已在 `LIMITATIONS_AND_GAPS.md` 与 `archive_gaps.csv` 中记录。
