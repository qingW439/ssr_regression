<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# EmoBank 复现操作

## 0. 环境（实测）
- Python 3.10.22；PyTorch 2.4.1+cu121；Transformers 4.46.3；pandas 2.3.3；numpy 1.26.4；CUDA 12.1。
- 解释器：`/root/autodl-tmp/rankup_project/04_Shared/environments/envs/rankup/bin/python`。
- 依赖：`requirements.txt`（上游）与 `env/requirements-rankup.txt`（冻结版本）。本轮不重装/升级。
```bash
export PROJECT=/root/autodl-tmp/rankup_project
export REPRO="$PROJECT/06_Management/repro_runs/20261212"
export REPRO_OUT="$REPRO/out"
mkdir -p "$REPRO/01_EmoBank/matched" "$REPRO_OUT" "$REPRO_OUT/teachers" "$REPRO_OUT/fused" "$REPRO_OUT/students" "$REPRO_OUT/point_teachers" "$REPRO_OUT/pretrain"
ln -sfn "$PROJECT/01_EmoBank/data" "$REPRO/01_EmoBank/data"
ln -sfn "$PROJECT/01_EmoBank/pretrained" "$REPRO/01_EmoBank/pretrained"
ln -sfn "$PROJECT/01_EmoBank/m1_clean_final" "$REPRO/01_EmoBank/m1_clean_final"
export SSR_ASSETS="$REPRO/01_EmoBank"
export WQ_PROJECT_ROOT="$REPRO"
export WQ_DATASET=emobank
export PY="$PROJECT/04_Shared/environments/envs/rankup/bin/python"
cd "$PROJECT/04_Shared/repositories/wq_m1"
"$PY" -V && "$PY" -m pip check
```

## 1. 数据准备与读取
数据已冻结，不需要重新生成。读取协议：
```bash
$PY - <<'PY'
import sys; sys.path[:0]=['src','src/hdtm']
from budget_protocol import BudgetProtocol
for b in (250,500,1000):
    print(BudgetProtocol(b,0,0).validate())
PY
```
冻结身份：`data/emobank_protocol_v2_clean/PROTOCOL.json`（clean_v1_20261202）、`HASHES.json`、`DATASET_MANIFEST.json`；TEST 标签未读。

## 2. UVR 初始化
```bash
sha256sum "$SSR_ASSETS/pretrained/roberta-base-uvr-clean/model.safetensors"
# 期望 a4c4cca789ed8f960e610aa7b75c98cc7517fd335e1dac56945ecc7aae80306c
```
clean UVR 原始源码已恢复，身份链状态为 `SOURCE_RECOVERED_PROVENANCE_PARTIAL`；当前入口 `tools/data/train_uvr.py` 仅通过 CPU 参数及路径检查，未运行训练。见 `UVR_INITIALIZATION.md`。

## 3. 点教师
```bash
for j in 0 1 2 3; do
  $PY tools/train_point_teacher.py --budget 500 --seed 0 --fold 0 --j $j \
    --out "$REPRO_OUT/point_teachers/lb500/B_s0_f0_j$j.npz"
done
```

## 4. 四分布教师
```bash
for j in 0 1 2 3; do
  $PY src/hdtm/train_teacher_hist.py --budget 500 --seed 0 --fold 0 --j $j --target gauss \
    --out "$REPRO_OUT/teachers/B_s0_f0_j$j.npz"
done
```

## 5. 融合
```bash
$PY src/hdtm/make_fused_fold.py --budget 500 --seed 0 --fold 0 \
  --teacher-dir "$REPRO_OUT/teachers" \
  --out "$REPRO_OUT/fused/B_s0_f0.npz"
```

## 6. 八模型训练
```bash
# Supervised-MLP
$PY src/baselines/train_m1_clean.py --arm off --budget 500 --seed 0 --fold 0 --save-base 0 \
  --targets /dev/null --out-dir "$REPRO/01_EmoBank/matched/formal/lb500/supervised_mlp/supervised_mlp_b500_s0_f0"
# AAN（pairwise word2vec，正式实现）
EXT_OUT_ROOT="$REPRO_OUT/external" $PY src/external/aan_pairwise.py \
  --budget 500 --seed 0 --fold 0 --epochs 10 --batch-size 64
# Mean Teacher
$PY src/matched/train_mean_teacher.py --budget 500 --seed 0 --fold 0 --save-base 0
# RankUp+RDA-UVR
$PY src/matched/train_rankuprda_uvr.py --budget 500 --seed 0 --fold 0 --save-base 0
# HPL-UVR（输出目录必须显式给出）
$PY src/baselines/train_hpl.py --budget 1000 --seed 0 --fold 0 \
  --out-dir "$REPRO_OUT/students/hpl_s0_f0"
# SSR-RCUS-UVR
$PY src/matched/train_rcus_uvr.py --budget 500 --seed 0 --fold 0 --save-base 0
# H-S
$PY src/baselines/train_hist.py --arm hs --budget 500 --seed 0 --fold 0 \
  --out-dir "$REPRO_OUT/students/hs_s0_f0"
# HDT-M
$PY src/hdtm/train_hdt.py --arm hdtm --budget 500 --seed 0 --fold 0 \
  --fused "$REPRO_OUT/fused/B_s0_f0.npz" \
  --out-dir "$REPRO_OUT/students/hdtm_s0_f0"
```

## 7. 机制变体
```bash
$PY src/baselines/train_hist.py --arm hu --budget 500 --seed 0 --fold 0 \
  --targets "$SSR_ASSETS/m1_clean_final/targets/point/B_s0_f0.npz" \
  --out-dir "$REPRO_OUT/students/hu_s0_f0"
$PY src/baselines/train_m1_clean.py --arm raw --budget 500 --seed 0 --fold 0 \
  --targets "$SSR_ASSETS/m1_clean_final/targets/hist/B_s0_f0.npz" \
  --out-dir "$REPRO_OUT/students/ths_s0_f0"
$PY src/hdtm/train_hdt.py --arm hdtd --budget 500 --seed 0 --fold 0 \
  --fused "$REPRO_OUT/fused/B_s0_f0.npz" \
  --out-dir "$REPRO_OUT/students/hdtd_s0_f0"
# P-CE：先 P-CE 预训练，再 HDT-M + encoder-init
$PY src/hdtm/pretrain_vad_repr.py --mode pce --budget 500 --seed 0 --fold 0 \
  --fused "$REPRO_OUT/fused/B_s0_f0.npz" \
  --out "$REPRO_OUT/pretrain/pce_s0_f0.pth"
```

## 8. 推理与权重加载
- 直方图模型（H-S/H-U/HDT-M/HDT-D/P-CE）：`HistVAD` + `decode_corrected`；加载 `readout.pth` 的 `model`。
- 回归模型（Supervised/MeanTeacher/RankUp/RCUS）：对应类 + `predict_texts`/`predict_arc`；MT 可加载 `teacher.pth` 作为 Base。
- HPL：`HPLModel` + `readout.pth`；250/500 本机权重缺失，不能直接推理。
- AAN：`PairAAN` + 三个 `pair_*.pt`，按 pair 聚合规则输出。
```bash
$PY - <<'PY'
import sys, torch
sys.path[:0]=['src','src/hdtm']
from train_hdt import HistVAD
from hist_loss import decode_corrected
m=HistVAD(); sd=torch.load('.../readout.pth', map_location='cpu', weights_only=False)
m.load_state_dict(sd['model']); m.eval()
print('loaded', sum(p.numel() for p in m.parameters()))
PY
```

## 9. OOF 评价与汇总
```bash
# 只读复现核对；在 staging 环境中写 staging/matched/reports
$PY tools/compare_results.py
# tools/archive_emobank.py 是正式归档写入器，会重写仓库 reports/emobank；
# 复现流程不要运行它。
```
正式资产在服务器 `01_EmoBank/results` 与仓库 `reports/emobank`；运行前先 `git status`，运行后核对 diff，不要把临时输出写进正式单元目录。

## 10. 汇总入口
- 主表：`reports/emobank/main_comparison.csv`（24 行）、`historical_main_24.csv`、`historical_main_27.csv`
- 分维度：`dimension_results.csv`；seed：`seed_results.csv`；fold：`fold_results.csv`
- 机制/扩展：`ablation_results.csv` / `extension_results.csv`
- Readout：`readout_comparison.csv` + `historical_readout_250.csv`
- 成本：`training_cost.csv` / `training_cost_shared.csv`
- 缺口：`archive_gaps.csv`

## 11. 当前无法完整复现的环节
1. 两个误删单元已于 2026-12-11 以 RECOVERED_BY_RETRAINING 恢复；单折指标与历史 3-seed 汇总不可直接比较，汇总差 0.0；
2. HPL 250/500 的 30 个本机权重缺失（OOF/result 在）；
3. 分布教师逐折 checkpoint 未定位（180 预测 + 45 融合在）；
4. 250 点教师权重缺口；
5. clean UVR 从零重建入口缺失；
6. 4090D 上 60 个 250 消融/扩展权重不在本机。

## 12. 隔离要求
示例训练/推理输出一律写到 `$REPRO_OUT`；`$REPRO/01_EmoBank/data`、`pretrained`、`m1_clean_final` 只作为只读符号链接。不要写 `01_EmoBank/experiments`、`01_EmoBank/matched`、`01_EmoBank/m1_clean_final` 下的正式目录。`tools/archive_emobank.py` 会重写正式 `reports/emobank`，复现时不要运行。
