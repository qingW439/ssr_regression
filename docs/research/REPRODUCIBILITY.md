<!-- MANUAL_DOC: 本文件为人工技术说明，生成器不得覆盖 -->
# EmoBank 复现操作

## 0. 环境（实测）
- Python 3.10.22；PyTorch 2.4.1+cu121；Transformers 4.46.3；pandas 2.3.3；numpy 1.26.4；CUDA 12.1。
- 解释器：`/root/autodl-tmp/rankup_project/04_Shared/environments/envs/rankup/bin/python`。
- 依赖：`requirements.txt`（上游）与 `env/requirements-rankup.txt`（冻结版本）。本轮不重装/升级。
```bash
export PROJECT=/root/autodl-tmp/rankup_project
export SSR_ASSETS="$PROJECT/01_EmoBank"
export WQ_PROJECT_ROOT="$PROJECT"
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
clean UVR 只复用现有权重；clean 协议训练入口未找到，不能从零重建（见 `UVR_INITIALIZATION.md`）。

## 3. 点教师
```bash
for j in 0 1 2 3; do
  $PY tools/train_point_teacher.py --budget 500 --seed 0 --fold 0 --j $j \
    --out "$SSR_ASSETS/m1_clean_final/point_teachers/lb500/B_s0_f0_j$j.npz"
done
```

## 4. 四分布教师
```bash
for j in 0 1 2 3; do
  $PY src/hdtm/train_teacher_hist.py --budget 500 --seed 0 --fold 0 --j $j --target gauss \
    --out "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/teachers/B_s0_f0_j$j.npz"
done
```

## 5. 融合
```bash
$PY src/hdtm/make_fused_fold.py --budget 500 --seed 0 --fold 0
# 默认输出 .../target-gauss/fused/B_s0_f0.npz
```

## 6. 八模型训练
```bash
# Supervised-MLP
$PY src/baselines/train_m1_clean.py --arm off --budget 500 --seed 0 --fold 0 --save-base 0 \
  --targets /dev/null --out-dir "$SSR_ASSETS/matched/formal/lb500/supervised_mlp/supervised_mlp_b500_s0_f0"
# AAN（pairwise word2vec，正式实现）
EXT_OUT_ROOT="$SSR_ASSETS/m1_clean_final/external/formal" $PY src/external/aan_pairwise.py \
  --budget 500 --seed 0 --fold 0 --epochs 10 --batch-size 64
# Mean Teacher
$PY src/matched/train_mean_teacher.py --budget 500 --seed 0 --fold 0 --save-base 0
# RankUp+RDA-UVR
$PY src/matched/train_rankuprda_uvr.py --budget 500 --seed 0 --fold 0 --save-base 0
# HPL-UVR（输出目录必须显式给出）
$PY src/baselines/train_hpl.py --budget 1000 --seed 0 --fold 0 \
  --out-dir "$SSR_ASSETS/m1_clean_final/formal/lb1000/init-uvr_clean/target-gauss/students/hpl_s0_f0"
# SSR-RCUS-UVR
$PY src/matched/train_rcus_uvr.py --budget 500 --seed 0 --fold 0 --save-base 0
# H-S
$PY src/baselines/train_hist.py --arm hs --budget 500 --seed 0 --fold 0 \
  --out-dir "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/students/hs_s0_f0"
# HDT-M
$PY src/hdtm/train_hdt.py --arm hdtm --budget 500 --seed 0 --fold 0 \
  --fused "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/fused/B_s0_f0.npz" \
  --out-dir "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/students/hdtm_s0_f0"
```

## 7. 机制变体
```bash
$PY src/baselines/train_hist.py --arm hu --budget 500 --seed 0 --fold 0 \
  --targets "$SSR_ASSETS/m1_clean_final/targets/point/B_s0_f0.npz" \
  --out-dir "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/students/hu_s0_f0"
$PY src/baselines/train_m1_clean.py --arm raw --budget 500 --seed 0 --fold 0 \
  --targets "$SSR_ASSETS/m1_clean_final/targets/hist/B_s0_f0.npz" \
  --out-dir "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/students/ths_s0_f0"
$PY src/hdtm/train_hdt.py --arm hdtd --budget 500 --seed 0 --fold 0 \
  --fused "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/fused/B_s0_f0.npz" \
  --out-dir "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/students/hdtd_s0_f0"
# P-CE：先 P-CE 预训练，再 HDT-M + encoder-init
$PY src/hdtm/pretrain_vad_repr.py --mode pce --budget 500 --seed 0 --fold 0 \
  --fused "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/fused/B_s0_f0.npz" \
  --out "$SSR_ASSETS/m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/pretrain/pce_s0_f0.pth"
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
# 主对比/机制/扩展的 seed 级汇总；会写 matched/reports
$PY tools/compare_results.py
# 生成 reports/emobank 的归档表（会重写同名文件）
$PY tools/archive_emobank.py
```
正式资产在服务器 `01_EmoBank/results` 与仓库 `reports/emobank`；运行前先 `git status`，运行后核对 diff，不要把临时输出写进正式单元目录。

## 10. 汇总入口
- 主表：`reports/emobank/main_comparison.csv`（22 行）、`historical_main_24.csv`、`historical_main_27.csv`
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
示例训练/推理输出一律写到 `$SCRATCH` 或 `/tmp/...`，不要写 `01_EmoBank/experiments`、`01_EmoBank/matched`、`01_EmoBank/m1_clean_final` 下的正式目录；正式聚合会重写 `reports/emobank`，运行前先确认工作树干净。
