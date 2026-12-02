# M1_V2 Execution Matrix

| 阶段 | 脚本 | 输入 | 输出 | 必需参数 |
|---|---|---|---|---|
| UVR-v2 | `tools/train_uvr_v2.py` | 6000 池 | 权重/INIT_MANIFEST/ACCESS_TRACE | seed 20261105 |
| 教师 | `src/hdtm/train_teacher_hist.py` | 当前 fold 标签 | 4×npz | budget/seed/fold/j/init/target |
| 融合 | `src/hdtm/make_fused_fold.py` | 4 教师 | fused npz | budget/seed/fold/init/target |
| H-U target | `tools/make_hu_targets.py` | fused `u_value_mean` | per-seed/fold npz | budget/seed/fold/init |
| H-S | `src/baselines/train_hist.py --arm hs` | 标签/无标签池 | result/OOF | init |
| H-U | `src/baselines/train_hist.py --arm hu` | 标签/H-U target | result/OOF | init, targets |
| HDT-M | `src/hdtm/train_hdt.py --arm hdtm` | fused | result/OOF | init, fused |
| HDT-D | `src/hdtm/train_hdt.py --arm hdtd` | fused probs | result/OOF | init, fused |
| P-CE 预训练 | `src/hdtm/pretrain_vad_repr.py` | fused | encoder pth | init, 375 steps |
| P-CE 学生 | `src/hdtm/train_hdt.py --arm hdtm` | fused + encoder | result/OOF | init, encoder-init |
| RankUp-3D | `scripts/vad_research/train_rankup3d_oof.py` | 标签/无标签池 | checkpoint/OOF | init |

90 units = 3 budgets × 3 seeds × 5 folds × 2 inits.
Dry-run manifest: `m1_v2_final/EXECUTION_MANIFEST.json` (90 entries, 1170 unique paths, 0 duplicates).
