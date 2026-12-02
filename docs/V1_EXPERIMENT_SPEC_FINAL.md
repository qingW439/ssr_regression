# V1 experiment spec — final draft (2026-12-02)

Status: **V1_SPEC_DRAFT_BLOCKED_MATRIX_SCOPE**

This document is derived from Git commit `891c8c4`, `experiments/registry.json`,
`experiments/ASSET_MATRIX.json`, `FORMAL_B500/HDTD` summaries, the original
`result.json/config.json/log` files, and the V1 reports. It is not a guess from
model names.

## Common frozen recipe

- Student: 3200 steps, batch 16, AdamW lr 1e-5, wd 5e-4, layer decay 0.75.
- Readout: 96 steps, lr 5e-6, wd 0.01.
- Teachers: 4 cross-fit groups per fold, 3200 steps, batch 16, lr 1e-5,
  layer decay 0.75, 96-step readout.
- Outer: 5-fold V-quartile OOF, 3 seeds.
- Formal initialization: UVR (clean SimCSE for the rebuild).
- Evaluation: OOF Macro-MAE/CCC/Pearson/SRCC/R² and V/A/D separately.

## Main tier

| Model | Budgets | Entry | Teacher / pseudo-label | Init |
|---|---|---|---|---|
| H-S | 500/250/1000 | `train_hist.py --arm hs` | none | UVR |
| HDT-M | 500/250/1000 | `train_hdt.py --arm hdtm` | 4 HDT teachers, fused distribution → continuous target | UVR |
| P-CE | 500/250/1000 | `pretrain_vad_repr.py` + HDT-M student | same fused HDT | UVR + P-CE |
| H-U | 500 | `train_hist.py --arm hu --targets` | **4 V1 point-regression xfit teachers**, mean continuous target | UVR |
| T-HS | 500 dev/control | `train_hdt.py --arm raw --targets targets_th` | teacher-histogram target | UVR |
| HDT-D | 500 dev/control | `train_hdt.py --arm hdtd` | direct probability transfer | UVR |
| RankUp-3D-v2 | 500 | `train_rankup_official_v2.py` | official v2, 3200 steps, no P1/GCF/RDA | UVR |
| RankUp-3D-adapt | 250 | `train_rankup3d_oof.py` | adapted v1, P1 3200 + 160 steps | raw |

V1 H-U is **not** the V2 HistVAD-teacher H-U. The clean rebuild must train the
four point-regression xfit teachers, apply the 96-step readout, compute the
continuous mean, and use that as `target_raw`.

## Comparison tier

- U0: `train_m1.py --arm off`, point regressor, λu=0.
- U1: `train_m1.py --arm raw`, point regressor, λu=0.25.
- HPL: official heteroscedastic/bilevel port; source repository needs audit.
- AAN: **blocked — 15 OOF/result but readout weights missing**.
- RCUS: **blocked — ASSET_MATRIX unknown; separate repos exist**.
- SUP-6: **blocked — 15 OOF/result, readout weights missing**.
- UUL-6: **blocked — 15 OOF/result, readout weights missing**.
- C-S / C-U: only 3 development units.

## Ablation/mechanism tier

GGL target construction (negative), P-Mix/P-Mix-Step, single-teacher fusion,
frozen encoder probe, gradient/residual mechanism analyses. These are not
additional main models.

## Blocking issues (must be resolved before declaring the final matrix)

1. `ASSET_MATRIX.json` says T-HS and HDT-D have only 3 development units, while
   `M1_FORMAL_REPORT_20261130.md` reports 15-fold HDT-D. The two records disagree.
2. AAN, SUP-6, UUL-6 have OOF/result but no readout weights; they cannot be
   rerun as the same implementation without code recovery.
3. RCUS has separate repositories and result directories but unknown status in
   `ASSET_MATRIX`.
4. HPL is a separate mechanism port; its source code must be audited before
   claiming V1-identical implementation.
5. Do not add dev-only or metrics-only candidates to the final main table by
   guess.

## Proposed safe scope for the clean main run

Unambiguous main: H-S, HDT-M, P-CE, H-U, RankUp-3D-v2 at 500; H-S/HDT-M/P-CE/
RankUp-adapt at 250; H-S/HDT-M/P-CE at 1000. T-HS/HDT-D can run as 500 controls
only after the 3-vs-15 disagreement is resolved. AAN/SUP-6/UUL-6/RCUS/HPL stay
out of the main table until their code and weights are recovered.
