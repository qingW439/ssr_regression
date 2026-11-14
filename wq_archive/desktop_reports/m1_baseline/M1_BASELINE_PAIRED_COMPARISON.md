# M1_BASELINE_PAIRED_COMPARISON

Protocol: EmoBank lb500, seeds 0/1/2, 5-fold OOF, 400/100; UVR initialization; 3200/16/1e-5/WD5e-4/layer-decay0.75; 96/16/5e-6 readout; final-step checkpoint.
All 45 units complete. UVR 0.171056 is an external reference with a different 1600×64 recipe and is not used for matched mechanism attribution.

## 1. Three-seed results (mean ± SD across seeds)

| Arm | Macro-MAE | Pearson | CCC | R² | SRCC | SD ratio |
|---|---:|---:|---:|---:|---:|---:|
| S: Supervised-UVR-matched | **0.180800 ± 0.000651** | 0.473620 ± 0.008733 | 0.424674 ± 0.005129 | 0.219982 ± 0.007620 | 0.443445 ± 0.028552 | 0.609299 ± 0.005196 |
| R: RankUp-3D ARC | 0.191318 ± 0.002958 | **0.499886 ± 0.013877** | **0.490534 ± 0.011636** | 0.133935 ± 0.029043 | **0.471233 ± 0.023283** | **0.854955 ± 0.025657** |
| R_full: ARC+RDA | 0.186847 ± 0.003774 | 0.497410 ± 0.017582 | 0.484992 ± 0.015585 | 0.163583 ± 0.035948 | 0.469983 ± 0.024939 | 0.806925 ± 0.028470 |

Per-seed Macro-MAE:

| Arm | seed0 | seed1 | seed2 |
|---|---:|---:|---:|
| S | 0.180867 | 0.180118 | 0.181415 |
| R | 0.192002 | 0.193874 | 0.188078 |
| R_full | 0.188846 | 0.189202 | 0.182495 |

## 2. Paired comparisons

ΔMAE is on the 1–5 scale; negative means the first arm is better. The 95% CI resamples the
15 seed×fold clusters, so it preserves seed/fold correlation.

| Comparison | Per-seed ΔMAE | Mean ΔMAE | 95% CI | Reading |
|---|---|---:|---|---|
| R − S | +0.01114 / +0.01376 / +0.00666 | **+0.01052** | **[+0.00557, +0.01570]** | R significantly worse MAE |
| R_full − S | +0.00798 / +0.00908 / +0.00108 | **+0.00605** | **[+0.00193, +0.01087]** | R_full still worse than S |
| R_full − R | −0.00316 / −0.00467 / −0.00558 | **−0.00447** | **[−0.00683, −0.00254]** | RDA improves R, but not enough |

## 3. Per-dimension means

| Arm | V MAE | A MAE | D MAE | V CCC | A CCC | D CCC | V SD | A SD | D SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S | 0.1953 | 0.1875 | **0.1596** | 0.661 | 0.351 | 0.262 | 0.611 | 0.604 | 0.613 |
| R | 0.2068 | 0.1963 | 0.1708 | **0.718** | **0.420** | **0.334** | 0.864 | 0.850 | 0.851 |
| R_full | 0.1989 | 0.1940 | 0.1677 | 0.718 | 0.416 | 0.321 | 0.813 | 0.790 | 0.818 |

## 4. What the full OOF shows

1. **RankUp ARC is not a point-accuracy improvement at this budget.** It raises Pearson
   and CCC by about +0.026/+0.066 and widens the SD ratio from 0.609 to 0.855, but Macro-MAE
   is worse by +0.0105. The ranking branch changes calibration/dispersion more than it
   reduces continuous error.
2. **RDA partially corrects the over-dispersion.** R_full narrows SD ratio to 0.807 and
   improves MAE by −0.00447 relative to R, but remains +0.00605 worse than S.
3. **The failure is not simple tail compression.** R's SD ratio is *above* S, not below;
   the low/high-tail bias must be checked separately in Phase 2. The clear symptom is
   **ranking-induced variance inflation with weak pointwise localization**.
4. **D is the weakest dimension for all arms.** R's D R² is negative (−0.097), R_full
   −0.067, S +0.028. R's CCC gain on D comes with high dispersion.
5. **UVR 0.171056 is still the external strong reference.** It is not on the S/R/R_full
   budget; the matched conclusion is only that S beats R and R_full at the same recipe.

## 5. Baseline verdict

`BASELINE_COMPLETED`: S, R, R_full each have 15/15 valid OOF units. The matched control
shows no RankUp MAE benefit; the next phase must explain the variance/accuracy conflict,
not assume RankUp is a stronger starting point.
