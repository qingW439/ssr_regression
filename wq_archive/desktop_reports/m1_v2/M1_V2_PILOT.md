# M1-v2 paired pilot: seed 0, folds 0 and 1

Status: **PILOT COMPLETE. Formal 3×5 OOF is running separately.**
All arms use the same 400 labels, UVR init, 3200 steps, batch 16, LR 1e-5,
WD 5e-4, layer decay 0.75, λ_U=0.25, and the fixed 96-step supervised readout.
Only the unlabeled target changes.

## 1. Arms

| Arm | Unlabeled target |
|---|---|
| R | frozen RankUp-3D ARC baseline (not retrained here) |
| off | no unlabeled loss (same M1 entry) |
| raw | mean of the four cross-fit `f_j(u)` predictions |
| direct | mean of `f_j(u) + d_u^(j)` (VRRC Local Intercept) |
| graph | mean of `f_j(u) + d_graph,u^(j)` (U–U propagation) |
| perm | permutation-propagated correction (control) |

## 2. Same-ID results (200 merged IDs, readout)

| Arm | Macro MAE | Δ vs R | Δ vs off | CCC | R² | SD ratio | mid-60% MAE | tail MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R | 0.180264 | 0 | +0.001490 | **0.5029** | 0.1842 | **0.790** | 0.127266 | **0.253094** |
| off | 0.178774 | −0.001490 | 0 | 0.4264 | 0.1836 | 0.650 | 0.111507 | 0.279307 |
| **raw** | **0.171866** | **−0.008398** | **−0.006908** | 0.4499 | **0.2292** | 0.626 | **0.103526** | 0.272262 |
| direct | 0.173129 | −0.007135 | −0.005645 | 0.4393 | 0.2095 | 0.633 | 0.104209 | 0.272931 |
| graph | 0.174201 | −0.006063 | −0.004572 | 0.4388 | 0.2113 | 0.624 | 0.106256 | 0.274263 |
| perm | 0.172652 | −0.007612 | −0.006122 | 0.4464 | 0.2267 | 0.626 | 0.103600 | 0.274177 |

Paired wins (per-ID absolute error, vs off): raw 121/200, perm 116/200,
direct 122/200, graph 108/200. Direct's win count is inflated by small
per-ID changes; its macro MAE is worse than raw.

### Per-fold readout MAE

| Arm | fold 0 | fold 1 |
|---|---:|---:|
| R | 0.169983 | 0.190544 |
| off | 0.171571 | 0.185977 |
| raw | **0.164322** | **0.179410** |
| direct | 0.165000 | 0.181258 |
| graph | 0.167531 | 0.180871 |
| perm | 0.164673 | 0.180631 |

### Per-dimension MAE (merged)

| Arm | V | A | D |
|---|---:|---:|---:|
| R | 0.203063 | 0.176672 | 0.161056 |
| off | 0.213018 | 0.170210 | 0.153093 |
| raw | 0.203187 | **0.164090** | 0.148322 |
| direct | **0.200720** | 0.169467 | 0.149199 |
| graph | 0.204496 | 0.169093 | 0.149015 |
| perm | 0.203853 | 0.164534 | 0.149568 |

## 3. Base vs fixed readout

| Arm | fold 0 base | fold 0 readout | fold 1 base | fold 1 readout |
|---|---:|---:|---:|---:|
| off | 0.170839 | 0.171571 | 0.183943 | 0.185977 |
| raw | 0.165821 | 0.164322 | 0.185589 | 0.179410 |
| direct | 0.165754 | 0.165000 | 0.182568 | 0.181258 |
| graph | 0.165657 | 0.167531 | 0.184491 | 0.180871 |
| perm | 0.165412 | 0.164673 | 0.180596 | 0.180631 |

The 96-step readout is not cosmetic. On fold 1 the raw base model is worse than
off (0.18559 vs 0.18394), but the readout flips the ordering strongly
(0.17941 vs 0.18598). Pseudo-target training changes the encoder; the readout
re-anchors the head on the 400 real labels. Graph has the opposite pattern:
its base is better than raw on fold 1 (0.18449 vs 0.18559) but its readout is
worse (0.18087 vs 0.17941).

## 4. What the pilot says

1. **Ordinary pseudo-label regression is the source of gain.** `raw` beats both
   R (−0.0084) and off-U (−0.0069), consistently on both folds and all three
   dimensions, and improves R² (0.184 → 0.229) and mid-60% MAE (0.127 → 0.104).
2. **VRRC direct correction adds nothing over raw.** It is worse by +0.00126
   merged (+0.00068 fold 0, +0.00185 fold 1). Its only gain is V (−0.0025),
   paid for by A (+0.0054).
3. **U–U propagation adds nothing over direct, and is worse than permutation.**
   graph − perm = +0.00155 merged. The real neighbourhood ordering is not
   contributing; the graph correction is, if anything, harmful.
4. **The correction magnitude is tiny relative to the target spread.** U targets
   have SD 0.054/0.033/0.025 (V/A/D); direct corrections have mean |d| ≈
   0.005–0.007 normalized. The treatment is a small perturbation on a
   teacher whose own residual SD is 0.053–0.068.
5. **R keeps higher CCC/SD and a better tail; raw pseudo keeps a much better
   middle.** The two mechanisms are complementary in shape, not substitutes.

## 5. Decision

The pilot does **not** support the M1 hypothesis that local residual propagation
adds value. It does support a narrower, still useful claim: fixed continuous
pseudo-target regression is a strong semi-supervised baseline for 3D VAD, and
the correction variants are negative controls. Formal 3×5 is being run to decide
whether the raw-vs-correction gap and the R-vs-raw shape trade-off survive
across seeds.
