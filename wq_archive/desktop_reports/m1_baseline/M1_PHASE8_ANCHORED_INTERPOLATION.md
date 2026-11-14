# M1_PHASE8_ANCHORED_INTERPOLATION

Phase 8 only. Status: **`PILOT_NO_GAIN`**
One A candidate tested with matched L–U and L–L arms. No B, M2, tourism, confirmation,
or formal OOF was started. No frozen asset was modified.

## 1. Historical dedup

| Historical method | Mixing object | Feature + target mixed | Matched L–L control | Same mechanism? |
|---|---|---|---|---|
| JACF | no mixup; kNN anchor + EMA teacher pseudo-target | no | not applicable | No |
| SSR-RCUS close-mixup | local pairwise ranking, supervised and unsupervised | feature mixup for rank logits, not L1 VAD target | no matched L–L L1 control | No; rank objective |
| CPMD | U–U nearest-neighbour feature mixup with frozen teacher target | yes, but U–U and teacher target | no | No; U–U, no labeled anchor |
| LRC historical | unlabeled feature mixup through **linear readout** | no target mix | no | No; linear readout |
| Phase 8 | L–U or L–L feature mix **before nonlinear head** | L1 mixed target | yes, L–L arm | New |

No exact same-mechanism comparable result was found, so the two-arm test was justified.

## 2. PRECHECK

- Seed0/fold0, 320 train / 80 inner-val; outer 100 unused.
- `train_ulb_iso.parquet`: SHA256 `382a3b0ca0352e7091562b811f68e78fec0f332e62394155f1cea05dfe5875e5`.
- 7,558 rows; validation text overlap 0, ID overlap 0.
- Validation ID hash `4a7d14f94d14124c4e3ae75a0af4efd1baf8853b81f3a5983c658aeda97acfa0`.
- P1_v2 readout by the same 80 IDs: **0.189408**.
- P2_iso readout by the same 80 IDs: **0.197288**; old P2 not used.
- P1 closed arm uses the same trainer with `use_mix=False`; the new branch is not entered.
- UVR init, 3200/16/1e-5/WD5e-4/0.75, 96-step readout unchanged.
- Shared UVR initialization had historical text exposure; this run's task pool is isolated,
  but that does not establish whole-pipeline isolation.

## 3. Pair construction

Frozen UVR cosine, top-5 eligible partners, fixed RNG choice, self and same-text excluded.

| Arm | Pair hash | Anchors | Unique partners | Max reuse | Mean cosine | Min / max |
|---|---|---|---:|---:|---:|---:|---:|
| L–U | `8d48d23e...` | 320 | 308 | 2 | 0.5151 | 0.3146 / 0.9908 |
| L–L | `6ec2e42d...` | 320 | 187 | 5 | 0.3376 | 0.2164 / 0.6830 |

L–U does not overuse a small unlabeled subset. Pair maps and hashes are saved.

## 4. Implementation

Before the nonlinear VAD head:

```text
L–U: z_mix = 0.75*z_l + 0.25*z_u
     y_mix = 0.75*y_l + 0.25*stopgrad(VAD_head(z_u))
     loss = P1 + 0.10*L1(VAD_head(z_mix), y_mix)

L–L: z_mix = 0.75*z_l + 0.25*z_l2
     y_mix = 0.75*y_l + 0.25*y_l2
     loss = P1 + 0.10*L1(VAD_head(z_mix), y_mix)
```

`P1` = L1 + labeled ARC. Original unlabeled ARC is off. The mixed feature path keeps
gradient; only the L–U target is detached. No teacher, projector, reliability weight, new
head, or readout change.

Training evidence: mix loss `0.0238 → 0.0206 → 0.0155 → 0.0093` (L–L) and
`0.0238 → 0.0195 → 0.0158 → 0.0102` (L–U); finite; pair hashes stable.

## 5. Readout result (seed0/fold0)

| Arm | Macro-MAE | Δ vs P1 | Δ vs P2_iso | Δ vs L–L | CCC | V MAE | A MAE | D MAE | Mid MAE | Tail MAE | SD ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1_v2 | **0.189408** | — | −0.007880 | −0.003010 | 0.414871 | 0.216495 | 0.193844 | 0.157885 | **0.100596** | 0.320004 | 0.589133 |
| P2_iso | 0.197288 | +0.007880 | — | +0.004870 | 0.480932 | 0.204998 | 0.218973 | 0.167893 | 0.135890 | 0.284251 | 0.777439 |
| **L–U** | 0.198524 | **+0.009116** | **+0.001236** | +0.006106 | 0.401927 | 0.225130 | 0.198446 | 0.171996 | 0.110813 | 0.322456 | 0.644843 |
| L–L | 0.192418 | +0.003010 | −0.004870 | — | 0.434790 | 0.217563 | 0.196151 | 0.163538 | 0.107266 | 0.309885 | 0.644553 |

L–U:

- does **not** beat P1 (+0.009116 MAE);
- does **not** beat P2_iso (+0.001236);
- mid MAE is worse than P1 (+0.010217);
- tail is worse than P1 (+0.002452) and much worse than P2_iso (+0.038205);
- all V/A/D MAE are worse than P1;
- SD ratio does not contract relative to P1 (0.645 vs 0.589).

L–L is better than L–U and P2_iso, but still worse than P1; the supervision-only mixup
therefore does not explain a positive gain.

## 6. Revision decision

No targeted revision was triggered:

- pair-range revision requires L–L gain + L–U no gain + evidence of abnormal far-pair
  interpolation error; L–L does not beat P1 and no error-distance evidence was collected;
- λ revision requires L–U mid improvement + tail degradation + prediction-amplitude
  contraction; L–U mid worsens and SD does not contract.

Decision: **`PILOT_NO_GAIN`**. Stop the mechanism. Do not run confirmation, B, or formal
OOF. L–U is not `MITIGATION_ONLY` because it is worse than P2_iso as well.

## 7. Deliverables

- `M1_PHASE8_PAIR_TABLE.csv`
- pair maps and hashes in `causal_phase8/seed0_{LU,LL}_fold0/`
- readout results `eval.json`, predictions, base/readout checkpoints on the host.
