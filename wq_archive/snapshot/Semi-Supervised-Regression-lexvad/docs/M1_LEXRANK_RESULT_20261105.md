# RESEARCH_0008 LexRank: Gate 0 NO-GO (2026-11-05)

## 0. Conclusion

**LexRank is NO-GO at the pre-registered Gate 0. No GPU pilot was run and no
seeds 1/2 or five-fold work was started.**

The external NRC-VAD human lexicon carries a real but **V-only** sentence-level
signal (Spearman V 0.466, A 0.135, D 0.144 against the 400 training-fold
labels). It fails the frozen requirement of signal in at least two dimensions,
its token coverage is 36.4% (sentence coverage 94.1%), and its incremental ridge
value over a label-free SimCSE representation is only -0.00051 MAE (the frozen
requirement was at least -0.0015). A V-only ranking variant would be a new
candidate and was not run.

## 1. Candidate and frozen protocol

- Candidate: **LexRank**, external NRC-VAD v2 English human word norms used to
  form a scale-free pairwise ranking signal on the 6657 unlabeled EmoBank train
  sentences, added to the matched 96-step pure-supervision readout from the
  frozen UVR-SimCSE base.
- Why it is not a RankUp/ZSL repeat: the pair target is an external human VAD
  lexicon (not model pseudo-labels), and the loss is a margin ranking loss on
  the regression output (not an absolute-level MSE, which caused ZSL's
  under-dispersion).
- Pre-registration:
  `docs/M1_LEXRANK_PREREG_20261105.md`, sha256
  `6cf816f62e26ce73cbdc5847f946aab33a95aa3bf0abd507167e0d3865638729`.
  Gate 0 and Gate 1 thresholds were frozen before any metric was computed.
- Matched pure-supervision control (`ctrl`): same frozen base.pth, same 96
  steps/lr/optimizer/data order, lambda_u=0, same dummy unlabeled forward.
  Defined but **not trained**, because Gate 0 stopped the candidate first.
- Negative control (`shuf`): identical lexicon scores with rows permuted across
  unlabeled sentences (seed 20261105), defined but not trained.

## 2. Gate 0 results (offline; train-400 only; no holdout labels)

### 2.1 Coverage and rank signal

| Check | Result | Frozen requirement | Pass |
|---|---|---:|---|
| Sentence coverage (>=1 matched token) | 0.9413 | >= 0.60 | pass |
| Mean token coverage | 0.3638 | >= 0.50 | **fail** |
| Spearman V / A / D | 0.4655 / 0.1346 / 0.1442 | >= 0.30 in >= 2 dims | **fail (V only)** |

### 2.2 Incremental ridge value (5-fold CV inside the 400 labels)

The G3 probe uses the **pretrained SimCSE encoder**, which has seen no EmoBank
label. The 1600-step `base.pth` is trained on these same 400 labels and cannot
be used for a ridge CV on them (see §3).

| Feature set | Macro-MAE | Macro-CCC |
|---|---:|---:|
| UVR (label-free SimCSE) | 0.191841 | 0.274822 |
| Lexicon only | 0.199064 | 0.147123 |
| UVR + lexicon | 0.191332 | 0.281825 |
| UVR + shuffled lexicon | 0.191908 | 0.274740 |

- Incremental `uvr+lex` vs `uvr`: dMAE **-0.000509** (needs <= -0.0015, fail),
  dCCC **+0.007003** (needs >= +0.0030, pass).
- Specificity vs row-permuted lexicon: dMAE **-0.000576** (needs <= -0.0010,
  fail), dCCC **+0.007085** (needs >= +0.0020, pass).
- G3 fails on the MAE condition; the CCC gain is real but small and driven by V.

### 2.3 Optimisation budget

At lambda=1 the ranking-loss gradient norm is 8.4465x the supervised L1 gradient
norm, inside the frozen [0.01, 10] range (G4 pass). The signal would have been
trainable at a calibrated lambda, but G1/G2/G3 already stop the candidate.

### 2.4 Decision

`G1 = false`, `G2 = false`, `G3 = false`, `G4 = true` -> **NO-GO**.
Per the frozen rule: no GPU training, no seeds 1/2, no five-fold, and no scan of
lexicon, margin, temperature, active dimensions or lambda.

## 3. Invalidated first Gate 0 invocation (methodology correction)

The first Gate 0 invocation computed the G3 ridge probe on features from
`outputs/simcse_e0/seed0_fold0/base.pth`. That checkpoint was trained for 1600
supervised steps on the **same 400 labels**, so the ridge CV leaked and produced
an impossible MAE of 0.01998. That result was recognised as invalid before any
decision or run_history entry. The probe was corrected to use the label-free
`pretrained/roberta-base-simcse` encoder; no threshold, candidate, or criterion
was changed. The invalid JSON is preserved as
`outputs/lexvad/lexvad_gate0_attempt1_basefeatures_INVALID.json` and the
corrected run is `outputs/lexvad/lexvad_gate0.json`. The coverage and Spearman
findings are identical in both invocations.

## 4. Interpretation and scope

- NRC-VAD is a genuine external information source and its V ranking agrees with
  EmoBank V at rho 0.466, but A and D agreement is only 0.135/0.144. The
  three-dimensional macro target cannot be moved by this source under the
  frozen two-dimension rule.
- The V-only incremental ridge CCC gain (+0.0070) is interesting but does not
  satisfy the pre-registered MAE condition and cannot be promoted by selecting
  V after seeing the result. A future V-only LexRank would require a new
  pre-registration with its own matched control and gates.
- This NO-GO is scoped to NRC-VAD v2 English word norms, uniform token averaging,
  and the frozen two-dimension Gate 0 rule. It does not prove that all external
  affect lexicons, context-aware lexicon composition, or all ranking signals are
  useless.

## 5. Integrity

- No DEV/TEST read; no holdout labels used in Gate 0, feature fitting or any
  selection; holdout text is not in the unlabeled corpus.
- No historical model or baseline overwritten; no checkpoint written.
- The Supervisor held `/root/autodl-tmp/rankup_project/supervisor_gpu.lock`; the
  Worker did not re-acquire it. Gate 0 ran directly on the idle RTX 4090
  (encoding/forward only, no optimizer step).
- `run_history.jsonl` records this gate and the invalidated first invocation.

## 6. Artifacts

- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-lexvad/docs/M1_LEXRANK_PREREG_20261105.md`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-lexvad/docs/M1_LEXRANK_RESULT_20261105.md`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-lexvad/outputs/lexvad/lexvad_gate0.json`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-lexvad/outputs/lexvad/lexvad_gate0_attempt1_basefeatures_INVALID.json`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-lexvad/outputs/lexvad/weak_scores.parquet`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-lexvad/outputs/lexvad/logs/lexvad_gate0.log`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-lexvad/scripts/vad_research/lexvad_gate0.py`
- `/root/autodl-tmp/rankup_project/data/nrc_vad/NRC-VAD_{valence,arousal,dominance}_English.tsv`
- `/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl`

## 7. Status

`LEXRANK_NRCVAD = NO-GO`; `M1 = NOT_COMPLETED`. No GPU pilot, no GO claim.
