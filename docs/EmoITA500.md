# EmoITA 500 development protocol

EmoITA is a translation of EmoBank with new reader annotations. The languages share source material. Report them separately. Use the 500-label development splits only, with no hidden labels. No corpora, per-example predictions, model weights or credentials are distributed here.

Use the project dependencies including higher and the locally available Italian BERT tokenizer. Set WQ_PROJECT_ROOT to the parent of 02_EmoITA, WQ_DATASET to emoita, SSR_ASSETS to the absolute 02_EmoITA directory, and PYTHONPATH to the checkout plus its src and src/hdtm directories. Keep language settings aligned. For English use emobank and 01_EmoBank. The list in configs/emoita/500.json documents the frozen student recipe. The CLIs take their own arguments.

The expected input is data/emoita_clean with the authorized labeled parquet files, fold manifests, per-fold splits, unlabeled IDs and a pool containing only id and text. Use the existing pretrained/italian-bert-uvr and INIT_MANIFEST.json. The one-time UVR producer is tools/emoita/uvr.py and requires the local base model. Do not repeat this step for an existing initialization. Run tests/test_emoita_protocol.py to check the budget guard, special-token mask, score arithmetic and lossless archive format.

## Entry points

- src/hdtm/train_teacher_hist.py trains four complementary teachers, each on 300 of the 400 training examples. Keep evaluation-only outer predictions separate. The single-teacher control uses all 400 examples.
- src/hdtm/make_fused_fold.py averages probabilities, normalizes and applies the calibrated decoder. The HDT-M student in src/hdtm/train_hdt.py re-encodes that position with the reflected Gaussian. HDT-D uses the probability tensor directly. Keep the original cached targets immutable.
- The auxiliary u_value_mean in the public fusion utility is computed from bin probabilities. For T-HS use tools/emoita/export_targets.py on trusted, verified teacher inputs ordered 0–3. It checks ordinary expectations and exports the mean of the four saved ordinary values, matching the Italian training inputs. The continuous student uses train_m1_clean.py with arm raw. Never use the calibrated center in place of the ordinary expectation for this control.
- train_hist.py with arm hs uses labeled CE. train_hpl.py masks only eligible Italian tokens and keeps the separate bilevel optimizer schedule. The English matched baselines are not verified Italian entry points.
- tools/emoita/score_oof.py provides evaluate(folder, clean, out) for the six completed methods. Score pooled out-of-fold predictions within seed on the 1–5 scale. Base and Final are separate. Use sample standard deviations across seeds. The six-method evaluator is not a launcher.

The published training entry points retain standard checkpoints. tools/emoita/bc_codec.py reads the losslessly compressed local inference archives. Training observability wrappers, queue orchestration and historical run state are separate from these entry points. Use trusted model and cache files only.
