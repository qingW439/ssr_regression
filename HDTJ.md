# HDT-M and joint supervision on EmoBank

The frozen archive is 5146a27. All 60 run records identify 8197474. The Base for J0 seed 0 fold 0 used df4ba05 and resumed after a prediction export fix. J0 reproduces HDT-M and counts once. J1 changes the head. J2 uses the same four-component head with a product target. J3 uses an IPF-constrained teacher mixture. The matched contrast is J3 against J2.

## Read results without data

Use reports/emobank/release500. baseline.csv covers the three budgets. ranking.csv covers 500 labels with J0 as HDT-M. by_seed.csv keeps the historical row for parity checks. V, A and D are averaged within each five-fold OOF seed. Report the three-seed mean and sample deviation. repair.csv identifies nine corrected T-HS units. Legacy extension files already in the upstream tree are outside this release's results.

## Recompute with authorized predictions

Use Linux Python 3.10 and env/requirements-rankup.txt. Run from the repository root. Supply absolute paths through SSR_ASSETS for authorized assets, HDTJ_HOME for a fresh run directory and HDTJ_STORE for separate checkpoints. Keep the original data tree outside git.

    export PYTHONPATH="$PWD:$PWD/src:$PWD/src/hdtm"
    python -m src.hdtm.evaluate_joint "$HDTJ_HOME" scores --predictions-only

This checks the history inventory plus runs/sN_fK_Jx/{done.json,oof.parquet}. Use a new output path. Without the predictions-only flag full diagnostics also need the cache statistics and manifests. Add --check-weights to verify model files separately. Never expose predictions, private IDs or labels in public results.

## Train from the verified inputs

Obtain EmoBank from its authors at https://github.com/JULIELab/EmoBank under the dataset terms. See tools/data/build_clean_protocol.py and docs/research/EXPERIMENT_PROTOCOL.md for the official training split, normalized duplicate removal, 6000 unlabeled items, seeded budgets and nested folds. Use the exact authorized RoBERTa UVR clean initialization described in manifests/emobank/UVR_PROVENANCE.json and checked in configs/hdtm/paired_inputs.json. No weights or teacher caches are distributed. train_teacher_hist.py and make_fused_fold.py implement the teacher and fusion paths. Do not overwrite frozen caches. New inputs require separate independently verified pins and a new run identity. The supplied pins describe the frozen release only.

    python -m src.hdtm.joint_target
    python tests/test_joint.py
    python -m src.hdtm.train_joint --audit
    python -m src.hdtm.train_joint --run-verified "$PASSED_FOLDER"

Use the smoke directory name printed by a successful audit for PASSED_FOLDER. The audit runs on a single GPU with the original AdamW settings. The training command is the full 500-label J0-J3 queue. Use a fresh directory for changed inputs. Resume only with identical files. New caches bind the producer source hashes and must be rebuilt in a new directory. Do not edit archived cache metadata. The release uses the sources.json digest in place of the private Git ancestry.

T-HS uses a continuous three-output student, supervised and pseudo L1 and four ordinary teacher expectations averaged per dimension. Base HPL logs actual optimizer updates. The 14 of 15 J3 runs exceeding 99.9% dominant average gate mass at Base were measured on a fixed panel of 64 unlabeled texts. This diagnostic does not demonstrate a causal effect.
