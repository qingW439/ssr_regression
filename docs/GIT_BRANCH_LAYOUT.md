# Git branch and worktree layout (2026-12-12)

## Long-lived branches

| Branch | Worktree | Role |
|---|---|---|
| `research/wq-m1` | `04_Shared/repositories/wq_m1` | First-innovation formal research. EmoBank frozen; dataset2 later uses this same branch with separate data/config/results. |
| `archive/wq-history` | `04_Shared/repositories/ssr_regression` | Frozen history archive; no active research. |
| `rankup-reproduction` | `04_Shared/repositories/rankup_reproduction` | Original-method reproduction. |

## Formal code entry

Canonical: `/root/autodl-tmp/rankup_project/04_Shared/repositories/wq_m1`.

Compatibility: `/root/autodl-tmp/rankup_project/01_EmoBank/code/ssr_compare` is a symlink to the canonical worktree. Do not create a second independent formal worktree.

## Data and result boundaries

- EmoBank data/pretrained/teachers/experiments/results remain under `01_EmoBank/`; the formal code reads them via `src/wq_paths.py` or `SSR_ASSETS`.
- Dataset2 will add `02_MixedEmotions/` data, configs, weights and results; it does not get a separate Git branch.
- No model weights, raw data or environments are committed.

## History

All old branch heads are preserved by `archive/*-20261212` tags and by
`06_Management/git_backup/ssr_regression-all-20261212.bundle`. Archived worktree
directories are in `05_History/archived_worktrees_20261212/`.
