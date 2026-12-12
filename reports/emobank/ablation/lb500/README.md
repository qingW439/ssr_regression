# HDT-M fixed 500-label ablation readiness

The CPU audit verified all 45 H-S, HDT-D and HDT-M control units at budget 500, all 45 T-HS archived targets across the three budgets, and the training ID sets of 180 distribution-teacher probability files. T-HS target_raw equals the clipped archived four-teacher u_value_mean across all 45 units. In 15 budget-1000 teacher caches, u_pred differs from the expectation recomputed from stored probabilities by up to 0.001472205 on the normalized scale. The original prediction provenance for these differences remains unresolved. The archived means and T-HS payloads match. See cpu_audit.json for affected caches.

Expectation and corrected Gaussian targets differ elementwise in all 45 archived fusion units. The student objective and prediction decoder retain the existing implementation. The two newly planned arms are pending.

The 4090 returned no CUDA devices. The 75 planned checkpoint files require an estimated 37,590,938,100 bytes using the largest existing HDT-M checkpoint as the reference for the same model structure. The gate requires 39,738,421,748 bytes including a 2 GiB allowance for other artifacts. The observed free space was 35,124,736,000 bytes. Zero student runs and zero teacher runs were started.

The three CSVs use only verified archived OOF for existing rows. Per-seed and dimension values cover MAE on the original scale, CCC, Pearson, SRCC and R2. Paired differences are within seed after merging all five folds. New rows are explicitly pending. Planned outputs are below 01_EmoBank/ablation/lb500_fixed in teachers, without_correction and single_teacher. Each student unit has separate base, readout, OOF, result, target and log files. Each teacher unit has a checkpoint, probability archive, identity and log.
