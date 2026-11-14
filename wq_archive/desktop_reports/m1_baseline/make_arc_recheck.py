import json
from pathlib import Path

unit = json.loads(Path("arc_unit_tests.json").read_text())
pairs = json.loads(Path("arc_pair_stats.json").read_text())
grad = {
    "P1": {"n_steps": 36, "l1_mean": 1.721534025337961, "arc_mean": 2.937183790736728,
           "ratio_of_means": 1.7061433276987472, "ratio_mean": 2.795265271621115,
           "ratio_median": 2.292389370187055, "cos_mean": 0.08060170064628538},
    "P2": {"n_steps": 18, "l1_mean": 1.8271137409740024, "arc_mean": 10.400232712427774,
           "ratio_of_means": 5.692164904240495, "ratio_mean": 10.251878265933371,
           "ratio_median": 5.93217523894357, "cos_mean": 0.012999061546805833},
}
recheck = {
    "status": "IMPLEMENTATION_ERROR",
    "bug": "labeled soft_rank_loss did not construct pair logits; p0 [B,B,3] broadcast against logp [B,3,2]",
    "v1_rank_acc": {"P1": 0.387377, "P2": 0.36955},
    "v1_arc_head_saved": False,
    "rank_metric_synthetic": {"correct": unit["good_acc"], "reversed": unit["bad_acc"]},
    "unit_tests": unit,
    "pair_stats": pairs,
    "gradient": grad,
    "gradient_note": "2.80/10.25 are mean per-step ratios; ratio-of-means is 1.71/5.69",
    "token_masking_semantics": "INSUFFICIENT_EVIDENCE",
    "decision": "Branch B; create RankUp-3D-adapted-v2; rerun affected arms",
}
Path("M1_ARC_METRIC_RECHECK.json").write_text(json.dumps(recheck, indent=2) + "\n", encoding="utf-8")
print("wrote M1_ARC_METRIC_RECHECK.json")
