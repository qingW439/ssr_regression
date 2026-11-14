import csv
import json
import re
from pathlib import Path

import numpy as np

BASE = Path("causal/causal_p0p1p2")
ARMS = ("P0", "P1", "P2")
DIMS = ("V", "A", "D")
rows = {}
for seed in (0, 1, 2):
    for arm in ARMS:
        d = json.loads((BASE / f"seed{seed}_{arm}_fold0" / "eval.json").read_text())
        r = json.loads((BASE / f"seed{seed}_{arm}_fold0" / "result.json").read_text())
        d["rank_acc"] = r.get("rank_acc")
        d["margin_mean"] = r.get("margin_mean")
        d["grad_logs"] = r.get("grad_logs", [])
        rows[(seed, arm)] = d


def mean(arm, key):
    return float(np.mean([rows[(s, arm)][key] for s in (0, 1, 2)]))


def sd(arm, key):
    return float(np.std([rows[(s, arm)][key] for s in (0, 1, 2)], ddof=1))


summary = {}
for arm in ARMS:
    summary[arm] = {k: [round(mean(arm, k), 6), round(sd(arm, k), 6)]
                    for k in ("mae", "ccc", "pearson", "r2", "srcc", "sd_ratio",
                              "mid_mae", "tail_mae", "bias")}
    summary[arm]["per_dim"] = {d: {k: round(float(np.mean([rows[(s, arm)]["per_dim"][d][k]
                                                            for s in (0, 1, 2)])), 6)
                                   for k in ("mae", "ccc", "pearson", "r2")} for d in DIMS}
    summary[arm]["rank_acc"] = None if rows[(0, arm)]["rank_acc"] is None else [
        round(float(np.mean([rows[(s, arm)]["rank_acc"] for s in (0, 1, 2)])), 4),
        round(float(np.std([rows[(s, arm)]["rank_acc"] for s in (0, 1, 2)], ddof=1)), 4)]
    summary[arm]["margin"] = None if rows[(0, arm)]["margin_mean"] is None else [
        round(float(np.mean([rows[(s, arm)]["margin_mean"] for s in (0, 1, 2)])), 4)]

paired = {}
for a, b in (("P1", "P0"), ("P2", "P1"), ("P2", "P0")):
    per = [rows[(s, a)]["mae"] - rows[(s, b)]["mae"] for s in (0, 1, 2)]
    paired[f"{a}_minus_{b}"] = {"per_seed": [round(x, 6) for x in per],
                                "mean": round(float(np.mean(per)), 6),
                                "sd": round(float(np.std(per, ddof=1)), 6),
                                "worse_seeds": int(sum(x > 0 for x in per))}

out = {"summary": summary, "paired": paired}
Path("M1_ARC_ROOT_CAUSE_RESULTS.json").write_text(
    json.dumps(out, indent=2) + "\n", encoding="utf-8")

# CSV per seed
with open("M1_C1_PILOT_RESULTS.csv", "w", newline="", encoding="utf-8") as f:
    fields = ["arm", "seed", "n_train", "n_val", "macro_mae", "macro_ccc", "macro_pearson",
              "macro_r2", "macro_srcc", "macro_sd_ratio", "mid_mae", "tail_mae", "bias",
              "V_mae", "A_mae", "D_mae", "V_ccc", "A_ccc", "D_ccc", "rank_acc", "margin_mean"]
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for seed in (0, 1, 2):
        for arm in ARMS:
            d = rows[(seed, arm)]
            w.writerow({"arm": arm, "seed": seed, "n_train": d["n_val"], "n_val": d["n_val"],
                        "macro_mae": round(d["mae"], 6), "macro_ccc": round(d["ccc"], 6),
                        "macro_pearson": round(d["pearson"], 6), "macro_r2": round(d["r2"], 6),
                        "macro_srcc": round(d["srcc"], 6), "macro_sd_ratio": round(d["sd_ratio"], 6),
                        "mid_mae": round(d["mid_mae"], 6), "tail_mae": round(d["tail_mae"], 6),
                        "bias": round(d["bias"], 6),
                        "V_mae": round(d["per_dim"]["V"]["mae"], 6),
                        "A_mae": round(d["per_dim"]["A"]["mae"], 6),
                        "D_mae": round(d["per_dim"]["D"]["mae"], 6),
                        "V_ccc": round(d["per_dim"]["V"]["ccc"], 6),
                        "A_ccc": round(d["per_dim"]["A"]["ccc"], 6),
                        "D_ccc": round(d["per_dim"]["D"]["ccc"], 6),
                        "rank_acc": d["rank_acc"], "margin_mean": d["margin_mean"]})
print(json.dumps(out, indent=2))


