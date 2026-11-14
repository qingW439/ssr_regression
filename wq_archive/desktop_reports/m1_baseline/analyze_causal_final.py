import csv
import json
import re
from pathlib import Path

import numpy as np

BASE = Path("causal/causal_p0p1p2")
ARMS = ("P0", "P1", "P2")
DIMS = ("V", "A", "D")
rows = {}
for d in BASE.iterdir():
    if not d.is_dir():
        continue
    m = re.match(r"seed(\d)_(P\d)_fold(\d)", d.name)
    if not m:
        continue
    seed, arm, fold = int(m.group(1)), m.group(2), int(m.group(3))
    if (d / "eval.json").exists():
        e = json.loads((d / "eval.json").read_text())
        r = json.loads((d / "result.json").read_text())
        rows[(seed, fold, arm)] = {**e, "grad_logs": r.get("grad_logs", []),
                                   "rank_acc": r.get("rank_acc"), "margin_mean": r.get("margin_mean"),
                                   "n_train": r.get("n_train")}


def stats(vals):
    return [round(float(np.mean(vals)), 6), round(float(np.std(vals, ddof=1)), 6)] if len(vals) > 1 else [round(float(vals[0]), 6), 0.0]


summary = {}
for arm in ARMS:
    vals = [v for (s, f, a), v in rows.items() if a == arm]
    summary[arm] = {"n_units": len(vals)}
    for k in ("mae", "ccc", "pearson", "r2", "srcc", "sd_ratio", "mid_mae", "tail_mae", "bias"):
        summary[arm][k] = stats([v[k] for v in vals])
    summary[arm]["per_dim"] = {}
    for d in DIMS:
        summary[arm]["per_dim"][d] = {k: round(float(np.mean([v["per_dim"][d][k] for v in vals])), 6)
                                      for k in ("mae", "ccc", "pearson", "r2")}
    summary[arm]["rank_acc"] = None if vals[0]["rank_acc"] is None else stats(
        [v["rank_acc"] for v in vals if v["rank_acc"] is not None])
    summary[arm]["margin"] = None if vals[0]["margin_mean"] is None else stats(
        [v["margin_mean"] for v in vals if v["margin_mean"] is not None])
    # gradient means
    gl = [g for v in vals for g in v["grad_logs"]]
    if gl:
        summary[arm]["grad"] = {
            "l1_mean": round(float(np.mean([g["l1_grad"] for g in gl])), 4),
            "arc_mean": round(float(np.mean([g["arc_grad"] for g in gl])), 4),
            "cos_mean": round(float(np.mean([g["cosine"] for g in gl])), 4),
            "arc_over_l1": round(float(np.mean([g["arc_grad"] / (g["l1_grad"] + 1e-12) for g in gl])), 3),
        }

# paired comparisons
def paired(a, b, folds):
    vals = []
    for seed in (0, 1, 2):
        for fold in folds:
            if (seed, fold, a) in rows and (seed, fold, b) in rows:
                vals.append((seed, fold, rows[(seed, fold, a)]["mae"] - rows[(seed, fold, b)]["mae"]))
    return vals

p1p0 = paired("P1", "P0", (0, 1))
p2p1 = paired("P2", "P1", (0,))
p2p0 = paired("P2", "P0", (0,))
paired_out = {}
for name, vals in (("P1_minus_P0", p1p0), ("P2_minus_P1", p2p1), ("P2_minus_P0", p2p0)):
    paired_out[name] = {"n": len(vals),
                        "per_pair": [{"seed": s, "fold": f, "delta_mae": round(x, 6)} for s, f, x in vals],
                        "mean": round(float(np.mean([x for _, _, x in vals])), 6),
                        "sd": round(float(np.std([x for _, _, x in vals], ddof=1)), 6),
                        "worse": int(sum(x > 0 for _, _, x in vals))}

out = {"summary": summary, "paired": paired_out}
Path("M1_ARC_ROOT_CAUSE_RESULTS.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

with open("M1_C1_PILOT_RESULTS.csv", "w", newline="", encoding="utf-8") as f:
    fields = ["arm", "seed", "fold", "n_train", "n_val", "macro_mae", "macro_ccc", "macro_pearson",
              "macro_r2", "macro_srcc", "macro_sd_ratio", "mid_mae", "tail_mae", "bias",
              "V_mae", "A_mae", "D_mae", "V_ccc", "A_ccc", "D_ccc", "rank_acc", "margin_mean"]
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for (seed, fold, arm), d in sorted(rows.items()):
        w.writerow({"arm": arm, "seed": seed, "fold": fold, "n_train": d["n_train"], "n_val": d["n_val"],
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
