import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(".")
V1 = ROOT / "causal/causal_p0p1p2"
V2 = ROOT / "causal_v2/causal_v2"
ARMS = ("P0", "P1", "P2")
DIMS = ("V", "A", "D")
rows = {}
for d in list(V1.iterdir()) + list(V2.iterdir()):
    if not d.is_dir():
        continue
    m = re.match(r"seed(\d)_(P\d)_fold(\d)", d.name)
    if not m:
        continue
    seed, arm, fold = int(m.group(1)), m.group(2), int(m.group(3))
    ev = d / "eval.json"
    if not ev.exists():
        continue
    e = json.loads(ev.read_text())
    r = json.loads((d / "result.json").read_text())
    # v1 P0/P1/P2 and v2 P1/P2; v1 P1/P2 are superseded, exclude them
    if d.parent == V1 and arm != "P0":
        continue
    rows[(seed, fold, arm)] = {**e, "rank_acc": r.get("rank_acc"),
                               "margin_mean": r.get("margin_mean"),
                               "grad_logs": r.get("grad_logs", []),
                               "n_train": r.get("n_train")}


def mean_stats(vals):
    return [round(float(np.mean(vals)), 6), round(float(np.std(vals, ddof=1)), 6)] if len(vals) > 1 else [round(float(vals[0]), 6), 0.0]


summary = {}
for arm in ARMS:
    vals = [v for (s, f, a), v in rows.items() if a == arm]
    summary[arm] = {"n_units": len(vals)}
    for k in ("mae", "ccc", "pearson", "r2", "srcc", "sd_ratio", "mid_mae", "tail_mae", "bias"):
        summary[arm][k] = mean_stats([v[k] for v in vals])
    summary[arm]["per_dim"] = {d: {k: round(float(np.mean([v["per_dim"][d][k] for v in vals])), 6)
                                   for k in ("mae", "ccc", "pearson", "r2")} for d in DIMS}
    summary[arm]["rank_acc"] = None if vals[0]["rank_acc"] is None else mean_stats(
        [v["rank_acc"] for v in vals if v["rank_acc"] is not None])
    summary[arm]["margin"] = None if vals[0]["margin_mean"] is None else mean_stats(
        [v["margin_mean"] for v in vals if v["margin_mean"] is not None])
    gl = [g for v in vals for g in v["grad_logs"]]
    if gl:
        l1 = np.array([g["l1_grad"] for g in gl]); arc = np.array([g["arc_grad"] for g in gl])
        summary[arm]["grad"] = {"n_steps": len(gl), "l1_mean": round(float(l1.mean()), 4),
                                "arc_mean": round(float(arc.mean()), 4),
                                "ratio_of_means": round(float(arc.mean() / l1.mean()), 4),
                                "ratio_mean": round(float((arc / l1).mean()), 4),
                                "ratio_median": round(float(np.median(arc / l1)), 4),
                                "cos_mean": round(float(np.mean([g["cosine"] for g in gl])), 4)}


def paired(a, b):
    vals = []
    for seed in (0, 1, 2):
        for fold in (0, 1):
            if (seed, fold, a) in rows and (seed, fold, b) in rows:
                vals.append((seed, fold, rows[(seed, fold, a)]["mae"] - rows[(seed, fold, b)]["mae"]))
    return {"n": len(vals), "per_pair": [{"seed": s, "fold": f, "delta_mae": round(x, 6)} for s, f, x in vals],
            "mean": round(float(np.mean([x for _, _, x in vals])), 6),
            "sd": round(float(np.std([x for _, _, x in vals], ddof=1)), 6),
            "worse": int(sum(x > 0 for _, _, x in vals))}


out = {"summary": summary, "paired": {"P1_minus_P0": paired("P1", "P0"),
                                      "P2_minus_P1": paired("P2", "P1"),
                                      "P2_minus_P0": paired("P2", "P0")}}
Path("M1_ARC_ROOT_CAUSE_V2_RESULTS.json").write_text(json.dumps(out, indent=2) + "\n")

fields = ["arm", "seed", "fold", "n_train", "n_val", "macro_mae", "macro_ccc", "macro_pearson",
          "macro_r2", "macro_srcc", "macro_sd_ratio", "mid_mae", "tail_mae", "bias",
          "V_mae", "A_mae", "D_mae", "V_ccc", "A_ccc", "D_ccc", "rank_acc", "margin_mean"]
with open("M1_P0P1P2_MATCHED_FINAL.csv", "w", newline="", encoding="utf-8") as f:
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
