import csv
import json
from pathlib import Path

pilot = json.loads(Path("m1_rankonly_pilot.json").read_text()) if Path("m1_rankonly_pilot.json").exists() else None
cal = json.loads(Path("m1_calibration_control.json").read_text())
rows = []
for r in pilot["rows"]:
    rows.append({
        "method": f"SDRC-{r['arm']}", "seed": 0, "fold": 0, "n": 80,
        "macro_mae": round(r["macro_mae"], 6), "macro_ccc": round(r["macro_ccc"], 6),
        "mid_mae": round(r["mid_mae"], 6), "tail_mae": round(r["tail_mae"], 6),
        "V_mae": round(r["per_dim"]["V"]["mae"], 6), "A_mae": round(r["per_dim"]["A"]["mae"], 6),
        "D_mae": round(r["per_dim"]["D"]["mae"], 6),
        "V_ccc": round(r["per_dim"]["V"]["ccc"], 4), "A_ccc": round(r["per_dim"]["A"]["ccc"], 4),
        "D_ccc": round(r["per_dim"]["D"]["ccc"], 4),
        "score_spearman_val": round((r["per_dim"]["V"]["score_spearman_val"] +
                                     r["per_dim"]["A"]["score_spearman_val"] +
                                     r["per_dim"]["D"]["score_spearman_val"]) / 3, 4),
        "note": {"A": "labeled ranking only", "B": "labeled+unlabeled ARC",
                 "C": "shuffled unlabeled pairs"}[r["arm"]],
    })
for r in cal["folds"]:
    if r["seed"] == 0 and r["fold"] == 0 and r["status"] == "OK":
        rows.append({"method": r["method"] + "+iso", "seed": 0, "fold": 0, "n": 80,
                     "macro_mae": round(r["iso"]["mae"], 6), "macro_ccc": round(r["iso"]["ccc"], 6),
                     "mid_mae": "", "tail_mae": "",
                     "V_mae": round(r["iso"]["per_dim"]["V"]["mae"], 6),
                     "A_mae": round(r["iso"]["per_dim"]["A"]["mae"], 6),
                     "D_mae": round(r["iso"]["per_dim"]["D"]["mae"], 6),
                     "V_ccc": round(r["iso"]["per_dim"]["V"]["ccc"], 4),
                     "A_ccc": round(r["iso"]["per_dim"]["A"]["ccc"], 4),
                     "D_ccc": round(r["iso"]["per_dim"]["D"]["ccc"], 4),
                     "score_spearman_val": "", "note": "recalibrated baseline fold0"})
with open("M1_C1_RANK_ONLY_PILOT.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("wrote", len(rows))

