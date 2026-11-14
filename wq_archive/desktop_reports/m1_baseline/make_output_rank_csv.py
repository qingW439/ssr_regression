import csv
import json

rows = {
    "P1_v2": {"mae": 0.189408, "ccc": 0.414871, "V": 0.216495, "A": 0.193844, "D": 0.157885,
              "mid": 0.100596, "tail": 0.320004, "rank": 0.710443, "coverage": ""},
    "P2_v2": {"mae": 0.199865, "ccc": 0.494627, "V": 0.214202, "A": 0.216206, "D": 0.169186,
              "mid": 0.142808, "tail": 0.280405, "rank": 0.713502, "coverage": ""},
    "P1U_m0": {"mae": 0.190616, "ccc": 0.422022, "V": 0.209788, "A": 0.196196, "D": 0.165863,
               "mid": 0.104879, "tail": 0.312256, "rank": 0.705380, "coverage": 0.513021},
}
out = []
for name, r in rows.items():
    d = {"arm": name, "seed": 0, "fold": 0, "n_val": 80,
         "macro_mae": r["mae"], "macro_ccc": r["ccc"],
         "V_mae": r["V"], "A_mae": r["A"], "D_mae": r["D"],
         "mid_mae": r["mid"], "tail_mae": r["tail"],
         "rank_acc": r["rank"], "ulb_coverage": r["coverage"]}
    for base_name in ("P1_v2", "P2_v2"):
        b = rows[base_name]
        d[f"delta_vs_{base_name}_mae"] = round(r["mae"] - b["mae"], 6)
        d[f"delta_vs_{base_name}_mid"] = round(r["mid"] - b["mid"], 6)
        d[f"delta_vs_{base_name}_tail"] = round(r["tail"] - b["tail"], 6)
    out.append(d)
with open("M1_C1_OUTPUT_RANK_PILOT.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
    w.writeheader(); w.writerows(out)
print(rows)
for d in out:
    print(d["arm"], d["delta_vs_P1_v2_mae"], d["delta_vs_P2_v2_mae"])
