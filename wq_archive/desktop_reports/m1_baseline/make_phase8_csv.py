import csv

rows = {
    "P1_v2": {"mae": 0.189408, "ccc": 0.414871, "V": 0.216495, "A": 0.193844, "D": 0.157885,
              "mid": 0.100596, "tail": 0.320004, "sd": 0.589133, "role": "closed arm"},
    "P2_iso": {"mae": 0.197288, "ccc": 0.480932, "V": 0.204998, "A": 0.218973, "D": 0.167893,
               "mid": 0.135890, "tail": 0.284251, "sd": 0.777439, "role": "isolated unlabeled ARC control"},
    "LU": {"mae": 0.198524, "ccc": 0.401927, "V": 0.225130, "A": 0.198446, "D": 0.171996,
           "mid": 0.110813, "tail": 0.322456, "sd": 0.644843, "role": "P1 + L-U anchored interpolation"},
    "LL": {"mae": 0.192418, "ccc": 0.434790, "V": 0.217563, "A": 0.196151, "D": 0.163538,
           "mid": 0.107266, "tail": 0.309885, "sd": 0.644553, "role": "P1 + L-L anchored interpolation"},
}
out = []
for k, r in rows.items():
    out.append({"arm": k, "seed": 0, "fold": 0, "n_train": 320, "n_val": 80,
                "macro_mae": r["mae"], "macro_ccc": r["ccc"],
                "V_mae": r["V"], "A_mae": r["A"], "D_mae": r["D"],
                "mid_mae": r["mid"], "tail_mae": r["tail"], "sd_ratio": r["sd"],
                "delta_vs_P1": round(r["mae"] - rows["P1_v2"]["mae"], 6),
                "delta_vs_P2_iso": round(r["mae"] - rows["P2_iso"]["mae"], 6),
                "delta_vs_LL": round(r["mae"] - rows["LL"]["mae"], 6),
                "role": r["role"]})
with open("M1_PHASE8_PAIR_TABLE.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
for r in out:
    print(r)
