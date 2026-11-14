import csv

rows = {
    "P1_v2": {"mae": 0.189408, "ccc": 0.414871, "mid": 0.100596, "tail": 0.320004,
              "V": 0.216495, "A": 0.193844, "D": 0.157885, "status": "closed_arm"},
    "P2_iso": {"mae": 0.197288, "ccc": 0.480932, "mid": 0.135890, "tail": 0.284251,
               "V": 0.204998, "A": 0.218973, "D": 0.167893, "status": "isolated_control"},
    "UVC": {"mae": 0.193435, "ccc": 0.414871, "mid": 0.106253, "tail": 0.320538,
            "V": 0.217818, "A": 0.198747, "D": 0.163739, "status": "MITIGATION_ONLY"},
    "UCR": {"mae": 0.190961, "ccc": 0.404230, "mid": 0.100672, "tail": 0.322563,
            "V": 0.217243, "A": 0.194271, "D": 0.161367, "status": "MITIGATION_ONLY"},
    "RDA": {"mae": 0.191855, "ccc": 0.429065, "mid": 0.101427, "tail": 0.311884,
            "V": 0.214026, "A": 0.196559, "D": 0.164981, "status": "MITIGATION_ONLY"},
}
out = []
for k, r in rows.items():
    out.append({"arm": k, "seed": 0, "fold": 0, "n_train": 320, "n_val": 80,
                "macro_mae": r["mae"], "macro_ccc": r["ccc"],
                "V_mae": r["V"], "A_mae": r["A"], "D_mae": r["D"],
                "mid_mae": r["mid"], "tail_mae": r["tail"],
                "delta_vs_P1": round(r["mae"] - rows["P1_v2"]["mae"], 6),
                "delta_vs_P2_iso": round(r["mae"] - rows["P2_iso"]["mae"], 6),
                "decision": r["status"]})
with open("M1_PHASE7_A_RESULTS.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
for r in out:
    print(r)
