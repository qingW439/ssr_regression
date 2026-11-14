import json

d = json.load(open("work/m1_baseline/m1_calibration_control.json"))
for m, v in d["summary"].items():
    print(m, "raw", round(v["raw_mae_mean"], 5), "iso", round(v["iso_mae_mean"], 5),
          "dCCC", round(v["iso_ccc_mean"] - v["raw_ccc_mean"], 4),
          "dR2", round(v["iso_r2_mean"] - v["raw_r2_mean"], 4))
    for dim in ("V", "A", "D"):
        print(" ", dim, [(b["bin"], round(b["mae"], 4), round(x["mae"], 4))
                         for b, x in zip(v["bins_raw"][dim], v["bins_iso"][dim])])
