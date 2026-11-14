import pathlib
p = pathlib.Path("work/m1_baseline/m1_calibration_control.py")
s = p.read_text(encoding="utf-8")
# add bin helper before main
s = s.replace("def main():\n", '''def bins(Y, P):
    out = {}
    for i, d in enumerate(DIMS):
        q = pd.qcut(Y[:, i], 5, labels=False, duplicates="drop")
        out[d] = []
        for k in range(5):
            m = q == k
            if m.sum() == 0:
                continue
            out[d].append({"bin": int(k), "n": int(m.sum()),
                           "y_mean": float(Y[m, i].mean()),
                           "mae": float(np.abs(P[m, i] - Y[m, i]).mean() * 4),
                           "bias": float((P[m, i] - Y[m, i]).mean() * 4)})
    return out


def main():
''')
# add bin fields in row
s = s.replace('"recomputed_vs_official_max": float(diff.max()),',
              '"bins_raw": bins(Yho, Pho), "bins_iso": bins(Yho, Piso),\n                    "recomputed_vs_official_max": float(diff.max()),')
# add summary bins aggregate
s = s.replace('summary[method]["per_dim"] = {}', '''summary[method]["bins_raw"] = {}
        summary[method]["bins_iso"] = {}
        for d in DIMS:
            summary[method]["bins_raw"][d] = []
            summary[method]["bins_iso"][d] = []
            for k in range(5):
                rb = [r["bins_raw"][d][k] for r in ok if len(r["bins_raw"][d]) > k]
                ib = [r["bins_iso"][d][k] for r in ok if len(r["bins_iso"][d]) > k]
                summary[method]["bins_raw"][d].append({"bin": k,
                    "mae": float(np.mean([x["mae"] for x in rb])),
                    "bias": float(np.mean([x["bias"] for x in rb]))})
                summary[method]["bins_iso"][d].append({"bin": k,
                    "mae": float(np.mean([x["mae"] for x in ib])),
                    "bias": float(np.mean([x["bias"] for x in ib]))})
        summary[method]["per_dim"] = {}''')
p.write_text(s, encoding="utf-8")
print("patched")
