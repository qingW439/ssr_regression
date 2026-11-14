import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project")
BASE = ROOT / "m1_baseline_results"
BASE.mkdir(exist_ok=True)
MANIFEST = json.loads((ROOT / "m1_baseline_run_manifest.json").read_text())
DIMS = ["V", "A", "D"]


def metrics(Y, P):
    out = {"n": int(len(Y)), "macro_mae": float(np.abs(P - Y).mean() * 4)}
    pear, ccc, r2, srcc, sd = [], [], [], [], []
    per = {}
    for i, d in enumerate(DIMS):
        y, x = Y[:, i], P[:, i]
        r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-12 else 0.0
        mx, my = float(x.mean()), float(y.mean())
        vx, vy = float(x.var()), float(y.var())
        cov = float(((x - mx) * (y - my)).mean())
        c = float(2 * cov / (vx + vy + (mx - my) ** 2 + 1e-12))
        rr = float(1 - ((y - x) ** 2).sum() / (((y - my) ** 2).sum() + 1e-12))
        rs = float(pd.Series(x).corr(pd.Series(y), method="spearman")) if x.std() > 1e-12 else 0.0
        pear.append(r); ccc.append(c); r2.append(rr); srcc.append(rs)
        sd.append(float(x.std() / (y.std() + 1e-12)))
        per[d] = {"mae": float(np.abs(x - y).mean() * 4), "pearson": r, "ccc": c, "r2": rr,
                  "srcc": rs, "sd_ratio": sd[-1], "bias": float((x - y).mean() * 4)}
    out.update({"macro_pearson": float(np.mean(pear)), "macro_ccc": float(np.mean(ccc)),
                "macro_r2": float(np.mean(r2)), "macro_srcc": float(np.mean(srcc)),
                "macro_sd_ratio": float(np.mean(sd)), "per_dim": per})
    return out


def boot_fold_cluster(Y, PA, PB, n=10000, seed=20261111):
    rng = np.random.default_rng(seed)
    diffs = np.abs(PA - Y).mean(1) - np.abs(PB - Y).mean(1)
    clusters = [diffs[i * 100:(i + 1) * 100] for i in range(15)]
    vals = []
    for _ in range(n):
        pick = rng.integers(0, 15, 15)
        vals.append(np.concatenate([clusters[j] for j in pick]).mean() * 4)
    vals = np.array(vals)
    return {"mean": float(diffs.mean() * 4),
            "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}


def main():
    rows = []
    raw = {}
    for t in MANIFEST["tasks"]:
        p = Path(t["oof"])
        if not p.exists():
            print("MISSING", t["method"], t["seed"], t["fold"], p)
            continue
        d = pd.read_parquet(p)
        Y = d[["y_V", "y_A", "y_D"]].to_numpy(float)
        P = d[["raw_V", "raw_A", "raw_D"]].to_numpy(float)
        key = (t["method"], t["seed"])
        raw.setdefault(key, {"Y": [], "P": [], "fold": []})
        raw[key]["Y"].append(Y); raw[key]["P"].append(P); raw[key]["fold"].append(t["fold"])
        rows.append({"method": t["method"], "seed": t["seed"], "fold": t["fold"], **_flat(metrics(Y, P))})

    seed_rows = []
    for (method, seed), d in sorted(raw.items()):
        Y = np.concatenate(d["Y"]); P = np.concatenate(d["P"])
        m = metrics(Y, P)
        seed_rows.append({"method": method, "seed": seed, "fold_range": "0-4", **_flat(m)})

    # 3-seed mean/SD
    for method in ("S", "R", "R_full"):
        ms = [r for r in seed_rows if r["method"] == method]
        if len(ms) != 3:
            continue
        row = {"method": method, "seed": "mean", "fold_range": "15/15"}
        for k in ["macro_mae", "macro_pearson", "macro_ccc", "macro_r2", "macro_srcc", "macro_sd_ratio"]:
            vals = [r[k] for r in ms]
            row[k] = float(np.mean(vals)); row[k + "_sd"] = float(np.std(vals, ddof=1))
        for dim in DIMS:
            for k in ["mae", "pearson", "ccc", "r2"]:
                vals = [r[f"{dim}_{k}"] for r in ms]
                row[f"{dim}_{k}"] = float(np.mean(vals)); row[f"{dim}_{k}_sd"] = float(np.std(vals, ddof=1))
        seed_rows.append(row)

    cols = ["method", "seed", "fold_range", "n", "macro_mae", "macro_mae_sd", "macro_pearson",
            "macro_pearson_sd", "macro_ccc", "macro_ccc_sd", "macro_r2", "macro_r2_sd",
            "macro_srcc", "macro_srcc_sd", "macro_sd_ratio", "macro_sd_ratio_sd"]
    for dim in DIMS:
        for k in ["mae", "pearson", "ccc", "r2"]:
            cols += [f"{dim}_{k}", f"{dim}_{k}_sd"]
    df = pd.DataFrame(seed_rows).reindex(columns=cols)
    df.to_csv(BASE / "M1_BASELINE_3SEED_OOF.csv", index=False)

    # Fold-level rows
    pd.DataFrame(rows).to_csv(BASE / "M1_BASELINE_FOLD_RESULTS.csv", index=False)

    # Paired comparisons at seed level and fold-cluster bootstrap.
    paired = {}
    for a, b in (("R", "S"), ("R_full", "S"), ("R_full", "R")):
        per_seed = []
        Ys, PAs, PBs = [], [], []
        for seed in (0, 1, 2):
            da, db = raw.get((a, seed)), raw.get((b, seed))
            if not da or not db:
                continue
            Y = np.concatenate(da["Y"]); PA = np.concatenate(da["P"]); PB = np.concatenate(db["P"])
            per_seed.append(float((np.abs(PA - Y).mean() - np.abs(PB - Y).mean()) * 4))
            Ys.append(Y); PAs.append(PA); PBs.append(PB)
        if len(per_seed) == 3:
            paired[f"{a}_minus_{b}"] = {
                "per_seed_delta_mae": per_seed,
                "mean": float(np.mean(per_seed)), "sd": float(np.std(per_seed, ddof=1)),
                "pooled": boot_fold_cluster(np.concatenate(Ys), np.concatenate(PAs), np.concatenate(PBs))}
    (BASE / "M1_BASELINE_PAIRED.json").write_text(json.dumps(paired, indent=2) + "\n")
    print(df.to_string(index=False))
    print(json.dumps(paired, indent=2))


def _flat(m):
    out = {k: v for k, v in m.items() if k != "per_dim"}
    for dim, vals in m["per_dim"].items():
        for k, v in vals.items():
            out[f"{dim}_{k}"] = v
    return out


if __name__ == "__main__":
    main()
