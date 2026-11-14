import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project")
R = ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1"
DIMS = ["V", "A", "D"]
METHODS = {"S": "off_b2", "R": "off_b3", "R_full": "off_b3rda"}


def load(method):
    frames = []
    for seed in (0, 1, 2):
        for fold in range(5):
            p = R / f"{METHODS[method]}_seed{seed}_fold{fold}/sup96/oof_predictions.parquet"
            d = pd.read_parquet(p)
            d["seed"] = seed; d["fold"] = fold; d["method"] = method
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


def bin_stats(df, dim, nbin=5):
    q = pd.qcut(df[f"y_{dim}"], nbin, labels=False, duplicates="drop")
    out = []
    for k in np.unique(q):
        sub = df[q == k]
        row = {"dim": dim, "bin": int(k), "n": int(len(sub)),
               "mean_y": float(sub[f"y_{dim}"].mean())}
        for m in METHODS:
            s = sub[sub.method == m]
            row[f"{m}_mae"] = float(np.abs(s[f"raw_{dim}"] - s[f"y_{dim}"]).mean() * 4)
            row[f"{m}_bias"] = float((s[f"raw_{dim}"] - s[f"y_{dim}"]).mean() * 4)
            row[f"{m}_sd"] = float(s[f"raw_{dim}"].std() / (s[f"y_{dim}"].std() + 1e-12))
        out.append(row)
    return out


def main():
    df = pd.concat([load(m) for m in METHODS], ignore_index=True)
    # align by (seed, fold, id) for paired deltas
    key = ["id", "seed", "fold"]
    base = load("S")
    wide = base[key + [f"y_{d}" for d in DIMS] + [f"raw_{d}" for d in DIMS]].copy()
    wide = wide.rename(columns={**{f"y_{d}": f"y_{d}_S" for d in DIMS},
                                **{f"raw_{d}": f"raw_{d}_S" for d in DIMS}})
    for m in ("R", "R_full"):
        other = load(m)
        other = other[key + [f"y_{d}" for d in DIMS] + [f"raw_{d}" for d in DIMS]].rename(
            columns={**{f"y_{d}": f"y_{d}_{m}" for d in DIMS},
                     **{f"raw_{d}": f"raw_{d}_{m}" for d in DIMS}})
        wide = wide.merge(other, on=key, how="inner", validate="one_to_one")
    rep = {"n": int(len(wide))}
    # macro errors and per-dim
    rep["macro"] = {}
    for m in METHODS:
        arr = np.abs(np.column_stack([wide[f"raw_{d}_{m}"] - wide[f"y_{d}_{m}"] for d in DIMS])).mean(1) * 4
        rep["macro"][m] = {"mae": float(arr.mean()), "median": float(np.median(arr)),
                           "p90": float(np.percentile(arr, 90))}
    # per-dim bin stats
    rep["bins"] = {d: bin_stats(df, d) for d in DIMS}
    # tail subset: bottom/top 20% per dimension
    tail = {}
    for d in DIMS:
        lo = wide[f"y_{d}_S"] <= wide[f"y_{d}_S"].quantile(0.2)
        hi = wide[f"y_{d}_S"] >= wide[f"y_{d}_S"].quantile(0.8)
        for name, mask in (("low", lo), ("high", hi)):
            row = {"dim": d, "side": name, "n": int(mask.sum()),
                   "share": float(mask.mean())}
            for m in METHODS:
                err = np.abs(wide.loc[mask, f"raw_{d}_{m}"] - wide.loc[mask, f"y_{d}_{m}"])
                row[f"{m}_mae"] = float(err.mean() * 4)
                row[f"{m}_bias"] = float((wide.loc[mask, f"raw_{d}_{m}"] - wide.loc[mask, f"y_{d}_{m}"]).mean() * 4)
                row[f"{m}_contribution"] = float(err.sum())
            tail[f"{d}_{name}"] = row
    rep["tails"] = tail
    # paired R-S deltas
    dS = np.column_stack([np.abs(wide[f"raw_{d}_S"] - wide[f"y_{d}_S"]) for d in DIMS]).mean(1) * 4
    dR = np.column_stack([np.abs(wide[f"raw_{d}_R"] - wide[f"y_{d}_R"]) for d in DIMS]).mean(1) * 4
    dF = np.column_stack([np.abs(wide[f"raw_{d}_R_full"] - wide[f"y_{d}_R_full"]) for d in DIMS]).mean(1) * 4
    rep["paired"] = {
        "R_minus_S": {"mean": float((dR - dS).mean()), "sd": float((dR - dS).std(ddof=1)),
                      "improved": int((dR < dS).sum()), "worsened": int((dR > dS).sum()),
                      "p90_worse": float(np.percentile(dR - dS, 90))},
        "R_full_minus_S": {"mean": float((dF - dS).mean()), "sd": float((dF - dS).std(ddof=1)),
                           "improved": int((dF < dS).sum()), "worsened": int((dF > dS).sum())},
    }
    # per seed direction
    rep["per_seed"] = {}
    for seed in (0, 1, 2):
        m = wide["seed"] == seed
        rep["per_seed"][str(seed)] = {
            "R_minus_S": float((dR[m] - dS[m]).mean()),
            "R_full_minus_S": float((dF[m] - dS[m]).mean()),
            "R_full_minus_R": float((dF[m] - dR[m]).mean())}
    # text length
    # text not in OOF; join labeled text by id
    lb = pd.concat([pd.read_parquet(ROOT / f"data/emobank_processed/lb500_s{s}/train_lb.parquet") for s in (0, 1, 2)])
    lb["id"] = lb["id"].astype(str)
    text = lb.drop_duplicates("id").set_index("id")["text"].astype(str)
    wide["text"] = wide["id"].astype(str).map(text)
    wide["chars"] = wide["text"].str.len()
    q = pd.qcut(wide["chars"], 4, labels=False, duplicates="drop")
    rep["length"] = []
    for k in np.unique(q):
        sub = wide[q == k]
        rep["length"].append({"quartile": int(k), "n": int(len(sub)),
                              "chars_mean": float(sub["chars"].mean()),
                              "S_mae": float(dS[q == k].mean()),
                              "R_mae": float(dR[q == k].mean()),
                              "R_full_mae": float(dF[q == k].mean())})
    # heuristic semantic groups (not validated categories)
    pats = {"negation": r"\b(not|no|never|n't|without|hardly)\b",
            "contrast": r"\b(but|however|although|though|yet)\b",
            "intensifier": r"\b(very|really|extremely|so|too|quite)\b"}
    rep["heuristic_groups"] = {}
    for name, pat in pats.items():
        mask = wide["text"].str.contains(pat, case=False, regex=True)
        rep["heuristic_groups"][name] = {"n": int(mask.sum()), "share": float(mask.mean()),
                                         "S_mae": float(dS[mask].mean()),
                                         "R_mae": float(dR[mask].mean()),
                                         "R_full_mae": float(dF[mask].mean())}
    # error-concentration: top 10% samples share of total absolute error
    for m, arr in (("S", dS), ("R", dR), ("R_full", dF)):
        top = np.sort(arr)[-int(0.1 * len(arr)):]
        rep.setdefault("concentration", {})[m] = float(top.sum() / arr.sum())
    # seed consistency of per-dim R-S sign
    rep["dim_delta"] = {}
    for d in DIMS:
        a = np.abs(wide[f"raw_{d}_R"] - wide[f"y_{d}_R"]) - np.abs(wide[f"raw_{d}_S"] - wide[f"y_{d}_S"])
        rep["dim_delta"][d] = {"mean": float(a.mean() * 4),
                               "per_seed": [float(a[wide.seed == s].mean() * 4) for s in (0, 1, 2)]}
    (ROOT / "m1_phase2_rootcause.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
