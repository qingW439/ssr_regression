#!/usr/bin/env python3
"""Gate 1 for AU-CDC (annotator-uncertainty calibrated continuous differences).

Question: on strictly nested OOF data, does a per-dimension scale a_d fitted on *other folds*
with annotator-uncertainty weights make the predicted pair differences closer to the true
label differences than the raw predicted differences?

Data
  predictions : the 500 OOF predictions of the E1 (sup96) arm -- each sample is predicted by a
                model that never saw its label, so Delta_p is out-of-fold by construction
  labels      : the true V/A/D of those 500 samples
  U_ij        : per-sample label variance from reader.csv/writer.csv
                v_i = (n_r s_r^2 + n_w s_w^2) / (n_r+n_w)^2 ,  U_ij = v_i + v_j

No training of any model happens here; this is a pure offline diagnostic.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DIMS = ("V", "A", "D")
SCALE = 4.0
ROOT = Path("/root/autodl-tmp/rankup_project")


def huber(r, d=1.0):
    a = np.abs(r)
    return np.where(a <= d, 0.5 * r * r, d * (a - 0.5 * d))


def annotator_var(ids):
    rd = pd.read_csv(ROOT / "data/emobank_source/EmoBank/corpus/reader.csv").set_index("id")
    wr = pd.read_csv(ROOT / "data/emobank_source/EmoBank/corpus/writer.csv").set_index("id")
    out = {d: [] for d in DIMS}
    for k in ids:
        nr = float(rd.at[k, "N"]) if k in rd.index else 0.0
        nw = float(wr.at[k, "N"]) if k in wr.index else 0.0
        for d in DIMS:
            sr = float(rd.at[k, "std" + d]) if k in rd.index else 0.0
            sw = float(wr.at[k, "std" + d]) if k in wr.index else 0.0
            v = (nr * sr ** 2 + nw * sw ** 2) / (nr + nw) ** 2 if (nr + nw) > 0 else np.nan
            out[d].append(v)
    return {d: np.nan_to_num(np.array(v, float), nan=np.nanmedian(np.array(v, float))) for d, v in out.items()}


def pair_stats(dp, dy, w=None):
    """pair-difference MAE / Pearson / scale ratio (predicted over true)."""
    if w is None:
        w = np.ones(len(dp))
    w = w / w.mean()
    return dict(mae=float(np.average(np.abs(dp - dy), weights=w) * SCALE),
                pearson=float(np.corrcoef(dp, dy)[0, 1]) if dp.std() > 0 and dy.std() > 0 else 0.0,
                scale_ratio=float(np.average(dp * dy, weights=w) / max(np.average(dy * dy, weights=w), 1e-9)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--lowess", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=Path("outputs/audit_e0/au_cdc_gate1.json"))
    a = ap.parse_args()
    rep = {"per_seed": {}}
    for s in (0, 1, 2):
        rows = []
        for f in range(5):
            p = a.root / "outputs/simcse_e0" / f"seed{s}_fold{f}" / "sup96" / "oof_predictions.parquet"
            if not p.exists():
                continue
            t = pd.read_parquet(p)
            rows.append(pd.DataFrame({"id": t["id"], "fold": f,
                                      **{f"y_{d}": t[f"y_{d}"] for d in DIMS},
                                      **{f"p_{d}": t[f"raw_{d}"] for d in DIMS}}))
        if len(rows) != 5:
            print(f"seed{s}: missing folds"); continue
        df = pd.concat(rows, ignore_index=True)
        U = annotator_var(df["id"].tolist())
        res = {}
        for d in DIMS:
            y = df[f"y_{d}"].to_numpy(); p = df[f"p_{d}"].to_numpy()
            fold = df["fold"].to_numpy()
            raw_cal = {k: [] for k in ("raw", "cal", "oracle")}
            for fo in range(5):
                tr = fold != fo
                te = fold == fo
                def pairs(mask):
                    idx = np.where(mask)[0]
                    i, j = np.triu_indices(len(idx), 1)
                    return idx[i], idx[j]
                itr, jtr = pairs(tr)
                ite, jte = pairs(te)
                dp_tr = p[itr] - p[jtr]; dy_tr = y[itr] - y[jtr]
                U_tr = U[d][itr] + U[d][jtr]
                w = 1.0 / (U_tr + 1e-4)
                w = w / w.mean()
                # weighted Huber fit for a >= 0 (scalar, grid + refinement)
                best, be = 1.0, np.inf
                for cand in np.linspace(0.5, 1.8, 131):
                    r = cand * dp_tr - dy_tr
                    e = np.average(huber(r / a.lowess), weights=w) + a.lam * (cand - 1.0) ** 2
                    if e < be:
                        best, be = float(cand), e
                dp_te = p[ite] - p[jte]; dy_te = y[ite] - y[jte]
                raw_cal["raw"].append((dp_te, dy_te))
                raw_cal["cal"].append((best * dp_te, dy_te))
            def agg(which):
                dp = np.concatenate([x[0] for x in raw_cal[which]])
                dy = np.concatenate([x[1] for x in raw_cal[which]])
                return pair_stats(dp, dy)
            res[d] = {"raw": agg("raw"), "cal": agg("cal")}
            print(f"seed{s} {d}: raw mae={res[d]['raw']['mae']:.5f} r={res[d]['raw']['pearson']:.4f} "
                  f"scale={res[d]['raw']['scale_ratio']:.3f} || cal mae={res[d]['cal']['mae']:.5f} "
                  f"r={res[d]['cal']['pearson']:.4f} scale={res[d]['cal']['scale_ratio']:.3f}", flush=True)
        rep["per_seed"][f"seed{s}"] = res

    print("\n=== gate-1 summary (3-seed mean) ===")
    ok = {}
    for d in DIMS:
        vals = [rep["per_seed"][f"seed{s}"][d] for s in (0, 1, 2) if f"seed{s}" in rep["per_seed"]]
        if len(vals) != 3:
            continue
        raw_mae = np.mean([v["raw"]["mae"] for v in vals]); cal_mae = np.mean([v["cal"]["mae"] for v in vals])
        raw_r = np.mean([v["raw"]["pearson"] for v in vals]); cal_r = np.mean([v["cal"]["pearson"] for v in vals])
        raw_s = np.mean([v["raw"]["scale_ratio"] for v in vals]); cal_s = np.mean([v["cal"]["scale_ratio"] for v in vals])
        ok[d] = dict(raw_mae=raw_mae, cal_mae=cal_mae, raw_r=raw_r, cal_r=cal_r,
                     raw_scale=raw_s, cal_scale=cal_s,
                     mae_gain=raw_mae - cal_mae, r_gain=cal_r - raw_r)
        print(f"{d}: dMAE(raw-cal)={raw_mae-cal_mae:+.5f} dPearson={cal_r-raw_r:+.4f} "
              f"scale {raw_s:.3f} -> {cal_s:.3f}")
    rep["gate1"] = ok
    passed = sum(1 for d in ok if ok[d]["mae_gain"] > 0 and ok[d]["r_gain"] >= 0)
    rep["gate1_passed_dims"] = passed
    print(f"\nGATE1: {passed}/3 dimensions improve on both pair MAE and pair Pearson")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2) + "\n")
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
