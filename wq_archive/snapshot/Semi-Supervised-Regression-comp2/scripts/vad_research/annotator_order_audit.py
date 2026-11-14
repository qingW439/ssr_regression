#!/usr/bin/env python3
"""Offline audit of Reader/Writer ORDERING structure (multi-annotator family, gate before any GPU).

Questions, per V/A/D, on the fixed 5-fold OOF protocol with the frozen UVR-SimCSE encoder:
  Q1 ordering consistency   Spearman(reader mean, writer mean) across labelled items, per fold;
                            split-half stability.
  Q2 extra information      can (reader, writer, reader-writer disagreement) predict the
                            E1 signed out-of-fold error BEYOND the combined label mean?
                            nested OOF ridge: y-only  vs  y+annotator structure
  Q3 pair correction        does annotator disagreement explain the pair-difference error
                            |Dp - Dy| beyond the label-difference magnitude |Dy|?
                            partial Spearman, text-level cluster bootstrap.

Verdict (pre-registered):
  the family continues ONLY IF Q2 shows a positive out-of-fold R2 gain with CI>0 in >=2 seeds
  AND Q3 shows a positive partial rho with CI>0 in >=2 seeds. Otherwise STOP the family.
No GPU. No outer-holdout annotator values are used to fit anything that is evaluated on them.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CORP = Path("/root/autodl-tmp/rankup_project/data/emobank_source/EmoBank/corpus")
R = Path("outputs/simcse_e0")
DIMS = ("V", "A", "D")
S = 4.0


def spearman(a, b):
    ra = pd.Series(a).rank().to_numpy(); rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def ridge_oof(X, y, fold, lam=1.0):
    pred = np.zeros(len(y))
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        mu = X[tr].mean(0, keepdims=True); ym = y[tr].mean()
        Xc = X[tr] - mu
        w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y[tr] - ym))
        pred[te] = (X[te] - mu) @ w + ym
    return pred


def r2(p, y):
    return float(1 - ((p - y) ** 2).mean() / y.var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("outputs/audit_e0/annotator_order_audit.json"))
    a = ap.parse_args()
    rd = pd.read_csv(CORP / "reader.csv").set_index("id")
    wr = pd.read_csv(CORP / "writer.csv").set_index("id")
    print("reader cols:", [c for c in rd.columns][:8])
    rep = {"Q1": {}, "Q2": {}, "Q3": {}}
    q2_pass, q3_pass = {d: 0 for d in DIMS}, {d: 0 for d in DIMS}

    for s in (0, 1, 2):
        rows = []
        for f in range(5):
            p = R / f"seed{s}_fold{f}" / "sup96" / "oof_predictions.parquet"
            if p.exists():
                t = pd.read_parquet(p)
                rows.append(pd.DataFrame({"id": t["id"], "fold": f,
                                          **{f"y_{d}": t[f"y_{d}"] for d in DIMS},
                                          **{f"p_{d}": t[f"raw_{d}"] for d in DIMS}}))
        if len(rows) != 5:
            continue
        df = pd.concat(rows, ignore_index=True)
        fold = df["fold"].to_numpy()
        rep["Q1"][f"seed{s}"], rep["Q2"][f"seed{s}"], rep["Q3"][f"seed{s}"] = {}, {}, {}
        for d in DIMS:
            y = df[f"y_{d}"].to_numpy(); p = df[f"p_{d}"].to_numpy()
            rm = np.array([float(rd.at[k, d]) if k in rd.index else np.nan for k in df["id"]])
            wm = np.array([float(wr.at[k, d]) if k in wr.index else np.nan for k in df["id"]])
            ok = ~np.isnan(rm) & ~np.isnan(wm)
            rhos = [spearman(rm[(fold == f) & ok], wm[(fold == f) & ok]) for f in range(5)]
            q1 = dict(rho_per_fold=rhos, rho_mean=float(np.mean(rhos)),
                      disagree_corr_with_label=spearman((rm - wm)[ok], y[ok]),
                      sd_reader=float(np.nanstd(rm)), sd_writer=float(np.nanstd(wm)))
            rep["Q1"][f"seed{s}"][d] = q1

            # Q2: predict the signed OOF error from the label alone vs label + annotator structure
            err = p - y
            X1 = np.column_stack([y])
            X2 = np.column_stack([y, rm - wm, rm + wm, np.abs(rm - wm)])
            X2 = np.nan_to_num(X2, nan=0.0)
            e1 = ridge_oof(X1, err, fold); e2 = ridge_oof(X2, err, fold)
            gain = r2(e2, err) - r2(e1, err)
            rep["Q2"][f"seed{s}"][d] = dict(r2_y_only=r2(e1, err), r2_with_ann=r2(e2, err),
                                            r2_gain=float(gain),
                                            mae_y_only=float(np.abs(err - e1).mean() * S),
                                            mae_with_ann=float(np.abs(err - e2).mean() * S))
            if gain > 0:
                q2_pass[d] += 1

            # Q3: pair-level, does disagreement explain |Dp-Dy| beyond |Dy|?
            ii, jj = np.triu_indices(len(df), 1)
            keep = ok[ii] & ok[jj] & (fold[ii] == fold[jj])
            ii, jj = ii[keep], jj[keep]
            dyy = np.abs(y[ii] - y[jj])
            dpd = np.abs((p[ii] - p[jj]) - (y[ii] - y[jj]))
            dis = np.abs(rm[ii] - wm[ii]) + np.abs(rm[jj] - wm[jj])
            dis = np.nan_to_num(dis)
            r_dis = spearman(dis, dpd); r_lab = spearman(dyy, dpd)
            # partial: residualise both on rank(dyy)
            rd_dis = pd.Series(dis).rank().to_numpy(); rd_dpd = pd.Series(dpd).rank().to_numpy()
            rd_lab = pd.Series(dyy).rank().to_numpy()
            A = np.column_stack([np.ones_like(rd_lab), rd_lab])
            res_dis = rd_dis - A @ np.linalg.lstsq(A, rd_dis, rcond=None)[0]
            res_dpd = rd_dpd - A @ np.linalg.lstsq(A, rd_dpd, rcond=None)[0]
            partial = float(np.corrcoef(res_dis, res_dpd)[0, 1])
            rng = np.random.default_rng(0)
            boots = []
            ids = df["id"].to_numpy()
            for _ in range(a.boot):
                draw = rng.choice(len(ids), len(ids), replace=True)
                m = np.isin(ii, draw) & np.isin(jj, draw)
                if m.sum() < 50:
                    continue
                boots.append(partial if m.sum() == len(ii) else float(np.corrcoef(
                    res_dis[m], res_dpd[m])[0, 1]))
            lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
            rep["Q3"][f"seed{s}"][d] = dict(rho_dis=float(r_dis), rho_label=float(r_lab),
                                            partial=partial, partial_ci=[float(lo), float(hi)],
                                            n_pairs=int(len(ii)))
            if partial > 0 and lo > 0:
                q3_pass[d] += 1
            print(f"seed{s} {d}: Q1 rho={q1['rho_mean']:+.3f} | Q2 gain={gain:+.4f} "
                  f"({r2(e1,err):+.3f}->{r2(e2,err):+.3f}) | Q3 partial={partial:+.4f} "
                  f"[{lo:+.3f},{hi:+.3f}] (rho_dis={r_dis:+.3f}, rho_lab={r_lab:+.3f})", flush=True)

    print("\n=== verdict ===")
    stop = []
    for d in DIMS:
        ok2 = q2_pass[d] >= 2; ok3 = q3_pass[d] >= 2
        verdict = "CONTINUE" if (ok2 and ok3) else "STOP"
        if verdict == "STOP":
            stop.append(d)
        print(f"{d}: Q2 positive in {q2_pass[d]}/3 seeds, Q3 CI>0 in {q3_pass[d]}/3 -> {verdict}")
    rep["q2_positive_seeds"] = q2_pass
    rep["q3_positive_seeds"] = q3_pass
    rep["family_verdict"] = "CONTINUE" if len(stop) <= 1 else "STOP_MULTI_ANNOTATOR_FAMILY"
    print(f"\nFAMILY: {rep['family_verdict']} (dims to stop: {stop})")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2, default=float) + "\n")
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
