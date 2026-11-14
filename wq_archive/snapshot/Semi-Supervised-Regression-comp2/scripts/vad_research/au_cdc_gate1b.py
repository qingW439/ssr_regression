#!/usr/bin/env python3
"""Gate 1 (corrected): weighted LS scale calibration of predicted pair differences,
using annotator uncertainty, with text-level cluster bootstrap and three estimators.

Design (as pre-registered by the supervisor):
  * outer 5 folds; a_d is fitted ONLY on pairs inside the 4 outer-training folds and applied
    to the 5th (held-out) fold's pairs; the held-out fold's labels never enter the fit
  * weighted LS with ridge toward 1:
        a* = max(0, (sum w x t + lam * sum w) / (sum w x^2 + lam * sum w))
    lam is chosen by an INNER split (fit on 3 folds, evaluate on the 4th, cycle) - never on
    the outer holdout
  * three estimates reported: uncalibrated, weighted LS, weighted Huber (robust control)
  * cluster bootstrap resamples TEXTS (not pairs), because one text appears in many pairs
  * Pearson is reported as an absolute level and is NOT used as an independent gain criterion
    (positive rescaling leaves Pearson unchanged by construction)

Caveat recorded in the output: the pair predictions come from the existing 500-sample OOF
models (each sample predicted by a model trained on the other 400). Those models did see the
held-out fold's labels during *training*, though never in the calibration objective. A fully
nested inner-cross-fitting variant would need 20 extra trainings per seed and is listed as the
next step if Gate 1 passes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DIMS = ("V", "A", "D")
SCALE = 4.0
ROOT = Path("/root/autodl-tmp/rankup_project")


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
            out[d].append((nr * sr ** 2 + nw * sw ** 2) / (nr + nw) ** 2 if (nr + nw) > 0 else np.nan)
    return {d: np.nan_to_num(np.array(v, float), nan=np.nanmedian(np.array(v, float))) for d, v in out.items()}


def ls_fit(x, t, w, lam):
    num = np.sum(w * x * t) + lam * np.sum(w)
    den = np.sum(w * x * x) + lam * np.sum(w)
    return float(max(0.0, num / max(den, 1e-12)))


def hub(r, dlt=1.0):
    a = np.abs(r)
    return np.where(a <= dlt, 0.5 * r * r, dlt * (a - 0.5 * dlt))


def huber_fit(x, t, w, lam):
    best, be = 1.0, np.inf
    for cand in np.linspace(0.2, 8.0, 391):
        r = cand * x - t
        e = float(np.average(hub(r), weights=w) + lam * (cand - 1.0) ** 2)
        if e < be:
            best, be = float(cand), e
    return best


def pair_metrics(dp, dy, w):
    w = w / w.mean()
    return dict(mae=float(np.average(np.abs(dp - dy), weights=w) * SCALE),
                pearson=float(np.corrcoef(dp, dy)[0, 1]) if dp.std() > 0 else 0.0,
                scale=float(np.average(dp * dy, weights=w) / max(np.average(dy * dy, weights=w), 1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--out", type=Path, default=Path("outputs/audit_e0/au_cdc_gate1b.json"))
    a = ap.parse_args()
    rep = {"per_seed": {}, "caveat": "OOF models saw held-out labels during their own training; "
                                     "calibration objective never uses them"}
    summary = {d: [] for d in DIMS}
    for s in (0, 1, 2):
        rows = []
        for f in range(5):
            p = a.root / "outputs/simcse_e0" / f"seed{s}_fold{f}" / "sup96" / "oof_predictions.parquet"
            if p.exists():
                t = pd.read_parquet(p)
                rows.append(pd.DataFrame({"id": t["id"], "fold": f,
                                          **{f"y_{d}": t[f"y_{d}"] for d in DIMS},
                                          **{f"p_{d}": t[f"raw_{d}"] for d in DIMS}}))
        if len(rows) != 5:
            continue
        df = pd.concat(rows, ignore_index=True)
        U = annotator_var(df["id"].tolist())
        res = {}
        for d in DIMS:
            y = df[f"y_{d}"].to_numpy(); p = df[f"p_{d}"].to_numpy(); fold = df["fold"].to_numpy()
            lams = [1e-4, 1e-3, 1e-2, 1e-1]
            per_outer = []
            for fo in range(5):
                tr, te = fold != fo, fold == fo
                def prs(mask):
                    idx = np.where(mask)[0]
                    i, j = np.triu_indices(len(idx), 1)
                    return idx[i], idx[j]
                itr, jtr = prs(tr)
                x_tr = p[itr] - p[jtr]; t_tr = y[itr] - y[jtr]
                U_tr = U[d][itr] + U[d][jtr]
                w_tr = 1.0 / (U_tr + 1e-4); w_tr = w_tr / w_tr.mean()
                # inner selection of lam: hold out one inner fold at a time from the 4 training folds
                inner = [g for g in range(5) if g != fo]
                best_lam, best_err = lams[0], np.inf
                for lam in lams:
                    errs = []
                    for g in inner:
                        fit_m = np.isin(fold[itr], [h for h in inner if h != g])
                        ev_m = np.isin(fold[itr], [g])
                        if fit_m.sum() < 10 or ev_m.sum() < 5:
                            continue
                        aa = ls_fit(x_tr[fit_m], t_tr[fit_m], w_tr[fit_m], lam)
                        errs.append(float(np.average(np.abs(aa * x_tr[ev_m] - t_tr[ev_m]), weights=w_tr[ev_m])))
                    if errs and np.mean(errs) < best_err:
                        best_lam, best_err = lam, float(np.mean(errs))
                aa_ls = ls_fit(x_tr, t_tr, w_tr, best_lam)
                aa_hb = huber_fit(x_tr, t_tr, w_tr, best_lam)
                ite, jte = prs(te)
                x_te = p[ite] - p[jte]; t_te = y[ite] - y[jte]
                w_te = 1.0 / (U[d][ite] + U[d][jte] + 1e-4); w_te = w_te / w_te.mean()
                per_outer.append(dict(lam=best_lam, a_ls=aa_ls, a_hb=aa_hb,
                                      raw=pair_metrics(x_te, t_te, w_te),
                                      ls=pair_metrics(aa_ls * x_te, t_te, w_te),
                                      hb=pair_metrics(aa_hb * x_te, t_te, w_te),
                                      ids_te=[df["id"].iloc[i] for i in ite], ite=ite, jte=jte,
                                      x_te=x_te, t_te=t_te, w_te=w_te))
            # cluster bootstrap over held-out texts
            all_ids = sorted({i for po in per_outer for i in po["ids_te"]})
            rng = np.random.default_rng(0)
            boots = {k: [] for k in ("raw", "ls", "hb")}
            for _ in range(a.boot):
                draw = set(rng.choice(all_ids, size=len(all_ids), replace=True))
                acc = {k: [] for k in ("raw", "ls", "hb")}
                for po in per_outer:
                    m = np.array([df["id"].iloc[i] in draw for i in po["ite"]])
                    if m.sum() < 5:
                        continue
                    for k, mult in (("raw", 1.0), ("ls", po["a_ls"]), ("hb", po["a_hb"])):
                        acc[k].append(pair_metrics(mult * po["x_te"][m], po["t_te"][m], po["w_te"][m])["mae"])
                for k in boots:
                    if acc[k]:
                        boots[k].append(float(np.mean(acc[k])))
            def ci(v):
                return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [np.nan, np.nan]
            agg = {}
            for k in ("raw", "ls", "hb"):
                maes = [po[k]["mae"] for po in per_outer]
                pears = [po[k]["pearson"] for po in per_outer]
                scales = [po[k]["scale"] for po in per_outer]
                agg[k] = dict(mae=float(np.mean(maes)), mae_ci=ci(boots[k]),
                              pearson_abs=float(np.mean(pears)), scale=float(np.mean(scales)))
            agg["a_ls_mean"] = float(np.mean([po["a_ls"] for po in per_outer]))
            agg["a_ls_sd"] = float(np.std([po["a_ls"] for po in per_outer]))
            agg["a_hb_mean"] = float(np.mean([po["a_hb"] for po in per_outer]))
            agg["n_pairs_eval"] = int(sum(len(po["x_te"]) for po in per_outer))
            res[d] = agg
            summary[d].append(agg)
            print(f"seed{s} {d}: a_LS={agg['a_ls_mean']:.2f}±{agg['a_ls_sd']:.2f} "
                  f"rawMAE={agg['raw']['mae']:.5f} LS={agg['ls']['mae']:.5f} "
                  f"(ci {agg['ls']['mae_ci'][0]:.5f},{agg['ls']['mae_ci'][1]:.5f}) "
                  f"Hb={agg['hb']['mae']:.5f} | scale {agg['raw']['scale']:.3f}→{agg['ls']['scale']:.3f}"
                  f" | r={agg['raw']['pearson_abs']:.4f}", flush=True)
        rep["per_seed"][f"seed{s}"] = res

    print("\n=== gate-1b summary (3-seed mean) ===")
    verdict = {}
    for d in DIMS:
        v = summary[d]
        if len(v) != 3:
            continue
        raw = np.mean([x["raw"]["mae"] for x in v]); ls = np.mean([x["ls"]["mae"] for x in v])
        a_ls = np.mean([x["a_ls_mean"] for x in v]); a_sd = np.mean([x["a_ls_sd"] for x in v])
        scale_r = np.mean([x["raw"]["scale"] for x in v]); scale_l = np.mean([x["ls"]["scale"] for x in v])
        verdict[d] = dict(raw_mae=float(raw), ls_mae=float(ls), gain=float(raw - ls),
                          a_ls=float(a_ls), a_sd=float(a_sd),
                          scale_raw=float(scale_r), scale_ls=float(scale_l),
                          pearson_abs=float(np.mean([x["raw"]["pearson_abs"] for x in v])))
        print(f"{d}: a_LS={a_ls:.2f}±{a_sd:.2f}  pairMAE {raw:.5f}→{ls:.5f} "
              f"(gain {raw-ls:+.5f})  scale {scale_r:.3f}→{scale_l:.3f}  |r|={verdict[d]['pearson_abs']:.4f}")
    passed = [d for d in verdict if verdict[d]["gain"] > 0 and verdict[d]["a_sd"] < 0.5]
    rep["gate1b"] = verdict
    rep["passed_dims"] = passed
    rep["level"] = "FULL_GO" if len(passed) == 3 else ("PARTIAL_GO" if len(passed) >= 2 else "NO-GO")
    print(f"\nGATE1b: passed={passed} level={rep['level']}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2, default=float) + "\n")
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
