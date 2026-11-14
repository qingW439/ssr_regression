#!/usr/bin/env python3
"""Five-arm strong-base audit: full attribution table with paired CIs.

Arms (all share one base checkpoint per fold, strict 5-fold OOF, 3 seeds):
  E0 base   : E0* supervised recipe (1600 steps, lr 1e-4, bs 64)
  E1 sup96  : E0 + 96 further supervised steps           (lambda_u = 0)
  E2 jacf   : E0 + 96 JACF steps                        (lambda_u = 1, no diff term)
  E3 m1     : E0 + 96 JACF steps + ACLDP(ridge ref)
  E4 m1shuf : E3 with the difference reference shuffled  (negative control)

Paired contrasts required by the task book:
  E1-E0 (supervised continuation gain)   E2-E1 (JACF independent gain)
  E3-E2 (ACLDP independent gain)         E3-E1 (full M1 vs matched supervised control)
  E3-E0 (full M1 vs the strong base)     E4-E3 (negative control)

Metrics: macro MAE / CCC / R2 / Pearson, per-dimension MAE/CCC/R2, SD ratio,
and a fixed-geometry Local Difference Error (LDE, k=5 over the holdout samples).
Every contrast is computed per seed with a paired bootstrap CI (10 000 resamples over the
500 OOF samples) plus a pooled CI over all 1 500 samples (labelled as pooled).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DIMS = ("V", "A", "D")
SCALE = 4.0
ARMS = ("E0_base", "E1_sup96", "E2_jacf", "E3_m1", "E4_m1shuf")


def metrics(p, y):
    mp, my = p.mean(), y.mean()
    vp, vy = p.var(), y.var()
    cov = ((p - mp) * (y - my)).mean()
    return dict(mae=float(np.abs(p - y).mean() * SCALE),
                rmse=float(np.sqrt(((p - y) ** 2).mean()) * SCALE),
                pearson=float(cov / np.sqrt(vp * vy)),
                srcc=float(pd.Series(p).corr(pd.Series(y), method="spearman")),
                sd_ratio=float(np.sqrt(vp / vy)),
                ccc=float(2 * cov / (vp + vy + (mp - my) ** 2)),
                r2=float(1 - ((p - y) ** 2).mean() / vy))


def macro(p, y):
    m = {k: float(np.mean([metrics(p[:, i], y[:, i])[k] for i in range(3)]))
         for k in ("mae", "rmse", "pearson", "srcc", "sd_ratio", "ccc", "r2")}
    m["rho"] = m["pearson"] * m["sd_ratio"]
    return m


def lde(p, y, feats, k=5):
    """Local Difference Error: mean |(p_i-p_j) - (y_i-y_j)| over each point's k NN."""
    f = feats / np.clip(np.linalg.norm(feats, axis=1, keepdims=True), 1e-8, None)
    sim = f @ f.T
    np.fill_diagonal(sim, -np.inf)
    idx = np.argpartition(-sim, k, axis=1)[:, :k]
    diffs_p = p[idx] - p[:, None, :]
    diffs_y = y[idx] - y[:, None, :]
    return float(np.abs(diffs_p - diffs_y).mean() * SCALE)


def boot_ci(d, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    return tuple(float(x) for x in np.percentile(d[idx].mean(1), [2.5, 97.5]))


def load_arms(root, data_root, mainline):
    arms = {}
    for s in (0, 1, 2):
        lb = pd.read_parquet(data_root / f"lb500_s{s}" / "train_lb.parquet").set_index("id")
        for f in range(5):
            d = root / "outputs" / "strong_b1600" / f"seed{s}_fold{f}"
            if not d.exists():
                continue
            base_p = d / "sup_predictions.parquet"
            if not base_p.exists():
                continue
            b = pd.read_parquet(base_p)
            rec = {f"seed{s}": {}}
            ref = b.set_index("id")
            feats = None
            for src in ("mainline", "seeds"):
                cand = ((mainline / "outputs" / "oof" / f"fold{f}") if s == 0 else
                        (root / "outputs" / f"oof_seed{s}" / f"fold{f}")) / "features_holdout_p1.npy"
                if cand.exists():
                    feats = np.load(cand)
                    break
            y = ref[["y_V", "y_A", "y_D"]].to_numpy(float)
            arms.setdefault(f"seed{s}", {})[f] = {
                "ids": ref.index.tolist(), "y": y, "feats": feats,
                "E0_base": ref[["p_V", "p_A", "p_D"]].to_numpy(float)}
            for name, sub in (("E1_sup96", "sup96"), ("E2_jacf", "jacf"),
                              ("E3_m1", "m1"), ("E4_m1shuf", "m1_shuf")):
                q = d / sub / "oof_predictions.parquet"
                if not q.exists():
                    continue
                t = pd.read_parquet(q).set_index("id").loc[ref.index]
                assert np.allclose(t[["y_V", "y_A", "y_D"]].to_numpy(float), y, atol=1e-6)
                arms[f"seed{s}"][f][name] = t[["raw_V", "raw_A", "raw_D"]].to_numpy(float)
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--data-root", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/data/emobank_processed"))
    ap.add_argument("--mainline", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc"))
    ap.add_argument("--out", type=Path, default=Path("outputs/audit_e0/five_arm.json"))
    a = ap.parse_args()

    arms = load_arms(a.root, a.data_root, a.mainline)
    # ---- integrity: the four branches of a fold must start from ONE encoder state
    integrity = {}
    for s in (0, 1, 2):
        for f in arms.get(f"seed{s}", {}):
            d = a.root / "outputs" / "strong_b1600" / f"seed{s}_fold{f}"
            hashes = {}
            for sub in ("sup96", "jacf", "m1", "m1_shuf"):
                p = d / sub / "features_labeled.npy"
                if p.exists():
                    hashes[sub] = hashlib.sha256(np.load(p).tobytes()).hexdigest()[:16]
            integrity[f"seed{s}_fold{f}"] = {"hashes": hashes,
                                             "consistent": len(set(hashes.values())) <= 1}
    bad = [k for k, v in integrity.items() if not v["consistent"]]
    print(f"encoder-state consistency: {len(integrity)-len(bad)}/{len(integrity)} folds OK"
          + (f"  BAD={bad}" if bad else ""))

    # ---- per-arm metrics, per seed
    rows = {}
    for s in (0, 1, 2):
        per_arm = {}
        if f"seed{s}" not in arms:
            continue
        for arm in ARMS:
            P = np.zeros((0, 3)); Y = np.zeros((0, 3)); fold_lde = []
            for f, rec in sorted(arms[f"seed{s}"].items()):
                if arm not in rec:
                    continue
                P = np.vstack([P, rec[arm]])
                Y = np.vstack([Y, rec["y"]])
                if rec["feats"] is not None:
                    # LDE is computed strictly inside one fold's holdout set, then averaged
                    fold_lde.append(lde(rec[arm], rec["y"], rec["feats"]))
            if len(P) == 0:
                continue
            m = macro(P, Y)
            m["per_dim"] = {DIMS[i]: metrics(P[:, i], Y[:, i]) for i in range(3)}
            m["n"] = int(len(P))
            if fold_lde:
                m["lde"] = float(np.mean(fold_lde))
            per_arm[arm] = dict(metrics=m)
            print(f"seed{s} {arm:10s} n={len(P)} MAE={m['mae']:.5f} r={m['pearson']:.4f} "
                  f"CCC={m['ccc']:.4f} R2={m['r2']:.4f} sd={m['sd_ratio']:.4f}"
                  + (f" lde={m['lde']:.5f}" if "lde" in m else ""), flush=True)
        rows[f"seed{s}"] = per_arm

    # ---- three-seed means
    summary = {}
    for arm in ARMS:
        vals = [rows[f"seed{s}"][arm]["metrics"] for s in (0, 1, 2)
                if arm in rows.get(f"seed{s}", {})]
        if len(vals) == 0:
            continue
        partial = len(vals) < 3
        mean = {k: float(np.mean([v[k] for v in vals])) for k in
                ("mae", "pearson", "sd_ratio", "ccc", "r2", "rho")}
        sd = {k: float(np.std([v[k] for v in vals])) for k in ("mae", "ccc", "r2")}
        if "lde" in vals[0]:
            mean["lde"] = float(np.mean([v["lde"] for v in vals]))
        summary[arm] = dict(mean=mean, sd=sd, n_seeds=len(vals), partial=partial)
        print(f"{arm:10s}{'*' if partial else ' '} MAE={mean['mae']:.5f}±{sd['mae']:.5f} r={mean['pearson']:.4f} "
              f"sd={mean['sd_ratio']:.4f} CCC={mean['ccc']:.4f}±{sd['ccc']:.4f} "
              f"R2={mean['r2']:.4f}±{sd['r2']:.4f}"
              + (f" LDE={mean['lde']:.5f}" if "lde" in mean else ""))

    # ---- paired contrasts
    contrasts = [("E1_sup96", "E0_base"), ("E2_jacf", "E1_sup96"), ("E3_m1", "E2_jacf"),
                 ("E3_m1", "E1_sup96"), ("E3_m1", "E0_base"), ("E4_m1shuf", "E3_m1")]
    out_c = {}
    for hi, lo in contrasts:
        name = f"{hi}_minus_{lo}"
        if hi not in summary or lo not in summary:
            continue
        per_seed = {}
        pooled_d = {k: [] for k in ("mae", "ccc", "r2")}
        for s in (0, 1, 2):
            if hi not in rows.get(f"seed{s}", {}) or lo not in rows.get(f"seed{s}", {}):
                continue
            Ph, Yh, Pl = [], [], []
            for f, rec in sorted(arms[f"seed{s}"].items()):
                if hi in rec and lo in rec:
                    Ph.append(rec[hi]); Pl.append(rec[lo]); Yh.append(rec["y"])
            Ph, Pl, Yh = np.vstack(Ph), np.vstack(Pl), np.vstack(Yh)
            e_hi = np.abs(Ph - Yh).mean(1) * SCALE
            e_lo = np.abs(Pl - Yh).mean(1) * SCALE
            d = e_hi - e_lo
            lo_, hi_ = boot_ci(d)
            per_seed[f"seed{s}"] = dict(d_mae=float(d.mean()), ci95=[lo_, hi_], n=len(d))
            pooled_d["mae"].append(d)
        if pooled_d["mae"]:
            alld = np.concatenate(pooled_d["mae"])
            lo_, hi_ = boot_ci(alld, seed=7)
            out_c[name] = dict(per_seed=per_seed,
                               pooled=dict(d_mae=float(alld.mean()), ci95=[lo_, hi_], n=len(alld)),
                               mean_metrics=dict(
                                   d_mae=summary[hi]["mean"]["mae"] - summary[lo]["mean"]["mae"],
                                   d_ccc=summary[hi]["mean"]["ccc"] - summary[lo]["mean"]["ccc"],
                                   d_r2=summary[hi]["mean"]["r2"] - summary[lo]["mean"]["r2"]))
    print("\n=== paired contrasts (MAE, 1-5 scale; negative = first arm better) ===")
    for k, v in out_c.items():
        ps = " ".join(f"{k2[-1]}:{v2['d_mae']:+.5f}[{v2['ci95'][0]:+.5f},{v2['ci95'][1]:+.5f}]"
                      for k2, v2 in v["per_seed"].items())
        print(f"{k:22s} pooled={v['pooled']['d_mae']:+.5f} "
              f"[{v['pooled']['ci95'][0]:+.5f},{v['pooled']['ci95'][1]:+.5f}]  {ps}")
        mm = v["mean_metrics"]
        print(f"{'':22s} dCCC={mm['d_ccc']:+.4f} dR2={mm['d_r2']:+.4f}")

    out = {"arms": rows, "summary": summary, "contrasts": out_c,
           "integrity": integrity,
           "note": ("all arms share one base checkpoint per fold; E1 isolates extra supervised "
                    "steps, E2-E1 isolates the JACF unlabeled term, E3-E2 isolates ACLDP, "
                    "E3-E1 is the full-M1-vs-matched-control contrast, E4-E3 is the negative control")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
