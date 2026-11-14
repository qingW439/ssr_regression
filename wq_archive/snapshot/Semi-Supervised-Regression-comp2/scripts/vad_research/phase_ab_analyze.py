#!/usr/bin/env python3
"""Phase A/B analysis: PLQ arms and the JACF-free ACLDP arms, against the matched E1 control.

Reuses the metric helpers of five_arm_analyze so the definitions are identical.
Every contrast is paired by sample inside the same seed/fold and bootstrapped.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

from scripts.vad_research.five_arm_analyze import boot_ci, lde, macro, metrics

DIMS = ("V", "A", "D")
SCALE = 4.0


def load_arm(root, s, f, rel, cols=("raw_V", "raw_A", "raw_D")):
    d = root / "outputs" / "strong_b1600" / f"seed{s}_fold{f}" / rel
    p = d / "oof_predictions.parquet"
    if not p.exists():
        return None, None
    t = pd.read_parquet(p)
    return t.set_index("id"), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--arms", default="plq_m500,plq_m1500,plq_m4000,acldp_no_jacf,acldp_no_jacf_shuf")
    ap.add_argument("--out", type=Path, default=Path("outputs/audit_e0/phase_ab.json"))
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    arms = [x for x in a.arms.split(",") if x]

    res = {"arms": {}, "contrasts": {}}
    frames = {}
    for s in seeds:
        for f in range(5):
            ref, refdir = load_arm(a.root, s, f, "sup96")
            if ref is None:
                continue
            base_ids = ref.index
            Y = ref[["y_V", "y_A", "y_D"]].to_numpy(float)
            feats_p = None
            for cand in (Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc")
                         / "outputs" / "oof" / f"fold{f}" / "features_holdout_p1.npy",
                         a.root / "outputs" / f"oof_seed{s}" / f"fold{f}" / "features_holdout_p1.npy"):
                if cand.exists():
                    feats_p = np.load(cand); break
            frames.setdefault((s, "E1_sup96"), []).append(
                dict(ids=base_ids.tolist(), y=Y, p=ref[["raw_V", "raw_A", "raw_D"]].to_numpy(float),
                     feats=feats_p))
            for arm in arms:
                t, _ = load_arm(a.root, s, f, arm)
                if t is None:
                    continue
                t = t.loc[base_ids]
                frames.setdefault((s, arm), []).append(
                    dict(ids=base_ids.tolist(), y=Y,
                         p=t[["raw_V", "raw_A", "raw_D"]].to_numpy(float), feats=feats_p))

    # E1 must be re-scored on exactly the folds where each arm exists, otherwise the two
    # columns come from different sample sets and every delta is meaningless.
    for s in seeds:
        base_parts = frames.get((s, "E1_sup96"), [])
        if not base_parts:
            continue
        for arm in arms:
            parts_a = frames.get((s, arm), [])
            if not parts_a:
                continue
            n_folds = len(parts_a)
            parts_b = base_parts[:n_folds]
            assert len(parts_b) == n_folds
            for name, parts in (("E1_sup96", parts_b), (arm, parts_a)):
                P = np.vstack([x["p"] for x in parts]); Y = np.vstack([x["y"] for x in parts])
                m = macro(P, Y)
                m["per_dim"] = {DIMS[i]: metrics(P[:, i], Y[:, i]) for i in range(3)}
                m["n"] = int(len(P)); m["n_folds"] = n_folds
                f_ok = [x for x in parts if x["feats"] is not None]
                if f_ok:
                    m["lde"] = float(np.mean([lde(x["p"], x["y"], x["feats"]) for x in f_ok]))
                res["arms"].setdefault(f"seed{s}", {})[name] = m
        print(f"seed{s} {arm:22s} n={m['n']} MAE={m['mae']:.5f} r={m['pearson']:.4f} "
              f"CCC={m['ccc']:.4f} R2={m['r2']:.4f} sd={m['sd_ratio']:.4f}"
              + (f" lde={m['lde']:.5f}" if "lde" in m else ""), flush=True)

    print("\n=== paired contrasts vs E1 (negative MAE delta = arm better) ===")
    for s in seeds:
        if f"seed{s}" not in res["arms"] or "E1_sup96" not in res["arms"][f"seed{s}"]:
            continue
        base = frames[(s, "E1_sup96")]
        for arm in arms:
            if (s, arm) not in frames:
                continue
            e_a, e_b = [], []
            for xb, xa in zip(base, frames[(s, arm)]):
                assert xb["ids"] == xa["ids"]
                e_b.append(np.abs(xb["p"] - xb["y"]).mean(1) * SCALE)
                e_a.append(np.abs(xa["p"] - xa["y"]).mean(1) * SCALE)
            d = np.concatenate(e_a) - np.concatenate(e_b)
            lo, hi = boot_ci(d)
            ma = res["arms"][f"seed{s}"][arm]; mb = res["arms"][f"seed{s}"]["E1_sup96"]
            res["contrasts"].setdefault(arm, {})[f"seed{s}"] = dict(
                d_mae=float(d.mean()), ci95=[lo, hi],
                d_ccc=ma["ccc"] - mb["ccc"], d_r2=ma["r2"] - mb["r2"],
                d_pearson=ma["pearson"] - mb["pearson"],
                d_lde=(ma.get("lde", np.nan) - mb.get("lde", np.nan)))
            print(f"seed{s} {arm:22s} dMAE={d.mean():+.5f} [{lo:+.5f},{hi:+.5f}] "
                  f"dCCC={ma['ccc']-mb['ccc']:+.4f} dR2={ma['r2']-mb['r2']:+.4f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
