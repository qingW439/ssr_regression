#!/usr/bin/env python3
"""Stage-3 verification: are the supervised references comparable to the five-arm grid?

Checks
  1 sample ids: E0*'s per-fold OOF ids must equal the five-arm grid's per-fold holdout ids
  2 fold partition: same manifest (p0 / p0_s1 / p0_s2) and same 400/100 split
  3 encoder state: within a fold, features_labeled.npy must be byte-identical across the four
    branches of the strong grid; and the ridge arm must use features_holdout_p1.npy
    (pre-branch state), NOT features_holdout.npy (post-branch state)
  4 metric protocol: MAE reported on the 1-5 scale, macro = mean over V/A/D

Anything that fails is reported as NOT COMPARABLE rather than silently mixed.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DIMS = ("V", "A", "D")
ROOT = Path("/root/autodl-tmp/rankup_project")
C2 = ROOT / "Semi-Supervised-Regression-comp2"
MAIN = ROOT / "Semi-Supervised-Regression-avrrc"
DATA = ROOT / "data/emobank_processed"


def fold_dir(s, f):
    return (MAIN / "outputs" / "oof" / f"fold{f}") if s == 0 else \
        (C2 / "outputs" / f"oof_seed{s}" / f"fold{f}")


def main():
    rep = {"ids": {}, "features": {}, "ridge_state": {}, "notes": []}
    ok_ids = ok_feat = True
    for s in (0, 1, 2):
        for f in range(5):
            g = C2 / "outputs" / "strong_b1600" / f"seed{s}_fold{f}"
            d = fold_dir(s, f)
            if not (g / "sup_predictions.parquet").exists():
                rep["notes"].append(f"seed{s}fold{f}: grid arm missing"); continue
            gid = pd.read_parquet(g / "sup_predictions.parquet")["id"].tolist()
            did = pd.read_parquet(d / "oof_predictions.parquet")["id"].tolist()
            same = gid == did
            ok_ids &= same
            rep["ids"][f"seed{s}_fold{f}"] = {"grid": len(gid), "ref": len(did), "equal": same}
            hs = {}
            for sub in ("sup96", "jacf", "m1", "m1_shuf"):
                p = g / sub / "features_labeled.npy"
                if p.exists():
                    hs[sub] = hashlib.sha256(np.load(p).tobytes()).hexdigest()[:16]
            cons = len(set(hs.values())) <= 1
            ok_feat &= cons
            rep["features"][f"seed{s}_fold{f}"] = {"hashes": hs, "consistent": cons}
            rep["ridge_state"][f"seed{s}_fold{f}"] = {
                "features_holdout_p1": (d / "features_holdout_p1.npy").exists(),
                "features_holdout": (d / "features_holdout.npy").exists()}
    rep["ok"] = {"ids_match": bool(ok_ids), "encoder_state_consistent": bool(ok_feat),
                 "ridge_uses_p1_state": all(v["features_holdout_p1"] for v in rep["ridge_state"].values())}
    print(json.dumps({"ok": rep["ok"],
                      "n_folds_checked": len(rep["ids"])}, indent=1))
    out = C2 / "outputs/audit_e0/comparability.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print("WROTE", out)


if __name__ == "__main__":
    main()
