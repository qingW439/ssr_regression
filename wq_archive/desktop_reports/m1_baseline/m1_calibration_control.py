import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold

ROOT = Path("/root/autodl-tmp/rankup_project")
R = ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1"
REPRO = R / "calib_repro"
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
AV = ROOT / "Semi-Supervised-Regression-avrrc/outputs"
DIMS = ["V", "A", "D"]
METHODS = {"S": "off_b2", "R": "off_b3", "R_full": "off_b3rda"}


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, x = Y[:, i], P[:, i]
        per[d] = {
            "mae": float(np.abs(x - y).mean() * 4),
            "pearson": float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-12 else 0.0,
            "ccc": float(2 * ((x - x.mean()) * (y - y.mean())).mean() /
                         (x.var() + y.var() + (x.mean() - y.mean()) ** 2 + 1e-12)),
            "r2": float(1 - ((y - x) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "sd_ratio": float(x.std() / (y.std() + 1e-12)),
        }
    return {"mae": float(np.mean([v["mae"] for v in per.values()])),
            "pearson": float(np.mean([v["pearson"] for v in per.values()])),
            "ccc": float(np.mean([v["ccc"] for v in per.values()])),
            "r2": float(np.mean([v["r2"] for v in per.values()])),
            "sd_ratio": float(np.mean([v["sd_ratio"] for v in per.values()])),
            "per_dim": per}


def bins(Y, P):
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
    import sys
    sys.path.insert(0, str(ROOT / "Semi-Supervised-Regression-comp2"))
    from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    rows = []
    comparisons = []
    for method, prefix in METHODS.items():
        for seed in (0, 1, 2):
            lb = pd.read_parquet(DATA / f"lb500_s{seed}/train_lb.parquet")
            man = json.loads((AV / ("p0" if seed == 0 else f"p0_s{seed}") / "fold_manifest.json").read_text())
            for fold in range(5):
                official = R / f"{prefix}_seed{seed}_fold{fold}/base.pth"
                repro = REPRO / f"{prefix}_seed{seed}_fold{fold}/base.pth"
                ck = official if official.exists() else repro
                if not ck.exists():
                    rows.append({"method": method, "seed": seed, "fold": fold, "status": "NO_CKPT"})
                    continue
                model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).cuda()
                model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"])
                model.eval()
                hold = set(man["fold_ids"][str(fold)])
                tr = lb[~lb["id"].isin(hold)].reset_index(drop=True)
                ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
                with torch.inference_mode():
                    def pred(df):
                        b = tok(df["text"].tolist(), padding=True, truncation=True,
                                max_length=128, return_tensors="pt")
                        b = {k: v.cuda() for k, v in b.items()}
                        return model(**b).float().cpu().numpy()
                    Ptr, Pho = pred(tr), pred(ho)
                Ytr = tr[["V_norm", "A_norm", "D_norm"]].to_numpy()
                Yho = ho[["V_norm", "A_norm", "D_norm"]].to_numpy()
                Piso = np.zeros_like(Pho)
                Pin = np.zeros_like(Ptr)
                for d in range(3):
                    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                    iso.fit(Ptr[:, d], Ytr[:, d])
                    Piso[:, d] = iso.predict(Pho[:, d])
                    # cross-fitted inner calibration for the 400 train rows
                    kf = KFold(4, shuffle=True, random_state=20261111 + fold)
                    for a, b in kf.split(Ptr):
                        inner = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                        inner.fit(Ptr[a, d], Ytr[a, d])
                        Pin[b, d] = inner.predict(Ptr[b, d])
                # compare rebuilt/official holdout to the frozen OOF prediction
                oof = pd.read_parquet(R / f"{prefix}_seed{seed}_fold{fold}/sup96/oof_predictions.parquet")
                Poff = oof[["raw_V", "raw_A", "raw_D"]].to_numpy()
                # IDs order in OOF is manifest order; align by id
                id_to_row = {str(i): j for j, i in enumerate(oof["id"].astype(str))}
                order = [id_to_row[str(i)] for i in ho["id"].astype(str)]
                Poff = Poff[order]
                diff = np.abs(Pho - Poff)
                rows.append({
                    "method": method, "seed": seed, "fold": fold, "status": "OK",
                    "ckpt": "repro" if ck == repro else "official",
                    "raw": metrics(Yho, Pho), "iso": metrics(Yho, Piso),
                    "trainfit": metrics(Ytr, Pin),
                    "bins_raw": bins(Yho, Pho), "bins_iso": bins(Yho, Piso),
                    "recomputed_vs_official_max": float(diff.max()),
                    "recomputed_vs_official_mae": float(diff.mean() * 4),
                })

    # summary by method
    summary = {}
    for method in METHODS:
        ok = [r for r in rows if r["method"] == method and r["status"] == "OK"]
        if not ok:
            continue
        summary[method] = {"n_folds": len(ok)}
        for arm in ("raw", "iso"):
            for k in ("mae", "pearson", "ccc", "r2", "sd_ratio"):
                vals = [r[arm][k] for r in ok]
                summary[method][f"{arm}_{k}_mean"] = float(np.mean(vals))
                summary[method][f"{arm}_{k}_sd"] = float(np.std(vals, ddof=1))
        # per-dim iso vs raw
        summary[method]["bins_raw"] = {}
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
        summary[method]["per_dim"] = {}
        for d in DIMS:
            summary[method]["per_dim"][d] = {
                "raw_mae": float(np.mean([r["raw"]["per_dim"][d]["mae"] for r in ok])),
                "iso_mae": float(np.mean([r["iso"]["per_dim"][d]["mae"] for r in ok])),
                "raw_ccc": float(np.mean([r["raw"]["per_dim"][d]["ccc"] for r in ok])),
                "iso_ccc": float(np.mean([r["iso"]["per_dim"][d]["ccc"] for r in ok])),
            }
    out = {"summary": summary, "folds": rows}
    (ROOT / "m1_calibration_control.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("rows", len(rows))


if __name__ == "__main__":
    main()
