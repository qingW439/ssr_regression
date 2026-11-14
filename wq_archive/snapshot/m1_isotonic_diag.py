import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.isotonic import IsotonicRegression

ROOT = Path("/root/autodl-tmp/rankup_project")
R = ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1"
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
DIMS = ["V", "A", "D"]


def encode(model, tok, texts, bs=32):
    out = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128,
                    return_tensors="pt")
            b = {k: v.cuda() for k, v in b.items()}
            h = model.encoder(**b, return_dict=True).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1)
            out.append(((h * m).sum(1) / m.sum(1).clamp_min(1)).float().cpu().numpy())
    return np.concatenate(out)


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, x = Y[:, i], P[:, i]
        mae = float(np.abs(x - y).mean() * 4)
        r = float(np.corrcoef(x, y)[0, 1])
        mx, my = x.mean(), y.mean(); vx, vy = x.var(), y.var()
        c = float(2 * ((x - mx) * (y - my)).mean() / (vx + vy + (mx - my) ** 2 + 1e-12))
        rr = float(1 - ((y - x) ** 2).sum() / ((y - my) ** 2).sum())
        per[d] = {"mae": mae, "pearson": r, "ccc": c, "r2": rr,
                  "sd_ratio": float(x.std() / (y.std() + 1e-12))}
    return {"mae": float(np.mean([v["mae"] for v in per.values()])),
            "pearson": float(np.mean([v["pearson"] for v in per.values()])),
            "ccc": float(np.mean([v["ccc"] for v in per.values()])),
            "r2": float(np.mean([v["r2"] for v in per.values()])),
            "sd_ratio": float(np.mean([v["sd_ratio"] for v in per.values()])),
            "per_dim": per}


def main():
    import sys
    sys.path.insert(0, str(ROOT / "Semi-Supervised-Regression-comp2"))
    from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    rows = []
    skipped = []
    for seed in (0, 1, 2):
        lb = pd.read_parquet(DATA / f"lb500_s{seed}/train_lb.parquet")
        man = json.loads((ROOT / f"Semi-Supervised-Regression-avrrc/outputs/p0{'' if seed == 0 else '_s' + str(seed)}/fold_manifest.json").read_text())
        for fold in range(5):
            ck = R / f"off_b3_seed{seed}_fold{fold}/base.pth"
            if not ck.exists():
                skipped.append(f"seed{seed}_fold{fold}")
                continue
            model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).cuda()
            model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"])
            hold = set(man["fold_ids"][str(fold)])
            tr = lb[~lb["id"].isin(hold)].reset_index(drop=True)
            ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
            Xtr = encode(model, tok, tr["text"].tolist())
            Xho = encode(model, tok, ho["text"].tolist())
            with torch.inference_mode():
                btr = tok(tr["text"].tolist(), padding=True, truncation=True, max_length=128, return_tensors="pt")
                bho = tok(ho["text"].tolist(), padding=True, truncation=True, max_length=128, return_tensors="pt")
                Ptr = model(**{k: v.cuda() for k, v in btr.items()}).float().cpu().numpy()
                Pho = model(**{k: v.cuda() for k, v in bho.items()}).float().cpu().numpy()
            Ytr = tr[["V_norm", "A_norm", "D_norm"]].to_numpy()
            Yho = ho[["V_norm", "A_norm", "D_norm"]].to_numpy()
            Piso = np.zeros_like(Pho)
            for d in range(3):
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                iso.fit(Ptr[:, d], Ytr[:, d])
                Piso[:, d] = iso.predict(Pho[:, d])
            rows.append({"seed": seed, "fold": fold, "n": len(Yho),
                         "raw": metrics(Yho, Pho), "iso": metrics(Yho, Piso)})
    # aggregate
    out = {"folds": rows, "skipped": skipped}
    for key in ("raw", "iso"):
        for metric in ("mae", "pearson", "ccc", "r2", "sd_ratio"):
            vals = [r[key][metric] for r in rows]
            out[f"{key}_{metric}_mean"] = float(np.mean(vals))
            out[f"{key}_{metric}_sd"] = float(np.std(vals, ddof=1))
    (ROOT / "m1_isotonic_diag.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "folds"}, indent=2))
    print("folds", len(rows), "skipped", skipped)


if __name__ == "__main__":
    main()
