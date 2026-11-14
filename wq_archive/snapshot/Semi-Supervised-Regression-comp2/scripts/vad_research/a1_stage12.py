#!/usr/bin/env python3
"""A1 stage 1+2: can annotator variance be PREDICTED from text, and does the predicted
uncertainty still predict the teacher's pair-difference error on held-out texts?

Stage 1  fit ridge  feature -> log annotator variance  (per V/A/D), nested OOF.
Stage 2  on the held-out fold, correlate predicted pair uncertainty (U_i + U_j) with the
         actual pair-difference error of the E1 (teacher) predictions vs true labels.
         Spearman rho with a TEXT-level cluster bootstrap CI.

Pass condition (pre-registered): per dimension, rho > 0 with the 95% cluster CI excluding 0
in at least 2 of 3 seeds.

No student training here. No dev, no test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc")
DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
PRE = "/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse"
DIMS = ("V", "A", "D")


def label_var(ids):
    rd = pd.read_csv(Path("/root/autodl-tmp/rankup_project/data/emobank_source/EmoBank/corpus/reader.csv")).set_index("id")
    wr = pd.read_csv(Path("/root/autodl-tmp/rankup_project/data/emobank_source/EmoBank/corpus/writer.csv")).set_index("id")
    out = {d: [] for d in DIMS}
    for k in ids:
        nr = float(rd.at[k, "N"]) if k in rd.index else 0.0
        nw = float(wr.at[k, "N"]) if k in wr.index else 0.0
        for d in DIMS:
            sr = float(rd.at[k, "std" + d]) if k in rd.index else 0.0
            sw = float(wr.at[k, "std" + d]) if k in wr.index else 0.0
            out[d].append((nr * sr ** 2 + nw * sw ** 2) / max((nr + nw) ** 2, 1e-9))
    return {d: np.array(v, float) for d, v in out.items()}


@torch.inference_mode()
def encode(texts, tok, model, dev, bs=64):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
        b = {k: v.to(dev) for k, v in b.items()}
        st = model(**b, return_dict=True).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
        out.append(F.normalize((st * m).sum(1) / m.sum(1).clamp_min(1), dim=-1).cpu())
    return torch.cat(out).numpy()


def ridge(Xtr, ytr, a=1.0):
    mu = Xtr.mean(0, keepdims=True); ym = ytr.mean()
    Xc = Xtr - mu
    w = np.linalg.solve(Xc.T @ Xc + a * np.eye(Xc.shape[1]), Xc.T @ (ytr - ym))
    return lambda X: (X - mu) @ w + ym


def spearman(a, b):
    ra = pd.Series(a).rank().to_numpy(); rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("outputs/audit_e0/a1_stage12.json"))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(PRE, local_files_only=True, use_fast=True)
    from transformers import AutoModel
    enc = AutoModel.from_pretrained(PRE, local_files_only=True).to(dev)
    rep = {"per_seed": {}}
    outcome = {d: [] for d in DIMS}
    for s in (0, 1, 2):
        lb = pd.read_parquet(DATA / f"lb500_s{s}" / "train_lb.parquet")
        ids = lb["id"].tolist()
        X = encode(lb["text"].tolist(), tok, enc, dev)
        V = label_var(ids)
        rows = []
        for f in range(5):
            p = Path("outputs/simcse_e0") / f"seed{s}_fold{f}" / "sup96" / "oof_predictions.parquet"
            t = pd.read_parquet(p)
            rows.append(pd.DataFrame({"id": t["id"], "fold": f,
                                      **{f"y_{d}": t[f"y_{d}"] for d in DIMS},
                                      **{f"p_{d}": t[f"raw_{d}"] for d in DIMS}}))
        df = pd.concat(rows, ignore_index=True)
        pos = {k: i for i, k in enumerate(ids)}
        idx = np.array([pos[i] for i in df["id"]])
        Xd = X[idx]
        fold = df["fold"].to_numpy()
        res = {}
        for d in DIMS:
            yv = np.log1p(V[d][idx] * 1e4)
            y = df[f"y_{d}"].to_numpy(); p = df[f"p_{d}"].to_numpy()
            preds = np.zeros_like(yv)
            for fo in range(5):
                tr, te = fold != fo, fold == fo
                preds[te] = ridge(Xd[tr], yv[tr])(Xd[te])
            rho_stage1 = spearman(preds, yv)
            # stage 2: pair error vs predicted uncertainty, within held-out folds
            rhos, edges = [], []
            for fo in range(5):
                ii = np.where(fold == fo)[0]
                i, j = np.triu_indices(len(ii), 1)
                I, J = ii[i], ii[j]
                err = np.abs((p[I] - p[J]) - (y[I] - y[J]))
                uu = np.expm1(preds[I]) + np.expm1(preds[J])
                rhos.append(spearman(uu, err))
                edges.append((I, J, err, uu))
            rng = np.random.default_rng(0)
            boots = []
            for _ in range(a.boot):
                pick = rng.integers(0, 5, 5)
                acc_e, acc_u = [], []
                for k in pick:
                    I, J, err, uu = edges[k]
                    m = rng.random(len(err)) < 0.8
                    acc_e.append(err[m]); acc_u.append(uu[m])
                boots.append(spearman(np.concatenate(acc_u), np.concatenate(acc_e)))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            res[d] = dict(stage1_rho=rho_stage1, stage2_rho=float(np.mean(rhos)),
                          ci95=[float(lo), float(hi)])
            outcome[d].append(res[d])
            print(f"seed{s} {d}: stage1 rho={rho_stage1:+.3f} | stage2 rho={np.mean(rhos):+.3f} "
                  f"[{lo:+.3f},{hi:+.3f}]", flush=True)
        rep["per_seed"][f"seed{s}"] = res
    print("\n=== A1 stage-2 summary ===")
    passed = []
    for d in DIMS:
        v = outcome[d]
        mean_rho = float(np.mean([x["stage2_rho"] for x in v]))
        pos_seeds = sum(1 for x in v if x["ci95"][0] > 0)
        ok = pos_seeds >= 2
        if ok:
            passed.append(d)
        print(f"{d}: mean rho={mean_rho:+.3f}  seeds with CI>0: {pos_seeds}/3  -> {'PASS' if ok else 'FAIL'}")
    rep["stage2_passed_dims"] = passed
    rep["verdict"] = "TRANSFER_OK" if passed else "TRANSFER_FAIL"
    print(f"\nVERDICT: {rep['verdict']} (passed dims: {passed})")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=2, default=float) + "\n")
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
