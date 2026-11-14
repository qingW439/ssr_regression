#!/usr/bin/env python3
"""Diagnostic probe of the trained CDCH FIX1 checkpoints (no training, no tuning).

Reads the matched ctrl/res final checkpoints and reports:
  * ctrl final, res final (sanity vs the saved metrics);
  * res checkpoint with the residual switched off at inference (same shared head);
  * residual magnitude / correlation with the base-D error;
  * how much the candidate's shared-head D output drifted from the control's.

This is a post-hoc mechanism probe only; it does not select a model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import (  # noqa: E402
    GoldData, NORM_COLUMNS, TextCollator, read_gold,
)
from scripts.vad_research.train_cdch_fix1 import (  # noqa: E402
    DIMS, SharedHeadConditionalResidual, macro_metrics,
)

ROOT = Path("/root/autodl-tmp/rankup_project")


def forward_parts(model, b):
    states = model.encoder(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                           return_dict=True).last_hidden_state
    m = b["attention_mask"].unsqueeze(-1).to(dtype=states.dtype)
    h = (states * m).sum(1) / m.sum(1).clamp_min(1)
    z = model.dropout(h)
    base = model.head(z)
    va = base[:, :2].detach()
    delta = model.res(torch.cat([z, va], dim=-1))
    return base, delta


@torch.inference_mode()
def collect(model, frame, tok, dev, use_residual):
    model.eval()
    dl = DataLoader(GoldData(frame), batch_size=32, shuffle=False,
                    collate_fn=TextCollator(tok, 128))
    ys, bases, deltas, ids = [], [], [], []
    for b, y, bid in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        base, delta = forward_parts(model, b)
        ys.append(y.numpy())
        bases.append(base.float().cpu().numpy())
        deltas.append(delta.float().cpu().numpy())
        ids.extend(bid)
    Y = np.concatenate(ys)
    B = np.concatenate(bases)
    D = np.concatenate(deltas)
    P = B.copy()
    if use_residual:
        P[:, 2:3] = B[:, 2:3] + D
    return Y, B, D, P, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl-ckpt", type=Path, required=True)
    ap.add_argument("--res-ckpt", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--pretrain-path", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lb = read_gold(a.data_root / f"lb500_s0" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold = set(man["fold_ids"][str(a.fold)])
    lb_hold = lb[lb["id"].isin(hold)].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)

    ck_c = torch.load(a.ctrl_ckpt, map_location="cpu", weights_only=False)
    ck_r = torch.load(a.res_ckpt, map_location="cpu", weights_only=False)
    ctrl = SharedHeadConditionalResidual(str(a.pretrain_path), "ctrl", offline=True).to(dev)
    res = SharedHeadConditionalResidual(str(a.pretrain_path), "res", offline=True).to(dev)
    ctrl.load_state_dict(ck_c["model"], strict=True)
    res.load_state_dict(ck_r["model"], strict=True)
    ctrl.eval(); res.eval()

    Yc, Bc, Dc, Pc, idc = collect(ctrl, lb_hold, tok, dev, use_residual=False)
    Yr, Br, Dr, Pr, idr = collect(res, lb_hold, tok, dev, use_residual=True)
    _, _, _, Pr_off, _ = collect(res, lb_hold, tok, dev, use_residual=False)
    assert idc == idr
    assert np.allclose(Yc, Yr)

    mc = macro_metrics(Pc, Yc)
    mr = macro_metrics(Pr, Yr)
    mr_off = macro_metrics(Pr_off, Yr)
    P_const = Br.copy()
    P_const[:, 2] = Br[:, 2] + Dr[:, 0].mean()
    mr_const = macro_metrics(P_const, Yr)

    # base-D error (before residual) for both checkpoints
    e_base_r = Br[:, 2] - Yr[:, 2]
    delta = Dr[:, 0]
    delta_c = delta - delta.mean()
    probe = {
        "n": int(len(Yr)),
        "ctrl_final": mc,
        "res_final": mr,
        "res_residual_off": mr_off,
        "res_residual_replaced_by_mean": mr_const,
        "delta_mae_residual_off_minus_on": float(mr_off["mae"] - mr["mae"]),
        "delta_D_mae_residual_off_minus_on": float(mr_off["per_dim"]["D"]["mae"]
                                                   - mr["per_dim"]["D"]["mae"]),
        "delta_D_mae_constant_minus_on": float(mr_const["per_dim"]["D"]["mae"]
                                               - mr["per_dim"]["D"]["mae"]),
        "residual": {
            "mean": float(delta.mean()),
            "std": float(delta.std()),
            "mean_abs": float(np.abs(delta).mean()),
            "max_abs": float(np.abs(delta).max()),
            "std_over_mean_abs": float(delta.std() / (np.abs(delta).mean() + 1e-12)),
            "corr_with_base_D_error": float(np.corrcoef(delta, e_base_r)[0, 1]),
            "corr_with_true_D": float(np.corrcoef(delta, Yr[:, 2])[0, 1]),
            "corr_with_base_D": float(np.corrcoef(delta, Br[:, 2])[0, 1]),
            "centered_std": float(delta_c.std()),
            "corr_centered_with_base_D_error": float(np.corrcoef(delta_c, e_base_r)[0, 1]),
            "corr_centered_with_true_D": float(np.corrcoef(delta_c, Yr[:, 2])[0, 1]),
            "corr_centered_with_base_D": float(np.corrcoef(delta_c, Br[:, 2])[0, 1]),
            "base_D_error_mean": float(e_base_r.mean()),
            "base_D_error_std": float(e_base_r.std()),
        },
        "candidate_shared_head_D_vs_control": {
            "mae_base_D_candidate": float(np.abs(Br[:, 2] - Yr[:, 2]).mean() * 4),
            "mae_base_D_control": float(np.abs(Bc[:, 2] - Yc[:, 2]).mean() * 4),
            "mean_abs_shift": float(np.abs(Br[:, 2] - Bc[:, 2]).mean() * 4),
            "corr": float(np.corrcoef(Br[:, 2], Bc[:, 2])[0, 1]),
        },
        "residual_weights": {
            "first_weight_norm": float(torch.linalg.vector_norm(res.res[0].weight).item()),
            "last_weight_norm": float(torch.linalg.vector_norm(res.res[2].weight).item()),
            "last_bias": float(res.res[2].bias.item()),
        },
        "checkpoint_meta": {
            "ctrl": {k: ck_c.get(k) for k in ("arm", "stage", "steps")},
            "res": {k: ck_r.get(k) for k in ("arm", "stage", "steps")},
        },
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(probe, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(probe, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
