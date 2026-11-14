#!/usr/bin/env python3
"""Diagnostic probe of the trained CDCH FIX2 checkpoints (no training, no tuning).

FIX2 candidate: d = base_D * (1 + tanh(gate([z, detach(V,A)]))).

The probe quantifies whether the multiplicative gate learned anything that
depends on the condition, and whether that variation helps D:

  * ctrl final vs gain final (sanity vs saved metrics);
  * gain checkpoint with the gate forced to 1 (base_D only);
  * gate replaced by its mean gain (constant rescale, no conditioning);
  * condition permuted across the 100 held-out items (negative control);
  * gate distribution and correlations with base_D / V / A / true D;
  * candidate shared-head D drift from control (gate off).

Post-hoc mechanism probe only; it does not select or tune a model.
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
from scripts.vad_research.train_cdch_fix2 import (  # noqa: E402
    DIMS, SharedHeadConditionalGain, macro_metrics,
)


def forward_parts(model, b):
    states = model.encoder(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                           return_dict=True).last_hidden_state
    m = b["attention_mask"].unsqueeze(-1).to(dtype=states.dtype)
    h = (states * m).sum(1) / m.sum(1).clamp_min(1)
    z = model.dropout(h)
    base = model.head(z)
    va = base[:, :2].detach()
    g = model.gate(torch.cat([z, va], dim=-1))
    return base, g, z


@torch.inference_mode()
def collect(model, frame, tok, dev):
    model.eval()
    dl = DataLoader(GoldData(frame), batch_size=32, shuffle=False,
                    collate_fn=TextCollator(tok, 128))
    ys, bases, gates, zs, ids = [], [], [], [], []
    for b, y, bid in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        base, g, z = forward_parts(model, b)
        ys.append(y.numpy())
        bases.append(base.float().cpu().numpy())
        gates.append(g.float().cpu().numpy())
        zs.append(z.float().cpu().numpy())
        ids.extend(bid)
    return (np.concatenate(ys), np.concatenate(bases), np.concatenate(gates),
            np.concatenate(zs), ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl-ckpt", type=Path, required=True)
    ap.add_argument("--gain-ckpt", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--pretrain-path", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--perm-seed", type=int, default=20261111)
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lb = read_gold(a.data_root / f"lb500_s0" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold = set(man["fold_ids"][str(a.fold)])
    lb_hold = lb[lb["id"].isin(hold)].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)

    ck_c = torch.load(a.ctrl_ckpt, map_location="cpu", weights_only=False)
    ck_g = torch.load(a.gain_ckpt, map_location="cpu", weights_only=False)
    ctrl = SharedHeadConditionalGain(str(a.pretrain_path), "ctrl", offline=True).to(dev)
    gain = SharedHeadConditionalGain(str(a.pretrain_path), "gain", offline=True).to(dev)
    ctrl.load_state_dict(ck_c["model"], strict=True)
    gain.load_state_dict(ck_g["model"], strict=True)
    ctrl.eval(); gain.eval()

    Yc, Bc, Gc, Zc, idc = collect(ctrl, lb_hold, tok, dev)
    Yg, Bg, Gg, Zg, idg = collect(gain, lb_hold, tok, dev)
    assert idc == idg
    assert np.allclose(Yc, Yg)

    gate = np.tanh(Gg[:, 0])                     # in (-1,1); gain = 1 + gate
    base_D = Bg[:, 2]
    P_on = Bg.copy();   P_on[:, 2] = base_D * (1 + gate)
    P_off = Bg.copy()                              # gate forced to 1
    P_mean = Bg.copy(); P_mean[:, 2] = base_D * (1 + gate.mean())

    # condition permutation across all 100 items (negative control)
    perm = np.random.default_rng(a.perm_seed).permutation(len(Yg))
    va_perm = Bg[perm, :2]
    with torch.inference_mode():
        g_perm = gain.gate(torch.cat([
            torch.from_numpy(Zg).to(dev),
            torch.from_numpy(va_perm).to(dev)], dim=-1)).float().cpu().numpy()[:, 0]
    gate_perm = np.tanh(g_perm)
    P_perm = Bg.copy(); P_perm[:, 2] = base_D * (1 + gate_perm)

    mc = macro_metrics(Bc, Yc)
    mg = macro_metrics(P_on, Yg)
    mg_off = macro_metrics(P_off, Yg)
    mg_mean = macro_metrics(P_mean, Yg)
    mg_perm = macro_metrics(P_perm, Yg)

    e_base = base_D - Yg[:, 2]
    probe = {
        "n": int(len(Yg)),
        "ctrl_final": mc,
        "gain_final": mg,
        "gain_gate_off": mg_off,
        "gain_gate_replaced_by_mean": mg_mean,
        "gain_condition_permuted": mg_perm,
        "delta_D_mae_gate_off_minus_on": float(mg_off["per_dim"]["D"]["mae"]
                                               - mg["per_dim"]["D"]["mae"]),
        "delta_D_mae_mean_minus_on": float(mg_mean["per_dim"]["D"]["mae"]
                                           - mg["per_dim"]["D"]["mae"]),
        "delta_D_mae_permuted_minus_on": float(mg_perm["per_dim"]["D"]["mae"]
                                               - mg["per_dim"]["D"]["mae"]),
        "gate": {
            "tanh_mean": float(gate.mean()),
            "tanh_std": float(gate.std()),
            "tanh_min": float(gate.min()),
            "tanh_max": float(gate.max()),
            "tanh_mean_abs": float(np.abs(gate).mean()),
            "gain_mean": float((1 + gate).mean()),
            "gain_std": float((1 + gate).std()),
            "gain_min": float((1 + gate).min()),
            "gain_max": float((1 + gate).max()),
            "raw_gate_mean": float(Gg[:, 0].mean()),
            "raw_gate_std": float(Gg[:, 0].std()),
            "corr_tanh_with_base_D": float(np.corrcoef(gate, base_D)[0, 1]),
            "corr_tanh_with_V": float(np.corrcoef(gate, Bg[:, 0])[0, 1]),
            "corr_tanh_with_A": float(np.corrcoef(gate, Bg[:, 1])[0, 1]),
            "corr_tanh_with_true_D": float(np.corrcoef(gate, Yg[:, 2])[0, 1]),
            "corr_tanh_with_base_D_error": float(np.corrcoef(gate, e_base)[0, 1]),
            "corr_permuted_with_own": float(np.corrcoef(gate, gate_perm)[0, 1]),
        },
        "candidate_shared_head_D_vs_control": {
            "mae_base_D_candidate": float(np.abs(Bg[:, 2] - Yg[:, 2]).mean() * 4),
            "mae_base_D_control": float(np.abs(Bc[:, 2] - Yc[:, 2]).mean() * 4),
            "mean_abs_shift": float(np.abs(Bg[:, 2] - Bc[:, 2]).mean() * 4),
            "corr": float(np.corrcoef(Bg[:, 2], Bc[:, 2])[0, 1]),
        },
        "gate_weights": {
            "first_weight_norm": float(torch.linalg.vector_norm(gain.gate[0].weight).item()),
            "last_weight_norm": float(torch.linalg.vector_norm(gain.gate[2].weight).item()),
            "last_bias": float(gain.gate[2].bias.item()),
        },
        "checkpoint_meta": {
            "ctrl": {k: ck_c.get(k) for k in ("arm", "stage", "steps")},
            "gain": {k: ck_g.get(k) for k in ("arm", "stage", "steps")},
        },
        "note": "Post-hoc probe; condition permutation is a negative control, not model selection.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(probe, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(probe, indent=2))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
