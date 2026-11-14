#!/usr/bin/env python3
"""Train one UG-DRO arm (ctrl / dro / rand), run the 96-step pure-supervision
readout, and write Student Raw and Student Final predictions for seed0/fold0.

No DEV/TEST, no holdout labels in training, no pseudo-labels, no teacher, no
external lexicon.  The only unlabeled information is the fixed cluster
assignment in clusters.npz (fit from unlabeled SimCSE features by Gate 0).

The pilot deliberately writes no 478 MB base checkpoint; it records the model
state hash and the prediction files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import (  # noqa: E402
    GoldData, NORM_COLUMNS, TextCollator, read_gold,
)
from scripts.vad_research.train_acvr import encode, knn_calibrate, predict_texts  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
    RobertaVADRegressor, set_seed, sha256_file,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gdro_common import (  # noqa: E402
    TASK_ID, CANDIDATE, DIMS, canonical_hash, macro, now_iso, state_hash, write_json,
)

LABELLED_LOADER_SEED = 31_000
READOUT_LOADER_SEED = 17_000


def batch_group_loss(per_sample, groups, q, ema, eta, ema_decay):
    """Group-DRO loss and q/EMA update.  Returns (loss, present, group_losses)."""
    present = [g for g in range(len(q)) if (groups == g).any()]
    losses = {g: per_sample[groups == g].mean() for g in present}
    w = q[present].copy()
    w = w / max(w.sum(), 1e-12)
    loss = sum(float(w[i]) * losses[g] for i, g in enumerate(present))
    for g in present:
        v = float(losses[g].detach())
        ema[g] = v if not np.isfinite(ema[g]) else ema_decay * ema[g] + (1 - ema_decay) * v
    step = np.zeros_like(q)
    for g in range(len(q)):
        if np.isfinite(ema[g]):
            step[g] = eta * ema[g]
    q = q * np.exp(step - step.max())
    q = q / max(q.sum(), 1e-12)
    lo, hi = 1.0 / (4.0 * len(q)), 4.0 / len(q)
    q = np.clip(q, lo, hi)
    q = q / max(q.sum(), 1e-12)
    return loss, present, {int(g): float(losses[g]) for g in present}, q, ema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ctrl", "dro", "rand"), required=True)
    ap.add_argument("--clusters", type=Path, default=Path("outputs/gdro/clusters/clusters.npz"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--data-root", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/data/emobank_processed"))
    ap.add_argument("--manifest", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/"
                                 "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json"))
    ap.add_argument("--pretrain-path", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse"))
    ap.add_argument("--prereg", type=Path, default=Path("docs/M1_GDRO_PREREG_20261106.md"))
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--readout-steps", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--readout-batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--readout-lr", type=float, default=5e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad-norm", type=float, default=1.0)
    ap.add_argument("--eta", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.9)
    ap.add_argument("--rand-seed", type=int, default=20261106)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out}")
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    set_seed(a.seed)

    # ---- data ----
    lb = read_gold(a.data_root / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold_ids = list(man["fold_ids"][str(a.fold)])
    hold_set = set(hold_ids)
    train_ids = [i for i in lb["id"].tolist() if i not in hold_set]
    if len(train_ids) != 400 or len(hold_ids) != 100:
        raise ValueError("bad fold sizes")
    lb_train = lb[lb.id.isin(train_ids)].reset_index(drop=True)
    lb_hold = lb[lb.id.isin(hold_ids)].reset_index(drop=True)
    ulb = pd.read_parquet(a.data_root / f"lb500_s{a.data_seed}" / "train_ulb.parquet")
    if set(ulb.columns) != {"id", "text"}:
        raise ValueError("train_ulb must be id/text only")

    # ---- fixed clusters; align by id, never by row order ----
    z = np.load(a.clusters, allow_pickle=True)
    fit_ids = [str(x) for x in z["fit_ids"]]
    fit_group = z["fit_group"].astype(np.int64)
    ulb_ids = [str(x) for x in z["ulb_ids"]]
    if set(fit_ids) != set(train_ids):
        raise ValueError("cluster fit ids do not match the 400 fold-0 train ids")
    if len(ulb_ids) != 6657:
        raise ValueError(f"cluster pool must be the 6,657 three-seed intersection, got {len(ulb_ids)}")
    if not set(ulb_ids).issubset(set(ulb["id"].tolist())):
        raise ValueError("cluster unlabeled ids are not a subset of train_ulb")
    id2group = {i: int(g) for i, g in zip(fit_ids, fit_group)}
    G = int(z["G"])
    if a.arm == "rand":
        order = sorted(train_ids)
        vals = np.array([id2group[i] for i in order], dtype=np.int64)
        rng = np.random.default_rng(a.rand_seed)
        vals = vals[rng.permutation(len(vals))]
        id2group = {i: int(g) for i, g in zip(order, vals)}
    train_groups = np.array([id2group[i] for i in train_ids], dtype=np.int64)
    group_sizes = {int(g): int((train_groups == g).sum()) for g in range(G)}
    if a.arm != "ctrl" and min(group_sizes.values()) < 1:
        raise ValueError(f"empty group in arm {a.arm}: {group_sizes}")

    # ---- model / base training ----
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    dl = DataLoader(GoldData(lb_train), batch_size=a.batch_size, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(
                        LABELLED_LOADER_SEED + 100 * a.data_seed + a.fold))
    it = iter(dl)

    q = np.ones(G, dtype=np.float64) / G
    ema = np.full(G, np.nan, dtype=np.float64)
    losses, q_hist, group_hist = [], [], []
    for step in range(a.steps):
        try:
            b, y, bid = next(it)
        except StopIteration:
            it = iter(dl)
            b, y, bid = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        pred = model(**b)
        per = (pred - y).abs().mean(dim=1)
        if a.arm == "ctrl":
            loss = per.mean()
            present, gl = [], {}
        else:
            gids = torch.tensor([id2group[i] for i in bid], dtype=torch.long, device=dev)
            loss, present, gl, q, ema = batch_group_loss(
                per, gids, q, ema, a.eta, a.ema_decay)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 100 == 0 or step == 0:
            q_hist.append({"step": step + 1, "q_min": float(q.min()),
                           "q_max": float(q.max()),
                           "q_entropy": float(-(q * np.log(np.clip(q, 1e-12, 1))).sum())})
            group_hist.append({"step": step + 1, "group_loss": gl})
            if (step + 1) % 400 == 0:
                print(f"[{a.arm}] step {step+1}/{a.steps} loss={losses[-1]:.6f} "
                      f"q=[{q.min():.4f},{q.max():.4f}]", flush=True)

    model.eval()
    # base-only holdout predictions (mechanism diagnostic)
    with torch.inference_mode():
        base_P = predict_texts(model, lb_hold["text"].tolist(), tok, dev, bs=32).numpy()
    base_Y = lb_hold.loc[:, list(NORM_COLUMNS)].to_numpy(np.float64)
    base_metrics = macro(base_P, base_Y)

    ctrl_diagnostics = None
    if a.arm == "ctrl":
        # G0.4/G0.5: group-loss spread and a 30-step DRO dry run on the trained
        # ctrl model, using the 400 fit labels only.  No optimizer step here.
        with torch.inference_mode():
            fit_P = predict_texts(model, lb_train["text"].tolist(), tok, dev, bs=32).numpy()
        fit_Y = lb_train.loc[:, list(NORM_COLUMNS)].to_numpy(np.float64)
        group_l1 = {int(g): float(np.abs(fit_P[train_groups == g] - fit_Y[train_groups == g]).mean())
                    for g in range(G)}
        spread = float(max(group_l1.values()) - min(group_l1.values()))
        q_dry = np.ones(G, dtype=np.float64) / G
        for _ in range(30):
            q_dry = q_dry * np.exp(a.eta * np.array([group_l1[g] for g in range(G)]))
            q_dry = q_dry / q_dry.sum()
            lo, hi = 1.0 / (4.0 * G), 4.0 / G
            q_dry = np.clip(q_dry, lo, hi)
            q_dry = q_dry / q_dry.sum()
        q_max_ratio = float(q_dry.max() * G)
        ctrl_diagnostics = {
            "group_l1_fit": group_l1,
            "group_l1_spread": spread,
            "q_dry_final": q_dry.tolist(),
            "q_dry_max_ratio": q_max_ratio,
            "G0_4_group_loss_signal": bool(spread > 0.0005),
            "G0_5_dro_sanity": bool(np.isfinite(q_dry).all() and q_max_ratio > 1.05
                                    and q_dry.min() >= 1.0 / (4.0 * G) - 1e-12
                                    and q_dry.max() <= 4.0 / G + 1e-12),
            "n_fit": int(len(fit_P)),
            "note": "in-sample fit predictions; diagnostic only, not a holdout metric",
        }
        write_json(out / "ctrl_diagnostics.json", ctrl_diagnostics)

    # ---- 96-step pure-supervision readout, matched across arms ----
    readout_dl = DataLoader(GoldData(lb_train), batch_size=a.readout_batch_size, shuffle=True,
                            collate_fn=TextCollator(tok, 128),
                            generator=torch.Generator().manual_seed(
                                READOUT_LOADER_SEED + a.fold))
    readout_it = iter(readout_dl)
    opt2 = torch.optim.AdamW(model.parameters(), lr=a.readout_lr, weight_decay=a.weight_decay)
    readout_losses = []
    for step in range(a.readout_steps):
        model.train()
        try:
            b, y, _ = next(readout_it)
        except StopIteration:
            readout_it = iter(readout_dl)
            b, y, _ = next(readout_it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        opt2.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt2.step()
        readout_losses.append(float(loss.detach()))
        if (step + 1) % 32 == 0:
            print(f"[{a.arm}] readout {step+1}/{a.readout_steps} "
                  f"loss={readout_losses[-1]:.6f}", flush=True)

    # ---- Student Raw + established VRR Student Final ----
    model.eval()
    with torch.inference_mode():
        raw_P = predict_texts(model, lb_hold["text"].tolist(), tok, dev, bs=32)
        l_feat = encode(model.encoder, lb_train["text"].tolist(), tok, dev).to(dev)
        h_feat = encode(model.encoder, lb_hold["text"].tolist(), tok, dev).to(dev)
        raw_ulb = predict_texts(model, ulb["text"].tolist(), tok, dev, bs=64)
        mu = raw_ulb.mean(0).to(dev)
        l_y = torch.tensor(lb_train.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32), device=dev)
        qcal = knn_calibrate(raw_P.to(dev), h_feat, l_feat, l_y, 20, 0.1, 0.4, 0.3)
        final_P = mu + (qcal - mu) * 1.2
        raw_P = raw_P.numpy()
        final_P = final_P.cpu().numpy()
    raw_metrics = macro(raw_P, base_Y)
    final_metrics = macro(final_P, base_Y)

    df = pd.DataFrame({"id": lb_hold["id"].tolist(), "fold": a.fold})
    for j, d in enumerate(DIMS):
        df[f"y_{d}"] = base_Y[:, j]
        df[f"base_raw_{d}"] = base_P[:, j]
        df[f"raw_{d}"] = raw_P[:, j]
        df[f"vrr_{d}"] = final_P[:, j]
    df.to_parquet(out / "oof_predictions.parquet", index=False)

    state_sha = state_hash(model)
    elapsed = time.time() - t_start
    stats = {
        "arm": a.arm, "fold": a.fold, "data_seed": a.data_seed,
        "G": G, "group_sizes_fit": group_sizes,
        "base_steps": a.steps, "readout_steps": a.readout_steps,
        "base_loss_first": losses[0], "base_loss_last": losses[-1],
        "base_loss_mean_last_16": float(np.mean(losses[-16:])),
        "readout_loss_first": readout_losses[0], "readout_loss_last": readout_losses[-1],
        "q_history": q_hist, "group_loss_history": group_hist,
        "q_final": q.tolist(), "ema_final": [None if not np.isfinite(x) else float(x) for x in ema],
        "base_raw_metrics": base_metrics, "raw_metrics": raw_metrics,
        "final_vrr_metrics": final_metrics,
        "model_state_sha256": state_sha,
        "gpu_seconds": elapsed,
        "checkpoint_written": False,
        "ctrl_diagnostics": ctrl_diagnostics,
    }
    write_json(out / "train_stats.json", stats)
    write_json(out / "label_isolation.json", {
        "fold": a.fold, "data_seed": a.data_seed,
        "train_n": 400, "holdout_n": 100,
        "holdout_labels_used_in_training": False,
        "holdout_labels_used_for_metrics_only": True,
        "holdout_text_used_in_clustering": False,
        "holdout_text_used_in_training": False,
        "dev_read": False, "test_read": False,
        "unlabeled_labels_used": False, "pseudo_labels_used": False,
        "teacher_used": False, "external_lexicon_used": False,
        "note": "Gate-0 clusters were fit only on unlabeled text features; the 400 "
                "fold-0 train labels supervise the head; the 100 holdout labels are "
                "used only after all predictions are frozen.",
    })
    config = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "out_dir": str(out), "device": str(dev), "ts": now_iso(),
        "prereg_sha256": sha256_file(a.prereg),
        "clusters_sha256": sha256_file(a.clusters),
        "train_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
        "holdout_ids_sha256": hashlib.sha256("\n".join(sorted(hold_ids)).encode()).hexdigest(),
        "model_state_sha256": state_sha,
        "gpu_seconds": elapsed,
    }
    config["config_hash"] = canonical_hash(config)
    write_json(out / "run_config.json", config)
    print(json.dumps({"arm": a.arm, "raw": raw_metrics["macro"],
                      "final_vrr": final_metrics["macro"],
                      "G": G, "model_state_sha256": state_sha,
                      "gpu_seconds": elapsed}, indent=2))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
