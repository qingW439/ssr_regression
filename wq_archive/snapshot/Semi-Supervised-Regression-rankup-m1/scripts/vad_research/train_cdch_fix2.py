#!/usr/bin/env python3
"""CDCH FIX2: one-factor repair of the conditional D combination rule.

FIX1 (work/m1_failure/CDCH_fix1_20261111.md) kept B2's shared 768-wide VAD
head and added a zero-initialised ADDITIVE conditional D residual.  The
residual learned an almost constant +0.016 (1-5 scale) D bias, its
sample-varying part changed D MAE by only 0.00002, and D ended up worse than
the matched B2 control (+0.002322).  The failure mode is therefore the
additive form: an offset can absorb the mean error without using the
condition at all.

FIX2 changes exactly one factor: the combination rule of the SAME conditional
head, with the SAME inputs, capacity, zero-init and optimiser.

  ctrl : B2 reference.  Shared head Linear(768,768)+GELU+Linear(768,3),
         one dropout view.
  gain : same shared head, unchanged, plus a zero-initialised multiplicative
         gate on the D logit only:
             d = base_D * (1 + tanh(gate([z, detach(V_pred), detach(A_pred)])))
         tanh(0)=0, so step 0 is exactly the ctrl forward; a constant offset
         is no longer representable, the gate can only rescale the
         sample-specific D signal.  V/A are still read from the shared head.

Everything else is matched to FIX1/B2: UVR-SimCSE initialisation, seed 0,
fold0, data order, 1600 base steps (bs64, lr1e-4, wd0.01), 96-step
pure-supervision readout (bs16, lr5e-6, wd0.01), no unlabeled term, no early
stopping, no DEV/TEST.  No width/lambda/lr/dropout/consistency tuning.

The control and candidate are separate processes with identical module
creation order (the gate module is created in both arms, but unused in ctrl),
identical dropout count per forward, and identical loader seeds, so the two
arms are paired at the RNG level.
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
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import (  # noqa: E402
    GoldData, NORM_COLUMNS, TextCollator, read_gold,
)
from scripts.vad_research.train_roberta_vad_supervised import set_seed  # noqa: E402

DIMS = ("V", "A", "D")
LABELLED_LOADER_SEED = 31_000
READOUT_LOADER_SEED = 17_000


class SharedHeadConditionalGain(nn.Module):
    """B2's shared VAD head, optionally plus a zero-init multiplicative D gate."""

    def __init__(self, model_name: str, arm: str, dropout: float = 0.1, offline: bool = True):
        super().__init__()
        if arm not in ("ctrl", "gain"):
            raise ValueError(arm)
        self.arm = arm
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=offline)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        # B2 head: identical shapes and creation order in both arms.
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3))
        # Conditional D gate; created in both arms to keep RNG/module order
        # identical.  It is unused in ctrl.
        self.gate = nn.Sequential(nn.Linear(hidden + 2, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.gate[2].weight)
        nn.init.zeros_(self.gate[2].bias)
        self.hidden = hidden

    def forward(self, input_ids, attention_mask, **kwargs):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              return_dict=True).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(dtype=states.dtype)
        pooled = (states * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)
        z = self.dropout(pooled)          # exactly one dropout draw in both arms
        base = self.head(z)               # B2 shared head, [B,3]
        if self.arm == "ctrl":
            return base
        va = base[:, :2].detach()         # condition is an input, not a co-trained target
        g = self.gate(torch.cat([z, va], dim=-1))
        d = base[:, 2:3] * (1.0 + torch.tanh(g))
        return torch.cat([base[:, :2], d], dim=-1)


def macro_metrics(P, Y):
    P = np.asarray(P, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if P.shape != Y.shape or P.shape[1] != 3:
        raise ValueError(f"bad shapes {P.shape} {Y.shape}")
    err = np.abs(P - Y)
    per_dim = {}
    pearson, ccc, r2 = [], [], []
    for i, d in enumerate(DIMS):
        x, y = P[:, i], Y[:, i]
        mx, my = float(x.mean()), float(y.mean())
        vx, vy = float(x.var()), float(y.var())
        cov = float(((x - mx) * (y - my)).mean())
        sx, sy = float(x.std()), float(y.std())
        r = float(np.corrcoef(x, y)[0, 1]) if sx > 0 and sy > 0 else 0.0
        c = float(2 * cov / (vx + vy + (mx - my) ** 2 + 1e-12))
        rr = float(1 - ((y - x) ** 2).sum() / (((y - my) ** 2).sum() + 1e-12))
        per_dim[d] = {
            "mae": float(err[:, i].mean() * 4),
            "pearson": r,
            "ccc": c,
            "r2": rr,
            "sd_ratio": float(sx / (sy + 1e-12)),
            "bias": float((mx - my) * 4),
            "gold_mean": float(my * 4 + 1),
            "pred_mean": float(mx * 4 + 1),
        }
        pearson.append(r)
        ccc.append(c)
        r2.append(rr)
    return {
        "mae": float(err.mean() * 4),
        "pearson": float(np.mean(pearson)),
        "ccc": float(np.mean(ccc)),
        "r2": float(np.mean(r2)),
        "per_dim": per_dim,
        "min_per_dim_r2": float(min(r2)),
    }


@torch.inference_mode()
def predict(model, frame, tok, dev, batch_size=32):
    model.eval()
    dl = DataLoader(GoldData(frame), batch_size=batch_size, shuffle=False,
                    collate_fn=TextCollator(tok, 128))
    ys, ps, ids = [], [], []
    for b, y, bid in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        p = model(**b)
        if p.shape != y.shape or not torch.isfinite(p).all():
            raise RuntimeError("bad prediction shape or nonfinite output")
        ps.append(p.float().cpu().numpy())
        ys.append(y.numpy())
        ids.extend(bid)
    return np.concatenate(ys), np.concatenate(ps), ids


def sha256_file(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_steps(model, dl, opt, steps, dev, log_every, tag):
    it = iter(dl)
    losses = []
    for step in range(steps):
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(dl)
            b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        pred = model(**b)
        loss = F.l1_loss(pred, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at {tag} step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if step == 0 or (step + 1) % log_every == 0:
            print(f"[{tag}] step {step + 1}/{steps} loss={losses[-1]:.6f}", flush=True)
    return losses


def save_checkpoint(path, model, arm, stage, steps, losses, config):
    torch.save({
        "model": model.state_dict(),
        "arm": arm,
        "stage": stage,
        "steps": steps,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "config": config,
    }, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ctrl", "gain"), required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--pretrain-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--readout-steps", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--readout-batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--readout-lr", type=float, default=5e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if not a.smoke:
        assert (a.steps, a.readout_steps, a.batch_size, a.readout_batch_size,
                a.lr, a.readout_lr) == (1600, 96, 64, 16, 1e-4, 5e-6), \
            "B2 recipe guard failed"
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")

    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out}")
    (out / "sup96").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    set_seed(a.seed)

    lb = read_gold(a.data_root / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold_ids = man["fold_ids"][str(a.fold)]
    hold_set = set(hold_ids)
    train_ids = [i for i in lb["id"] if i not in hold_set]
    if len(hold_ids) != 100 or len(train_ids) != 400:
        raise ValueError(f"bad fold sizes: train={len(train_ids)} hold={len(hold_ids)}")
    if set(train_ids) & hold_set:
        raise ValueError("fold leakage")
    lb_train = lb[lb["id"].isin(train_ids)].reset_index(drop=True)
    lb_hold = lb[lb["id"].isin(hold_ids)].reset_index(drop=True)
    if len(lb_train) != 400 or len(lb_hold) != 100:
        raise ValueError("bad split after subsetting")

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    model = SharedHeadConditionalGain(str(a.pretrain_path), a.arm,
                                      dropout=a.dropout, offline=True).to(dev)
    n_head = sum(p.numel() for p in model.head.parameters())
    n_gate = sum(p.numel() for p in model.gate.parameters())
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[{a.arm}] params total={n_all} head={n_head} gate={n_gate}", flush=True)

    config = {
        "task_id": "CDCH_FIX2",
        "candidate": "CDCH",
        "arm": a.arm,
        "one_factor": "combination rule: same conditional head/inputs/capacity/zero-init; "
                      "candidate multiplies the D logit by 1+tanh(gate([h,detach(V,A)])) "
                      "instead of adding a residual",
        "shared_head": "Linear(768,768)+GELU+Linear(768,3)",
        "gate_head": "Linear(770,128)+GELU+Linear(128,1); last layer zero-init; "
                     "D = base_D * (1 + tanh(gate))",
        "additive_residual": False,
        "va_detached": a.arm == "gain",
        "cons_weight": 0.0,
        "fold": a.fold, "data_seed": a.data_seed, "seed": a.seed,
        "steps": a.steps, "readout_steps": a.readout_steps,
        "batch_size": a.batch_size, "readout_batch_size": a.readout_batch_size,
        "lr": a.lr, "readout_lr": a.readout_lr,
        "weight_decay": a.weight_decay, "dropout": a.dropout,
        "clip_grad_norm": 1.0,
        "manifest": str(a.manifest), "data_root": str(a.data_root),
        "pretrain_path": str(a.pretrain_path),
        "manifest_sha256": sha256_file(a.manifest),
        "train_lb_sha256": sha256_file(a.data_root / f"lb500_s{a.data_seed}" / "train_lb.parquet"),
        "train_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
        "holdout_ids_sha256": hashlib.sha256("\n".join(sorted(hold_ids)).encode()).hexdigest(),
        "git_commit": None,
        "torch": torch.__version__,
    }
    try:
        import subprocess
        p = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                           capture_output=True, text=True)
        config["git_commit"] = p.stdout.strip() if p.returncode == 0 else None
    except Exception:
        pass
    config["config_hash"] = hashlib.sha256(
        json.dumps(config, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    (out / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "label_isolation.json").write_text(json.dumps({
        "fold": a.fold, "data_seed": a.data_seed,
        "train_n": len(lb_train), "holdout_n": len(lb_hold),
        "holdout_labels_used_in_training": False,
        "holdout_labels_used_for_metrics_only": True,
        "dev_read": False, "test_read": False,
        "unlabeled_read": False,
        "note": "No unlabeled term in FIX2; conditional combination rule is the only changed factor.",
    }, indent=2) + "\n", encoding="utf-8")

    # ---------------- base: B2 recipe, 1600 steps ----------------
    dl = DataLoader(GoldData(lb_train), batch_size=a.batch_size, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(
                        LABELLED_LOADER_SEED + 100 * a.data_seed + a.fold))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    base_losses = run_steps(model, dl, opt, a.steps, dev, 200, f"{a.arm}-base")

    base_Y, base_P, base_ids = predict(model, lb_hold, tok, dev)
    base_metrics = macro_metrics(base_P, base_Y)
    pd.DataFrame({
        "id": base_ids, "fold": a.fold,
        "y_V": base_Y[:, 0], "y_A": base_Y[:, 1], "y_D": base_Y[:, 2],
        "p_V": base_P[:, 0], "p_A": base_P[:, 1], "p_D": base_P[:, 2],
    }).to_parquet(out / "sup_predictions.parquet", index=False)
    (out / "base_metrics.json").write_text(json.dumps(base_metrics, indent=2) + "\n")
    if not a.smoke:
        save_checkpoint(out / "base.pth", model, a.arm, "base", a.steps, base_losses, config)
    print(f"[{a.arm}] BASE mae={base_metrics['mae']:.6f} "
          f"pearson={base_metrics['pearson']:.4f} minR2={base_metrics['min_per_dim_r2']:.4f}",
          flush=True)

    # ---------------- readout: 96 pure-supervision steps ----------------
    readout_dl = DataLoader(GoldData(lb_train), batch_size=a.readout_batch_size, shuffle=True,
                            collate_fn=TextCollator(tok, 128),
                            generator=torch.Generator().manual_seed(
                                READOUT_LOADER_SEED + a.fold))
    opt2 = torch.optim.AdamW(model.parameters(), lr=a.readout_lr, weight_decay=a.weight_decay)
    readout_losses = run_steps(model, readout_dl, opt2, a.readout_steps, dev, 32,
                               f"{a.arm}-readout")

    final_Y, final_P, final_ids = predict(model, lb_hold, tok, dev)
    final_metrics = macro_metrics(final_P, final_Y)
    final_df = pd.DataFrame({
        "id": final_ids, "fold": a.fold,
        "y_V": final_Y[:, 0], "y_A": final_Y[:, 1], "y_D": final_Y[:, 2],
        "p_V": final_P[:, 0], "p_A": final_P[:, 1], "p_D": final_P[:, 2],
        "raw_V": final_P[:, 0], "raw_A": final_P[:, 1], "raw_D": final_P[:, 2],
    })
    final_df.to_parquet(out / "sup96" / "oof_predictions.parquet", index=False)
    (out / "sup96" / "metrics.json").write_text(json.dumps(final_metrics, indent=2) + "\n")
    (out / "sup96" / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not a.smoke:
        save_checkpoint(out / "sup96" / "final.pth", model, a.arm, "readout",
                        a.readout_steps, readout_losses, config)

    elapsed = time.time() - t0
    stats = {
        "arm": a.arm, "fold": a.fold, "data_seed": a.data_seed, "seed": a.seed,
        "base_steps": a.steps, "readout_steps": a.readout_steps,
        "base_loss_first": base_losses[0], "base_loss_last": base_losses[-1],
        "base_loss_mean_last_16": float(np.mean(base_losses[-16:])),
        "readout_loss_first": readout_losses[0], "readout_loss_last": readout_losses[-1],
        "base_metrics": base_metrics, "final_metrics": final_metrics,
        "n_params_head": n_head, "n_params_gate": n_gate, "n_params_total": n_all,
        "gpu_seconds": elapsed,
        "checkpoint_written": not a.smoke,
        "config_hash": config["config_hash"],
    }
    (out / "train_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[{a.arm}] FINAL mae={final_metrics['mae']:.6f} "
          f"pearson={final_metrics['pearson']:.4f} minR2={final_metrics['min_per_dim_r2']:.4f} "
          f"gpu_seconds={elapsed:.1f}", flush=True)
    print("ARM_SUMMARY " + json.dumps({
        "arm": a.arm,
        "base_mae": base_metrics["mae"],
        "final_mae": final_metrics["mae"],
        "final_pearson": final_metrics["pearson"],
        "final_min_r2": final_metrics["min_per_dim_r2"],
        "base_loss_last": base_losses[-1],
        "readout_loss_last": readout_losses[-1],
        "gpu_seconds": elapsed,
    }), flush=True)
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
