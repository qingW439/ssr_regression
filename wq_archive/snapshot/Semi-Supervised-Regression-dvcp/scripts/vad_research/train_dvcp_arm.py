#!/usr/bin/env python3
"""Train one DVCP arm (ctrl / dvc / lbidf / perm) for seed0/fold0.

All four arms share the same 1536-d dual-view head, initialisation order,
data order, 1600-step base and 96-step pure-supervision readout.  The only
difference is the second pooling view:

  ctrl  : mean view duplicated (no unlabeled statistics; lambda_u = 0 analogue)
  dvc   : IDF estimated from the 6,657 unlabeled sentences
  lbidf : IDF estimated from the 400 fold-0 fit sentences only
  perm  : dvc IDF multiset randomly permuted across observed vocabulary

No unlabeled forward pass.  No checkpoint is written (disk budget).  No
holdout labels in training.  No DEV/TEST.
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
    GoldData, NORM_COLUMNS, TextCollator,
)
from scripts.vad_research.train_acvr import encode, knn_calibrate  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
    set_seed, sha256_file,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dvcp_common import (  # noqa: E402
    CANDIDATE, DIMS, PRETRAIN, TASK_ID, canonical_hash, file_hash, git_commit,
    load_fold, macro, now_iso, predict_texts, state_hash, weighted_pool, write_json,
)

LABELLED_LOADER_SEED = 31_000
READOUT_LOADER_SEED = 17_000
WEIGHT_KEYS = {"ctrl": None, "dvc": "w_dvc", "lbidf": "w_lbidf", "perm": "w_perm"}


class DualViewVADRegressor(nn.Module):
    """SimCSE encoder; head over [mean-pool ; optional IDF-weighted pool]."""

    def __init__(self, model_name, token_weights=None, dropout=0.1, offline=True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=offline)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, 3))
        if token_weights is None:
            self.register_buffer("token_weights", torch.empty(0), persistent=True)
            self.has_weights = False
        else:
            self.register_buffer("token_weights", token_weights.detach().float().clone())
            self.has_weights = True

    def forward(self, input_ids, attention_mask, **kwargs):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              return_dict=True).last_hidden_state
        mean = weighted_pool(states, attention_mask, input_ids, None)
        if self.has_weights:
            view = weighted_pool(states, attention_mask, input_ids, self.token_weights)
        else:
            view = mean
        return self.head(self.dropout(torch.cat([mean, view], dim=-1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=tuple(WEIGHT_KEYS), required=True)
    ap.add_argument("--idf", type=Path, default=Path("outputs/dvcp/idf/idf.npz"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--data-root", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/data/emobank_processed"))
    ap.add_argument("--manifest", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/"
                                 "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json"))
    ap.add_argument("--pretrain-path", type=Path, default=PRETRAIN)
    ap.add_argument("--prereg", type=Path, default=Path("docs/M1_DVCP_PREREG_20261106.md"))
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--readout-steps", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--readout-batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--readout-lr", type=float, default=5e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad-norm", type=float, default=1.0)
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

    fold = load_fold(a.data_root, a.manifest, a.data_seed, a.fold)
    lb_train = fold["lb_train"]
    lb_hold = fold["lb_hold"]
    ulb = fold["ulb"]
    train_ids = fold["train_ids"]
    hold_ids = fold["hold_ids"]
    if len(train_ids) != 400 or len(hold_ids) != 100:
        raise ValueError("bad fold")

    z = np.load(a.idf, allow_pickle=True)
    if [str(x) for x in z["fit_ids"]] != list(train_ids):
        raise ValueError("idf fit ids != fold train ids")
    if [str(x) for x in z["ulb_ids"]] != list(fold["ulb_ids"]):
        raise ValueError("idf corpus ids != 6657 corpus")
    key = WEIGHT_KEYS[a.arm]
    if key is None:
        tw = None
    else:
        tw = torch.tensor(z[key], dtype=torch.float32)
        if tw.numel() != int(z["vocab_size"]):
            raise ValueError("weight length != vocabulary size")
        if not torch.isfinite(tw).all():
            raise ValueError("nonfinite token weights")
    weight_stats = None
    if tw is not None:
        weight_stats = {"key": key, "min": float(tw.min()), "max": float(tw.max()),
                        "mean_observed": float(tw[torch.tensor(z["observed"])].mean()),
                        "sha256": hashlib.sha256(tw.numpy().tobytes()).hexdigest()}

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True,
                                        use_fast=True)
    if tw is not None and tw.numel() != len(tok):
        raise ValueError("weight length != tokenizer vocabulary")
    model = DualViewVADRegressor(str(a.pretrain_path), tw, dropout=0.1, offline=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    dl = DataLoader(GoldData(lb_train), batch_size=a.batch_size, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(
                        LABELLED_LOADER_SEED + 100 * a.data_seed + a.fold))
    it = iter(dl)

    losses = []
    for step in range(a.steps):
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(dl)
            b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        pred = model(**b)
        loss = (pred - y).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 200 == 0 or step == 0:
            print(f"[{a.arm}] step {step+1}/{a.steps} loss={losses[-1]:.6f}", flush=True)

    model.eval()
    with torch.inference_mode():
        base_P = predict_texts(model, lb_hold["text"].tolist(), tok, dev, bs=32)
    base_Y = lb_hold.loc[:, list(NORM_COLUMNS)].to_numpy(np.float64)
    base_metrics = macro(base_P.numpy(), base_Y)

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
        df[f"base_raw_{d}"] = base_P.numpy()[:, j]
        df[f"raw_{d}"] = raw_P[:, j]
        df[f"vrr_{d}"] = final_P[:, j]
    df.to_parquet(out / "oof_predictions.parquet", index=False)

    state_sha = state_hash(model)
    elapsed = time.time() - t_start
    stats = {
        "arm": a.arm, "weights_key": key, "fold": a.fold, "data_seed": a.data_seed,
        "base_steps": a.steps, "readout_steps": a.readout_steps,
        "n_train": len(lb_train), "n_holdout": len(lb_hold),
        "base_loss_first": losses[0], "base_loss_last": losses[-1],
        "base_loss_mean_last_16": float(np.mean(losses[-16:])),
        "readout_loss_first": readout_losses[0], "readout_loss_last": readout_losses[-1],
        "base_raw_metrics": base_metrics, "raw_metrics": raw_metrics,
        "final_vrr_metrics": final_metrics,
        "model_state_sha256": state_sha,
        "weight_stats": weight_stats,
        "gpu_seconds": elapsed,
        "checkpoint_written": False,
    }
    write_json(out / "train_stats.json", stats)
    write_json(out / "label_isolation.json", {
        "fold": a.fold, "data_seed": a.data_seed,
        "train_n": 400, "holdout_n": 100,
        "holdout_labels_used_in_training": False,
        "holdout_labels_used_for_metrics_only": True,
        "holdout_text_used_in_idf": False,
        "holdout_text_used_in_training": False,
        "dev_read": False, "test_read": False,
        "unlabeled_labels_used": False, "pseudo_labels_used": False,
        "teacher_used": False, "external_lexicon_used": False,
        "unlabeled_forward_pass": False,
        "note": "IDF is a fixed token-frequency table estimated from id/text only. "
                "The 400 fold-0 train labels supervise the head; the 100 holdout "
                "labels are used only after all predictions are frozen.",
    })
    config = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "out_dir": str(out), "device": str(dev), "ts": now_iso(),
        "git_commit": git_commit(REPO),
        "prereg_sha256": file_hash(a.prereg),
        "idf_sha256": file_hash(a.idf),
        "train_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
        "holdout_ids_sha256": hashlib.sha256("\n".join(sorted(hold_ids)).encode()).hexdigest(),
        "model_state_sha256": state_sha,
        "weight_stats": weight_stats,
        "gpu_seconds": elapsed,
    }
    config["config_hash"] = canonical_hash(config)
    write_json(out / "run_config.json", config)
    print(json.dumps({"arm": a.arm, "raw": raw_metrics["macro"],
                      "final_vrr": final_metrics["macro"],
                      "model_state_sha256": state_sha,
                      "gpu_seconds": elapsed}, indent=2))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
