#!/usr/bin/env python3
"""Train one SNCP arm (nn / rnd) for seed0/fold0.

`nn`  : raw RoBERTa -> 1 epoch semantic-neighbour InfoNCE -> 1600 L1 + 96 readout
`rnd` : raw RoBERTa -> 1 epoch random-positive InfoNCE -> identical supervised recipe

No checkpoint is written.  No holdout labels in training.  No DEV/TEST.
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import (  # noqa: E402
    GoldData, NORM_COLUMNS, TextCollator,
)
from scripts.vad_research.train_acvr import encode, knn_calibrate  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import set_seed  # noqa: E402
from sncp_common import (  # noqa: E402
    CANDIDATE, DATA_ROOT, DIMS, MANIFEST, PRETRAIN_RAW, TASK_ID, canonical_hash,
    file_hash, git_commit, load_fold, macro, now_iso, mean_pool, pool, state_hash,
    write_json,
)

LABELLED_LOADER_SEED = 31_000
READOUT_LOADER_SEED = 17_000
PRETRAIN_SEED = 20261105


class VADRegressor(nn.Module):
    def __init__(self, model_name, dropout=0.1, offline=True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=offline)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                  nn.Linear(hidden, 3))

    def forward(self, input_ids, attention_mask, **kwargs):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              return_dict=True).last_hidden_state
        return self.head(self.dropout(mean_pool(states, attention_mask)))


class PairDataset(Dataset):
    def __init__(self, anchors, positives, texts):
        if len(anchors) != len(positives):
            raise ValueError("pair length mismatch")
        self.anchors = anchors
        self.positives = positives
        self.texts = texts

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, i):
        return self.texts[int(self.anchors[i])], self.texts[int(self.positives[i])]


@torch.inference_mode()
def predict_texts(model, texts, tok, dev, bs=32, max_len=128):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i + bs]), padding=True, truncation=True,
                max_length=max_len, return_tensors="pt")
        b = {k: v.to(dev) for k, v in b.items()}
        out.append(model(**b).cpu())
    return torch.cat(out)


def pretrain(model, tok, dataset, dev, args):
    dl = DataLoader(dataset, batch_size=args.pretrain_batch_size, shuffle=True,
                    collate_fn=lambda b: b,
                    generator=torch.Generator().manual_seed(PRETRAIN_SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr,
                            weight_decay=args.weight_decay)
    losses = []
    model.train()
    for step, batch in enumerate(dl):
        anchors = [x[0] for x in batch]
        positives = [x[1] for x in batch]
        if len(anchors) < 2:
            continue
        ba = tok(anchors, padding=True, truncation=True, max_length=args.max_len,
                 return_tensors="pt")
        bp = tok(positives, padding=True, truncation=True, max_length=args.max_len,
                 return_tensors="pt")
        ba = {k: v.to(dev) for k, v in ba.items()}
        bp = {k: v.to(dev) for k, v in bp.items()}
        za = pool(model.encoder(**ba, return_dict=True).last_hidden_state,
                  ba["attention_mask"])
        zp = pool(model.encoder(**bp, return_dict=True).last_hidden_state,
                  bp["attention_mask"])
        logits = za @ zp.t() / args.pretrain_temp
        labels = torch.arange(len(za), device=dev)
        loss = 0.5 * (F.cross_entropy(logits, labels)
                      + F.cross_entropy(logits.t(), labels))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 25 == 0 or step == 0:
            print(f"[pretrain] step {step+1}/{len(dl)} loss={losses[-1]:.5f}", flush=True)
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("nn", "rnd"), required=True)
    ap.add_argument("--pairs", type=Path, default=Path("outputs/sncp/pairs/pairs.npz"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--pretrain-path", type=Path, default=PRETRAIN_RAW)
    ap.add_argument("--prereg", type=Path, default=Path("docs/M1_SNCP_PREREG_20261106.md"))
    ap.add_argument("--pretrain-batch-size", type=int, default=64)
    ap.add_argument("--pretrain-lr", type=float, default=3e-5)
    ap.add_argument("--pretrain-temp", type=float, default=0.2)
    ap.add_argument("--max-pairs", type=int, default=0, help="0 = all pairs")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--readout-steps", type=int, default=96)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--readout-batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--readout-lr", type=float, default=5e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=128)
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
    lb_train, lb_hold = fold["lb_train"], fold["lb_hold"]
    texts = fold["ulb_text"]
    train_ids, hold_ids = fold["train_ids"], fold["hold_ids"]
    if len(train_ids) != 400 or len(hold_ids) != 100:
        raise ValueError("bad fold")

    z = np.load(a.pairs, allow_pickle=True)
    if [str(x) for x in z["ulb_ids"]] != list(fold["ulb_ids"]):
        raise ValueError("pair corpus ids != fold corpus")
    anchor = z["anchor"].astype(np.int64)
    positive = z["positive" if a.arm == "nn" else "rnd_positive"].astype(np.int64)
    if a.max_pairs and a.max_pairs < len(anchor):
        anchor, positive = anchor[:a.max_pairs], positive[:a.max_pairs]
    pairs_sha = hashlib.sha256(anchor.tobytes() + positive.tobytes()).hexdigest()

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True,
                                        use_fast=True)
    model = VADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    pretrain_losses = pretrain(model, tok, PairDataset(anchor, positive, texts), dev, a)

    # ---- supervised base: identical to the canonical 1600+96 recipe ----
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    dl = DataLoader(GoldData(lb_train), batch_size=a.batch_size, shuffle=True,
                    collate_fn=TextCollator(tok, a.max_len),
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
                            collate_fn=TextCollator(tok, a.max_len),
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
        l_y = torch.tensor(lb_train.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32), device=dev)
        qcal = knn_calibrate(raw_P.to(dev), h_feat, l_feat, l_y, 20, 0.1, 0.4, 0.3)
        # VRR variance restoration uses the unlabeled-corpus mean as the centering anchor
        ulb_P = predict_texts(model, texts, tok, dev, bs=64)
        mu = ulb_P.mean(0).to(dev)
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
        "arm": a.arm, "fold": a.fold, "data_seed": a.data_seed,
        "pretrain_steps": len(pretrain_losses),
        "pretrain_loss_first": pretrain_losses[0] if pretrain_losses else None,
        "pretrain_loss_last": pretrain_losses[-1] if pretrain_losses else None,
        "pretrain_loss_mean_last_16": float(np.mean(pretrain_losses[-16:]))
        if pretrain_losses else None,
        "base_steps": a.steps, "readout_steps": a.readout_steps,
        "n_train": len(lb_train), "n_holdout": len(lb_hold),
        "n_pairs": int(len(anchor)),
        "base_loss_first": losses[0], "base_loss_last": losses[-1],
        "base_loss_mean_last_16": float(np.mean(losses[-16:])),
        "readout_loss_first": readout_losses[0], "readout_loss_last": readout_losses[-1],
        "base_raw_metrics": base_metrics, "raw_metrics": raw_metrics,
        "final_vrr_metrics": final_metrics,
        "model_state_sha256": state_sha,
        "pairs_sha256": pairs_sha,
        "gpu_seconds": elapsed,
        "checkpoint_written": False,
    }
    write_json(out / "train_stats.json", stats)
    write_json(out / "label_isolation.json", {
        "fold": a.fold, "data_seed": a.data_seed,
        "train_n": 400, "holdout_n": 100,
        "holdout_labels_used_in_training": False,
        "holdout_labels_used_for_metrics_only": True,
        "holdout_text_used_in_pretraining": False,
        "holdout_text_used_in_pair_construction": False,
        "dev_read": False, "test_read": False,
        "unlabeled_labels_used": False, "pseudo_labels_used": False,
        "teacher_used": False, "external_lexicon_used": False,
        "unlabeled_forward_pass": True,
        "note": "Pretraining uses only the 6657 unlabeled texts and the fixed "
                "neighbour/random pair list. The 400 fold0 train labels supervise the "
                "head; the 100 holdout labels are used only after all predictions are frozen.",
    })
    config = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "out_dir": str(out), "device": str(dev), "ts": now_iso(),
        "git_commit": git_commit(REPO),
        "prereg_sha256": file_hash(a.prereg),
        "pairs_sha256": pairs_sha,
        "train_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
        "holdout_ids_sha256": hashlib.sha256("\n".join(sorted(hold_ids)).encode()).hexdigest(),
        "model_state_sha256": state_sha,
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
