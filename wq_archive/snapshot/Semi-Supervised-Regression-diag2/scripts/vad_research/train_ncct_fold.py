#!/usr/bin/env python3
"""Neighborhood Contrastive Co-Training (NCCT) pilot.

A new unlabeled signal beyond dropout-SimCSE: the frozen UVR-SimCSE kNN graph
defines semantic neighbour pairs.  During supervised fine-tuning we add a
paired-neighbour InfoNCE term on unlabeled text.  The graph is label-free and
fixed; no pseudo-labels or VAD labels for unlabeled items are used.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
GRAPH = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-diag2/outputs/diag2/uvr_graph_pairs.npz")


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return F.normalize((states * m).sum(1) / m.sum(1).clamp_min(1), dim=-1)


def encode_pool(model, batch):
    states = model.encoder(**batch, return_dict=True).last_hidden_state
    return pool(states, batch["attention_mask"])


def graph_loss(model, batch, temp=0.1):
    z = encode_pool(model, batch)
    logits = z @ z.t() / temp
    n = len(z); half = n // 2
    logits = logits.masked_fill(torch.eye(n, dtype=torch.bool, device=z.device), -1e9)
    logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    pos = 0.5 * (logp[torch.arange(half), torch.arange(half, n)].mean() +
                 logp[torch.arange(half, n), torch.arange(half)].mean())
    return -pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--data-seed", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--pretrain-path", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pairs-per-step", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad-norm", type=float, default=1.0)
    ap.add_argument("--graph-mode", choices=("neighbor", "shuffled", "none"), default="neighbor")
    ap.add_argument("--rho", type=float, default=0.1)
    ap.add_argument("--aux-temp", type=float, default=0.1)
    ap.add_argument("--sup-steps", type=int, default=96)
    ap.add_argument("--sup-lr", type=float, default=5e-6)
    ap.add_argument("--sup-batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    set_seed(1000 * a.data_seed + a.fold)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)

    lb = read_gold(DATA / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold = set(man["fold_ids"][str(a.fold)])
    tr = [i for i in lb["id"] if i not in hold]
    lb_tr = lb[lb["id"].isin(tr)].reset_index(drop=True)
    lb_ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
    if len(tr) != 400 or len(hold) != 100:
        raise ValueError("bad fold")

    g = np.load(GRAPH, allow_pickle=True)
    gids = list(g["ids"]); pairs = g["pairs"]
    texts = {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in gids]
    if a.graph_mode == "shuffled":
        pairs = pairs.copy()
        perm = np.random.default_rng(123).permutation(len(pairs))
        pairs[:, 1] = pairs[perm, 1]
    pair_text = np.array([(corpus[i], corpus[j]) for i, j in pairs], dtype=object)
    print(f"graph pairs={len(pair_text)} mode={a.graph_mode}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    lb_dl = DataLoader(GoldData(lb_tr), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * a.data_seed + a.fold))
    lb_it = iter(lb_dl)
    gen = torch.Generator().manual_seed(19_000 + 100 * a.data_seed + a.fold)
    lam = 0.0; diag = []
    for step in range(a.steps):
        model.train()
        try:
            b, y, _ = next(lb_it)
        except StopIteration:
            lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        loss_sup = F.l1_loss(model(**b), y)
        if a.graph_mode != "none":
            idx = torch.randint(0, len(pair_text), (a.pairs_per_step,), generator=gen).numpy()
            rows = pair_text[idx]
            flat = [t for pair in rows for t in pair]
            ub = tok(flat, padding=True, truncation=True, max_length=128, return_tensors="pt")
            ub = {k: v.to(dev) for k, v in ub.items()}
            loss_aux = graph_loss(model, ub, a.aux_temp)
            if step == 0:
                params = [p for p in model.parameters() if p.requires_grad]
                gs = torch.autograd.grad(loss_sup, params, retain_graph=True, allow_unused=True)
                ga = torch.autograd.grad(loss_aux, params, retain_graph=True, allow_unused=True)
                ns = torch.sqrt(sum((x.float() ** 2).sum() for x in gs if x is not None))
                na = torch.sqrt(sum((x.float() ** 2).sum() for x in ga if x is not None))
                lam = min(a.rho * float(ns) / max(float(na), 1e-8), 100.0)
                diag.append({"step": 0, "grad_sup": float(ns), "grad_aux": float(na),
                             "aux_loss": float(loss_aux), "lambda": lam})
                print(f"[step0] |g_sup|={float(ns):.4f} |g_aux|={float(na):.4f} "
                      f"aux_loss={float(loss_aux):.4f} lambda={lam:.4f}", flush=True)
            loss = loss_sup + lam * loss_aux
        else:
            loss = loss_sup
        opt.zero_grad(set_to_none=True); loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        if (step + 1) % 128 == 0:
            print(f"step {step+1}/{a.steps} loss={float(loss):.6f}", flush=True)

    set_seed(a.fold)
    opt2 = torch.optim.AdamW(model.parameters(), lr=a.sup_lr, weight_decay=a.weight_decay)
    dl = DataLoader(GoldData(lb_tr), batch_size=a.sup_batch_size, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(17_000 + a.fold))
    it = iter(dl)
    for step in range(a.sup_steps):
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(dl); b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        opt2.zero_grad(set_to_none=True); loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt2.step()

    model.eval()
    dl = DataLoader(GoldData(lb_ho), batch_size=32, shuffle=False, collate_fn=TextCollator(tok, 128))
    ys, ps, ids = [], [], []
    with torch.inference_mode():
        for b, y, bid in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            ps.append(model(**b).float().cpu().numpy()); ys.append(y.numpy()); ids.extend(bid)
    Y, P = np.concatenate(ys), np.concatenate(ps)
    pd.DataFrame({"id": ids, "fold": a.fold,
                  "y_V": Y[:, 0], "y_A": Y[:, 1], "y_D": Y[:, 2],
                  "raw_V": P[:, 0], "raw_A": P[:, 1], "raw_D": P[:, 2]}).to_parquet(
        out / "oof_predictions.parquet", index=False)
    (out / "run_config.json").write_text(json.dumps({
        **vars(a), "out_dir": str(out), "lambda": lam, "diag": diag}, indent=2, default=str) + "\n")
    print(f"FOLD {a.fold} seed{a.data_seed} MAE={float(np.abs(P-Y).mean()*4):.6f} lambda={lam:.4f}", flush=True)


if __name__ == "__main__":
    main()
