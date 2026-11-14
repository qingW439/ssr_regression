#!/usr/bin/env python3
"""P0/P1/P2 causal diagnosis on the fixed internal 320/80 split.

P0: L1 only
P1: L1 + labeled ARC
P2: L1 + labeled ARC + unlabeled ARC
Same UVR init, data, 3200/16/1e-5/WD5e-4/layer-decay0.75, seed and eval.
"""
import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

ROOT = Path("/root/autodl-tmp/rankup_project")
sys.path.insert(0, str(ROOT / "Semi-Supervised-Regression-comp2"))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402
from scripts.vad_research.train_acvr import mask_tokens  # noqa: E402

DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
AV = ROOT / "Semi-Supervised-Regression-avrrc/outputs"
DIMS = ["V", "A", "D"]


class Texts(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i]


class TextsIdx(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return i, self.texts[i]


def pool(states, mask):
    m = mask.unsqueeze(-1).to(states.dtype)
    return (states * m).sum(1) / m.sum(1).clamp_min(1)


def forward_arc(model, arc, batch, dropout):
    states = model.encoder(**batch, return_dict=True).last_hidden_state
    feat = pool(states, batch["attention_mask"])
    pred = model.head(dropout(feat))
    logits = arc(feat).view(-1, 3, 2)
    return pred, logits


def soft_rank_loss(logits, targets):
    pair = logits[:, None, :, :] - logits[None, :, :, :]
    diff = targets[:, None, :] - targets[None, :, :]
    p0 = 0.5 * (1.0 + torch.sign(diff))
    eye = torch.eye(len(targets), dtype=torch.bool, device=targets.device)[:, :, None]
    p0 = torch.where(eye, torch.zeros_like(p0), p0)
    logp = F.log_softmax(pair, dim=-1)
    valid = ~eye
    loss = -(p0 * logp[..., 0] + (1 - p0) * logp[..., 1])
    return loss[valid.expand_as(loss)].mean()


def unlabeled_rank_loss(weak, strong, temp=0.5, cutoff=0.95):
    wp = weak.unsqueeze(1) - weak.unsqueeze(0)
    sp = strong.unsqueeze(1) - strong.unsqueeze(0)
    with torch.no_grad():
        conf = wp.softmax(-1).max(-1).values
        pseudo = (wp / temp).softmax(-1).argmax(-1)
        eye = torch.eye(len(weak), dtype=torch.bool, device=weak.device)[:, :, None]
        mask = (conf >= cutoff) & ~eye.expand(-1, -1, 3)
    if mask.sum() == 0:
        return sp.sum() * 0.0, 0.0, 0
    return F.cross_entropy(sp[mask], pseudo[mask]), float(mask.float().mean()), int(mask.sum())


def unlabeled_vad_consistency(pred_strong, pred_weak):
    target = pred_weak.detach()
    diff = pred_strong - target
    loss = (diff ** 2).mean()
    active = float((diff.abs() > 0).float().mean())
    nearzero = float((diff.abs() < 1e-6).float().mean())
    return loss, 1.0, int(diff.numel()), active, nearzero


def param_groups(model, base_lr, decay):
    groups = [{"params": list(model.encoder.embeddings.parameters()), "lr": base_lr * (decay ** 12)}]
    for i, layer in enumerate(model.encoder.encoder.layer):
        groups.append({"params": list(layer.parameters()), "lr": base_lr * (decay ** (11 - i))})
    groups.append({"params": list(model.head.parameters()), "lr": base_lr})
    return groups


def split_320_80(y, seed=20261111):
    rng = np.random.default_rng(seed)
    q = pd.qcut(y[:, 0], 4, labels=False, duplicates="drop")
    tr, va = [], []
    for k in np.unique(q):
        idx = np.where(q == k)[0]; rng.shuffle(idx)
        n_va = max(1, int(round(len(idx) * 0.2)))
        va.extend(idx[:n_va].tolist()); tr.extend(idx[n_va:].tolist())
    while len(va) > 80: tr.append(va.pop())
    while len(va) < 80: va.append(tr.pop())
    return np.array(tr), np.array(va)


def metrics(Y, P):
    per = {}
    for i, d in enumerate(DIMS):
        y, x = Y[:, i], P[:, i]
        q = np.quantile(y, [0.2, 0.4, 0.6, 0.8])
        mid = (y >= q[1]) & (y <= q[2]); tail = (y < q[0]) | (y > q[3])
        per[d] = {"mae": float(np.abs(x - y).mean() * 4),
                  "pearson": float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-12 else 0.0,
                  "ccc": float(2 * ((x - x.mean()) * (y - y.mean())).mean() /
                               (x.var() + y.var() + (x.mean() - y.mean()) ** 2 + 1e-12)),
                  "r2": float(1 - ((y - x) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                  "sd_ratio": float(x.std() / (y.std() + 1e-12)),
                  "mid_mae": float(np.abs(x[mid] - y[mid]).mean() * 4),
                  "tail_mae": float(np.abs(x[tail] - y[tail]).mean() * 4)}
    return {"mae": float(np.mean([v["mae"] for v in per.values()])),
            "pearson": float(np.mean([v["pearson"] for v in per.values()])),
            "ccc": float(np.mean([v["ccc"] for v in per.values()])),
            "r2": float(np.mean([v["r2"] for v in per.values()])),
            "sd_ratio": float(np.mean([v["sd_ratio"] for v in per.values()])),
            "mid_mae": float(np.mean([v["mid_mae"] for v in per.values()])),
            "tail_mae": float(np.mean([v["tail_mae"] for v in per.values()])),
            "per_dim": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("P0", "P1", "P2", "P2_iso", "UVC", "RDA"), required=True)
    ap.add_argument("--ulb-path", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0, choices=(0,1,2))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")
    out = args.out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    lb = read_gold(DATA / f"lb500_s{args.seed}/train_lb.parquet", expected_n=500)
    man = json.loads((AV / ("p0" if args.seed == 0 else f"p0_s{args.seed}") / "fold_manifest.json").read_text())
    hold = set(man["fold_ids"][str(args.fold)])
    outer = lb[~lb["id"].isin(hold)].reset_index(drop=True)
    itr, iva = split_320_80(outer[["V_norm", "A_norm", "D_norm"]].to_numpy(), 20261111)
    tr = outer.iloc[itr].reset_index(drop=True); va = outer.iloc[iva].reset_index(drop=True)
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(args.ulb_path if args.ulb_path is not None else (DATA / f"lb500_s{s}/train_ulb.parquet"))
        sets.append(set(u["id"])); texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]
    set_seed(1000 * args.seed + args.fold)
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    use_arc = args.arm in ("P1", "P2", "P2_iso", "UVC", "RDA")
    use_rda = args.arm == "RDA"
    arc = torch.nn.Linear(768, 6).to(dev) if use_arc else None
    params = param_groups(model, 1e-5, 0.75)
    if arc is not None: params.append({"params": list(arc.parameters()), "lr": 1e-5})
    opt = torch.optim.AdamW(params, weight_decay=5e-4)
    lb_dl = DataLoader(GoldData(tr), batch_size=16, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * args.seed + args.fold))
    lb_it = iter(lb_dl)
    rda_raw = np.zeros((len(corpus), 3), dtype=np.float32)
    rda_ref = np.zeros_like(rda_raw)
    sorted_lb = np.sort(tr[["V_norm", "A_norm", "D_norm"]].to_numpy(np.float32), axis=0)
    if use_rda:
        model.eval()
        with torch.inference_mode():
            init_dl = DataLoader(Texts(corpus), batch_size=32, shuffle=False,
                                 collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                          max_length=128, return_tensors="pt"))
            pos = 0
            for ub0 in init_dl:
                ub0 = {k: v.to(dev) for k, v in ub0.items()}
                p0 = model(**ub0).float().cpu().numpy()
                rda_raw[pos:pos + len(p0)] = p0
                pos += len(p0)

        def apply_rda():
            for d in range(3):
                order = np.argsort(rda_raw[:, d])
                target = np.interp(np.linspace(0.0, 1.0, len(order)),
                                   np.linspace(0.0, 1.0, len(sorted_lb)),
                                   sorted_lb[:, d])
                rda_ref[order, d] = target

        apply_rda()
    if use_rda:
        ulb_dl = DataLoader(TextsIdx(corpus), batch_size=16, shuffle=True,
                            collate_fn=lambda z: (
                                tok([t for _, t in z], padding=True, truncation=True,
                                    max_length=128, return_tensors="pt"),
                                torch.tensor([i for i, _ in z], dtype=torch.long)),
                            generator=torch.Generator().manual_seed(19_000 + 100 * args.seed + args.fold))
    else:
        ulb_dl = DataLoader(Texts(corpus), batch_size=16, shuffle=True,
                            collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                     max_length=128, return_tensors="pt"),
                            generator=torch.Generator().manual_seed(19_000 + 100 * args.seed + args.fold))
    ulb_it = iter(ulb_dl)
    logs = []
    pair_logs = []
    for step in range(3200):
        model.train()
        try: b, y, _ = next(lb_it)
        except StopIteration: lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        if use_arc:
            pred, logits = forward_arc(model, arc, b, model.dropout)
        else:
            pred = model(**b)
        loss_reg = F.l1_loss(pred, y)
        loss_arc = None; cov = 0.0; npair = 0; active = 0.0; nearzero = 0.0
        loss_rda = None; warm = 0.0
        if use_arc:
            loss_arc = soft_rank_loss(logits, y)
            if args.arm in ("P2", "P2_iso", "UVC", "RDA"):
                try: ub_item = next(ulb_it)
                except StopIteration: ulb_it = iter(ulb_dl); ub_item = next(ulb_it)
                if use_rda:
                    ub, ub_idx = ub_item; ub_idx = ub_idx.to(dev)
                else:
                    ub = ub_item; ub_idx = None
                ub = {k: v.to(dev) for k, v in ub.items()}
                pred_w, weak = forward_arc(model, arc, ub, model.dropout)
                strong_tok = mask_tokens(ub, tok, 0.15)
                pred_s, strong = forward_arc(model, arc, strong_tok, model.dropout)
                if use_rda:
                    rda_raw[ub_idx.detach().cpu().numpy()] = pred_w.detach().cpu().numpy()
                    if (step + 1) % 1024 == 0:
                        apply_rda()
                    target = torch.tensor(rda_ref[ub_idx.detach().cpu().numpy()], device=dev)
                    loss_rda = F.mse_loss(pred_s, target)
                    warm = min(1.0, (step + 1) / (0.4 * 3200))
                    cov = 1.0; npair = int(pred_s.numel()); active = 1.0
                elif args.arm in ("P2", "P2_iso"):
                    lu, cov, npair = unlabeled_rank_loss(weak, strong)
                    loss_arc = loss_arc + lu
                else:
                    lu, cov, npair, active, nearzero = unlabeled_vad_consistency(pred_s, pred_w)
                    loss_arc = loss_arc + lu
    # gradient diagnostics at selected steps
        grad_diag = None
        if use_arc and step in (0, 400, 800, 1600, 2400, 3199):
            enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
            g1 = torch.autograd.grad(loss_reg, enc_params, retain_graph=True, allow_unused=True)
            g1 = [torch.zeros_like(p) if g is None else g for g, p in zip(g1, enc_params)]
            g2 = torch.autograd.grad(loss_arc, enc_params, retain_graph=True, allow_unused=True)
            g2 = [torch.zeros_like(p) if g is None else g for g, p in zip(g2, enc_params)]
            n1 = torch.sqrt(sum((g ** 2).sum() for g in g1))
            n2 = torch.sqrt(sum((g ** 2).sum() for g in g2))
            dot = sum((a * b).sum() for a, b in zip(g1, g2))
            cos = float(dot / (n1 * n2 + 1e-12))
            grad_diag = {"step": step + 1, "l1_grad": float(n1), "arc_grad": float(n2), "cosine": cos}
        total = loss_reg + (0.2 * loss_arc if use_arc else 0.0)
        if use_rda:
            total = total + 1.0 * warm * loss_rda
        opt.zero_grad(set_to_none=True); total.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + (list(arc.parameters()) if arc else []), 1.0)
        opt.step()
        if grad_diag:
            logs.append(grad_diag)
        if (step + 1) % 800 == 0:
            row = {"step": step + 1, "reg": float(loss_reg),
                   "arc": float(loss_arc) if use_arc else None,
                   "coverage": cov, "pairs": npair,
                   "active_fraction": active, "nearzero_fraction": nearzero}
            pair_logs.append(row)
            print(json.dumps(row), flush=True)
    model.eval()

    def predict_with(net, df):
        b = tok(df["text"].tolist(), padding=True, truncation=True, max_length=128, return_tensors="pt")
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.no_grad():
            return net(**b).float().cpu().numpy()

    Pva_base = predict_with(model, va)
    rank_acc = None; margin_mean = None
    if use_arc:
        b = tok(va["text"].tolist(), padding=True, truncation=True, max_length=128, return_tensors="pt")
        b = {k: v.to(dev) for k, v in b.items()}
        states = model.encoder(**b, return_dict=True).last_hidden_state
        feat = pool(states, b["attention_mask"])
        lg = arc(feat).view(-1, 3, 2)
        score = (lg[..., 0] - lg[..., 1])
        yv = torch.tensor(va[["V_norm", "A_norm", "D_norm"]].to_numpy(), device=dev)
        diff = yv[:, None, :] - yv[None, :, :]
        sd = score[:, None, :] - score[None, :, :]
        eye = torch.eye(len(yv), dtype=torch.bool, device=dev)[:, :, None]
        valid = ~eye
        correct = ((torch.sign(diff) == torch.sign(sd)) | (diff == 0))[valid.expand_as(diff)]
        rank_acc = float(correct.float().mean())
        margin_mean = float(sd[valid.expand_as(sd)].abs().mean())

    # frozen-style 96-step pointwise readout on the 320 inner-train rows
    readout = copy.deepcopy(model).to(dev)
    readout.train()
    opt_ro = torch.optim.AdamW(readout.parameters(), lr=5e-6, weight_decay=0.01)
    ro_dl = DataLoader(GoldData(tr), batch_size=16, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(17_000 + 100 * args.seed + args.fold))
    ro_it = iter(ro_dl)
    for rs in range(96):
        try: rb, ry, _ = next(ro_it)
        except StopIteration: ro_it = iter(ro_dl); rb, ry, _ = next(ro_it)
        rb = {k: v.to(dev) for k, v in rb.items()}; ry = ry.to(dev)
        loss_ro = F.l1_loss(readout(**rb), ry)
        opt_ro.zero_grad(set_to_none=True); loss_ro.backward()
        torch.nn.utils.clip_grad_norm_(readout.parameters(), 1.0)
        opt_ro.step()
    readout.eval()
    Pva = predict_with(readout, va)
    Yva = va[["V_norm", "A_norm", "D_norm"]].to_numpy()
    rep = {"arm": args.arm, "seed": args.seed, "fold": args.fold,
           "n_train": len(tr), "n_val": len(va),
           "base_metrics": metrics(Yva, Pva_base),
           "metrics": metrics(Yva, Pva),
           "grad_logs": logs, "pair_logs": pair_logs, "rank_acc": rank_acc, "margin_mean": margin_mean}
    (out / "result.json").write_text(json.dumps(rep, indent=2) + "\n")
    torch.save({"model": model.state_dict(), "arc": arc.state_dict() if arc is not None else None,
                "arm": args.arm, "seed": args.seed, "fold": args.fold}, out / "base.pth")
    torch.save({"model": readout.state_dict(), "arm": args.arm, "seed": args.seed,
                "fold": args.fold, "readout_steps": 96}, out / "readout.pth")
    print("DONE", args.arm, args.seed, rep["metrics"]["mae"])


if __name__ == "__main__":
    main()



