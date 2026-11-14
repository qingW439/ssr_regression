#!/usr/bin/env python3
"""P0/P1/P2 causal diagnosis on the fixed internal 320/80 split.

P0: L1 only
P1: L1 + labeled ARC
P2: L1 + labeled ARC + unlabeled ARC
Same UVR init, data, 3200/16/1e-5/WD5e-4/layer-decay0.75, seed and eval.
"""
import argparse
import copy
import hashlib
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


def pool(states, mask):
    m = mask.unsqueeze(-1).to(states.dtype)
    return (states * m).sum(1) / m.sum(1).clamp_min(1)


def forward_arc(model, arc, batch, dropout):
    states = model.encoder(**batch, return_dict=True).last_hidden_state
    feat = pool(states, batch["attention_mask"])
    pred = model.head(dropout(feat))
    logits = arc(feat).view(-1, 3, 2)
    return pred, logits


def encode_feat(model, batch):
    states = model.encoder(**batch, return_dict=True).last_hidden_state
    return pool(states, batch["attention_mask"])


def build_partner_map(model, tok, anchors, candidates, device, pool_name, k=5, seed=20261114):
    """Frozen UVR cosine top-k, then one fixed-RNG choice per anchor."""
    model.eval()

    def embed(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 128):
                b = tok(texts[i:i + 128], padding=True, truncation=True, max_length=128,
                        return_tensors="pt")
                b = {kk: vv.to(device) for kk, vv in b.items()}
                out.append(encode_feat(model, b).float().cpu().numpy())
        z = np.concatenate(out, 0)
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)

    za = embed(anchors["text"].astype(str).tolist())
    zc = embed(candidates["text"].astype(str).tolist())
    cand_text = candidates["text"].astype(str).tolist()
    rng = np.random.default_rng(seed)
    mapping, rows = {}, []
    for ai, (aid, atext) in enumerate(zip(anchors["id"].astype(str), anchors["text"].astype(str))):
        sims = zc @ za[ai]
        valid = np.array([t != atext for t in cand_text])
        idx = np.where(valid)[0]
        if len(idx) == 0:
            raise RuntimeError("No eligible partner")
        top = idx[np.argsort(-sims[idx])[:k]]
        pick = int(rng.choice(top))
        mapping[aid] = pick
        rows.append({"anchor_id": aid, "partner_id": str(candidates.iloc[pick]["id"]),
                     "candidate_index": pick, "cosine": float(sims[pick]),
                     "top5_cosine": [float(sims[j]) for j in top]})
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return mapping, rows, digest


def anchored_mix_loss(pred_mix, y_mix):
    return F.l1_loss(pred_mix, y_mix)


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
    ap.add_argument("--arm", choices=("P1", "LU", "LL"), required=True)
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
    ulb = pd.read_parquet(args.ulb_path if args.ulb_path is not None else (DATA / f"lb500_s{args.seed}/train_ulb.parquet"))
    ulb = ulb.reset_index(drop=True)
    if set(ulb["id"].astype(str)) & set(va["id"].astype(str)):
        raise RuntimeError("Unlabeled pool has validation ID overlap")
    if set(ulb["text"].astype(str)) & set(va["text"].astype(str)):
        raise RuntimeError("Unlabeled pool has validation text overlap")
    corpus = ulb["text"].astype(str).tolist()
    set_seed(1000 * args.seed + args.fold)
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    use_arc = args.arm in ("P1", "LU", "LL")
    arc = torch.nn.Linear(768, 6).to(dev) if use_arc else None
    params = param_groups(model, 1e-5, 0.75)
    if arc is not None: params.append({"params": list(arc.parameters()), "lr": 1e-5})
    opt = torch.optim.AdamW(params, weight_decay=5e-4)
    use_mix = args.arm in ("LU", "LL")
    partner_map = None; partner_rows = None; partner_hash = None
    lab_map = {str(r.id): (str(r.text), np.array([r.V_norm, r.A_norm, r.D_norm], dtype=np.float32))
               for r in tr.itertuples(index=False)} if args.arm == "LL" else {}
    if use_mix:
        cand = ulb if args.arm == "LU" else tr
        partner_map, partner_rows, partner_hash = build_partner_map(
            model, tok, tr, cand, dev, args.arm, k=5, seed=20261114 + args.seed * 10 + args.fold)
        (out / f"pair_map_{args.arm}.json").write_text(json.dumps(
            {"hash": partner_hash, "n": len(partner_rows), "rows": partner_rows}, indent=2) + "\n")
    lb_dl = DataLoader(GoldData(tr), batch_size=16, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * args.seed + args.fold))
    lb_it = iter(lb_dl)
    ulb_dl = DataLoader(Texts(corpus), batch_size=16, shuffle=True,
                        collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                 max_length=128, return_tensors="pt"),
                        generator=torch.Generator().manual_seed(19_000 + 100 * args.seed + args.fold))
    ulb_it = iter(ulb_dl)
    logs = []
    for step in range(3200):
        model.train()
        try: b, y, bids = next(lb_it)
        except StopIteration: lb_it = iter(lb_dl); b, y, bids = next(lb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        if use_arc:
            pred, logits = forward_arc(model, arc, b, model.dropout)
        else:
            pred = model(**b)
        loss_reg = F.l1_loss(pred, y)
        loss_arc = None; cov = 0.0; npair = 0
        loss_mix = None
        if use_arc:
            loss_arc = soft_rank_loss(logits, y)
        if use_mix:
            ids = [str(x) for x in bids]
            ptexts, plabels = [], []
            for aid in ids:
                pick = partner_map[aid]
                if args.arm == "LU":
                    ptexts.append(str(ulb.iloc[pick]["text"]))
                else:
                    ptexts.append(str(tr.iloc[pick]["text"]))
                    plabels.append([tr.iloc[pick]["V_norm"], tr.iloc[pick]["A_norm"], tr.iloc[pick]["D_norm"]])
            pb = tok(ptexts, padding=True, truncation=True, max_length=128, return_tensors="pt")
            pb = {k: v.to(dev) for k, v in pb.items()}
            z_l = encode_feat(model, b)
            z_p = encode_feat(model, pb)
            z_mix = 0.75 * z_l + 0.25 * z_p
            pred_mix = model.head(model.dropout(z_mix))
            if args.arm == "LU":
                with torch.no_grad():
                    y_p = model.head(model.dropout(z_p)).detach()
                y_mix = 0.75 * y + 0.25 * y_p
            else:
                y_p = torch.tensor(plabels, dtype=torch.float32, device=dev)
                y_mix = 0.75 * y + 0.25 * y_p
            loss_mix = F.l1_loss(pred_mix, y_mix)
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
        if use_mix:
            total = total + 0.1 * loss_mix
        opt.zero_grad(set_to_none=True); total.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + (list(arc.parameters()) if arc else []), 1.0)
        opt.step()
        if grad_diag:
            logs.append(grad_diag)
        if (step + 1) % 800 == 0:
            print(json.dumps({"step": step + 1, "reg": float(loss_reg),
                              "arc": float(loss_arc) if use_arc else None,
                              "mix": float(loss_mix) if loss_mix is not None else None,
                              "pair_hash": partner_hash}), flush=True)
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
           "grad_logs": logs, "rank_acc": rank_acc, "margin_mean": margin_mean,
           "pair_hash": partner_hash, "pair_map": f"pair_map_{args.arm}.json" if use_mix else None,
           "mix_lambda": 0.75 if use_mix else None, "mix_weight": 0.1 if use_mix else None}
    (out / "result.json").write_text(json.dumps(rep, indent=2) + "\n")
    torch.save({"model": model.state_dict(), "arc": arc.state_dict() if arc is not None else None,
                "arm": args.arm, "seed": args.seed, "fold": args.fold}, out / "base.pth")
    torch.save({"model": readout.state_dict(), "arm": args.arm, "seed": args.seed,
                "fold": args.fold, "readout_steps": 96}, out / "readout.pth")
    print("DONE", args.arm, args.seed, rep["metrics"]["mae"])


if __name__ == "__main__":
    main()


