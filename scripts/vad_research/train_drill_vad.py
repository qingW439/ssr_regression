#!/usr/bin/env python3
"""DRILL-lite for 3D VAD: ordinal bucket distillation from a frozen B2 teacher.

Teacher: the strong UVR supervised base (B2, 1600 steps), frozen.
Student: same encoder + regression head + per-dimension ordinal bucket head.
Unlabeled information: teacher's continuous VAD converted to a soft ordinal
distribution; student matches it on a token-masked strong view.  This replaces
RankUp's hard pseudo-pair ranking with distribution-level ordinal distillation.

Strong recipe: 1600 + 96, lr 1e-4, bs 64.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/vad_research"))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402
from train_acvr import mask_tokens  # noqa: E402

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
B2 = ROOT / "Semi-Supervised-Regression-comp2/outputs/simcse_e0"


class Texts(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i]


def pool(states, mask):
    m = mask.unsqueeze(-1).to(states.dtype)
    return (states * m).sum(1) / m.sum(1).clamp_min(1)


def soft_bucket(target, centers, sigma=0.08):
    d = (target.unsqueeze(-1) - centers.view(1, 1, -1)) ** 2
    p = torch.exp(-d / (2 * sigma ** 2))
    return p / p.sum(-1, keepdim=True).clamp_min(1e-12)




def dda_loss(slog, target):
    ps = torch.softmax(slog, -1)
    pt = target
    idx = pt.argmax(-1, keepdim=True)
    pt_t = pt.gather(-1, idx)
    ps_t = ps.gather(-1, idx)
    pt_bin = torch.cat([pt_t, 1 - pt_t], -1)
    ps_bin = torch.cat([ps_t, 1 - ps_t], -1).clamp_min(1e-8)
    bin_kl = (pt_bin * (pt_bin.clamp_min(1e-8).log() - ps_bin.log())).sum(-1).mean()
    qt = pt.scatter(-1, idx, 0)
    qs = ps.scatter(-1, idx, 0)
    qt = qt / qt.sum(-1, keepdim=True).clamp_min(1e-8)
    qs = qs / qs.sum(-1, keepdim=True).clamp_min(1e-8)
    q_kl = (qt * (qt.clamp_min(1e-8).log() - qs.clamp_min(1e-8).log())).sum(-1).mean()
    return bin_kl + 0.1 * q_kl

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--data-seed", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--buckets", type=int, default=10)
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--init-from-teacher", action="store_true")
    ap.add_argument("--dda-beta", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--ulb-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--dist-weight", type=float, default=0.1)
    ap.add_argument("--pseudo-weight", type=float, default=0.5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if not args.smoke:
        assert (args.steps, args.batch_size, args.lr) == (1600, 64, 1e-4), "Strong recipe guard failed"
    set_seed(1000 * args.data_seed + args.fold)
    dev = torch.device("cuda")
    out = args.out_dir.resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    lb = read_gold(DATA / f"lb500_s{args.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(args.manifest.read_text()); hold = set(man["fold_ids"][str(args.fold)])
    tr = [i for i in lb["id"] if i not in hold]
    lb_tr = lb[lb["id"].isin(tr)].reset_index(drop=True)
    lb_ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}/train_ulb.parquet")
        sets.append(set(u["id"])); texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    student = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    teacher = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    teacher_path = args.teacher_ckpt or (B2 / f"seed0_fold{args.fold}/base.pth")
    tck = torch.load(teacher_path, map_location="cpu", weights_only=False)
    teacher.load_state_dict(tck["model"]); teacher.eval()
    if args.init_from_teacher:
        student.load_state_dict(tck["model"])
    for p in teacher.parameters(): p.requires_grad_(False)
    dist_head = torch.nn.Linear(768, 3 * args.buckets).to(dev)
    opt = torch.optim.AdamW(list(student.parameters()) + list(dist_head.parameters()),
                            lr=args.lr, weight_decay=0.01)
    centers = torch.linspace(0, 1, args.buckets, device=dev)
    lb_dl = DataLoader(GoldData(lb_tr), batch_size=args.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * args.data_seed + args.fold))
    ulb_dl = DataLoader(Texts(corpus), batch_size=args.ulb_batch_size, shuffle=True,
                        collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                 max_length=128, return_tensors="pt"),
                        generator=torch.Generator().manual_seed(19_000 + 100 * args.data_seed + args.fold))
    lb_it, ulb_it = iter(lb_dl), iter(ulb_dl)
    for step in range(args.steps):
        student.train(); dist_head.train()
        try: b, y, _ = next(lb_it)
        except StopIteration: lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        try: ub = next(ulb_it)
        except StopIteration: ulb_it = iter(ulb_dl); ub = next(ulb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        ub = {k: v.to(dev) for k, v in ub.items()}
        states = student.encoder(**b, return_dict=True).last_hidden_state
        feat = pool(states, b["attention_mask"])
        pred = student.head(student.dropout(feat))
        logits = dist_head(feat).view(-1, 3, args.buckets)
        target_b = soft_bucket(y, centers)
        loss_l = F.l1_loss(pred, y) + args.dist_weight * dda_loss(logits, target_b)
        with torch.no_grad():
            tstates = teacher.encoder(**ub, return_dict=True).last_hidden_state
            tfeat = pool(tstates, ub["attention_mask"])
            tpred = teacher.head(tfeat)
        strong_tok = mask_tokens(ub, tok, 0.15)
        sstates = student.encoder(**strong_tok, return_dict=True).last_hidden_state
        sfeat = pool(sstates, strong_tok["attention_mask"])
        spred = student.head(student.dropout(sfeat))
        slog = dist_head(sfeat).view(-1, 3, args.buckets)
        target_u = soft_bucket(tpred, centers)
        loss_u = args.pseudo_weight * F.l1_loss(spred, tpred) + args.dist_weight * dda_loss(slog, target_u)
        loss = loss_l + loss_u
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(dist_head.parameters()), 1.0)
        opt.step()
        if (step + 1) % 320 == 0:
            print(f"step {step+1}/{args.steps} L={float(loss_l):.5f} U={float(loss_u):.5f}", flush=True)
    student.eval()
    dl = DataLoader(GoldData(lb_ho), batch_size=32, shuffle=False, collate_fn=TextCollator(tok, 128))
    ys, ps, ids = [], [], []
    with torch.inference_mode():
        for b, y, bid in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            ps.append(student(**b).float().cpu().numpy()); ys.append(y.numpy()); ids.extend(bid)
    Y, P = np.concatenate(ys), np.concatenate(ps)
    pd.DataFrame({"id": ids, "fold": args.fold, "y_V": Y[:, 0], "y_A": Y[:, 1], "y_D": Y[:, 2],
                  "p_V": P[:, 0], "p_A": P[:, 1], "p_D": P[:, 2]}).to_parquet(
        out / "sup_predictions.parquet", index=False)
    torch.save({"model": student.state_dict(), "steps": args.steps, "lr": args.lr,
                "batch_size": args.batch_size, "fold": args.fold}, out / "base.pth")
    print(f"BASE drill fold={args.fold} MAE={float(np.abs(P-Y).mean()*4):.6f}", flush=True)


if __name__ == "__main__":
    main()
