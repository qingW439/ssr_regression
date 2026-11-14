#!/usr/bin/env python3
"""RankUp-3D ARC base training on the matched EmoBank OOF recipe.

B1/B3/B4 share this trainer:
  B1: raw RoBERTa + full ARC (labeled + unlabeled ranking)
  B3: UVR-SimCSE + full ARC
  B4: UVR-SimCSE + labeled-only ARC (no unlabeled ranking)

The 96-step readout is run by the frozen `train_oof_fold.py` after this script
saves base.pth, so B0/B2 and all ARC arms share the identical downstream recipe.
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
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
RAW = ROOT / "pretrained/roberta-base"
UVR = ROOT / "pretrained/roberta-base-simcse"


class Texts(Dataset):
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i]


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return (states * m).sum(1) / m.sum(1).clamp_min(1)


def forward_arc(model, arc, batch, dropout):
    states = model.encoder(**batch, return_dict=True).last_hidden_state
    feat = pool(states, batch["attention_mask"])
    pred = model.head(dropout(feat))
    logits = arc(feat).view(-1, 3, 2)
    return pred, logits


def soft_rank_loss(logits, targets):
    """logits [B,B,3,2], targets [B,3]; class 0 = i larger, class 1 = j larger."""
    diff = targets[:, None, :] - targets[None, :, :]
    p0 = 0.5 * (1.0 + torch.sign(diff))
    p0 = torch.where(torch.eye(len(targets), dtype=torch.bool, device=targets.device)[:, :, None],
                     torch.zeros_like(p0), p0)
    valid = ~torch.eye(len(targets), dtype=torch.bool, device=targets.device)[:, :, None]
    logp = F.log_softmax(logits, dim=-1)
    loss = -(p0 * logp[..., 0] + (1 - p0) * logp[..., 1])
    return loss[valid.expand_as(loss)].mean()


def unlabeled_rank_loss(weak, strong, temp, cutoff):
    wp = weak.unsqueeze(1) - weak.unsqueeze(0)  # [B,B,3,2]
    sp = strong.unsqueeze(1) - strong.unsqueeze(0)
    with torch.no_grad():
        prob = wp.softmax(-1)
        conf = prob.max(-1).values
        pseudo = (wp / temp).softmax(-1).argmax(-1)
        eye = torch.eye(len(weak), dtype=torch.bool, device=weak.device)[:, :, None]
        mask = (conf >= cutoff) & ~eye.expand(-1, -1, 3)
    if mask.sum() == 0:
        return sp.sum() * 0.0
    mask3 = mask.expand(-1, -1, 3)
    return F.cross_entropy(sp[mask3], pseudo[mask3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--data-seed", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--arm", choices=("b1", "b3", "b4"), required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--arc-weight", type=float, default=0.2)
    ap.add_argument("--arc-ulb-weight", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--cutoff", type=float, default=0.95)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    init_path = RAW if a.arm == "b1" else UVR
    use_unlabeled = a.arm in ("b1", "b3")
    set_seed(1000 * a.data_seed + a.fold)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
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
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"])); texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]

    tok = AutoTokenizer.from_pretrained(str(init_path), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(init_path), dropout=0.1, offline=True).to(dev)
    arc = torch.nn.Linear(model.encoder.config.hidden_size, 6).to(dev)
    opt = torch.optim.AdamW(list(model.parameters()) + list(arc.parameters()),
                            lr=a.lr, weight_decay=0.01)
    lb_dl = DataLoader(GoldData(lb_tr), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + 100 * a.data_seed + a.fold))
    lb_it = iter(lb_dl)
    if use_unlabeled:
        ulb_dl = DataLoader(Texts(corpus), batch_size=a.batch_size, shuffle=True,
                            collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                     max_length=128, return_tensors="pt"),
                            generator=torch.Generator().manual_seed(19_000 + 100 * a.data_seed + a.fold))
        ulb_it = iter(ulb_dl)

    for step in range(a.steps):
        model.train(); arc.train()
        try: b, y, _ = next(lb_it)
        except StopIteration: lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        pred, arc_logits = forward_arc(model, arc, b, model.dropout)
        loss_reg = F.l1_loss(pred, y)
        loss_arc = soft_rank_loss(arc_logits, y)
        if use_unlabeled:
            try: ub = next(ulb_it)
            except StopIteration: ulb_it = iter(ulb_dl); ub = next(ulb_it)
            ub = {k: v.to(dev) for k, v in ub.items()}
            _, weak = forward_arc(model, arc, ub, model.dropout)
            _, strong = forward_arc(model, arc, ub, model.dropout)
            loss_arc = loss_arc + a.arc_ulb_weight * unlabeled_rank_loss(weak, strong, a.temp, a.cutoff)
        loss = loss_reg + a.arc_weight * loss_arc
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(arc.parameters()), 1.0)
        opt.step()
        if (step + 1) % 128 == 0:
            print(f"step {step+1}/{a.steps} reg={float(loss_reg):.6f} arc={float(loss_arc):.6f}", flush=True)

    model.eval()
    dl = DataLoader(GoldData(lb_ho), batch_size=32, shuffle=False, collate_fn=TextCollator(tok, 128))
    ys, ps, ids = [], [], []
    with torch.inference_mode():
        for b, y, bid in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            ps.append(model(**b).float().cpu().numpy()); ys.append(y.numpy()); ids.extend(bid)
    Y, P = np.concatenate(ys), np.concatenate(ps)
    pd.DataFrame({"id": ids, "fold": a.fold, "y_V": Y[:, 0], "y_A": Y[:, 1], "y_D": Y[:, 2],
                  "p_V": P[:, 0], "p_A": P[:, 1], "p_D": P[:, 2]}).to_parquet(
        out / "sup_predictions.parquet", index=False)
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("arc_classifier")}
    torch.save({"model": sd, "steps": a.steps, "lr": a.lr, "batch_size": a.batch_size,
                "fold": a.fold, "data_seed": a.data_seed, "arc_weight": a.arc_weight,
                "arc_ulb_weight": a.arc_ulb_weight, "arm": a.arm}, out / "base.pth")
    (out / "run_config.json").write_text(json.dumps({**vars(a), "out_dir": str(out),
                                                     "init_path": str(init_path),
                                                     "use_unlabeled": use_unlabeled,
                                                     "n_corpus": len(corpus)}, indent=2, default=str) + "\n")
    print(f"BASE {a.arm} fold={a.fold} MAE={float(np.abs(P-Y).mean()*4):.6f}", flush=True)


if __name__ == "__main__":
    main()
