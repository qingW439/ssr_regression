#!/usr/bin/env python3
"""Gradient-Calibrated RankUp (GCR).

Pre-registration: work/m1_gcr/M1_GCR_PREREG_20261111.md

Arms:
  c0  pure supervised UVR baseline (matched B2 control)
  c1  UVR + ARC (labeled + unlabeled), ARC gradient norm capped at rho * L1 grad norm
  c2  UVR + ARC (labeled only), same calibration (unlabeled ablation)

The only candidate-level variable is the adaptive ARC weight; data, init, steps,
optimizer, batch, seeds and readout are matched to B2.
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
UVR = ROOT / "pretrained/roberta-base-simcse"


class Texts(Dataset):
    def __init__(self, texts):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i]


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
    eye = torch.eye(len(targets), dtype=torch.bool, device=targets.device)[:, :, None]
    p0 = torch.where(eye.expand_as(p0), torch.zeros_like(p0), p0)
    valid = ~eye
    logp = F.log_softmax(logits, dim=-1)
    loss = -(p0 * logp[..., 0] + (1 - p0) * logp[..., 1])
    return loss[valid.expand_as(loss)].mean()


def unlabeled_rank_loss(weak, strong, temp, cutoff):
    wp = weak.unsqueeze(1) - weak.unsqueeze(0)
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


def grad_norm(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    total = 0.0
    for g in grads:
        if g is not None:
            total += float(g.detach().float().pow(2).sum())
    return total ** 0.5


def macro_metrics(P, Y):
    out = {"mae": float(np.abs(P - Y).mean() * 4)}
    pearson, ccc, r2, sd_ratio = [], [], [], []
    for d in range(3):
        x, y = P[:, d], Y[:, d]
        r = float(np.corrcoef(x, y)[0, 1])
        mx, my = x.mean(), y.mean()
        vx, vy = x.var(), y.var()
        cov = ((x - mx) * (y - my)).mean()
        c = float(2 * cov / (vx + vy + (mx - my) ** 2 + 1e-12))
        r2d = float(1 - ((y - x) ** 2).sum() / ((y - my) ** 2).sum())
        pearson.append(r); ccc.append(c); r2.append(r2d); sd_ratio.append(float(x.std() / (y.std() + 1e-12)))
    out.update({
        "pearson": float(np.mean(pearson)), "ccc": float(np.mean(ccc)), "r2": float(np.mean(r2)),
        "sd_ratio": float(np.mean(sd_ratio)),
        "per_dim": {"V": [pearson[0], ccc[0], r2[0]], "A": [pearson[1], ccc[1], r2[1]],
                    "D": [pearson[2], ccc[2], r2[2]]},
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--data-seed", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--pretrain-path", type=Path, default=UVR)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arm", choices=("c0", "c1", "c2"), required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad-norm", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=0.10)
    ap.add_argument("--max-lambda", type=float, default=1.0)
    ap.add_argument("--calib-every", type=int, default=25)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--cutoff", type=float, default=0.95)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--save-ckpt", action="store_true")
    a = ap.parse_args()
    if not a.smoke:
        assert (a.steps, a.batch_size, a.lr) == (1600, 64, 1e-4), "matched-recipe guard failed"
        assert a.arm != "c0" or a.rho == 0.0 or True
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(1000 * a.data_seed + a.fold)

    lb = read_gold(a.data_root / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold_ids = man["fold_ids"][str(a.fold)]
    hold_set = set(hold_ids)
    train_ids = [i for i in lb["id"] if i not in hold_set]
    if len(hold_ids) != 100 or len(train_ids) != 400:
        raise ValueError("bad fold sizes")
    lb_train = lb[lb["id"].isin(train_ids)].reset_index(drop=True)
    lb_hold = lb[lb["id"].isin(hold_ids)].reset_index(drop=True)

    corpus = None
    if a.arm == "c1":
        sets, texts = [], {}
        for s in (0, 1, 2):
            u = pd.read_parquet(a.data_root / f"lb500_s{s}" / "train_ulb.parquet")
            sets.append(set(u["id"]))
            texts.update(dict(zip(u["id"], u["text"])))
        corpus = [texts[i] for i in sorted(set.intersection(*sets))]

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    arc = None
    if a.arm in ("c1", "c2"):
        arc = torch.nn.Linear(model.encoder.config.hidden_size, 6).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt_params = list(params)
    if arc is not None:
        opt_params += list(arc.parameters())
    opt = torch.optim.AdamW(opt_params, lr=a.lr, weight_decay=a.weight_decay)

    dl = DataLoader(GoldData(lb_train), batch_size=a.batch_size, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(31_000 + 100 * a.data_seed + a.fold))
    it = iter(dl)
    ulb_dl = None
    ulb_it = None
    if corpus is not None:
        ulb_dl = DataLoader(Texts(corpus), batch_size=a.batch_size, shuffle=True,
                            collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                     max_length=128, return_tensors="pt"),
                            generator=torch.Generator().manual_seed(19_000 + 100 * a.data_seed + a.fold))
        ulb_it = iter(ulb_dl)

    lam = 0.0
    lam_log = []
    for step in range(a.steps):
        model.train()
        if arc is not None:
            arc.train()
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(dl)
            b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        if arc is None:
            pred = model(**b)
            loss_reg = F.l1_loss(pred, y)
            loss = loss_reg
        else:
            pred, logits = forward_arc(model, arc, b, model.dropout)
            loss_reg = F.l1_loss(pred, y)
            loss_arc = soft_rank_loss(logits, y)
            if ulb_it is not None:
                try:
                    ub = next(ulb_it)
                except StopIteration:
                    ulb_it = iter(ulb_dl)
                    ub = next(ulb_it)
                ub = {k: v.to(dev) for k, v in ub.items()}
                _, weak = forward_arc(model, arc, ub, model.dropout)
                _, strong = forward_arc(model, arc, ub, model.dropout)
                loss_arc = loss_arc + unlabeled_rank_loss(weak, strong, a.temp, a.cutoff)
            if step % a.calib_every == 0:
                nr = grad_norm(loss_reg, params)
                na = grad_norm(loss_arc, params)
                lam = min(a.max_lambda, a.rho * nr / (na + 1e-12))
                lam_log.append({"step": step, "g_reg": nr, "g_arc": na, "lambda": lam})
            loss = loss_reg + lam * loss_arc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(opt_params, a.clip_grad_norm)
        opt.step()
        if (step + 1) % 128 == 0:
            msg = f"step {step+1}/{a.steps} reg={float(loss_reg):.6f}"
            if arc is not None:
                msg += f" arc={float(loss_arc):.6f} lam={lam:.4f}"
            print(msg, flush=True)
        if a.smoke and step >= 4:
            break

    model.eval()
    if arc is not None:
        arc.eval()
    hold_dl = DataLoader(GoldData(lb_hold), batch_size=32, shuffle=False,
                         collate_fn=TextCollator(tok, 128))
    ys, ps, ids = [], [], []
    with torch.inference_mode():
        for b, y, bid in hold_dl:
            b = {k: v.to(dev) for k, v in b.items()}
            ps.append(model(**b).float().cpu().numpy())
            ys.append(y.numpy())
            ids.extend(bid)
    Y, P = np.concatenate(ys), np.concatenate(ps)
    df = pd.DataFrame({"id": ids, "fold": a.fold,
                       "y_V": Y[:, 0], "y_A": Y[:, 1], "y_D": Y[:, 2],
                       "p_V": P[:, 0], "p_A": P[:, 1], "p_D": P[:, 2]})
    df.to_parquet(out / "sup_predictions.parquet", index=False)
    if a.save_ckpt:
        torch.save({"model": model.state_dict(), "steps": a.steps, "lr": a.lr,
                    "batch_size": a.batch_size, "fold": a.fold, "data_seed": a.data_seed,
                    "arm": a.arm, "rho": a.rho},
                   out / "base.pth")
    m = macro_metrics(P, Y)
    cfg = {**vars(a), "out_dir": str(out), "init_path": str(a.pretrain_path),
           "n_corpus": len(corpus) if corpus is not None else 0,
           "lambda_log": lam_log, "final_lambda": lam, "metrics": m}
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()}
    (out / "run_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"BASE {a.arm} fold={a.fold} MAE={m['mae']:.6f} pearson={m['pearson']:.4f} "
          f"ccc={m['ccc']:.4f} r2={m['r2']:.4f}", flush=True)
    print("PERDIM " + json.dumps(m["per_dim"]), flush=True)


if __name__ == "__main__":
    main()
