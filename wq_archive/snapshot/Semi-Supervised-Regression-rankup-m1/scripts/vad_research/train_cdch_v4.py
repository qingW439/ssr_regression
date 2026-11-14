#!/usr/bin/env python3
"""Cross-Dimensional Conditional Head (CDCH).

V/A are predicted first; the D head receives [text feature, V_pred, A_pred].
Unlabeled texts add a dropout-consistency term on the D head and the V/A head.
This is a training-stage architecture change, not an output residual module.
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
    def __init__(self, texts): self.texts = texts
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i]


def pool(s, m):
    m = m.unsqueeze(-1).to(s.dtype)
    return (s * m).sum(1) / m.sum(1).clamp_min(1)



def macro_metrics(P, Y):
    import numpy as np
    mae = float(np.abs(P - Y).mean() * 4)
    pear, ccc, r2 = [], [], []
    for d in range(3):
        x, y = P[:, d], Y[:, d]
        r = float(np.corrcoef(x, y)[0, 1])
        mx, my = x.mean(), y.mean()
        vx, vy = x.var(), y.var()
        cov = ((x - mx) * (y - my)).mean()
        ccc.append(float(2 * cov / (vx + vy + (mx - my) ** 2 + 1e-12)))
        r2.append(float(1 - ((y - x) ** 2).sum() / ((y - my) ** 2).sum()))
        pear.append(r)
    return {"mae": mae, "pearson": float(np.mean(pear)), "ccc": float(np.mean(ccc)),
            "r2": float(np.mean(r2)),
            "per_dim": {"V": [pear[0], ccc[0], r2[0]], "A": [pear[1], ccc[1], r2[1]],
                        "D": [pear[2], ccc[2], r2[2]]}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--ulb-batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--cons-weight", type=float, default=0.0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if not a.smoke:
        assert (a.steps, a.batch_size, a.lr) == (1600, 64, 1e-4), "Strong recipe guard failed"
    set_seed(1000 + a.fold)
    dev = torch.device("cuda")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    lb = read_gold(DATA / "lb500_s0/train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text()); hold = set(man["fold_ids"][str(a.fold)])
    tr = lb[~lb["id"].isin(hold)].reset_index(drop=True)
    ho = lb[lb["id"].isin(hold)].reset_index(drop=True)
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}/train_ulb.parquet")
        sets.append(set(u["id"])); texts.update(dict(zip(u["id"], u["text"])))
    corpus = [texts[i] for i in sorted(set.intersection(*sets))]
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    head_va = torch.nn.Sequential(torch.nn.Linear(768, 128), torch.nn.GELU(), torch.nn.Linear(128, 2)).to(dev)
    head_d = torch.nn.Sequential(torch.nn.Linear(770, 128), torch.nn.GELU(), torch.nn.Linear(128, 1)).to(dev)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head_va.parameters()) + list(head_d.parameters()),
                            lr=a.lr, weight_decay=0.01)
    lb_dl = DataLoader(GoldData(tr), batch_size=a.batch_size, shuffle=True,
                       collate_fn=TextCollator(tok, 128),
                       generator=torch.Generator().manual_seed(31_000 + a.fold))
    ulb_dl = DataLoader(Texts(corpus), batch_size=a.ulb_batch_size, shuffle=True,
                        collate_fn=lambda z: tok(list(z), padding=True, truncation=True,
                                                 max_length=128, return_tensors="pt"),
                        generator=torch.Generator().manual_seed(19_000 + a.fold))
    lb_it, ulb_it = iter(lb_dl), iter(ulb_dl)

    def forward(b, dropout):
        h = pool(model.encoder(**b, return_dict=True).last_hidden_state, b["attention_mask"])
        va = head_va(dropout(h))
        d = head_d(torch.cat([dropout(h), va], -1))
        return torch.cat([va, d], -1), h

    for step in range(a.steps):
        model.train(); head_va.train(); head_d.train()
        try: b, y, _ = next(lb_it)
        except StopIteration: lb_it = iter(lb_dl); b, y, _ = next(lb_it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        pred, _ = forward(b, model.dropout)
        loss = F.l1_loss(pred, y)
        if a.cons_weight > 0:
            try: ub = next(ulb_it)
            except StopIteration: ulb_it = iter(ulb_dl); ub = next(ulb_it)
            ub = {k: v.to(dev) for k, v in ub.items()}
            p1, _ = forward(ub, model.dropout)
            p2, _ = forward(ub, model.dropout)
            loss = loss + a.cons_weight * F.mse_loss(p1, p2.detach())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head_va.parameters()) + list(head_d.parameters()), 1.0)
        opt.step()
        if (step + 1) % 320 == 0:
            print(f"step {step+1}/{a.steps} loss={float(loss):.5f}", flush=True)
    model.eval(); head_va.eval(); head_d.eval()
    dl = DataLoader(GoldData(ho), batch_size=32, shuffle=False, collate_fn=TextCollator(tok, 128))
    ys, ps, ids = [], [], []
    with torch.inference_mode():
        for b, y, bid in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            p, _ = forward(b, torch.nn.Identity())
            ps.append(p.float().cpu().numpy()); ys.append(y.numpy()); ids.extend(bid)
    Y, P = np.concatenate(ys), np.concatenate(ps)
    pd.DataFrame({"id": ids, "fold": a.fold, "y_V": Y[:, 0], "y_A": Y[:, 1], "y_D": Y[:, 2],
                  "p_V": P[:, 0], "p_A": P[:, 1], "p_D": P[:, 2]}).to_parquet(out / "pred.parquet", index=False)
    m = macro_metrics(P, Y)
    (out / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    print(f"BASE cdch fold={a.fold} MAE={m['mae']:.6f} pearson={m['pearson']:.4f} ccc={m['ccc']:.4f}", flush=True)


if __name__ == "__main__":
    main()

