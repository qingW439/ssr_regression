#!/usr/bin/env python3
"""One downstream fold for theta_alpha = alpha*theta_UVR + (1-alpha)*theta_raw.

Only encoder parameters are interpolated.  The regression head is freshly initialised
with the same seed as the frozen UVR baseline, then trained with the identical
1600-step + 96-step recipe.  alpha=1 is bitwise the UVR encoder (protection baseline).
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
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa: E402

ROOT = Path("/root/autodl-tmp/rankup_project")
DATA = ROOT / "data/emobank_processed"
RAW = ROOT / "pretrained/roberta-base"
UVR = ROOT / "pretrained/roberta-base-simcse"


def interpolated_state(alpha):
    raw = AutoModel.from_pretrained(RAW, local_files_only=True).state_dict()
    uvr = AutoModel.from_pretrained(UVR, local_files_only=True).state_dict()
    assert set(raw) == set(uvr), "encoder key mismatch"
    out = {}
    for k, v in uvr.items():
        r = raw[k]
        assert r.shape == v.shape, k
        if v.is_floating_point():
            out[k] = (alpha * v.float() + (1.0 - alpha) * r.float()).to(v.dtype)
        else:
            out[k] = v.clone()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--data-seed", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--sup-steps", type=int, default=96)
    ap.add_argument("--sup-lr", type=float, default=5e-6)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.alpha == 1.0 and not (0 <= a.alpha <= 1):
        raise ValueError("alpha must be in [0,1]")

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
    tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(UVR), dropout=0.1, offline=True).to(dev)
    sd = interpolated_state(a.alpha)
    model.encoder.load_state_dict(sd, strict=True)
    if a.alpha == 1.0:
        u = AutoModel.from_pretrained(UVR, local_files_only=True).state_dict()
        assert all(torch.equal(sd[k].cpu(), u[k].cpu()) for k in u)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    dl = DataLoader(GoldData(lb_tr), batch_size=a.batch_size, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(31_000 + 100 * a.data_seed + a.fold))
    it = iter(dl)
    for step in range(a.steps):
        model.train()
        try: b, y, _ = next(it)
        except StopIteration: it = iter(dl); b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (step + 1) % 128 == 0:
            print(f"step {step+1}/{a.steps} loss={float(loss):.6f}", flush=True)
    set_seed(a.fold)
    opt2 = torch.optim.AdamW(model.parameters(), lr=a.sup_lr, weight_decay=0.01)
    dl = DataLoader(GoldData(lb_tr), batch_size=16, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(17_000 + a.fold))
    it = iter(dl)
    for step in range(a.sup_steps):
        try: b, y, _ = next(it)
        except StopIteration: it = iter(dl); b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}; y = y.to(dev)
        loss = F.l1_loss(model(**b), y)
        opt2.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt2.step()
    model.eval()
    dl = DataLoader(GoldData(lb_ho), batch_size=32, shuffle=False, collate_fn=TextCollator(tok, 128))
    ys, ps, ids = [], [], []
    with torch.inference_mode():
        for b, y, bid in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            ps.append(model(**b).float().cpu().numpy()); ys.append(y.numpy()); ids.extend(bid)
    Y, P = np.concatenate(ys), np.concatenate(ps)
    pd.DataFrame({"id": ids, "fold": a.fold, "y_V": Y[:, 0], "y_A": Y[:, 1], "y_D": Y[:, 2],
                  "raw_V": P[:, 0], "raw_A": P[:, 1], "raw_D": P[:, 2]}).to_parquet(
        out / "oof_predictions.parquet", index=False)
    (out / "run_config.json").write_text(json.dumps({
        **vars(a), "out_dir": str(out),
        "raw_model_sha256": "5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81",
        "uvr_model_sha256": "5f42264fc2e7dfe7201e4e05fde01b402ee16a10e3eaabcf67116381cddbf499",
        "note": "interpolated encoder only; head freshly initialised with the baseline seed"
    }, indent=2, default=str) + "\n")
    print(f"ALPHA {a.alpha} FOLD {a.fold} MAE={float(np.abs(P-Y).mean()*4):.6f}", flush=True)


if __name__ == "__main__":
    main()
