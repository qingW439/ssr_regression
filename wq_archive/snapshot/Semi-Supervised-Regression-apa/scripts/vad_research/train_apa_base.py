#!/usr/bin/env python3
"""Train one APA arm's 1600-step supervised base on seed0/fold0.

Arms:
  ctrl : copy the frozen historical base.pth (no retraining) -- matched pure supervision
  apa  : 400 originals + accepted NRC-profile-preserving paraphrases
  rand : 400 originals + paired random-token replacements (same count/positions)

Only the 400 fold-train labels are used.  No DEV/TEST, no holdout labels/text.
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import (  # noqa: E402
    GoldData, NORM_COLUMNS, TextCollator, read_gold,
)
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
    RobertaVADRegressor, git_commit, set_seed, sha256_file,
)

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
SIMCSE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
BASE = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth")
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json")


def load_aug(path, arm):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("arm") == arm:
                rows.append(r)
    return rows


def build_frame(lb_train, aug_rows):
    base_cols = ["id", "text", "V", "A", "D", "V_norm", "A_norm", "D_norm"]
    out = lb_train[base_cols].copy()
    out["id"] = out["id"].astype(str) + "#orig"
    for k, r in enumerate(aug_rows):
        src = lb_train[lb_train.id == r["id"]]
        if len(src) != 1:
            raise ValueError(f"missing original {r['id']}")
        src = src.iloc[0]
        out.loc[len(out)] = [f"{r['id']}#{r.get('arm','aug')}{k}", r["paraphrase"],
                             src["V"], src["A"], src["D"],
                             src["V_norm"], src["A_norm"], src["D_norm"]]
    return out.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ctrl", "apa", "rand"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--pretrain-path", type=Path, default=SIMCSE)
    ap.add_argument("--paraphrases", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip-grad-norm", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(1000 * a.data_seed + a.fold)

    lb = read_gold(a.data_root / f"lb500_s{a.data_seed}" / "train_lb.parquet", expected_n=500)
    man = json.loads(a.manifest.read_text())
    hold = set(man["fold_ids"][str(a.fold)])
    tr_ids = [i for i in lb["id"] if i not in hold]
    if len(tr_ids) != 400 or len(hold) != 100:
        raise ValueError("bad fold sizes")
    lb_train = lb[lb.id.isin(tr_ids)].reset_index(drop=True)

    if a.arm == "ctrl":
        shutil.copyfile(BASE, out / "base.pth")
        (out / "run_config.json").write_text(json.dumps(
            {"arm": a.arm, "copied_from": str(BASE), "base_sha256": sha256_file(BASE),
             "git_commit": git_commit(), "note": "frozen historical matched pure-supervision base"},
            indent=2) + "\n")
        (out / "train_data_stats.json").write_text(json.dumps(
            {"n_original": 400, "n_augmented": 0, "n_total": 400}, indent=2) + "\n")
        print("CTRL copied", BASE, flush=True)
        return

    if a.paraphrases is None:
        raise ValueError("--paraphrases required for apa/rand")
    aug = load_aug(a.paraphrases, a.arm)
    if not aug:
        raise ValueError(f"no augmented rows for arm {a.arm}")
    frame = build_frame(lb_train, aug)
    print(f"[{a.arm}] originals=400 augmented={len(aug)} total={len(frame)}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    dl = DataLoader(GoldData(frame), batch_size=a.batch_size, shuffle=True,
                    collate_fn=TextCollator(tok, 128),
                    generator=torch.Generator().manual_seed(31_000 + 100 * a.data_seed + a.fold))
    losses = []
    it = iter(dl)
    for step in range(a.steps):
        try:
            b, y, _ = next(it)
        except StopIteration:
            it = iter(dl)
            b, y, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        y = y.to(dev)
        pred = model(**b)
        loss = F.l1_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 256 == 0:
            print(f"[{a.arm}] step {step+1}/{a.steps} loss={losses[-1]:.6f}", flush=True)
    model.eval()
    torch.save({"model": model.state_dict(), "steps": a.steps, "lr": a.lr,
                "batch_size": a.batch_size, "fold": a.fold, "data_seed": a.data_seed,
                "arm": a.arm}, out / "base.pth")
    (out / "run_config.json").write_text(json.dumps(
        {**vars(a), "out_dir": str(out), "device": str(dev), "git_commit": git_commit(),
         "base_sha256": sha256_file(out / "base.pth"),
         "train_ids_sha256": __import__("hashlib").sha256("\n".join(tr_ids).encode()).hexdigest()},
        indent=2, default=str) + "\n")
    (out / "train_data_stats.json").write_text(json.dumps(
        {"n_original": 400, "n_augmented": len(aug), "n_total": len(frame),
         "loss_first": losses[0], "loss_last": losses[-1],
         "loss_mean_last_16": float(np.mean(losses[-16:]))}, indent=2) + "\n")
    print(f"[{a.arm}] DONE base={out/'base.pth'}", flush=True)


if __name__ == "__main__":
    main()
