#!/usr/bin/env python3
"""Probe: confirm B2 base checkpoint interface and feature extraction for MRR."""
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2")
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor
from transformers import AutoTokenizer

ROOT = "/root/autodl-tmp/rankup_project"
COMP2 = f"{ROOT}/Semi-Supervised-Regression-comp2"
PRE = f"{ROOT}/pretrained/roberta-base-simcse"

sd = torch.load(f"{COMP2}/outputs/simcse_e0/seed0_fold0/base.pth", map_location="cpu", weights_only=False)
model = RobertaVADRegressor(PRE, dropout=0.1, offline=True)
model.load_state_dict(sd["model"], strict=True)
model.cuda().eval()
tok = AutoTokenizer.from_pretrained(PRE, local_files_only=True, use_fast=True)
lb = pd.read_parquet(f"{ROOT}/data/emobank_processed/lb500_s0/train_lb.parquet")
d = pd.read_parquet(f"{COMP2}/outputs/simcse_e0/seed0_fold0/sup_predictions.parquet")
ids = d["id"].astype(str).tolist()[:5]
texts = dict(zip(lb["id"].astype(str), lb["text"].astype(str)))
b = tok([texts[i] for i in ids], padding=True, truncation=True, max_length=128, return_tensors="pt")
b = {k: v.cuda() for k, v in b.items()}
with torch.inference_mode():
    states = model.encoder(**b, return_dict=True).last_hidden_state
    m = b["attention_mask"].unsqueeze(-1).float()
    pooled = (states * m).sum(1) / m.sum(1).clamp_min(1)
    z = F.gelu(model.head[0](pooled))
    p = model.head[2](z)
print("p_base", p.cpu().numpy().round(6))
print("p_sup ", d[["p_V", "p_A", "p_D"]].values[:5].round(6))
print("maxdiff", np.abs(p.cpu().numpy() - d[["p_V", "p_A", "p_D"]].values[:5]).max())
print("z", z.shape, z.std().item())
