#!/usr/bin/env python3
"""Train UVR-v2: unsupervised SimCSE on the frozen 6000-text v2 pool only."""
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

A = Path('/root/autodl-tmp/rankup_project')
V2 = A / 'data/emobank_protocol_v2'
OUT = A / 'pretrained/roberta-base-uvr-v2'
BASE = A / 'pretrained/roberta-base'
sys.path.insert(0, str(A / 'ssr_regression'))
sys.path.insert(0, str(A / 'ssr_regression/src/hdtm'))
from dataset_protocol_v2 import normalize_text  # noqa: E402

SEED = 20261105


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return F.normalize((states * m).sum(1) / m.sum(1).clamp_min(1), dim=-1)


def main():
    lock = open(A / 'locks/gpu0.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f'{OUT} exists; refusing to overwrite')
    ulb = pd.read_parquet(V2 / 'unlabeled_pool.parquet')
    ids = [str(x) for x in np.load(V2 / 'unlabeled_ids.npy', allow_pickle=True)]
    assert list(ulb['id']) == ids and len(ids) == 6000
    texts = ulb['text'].tolist()
    tok = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(str(BASE), local_files_only=True).cuda()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    dl = DataLoader(texts, batch_size=64, shuffle=True,
                    collate_fn=lambda b: tok(b, padding=True, truncation=True, max_length=128, return_tensors='pt'),
                    generator=torch.Generator().manual_seed(SEED))
    losses, updates = [], 0
    for i, batch in enumerate(dl):
        batch = {k: v.cuda() for k, v in batch.items()}
        z1 = pool(model(**batch, return_dict=True).last_hidden_state, batch['attention_mask'])
        z2 = pool(model(**batch, return_dict=True).last_hidden_state, batch['attention_mask'])
        logits = (z1 @ z2.t()) / 0.05
        labels = torch.arange(len(z1), device=z1.device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        updates += 1
        losses.append(float(loss))
        if (i + 1) % 10 == 0 or i == 0:
            print(json.dumps({'step': i + 1, 'updates': updates, 'loss': round(float(loss), 6)}), flush=True)
    OUT.mkdir(parents=True)
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)
    w = OUT / 'model.safetensors'
    corpus_sha = hashlib.sha256('\n'.join(normalize_text(t) for t in texts).encode()).hexdigest()
    ids_sha = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    commit = subprocess.check_output(['git', '-C', str(A / 'ssr_regression'), 'rev-parse', 'HEAD'], text=True).strip()
    man = {'protocol': 'v2', 'corpus_n': 6000, 'corpus_ids_sha256': ids_sha,
           'corpus_text_sha256': corpus_sha, 'base_model': str(BASE),
           'base_weight_sha256': sha_file(BASE / 'model.safetensors'),
           'weight_sha256': sha_file(w), 'epochs': 1, 'batch_size': 64, 'lr': 3e-5,
           'temperature': 0.05, 'max_len': 128, 'weight_decay': 0.01, 'seed': SEED,
           'optimizer_updates': updates, 'mean_loss': float(np.mean(losses)),
           'git_commit': commit, 'no_labels': True, 'no_dev': True, 'no_test': True}
    (OUT / 'INIT_MANIFEST.json').write_text(json.dumps(man, indent=2) + '\n')
    log = A / 'm1_v2_final/logs/uvr_v2.json'
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({**man, 'step_losses': losses}, indent=2) + '\n')
    print(json.dumps(man, indent=2))


if __name__ == '__main__':
    main()
