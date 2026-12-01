#!/usr/bin/env python3
"""Train UVR-v2: unsupervised SimCSE on the frozen 6000-text v2 pool only."""
import fcntl
import hashlib
import json
import os
import random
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
from initialization import frozen_pool, sha_ids, sha_texts, validate_uvr_v2  # noqa: E402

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
    if not Path('/dev/nvidia0').exists() or not torch.cuda.is_available():
        raise SystemExit('BLOCKED: GPU device and torch.cuda are required for UVR-v2 training')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    (A / 'locks').mkdir(parents=True, exist_ok=True)
    lock = open(A / 'locks/gpu0.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f'{OUT} exists; refusing to overwrite')
    ids, texts = frozen_pool(A)
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; refusing to overwrite')
    stage = OUT.with_name(OUT.name + '.incomplete')
    if stage.exists():
        raise SystemExit(f'{stage} exists; inspect prior incomplete training first')
    tok = AutoTokenizer.from_pretrained(str(BASE), local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(str(BASE), local_files_only=True).cuda()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    def collate(batch):
        indices, batch_texts = zip(*batch)
        return indices, tok(list(batch_texts), padding=True, truncation=True,
                            max_length=128, return_tensors='pt')
    dl = DataLoader(list(enumerate(texts)), batch_size=64, shuffle=True, collate_fn=collate,
                    generator=torch.Generator().manual_seed(SEED))
    losses, updates, visited, access_batches = [], 0, [], []
    for i, (indices, batch) in enumerate(dl):
        visited.extend(int(x) for x in indices)
        access_batches.append([ids[int(x)] for x in indices])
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
    if updates != 94 or len(visited) != 6000 or sorted(visited) != list(range(6000)):
        raise SystemExit('UVR-v2 update count or real corpus access differs from frozen pool')
    stage.mkdir(parents=True)
    model.save_pretrained(stage)
    tok.save_pretrained(stage)
    trace = {'optimizer_updates': updates, 'batch_ids': access_batches}
    (stage / 'ACCESS_TRACE.json').write_text(json.dumps(trace, ensure_ascii=False) + '\n')
    w = stage / 'model.safetensors'
    corpus_sha = sha_texts(texts)
    ids_sha = sha_ids(ids)
    access = sorted(visited)
    commit = subprocess.check_output(['git', '-C', str(A / 'ssr_regression'), 'rev-parse', 'HEAD'], text=True).strip()
    man = {'protocol': 'v2', 'corpus_n': 6000, 'corpus_ids_sha256': ids_sha,
           'corpus_text_sha256': corpus_sha, 'base_model': str(BASE),
           'access_ids_sha256': sha_ids(ids[i] for i in access),
           'access_text_sha256': sha_texts(texts[i] for i in access),
           'access_trace_sha256': sha_file(stage / 'ACCESS_TRACE.json'),
           'base_weight_sha256': sha_file(BASE / 'model.safetensors'),
           'weight_sha256': sha_file(w), 'epochs': 1, 'batch_size': 64, 'lr': 3e-5,
           'temperature': 0.05, 'max_len': 128, 'weight_decay': 0.01, 'seed': SEED,
           'optimizer_updates': updates, 'mean_loss': float(np.mean(losses)),
           'git_commit': commit, 'no_labels': True, 'no_dev': True, 'no_test': True}
    (stage / 'INIT_MANIFEST.json').write_text(json.dumps(man, indent=2) + '\n')
    stage.rename(OUT)
    validate_uvr_v2(A)
    log = A / 'm1_v2_final/logs/uvr_v2.json'
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({**man, 'step_losses': losses}, indent=2) + '\n')
    print(json.dumps(man, indent=2))


if __name__ == '__main__':
    main()
