#!/usr/bin/env python3
"""Train the final clean UVR with the V1 unsupervised SimCSE recipe.

Only the corpus changes: the frozen clean 6000-text pool.  V1 recipe:
same-sentence dropout positives, in-batch NT-Xent, temp 0.05, AdamW lr 3e-5,
wd 0.01, 1 epoch, batch 64, max_len 128, seed 20261105, grad clip 1.0.
No labels, no DEV, no TEST.
"""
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

A = Path(sys.argv[1]).resolve()
if A.name != '02_EmoITA': raise ValueError(A)
(A/'locks').mkdir(exist_ok=True)
CLEAN = A / 'data/emoita_clean'
OUT = A / 'pretrained/italian-bert-uvr'
BASE = A / 'pretrained/italian-bert'
LOG = A / 'reports/uvr_clean.json'
SEED = 20261105
sys.path.insert(0, str(Path(__file__).resolve().parent))
import unicodedata
def normalize_text(s):
    s = unicodedata.normalize('NFKC', str(s)).replace('\u200b', '').replace('\ufeff', '')
    return ' '.join(s.split()).casefold()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def sha_ids(ids):
    h = hashlib.sha256()
    for i in ids:
        h.update(str(i).encode() + b'\n')
    return h.hexdigest()


def sha_texts(texts):
    h = hashlib.sha256()
    for t in texts:
        h.update(normalize_text(t).encode('utf-8') + b'\n')
    return h.hexdigest()


def pool(states, mask):
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return F.normalize((states * m).sum(1) / m.sum(1).clamp_min(1), dim=-1)


def main():
    if not torch.cuda.is_available():
        raise SystemExit('BLOCKED: CUDA required')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    lock = open(A / 'locks/gpu0.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('GPU lock is held')
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f'{OUT} exists; refusing to overwrite')
    stage = OUT.with_name(OUT.name + '.incomplete')
    if stage.exists():
        raise SystemExit(f'{stage} exists; inspect prior incomplete training')
    pool_df = pd.read_parquet(CLEAN / 'unlabeled_pool.parquet')
    assert list(pool_df)==['id','text']
    assert sha_file(BASE/'model.safetensors')=='28c82462f69295d52dd577525c5cc5c016fadde4da5de096c5234ca7ee18aada'
    ids = [str(x) for x in np.load(CLEAN / 'unlabeled_ids.npy', allow_pickle=True)]
    if list(pool_df['id'].astype(str)) != ids or len(ids) != 6000:
        raise SystemExit('clean unlabeled pool/ID order mismatch')
    texts = pool_df['text'].tolist()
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
        raise SystemExit('UVR update/corpus access differs from clean pool')
    stage.mkdir(parents=True)
    model.save_pretrained(stage)
    tok.save_pretrained(stage)
    trace = {'optimizer_updates': updates, 'batch_ids': access_batches}
    (stage / 'ACCESS_TRACE.json').write_text(json.dumps(trace, ensure_ascii=False) + '\n')
    w = stage / 'model.safetensors'
    commit = subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[2]), 'rev-parse', 'HEAD'], text=True).strip()
    man = {
        'protocol': 'emoita_clean_20261215', 'corpus_n': 6000,
        'corpus_ids_sha256': sha_ids(ids), 'corpus_text_sha256': sha_texts(texts),
        'base_model': str(BASE), 'base_weight_sha256': sha_file(BASE / 'model.safetensors'),
        'weight_sha256': sha_file(w), 'access_ids_sha256': sha_ids(ids[i] for i in sorted(visited)),
        'access_text_sha256': sha_texts(texts[i] for i in sorted(visited)),
        'access_trace_sha256': sha_file(stage / 'ACCESS_TRACE.json'),
        'epochs': 1, 'batch_size': 64, 'lr': 3e-5, 'temperature': 0.05,
        'max_len': 128, 'weight_decay': 0.01, 'seed': SEED,
        'optimizer': 'AdamW', 'grad_clip': 1.0, 'objective': 'unsupervised SimCSE NT-Xent',
        'optimizer_updates': updates, 'mean_loss': float(np.mean(losses)),
        'git_commit': commit, 'no_labels': True, 'development_text_only': True, 'no_test': True,
    }
    (stage / 'INIT_MANIFEST.json').write_text(json.dumps(man, indent=2) + '\n')
    stage.rename(OUT)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps({**man, 'step_losses': losses}, indent=2) + '\n')
    # Real validation: manifest hashes and access trace.
    z = json.loads((OUT / 'INIT_MANIFEST.json').read_text())
    trace = json.loads((OUT / 'ACCESS_TRACE.json').read_text())
    accessed = [str(x) for b in trace['batch_ids'] for x in b]
    assert z['protocol'] == 'emoita_clean_20261215' and z['corpus_n'] == 6000
    assert z['weight_sha256'] == sha_file(OUT / 'model.safetensors')
    assert z['access_trace_sha256'] == sha_file(OUT / 'ACCESS_TRACE.json')
    assert len(accessed) == 6000 and sorted(accessed) == sorted(ids) and len(set(accessed)) == 6000
    print(json.dumps(man, indent=2))


if __name__ == '__main__':
    main()
