#!/usr/bin/env python3
"""RESEARCH_0013 AMTM Gate 0: offline signal audit before any optimizer step.

Frozen by docs/M1_AMTM_PREREG_20261106.md.  Uses only:
  - the 400 seed0/fold0 training labels (gradient calibration)
  - the 6657 unlabeled train sentences (three-seed intersection)
  - NRC-VAD as a token selector only (never as a regression target)
No DEV/TEST, no holdout text, no holdout labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path('/root/autodl-tmp/rankup_project')
REPO = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-amtm'
PREREG = WORK / 'docs/M1_AMTM_PREREG_20261106.md'
NRC = ROOT / 'data/nrc_vad'
DIMS = ('V', 'A', 'D')
AFFECT_EPS = 0.20
MAX_MASKS = 4


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def stable_seed(s: str) -> int:
    return int(hashlib.sha256(str(s).encode()).hexdigest()[:16], 16)


def load_nrc():
    frames = []
    for d in DIMS:
        p = NRC / f'NRC-VAD_{ "valence" if d == "V" else "arousal" if d == "A" else "dominance" }_English.tsv'
        df = pd.read_csv(p, sep='\t', header=None, names=['word', d])
        frames.append(df.set_index('word'))
    df = pd.concat(frames, axis=1)
    df = df[~df.index.duplicated(keep='first')]
    return df


def build_corpus(data_root: Path):
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(data_root / f'lb500_s{s}' / 'train_ulb.parquet')
        sets.append(set(u['id'].astype(str)))
        for i, t in zip(u['id'], u['text']):
            texts[str(i)] = str(t)
    ids = sorted(set.intersection(*sets))
    return ids, [texts[i] for i in ids]


def build_single_token_vocab(tok, nrc):
    """Return (form -> token_id, form -> lowercase lexicon word).

    Lowercase, Capitalized and UPPER forms are accepted when each is a single
    RoBERTa token with a leading space.  This only fixes sentence-initial case;
    it does not add any new affect knowledge.
    """
    single, form2base = {}, {}
    for w in nrc.index.astype(str):
        for form in dict.fromkeys((w, w.capitalize(), w.upper())):
            ids = tok(' ' + form, add_special_tokens=False)['input_ids']
            if len(ids) == 1:
                single[form] = ids[0]
                form2base[form] = w
    return single, form2base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--manifest', type=Path, default=REPO / 'outputs/p0/fold_manifest.json')
    ap.add_argument('--data-root', type=Path, default=ROOT / 'data/emobank_processed')
    ap.add_argument('--pretrain-path', type=Path, default=ROOT / 'pretrained/roberta-base-simcse')
    ap.add_argument('--lm-path', type=Path, default=ROOT / 'pretrained/roberta-base')
    ap.add_argument('--base-ckpt', type=Path,
                    default=REPO / 'outputs/simcse_e0/seed0_fold0/base.pth')
    ap.add_argument('--out-dir', type=Path, default=WORK / 'outputs/amtm/gate0')
    ap.add_argument('--n-learn', type=int, default=500)
    ap.add_argument('--max-length', type=int, default=128)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output: {out}')
    out.mkdir(parents=True, exist_ok=True)
    print(f'[start] {pd.Timestamp.now(tz="Asia/Shanghai").isoformat()}', flush=True)

    sys.path.insert(0, str(REPO))
    from semilearn.datasets.nlp_datasets.emobank import NORM_COLUMNS, read_gold  # noqa
    from scripts.vad_research.train_roberta_vad_supervised import (  # noqa
        RobertaVADRegressor, set_seed)
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    # ---- labels (train only) ----
    lb = read_gold(a.data_root / 'lb500_s0' / 'train_lb.parquet', expected_n=500)
    lb['id'] = lb['id'].astype(str)
    man = json.loads(a.manifest.read_text())
    hold_ids = [str(i) for i in man['fold_ids'][str(a.fold)]]
    hold_set = set(hold_ids)
    train_ids = [str(i) for i in lb['id'] if str(i) not in hold_set]
    if len(hold_ids) != 100 or len(train_ids) != 400:
        raise ValueError('bad fold sizes')
    txt = {str(r.id): str(r.text) for r in lb.itertuples()}
    y = {str(r.id): np.array([getattr(r, c) for c in NORM_COLUMNS], np.float64)
         for r in lb.itertuples()}
    y_train = np.stack([y[i] for i in train_ids])

    # ---- corpus ----
    corpus_ids, corpus_texts = build_corpus(a.data_root)
    text_by_id = dict(zip(corpus_ids, corpus_texts))
    overlap = set(corpus_ids) & hold_set
    if overlap:
        raise RuntimeError(f'holdout ids in corpus: {len(overlap)}')
    print(f'[corpus] n={len(corpus_ids)} overlap_holdout=0', flush=True)

    # ---- tokenizer + NRC word list ----
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True,
                                        use_fast=True)
    nrc = load_nrc()
    single, form2base = build_single_token_vocab(tok, nrc)
    print(f'[vocab] nrc_words={len(nrc)} single_token_forms={len(single)}', flush=True)

    # map token id -> set of lexicon forms (usually one)
    id2words = {}
    for form, i in single.items():
        id2words.setdefault(i, []).append(form)

    rows = []
    for sid, text in zip(corpus_ids, corpus_texts):
        enc = tok(text, add_special_tokens=True, truncation=True, max_length=a.max_length)
        ids = enc['input_ids']
        cand = []
        for pos, tid in enumerate(ids):
            if tid in (0, 1, 2):
                continue
            best = None
            for form in id2words.get(tid, []):
                w = form2base[form]
                score = nrc.loc[w]
                dev_abs = max(abs(float(score[d]) - 0.5) for d in DIMS)
                if best is None or dev_abs > best[0]:
                    best = (dev_abs, pos, w)
            if best is not None:
                cand.append(best)
        cand.sort(key=lambda x: (-x[0], x[1]))
        chosen = cand[:MAX_MASKS]
        n_mask = len(chosen)
        rows.append({
            'id': sid, 'n_mask': n_mask,
            'positions': [c[1] for c in chosen],
            'words': [c[2] for c in chosen],
            'max_abs': [c[0] for c in chosen],
            'n_tokens': len(ids),
        })
    df = pd.DataFrame(rows)
    covered = df[df['n_mask'] > 0]
    coverage = len(covered) / len(df)
    mean_masks_covered = float(covered['n_mask'].mean()) if len(covered) else 0.0
    sel_abs = float(np.mean([x for xs in covered['max_abs'] for x in xs])) if len(covered) else 0.0
    all_words = [w for xs in covered['words'] for w in xs]
    unique_words = len(set(all_words))

    # ---- random control positions, same count and sentence set ----
    rng_rows = []
    for r in covered.itertuples():
        ids = tok(text_by_id[r.id],
                  add_special_tokens=True, truncation=True, max_length=a.max_length)['input_ids']
        special = {0, 1, 2}
        pool = [p for p in range(len(ids)) if p not in special and p not in set(r.positions)]
        rng = random.Random(stable_seed(r.id))
        if len(pool) < r.n_mask:
            picked = rng.choices(pool, k=r.n_mask) if pool else []
        else:
            picked = rng.sample(pool, r.n_mask)
        absvals = []
        for p in picked:
            best = 0.0
            for form in id2words.get(ids[p], []):
                w = form2base[form]
                score = nrc.loc[w]
                best = max(best, max(abs(float(score[d]) - 0.5) for d in DIMS))
            absvals.append(best)
        rng_rows.append({'mean_abs': float(np.mean(absvals)) if absvals else 0.0})
    rand_abs = float(np.mean([r['mean_abs'] for r in rng_rows])) if rng_rows else 0.0

    # ---- model + LM head ----
    set_seed(0)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    ck = torch.load(a.base_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    model.eval()
    mlm = AutoModelForMaskedLM.from_pretrained(str(a.lm_path), local_files_only=True)
    lm_head = mlm.lm_head.to(dev)
    # tie decoder to the current (fine-tuned) word embeddings
    lm_head.decoder.weight = model.encoder.embeddings.word_embeddings.weight
    lm_head.eval()
    print('[model] loaded base.pth + roberta-base LM head (tied)', flush=True)

    # ---- G0.3 top-k accuracy on 500 covered sentences ----
    learn = covered.copy()
    learn['h'] = learn['id'].map(lambda s: hashlib.sha256(str(s).encode()).hexdigest())
    learn = learn.sort_values('h').head(a.n_learn)
    top1 = top5 = n_tok = 0
    bs = 16
    rows_l = learn.to_dict('records')
    for start in range(0, len(rows_l), bs):
        chunk = rows_l[start:start + bs]
        texts = [text_by_id[r['id']] for r in chunk]
        enc = tok(texts, add_special_tokens=True, truncation=True, max_length=a.max_length,
                  padding=True, return_tensors='pt')
        input_ids = enc['input_ids'].to(dev)
        attn = enc['attention_mask'].to(dev)
        labels = torch.full_like(input_ids, -100)
        for j, r in enumerate(chunk):
            for p in r['positions']:
                if p < input_ids.size(1):
                    original = int(input_ids[j, p].item())
                    input_ids[j, p] = tok.mask_token_id
                    labels[j, p] = original
        with torch.inference_mode():
            h = model.encoder(input_ids=input_ids, attention_mask=attn,
                              return_dict=True).last_hidden_state
            m = labels.ne(-100)
            logits = lm_head(h[m])
            t5 = logits.topk(5, dim=-1).indices
            gold = labels[m]
            top1 += int((t5[:, 0] == gold).sum())
            top5 += int((t5 == gold.unsqueeze(-1)).any(dim=-1).sum())
            n_tok += int(gold.numel())
    top1_acc = top1 / max(n_tok, 1)
    top5_acc = top5 / max(n_tok, 1)

    # ---- G0.4 gradient calibration on one labeled + one unlabeled batch ----
    model.train()
    lb_rows = [{'id': i, 'text': txt[i]} for i in train_ids[:16]]
    enc_lb = tok([r['text'] for r in lb_rows], add_special_tokens=True, truncation=True,
                 max_length=a.max_length, padding=True, return_tensors='pt')
    enc_lb = {k: v.to(dev) for k, v in enc_lb.items()}
    yb = torch.tensor(y_train[:16], dtype=torch.float32, device=dev)
    pred = model(**enc_lb)
    loss_sup = F.l1_loss(pred, yb)

    ulb_rows = rows_l[:16]
    enc_ulb = tok([text_by_id[r['id']] for r in ulb_rows],
                  add_special_tokens=True, truncation=True, max_length=a.max_length,
                  padding=True, return_tensors='pt')
    input_ids = enc_ulb['input_ids'].to(dev)
    attn = enc_ulb['attention_mask'].to(dev)
    labels = torch.full_like(input_ids, -100)
    for j, r in enumerate(ulb_rows):
        for p in r['positions']:
            if p < input_ids.size(1):
                original = int(input_ids[j, p].item())
                input_ids[j, p] = tok.mask_token_id
                labels[j, p] = original
    h = model.encoder(input_ids=input_ids, attention_mask=attn,
                      return_dict=True).last_hidden_state
    m = labels.ne(-100)
    logits = lm_head(h[m])
    loss_aux = F.cross_entropy(logits, labels[m])

    params = {}
    for p in list(model.parameters()) + list(lm_head.parameters()):
        if p.requires_grad:
            params[id(p)] = p
    params = list(params.values())
    g_sup = torch.autograd.grad(loss_sup, params, retain_graph=True, allow_unused=True)
    g_aux = torch.autograd.grad(loss_aux, params, retain_graph=False, allow_unused=True)
    n_sup = math.sqrt(sum(float((g.detach() ** 2).sum()) for g in g_sup if g is not None))
    n_aux = math.sqrt(sum(float((g.detach() ** 2).sum()) for g in g_aux if g is not None))
    ratio = n_aux / max(n_sup, 1e-12)
    lam = 0.05 * n_sup / max(n_aux, 1e-12)

    checks = {
        'G0_1_coverage': bool(coverage >= 0.50 and mean_masks_covered >= 1.0),
        'G0_2_manipulation': bool(sel_abs >= 0.20 and rand_abs <= 0.12 and unique_words >= 200),
        'G0_3_learnability': bool(0.05 <= top5_acc <= 0.95),
        'G0_4_gradient_budget': bool(0.01 <= ratio <= 10.0),
    }
    gate0_pass = all(checks.values())
    decision = 'PASS' if gate0_pass else 'NO_GO'

    res = {
        'candidate': 'AMTM (Affect-Masked Token Modeling)',
        'task_id': 'RESEARCH_0013',
        'phase': 'gate0',
        'decision': decision,
        'gate0_pass': gate0_pass,
        'checks': checks,
        'corpus': {
            'n': len(corpus_ids),
            'sha256': hashlib.sha256('\n'.join(corpus_ids).encode()).hexdigest(),
            'overlap_holdout': len(overlap),
        },
        'word_list': {
            'nrc_rows': int(len(nrc)),
            'single_token_words': int(len(single)),
            'affect_eps': AFFECT_EPS,
            'max_masks_per_sentence': MAX_MASKS,
            'unique_selected_word_types': int(unique_words),
            'top_selected_words': pd.Series(all_words).value_counts().head(20).astype(int).to_dict() if all_words else {},
        },
        'coverage': {
            'n_sentences': int(len(df)),
            'n_covered': int(len(covered)),
            'fraction_covered': float(coverage),
            'mean_masks_per_covered': mean_masks_covered,
            'mean_selected_abs': sel_abs,
            'mean_random_abs': rand_abs,
        },
        'learnability': {
            'n_sentences': int(len(rows_l)),
            'n_masked_tokens': int(n_tok),
            'top1_accuracy': float(top1_acc),
            'top5_accuracy': float(top5_acc),
        },
        'gradient': {
            'g_sup': float(n_sup),
            'g_aux_lambda1': float(n_aux),
            'ratio_aux_over_sup': float(ratio),
            'lambda_target_5pct': float(lam),
            'loss_sup': float(loss_sup.detach()),
            'loss_aux': float(loss_aux.detach()),
        },
        'base_ckpt': str(a.base_ckpt),
        'base_ckpt_sha256': sha256_file(a.base_ckpt),
        'prereg_sha256': sha256_file(PREREG),
        'script_sha256': sha256_file(Path(__file__)),
        'train_ids_sha256': hashlib.sha256('\n'.join(train_ids).encode()).hexdigest(),
        'holdout_ids_sha256': hashlib.sha256('\n'.join(hold_ids).encode()).hexdigest(),
        'holdout_labels_used': False,
        'dev_read': False,
        'test_read': False,
        'gpu_lock': 'Supervisor held /root/autodl-tmp/rankup_project/supervisor_gpu.lock; '
                    'Worker ran directly without re-acquiring flock.',
    }
    (out / 'gate0.json').write_text(json.dumps(res, indent=2) + '\n')
    (out / 'run_config.json').write_text(json.dumps(
        {**vars(a), 'device': str(dev)}, indent=2, default=str) + '\n')
    # persist the deterministic word list for the pilot
    wl = pd.DataFrame(sorted(single.items()), columns=['form', 'token_id'])
    wl['base_word'] = wl['form'].map(form2base)
    wl.to_csv(out / 'single_token_affect_vocab.tsv', sep='\t', index=False)
    print(json.dumps({
        'decision': decision, 'checks': checks, 'coverage': res['coverage'],
        'learnability': res['learnability'], 'gradient': res['gradient'],
    }, indent=2), flush=True)
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
