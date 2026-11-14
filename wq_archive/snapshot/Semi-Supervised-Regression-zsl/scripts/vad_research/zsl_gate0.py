#!/usr/bin/env python3
"""RESEARCH_0007 ZSL Gate 0.

Zero-shot semantic weak labels for VAD from the frozen local roberta-base MLM
plus a fixed adjective list.  This script only *diagnoses* the weak signal on
the 400 seed0/fold0 training labels; it does not train the VAD model and does
not read DEV/TEST or the 100 fold-out labels.

Frozen criteria are in docs/M1_ZSL_PREREG_20261105.md:
  G1 |Spearman| >= 0.30 in >= 2/3 dims
  G2 real macro |rho| >= 0.30 and real - dimswap >= 0.05
  G3 at lambda=1, grad(aux MSE)/grad(sup L1) in [0.01, 10]
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

ROOT = Path('/root/autodl-tmp/rankup_project')
DATA = ROOT / 'data/emobank_processed'
COMP2 = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-zsl'
BASE = COMP2 / 'outputs/simcse_e0/seed0_fold0/base.pth'
MANIFEST = COMP2 / 'outputs/p0/fold_manifest.json'
PREREG = WORK / 'docs/M1_ZSL_PREREG_20261105.md'
OUT = WORK / 'outputs/zsl'
DIMS = ('V', 'A', 'D')

# Frozen before Gate 0.  Multi-token words are filtered at runtime.
WORDS = {
    'V_high': ['good', 'happy', 'pleasant', 'nice', 'great', 'wonderful', 'positive', 'enjoyable'],
    'V_low': ['bad', 'sad', 'unpleasant', 'awful', 'terrible', 'horrible', 'negative', 'boring'],
    'A_high': ['excited', 'energetic', 'active', 'alert', 'intense', 'lively', 'aroused', 'stimulated'],
    'A_low': ['calm', 'quiet', 'still', 'sleepy', 'dull', 'peaceful', 'relaxed', 'tired'],
    'D_high': ['strong', 'dominant', 'confident', 'powerful', 'certain', 'assertive', 'superior', 'bold'],
    'D_low': ['weak', 'submissive', 'uncertain', 'powerless', 'hesitant', 'passive', 'inferior', 'afraid'],
}
TEMPLATES = (
    ' The writer sounds <mask>.',
    ' Overall, it feels <mask>.',
    ' The emotion is <mask>.',
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def parse_id(i: str):
    m = re.match(r'^(.*)_(\d+)_(\d+)$', str(i))
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def build_corpus():
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f'lb500_s{s}' / 'train_ulb.parquet')
        sets.append(set(u['id']))
        for i, t in zip(u['id'], u['text']):
            texts.setdefault(str(i), str(t))
    corpus_ids = sorted(set.intersection(*sets))
    corpus_sha = hashlib.sha256('\n'.join(corpus_ids).encode()).hexdigest()
    return corpus_ids, [texts[i] for i in corpus_ids], corpus_sha


@torch.inference_mode()
def score_template(mlm, tok, texts, template, dev, bs=64):
    """Return raw pole scores [N,3] for one template (log P(high)-log P(low))."""
    # Resolve single-token words once.
    single = {}
    for key, words in WORDS.items():
        ids = []
        for w in words:
            t = tok(' ' + w, add_special_tokens=False)['input_ids']
            if len(t) == 1:
                ids.append(int(t[0]))
        single[key] = ids
    for key in ('V_high', 'V_low', 'A_high', 'A_low', 'D_high', 'D_low'):
        if len(single[key]) < 4:
            raise RuntimeError(f'fewer than 4 single-token words for {key}: {single[key]}')
    mask_id = tok.mask_token_id
    tpl_ids = tok(template, add_special_tokens=False)['input_ids']
    assert tpl_ids.count(mask_id) == 1
    max_text = 159 - len(tpl_ids)  # room for <s> and </s>
    raw = np.zeros((len(texts), 3), np.float64)
    idx = 0
    for i in range(0, len(texts), bs):
        chunk = texts[i:i + bs]
        rows = []
        for t in chunk:
            txt_ids = tok(t, add_special_tokens=False, truncation=True,
                          max_length=max_text)['input_ids']
            rows.append([tok.bos_token_id] + txt_ids + tpl_ids + [tok.eos_token_id])
        L = max(len(r) for r in rows)
        input_ids = torch.full((len(rows), L), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(rows), L), dtype=torch.long)
        for k, r in enumerate(rows):
            input_ids[k, :len(r)] = torch.tensor(r, dtype=torch.long)
            attn[k, :len(r)] = 1
        enc = {'input_ids': input_ids.to(dev), 'attention_mask': attn.to(dev)}
        logp = F.log_softmax(mlm(**enc).logits.float(), dim=-1)  # [B,L,V]
        pos = (enc['input_ids'] == mask_id).float()
        if not torch.all(pos.sum(1) == 1):
            raise RuntimeError('template must contain exactly one <mask> per row')
        p = pos.argmax(1)
        row_logp = logp[torch.arange(logp.size(0), device=dev), p]  # [B,V]
        for j, dim in enumerate(DIMS):
            hi = row_logp[:, single[f'{dim}_high']].mean(1)
            lo = row_logp[:, single[f'{dim}_low']].mean(1)
            raw[idx:idx + len(chunk), j] = (hi - lo).cpu().numpy()
        idx += len(chunk)
    return raw, {k: v for k, v in single.items()}


@torch.no_grad()
def collect_weak_scores(mlm, tok, texts, dev):
    raws, per_template = [], {}
    for ti, tpl in enumerate(TEMPLATES):
        r, single = score_template(mlm, tok, texts, tpl, dev)
        mu, sd = r.mean(0), r.std(0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        z = (r - mu) / sd
        raws.append(z)
        per_template[f't{ti}'] = {'mean': mu.tolist(), 'std': sd.tolist(),
                                  'single_token_words': single}
        print(f'[score] template {ti + 1}/{len(TEMPLATES)} done', flush=True)
    z = np.mean(raws, axis=0)
    mu, sd = z.mean(0), z.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    z = (z - mu) / sd
    return z, per_template


def fit_affine(w, y, alpha=1.0):
    """Ridge 3x3 affine map from weak scores to normalized VAD, train labels only."""
    X = np.concatenate([w, np.ones((len(w), 1))], axis=1)
    A = np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ y)
    return A


def grad_norm(loss, params):
    for p in params:
        if p.grad is not None:
            p.grad = None
    loss.backward()
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return float(np.sqrt(total))


def main():
    import argparse
    from transformers import AutoTokenizer, RobertaForMaskedLM
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    dev = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    OUT.mkdir(parents=True, exist_ok=True)

    # --- data (text only for the corpus; 400 train labels for the gate) ---
    man = json.loads(MANIFEST.read_text())
    hold_ids = set(str(i) for i in man['fold_ids']['0'])
    lb = pd.read_parquet(DATA / 'lb500_s0' / 'train_lb.parquet')
    lb['id'] = lb['id'].astype(str)
    lb_tr = lb[~lb['id'].isin(hold_ids)].reset_index(drop=True)
    assert len(lb_tr) == 400, len(lb_tr)
    y_tr = lb_tr.loc[:, ['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float64)
    corpus_ids, corpus_texts, corpus_sha = build_corpus()
    assert not (set(corpus_ids) & hold_ids), 'holdout text in corpus'
    print(f'[data] train={len(lb_tr)} corpus={len(corpus_ids)} '
          f'corpus_sha={corpus_sha[:16]}', flush=True)

    tok = AutoTokenizer.from_pretrained(str(ROOT / 'pretrained/roberta-base'),
                                        local_files_only=True, use_fast=True)
    mlm = RobertaForMaskedLM.from_pretrained(str(ROOT / 'pretrained/roberta-base'),
                                             local_files_only=True).to(dev).eval()

    # Score corpus and train texts; z-score each template on the corpus.
    all_ids = corpus_ids + lb_tr['id'].tolist()
    all_texts = corpus_texts + lb_tr['text'].astype(str).tolist()
    w_all, per_template = collect_weak_scores(mlm, tok, all_texts, dev)
    w_corpus = w_all[:len(corpus_ids)]
    w_train = w_all[len(corpus_ids):]

    # --- G1/G2: rank correlation on 400 training labels ---
    rho, pear, swap_rho = {}, {}, {}
    for j, d in enumerate(DIMS):
        rho[d] = float(spearmanr(w_train[:, j], y_tr[:, j]).statistic)
        pear[d] = float(pearsonr(w_train[:, j], y_tr[:, j]).statistic)
    # Dimension-swap control: V scored by A words, A by D words, D by V words.
    swap = {'V': 1, 'A': 2, 'D': 0}
    for j, d in enumerate(DIMS):
        swap_rho[d] = float(spearmanr(w_train[:, swap[d]], y_tr[:, j]).statistic)
    abs_rho = {d: abs(rho[d]) for d in DIMS}
    true_macro = float(np.mean([abs_rho[d] for d in DIMS]))
    swap_macro = float(np.mean([abs(swap_rho[d]) for d in DIMS]))
    g1 = bool(sum(abs_rho[d] >= 0.30 for d in DIMS) >= 2)
    g2 = bool(true_macro >= 0.30 and (true_macro - swap_macro) >= 0.05)

    # --- G3: gradient ratio at lambda=1 on the UVR base ---
    sys.path.insert(0, str(COMP2))
    from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
        RobertaVADRegressor, set_seed)
    vt = AutoTokenizer.from_pretrained(str(ROOT / 'pretrained/roberta-base-simcse'),
                                       local_files_only=True, use_fast=True)
    model = RobertaVADRegressor(str(ROOT / 'pretrained/roberta-base-simcse'),
                                dropout=0.1, offline=True).to(dev)
    ck = torch.load(BASE, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)

    A = fit_affine(w_train, y_tr)
    X = np.concatenate([w_corpus, np.ones((len(w_corpus), 1))], axis=1)
    target_ulb = X @ A
    target_tr = np.concatenate([w_train, np.ones((len(w_train), 1))], axis=1) @ A
    frac_out = float(np.mean((target_ulb < 0) | (target_ulb > 1)))
    print(f'[affine] train_target_mae={np.abs(target_tr - y_tr).mean():.4f} '
          f'ulb_target_outside_[0,1]={frac_out:.3f}', flush=True)

    def encode_rows(texts):
        return vt(texts, padding=True, truncation=True, max_length=128,
                  return_tensors='pt')

    tr_rows = lb_tr.sample(n=16, random_state=20261105).reset_index(drop=True)
    rng = np.random.default_rng(20261105)
    u_idx = rng.choice(len(corpus_texts), 16, replace=False)
    b_tr = {k: v.to(dev) for k, v in encode_rows(tr_rows['text'].astype(str).tolist()).items()}
    b_ulb = {k: v.to(dev) for k, v in encode_rows([corpus_texts[i] for i in u_idx]).items()}
    y_b = torch.tensor(tr_rows.loc[:, ['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float32), device=dev)
    t_b = torch.tensor(target_ulb[u_idx].astype(np.float32), device=dev)

    params = [p for p in model.parameters() if p.requires_grad]
    model.train()
    set_seed(1234)
    g_sup = grad_norm(F.l1_loss(model(**b_tr), y_b), params)
    set_seed(1234)
    g_aux = grad_norm(F.mse_loss(model(**b_ulb), t_b), params)
    ratio = float(g_aux / max(g_sup, 1e-12))
    lam10 = float(0.1 / max(ratio, 1e-12))
    g3 = bool(0.01 <= ratio <= 10.0)
    print(f'[G3] g_sup={g_sup:.4f} g_aux={g_aux:.6f} ratio={ratio:.6f} '
          f'lambda_for_10pct={lam10:.4f}', flush=True)

    # --- save weak scores (text-only signal; no labels attached to unlabeled) ---
    df = pd.DataFrame({'id': all_ids, 'split': ['ulb'] * len(corpus_ids) + ['train'] * len(lb_tr),
                       'w_V': w_all[:, 0], 'w_A': w_all[:, 1], 'w_D': w_all[:, 2]})
    df.to_parquet(OUT / 'weak_scores.parquet', index=False)

    res = {
        'run_id': 'R20261105-RESEARCH0007-ZSL-GATE0',
        'task_id': 'RESEARCH_0007',
        'candidate': 'ZSL (Zero-shot Semantic Labeler)',
        'level': 'offline_gate',
        'n_train_labels': int(len(lb_tr)),
        'n_corpus': int(len(corpus_ids)),
        'corpus_sha256': corpus_sha,
        'dims': list(DIMS),
        'spearman_rho': rho,
        'pearson_r': pear,
        'abs_spearman': abs_rho,
        'dimswap_spearman_rho': swap_rho,
        'true_macro_abs_rho': true_macro,
        'dimswap_macro_abs_rho': swap_macro,
        'affine_train_target_mae': float(np.abs(target_tr - y_tr).mean()),
        'affine_ulb_target_outside_0_1_frac': frac_out,
        'grad_sup': g_sup,
        'grad_aux_lambda1': g_aux,
        'grad_ratio': ratio,
        'lambda_for_10pct': lam10,
        'checks': {
            'G1_at_least_2_dims_abs_rho_ge_0.30': g1,
            'G2_specificity_ge_0.05_and_macro_ge_0.30': g2,
            'G3_grad_ratio_in_0.01_10': g3,
        },
        'gate0_pass': bool(g1 and g2 and g3),
        'decision': 'PASS' if (g1 and g2 and g3) else 'NO_GO',
        'base_ckpt': str(BASE),
        'base_ckpt_sha256': sha256_file(BASE),
        'prereg_sha256': sha256_file(PREREG),
        'script_sha256': sha256_file(Path(__file__)),
        'word_lists': WORDS,
        'templates': list(TEMPLATES),
        'per_template': per_template,
        'weak_scores_path': str(OUT / 'weak_scores.parquet'),
        'weak_scores_sha256': sha256_file(OUT / 'weak_scores.parquet'),
        'device': str(dev),
        'dev_read': False,
        'test_read': False,
        'holdout_labels_used': False,
        'holdout_text_in_corpus': False,
    }
    (OUT / 'zsl_gate0.json').write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps({k: res[k] for k in ('spearman_rho', 'true_macro_abs_rho',
                                         'dimswap_macro_abs_rho', 'grad_ratio',
                                         'checks', 'gate0_pass', 'decision')}, indent=2))
    print('DONE', OUT / 'zsl_gate0.json')


if __name__ == '__main__':
    main()
