#!/usr/bin/env python3
"""RESEARCH_0006 RMSC Gate 0 (pre-training, no optimizer steps).

Builds round-trip-verified MLM word substitutions on the unlabeled EmoBank
training corpus, checks that the edits are non-destructive, and measures the
consistency-gradient / supervision-gradient ratio so the pilot lambda is fixed
before any training.  No labels are used except the fold's 400 TRAIN labels for
the gradient probe (never for selecting substitutions).

No DEV/TEST access.  Holdout ids are asserted disjoint from the corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path('/root/autodl-tmp/rankup_project')
REPO = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-msc'
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import NORM_COLUMNS, read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
    RobertaVADRegressor, set_seed,
)
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402

DIMS = ('V', 'A', 'D')
CST = timezone(timedelta(hours=8))
PREREG = WORK / 'docs/M1_RMSC_PREREG_20261105.md'


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def build_corpus(data_root: Path):
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(data_root / f'lb500_s{s}' / 'train_ulb.parquet')
        sets.append(set(u['id'].astype(str)))
        for i, t in zip(u['id'], u['text']):
            texts.setdefault(str(i), t)
    ids = sorted(set.intersection(*sets))
    return ids, [texts[i] for i in ids]


def choose_positions(ids_row, attn_row, rng, mask_id, rate=0.15, max_pos=10):
    L = int(attn_row.sum())
    cand = [p for p in range(1, L - 1) if int(ids_row[p]) not in (0, 1, 2)]
    if not cand:
        return []
    k = max(1, min(max_pos, int(round(rate * len(cand)))))
    k = min(k, len(cand))
    return sorted(int(x) for x in rng.choice(np.array(cand), size=k, replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path,
                    default=ROOT / 'data/emobank_processed')
    ap.add_argument('--manifest', type=Path,
                    default=REPO / 'outputs/p0/fold_manifest.json')
    ap.add_argument('--data-seed', type=int, default=0)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--mlm-path', type=Path,
                    default=ROOT / 'pretrained/roberta-base')
    ap.add_argument('--base-ckpt', type=Path,
                    default=REPO / 'outputs/simcse_e0/seed0_fold0/base.pth')
    ap.add_argument('--out-dir', type=Path,
                    default=WORK / 'outputs/msc')
    ap.add_argument('--mask-rate', type=float, default=0.15)
    ap.add_argument('--max-pos', type=int, default=10)
    ap.add_argument('--mask-seed', type=int, default=20261105)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--max-length', type=int, default=128)
    ap.add_argument('--preserve-n', type=int, default=1000)
    ap.add_argument('--probe-n', type=int, default=16)
    ap.add_argument('--target-grad-ratio', type=float, default=0.10)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output: {out}')
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    print(f'[env] device={dev} torch={torch.__version__}', flush=True)

    corpus_ids, corpus_texts = build_corpus(a.data_root)
    corpus_sha = hashlib.sha256('\n'.join(corpus_ids).encode()).hexdigest()
    man = json.loads(a.manifest.read_text())
    hold_ids = set(str(x) for x in man['fold_ids'][str(a.fold)])
    overlap = hold_ids & set(corpus_ids)
    if overlap:
        raise RuntimeError(f'holdout ids in unlabeled corpus: {len(overlap)}')
    print(f'[corpus] n={len(corpus_ids)} sha={corpus_sha[:16]} '
          f'holdout_overlap=0', flush=True)

    tok = AutoTokenizer.from_pretrained(str(a.mlm_path), local_files_only=True,
                                        use_fast=True)
    mlm = AutoModelForMaskedLM.from_pretrained(
        str(a.mlm_path), local_files_only=True).to(dev).eval()
    mask_id = tok.mask_token_id
    special = torch.tensor([0, 1, 2], device=dev)

    subs_mlm, subs_rnd = [], []
    n_edit_list, rt_ratio_list = [], []
    rng_master = np.random.default_rng(a.mask_seed)
    n_acc, n_edit_total, rt_all = 0, 0, []
    n = len(corpus_texts)
    for start in range(0, n, a.batch_size):
        bt = corpus_texts[start:start + a.batch_size]
        enc = tok(bt, padding=True, truncation=True,
                  max_length=a.max_length, return_tensors='pt')
        ids = enc['input_ids']
        attn = enc['attention_mask']
        B, L = ids.shape
        masked = ids.clone()
        pos_list = []
        for i in range(B):
            rng = np.random.default_rng(
                a.mask_seed + 7919 * (start + i))
            pos = choose_positions(ids[i], attn[i], rng, mask_id,
                                   a.mask_rate, a.max_pos)
            pos_list.append(pos)
            if pos:
                masked[i, pos] = mask_id
        with torch.no_grad():
            logits = mlm(input_ids=masked.to(dev),
                         attention_mask=attn.to(dev)).logits
        sub_mlm = ids.clone()
        sub_rnd = ids.clone()
        for i in range(B):
            pos = pos_list[i]
            if not pos:
                continue
            lg = logits[i, pos, :].clone()
            lg[:, special] = -1e9
            top2 = lg.topk(2, dim=-1).indices.cpu()
            for j, p in enumerate(pos):
                orig = int(ids[i, p])
                prop = int(top2[j, 0])
                if prop == orig:
                    prop = int(top2[j, 1])
                sub_mlm[i, p] = prop
                sub_rnd[i, p] = int(rng_master.integers(1000, 50000))
        # round-trip check: mask the edited positions of the MLM view and ask
        # whether the original token is in the top-5.
        rt_in = sub_mlm.clone()
        for i in range(B):
            if pos_list[i]:
                rt_in[i, pos_list[i]] = mask_id
        with torch.no_grad():
            rt_logits = mlm(input_ids=rt_in.to(dev),
                            attention_mask=attn.to(dev)).logits
        for i in range(B):
            pos = pos_list[i]
            if not pos:
                subs_mlm.append(None)
                subs_rnd.append(None)
                n_edit_list.append(0)
                rt_ratio_list.append(None)
                continue
            top5 = rt_logits[i, pos, :].topk(5, dim=-1).indices.cpu()
            oks = []
            for j, p in enumerate(pos):
                oks.append(int(ids[i, p]) in set(int(x) for x in top5[j]))
            rt_ratio = float(np.mean(oks))
            # count actual token changes
            n_ch = int((sub_mlm[i, pos] != ids[i, pos]).sum())
            if n_ch >= 1 and rt_ratio >= 0.5:
                n_acc += 1
                n_edit_total += n_ch
                rt_all.append(rt_ratio)
                subs_mlm.append(tok.decode(sub_mlm[i], skip_special_tokens=True))
                subs_rnd.append(tok.decode(sub_rnd[i], skip_special_tokens=True))
                n_edit_list.append(n_ch)
                rt_ratio_list.append(rt_ratio)
            else:
                subs_mlm.append(None)
                subs_rnd.append(None)
                n_edit_list.append(n_ch)
                rt_ratio_list.append(rt_ratio)
        if (start // a.batch_size) % 20 == 0:
            print(f'[subs] {start + B}/{n} accepted={n_acc}', flush=True)

    coverage = n_acc / n
    mean_edits = (n_edit_total / n_acc) if n_acc else 0.0
    print(f'[subs] coverage={coverage:.4f} accepted={n_acc} '
          f'mean_edits={mean_edits:.3f} mean_rt={np.mean(rt_all):.3f}',
          flush=True)

    accepted = [i for i, s in enumerate(subs_mlm) if s is not None]
    with open(out / 'substitutions.jsonl', 'w', encoding='utf-8') as f:
        for i in accepted:
            f.write(json.dumps({
                'id': corpus_ids[i],
                'sub_mlm': subs_mlm[i],
                'sub_rnd': subs_rnd[i],
                'n_edit': int(n_edit_list[i]),
                'roundtrip_ratio': float(rt_ratio_list[i]),
            }, ensure_ascii=False) + '\n')

    # ---------- G2 preservation proxy (text only, no labels) ----------
    rng_g2 = np.random.default_rng(12345)
    sample_idx = list(rng_g2.choice(accepted, size=min(a.preserve_n, len(accepted)),
                                    replace=False))
    model = RobertaVADRegressor(str(ROOT / 'pretrained/roberta-base-simcse'),
                                dropout=0.1, offline=True).to(dev)
    ck = torch.load(a.base_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    model.eval()

    def predict(texts, bs=64):
        outs = []
        with torch.inference_mode():
            for i in range(0, len(texts), bs):
                b = tok(texts[i:i + bs], padding=True, truncation=True,
                        max_length=a.max_length, return_tensors='pt')
                b = {k: v.to(dev) for k, v in b.items()}
                outs.append(model(**b).float().cpu())
        return torch.cat(outs).numpy()

    orig_pred = predict([corpus_texts[i] for i in sample_idx])
    subs_pred = predict([subs_mlm[i] for i in sample_idx])
    per_dim = {}
    corrs = []
    for j, d in enumerate(DIMS):
        delta = np.abs(subs_pred[:, j] - orig_pred[:, j])
        r = float(np.corrcoef(orig_pred[:, j], subs_pred[:, j])[0, 1])
        corrs.append(r)
        per_dim[d] = {
            'mean_abs_delta': float(delta.mean()),
            'median_abs_delta': float(np.median(delta)),
            'p90_abs_delta': float(np.quantile(delta, 0.9)),
            'pearson_orig_vs_sub': r,
            'frac_within_0.02': float((delta <= 0.02).mean()),
            'frac_within_0.05': float((delta <= 0.05).mean()),
        }
    g2_macro_r = float(np.mean(corrs))
    g2_median_dim_delta = float(np.median(
        [per_dim[d]['mean_abs_delta'] for d in DIMS]))
    print(f'[g2] macro_r={g2_macro_r:.4f} median_dim_delta='
          f'{g2_median_dim_delta:.4f}', flush=True)

    # ---------- G3 gradient-ratio probe (no optimizer step) ----------
    lb = read_gold(a.data_root / f'lb500_s{a.data_seed}' / 'train_lb.parquet',
                   expected_n=500)
    hold_set = set(str(x) for x in man['fold_ids'][str(a.fold)])
    train_ids = [str(x) for x in lb['id'] if str(x) not in hold_set]
    lb_train = lb[lb['id'].astype(str).isin(train_ids)].reset_index(drop=True)
    y_train = lb_train.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)
    rng = np.random.default_rng(777)
    li = rng.choice(len(lb_train), size=a.probe_n, replace=False)
    probe_texts = lb_train['text'].iloc[li].tolist()
    probe_y = torch.tensor(y_train[li], dtype=torch.float32, device=dev)
    ui = rng.choice(len(accepted), size=a.probe_n, replace=False)
    probe_orig = [corpus_texts[accepted[i]] for i in ui]
    probe_mlm = [subs_mlm[accepted[i]] for i in ui]
    probe_rnd = [subs_rnd[accepted[i]] for i in ui]

    def enc_texts(texts):
        b = tok(texts, padding=True, truncation=True,
                max_length=a.max_length, return_tensors='pt')
        return {k: v.to(dev) for k, v in b.items()}

    params = [p for p in model.parameters() if p.requires_grad]
    model.eval()

    def gnorm(loss):
        gs = torch.autograd.grad(loss, params, allow_unused=True)
        return float(torch.sqrt(sum((g.detach().float().pow(2).sum()
                                     for g in gs if g is not None))))

    loss_sup = F.l1_loss(model(**enc_texts(probe_texts)), probe_y)
    g_sup = gnorm(loss_sup)
    ratios, lambdas = {}, {}
    for name, texts in (('msc', probe_mlm), ('rnd', probe_rnd)):
        with torch.no_grad():
            p_o = model(**enc_texts(probe_orig))
        p_s = model(**enc_texts(texts))
        loss_aux = F.mse_loss(p_s, p_o)
        g_aux = gnorm(loss_aux)
        r = g_aux / max(g_sup, 1e-12)
        lam = float(np.clip(a.target_grad_ratio / max(r, 1e-12), 0.02, 50.0))
        ratios[name] = {
            'grad_sup': g_sup, 'grad_aux': g_aux, 'ratio': r,
            'aux_loss': float(loss_aux.detach()), 'lambda': lam,
            'mse_orig_sub': float(loss_aux.detach()),
        }
        lambdas[name] = lam
        print(f'[g3] {name}: g_sup={g_sup:.4f} g_aux={g_aux:.4f} '
              f'ratio={r:.5f} lambda={lam:.4f}', flush=True)

    checks = {
        'G1_coverage_ge_0.60': bool(coverage >= 0.60),
        'G1_mean_edits_ge_1.0': bool(mean_edits >= 1.0),
        'G2_macro_pearson_ge_0.90': bool(g2_macro_r >= 0.90),
        'G2_median_dim_delta_le_0.05': bool(g2_median_dim_delta <= 0.05),
        'G3_ratio_ge_0.01': bool(min(ratios['msc']['ratio'],
                                     ratios['rnd']['ratio']) >= 0.01),
        'G3_ratio_le_10': bool(max(ratios['msc']['ratio'],
                                   ratios['rnd']['ratio']) <= 10.0),
    }
    ok = all(checks.values())
    res = {
        'candidate': 'RMSC (Round-trip-verified MLM Substitution Consistency)',
        'task_id': 'RESEARCH_0006',
        'level': 'gate0_offline',
        'timestamp': datetime.now(CST).isoformat(timespec='seconds'),
        'device': str(dev),
        'prereg_path': str(PREREG),
        'prereg_sha256': sha256_file(PREREG),
        'base_ckpt': str(a.base_ckpt),
        'base_ckpt_sha256': sha256_file(a.base_ckpt),
        'mlm_path': str(a.mlm_path),
        'corpus': {'n': n, 'sha256': corpus_sha,
                   'source': 'intersection of lb500_s0/s1/s2 train_ulb',
                   'holdout_overlap': 0},
        'masking': {'rate': a.mask_rate, 'max_pos': a.max_pos,
                    'mask_seed': a.mask_seed,
                    'roundtrip_topk': 5, 'roundtrip_accept': 0.5},
        'gate1_g1': {'n_accepted': n_acc, 'coverage': coverage,
                     'mean_edits_per_accepted': mean_edits,
                     'mean_roundtrip_ratio': float(np.mean(rt_all))
                     if rt_all else None},
        'gate1_g2': {'n_sample': len(sample_idx), 'macro_pearson': g2_macro_r,
                     'median_dim_mean_abs_delta': g2_median_dim_delta,
                     'per_dim': per_dim},
        'gate1_g3': ratios,
        'lambda_msc': lambdas['msc'],
        'lambda_rnd': lambdas['rnd'],
        'checks': checks,
        'gate0_pass': ok,
        'decision': 'PASS' if ok else 'NO_GO',
        'dev_read': False, 'test_read': False,
        'holdout_labels_used': False,
    }
    (out / 'msc_gate0.json').write_text(json.dumps(res, indent=2) + '\n')
    print('GATE0', json.dumps({'decision': res['decision'],
                               'checks': checks,
                               'lambda_msc': lambdas['msc'],
                               'lambda_rnd': lambdas['rnd']}, indent=2),
          flush=True)
    print('DONE', out, flush=True)
    if not ok:
        sys.exit(2)


if __name__ == '__main__':
    main()
