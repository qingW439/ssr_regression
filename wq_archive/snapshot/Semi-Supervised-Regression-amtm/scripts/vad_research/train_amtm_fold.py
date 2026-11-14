#!/usr/bin/env python3
"""RESEARCH_0013 AMTM bounded seed0/fold0 pilot: one arm.

Arms
  ctrl : matched pure-supervision 96-step readout, lambda_u=0
  amtm : L1 + lambda * CE on masked affect tokens (NRC-VAD only selects positions)
  rand : identical pipeline, same lambda and mask count, random non-affect positions

Frozen by docs/M1_AMTM_PREREG_20261106.md.  No DEV/TEST; holdout labels are used only
after the model and all predictions are frozen.  No historical checkpoint is overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForMaskedLM, AutoTokenizer

ROOT = Path('/root/autodl-tmp/rankup_project')
REPO = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-amtm'
PREREG = WORK / 'docs/M1_AMTM_PREREG_20261106.md'
GATE0 = WORK / 'outputs/amtm/gate0/gate0.json'
DIMS = ('V', 'A', 'D')
AFFECT_EPS = 0.20
MAX_MASKS = 4
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK / 'scripts/vad_research'))
from amtm_gate0 import (build_corpus, build_single_token_vocab, load_nrc,  # noqa: E402
                        stable_seed)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class LabeledData(Dataset):
    def __init__(self, ids, texts, y):
        self.ids, self.texts = list(ids), list(texts)
        self.y = np.asarray(y, np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.texts[i], self.y[i], self.ids[i]


class MaskedData(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return self.records[i]


def collate_labeled(tok, max_len=128):
    def f(batch):
        texts = [x[0] for x in batch]
        y = torch.tensor(np.stack([x[1] for x in batch]), dtype=torch.float32)
        ids = [x[2] for x in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len,
                  return_tensors='pt')
        return enc, y, ids
    return f


def collate_masked(tok, max_len=128):
    def f(batch):
        texts = [r['text'] for r in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len,
                  return_tensors='pt')
        input_ids = enc['input_ids']
        attn = enc['attention_mask']
        labels = torch.full_like(input_ids, -100)
        for j, r in enumerate(batch):
            for p, orig in zip(r['positions'], r['labels']):
                if p < input_ids.size(1):
                    input_ids[j, p] = tok.mask_token_id
                    labels[j, p] = orig
        return {'input_ids': input_ids, 'attention_mask': attn}, labels
    return f


def build_mask_records(corpus_ids, text_by_id, tok, nrc, single, form2base, mode):
    id2words = {}
    for form, i in single.items():
        id2words.setdefault(i, []).append(form)
    records = []
    for sid in corpus_ids:
        text = text_by_id[sid]
        ids = tok(text, add_special_tokens=True, truncation=True, max_length=128)['input_ids']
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
        if not chosen:
            continue
        selected = [c[1] for c in chosen]
        if mode == 'amtm':
            pos = selected
        else:
            pool = [p for p in range(len(ids)) if p not in (0, 1, 2) and p not in set(selected)]
            rng = random.Random(stable_seed(sid))
            if len(pool) >= len(selected):
                pos = rng.sample(pool, len(selected))
            else:
                pos = rng.choices(pool, k=len(selected)) if pool else []
        records.append({
            'id': sid, 'text': text,
            'positions': sorted(pos),
            'labels': [int(ids[p]) for p in sorted(pos)],
            'n_mask': len(pos),
        })
    return records


def metrics(y, p):
    sys.path.insert(0, str(REPO))
    from scripts.emobank.train_emobank_supervised import metric_report
    m = metric_report(y, p)
    return {
        'macro_mae': float(m['macro_mae_original_scale']),
        'macro_pearson': float(np.mean([m[d]['pearson'] for d in DIMS])),
        'macro_ccc': float(np.mean([m[d]['ccc'] for d in DIMS])),
        'macro_r2': float(np.mean([m[d]['r2'] for d in DIMS])),
        'per_dim': {d: {k: float(m[d][k]) for k in ('mae', 'pearson', 'ccc', 'r2')}
                    for d in DIMS},
        'pred_std': {d: float(p[:, i].std()) for i, d in enumerate(DIMS)},
        'true_std': {d: float(y[:, i].std()) for i, d in enumerate(DIMS)},
        'sd_ratio': {d: float(p[:, i].std() / max(y[:, i].std(), 1e-12))
                     for i, d in enumerate(DIMS)},
        'mean_bias': {d: float((p[:, i] - y[:, i]).mean()) for i, d in enumerate(DIMS)},
        'out_of_range_count': int(m['out_of_range_count']),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--arm', choices=('ctrl', 'amtm', 'rand'), required=True)
    ap.add_argument('--manifest', type=Path, default=REPO / 'outputs/p0/fold_manifest.json')
    ap.add_argument('--data-root', type=Path, default=ROOT / 'data/emobank_processed')
    ap.add_argument('--pretrain-path', type=Path, default=ROOT / 'pretrained/roberta-base-simcse')
    ap.add_argument('--lm-path', type=Path, default=ROOT / 'pretrained/roberta-base')
    ap.add_argument('--base-ckpt', type=Path,
                    default=REPO / 'outputs/simcse_e0/seed0_fold0/base.pth')
    ap.add_argument('--gate0', type=Path, default=GATE0)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=96)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--ulb-batch-size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--clip-grad-norm', type=float, default=1.0)
    ap.add_argument('--max-length', type=int, default=128)
    ap.add_argument('--lambda-target', type=float, default=0.05)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output: {out}')
    out.mkdir(parents=True, exist_ok=True)
    print(f'[start] {pd.Timestamp.now(tz="Asia/Shanghai").isoformat()} arm={a.arm}', flush=True)

    sys.path.insert(0, str(REPO))
    from semilearn.datasets.nlp_datasets.emobank import NORM_COLUMNS, read_gold  # noqa
    from scripts.vad_research.train_roberta_vad_supervised import (  # noqa
        RobertaVADRegressor, set_seed)
    from scripts.vad_research.train_acvr import encode, knn_calibrate, predict_texts  # noqa
    from scripts.emobank.train_emobank_supervised import metric_report  # noqa

    # ---- data ----
    lb = read_gold(a.data_root / 'lb500_s0' / 'train_lb.parquet', expected_n=500)
    lb['id'] = lb['id'].astype(str)
    man = json.loads(a.manifest.read_text())
    hold_ids = [str(i) for i in man['fold_ids'][str(a.fold)]]
    hold_set = set(hold_ids)
    train_ids = [str(i) for i in lb['id'] if str(i) not in hold_set]
    if len(hold_ids) != 100 or len(train_ids) != 400:
        raise ValueError('bad fold sizes')
    lb_train = lb.set_index('id').loc[train_ids].reset_index()
    lb_hold = lb.set_index('id').loc[hold_ids].reset_index()
    if len(lb_train) != 400 or len(lb_hold) != 100:
        raise ValueError('label frames do not match fold')
    y_train = lb_train.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)
    y_hold = lb_hold.loc[:, list(NORM_COLUMNS)].to_numpy(np.float32)

    corpus_ids, corpus_texts = build_corpus(a.data_root)
    text_by_id = dict(zip(corpus_ids, corpus_texts))
    if set(corpus_ids) & hold_set:
        raise RuntimeError('holdout id in unlabeled corpus')

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True,
                                        use_fast=True)
    nrc = load_nrc()
    single, form2base = build_single_token_vocab(tok, nrc)
    print(f'[vocab] single_token_forms={len(single)}', flush=True)

    records = []
    if a.arm != 'ctrl':
        records = build_mask_records(corpus_ids, text_by_id, tok, nrc, single,
                                     form2base,
                                     'amtm' if a.arm == 'amtm' else 'rand')
        if not records:
            raise RuntimeError('empty MLM corpus')
    mask_stats = {
        'n_sentences': len(records),
        'mean_masks': float(np.mean([r['n_mask'] for r in records])) if records else 0.0,
        'total_masks': int(sum(r['n_mask'] for r in records)) if records else 0,
    }
    print(f'[mask] arm={a.arm} {mask_stats}', flush=True)

    gate0 = json.loads(a.gate0.read_text())
    if a.arm != 'ctrl' and not gate0.get('gate0_pass'):
        raise RuntimeError('Gate 0 did not pass; refusing to train')
    lam = 0.0 if a.arm == 'ctrl' else float(gate0['gradient']['lambda_target_5pct'])
    print(f'[lambda] arm={a.arm} lambda={lam:.8f}', flush=True)

    # ---- model ----
    set_seed(2_000 + a.fold)
    model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True).to(dev)
    ck = torch.load(a.base_ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    mlm = AutoModelForMaskedLM.from_pretrained(str(a.lm_path), local_files_only=True)
    lm_head = mlm.lm_head.to(dev)
    del mlm
    lm_head.decoder.weight = model.encoder.embeddings.word_embeddings.weight
    print('[model] base.pth loaded; LM head tied to encoder embeddings', flush=True)

    lb_text = dict(zip(lb['id'], lb['text']))
    lb_ds = LabeledData(train_ids, [str(lb_text[i]) for i in train_ids], y_train)
    lb_dl = DataLoader(lb_ds, batch_size=a.batch_size, shuffle=True,
                       collate_fn=collate_labeled(tok, a.max_length),
                       generator=torch.Generator().manual_seed(17_000 + a.fold))
    lb_it = iter(lb_dl)
    ulb_dl = None
    ulb_it = None
    if a.arm != 'ctrl':
        ulb_ds = MaskedData(records)
        ulb_dl = DataLoader(ulb_ds, batch_size=a.ulb_batch_size, shuffle=True,
                            collate_fn=collate_masked(tok, a.max_length),
                            generator=torch.Generator().manual_seed(31_000 + a.fold))
        ulb_it = iter(ulb_dl)

    params = list(model.parameters()) if a.arm == 'ctrl' else list(
        {id(p): p for p in list(model.parameters()) + list(lm_head.parameters())}.values())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)

    model.train()
    if a.arm != 'ctrl':
        lm_head.train()
    sup_losses, aux_losses, total_losses = [], [], []
    for step in range(a.steps):
        # identical regression-forward dropout stream for all arms
        torch.manual_seed(2_000 + 1_000 * a.fold + step)
        try:
            b, yy, _ = next(lb_it)
        except StopIteration:
            lb_it = iter(DataLoader(lb_ds, batch_size=a.batch_size, shuffle=True,
                                    collate_fn=collate_labeled(tok, a.max_length),
                                    generator=torch.Generator().manual_seed(
                                        17_000 + a.fold + step + 1)))
            b, yy, _ = next(lb_it)
        b = {k: v.to(dev) for k, v in b.items()}
        yy = yy.to(dev)
        pred = model(**b)
        loss_sup = F.l1_loss(pred, yy)
        loss = loss_sup
        aux_val = 0.0
        if a.arm != 'ctrl':
            try:
                ub, ulab = next(ulb_it)
            except StopIteration:
                ulb_it = iter(DataLoader(ulb_ds, batch_size=a.ulb_batch_size, shuffle=True,
                                         collate_fn=collate_masked(tok, a.max_length),
                                         generator=torch.Generator().manual_seed(
                                             31_000 + a.fold + step + 1)))
                ub, ulab = next(ulb_it)
            ub = {k: v.to(dev) for k, v in ub.items()}
            ulab = ulab.to(dev)
            h = model.encoder(**ub, return_dict=True).last_hidden_state
            m = ulab.ne(-100)
            logits = lm_head(h[m])
            loss_aux = F.cross_entropy(logits, ulab[m])
            loss = loss_sup + lam * loss_aux
            aux_val = float(loss_aux.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, a.clip_grad_norm)
        opt.step()
        sup_losses.append(float(loss_sup.detach()))
        aux_losses.append(aux_val)
        total_losses.append(float(loss.detach()))
        if (step + 1) % 16 == 0 or step == 0:
            print(f'[train] step {step + 1}/{a.steps} sup={sup_losses[-1]:.6f} '
                  f'aux={aux_val:.6f} total={total_losses[-1]:.6f}', flush=True)

    # ---- holdout prediction ----
    model.eval()
    if a.arm != 'ctrl':
        lm_head.eval()
    ho_texts = lb_hold['text'].tolist()
    with torch.inference_mode():
        ho_ds = LabeledData(hold_ids, ho_texts, y_hold)
        ho_dl = DataLoader(ho_ds, batch_size=32, shuffle=False,
                           collate_fn=collate_labeled(tok, a.max_length))
        raw_h, ids_h = [], []
        for b, y, bid in ho_dl:
            b = {k: v.to(dev) for k, v in b.items()}
            raw_h.append(model(**b).float().cpu())
            ids_h.extend(bid)
        raw_h = torch.cat(raw_h).numpy()

        l_feat = encode(model.encoder, lb_train['text'].tolist(), tok, dev).to(dev)
        hold_feat = encode(model.encoder, ho_texts, tok, dev).to(dev)
        ulb = pd.read_parquet(a.data_root / 'lb500_s0' / 'train_ulb.parquet')
        raw_ulb = predict_texts(model, ulb['text'].tolist(), tok, dev, bs=64)
        mu_ulb = raw_ulb.mean(0).to(dev)
        q = knn_calibrate(torch.tensor(raw_h, device=dev), hold_feat, l_feat,
                          torch.tensor(y_train, device=dev), 20, 0.1, 0.4, 0.3)
        q = mu_ulb + (q - mu_ulb) * 1.2
        vrr_h = q.cpu().numpy()

    raw_m = metrics(y_hold, raw_h)
    vrr_m = metrics(y_hold, vrr_h)

    df = pd.DataFrame({'id': ids_h, 'fold': a.fold})
    for j, d in enumerate(DIMS):
        df[f'y_{d}'] = y_hold[:, j]
        df[f'raw_{d}'] = raw_h[:, j]
        df[f'vrr_{d}'] = vrr_h[:, j]
    df.to_parquet(out / 'oof_predictions.parquet', index=False)

    res = {
        'candidate': 'AMTM (Affect-Masked Token Modeling)',
        'task_id': 'RESEARCH_0013',
        'arm': a.arm,
        'fold': a.fold,
        'data_seed': 0,
        'n_train': int(len(lb_train)),
        'n_holdout': int(len(lb_hold)),
        'steps': a.steps,
        'lr': a.lr,
        'lambda_u': float(lam),
        'lambda_target': a.lambda_target,
        'mask_stats': mask_stats,
        'sup_loss_first': sup_losses[0] if sup_losses else None,
        'sup_loss_last': sup_losses[-1] if sup_losses else None,
        'aux_loss_first': aux_losses[0] if aux_losses else None,
        'aux_loss_last': aux_losses[-1] if aux_losses else None,
        'raw': raw_m,
        'vrr': vrr_m,
        'gate0_sha256': sha256_file(a.gate0),
        'gate0_decision': gate0.get('decision'),
        'base_ckpt': str(a.base_ckpt),
        'base_ckpt_sha256': sha256_file(a.base_ckpt),
        'prereg_sha256': sha256_file(PREREG),
        'script_sha256': sha256_file(Path(__file__)),
        'corpus_n': int(len(corpus_ids)),
        'corpus_sha256': hashlib.sha256('\n'.join(corpus_ids).encode()).hexdigest(),
        'train_ids_sha256': hashlib.sha256('\n'.join(train_ids).encode()).hexdigest(),
        'holdout_ids_sha256': hashlib.sha256('\n'.join(hold_ids).encode()).hexdigest(),
        'holdout_labels_used_in_training': False,
        'holdout_in_mlm_corpus': False,
        'dev_read': False,
        'test_read': False,
        'checkpoint_saved': False,
    }
    (out / 'amtm_metrics.json').write_text(json.dumps(res, indent=2) + '\n')
    (out / 'run_config.json').write_text(json.dumps(
        {**vars(a), 'device': str(dev), 'lambda_used': float(lam)}, indent=2,
        default=str) + '\n')
    (out / 'label_isolation.json').write_text(json.dumps({
        'fold': a.fold, 'train_n': len(lb_train), 'holdout_n': len(lb_hold),
        'train_holdout_overlap': len(set(train_ids) & hold_set),
        'holdout_labels_used_in_training': False,
        'holdout_labels_used_for_metrics_only': True,
        'holdout_in_mlm_corpus': False,
        'dev_read': False, 'test_read': False,
    }, indent=2) + '\n')
    print(json.dumps({'arm': a.arm, 'raw': raw_m, 'vrr': vrr_m,
                      'lambda': float(lam), 'mask_stats': mask_stats}, indent=2), flush=True)
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
