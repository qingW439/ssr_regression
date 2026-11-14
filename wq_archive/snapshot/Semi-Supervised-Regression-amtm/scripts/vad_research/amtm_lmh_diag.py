#!/usr/bin/env python3
"""Read-only correctness check for the AMTM Gate 0 LM-head evaluation.

Compares masked-token top-k for three encoders with the same roberta-base LM head:
  raw roberta-base (should be high)
  simcse encoder
  base.pth (1600-step supervised UVR base)
No optimizer, no labels used beyond a sanity print, no DEV/TEST.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

ROOT = Path('/root/autodl-tmp/rankup_project')
REPO = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-amtm'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK / 'scripts/vad_research'))
from amtm_gate0 import build_corpus, build_single_token_vocab, load_nrc  # noqa: E402

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def topk_for(encoder, lm_head, tok, texts, positions, labels):
    enc = tok(texts, add_special_tokens=True, truncation=True, max_length=128,
              padding=True, return_tensors='pt')
    input_ids = enc['input_ids'].to(DEV)
    attn = enc['attention_mask'].to(DEV)
    lab = torch.full_like(input_ids, -100)
    for j, (ps, ls) in enumerate(zip(positions, labels)):
        for p, orig in zip(ps, ls):
            if p < input_ids.size(1):
                input_ids[j, p] = tok.mask_token_id
                lab[j, p] = orig
    with torch.inference_mode():
        h = encoder(input_ids=input_ids, attention_mask=attn,
                    return_dict=True).last_hidden_state
        m = lab.ne(-100)
        logits = lm_head(h[m])
        gold = lab[m]
        t5 = logits.topk(5, dim=-1).indices
        t1 = int((t5[:, 0] == gold).sum())
        top5 = int((t5 == gold.unsqueeze(-1)).any(dim=-1).sum())
        loss = float(torch.nn.functional.cross_entropy(logits, gold))
        return {'n': int(gold.numel()), 'top1': t1, 'top5': top5,
                'loss': loss,
                'sample_gold': [int(x) for x in gold[:10].tolist()],
                'sample_top5': [[int(y) for y in row] for row in t5[:10].tolist()]}


def main():
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'pretrained/roberta-base'),
                                        local_files_only=True, use_fast=True)
    nrc = load_nrc()
    single, form2base = build_single_token_vocab(tok, nrc)
    id2words = {}
    for form, i in single.items():
        id2words.setdefault(i, []).append(form)
    corpus_ids, corpus_texts = build_corpus(ROOT / 'data/emobank_processed')
    text_by_id = dict(zip(corpus_ids, corpus_texts))
    texts, positions, labels = [], [], []
    for sid in corpus_ids:
        ids = tok(text_by_id[sid], add_special_tokens=True, truncation=True,
                  max_length=128)['input_ids']
        cand = []
        for p, tid in enumerate(ids):
            if tid in (0, 1, 2):
                continue
            for form in id2words.get(tid, []):
                w = form2base[form]
                s = nrc.loc[w]
                a = max(abs(float(s[d]) - 0.5) for d in ('V', 'A', 'D'))
                cand.append((a, p))
                break
        cand.sort(reverse=True)
        chosen = cand[:4]
        if chosen:
            texts.append(text_by_id[sid])
            positions.append([p for _, p in chosen])
            labels.append([int(ids[p]) for _, p in chosen])
        if len(texts) >= 32:
            break
    print('sentences', len(texts), 'masks', sum(len(x) for x in labels), flush=True)

    # raw roberta-base
    mlm = AutoModelForMaskedLM.from_pretrained(str(ROOT / 'pretrained/roberta-base'),
                                               local_files_only=True).to(DEV)
    mlm.eval()
    r_raw = topk_for(mlm.roberta, mlm.lm_head, tok, texts, positions, labels)
    print('raw roberta-base:', json.dumps(r_raw), flush=True)
    del mlm

    # simcse encoder + raw LM head
    mlm = AutoModelForMaskedLM.from_pretrained(str(ROOT / 'pretrained/roberta-base'),
                                               local_files_only=True)
    lm_head = mlm.lm_head.to(DEV)
    del mlm
    sim = AutoModel.from_pretrained(str(ROOT / 'pretrained/roberta-base-simcse'),
                                    local_files_only=True).to(DEV)
    sim.eval()
    lm_head.decoder.weight = sim.embeddings.word_embeddings.weight
    r_sim = topk_for(sim, lm_head, tok, texts, positions, labels)
    print('simcse + raw LM head:', json.dumps(r_sim), flush=True)
    del sim

    # base.pth encoder + raw LM head
    from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor
    model = RobertaVADRegressor(str(ROOT / 'pretrained/roberta-base-simcse'),
                                dropout=0.1, offline=True).to(DEV)
    ck = torch.load(REPO / 'outputs/simcse_e0/seed0_fold0/base.pth',
                    map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'], strict=True)
    model.eval()
    lm_head.decoder.weight = model.encoder.embeddings.word_embeddings.weight
    r_base = topk_for(model.encoder, lm_head, tok, texts, positions, labels)
    print('base.pth + raw LM head:', json.dumps(r_base), flush=True)

    out = {
        'n_sentences': len(texts),
        'n_masks': sum(len(x) for x in labels),
        'raw_roberta': r_raw,
        'simcse': r_sim,
        'base_pth': r_base,
        'note': 'read-only diagnostic; no optimizer step, no labels used for fitting',
    }
    (WORK / 'outputs/amtm/gate0/lmh_diag.json').write_text(json.dumps(out, indent=2) + '\n')
    print('DONE')


if __name__ == '__main__':
    main()
