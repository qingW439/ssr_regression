#!/usr/bin/env python3
"""Exploratory Gate-0 probe for a joint Affect-Masked SimCSE (AMS) objective.
No optimizer step, no labels, no DEV/TEST.  Measures mask coverage, masked-token
learnability, and the SimCSE-vs-affect-MLM encoder gradient ratio/conflict on the
6657 unlabeled sentences.  This decides whether a formal prereg is worthwhile.
"""
from __future__ import annotations
import json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoTokenizer, RobertaForMaskedLM

REPO = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2")
sys.path.insert(0, str(REPO))
from scripts.vad_research.train_roberta_vad_supervised import set_seed  # noqa

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
NRC = Path("/root/autodl-tmp/rankup_project/data/nrc_vad")
SIMCSE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
RAW = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base")
OUT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/r15_screen")


def load_nrc():
    words = {}
    for dim, fn in (("V", "NRC-VAD_valence_English.tsv"), ("A", "NRC-VAD_arousal_English.tsv"),
                    ("D", "NRC-VAD_dominance_English.tsv")):
        d = pd.read_csv(NRC / fn, sep="\t", header=None, names=["term", "score"])
        for w, s in zip(d["term"], d["score"]):
            words.setdefault(str(w).lower(), {})[dim] = float(s)
    return words


def build_corpus():
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(DATA / f"lb500_s{s}" / "train_ulb.parquet")
        sets.append(set(u["id"].tolist()))
        for i, t in zip(u["id"], u["text"]):
            texts[i] = t
    ids = sorted(set.intersection(*sets))
    return ids, [texts[i] for i in ids]


def main():
    set_seed(20261106)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    ids, texts = build_corpus()
    print("[corpus]", len(ids), flush=True)
    tok = AutoTokenizer.from_pretrained(str(RAW), local_files_only=True, use_fast=True)
    nrc = load_nrc()

    # select content affect words that are one RoBERTa token, alphabetic, non-stopword
    cand = {}
    for w, sc in nrc.items():
        if not re.fullmatch(r"[a-z][a-z'-]{1,}", w):
            continue
        if w in ENGLISH_STOP_WORDS or len(w) < 3:
            continue
        mx = max(abs(sc.get(d, 0.5) - 0.5) for d in "VAD")
        if mx < 0.20:
            continue
        ids_w = tok(w, add_special_tokens=False)["input_ids"]
        if len(ids_w) != 1:
            continue
        cand[w] = dict(score=mx, tok_id=ids_w[0], V=sc.get("V"), A=sc.get("A"), D=sc.get("D"))
    print("[vocab] content affect single-token words:", len(cand), flush=True)
    print("[vocab] examples:", list(cand.items())[:8], flush=True)

    tok2word = {v["tok_id"]: w for w, v in cand.items()}

    def select_masks(text, max_masks=4, rng=None):
        enc = tok(text, add_special_tokens=False, truncation=True, max_length=126)
        pos = [k for k, t in enumerate(enc["input_ids"]) if t in tok2word]
        if not pos:
            return [], []
        if rng is not None:
            rng.shuffle(pos)
        pos = pos[:max_masks]
        return pos, [enc["input_ids"][k] for k in pos]

    rng = np.random.default_rng(20261106)
    n_cov = 0; n_masks = 0; word_counts = Counter(); sent_masks = []
    for t in texts:
        pos, labs = select_masks(t, rng=None)
        if pos:
            n_cov += 1; n_masks += len(pos); sent_masks.append(len(pos))
            for p in pos:
                enc = tok(t, add_special_tokens=False, truncation=True, max_length=126)
                word_counts[tok2word[enc["input_ids"][p]]] += 1
    cov = n_cov / len(texts)
    print(f"[coverage] sent>={1}: {cov:.4f} masks={n_masks} mean_per_cov={np.mean(sent_masks):.3f}", flush=True)
    print("[top words]", word_counts.most_common(15), flush=True)

    # build one batch of 64 with masks
    batch_texts = texts[:64]
    enc = tok(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    input_ids = enc["input_ids"].clone(); attn = enc["attention_mask"]
    labels = torch.full_like(input_ids, -100)
    for i, t in enumerate(batch_texts):
        pos, labs = select_masks(t, rng=np.random.default_rng(1000 + i))
        for p, lab in zip(pos, labs):
            # account for special tokens: offset by 1 (CLS)
            j = p + 1
            if j < input_ids.shape[1] and attn[i, j]:
                labels[i, j] = lab
                input_ids[i, j] = tok.mask_token_id
    input_ids = input_ids.to(dev); attn = attn.to(dev); labels = labels.to(dev)
    print("[batch] masked tokens", int((labels != -100).sum()), flush=True)

    # model: roberta-base MLM head + SimCSE encoder weights
    mlm = RobertaForMaskedLM.from_pretrained(str(RAW), local_files_only=True).to(dev)
    sim_state = torch.load(SIMCSE / "pytorch_model.bin", map_location="cpu", weights_only=False) if (SIMCSE / "pytorch_model.bin").is_file() else None
    if sim_state is None:
        from safetensors.torch import load_file
        sim_state = load_file(str(SIMCSE / "model.safetensors"))
    missing, unexpected = mlm.roberta.load_state_dict(sim_state, strict=False)
    print("[load] simcse->roberta missing", len(missing), "unexpected", len(unexpected), flush=True)
    mlm.train()

    def enc_grad():
        return torch.cat([p.grad.detach().reshape(-1) for p in mlm.roberta.parameters()
                          if p.grad is not None])

    # MLM gradient
    mlm.zero_grad(set_to_none=True)
    out = mlm(input_ids=input_ids, attention_mask=attn, labels=labels)
    l_mlm = out.loss
    l_mlm.backward()
    g_mlm = enc_grad().clone(); n_mlm = float(g_mlm.norm())

    # SimCSE gradient on the same batch (unmasked original text)
    mlm.zero_grad(set_to_none=True)
    b = tok(batch_texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    b = {k: v.to(dev) for k, v in b.items()}

    def pooled(inputs):
        st = mlm.roberta(**inputs, return_dict=True).last_hidden_state
        m = inputs["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
        return (st * m).sum(1) / m.sum(1).clamp_min(1)

    z1 = F.normalize(pooled(b), dim=-1); z2 = F.normalize(pooled(b), dim=-1)
    logits = z1 @ z2.t() / 0.05
    lab = torch.arange(len(z1), device=dev)
    l_sim = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))
    l_sim.backward()
    g_sim = enc_grad().clone(); n_sim = float(g_sim.norm())
    ratio = n_mlm / max(n_sim, 1e-12)
    cos = float(F.cosine_similarity(g_mlm.unsqueeze(0), g_sim.unsqueeze(0)).item())
    print(f"[grad] n_sim={n_sim:.6f} n_mlm={n_mlm:.6f} ratio={ratio:.6f} cos={cos:.4f} "
          f"l_sim={float(l_sim):.6e} l_mlm={float(l_mlm):.6f}", flush=True)

    # masked-token top-5 on 200 covered sentences (SimCSE encoder + roberta MLM head)
    mlm.eval(); top1 = top5 = n = 0
    with torch.no_grad():
        for start in range(0, 200, 32):
            bt = texts[start:start+32]
            encb = tok(bt, padding=True, truncation=True, max_length=128, return_tensors="pt")
            ii = encb["input_ids"].clone(); aa = encb["attention_mask"]
            ll = torch.full_like(ii, -100)
            for i, t in enumerate(bt):
                pos, labs = select_masks(t, rng=np.random.default_rng(5000 + start + i))
                for p, la in zip(pos, labs):
                    j = p + 1
                    if j < ii.shape[1] and aa[i, j]:
                        ll[i, j] = la; ii[i, j] = tok.mask_token_id
            ii = ii.to(dev); aa = aa.to(dev); ll = ll.to(dev)
            logits = mlm(input_ids=ii, attention_mask=aa).logits
            mask = ll != -100
            if mask.sum() == 0: continue
            tgt = ll[mask]; pred = logits[mask]
            top1 += int((pred.argmax(-1) == tgt).sum())
            top5 += int((pred.topk(5, dim=-1).indices == tgt.unsqueeze(-1)).any(-1).sum())
            n += int(mask.sum())
    print(f"[learnability] n={n} top1={top1/max(n,1):.4f} top5={top5/max(n,1):.4f}", flush=True)

    payload = dict(
        corpus_n=len(ids), vocab_size=len(cand), coverage=cov,
        mean_masks_per_covered=float(np.mean(sent_masks)), n_masks=n_masks,
        top_words=word_counts.most_common(20),
        grad=dict(n_sim=n_sim, n_mlm=n_mlm, ratio=ratio, cos=cos,
                  l_sim=float(l_sim), l_mlm=float(l_mlm)),
        learnability=dict(n=n, top1=top1/max(n,1), top5=top5/max(n,1)),
        gate=dict(coverage_ok=bool(cov >= 0.60), ratio_ok=bool(0.01 <= ratio <= 10.0),
                  cos_ok=bool(cos >= -0.30), top5_ok=bool(0.05 <= top5/max(n,1) <= 0.95)),
        note="exploratory gate probe; no optimizer step, no labels, no DEV/TEST",
    )
    (OUT / "probe_ams.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("WROTE", OUT / "probe_ams.json", flush=True)


if __name__ == "__main__":
    main()
