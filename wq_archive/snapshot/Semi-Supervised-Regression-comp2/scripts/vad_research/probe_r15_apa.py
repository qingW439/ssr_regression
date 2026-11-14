#!/usr/bin/env python3
"""Exploratory probe for Affect-Preserving Augmentation (APA).

Idea: use the unlabeled-corpus-adapted MLM (roberta-base-dapt encoder + roberta-base
LM head) to rewrite only non-affect, non-negation content words of the 400 labeled
fold-train sentences, leaving every NRC-VAD affect word and negation untouched.
The rewritten sentence keeps the original VAD label by construction.

This probe does NOT train anything.  It measures coverage, generation diversity,
lexicon-level affect preservation, and frozen-base prediction stability, so that a
formal pre-registration can be written (or the candidate dropped) before any GPU
optimizer step.  The 100 holdout labels are never loaded.
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoTokenizer, RobertaForMaskedLM

REPO = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2")
sys.path.insert(0, str(REPO))
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa
    RobertaVADRegressor, set_seed,
)

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed/lb500_s0")
NRC = Path("/root/autodl-tmp/rankup_project/data/nrc_vad")
RAW = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base")
DAPT = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-dapt")
SIMCSE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
BASE = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth")
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json")
OUT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/r15_screen")

NEGATIONS = {"not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "cannot", "can't", "don't", "doesn't", "didn't", "isn't", "wasn't", "aren't", "weren't", "won't", "wouldn't", "shouldn't", "couldn't", "hardly", "barely", "without"}


def load_nrc():
    words = {}
    for dim, fn in (("V", "NRC-VAD_valence_English.tsv"), ("A", "NRC-VAD_arousal_English.tsv"),
                    ("D", "NRC-VAD_dominance_English.tsv")):
        d = pd.read_csv(NRC / fn, sep="\t", header=None, names=["term", "score"])
        for w, s in zip(d["term"], d["score"]):
            words.setdefault(str(w).lower(), {})[dim] = float(s)
    return words


def load_mlm():
    mlm = RobertaForMaskedLM.from_pretrained(str(RAW), local_files_only=True).to("cuda")
    from safetensors.torch import load_file
    st = load_file(str(DAPT / "model.safetensors"))
    missing, unexpected = mlm.roberta.load_state_dict(st, strict=False)
    # re-tie decoder to the (new) encoder word embeddings
    mlm.lm_head.decoder.weight = mlm.roberta.embeddings.word_embeddings.weight
    return mlm, len(missing), len(unexpected)


def word_spans(text):
    """Simple whitespace/punctuation word spans with character offsets."""
    spans = []
    for m in re.finditer(r"[A-Za-z][A-Za-z'\-]*", text):
        spans.append((m.start(), m.end(), m.group(0)))
    return spans


def maskable_words(text, nrc, max_masks=2):
    spans = word_spans(text)
    out = []
    for a, b, w in spans:
        lw = w.lower()
        if lw in nrc or lw in NEGATIONS or lw in ENGLISH_STOP_WORDS or len(lw) < 3:
            continue
        # single RoBERTa token only, so a sampled word can replace it cleanly
        ids = TOK(w, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            continue
        out.append((a, b, w, ids[0]))
    return out


@torch.inference_mode()
def generate_one(text, mlm, nrc, rng, max_masks=2, topk=10, temperature=1.0):
    cands = maskable_words(text, nrc, max_masks=max_masks)
    if not cands:
        return None, []
    if len(cands) > max_masks:
        idx = rng.choice(len(cands), size=max_masks, replace=False)
        cands = [cands[i] for i in sorted(idx)]
    # build a token sequence with <mask> replacing each chosen word
    # use offsets to rebuild the string, then tokenize once
    pieces = []; last = 0; chosen = []
    for a, b, w, tid in cands:
        pieces.append(text[last:a]); pieces.append(TOK.mask_token); last = b
        chosen.append((a, b, w, tid))
    pieces.append(text[last:])
    masked_text = "".join(pieces)
    enc = TOK(masked_text, return_tensors="pt", truncation=True, max_length=128).to("cuda")
    logits = mlm(**enc).logits[0]
    # locate mask positions (one token each)
    pos = (enc["input_ids"][0] == TOK.mask_token_id).nonzero(as_tuple=False).flatten().tolist()
    if len(pos) != len(chosen):
        return None, []
    repls = []
    for p in pos:
        lg = logits[p] / temperature
        top = torch.topk(lg, topk).indices
        # avoid special tokens
        top = [int(t) for t in top if int(t) > 3]
        repls.append(int(rng.choice(top)))
    # rebuild by replacing each masked word span with decoded replacement
    out = []; last = 0
    for (a, b, w, tid), rid in zip(chosen, repls):
        rep = TOK.decode([rid]).strip()
        out.append(text[last:a]); out.append(rep); last = b
    out.append(text[last:])
    return "".join(out), chosen


@torch.inference_mode()
def embed(enc, texts, bs=64):
    out = []
    for k in range(0, len(texts), bs):
        b = TOK(texts[k:k+bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
        st = enc(**b, return_dict=True).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
        v = (st * m).sum(1) / m.sum(1).clamp_min(1)
        out.append(F.normalize(v, dim=-1).float().cpu())
    return torch.cat(out).numpy()


def main():
    global TOK
    set_seed(20261106)
    OUT.mkdir(parents=True, exist_ok=True)
    TOK = AutoTokenizer.from_pretrained(str(RAW), local_files_only=True, use_fast=True)
    nrc = load_nrc()
    lb = pd.read_parquet(DATA / "train_lb.parquet")
    man = json.loads(MANIFEST.read_text()); hold = set(man["fold_ids"]["0"])
    tr = lb[~lb.id.isin(hold)].reset_index(drop=True)
    print("[data] train", len(tr), flush=True)
    mlm, miss, unexp = load_mlm()
    mlm.eval()
    print("[mlm] dapt loaded missing", miss, "unexpected", unexp, flush=True)

    # coverage over all 400
    rng = np.random.default_rng(20261106)
    cov = 0; n_cand = []
    for t in tr.text:
        c = maskable_words(t, nrc, max_masks=2)
        if c: cov += 1
        n_cand.append(len(c))
    print(f"[coverage] {cov/len(tr):.4f} mean_candidates={np.mean(n_cand):.3f}", flush=True)

    # generate 1 paraphrase for 120 sentences
    n_gen = 120
    pairs = []
    for i in range(n_gen):
        t = tr.text.iloc[i]
        g, chosen = generate_one(t, mlm, nrc, rng)
        if g is not None and g != t:
            pairs.append((t, g, [c[2] for c in chosen]))
    print("[generated]", len(pairs), "of", n_gen, flush=True)
    for t, g, ch in pairs[:8]:
        print("ORIG:", t, "\nGEN :", g, "\nMASK:", ch, "\n", flush=True)

    # diagnostics
    orig = [p[0] for p in pairs]; gen = [p[1] for p in pairs]
    sim = RobertaVADRegressor(str(SIMCSE), dropout=0.1, offline=True).to("cuda").encoder
    Eo = embed(sim, orig); Eg = embed(sim, gen)
    cos = (Eo * Eg).sum(-1)
    print(f"[diversity] cosine mean={cos.mean():.4f} min={cos.min():.4f} max={cos.max():.4f}", flush=True)

    base = RobertaVADRegressor(str(SIMCSE), dropout=0.1, offline=True)
    pk = torch.load(BASE, map_location="cpu", weights_only=False)
    base.load_state_dict(pk["model"], strict=True); base = base.to("cuda")
    def pred(texts):
        out = []
        for k in range(0, len(texts), 64):
            b = TOK(texts[k:k+64], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
            out.append(base(**b).float().cpu())
        return torch.cat(out).numpy()
    po = pred(orig); pg = pred(gen)
    d = np.abs(po - pg)
    print(f"[stability] macro MAE={d.mean():.5f} per-dim={d.mean(0).tolist()}", flush=True)
    cors = [float(np.corrcoef(po[:, j], pg[:, j])[0, 1]) for j in range(3)]
    print(f"[stability] pearson={cors}", flush=True)
    # fluency: MLM loss on original vs generated under DAPT
    def mlm_loss(texts):
        tot = 0.0; n = 0
        for k in range(0, len(texts), 16):
            b = TOK(texts[k:k+16], padding=True, truncation=True, max_length=128, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = mlm(**b, labels=b["input_ids"])
            tot += float(out.loss) * len(texts[k:k+16]); n += len(texts[k:k+16])
        return tot / max(n, 1)
    lo = mlm_loss(orig); lg = mlm_loss(gen)
    print(f"[fluency] loss orig={lo:.4f} gen={lg:.4f}", flush=True)

    payload = dict(n_train=400, n_generated=len(pairs), coverage=cov/len(tr),
                   mean_candidates=float(np.mean(n_cand)),
                   diversity=dict(cos_mean=float(cos.mean()), cos_min=float(cos.min()), cos_max=float(cos.max())),
                   stability=dict(macro_mae=float(d.mean()), per_dim_mae=d.mean(0).tolist(), pearson=cors),
                   fluency=dict(orig_loss=lo, gen_loss=lg),
                   examples=[dict(orig=o, gen=g, masked=m) for o, g, m in pairs[:12]],
                   note="exploratory probe; no optimizer step; holdout labels not loaded")
    (OUT / "probe_apa.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print("WROTE", OUT / "probe_apa.json", flush=True)


if __name__ == "__main__":
    main()
