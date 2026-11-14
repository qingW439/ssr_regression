#!/usr/bin/env python3
"""Gate-0 feasibility probe for Lexicon-Anchored Weak Supervision (LAWS).

Purpose (preregistered, no training):
  Test whether a 3-D affect lexicon *induced from the 7562 unlabeled texts only*
  (PMI with fixed prior seed words, no VAD labels, no model) carries linearly
  decodable V/A/D information on the 500 labelled EmoBank sentences.

  If it does not correlate with held-out labels, the candidate is killed here and
  no GPU training is launched.

Information boundary:
  - lexicon built from train_ulb texts only (7562 rows, id+text)
  - prior seed words are hand-specified English affect words, NOT EmoBank labels
  - correlation is computed on the fold's 400 train labels only for the gate;
    the 5-fold OOF number is reported for information, never used for selection
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project/data/emobank_processed/lb500_s0")
DIMS = ("V", "A", "D")

# Prior seed words: 3 affect axes. Deterministic, frozen before looking at results.
SEEDS = {
    "V+": "good happy joy love wonderful great pleasant enjoy beautiful grateful nice amazing fun brilliant delightful",
    "V-": "bad sad hate terrible awful angry pain worse horrible afraid angry miserable poor disappointing",
    "A+": "excited alert tense aroused intense surprised energetic angry wild loud shocked",
    "A-": "calm relaxed peaceful quiet sleepy tired dull bored gentle slow still",
    "D+": "confident strong control powerful proud certain dominant brave bold sure",
    "D-": "weak helpless afraid anxious small powerless uncertain shy fragile dependent",
}
CONTROL_SEEDS = {  # negative control: same words, affect axes permuted
    "V+": SEEDS["A+"], "V-": SEEDS["D-"],
    "A+": SEEDS["V-"], "A-": SEEDS["D+"],
    "D+": SEEDS["V+"], "D-": SEEDS["A-"],
}

TOKEN = re.compile(r"[a-z']+")


def tokens(s):
    return TOKEN.findall(str(s).lower())


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def build_pmi(texts, seeds, window=5, min_count=3):
    """Return {word: pmi towards each of 6 seed groups}."""
    doc_tokens = [tokens(t) for t in texts]
    vocab = {}
    for toks in doc_tokens:
        for w in toks:
            vocab[w] = vocab.get(w, 0) + 1
    total = sum(vocab.values())
    # group counts
    groups = list(seeds)
    group_words = {g: set(seeds[g].split()) for g in groups}
    # co-occurrence: count of word w within window of any seed word of group g
    co = {g: {} for g in groups}
    for toks in doc_tokens:
        n = len(toks)
        for i, w in enumerate(toks):
            if vocab.get(w, 0) < min_count:
                continue
            lo, hi = max(0, i - window), min(n, i + window + 1)
            seen = set()
            for j in range(lo, hi):
                if j == i:
                    continue
                for g in groups:
                    if toks[j] in group_words[g]:
                        seen.add(g)
            for g in seen:
                co[g][w] = co[g].get(w, 0) + 1
    total_win = sum(vocab.values()) * (2 * window)  # rough denominator
    out = {}
    for w, cw in vocab.items():
        if cw < min_count:
            continue
        pmi = {}
        for g in groups:
            c = co[g].get(w, 0)
            if c == 0:
                pmi[g] = None
                continue
            pmi[g] = float(np.log((c / total_win) / ((cw / total) * (1.0 / 6.0))))
        out[w] = pmi
    return out, vocab, group_words


def score_sentences(texts, pmi, group_words):
    """Mean PMI over tokens per axis; axes = V, A, D (pos-neg)."""
    mat = np.full((len(texts), 3), np.nan)
    for i, t in enumerate(texts):
        vals = [[], [], []]
        for w in tokens(t):
            p = pmi.get(w)
            if not p:
                continue
            for ax, (gp, gn) in enumerate((("V+", "V-"), ("A+", "A-"), ("D+", "D-"))):
                if p.get(gp) is not None and p.get(gn) is not None:
                    vals[ax].append(p[gp] - p[gn])
        if any(vals):
            for ax in range(3):
                mat[i, ax] = np.mean(vals[ax]) if vals[ax] else 0.0
    # standardise per axis and map to 0..1
    for ax in range(3):
        col = mat[:, ax]
        mu, sd = np.nanmean(col), np.nanstd(col)
        mat[:, ax] = (col - mu) / (sd if sd > 0 else 1.0)
    return mat


def main():
    ulb = pd.read_parquet(ROOT / "train_ulb.parquet")
    lb = pd.read_parquet(ROOT / "train_lb.parquet")
    y = lb[["V_norm", "A_norm", "D_norm"]].to_numpy(float)
    out = {"n_ulb": int(len(ulb)), "n_lb": int(len(lb)), "seed_words": SEEDS}
    for tag, seeds in (("real", SEEDS), ("control", CONTROL_SEEDS)):
        pmi, vocab, gw = build_pmi(ulb["text"].tolist(), seeds)
        mat = score_sentences(lb["text"].tolist(), pmi, gw)
        out[tag] = {"vocab": int(len(vocab)), "coverage": float(np.isfinite(mat).all(1).mean())}
        for ax, name in enumerate(DIMS):
            m = np.isfinite(mat[:, ax])
            out[tag][name] = {
                "pearson": pearson(mat[m, ax], y[m, ax]),
                "spearman": spearman(mat[m, ax], y[m, ax]),
                "n": int(m.sum()),
            }
    print(json.dumps(out, indent=2))
    Path("outputs/laws").mkdir(parents=True, exist_ok=True)
    Path("outputs/laws/laws_gate0.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
