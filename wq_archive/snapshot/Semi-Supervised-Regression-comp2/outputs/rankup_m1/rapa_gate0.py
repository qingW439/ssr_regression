#!/usr/bin/env python3
"""RAPA Gate 0: retrieval-based affect-preserving augmentation.

For each of the 400 fold-0 fit sentences, retrieve real unlabeled sentences from
the 7,562-sentence pool by frozen UVR cosine similarity, then keep only sentences
whose NRC-VAD sentence profile is within 0.05 of the source sentence on all three
dimensions.  Up to 2 accepted real sentences are used per source; they inherit the
source label (no model pseudo-label is used).

No fold-0 holdout text or label is read.  No DEV/TEST.  The negative-control arm
uses random length-matched unlabeled sentences with the same inherited labels.
"""
from __future__ import annotations
import json, re, hashlib, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path("/root/autodl-tmp/rankup_project")
COMP2 = ROOT / "Semi-Supervised-Regression-comp2"
FEAT = COMP2 / "outputs/rankup_m1/mrr_fold0/features"
DATA = ROOT / "data/emobank_processed"
NRC = ROOT / "data/nrc_vad"
MANIFEST = ROOT / "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json"
DIMS = ["V", "A", "D"]
NEG = {"not","no","never","none","nobody","nothing","neither","nor","cannot","can't","don't",
       "doesn't","didn't","isn't","wasn't","aren't","weren't","won't","wouldn't","shouldn't",
       "couldn't","hardly","barely","without"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_nrc():
    words = {}
    for dim, fn in (("V", "NRC-VAD_valence_English.tsv"),
                    ("A", "NRC-VAD_arousal_English.tsv"),
                    ("D", "NRC-VAD_dominance_English.tsv")):
        d = pd.read_csv(NRC / fn, sep="\t", header=None, names=["term", "score"])
        for w, s in zip(d["term"], d["score"]):
            words.setdefault(str(w).lower(), {})[dim] = float(s)
    return words


def word_spans(text):
    return [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[A-Za-z][A-Za-z'\-]*", text)]


def lex_profile(text, nrc):
    vals = {d: [] for d in DIMS}
    for _, _, w in word_spans(text):
        lw = w.lower()
        if lw in nrc:
            for d in DIMS:
                if d in nrc[lw]:
                    vals[d].append(nrc[lw][d])
    return {d: (float(np.mean(vals[d])) if vals[d] else 0.5) for d in DIMS}


def log(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-neighbors", type=int, default=100)
    ap.add_argument("--max-accepted", type=int, default=2)
    ap.add_argument("--profile-tol", type=float, default=0.05)
    ap.add_argument("--cos-min", type=float, default=0.30)
    ap.add_argument("--cos-max", type=float, default=0.98)
    ap.add_argument("--seed", type=int, default=20261111)
    a = ap.parse_args()
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    lb = pd.read_parquet(DATA / "lb500_s0/train_lb.parquet")
    man = json.loads(MANIFEST.read_text())
    hold = set(man["fold_ids"]["0"])
    tr = lb[~lb.id.isin(hold)].reset_index(drop=True)
    if len(tr) != 400 or len(hold) != 100:
        raise ValueError("bad fold0 split")
    ulb = pd.read_parquet(DATA / "lb500_s0/train_ulb.parquet")
    if len(ulb) != 7562:
        raise ValueError("bad unlabeled size")
    if set(tr.id) & set(ulb.id):
        raise ValueError("labeled/unlabeled id overlap")
    assert not (set(hold) & set(ulb.id)), "fold0 holdout text leaked into unlabeled pool"

    lb_ids = json.load(open(FEAT / "lb_ids.json"))
    ulb_ids = json.load(open(FEAT / "ulb_ids.json"))
    lb2i = {x: i for i, x in enumerate(lb_ids)}
    ulb2i = {x: i for i, x in enumerate(ulb_ids)}
    assert set(ulb.id) == set(ulb_ids), "unlabeled id order mismatch"
    uvr_lb = np.load(FEAT / "uvr_lb.npy").astype(np.float32)
    uvr_ulb = np.load(FEAT / "uvr_ulb.npy").astype(np.float32)
    uvr_lb /= (np.linalg.norm(uvr_lb, axis=1, keepdims=True) + 1e-9)
    uvr_ulb /= (np.linalg.norm(uvr_ulb, axis=1, keepdims=True) + 1e-9)
    X = uvr_lb[[lb2i[x] for x in tr.id]].astype(np.float32)
    U = uvr_ulb[[ulb2i[x] for x in ulb.id]].astype(np.float32)
    sim = X @ U.T

    nrc = load_nrc()
    texts = ulb.text.tolist()
    ulb_id = ulb.id.tolist()
    profiles = [lex_profile(t, nrc) for t in texts]
    lengths = np.array([len(t.split()) for t in texts])
    # length deciles for the random control
    edges = np.quantile(lengths, np.linspace(0, 1, 11))
    buckets = np.clip(np.searchsorted(edges[1:-1], lengths, side="right"), 0, 9)

    accepted = []
    coverage = 0
    for i, row in tr.iterrows():
        src = row.text
        p0 = lex_profile(src, nrc)
        order = np.argsort(-sim[i])[: a.max_neighbors]
        got = []
        for j in order:
            c = float(sim[i, j])
            if c < a.cos_min or c > a.cos_max:
                continue
            if texts[j].strip().lower() == src.strip().lower():
                continue
            p = profiles[j]
            dmax = max(abs(p[d] - p0[d]) for d in DIMS)
            if dmax <= a.profile_tol:
                got.append((j, c, dmax))
        # choose the most affect-preserving retrieved sentences (smallest profile
        # deviation); cosine breaks ties.  This is the natural operationalisation
        # of "affect-preserving retrieval" and is fixed before the pilot.
        got.sort(key=lambda x: (x[2], -x[1]))
        got = got[: a.max_accepted]
        if got:
            coverage += 1
            for j, c, dmax in got:
                accepted.append(dict(source_id=row.id, source_text=src,
                                     retrieved_id=ulb_id[j], paraphrase=texts[j],
                                     cosine=c, dmax=float(dmax),
                                     profile_source=p0, profile_retrieved=profiles[j],
                                     source_V=float(row.V), source_A=float(row.A),
                                     source_D=float(row.D),
                                     source_V_norm=float(row.V_norm), source_A_norm=float(row.A_norm),
                                     source_D_norm=float(row.D_norm), arm="rapa"))
    log(f"[rapa] accepted={len(accepted)} coverage={coverage/len(tr):.4f}")
    # random negative control: same source, length-matched random unlabeled text, no profile filter
    random_rows = []
    used = {r["retrieved_id"] for r in accepted}
    pool_by_bucket = {b: [j for j in range(len(texts)) if buckets[j] == b and ulb_id[j] not in used]
                      for b in range(10)}
    for r in accepted:
        src = r["source_text"]
        b = int(np.clip(np.searchsorted(edges[1:-1], len(src.split()), side="right"), 0, 9))
        pool = pool_by_bucket[b]
        j = int(pool[rng.integers(0, len(pool))]) if pool else int(rng.integers(0, len(texts)))
        p0 = r["profile_source"]
        p = profiles[j]
        dmax = max(abs(p[d] - p0[d]) for d in DIMS)
        random_rows.append(dict(source_id=r["source_id"], source_text=src,
                                retrieved_id=ulb_id[j], paraphrase=texts[j],
                                cosine=float(sim[i, j]) if False else float("nan"),
                                dmax=float(dmax), profile_source=p0, profile_retrieved=p,
                                source_V=r["source_V"], source_A=r["source_A"],
                                source_D=r["source_D"], arm="rand"))
    log(f"[rand] n={len(random_rows)}")
    # write jsonl for training script
    with open(out / "rapa_aug.jsonl", "w", encoding="utf-8") as f:
        for r in accepted + random_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # stats
    dmaxs = np.array([r["dmax"] for r in accepted])
    cosines = np.array([r["cosine"] for r in accepted])
    covered = [sum(1 for r in accepted if r["source_id"] == x) for x in tr.id]
    stats = dict(
        n_train=400, n_unlabeled=len(texts), n_accepted=len(accepted),
        coverage=coverage / len(tr),
        mean_accepted_per_covered=float(np.mean([c for c in covered if c > 0])) if coverage else 0.0,
        dmax_mean=float(dmaxs.mean()) if len(dmaxs) else None,
        dmax_max=float(dmaxs.max()) if len(dmaxs) else None,
        cosine_mean=float(cosines.mean()) if len(cosines) else None,
        cosine_min=float(cosines.min()) if len(cosines) else None,
        cosine_max=float(cosines.max()) if len(cosines) else None,
        source_len_words_mean=float(np.mean([len(r["source_text"].split()) for r in accepted])) if accepted else None,
        retrieved_len_words_mean=float(np.mean([len(r["paraphrase"].split()) for r in accepted])) if accepted else None,
        random_dmax_mean=float(np.mean([r["dmax"] for r in random_rows])) if random_rows else None,
        n_random=len(random_rows),
    )
    gate = bool(stats["coverage"] >= 0.60 and stats["mean_accepted_per_covered"] >= 1.0
                and stats["dmax_mean"] <= 0.03)
    result = dict(
        decision="PASS" if gate else "NO-GO",
        checks={"G0_1_coverage": bool(stats["coverage"] >= 0.60 and stats["mean_accepted_per_covered"] >= 1.0),
                "G0_2_profile_preservation": bool(stats["dmax_mean"] <= 0.03)},
        stats=stats,
        thresholds=dict(coverage_min=0.60, mean_accepted_min=1.0, dmax_mean_max=0.03,
                        profile_tol=a.profile_tol, cos_range=[a.cos_min, a.cos_max],
                        max_neighbors=a.max_neighbors, max_accepted=a.max_accepted),
        label_isolation=dict(holdout_text_used=False, holdout_labels_used=False,
                             dev_read=False, test_read=False,
                             unlabeled_labels_used=False),
        hashes=dict(script=sha256_file(Path(__file__)),
                    train_lb=sha256_file(DATA / "lb500_s0/train_lb.parquet"),
                    train_ulb=sha256_file(DATA / "lb500_s0/train_ulb.parquet"),
                    uvr_lb=sha256_file(FEAT / "uvr_lb.npy"),
                    uvr_ulb=sha256_file(FEAT / "uvr_ulb.npy")),
        examples=accepted[:20],
    )
    (out / "gate0.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (out / "run_config.json").write_text(json.dumps(dict(vars(a), out_dir=str(out)), indent=2, default=str) + "\n")
    log(json.dumps({k: v for k, v in stats.items()}, indent=2))
    log("GATE", result["decision"])


if __name__ == "__main__":
    main()
