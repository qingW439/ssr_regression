#!/usr/bin/env python3
"""APA Gate 0: generate affect-preserving paraphrases on the 400 fold-train
sentences and audit coverage / lexicon preservation / stability / diversity /
fluency before any optimizer step.

Reads only:
  - lb500_s0/train_lb.parquet (400 fold-train sentences; holdout labels untouched)
  - the 6657 unlabeled sentences only indirectly through the frozen DAPT generator
  - NRC-VAD v2 external lexicon
  - the frozen historical base.pth for a stability diagnostic (never a filter)
No DEV/TEST.  No EmoBank labels are used to accept or reject a paraphrase.
"""
from __future__ import annotations
import argparse, hashlib, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoTokenizer, RobertaForMaskedLM

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.vad_research.train_roberta_vad_supervised import (  # noqa: E402
    RobertaVADRegressor, git_commit, set_seed, sha256_file,
)

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
NRC = Path("/root/autodl-tmp/rankup_project/data/nrc_vad")
RAW = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base")
DAPT = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-dapt")
SIMCSE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
BASE = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth")
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json")
NEG = {"not","no","never","none","nobody","nothing","neither","nor","cannot","can't","don't",
       "doesn't","didn't","isn't","wasn't","aren't","weren't","won't","wouldn't","shouldn't",
       "couldn't","hardly","barely","without"}


def load_nrc():
    words = {}
    for dim, fn in (("V", "NRC-VAD_valence_English.tsv"), ("A", "NRC-VAD_arousal_English.tsv"),
                    ("D", "NRC-VAD_dominance_English.tsv")):
        d = pd.read_csv(NRC / fn, sep="\t", header=None, names=["term", "score"])
        for w, s in zip(d["term"], d["score"]):
            words.setdefault(str(w).lower(), {})[dim] = float(s)
    return words


def lex_profile(text, nrc):
    vals = {d: [] for d in "VAD"}
    for _, _, w in word_spans(text):
        lw = w.lower()
        if lw in nrc:
            for d in "VAD":
                if d in nrc[lw]:
                    vals[d].append(nrc[lw][d])
    return {d: (float(np.mean(vals[d])) if vals[d] else 0.5) for d in "VAD"}


def word_spans(text):
    return [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[A-Za-z][A-Za-z'\-]*", text)]


def candidate_words(text, nrc, max_masks=2):
    out = []
    for a, b, w in word_spans(text):
        lw = w.lower()
        if lw in NEG or lw in ENGLISH_STOP_WORDS or len(lw) < 3:
            continue
        ids = TOK(w, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            continue
        out.append((a, b, w, ids[0]))
    return out


def build_generated(text, chosen, replacements):
    out = []; last = 0
    for (a, b, w), rep in zip(chosen, replacements):
        out.append(text[last:a]); out.append(rep); last = b
    out.append(text[last:])
    return "".join(out)


def generate(text, mlm, nrc, rng, max_masks=2, topk=20, temp=1.0):
    cs = candidate_words(text, nrc, max_masks=max_masks)
    if not cs:
        return None, None, None, None
    if len(cs) > max_masks:
        idx = rng.choice(len(cs), size=max_masks, replace=False)
        cs = [cs[i] for i in sorted(idx)]
    pieces = []; last = 0
    for a, b, w, tid in cs:
        pieces.append(text[last:a]); pieces.append(TOK.mask_token); last = b
    pieces.append(text[last:]); masked = "".join(pieces)
    enc = TOK(masked, return_tensors="pt", truncation=True, max_length=128).to(DEV)
    with torch.no_grad():
        logits = mlm(**enc).logits[0]
    pos = (enc["input_ids"][0] == TOK.mask_token_id).nonzero(as_tuple=False).flatten().tolist()
    if len(pos) != len(cs):
        return None, None, None, None
    reps = []
    for p in pos:
        top = [int(t) for t in torch.topk(logits[p] / temp, topk).indices if int(t) > 3]
        reps.append(int(rng.choice(top)))
    words = [TOK.decode([r]).strip() for r in reps]
    gen = build_generated(text, [(a, b, w) for a, b, w, _ in cs], words)
    return gen, [(a, b, w) for a, b, w, _ in cs], words, [tid for _, _, _, tid in cs]


def load_mlm():
    mlm = RobertaForMaskedLM.from_pretrained(str(RAW), local_files_only=True).to(DEV)
    from safetensors.torch import load_file
    st = load_file(str(DAPT / "model.safetensors"))
    missing, unexpected = mlm.roberta.load_state_dict(st, strict=False)
    if missing or unexpected:
        print(f"[warn] DAPT load missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    mlm.lm_head.decoder.weight = mlm.roberta.embeddings.word_embeddings.weight
    mlm.eval()
    return mlm


@torch.inference_mode()
def embed(enc, texts, bs=64):
    out = []
    for k in range(0, len(texts), bs):
        b = TOK(texts[k:k+bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEV)
        st = enc(**b, return_dict=True).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
        v = (st * m).sum(1) / m.sum(1).clamp_min(1)
        out.append(F.normalize(v, dim=-1).float().cpu())
    return torch.cat(out).numpy()


@torch.inference_mode()
def vad_predict(model, texts, bs=64):
    out = []
    for k in range(0, len(texts), bs):
        b = TOK(texts[k:k+bs], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEV)
        out.append(model(**b).float().cpu())
    return torch.cat(out).numpy()


def mlm_loss(mlm, texts):
    tot, n = 0.0, 0
    for k in range(0, len(texts), 16):
        b = TOK(texts[k:k+16], padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEV)
        with torch.no_grad():
            out = mlm(**b, labels=b["input_ids"])
        tot += float(out.loss) * len(texts[k:k+16]); n += len(texts[k:k+16])
    return tot / max(n, 1)


def random_token_bank(tok, nrc):
    bank = []
    for t, i in tok.get_vocab().items():
        if t.startswith("##") or t in tok.all_special_tokens:
            continue
        if re.fullmatch(r"[A-Za-z][A-Za-z'\-]{2,}", t):
            bank.append(i)
    return np.array(sorted(set(bank)), dtype=np.int64)


def main():
    global TOK, DEV
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=DATA)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--pretrain-path", type=Path, default=RAW)
    ap.add_argument("--dapt-path", type=Path, default=DAPT)
    ap.add_argument("--simcse-path", type=Path, default=SIMCSE)
    ap.add_argument("--base-ckpt", type=Path, default=BASE)
    ap.add_argument("--max-attempts", type=int, default=6)
    ap.add_argument("--max-accepted", type=int, default=4)
    ap.add_argument("--profile-tol", type=float, default=0.05)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    DEV = torch.device(a.device if torch.cuda.is_available() else "cpu")
    set_seed(a.seed)
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    TOK = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)
    nrc = load_nrc()
    lb = pd.read_parquet(a.data_root / "lb500_s0" / "train_lb.parquet")
    man = json.loads(a.manifest.read_text()); hold = set(man["fold_ids"]["0"])
    tr = lb[~lb.id.isin(hold)].reset_index(drop=True)
    if len(tr) != 400 or len(hold) != 100:
        raise ValueError("bad fold0 split")
    print(f"[data] train={len(tr)} holdout={len(hold)} (holdout labels untouched)", flush=True)

    mlm = load_mlm()
    rng = np.random.default_rng(a.seed)
    accepted = []
    coverage = 0
    for i, row in tr.iterrows():
        orig = row["text"]
        p0 = lex_profile(orig, nrc)
        got = []
        for attempt in range(a.max_attempts):
            if len(got) >= a.max_accepted:
                break
            gen, chosen, words, _ = generate(orig, mlm, nrc, rng, max_masks=2,
                                             topk=a.topk, temp=a.temp)
            if gen is None or gen == orig:
                continue
            pg = lex_profile(gen, nrc)
            dmax = max(abs(pg[d] - p0[d]) for d in "VAD")
            if dmax <= a.profile_tol:
                got.append(dict(id=row["id"], orig=orig, paraphrase=gen,
                                positions=[[int(x), int(y)] for x, y, _ in chosen],
                                masked_words=[w for _, _, w in chosen],
                                replacements=words, dmax=float(dmax),
                                profile_orig=p0, profile_gen=pg,
                                attempt=attempt, arm="apa"))
        if got:
            coverage += 1
            accepted.extend(got)
    print(f"[generate] accepted={len(accepted)} coverage={coverage/len(tr):.4f}", flush=True)

    # random negative-control examples: same original, same masked positions, random words
    bank = random_token_bank(TOK, nrc)
    rng2 = np.random.default_rng(a.seed + 1)
    random_rows = []
    for rec in accepted:
        orig = rec["orig"]; positions = rec["positions"]
        chosen = []
        for (s, e) in positions:
            # recover the original word by span
            w = orig[s:e]
            chosen.append((s, e, w))
        reps = []
        for _ in chosen:
            tid = int(bank[rng2.integers(0, len(bank))])
            reps.append(TOK.decode([tid]).strip())
        gen = build_generated(orig, chosen, reps)
        pg = lex_profile(gen, nrc)
        p0 = rec["profile_orig"]
        dmax = max(abs(pg[d] - p0[d]) for d in "VAD")
        random_rows.append(dict(id=rec["id"], orig=orig, paraphrase=gen,
                                positions=positions, masked_words=[w for _, _, w in chosen],
                                replacements=reps, dmax=float(dmax),
                                profile_orig=p0, profile_gen=pg,
                                attempt=-1, arm="rand",
                                paired_apa_dmax=rec["dmax"]))
    print(f"[random] n={len(random_rows)}", flush=True)

    # diagnostics on accepted pairs (all)
    origs = [r["orig"] for r in accepted]; gens = [r["paraphrase"] for r in accepted]
    sim = RobertaVADRegressor(str(a.simcse_path), dropout=0.1, offline=True).to(DEV).encoder
    Eo = embed(sim, origs); Eg = embed(sim, gens)
    cos = (Eo * Eg).sum(-1)
    base = RobertaVADRegressor(str(a.simcse_path), dropout=0.1, offline=True)
    pk = torch.load(a.base_ckpt, map_location="cpu", weights_only=False)
    base.load_state_dict(pk["model"], strict=True); base = base.to(DEV)
    po = vad_predict(base, origs); pg = vad_predict(base, gens)
    d = np.abs(po - pg)
    pears = [float(np.corrcoef(po[:, j], pg[:, j])[0, 1]) if np.std(pg[:, j]) > 1e-12 else 0.0
             for j in range(3)]
    lo = mlm_loss(mlm, origs); lg = mlm_loss(mlm, gens)
    dmax_mean = float(np.mean([r["dmax"] for r in accepted])) if accepted else float("nan")
    covered = [sum(1 for r in accepted if r["id"] == i) for i in tr.id]
    stats = dict(
        n_train=400, n_accepted=len(accepted), coverage=coverage / len(tr),
        mean_accepted_per_covered=float(np.mean([c for c in covered if c > 0])) if coverage else 0.0,
        dmax_mean=dmax_mean, dmax_max=float(max([r["dmax"] for r in accepted], default=float("nan"))),
        diversity=dict(cos_mean=float(cos.mean()), cos_min=float(cos.min()),
                       cos_max=float(cos.max()), frac_below_0_95=float(np.mean(cos < 0.95))),
        stability=dict(macro_mae=float(d.mean()), per_dim_mae=d.mean(0).tolist(),
                       pearson=pears, pearson_min=float(min(pears))),
        fluency=dict(orig_loss=float(lo), gen_loss=float(lg), delta=float(lg - lo)),
    )
    g1 = bool(stats["coverage"] >= 0.60 and stats["mean_accepted_per_covered"] >= 1.0)
    g2 = bool(stats["dmax_mean"] <= 0.03)
    g3 = bool(stats["stability"]["macro_mae"] <= 0.05 and stats["stability"]["pearson_min"] >= 0.90)
    g4 = bool(0.80 <= stats["diversity"]["cos_mean"] <= 0.98 and stats["diversity"]["frac_below_0_95"] >= 0.20)
    g5 = bool(stats["fluency"]["delta"] <= 0.50)
    ok = g1 and g2 and g3 and g4 and g5
    result = dict(
        decision="PASS" if ok else "NO-GO",
        checks={"G0_1_coverage": g1, "G0_2_lexicon_preservation": g2,
                "G0_3_stability": g3, "G0_4_diversity": g4, "G0_5_fluency": g5},
        stats=stats,
        thresholds={"coverage_min": 0.60, "mean_accepted_min": 1.0,
                    "dmax_mean_max": 0.03, "stability_mae_max": 0.05,
                    "stability_pearson_min": 0.90,
                    "cos_mean_range": [0.80, 0.98], "frac_below_0_95_min": 0.20,
                    "fluency_delta_max": 0.50},
        generator=dict(dapt=str(a.dapt_path), lm_head=str(a.pretrain_path),
                       topk=a.topk, temp=a.temp, max_attempts=a.max_attempts,
                       max_accepted=a.max_accepted, profile_tol=a.profile_tol,
                       max_masks=2),
        corpus=dict(n_unlabeled=6657, note="DAPT generator was adapted on this corpus; no EmoBank labels"),
        hashes=dict(base_ckpt=sha256_file(a.base_ckpt),
                    train_lb=sha256_file(a.data_root / "lb500_s0" / "train_lb.parquet"),
                    script=sha256_file(Path(__file__)),
                    prereg=sha256_file(REPO / "docs/M1_APA_PREREG_20261106.md")
                    if (REPO / "docs/M1_APA_PREREG_20261106.md").is_file() else None),
        git_commit=git_commit(), device=str(DEV),
        label_isolation=dict(holdout_labels_used=False, holdout_text_used=False,
                             dev_read=False, test_read=False,
                             generator_uses_emobank_labels=False),
    )
    (out / "gate0.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    (out / "run_config.json").write_text(json.dumps(
        {**vars(a), "out_dir": str(out), "device": str(DEV), "git_commit": git_commit()},
        indent=2, default=str) + "\n")
    with (out / "paraphrases.jsonl").open("w", encoding="utf-8") as f:
        for r in accepted:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / "random_paraphrases.jsonl").open("w", encoding="utf-8") as f:
        for r in random_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("GATE0", result["decision"], json.dumps(result["checks"]), flush=True)
    print("GATE0_JSON", out / "gate0.json", flush=True)


if __name__ == "__main__":
    main()
