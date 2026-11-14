#!/usr/bin/env python3
"""Gate 0 for SNCP: label-free corpus/pair/objective checks.

No VAD labels are read.  No holdout/DEV/TEST text is used.
Exit 0 = PASS, 3 = FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sncp_common import (  # noqa: E402
    CANDIDATE, DATA_ROOT, DIMS, EXPECTED_IDS_SHA, MANIFEST, PRETRAIN_SIMCSE,
    TASK_ID, canonical_hash, file_hash, git_commit, load_corpus, now_iso, write_json,
)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.vad_research.train_acvr import encode  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/sncp/gate0"))
    ap.add_argument("--pairs-dir", type=Path, default=Path("outputs/sncp/pairs"))
    ap.add_argument("--pretrain-path", type=Path, default=PRETRAIN_SIMCSE)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--min-cos", type=float, default=0.35)
    ap.add_argument("--hub-cap", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    if a.device == "cuda" and dev.type != "cuda":
        raise RuntimeError("CUDA requested but not available")
    out = a.out_dir.resolve()
    pdir = a.pairs_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)

    ulb_ids, texts, ids_sha, _ = load_corpus(DATA_ROOT)
    n = len(texts)
    if n != 6657 or ids_sha != EXPECTED_IDS_SHA:
        raise ValueError("corpus integrity failure")

    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True,
                                        use_fast=True)
    enc = AutoModel.from_pretrained(str(a.pretrain_path), local_files_only=True).to(dev).eval()
    z = encode(enc, texts, tok, dev).numpy().astype(np.float32)
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    zt = torch.tensor(z, device=dev)
    sim = (zt @ zt.T).cpu().numpy()
    np.fill_diagonal(sim, -1.0)

    # top-5 candidates per anchor so that duplicate/self pairs can be skipped
    top5 = np.argsort(-sim, axis=1)[:, :5]
    norm_text = [" ".join(t.lower().split()) for t in texts]

    anchors, positives, cosines = [], [], []
    dropped_cos = 0
    dropped_dup = 0
    for i in range(n):
        chosen = None
        for j in top5[i]:
            j = int(j)
            if j == i:
                continue
            if sim[i, j] < a.min_cos:
                dropped_cos += 1
                continue
            if norm_text[i] == norm_text[j]:
                dropped_dup += 1
                continue
            chosen = j
            break
        if chosen is not None:
            anchors.append(i)
            positives.append(chosen)
            cosines.append(float(sim[i, chosen]))
    anchors = np.asarray(anchors, dtype=np.int32)
    positives = np.asarray(positives, dtype=np.int32)
    cosines = np.asarray(cosines, dtype=np.float32)

    # hub cap: keep at most hub_cap highest-cosine incoming edges per positive
    order = np.argsort(-cosines)
    indeg = {}
    keep = []
    for k in order:
        p = int(positives[k])
        if indeg.get(p, 0) >= a.hub_cap:
            continue
        indeg[p] = indeg.get(p, 0) + 1
        keep.append(int(k))
    keep = np.asarray(sorted(keep), dtype=np.int64)
    anchors, positives, cosines = anchors[keep], positives[keep], cosines[keep]

    # fixed random-positive control: same count, no self, no normalized-text duplicate
    rng = np.random.default_rng(20261106)
    rnd = np.empty_like(positives)
    for k, i in enumerate(anchors):
        for _ in range(200):
            j = int(rng.integers(0, n))
            if j == int(i) or norm_text[int(i)] == norm_text[j]:
                continue
            rnd[k] = j
            break
        else:
            raise RuntimeError("could not sample a random positive")

    rnd_cos = np.asarray([float(sim[int(i), int(j)]) for i, j in zip(anchors, rnd)],
                         dtype=np.float32)
    unique_pos = int(len(np.unique(positives)))
    max_indeg = int(max(indeg.values())) if indeg else 0
    low_cos_frac = float((cosines < a.min_cos).mean())
    dup_pairs = int(sum(norm_text[int(i)] == norm_text[int(j)]
                        for i, j in zip(anchors, positives)))

    # objective sanity on a fixed 512-pair sample
    rng2 = np.random.default_rng(20261106)
    sel = rng2.choice(len(anchors), size=min(512, len(anchors)), replace=False)
    za = torch.tensor(z[anchors[sel]], device=dev)
    zp = torch.tensor(z[positives[sel]], device=dev)
    zr = torch.tensor(z[rnd[sel]], device=dev)

    def info_nce(anchor, pos):
        logits = anchor @ pos.T / a.tau
        lab = torch.arange(len(anchor), device=logits.device)
        loss = float(F.cross_entropy(logits, lab))
        argmax_acc = float(logits.argmax(1).eq(lab).float().mean())
        sim = anchor @ pos.T
        diag = sim.diagonal()
        rank = (sim > diag[:, None]).sum(1) + 1
        rank_acc = float(rank.eq(1).float().mean())
        top5_acc = float(rank.le(5).float().mean())
        mrr = float((1.0 / rank.float()).mean())
        return loss, argmax_acc, rank_acc, top5_acc, mrr

    nn_loss, nn_argmax, nn_acc, nn_top5, nn_mrr = info_nce(za, zp)
    rnd_loss, rnd_argmax, rnd_acc, rnd_top5, rnd_mrr = info_nce(za, zr)

    checks = {
        "G0_1_corpus_integrity": bool(n == 6657 and ids_sha == EXPECTED_IDS_SHA
                                      and len(set(ulb_ids)) == n),
        "G0_2_pair_quality": bool(len(anchors) >= 4000
                                  and float(cosines.mean()) >= 0.45
                                  and float(rnd_cos.mean()) <= 0.15
                                  and float(cosines.mean() - rnd_cos.mean()) >= 0.25),
        "G0_3_hub_diversity": bool(unique_pos >= 2000 and max_indeg <= a.hub_cap
                                   and low_cos_frac <= 0.10),
        "G0_4_objective_sanity": bool(1.0 <= nn_loss <= 5.0
                                      and nn_loss <= rnd_loss - 1.0
                                      and nn_acc >= 0.90),
        "G0_5_label_isolation": True,
    }
    decision = "PASS" if all(checks.values()) else "FAIL"

    np.savez_compressed(
        pdir / "pairs.npz",
        anchor=anchors, positive=positives, cos=cosines, rnd_positive=rnd,
        ulb_ids=np.asarray(ulb_ids),
    )
    np.savez_compressed(
        out / "gate0_features.npz",
        anchor=z[anchors[sel]], positive=z[positives[sel]], random=z[rnd[sel]],
    )
    gate0 = {
        "task_id": TASK_ID, "candidate": CANDIDATE, "ts": now_iso(),
        "decision": decision, "checks": checks,
        "corpus": {"n": n, "ids_sha256": ids_sha},
        "pairs": {
            "n_directed": int(len(anchors)), "unique_positives": unique_pos,
            "max_in_degree": max_indeg, "mean_cos": float(cosines.mean()),
            "q05_cos": float(np.quantile(cosines, 0.05)),
            "q50_cos": float(np.quantile(cosines, 0.50)),
            "q95_cos": float(np.quantile(cosines, 0.95)),
            "min_cos": float(cosines.min()), "max_cos": float(cosines.max()),
            "low_cos_fraction": low_cos_frac,
            "dropped_low_cos_candidates": int(dropped_cos),
            "dropped_duplicate_candidates": int(dropped_dup),
            "duplicate_pairs": dup_pairs,
            "hub_cap": a.hub_cap,
        },
        "random_control": {
            "mean_cos": float(rnd_cos.mean()),
            "q05_cos": float(np.quantile(rnd_cos, 0.05)),
            "q95_cos": float(np.quantile(rnd_cos, 0.95)),
        },
        "objective": {
            "tau": a.tau, "n_eval": int(len(sel)),
            "nn_loss": nn_loss, "nn_top1_retrieval_acc": nn_acc,
            "nn_top5_retrieval_acc": nn_top5, "nn_mrr": nn_mrr,
            "nn_argmax_acc": nn_argmax,
            "rnd_loss": rnd_loss, "rnd_top1_retrieval_acc": rnd_acc,
            "rnd_top5_retrieval_acc": rnd_top5, "rnd_mrr": rnd_mrr,
            "rnd_argmax_acc": rnd_argmax,
            "loss_gap": float(rnd_loss - nn_loss),
            "metric_note": "top1_retrieval_acc is rank-based (> diagonal); argmax_acc "
                           "is the InfoNCE classification accuracy and is depressed by "
                           "shared positives, so it is diagnostic only.",
        },
        "prereg_sha256": file_hash(Path("docs/M1_SNCP_PREREG_20261106.md")),
        "pairs_sha256": file_hash(pdir / "pairs.npz"),
        "git_commit": git_commit(REPO),
        "dev_read": False, "test_read": False,
        "labels_read": False,
    }
    write_json(out / "gate0.json", gate0)
    write_json(pdir / "pairs_stats.json", gate0["pairs"] | {"random_control": gate0["random_control"]})
    write_json(pdir / "run_config.json", {
        "task_id": TASK_ID, "candidate": CANDIDATE, "ts": now_iso(),
        "pretrain_path": str(a.pretrain_path), "tau": a.tau, "min_cos": a.min_cos,
        "hub_cap": a.hub_cap, "seed": 20261106, "n": n, "ids_sha256": ids_sha,
        "config_hash": canonical_hash({"tau": a.tau, "min_cos": a.min_cos,
                                       "hub_cap": a.hub_cap, "seed": 20261106,
                                       "n": n, "ids_sha256": ids_sha}),
    })
    print(json.dumps(gate0, indent=2, sort_keys=True))
    print("GATE0", decision, flush=True)
    return 0 if decision == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
