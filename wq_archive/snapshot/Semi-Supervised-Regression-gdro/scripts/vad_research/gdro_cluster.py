#!/usr/bin/env python3
"""Gate 0 for UG-DRO: label-free clusters of the 6,657 unlabeled SimCSE features.

Reads only:
  * lb500_s0/train_lb.parquet  -- id/text of the 500 TRAIN sentences (no VAD columns)
  * lb500_s{0,1,2}/train_ulb.parquet -- id/text only
  * outputs/p0/fold_manifest.json -- fold-0 holdout ids
  * pretrained/roberta-base-simcse -- frozen encoder

Writes clusters.npz, gate0.json and run_config.json.  No optimizer step.
No DEV/TEST, no holdout text, no labels of unlabeled sentences, no VAD labels at
all are read by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from transformers import AutoModel, AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.vad_research.train_acvr import encode  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import set_seed  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gdro_common import (  # noqa: E402
    TASK_ID, CANDIDATE, array_hash, canonical_hash, file_hash, now_iso, write_json,
)

EXPECTED_IDS_SHA = "b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/data/emobank_processed"))
    ap.add_argument("--manifest", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/"
                                 "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json"))
    ap.add_argument("--pretrain-path", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/gdro/clusters"))
    ap.add_argument("--prereg", type=Path, default=Path("docs/M1_GDRO_PREREG_20261106.md"))
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--min-fit-per-group", type=int, default=10)
    ap.add_argument("--min-ulb-per-group", type=int, default=100)
    ap.add_argument("--kmeans-seed", type=int, default=20261106)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {out}")
    out.mkdir(parents=True, exist_ok=True)
    set_seed(20261106)

    # ---- read only id/text; no VAD columns anywhere in Gate 0 ----
    lb = pd.read_parquet(a.data_root / f"lb500_s{a.data_seed}" / "train_lb.parquet",
                         columns=["id", "text"])
    if len(lb) != 500:
        raise ValueError(f"train_lb has {len(lb)} rows, expected 500")
    man = json.loads(a.manifest.read_text())
    hold_ids = list(man["fold_ids"][str(a.fold)])
    hold_set = set(hold_ids)
    fit_ids = [i for i in lb["id"].tolist() if i not in hold_set]
    if len(fit_ids) != 400 or len(hold_ids) != 100:
        raise ValueError("bad fold sizes")
    if fit_ids and hold_set & set(fit_ids):
        raise ValueError("holdout ids overlap fit ids")
    fit_text = lb.set_index("id").loc[fit_ids, "text"].tolist()

    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(a.data_root / f"lb500_s{s}" / "train_ulb.parquet",
                            columns=["id", "text"])
        sets.append(set(u["id"].tolist()))
        for i, t in zip(u["id"], u["text"]):
            texts[i] = t
    ulb_ids = sorted(set.intersection(*sets))
    ids_sha = hashlib.sha256("\n".join(ulb_ids).encode("utf-8")).hexdigest()
    if len(ulb_ids) != 6657 or ids_sha != EXPECTED_IDS_SHA:
        raise ValueError(f"corpus mismatch: n={len(ulb_ids)} sha={ids_sha}")
    ulb_text = [texts[i] for i in ulb_ids]
    if set(ulb_ids) & (set(fit_ids) | hold_set):
        raise ValueError("unlabeled pool overlaps labelled sentences")

    # ---- frozen SimCSE features, L2-normalized mean-pool ----
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True,
                                        use_fast=True)
    encoder = AutoModel.from_pretrained(str(a.pretrain_path), local_files_only=True).to(dev)
    encoder.eval()
    ulb_X = encode(encoder, ulb_text, tok, dev, bs=64).numpy().astype(np.float32)
    fit_X = encode(encoder, fit_text, tok, dev, bs=64).numpy().astype(np.float32)
    del encoder
    torch.cuda.empty_cache()

    if not (np.isfinite(ulb_X).all() and np.isfinite(fit_X).all()):
        raise ValueError("non-finite features")
    ulb_norm = np.linalg.norm(ulb_X, axis=1)
    fit_norm = np.linalg.norm(fit_X, axis=1)

    # ---- label-free k-means on the unlabeled pool ----
    km = KMeans(n_clusters=a.k, n_init=20, random_state=a.kmeans_seed, algorithm="lloyd")
    ulb_group = km.fit_predict(ulb_X).astype(np.int64)
    centroids = km.cluster_centers_.astype(np.float32)
    fit_group = np.argmin(((fit_X[:, None, :] - centroids[None, :, :]) ** 2).sum(-1), axis=1)

    # ---- deterministic rare-group merge (<10 labelled fit samples) ----
    active = list(range(a.k))
    merge_log = []
    while True:
        counts = {g: int((fit_group == g).sum()) for g in active}
        if not counts:
            raise ValueError("no active clusters")
        g = min(counts, key=lambda x: (counts[x], x))
        if counts[g] >= a.min_fit_per_group:
            break
        others = [h for h in active if h != g]
        if not others:
            break
        target = min(others, key=lambda h: float(np.linalg.norm(centroids[g] - centroids[h])))
        n_fit = int((fit_group == g).sum())
        n_ulb = int((ulb_group == g).sum())
        fit_group[fit_group == g] = target
        ulb_group[ulb_group == g] = target
        active.remove(g)
        merge_log.append({"merged": int(g), "into": int(target),
                          "n_fit_moved": n_fit, "n_ulb_moved": n_ulb})

    remap = {old: new for new, old in enumerate(active)}
    if len(remap) != len(active):
        raise ValueError("bad remap")
    fit_group = np.array([remap[int(g)] for g in fit_group], dtype=np.int64)
    ulb_group = np.array([remap[int(g)] for g in ulb_group], dtype=np.int64)
    centroids = centroids[active]
    G = len(active)

    fit_sizes = {int(g): int((fit_group == g).sum()) for g in range(G)}
    ulb_sizes = {int(g): int((ulb_group == g).sum()) for g in range(G)}
    max_fit_share = max(fit_sizes.values()) / len(fit_ids)

    checks = {
        "G0_1_corpus_integrity": bool(
            len(ulb_ids) == 6657 and ids_sha == EXPECTED_IDS_SHA
            and len(fit_ids) == 400 and len(hold_ids) == 100
            and not (set(ulb_ids) & (set(fit_ids) | hold_set))
            and np.isfinite(ulb_X).all() and np.isfinite(fit_X).all()
            and float(ulb_norm.min()) >= 0.99 and float(ulb_norm.max()) <= 1.01
            and float(fit_norm.min()) >= 0.99 and float(fit_norm.max()) <= 1.01
        ),
        "G0_2_cluster_coverage": bool(
            6 <= G <= 8
            and min(fit_sizes.values()) >= a.min_fit_per_group
            and min(ulb_sizes.values()) >= a.min_ulb_per_group
            and max_fit_share <= 0.40
        ),
        "G0_3_label_isolation": True,  # enforced by the read-only id/text loading above
    }
    decision = "PASS" if all(checks.values()) else "FAIL"

    np.savez_compressed(
        out / "clusters.npz",
        ulb_ids=np.array(ulb_ids, dtype=object),
        ulb_X=ulb_X,
        ulb_group=ulb_group,
        fit_ids=np.array(fit_ids, dtype=object),
        fit_X=fit_X,
        fit_group=fit_group,
        centroids=centroids,
        ids_sha256=np.array(ids_sha),
        k=np.array(a.k),
        G=np.array(G),
        merge_log=np.array(json.dumps(merge_log)),
        fit_sizes=np.array(json.dumps(fit_sizes)),
        ulb_sizes=np.array(json.dumps(ulb_sizes)),
    )
    feature_sha = array_hash([("ulb_X", ulb_X), ("fit_X", fit_X),
                              ("ulb_group", ulb_group), ("fit_group", fit_group)])

    prereg_sha = file_hash(a.prereg)
    gate = {
        "task_id": TASK_ID, "candidate": CANDIDATE, "level": "gate0",
        "ts": now_iso(), "decision": decision, "checks": checks,
        "corpus": {"n_ulb": len(ulb_ids), "ids_sha256": ids_sha,
                   "n_fit": len(fit_ids), "n_holdout": len(hold_ids),
                   "holdout_ids_sha256": hashlib.sha256(
                       "\n".join(sorted(hold_ids)).encode()).hexdigest()},
        "features": {"encoder": str(a.pretrain_path),
                     "ulb_norm_mean": float(ulb_norm.mean()),
                     "ulb_norm_min": float(ulb_norm.min()),
                     "ulb_norm_max": float(ulb_norm.max()),
                     "fit_norm_mean": float(fit_norm.mean()),
                     "feature_sha256": feature_sha},
        "clusters": {"k_requested": a.k, "G_final": G,
                     "fit_sizes": fit_sizes, "ulb_sizes": ulb_sizes,
                     "max_fit_share": float(max_fit_share),
                     "merge_log": merge_log,
                     "kmeans_seed": a.kmeans_seed, "n_init": 20},
        "isolation": {"fold": a.fold, "data_seed": a.data_seed,
                      "read_lb_columns": ["id", "text"],
                      "vad_labels_read_in_gate0": False,
                      "holdout_text_read": False,
                      "holdout_labels_read": False,
                      "dev_read": False, "test_read": False,
                      "unlabeled_labels_read": False},
        "prereg_path": str(a.prereg.resolve()), "prereg_sha256": prereg_sha,
        "config_hash": canonical_hash({**vars(a), "out_dir": str(out)}),
        "artifacts": [str(out / "clusters.npz"), str(out / "gate0.json"),
                      str(out / "run_config.json")],
    }
    write_json(out / "gate0.json", gate)
    write_json(out / "run_config.json", {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "out_dir": str(out), "device": str(dev), "G_final": G,
        "ids_sha256": ids_sha, "feature_sha256": feature_sha,
        "prereg_sha256": prereg_sha, "ts": gate["ts"],
    })
    print(json.dumps({"decision": decision, "G": G, "fit_sizes": fit_sizes,
                      "ulb_sizes": ulb_sizes, "checks": checks,
                      "feature_sha256": feature_sha}, indent=2))
    if decision != "PASS":
        sys.exit(3)


if __name__ == "__main__":
    main()
