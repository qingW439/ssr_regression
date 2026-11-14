#!/usr/bin/env python3
"""DAWS Gate 0: is a same-document, offset-adjacent labeled sentence a useful
weak VAD target for another sentence?

Pre-registered in docs/M1_DAWS_PREREG_20261105.md (including amendment 1:
IDs without <doc>_<start>_<end> are excluded).  Uses only the 400 training
labels of seed0/fold0 (the 100 fold-holdout labels are never read here), and the
unlabeled train_ulb text only for coverage bookkeeping.  No DEV/TEST access.

Span tuples are always (doc: str, start: int, end: int).  The sample id is kept
separately; this avoids the tuple-index bug that invalidated the first run.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO = Path(__file__).resolve().parents[2]
DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json")
OUT = REPO / "outputs" / "daws" / "daws_gate0.json"
DIMS = ("V", "A", "D")
GAP_MAX = 512
PERM_SEED = 20261105
PERM_B = 1000
SPAN_RE = re.compile(r"^(?P<doc>.+)_(?P<start>\d+)_(?P<end>\d+)$")


def parse_id(sid: str):
    """Return (doc, start, end) or None.  Never returns the sample id."""
    m = SPAN_RE.match(sid)
    if not m:
        return None
    return m.group("doc"), int(m.group("start")), int(m.group("end"))


def span_gap(a, b) -> int:
    """a, b = (doc, start, end).  Character gap between the two spans."""
    _, a0, a1 = a
    _, b0, b1 = b
    return max(0, max(b0 - a1, a0 - b1))


def nearest_same_doc(i, spans, ids, max_gap=GAP_MAX):
    """spans: list[(doc,start,end)]; ids: list[str] aligned.  Returns (j, gap)."""
    si = spans[i]
    best = None
    for j, sj in enumerate(spans):
        if j == i or sj[0] != si[0]:
            continue
        g = span_gap(si, sj)
        if g > max_gap:
            continue
        key = (g, sj[1], ids[j])
        if best is None or key < best[0]:
            best = (key, j, g)
    if best is None:
        return None, None
    return best[1], best[2]


def main():
    man = json.loads(MANIFEST.read_text())
    hold = set(man["fold_ids"]["0"])
    lb = pd.read_parquet(DATA / "lb500_s0" / "train_lb.parquet")
    ulb = pd.read_parquet(DATA / "lb500_s0" / "train_ulb.parquet")
    if set(lb.columns) < {"id", "V_norm", "A_norm", "D_norm"}:
        raise SystemExit("unexpected labeled columns")
    if set(ulb.columns) != {"id", "text"}:
        raise SystemExit("unexpected unlabeled columns")

    train = lb[~lb["id"].isin(hold)].reset_index(drop=True)
    if len(train) != 400:
        raise SystemExit(f"expected 400 train labels, got {len(train)}")
    y = train.loc[:, ["V_norm", "A_norm", "D_norm"]].to_numpy(np.float64)

    # Only span-format IDs may take part (amendment 1).
    valid_train = []   # (train_index, sample_id, span)
    excluded_train = []
    for i, sid in enumerate(train["id"]):
        p = parse_id(sid)
        if p is None:
            excluded_train.append(sid)
        else:
            valid_train.append((i, sid, p))
    spans = [p for _, _, p in valid_train]
    ids = [sid for _, sid, _ in valid_train]
    row_to_train = [i for i, _, _ in valid_train]

    nbr = [nearest_same_doc(k, spans, ids) for k in range(len(spans))]
    covered = [k for k, (j, _) in enumerate(nbr) if j is not None]
    cov = len(covered) / len(train)  # denominator is the full 400

    per_dim = {}
    real_r = {}
    for di, d in enumerate(DIMS):
        yy = np.array([y[row_to_train[k], di] for k in covered])
        pp = np.array([y[row_to_train[nbr[k][0]], di] for k in covered])
        gm = np.array([(y[:, di].sum() - y[row_to_train[k], di]) / (len(y) - 1)
                       for k in covered])
        per_dim[d] = {
            "n": len(covered),
            "pearson": float(pearsonr(yy, pp)[0]),
            "spearman": float(spearmanr(yy, pp)[0]),
            "mae_original": float(np.abs(yy - pp).mean() * 4.0),
            "global_mean_mae_original": float(np.abs(yy - gm).mean() * 4.0),
            "neighbor_pred_mean_norm": float(pp.mean()),
            "neighbor_pred_std_norm": float(pp.std()),
            "true_mean_norm": float(yy.mean()),
            "true_std_norm": float(yy.std()),
        }
        real_r[d] = per_dim[d]["pearson"]

    # permutation negative control: shuffle neighbor predictions across covered rows
    rng = np.random.default_rng(PERM_SEED)
    yy_all = {d: np.array([y[row_to_train[k], di] for k in covered])
              for di, d in enumerate(DIMS)}
    pp_all = {d: np.array([y[row_to_train[nbr[k][0]], di] for k in covered])
              for di, d in enumerate(DIMS)}
    null = {d: [] for d in DIMS}
    for _ in range(PERM_B):
        order = rng.permutation(len(covered))
        for d in DIMS:
            null[d].append(float(pearsonr(yy_all[d], pp_all[d][order])[0]))
    null_stat = {
        d: {
            "mean": float(np.mean(null[d])),
            "p95": float(np.percentile(null[d], 95)),
            "max": float(np.max(null[d])),
        }
        for d in DIMS
    }

    cond_cov = cov >= 0.50
    cond_r = sum(real_r[d] >= 0.30 for d in DIMS) >= 2
    cond_margin = sum(real_r[d] - null_stat[d]["mean"] >= 0.10 for d in DIMS) >= 2
    cond_mae = sum(
        per_dim[d]["mae_original"] < per_dim[d]["global_mean_mae_original"] for d in DIMS
    ) >= 2
    passed = bool(cond_cov and cond_r and cond_margin and cond_mae)

    # unlabeled coverage under exactly the same fixed rule (no labels involved)
    by_doc = {}
    for ridx, p in enumerate(spans):
        by_doc.setdefault(p[0], []).append((ridx, p))
    u_cov = 0
    gaps = []
    excluded_ulb = 0
    per_doc_u = {}
    for sid in ulb["id"]:
        p = parse_id(sid)
        if p is None:
            excluded_ulb += 1
            continue
        best = None
        for ridx, r in by_doc.get(p[0], []):
            g = span_gap(p, r)
            if g > GAP_MAX:
                continue
            key = (g, r[1], ids[ridx])
            if best is None or key < best[0]:
                best = (key, ridx, g)
        if best is not None:
            u_cov += 1
            gaps.append(best[2])
            per_doc_u[p[0]] = per_doc_u.get(p[0], 0) + 1

    result = {
        "candidate": "DAWS (Document-Anchored Weak Supervision)",
        "run": "RESEARCH_0002-GATE0",
        "timestamp": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "seed": 0,
        "fold": 0,
        "gap_max_chars": GAP_MAX,
        "n_labeled_total": int(len(lb)),
        "n_train_labels": int(len(train)),
        "n_holdout_untouched": int(len(hold)),
        "n_unlabeled": int(len(ulb)),
        "excluded_non_span_train": int(len(excluded_train)),
        "excluded_non_span_unlabeled": int(excluded_ulb),
        "coverage_train_labels": float(cov),
        "n_covered_train_labels": int(len(covered)),
        "coverage_unlabeled": float(u_cov / len(ulb)),
        "n_unlabeled_with_target": int(u_cov),
        "gap_stats_unlabeled": {
            "mean": float(np.mean(gaps)) if gaps else None,
            "p50": float(np.median(gaps)) if gaps else None,
            "p90": float(np.percentile(gaps, 90)) if gaps else None,
        },
        "docs_with_unlabeled_target": int(len(per_doc_u)),
        "per_dim": per_dim,
        "permutation_null": null_stat,
        "permutation_B": PERM_B,
        "permutation_seed": PERM_SEED,
        "conditions": {
            "coverage_ge_0.50": cond_cov,
            "at_least_2_dims_r_ge_0.30": cond_r,
            "at_least_2_dims_margin_ge_0.10": cond_margin,
            "at_least_2_dims_neighbor_mae_lt_global_mean": cond_mae,
        },
        "gate0_pass": passed,
        "decision": "PASS_TO_GPU_PILOT" if passed else "NO_GO",
        "dev_read": False,
        "test_read": False,
        "holdout_labels_used": False,
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "code_note": "corrected span tuple layout before any Gate 0 decision was recorded",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "excluded_non_span_train", "excluded_non_span_unlabeled",
        "n_covered_train_labels", "coverage_train_labels", "coverage_unlabeled",
        "gap_stats_unlabeled", "per_dim", "permutation_null", "conditions",
        "gate0_pass", "decision")}, indent=2))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
