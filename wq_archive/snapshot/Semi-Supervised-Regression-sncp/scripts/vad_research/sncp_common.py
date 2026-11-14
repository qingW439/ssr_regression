#!/usr/bin/env python3
"""Shared utilities for RESEARCH_0020 / SNCP.

No DEV/TEST access.  No labels of unlabeled text.  No checkpoint is written.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.vad_research.train_roberta_vad_supervised import sha256_file  # noqa: E402

DIMS = ("V", "A", "D")
SCALE = 4.0
TASK_ID = "RESEARCH_0020"
CANDIDATE = "SNCP (Semantic-Neighbor Contrastive Pretraining)"
HISTORY = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
               "outputs/auto_search/run_history.jsonl")
EXPECTED_IDS_SHA = "b079749f7751ae718e626e0e0414ca5707ec3a7e48605074a8f79fb45ea98f05"
DATA_ROOT = Path("/root/autodl-tmp/rankup_project/data/emobank_processed")
MANIFEST = Path("/root/autodl-tmp/rankup_project/"
                "Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json")
PRETRAIN_RAW = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base")
PRETRAIN_SIMCSE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
CTRL_PRED = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
                 "outputs/simcse_e0/seed0_fold0/sup96/oof_predictions.parquet")
CTRL_BASE = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
                 "outputs/simcse_e0/seed0_fold0/base.pth")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())


def canonical_hash(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                     default=str)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    return sha256_file(Path(path))


def state_hash(model) -> str:
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode("utf-8"))
        t = tensor.detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def metrics(p, y):
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mp, my = p.mean(), y.mean()
    vp, vy = p.var(), y.var()
    cov = ((p - mp) * (y - my)).mean()
    return dict(
        mae=float(np.abs(p - y).mean() * SCALE),
        rmse=float(np.sqrt(((p - y) ** 2).mean()) * SCALE),
        pearson=float(cov / np.sqrt(vp * vy)),
        srcc=float(pd.Series(p).corr(pd.Series(y), method="spearman")),
        sd_ratio=float(np.sqrt(vp / vy)),
        ccc=float(2 * cov / (vp + vy + (mp - my) ** 2)),
        r2=float(1 - ((p - y) ** 2).mean() / vy),
    )


def macro(pred, y):
    per_dim = {DIMS[i]: metrics(pred[:, i], y[:, i]) for i in range(3)}
    out = {k: float(np.mean([per_dim[d][k] for d in DIMS]))
           for k in ("mae", "rmse", "pearson", "srcc", "sd_ratio", "ccc", "r2")}
    out["rho"] = out["pearson"] * out["sd_ratio"]
    return {"macro": out, "per_dim": per_dim}


def bootstrap_delta(pred_a, pred_b, y, b=10000, seed=20261106):
    """Paired bootstrap over the 100 fold-out samples: a - b."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d_mae, d_ccc = [], []

    def ccc(p, t):
        mp, mt = p.mean(), t.mean()
        vp, vt = p.var(), t.var()
        cov = ((p - mp) * (t - mt)).mean()
        return 2 * cov / (vp + vt + (mp - mt) ** 2)

    for _ in range(b):
        idx = rng.integers(0, n, n)
        ya = y[idx]
        aa = pred_a[idx]
        bb = pred_b[idx]
        d_mae.append(np.abs(aa - ya).mean() * SCALE - np.abs(bb - ya).mean() * SCALE)
        d_ccc.append(np.mean([ccc(aa[:, i], ya[:, i]) - ccc(bb[:, i], ya[:, i])
                              for i in range(3)]))
    d_mae = np.asarray(d_mae)
    d_ccc = np.asarray(d_ccc)
    return {
        "d_mae": float(np.abs(pred_a - y).mean() * SCALE - np.abs(pred_b - y).mean() * SCALE),
        "d_mae_mean": float(d_mae.mean()),
        "d_mae_ci95": [float(np.percentile(d_mae, 2.5)), float(np.percentile(d_mae, 97.5))],
        "d_ccc": float(macro(pred_a, y)["macro"]["ccc"] - macro(pred_b, y)["macro"]["ccc"]),
        "d_ccc_mean": float(d_ccc.mean()),
        "d_ccc_ci95": [float(np.percentile(d_ccc, 2.5)), float(np.percentile(d_ccc, 97.5))],
    }


def compare(name_a, pred_a, name_b, pred_b, y, b=10000):
    out = bootstrap_delta(pred_a, pred_b, y, b=b)
    out["name"] = f"{name_a}_minus_{name_b}"
    return out


def append_history(record: dict) -> dict:
    """Append one JSON line under an exclusive flock, then verify it parses."""
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=True)
    with HISTORY.open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    with HISTORY.open("r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    last = json.loads(lines[-1])
    if last.get("run_id") != record.get("run_id"):
        raise RuntimeError("history append verification failed")
    return {"path": str(HISTORY), "lines_after": len(lines),
            "last_run_id": last["run_id"],
            "lines_all_valid_json": all(_valid_json(x) for x in lines)}


def _valid_json(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def load_predictions(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    need = {"id", "fold", "y_V", "y_A", "y_D", "raw_V", "raw_A", "raw_D"}
    missing = need - set(d.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return d.sort_values("id").reset_index(drop=True)


def pred_matrix(df: pd.DataFrame, prefix: str) -> np.ndarray:
    return df[[f"{prefix}_{d}" for d in DIMS]].to_numpy(np.float64)


def y_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[[f"y_{d}" for d in DIMS]].to_numpy(np.float64)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def git_commit(repo: Path) -> str | None:
    p = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                       capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def load_corpus(data_root: Path = DATA_ROOT):
    """Return (sorted 6657 ids, texts, sha, per-seed id sets)."""
    sets, texts = [], {}
    for s in (0, 1, 2):
        u = pd.read_parquet(data_root / f"lb500_s{s}" / "train_ulb.parquet",
                            columns=["id", "text"])
        if set(u.columns) != {"id", "text"}:
            raise ValueError("train_ulb must be id/text only")
        sets.append(set(u["id"].tolist()))
        for i, t in zip(u["id"], u["text"]):
            texts[i] = t
    ulb_ids = sorted(set.intersection(*sets))
    ids_sha = hashlib.sha256("\n".join(ulb_ids).encode("utf-8")).hexdigest()
    if len(ulb_ids) != 6657 or ids_sha != EXPECTED_IDS_SHA:
        raise ValueError(f"corpus mismatch: n={len(ulb_ids)} sha={ids_sha}")
    ulb_text = [texts[i] for i in ulb_ids]
    if any(not isinstance(t, str) or not t.strip() for t in ulb_text):
        raise ValueError("empty/non-string text in corpus")
    return ulb_ids, ulb_text, ids_sha, sets


def load_fold(data_root: Path = DATA_ROOT, manifest: Path = MANIFEST,
              data_seed: int = 0, fold: int = 0):
    lb = pd.read_parquet(data_root / f"lb500_s{data_seed}" / "train_lb.parquet")
    if len(lb) != 500:
        raise ValueError(f"train_lb has {len(lb)} rows, expected 500")
    if not {"id", "text", "V", "A", "D", "V_norm", "A_norm", "D_norm"}.issubset(lb.columns):
        raise ValueError("train_lb missing required columns")
    man = json.loads(Path(manifest).read_text())
    hold_ids = list(man["fold_ids"][str(fold)])
    hold_set = set(hold_ids)
    train_ids = [i for i in lb["id"].tolist() if i not in hold_set]
    if len(train_ids) != 400 or len(hold_ids) != 100:
        raise ValueError(f"bad fold sizes: train={len(train_ids)} hold={len(hold_ids)}")
    if hold_set & set(train_ids):
        raise ValueError("holdout overlaps fit")
    lb_train = lb[lb.id.isin(train_ids)].reset_index(drop=True)
    lb_hold = lb[lb.id.isin(hold_ids)].reset_index(drop=True)
    ulb_ids, ulb_text, ids_sha, _ = load_corpus(data_root)
    all_lab = set(lb["id"].tolist())
    if set(ulb_ids) & all_lab:
        raise ValueError("6657 corpus overlaps labelled sentences")
    return {
        "lb": lb, "lb_train": lb_train, "lb_hold": lb_hold,
        "train_ids": train_ids, "hold_ids": hold_ids,
        "ulb_ids": ulb_ids, "ulb_text": ulb_text, "ids_sha256": ids_sha,
    }


def mean_pool(states, mask):
    """Attention-mask mean pool, unnormalised (the supervised-head input)."""
    m = mask.unsqueeze(-1).to(dtype=states.dtype)
    return (states * m).sum(1) / m.sum(1).clamp_min(1)


def pool(states, mask):
    """L2-normalised mean pool (the contrastive / kNN feature)."""
    return torch.nn.functional.normalize(mean_pool(states, mask), dim=-1)
