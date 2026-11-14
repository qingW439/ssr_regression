#!/usr/bin/env python3
"""Shared utilities for the UG-DRO (RESEARCH_0018) Gate-0 and pilot.

No DEV/TEST access.  No labels of unlabeled text.  No checkpoint is written by
the pilot; model-state hashes and prediction files are the artifacts.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.vad_research.train_acvr import encode, knn_calibrate  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import sha256_file  # noqa: E402

DIMS = ("V", "A", "D")
SCALE = 4.0
TASK_ID = "RESEARCH_0018"
CANDIDATE = "UG-DRO (Unlabeled-Group Distributionally Robust Optimization)"
HISTORY = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
               "outputs/auto_search/run_history.jsonl")


def now_iso() -> str:
    # Asia/Shanghai, fixed offset; matches the project records.
    return time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())


def canonical_hash(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                     default=str)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    return sha256_file(Path(path))


def array_hash(arrays) -> str:
    h = hashlib.sha256()
    for name, arr in arrays:
        h.update(name.encode("utf-8"))
        a = np.ascontiguousarray(arr)
        h.update(str(a.dtype).encode("utf-8"))
        h.update(str(a.shape).encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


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
    for _ in range(b):
        idx = rng.integers(0, n, n)
        ya = y[idx]
        aa = pred_a[idx]
        bb = pred_b[idx]
        d_mae.append(np.abs(aa - ya).mean() * SCALE - np.abs(bb - ya).mean() * SCALE)
        def ccc(p, t):
            mp, mt = p.mean(), t.mean()
            vp, vt = p.var(), t.var()
            cov = ((p - mp) * (t - mt)).mean()
            return 2 * cov / (vp + vt + (mp - mt) ** 2)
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
    # verify the last line is valid JSON and equals the record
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
