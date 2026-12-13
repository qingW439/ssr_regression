"""Acceptance checks for newly produced ablation units."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_targets import BudgetProtocol
from train_hdt import metrics


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def validate_student(out: Path, assets: Path, budget: int, seed: int, fold: int):
    out = Path(out)
    result_path = out / "result.json"
    oof_path = out / "oof_predictions.parquet"
    require(result_path.is_file(), "missing result.json")
    require(oof_path.is_file(), "missing oof_predictions.parquet")
    require((out / "base.pth").is_file(), "missing base.pth")
    require((out / "readout.pth").is_file(), "missing readout.pth")
    result = json.loads(result_path.read_text())
    cfg = result.get("config", {})
    identity = (result.get("budget", cfg.get("budget")),
                result.get("seed", cfg.get("seed")),
                result.get("fold", cfg.get("fold")))
    require(identity == (budget, seed, fold), "result identity does not match task")
    p = BudgetProtocol(budget, seed, fold, root=assets)
    hold = set(p.outer_hold_ids())
    oof = pd.read_parquet(oof_path)
    require(len(oof) == len(hold), "OOF row count differs from outer holdout")
    require(oof["id"].is_unique and set(oof["id"]) == hold, "OOF IDs differ from outer holdout")
    cols = [f"{kind}_{d}" for kind in ("y", "raw") for d in "VAD"]
    require(all(c in oof.columns for c in cols), "OOF metric columns missing")
    y = oof[[f"y_{d}" for d in "VAD"]].to_numpy()
    raw = oof[[f"raw_{d}" for d in "VAD"]].to_numpy()
    require(np.isfinite(y).all() and np.isfinite(raw).all(), "OOF contains non-finite values")
    require(np.all((y >= 0) & (y <= 1)) and np.all((raw >= 0) & (raw <= 1)),
            "OOF values outside [0,1]")
    recomputed = metrics(y, raw)
    for key in ("mae", "ccc", "pearson", "srcc", "r2"):
        require(np.isfinite(result["metrics"][key]), "result metric is not finite")
        require(abs(float(result["metrics"][key]) - float(recomputed[key])) <= 1e-5,
                f"result metric mismatch: {key}")


def validate_teacher(target: Path, assets: Path, budget: int, seed: int, fold: int):
    target = Path(target)
    require(target.is_file(), "missing teacher probability NPZ")
    require(target.with_suffix(".json").is_file(), "missing teacher identity JSON")
    p = BudgetProtocol(budget, seed, fold, root=assets)
    with np.load(target, allow_pickle=True) as z:
        require(list(z["u_ids"]) == p.load_u_ids(), "teacher unlabeled IDs differ from protocol")
        q = np.asarray(z["u_probs"], dtype=np.float64)
        u = np.asarray(z["u_pred"], dtype=np.float64)
        train_ids = list(z["train_ids"])
        hold_ids = list(z["hold_ids"])
    require(q.shape == (6000, 3, 20), "teacher probability shape differs")
    require(np.isfinite(q).all() and (q >= 0).all(), "teacher probabilities invalid")
    require(np.allclose(q.sum(-1), 1.0, atol=1e-5), "teacher probabilities do not sum to one")
    require(u.shape == (6000, 3) and np.isfinite(u).all(), "teacher values invalid")
    train, _ = p.student_unit()
    require(train_ids == list(train["id"]), "single teacher did not use the full outer training set")
    require(not hold_ids, "single teacher unexpectedly has an evaluation holdout")


def validate_repair_record(output: Path):
    output = Path(output)
    rec = json.loads((output / "repair_comparison.json").read_text())
    require(rec.get("target_sha256"), "repair record lacks target hash")
    require(rec.get("oof_sha256"), "repair record lacks OOF hash")
    require(all(np.isfinite(float(rec["after"][k])) for k in ("mae", "ccc", "pearson", "srcc", "r2")),
            "repair metrics invalid")
