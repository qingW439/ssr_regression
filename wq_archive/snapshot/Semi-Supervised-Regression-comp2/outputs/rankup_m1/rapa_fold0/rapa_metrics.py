#!/usr/bin/env python3
"""Compute RAPA seed0/fold0 pilot metrics from the three readout prediction files."""
from __future__ import annotations
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

OUT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/rankup_m1/rapa_fold0")
DIMS = ["V", "A", "D"]
B2_REF = 0.151864639

def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    mae = np.abs(p - y).mean() * 4
    pear = np.corrcoef(p, y)[0, 1]
    cov = ((p - p.mean()) * (y - y.mean())).mean()
    ccc = 2 * cov / (p.var() + y.var() + (p.mean() - y.mean()) ** 2 + 1e-12)
    r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return dict(mae=float(mae), pearson=float(pear), ccc=float(ccc), r2=float(r2),
                sd_ratio=float(p.std(ddof=0) / (y.std(ddof=0) + 1e-12)),
                bias=float((p - y).mean() * 4))

def eval_arm(y, p):
    per = {d: metrics(y[:, j], p[:, j]) for j, d in enumerate(DIMS)}
    macro = {k: float(np.mean([per[d][k] for d in DIMS])) for k in per["V"]}
    return dict(macro=macro, per_dim=per, min_per_dim_r2=float(min(per[d]["r2"] for d in DIMS)))

def boot(y, pa, pb, n=10000, seed=20261123):
    rng = np.random.default_rng(seed)
    nrow = len(y)
    d_mae = np.abs(pa - y).mean(1) - np.abs(pb - y).mean(1)
    finite = np.isfinite(d_mae)
    ds = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, finite.sum(), finite.sum())
        ds[i] = d_mae[finite][idx].mean() * 4
    return dict(mean=float(d_mae[finite].mean() * 4), ci95=[float(np.quantile(ds, .025)), float(np.quantile(ds, .975))],
                p_boot=float(2 * min((ds <= 0).mean(), (ds >= 0).mean())),
                improved=int((d_mae[finite] < 0).sum()), worsened=int((d_mae[finite] > 0).sum()),
                sign_p=float(binomtest(int((d_mae[finite] < 0).sum()), int(finite.sum()), 0.5).pvalue))

def macro_delta(ya, pa, yb, pb):
    return float(np.mean([np.abs(pa[:, j] - ya[:, j]).mean() - np.abs(pb[:, j] - yb[:, j]).mean() for j in range(3)]) * 4)

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    arms = ["orig", "rapa", "rand"]
    data = {}
    for a in arms:
        p = OUT / a / "readout" / "oof_predictions.parquet"
        if not p.is_file():
            raise FileNotFoundError(p)
        data[a] = pd.read_parquet(p).sort_values("id").reset_index(drop=True)
    ids = data["orig"]["id"].tolist()
    for a in arms:
        if data[a]["id"].tolist() != ids:
            raise ValueError(f"id order mismatch {a}")
    Y = data["orig"][["y_V", "y_A", "y_D"]].to_numpy(float)
    results = {}
    for a in arms:
        for stage in ["raw", "vrr"]:
            P = data[a][[f"{stage}_{d}" for d in DIMS]].to_numpy(float)
            results[f"{a}_{stage}"] = eval_arm(Y, P)
    # prediction table
    pred = pd.DataFrame({"id": ids, "fold": data["orig"]["fold"].to_numpy()})
    for a in arms:
        for stage in ["raw", "vrr"]:
            for d in DIMS:
                pred[f"{a}_{stage}_{d}"] = data[a][f"{stage}_{d}"].to_numpy(float)
    pred.to_parquet(OUT / "RAPA_predictions.parquet", index=False)
    comparisons = {}
    for a, b in [("rapa", "orig"), ("rapa", "rand"), ("rand", "orig")]:
        pa = data[a][["raw_" + d for d in DIMS]].to_numpy(float)
        pb = data[b][["raw_" + d for d in DIMS]].to_numpy(float)
        comparisons[f"{a}_vs_{b}"] = dict(
            delta_mae=macro_delta(Y, pa, Y, pb),
            bootstrap=boot(np.repeat(Y, 1, axis=0), pa, pb),
            delta_pearson=float(results[f"{a}_raw"]["macro"]["pearson"] - results[f"{b}_raw"]["macro"]["pearson"]),
            delta_ccc=float(results[f"{a}_raw"]["macro"]["ccc"] - results[f"{b}_raw"]["macro"]["ccc"]),
            delta_r2=float(results[f"{a}_raw"]["macro"]["r2"] - results[f"{b}_raw"]["macro"]["r2"]),
        )
    r_orig = results["orig_raw"]["macro"]; r_rapa = results["rapa_raw"]["macro"]; r_rand = results["rand_raw"]["macro"]
    c = comparisons["rapa_vs_orig"]
    primary_mae = c["delta_mae"] <= -0.0020
    primary_pear = (c["delta_pearson"] >= 0.0050 and results["rapa_raw"]["min_per_dim_r2"] >= -0.10)
    guard = r_rapa["mae"] <= B2_REF + 0.0020
    neg = comparisons["rapa_vs_rand"]
    neg_specific = (neg["delta_mae"] <= -0.0010 or neg["delta_ccc"] >= 0.0030)
    status = "GO_CANDIDATE" if ((primary_mae or primary_pear) and guard and neg_specific) else "NO-GO"
    cfg = dict(
        gate0=json.loads((OUT / "gate0.json").read_text())["thresholds"],
        gate0_hashes=json.loads((OUT / "gate0.json").read_text())["hashes"],
        aug_sha256=sha256_file(OUT / "rapa_aug.jsonl"),
        train_script_sha256=sha256_file(Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/scripts/vad_research/train_rapa.py")),
        readout_script_sha256=sha256_file(Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/scripts/vad_research/readout_rapa.py")),
        arm_configs={a: json.loads((OUT / a / "run_config.json").read_text()) for a in arms},
        data=dict(n_train=400, n_rapa=602, n_rand=602, fold=0, seed=0),
    )
    config_hash = "sha256:" + hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
    result = dict(
        task_id="RESEARCH_0023", candidate="RAPA (Retrieval-based Affect-Preserving Augmentation)",
        status=status, level="seed0_fold0_pilot", config_hash=config_hash,
        metrics={k: v for k, v in results.items()},
        comparisons=comparisons,
        gates=dict(primary_delta_mae=primary_mae, primary_delta_pearson=primary_pear,
                   guardrail_vs_B2=guard, negative_control_specific=neg_specific,
                   b2_fold0_reference=B2_REF,
                   delta_mae_threshold=-0.0020, delta_pearson_threshold=0.0050,
                   min_r2_threshold=-0.10, negative_delta_mae_threshold=-0.0010,
                   negative_delta_ccc_threshold=0.0030),
        data=dict(n_fold0=len(ids), n_train=400, n_rapa=602, n_rand=602,
                  unlabeled_pool=7562, fold=0, seed=0),
        remote_artifacts=[str(OUT / x) for x in [
            "gate0.json", "rapa_aug.jsonl", "RAPA_metrics.json", "RAPA_predictions.parquet",
            "orig/base.pth", "orig/readout/oof_predictions.parquet",
            "rapa/base.pth", "rapa/readout/oof_predictions.parquet",
            "rand/base.pth", "rand/readout/oof_predictions.parquet"]],
        label_isolation=dict(holdout_labels_used_in_fit=False, holdout_text_used_in_retrieval=False,
                             dev_read=False, test_read=False, unlabeled_labels_used=False),
    )
    (OUT / "RAPA_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("STATUS", status)

if __name__ == "__main__":
    main()
