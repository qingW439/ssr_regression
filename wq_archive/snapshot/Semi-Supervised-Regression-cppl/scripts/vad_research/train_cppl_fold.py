"""RESEARCH_0012 CPPL bounded seed0/fold0 pilot.

Four arms share one base checkpoint, one 96-step recipe, one labeled batch order
and one unlabeled batch order:
  ctrl : reader-only (matched pure-supervision control)
  mtl  : reader + 0.5 * writer-label loss (writer-label-only control)
  cppl : mtl + 0.5 * frozen-writer-teacher distillation on unlabeled text
  shuf : same as cppl, teacher targets row-permuted (negative control)

No DEV/TEST.  The 100 holdout reader labels are used only after predictions are
frozen.  No holdout writer label is read.  No checkpoint is saved.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-cppl")))
from cppl_common import (  # noqa
    BASE_CKPT, COMP2, DIMS, PREREG, PRETRAIN, WORK, ccc, load_split,
    load_writer_train, predict_reader, sha256_file, train_student,
)

ARMS = ("ctrl", "mtl", "cppl", "shuf")


def fast_macro(y, p):
    mae, pear, cc, r2 = [], [], [], []
    for j in range(3):
        yt = y[:, j] * 4.0 + 1.0
        yp = p[:, j] * 4.0 + 1.0
        mae.append(np.mean(np.abs(yp - yt)))
        pear.append(np.corrcoef(yt, yp)[0, 1])
        cc.append(ccc(yt, yp))
        r2.append(1.0 - np.sum((yp - yt) ** 2) / np.sum((yt - yt.mean()) ** 2))
    return float(np.mean(mae)), float(np.mean(pear)), float(np.mean(cc)), float(np.mean(r2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate0-dir", type=Path,
                    default=WORK / "outputs/cppl/gate0")
    ap.add_argument("--out-dir", type=Path,
                    default=WORK / "outputs/cppl/seed0_fold0")
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"[start] {pd.Timestamp.now(tz='Asia/Shanghai').isoformat()}", flush=True)

    g0 = json.loads((a.gate0_dir / "gate0.json").read_text())
    if g0["decision"] != "GO_GATE0":
        raise RuntimeError("Gate 0 did not pass; pilot must not run")
    t_path = Path(g0["teacher_preds_path"])
    if sha256_file(t_path) != g0["teacher_preds_sha256"]:
        raise RuntimeError("teacher prediction hash mismatch")
    t_pred = np.load(t_path).astype(np.float64)
    print(f"[gate0] loaded teacher targets {t_pred.shape}", flush=True)

    d = load_split(0)
    train_ids, hold_ids = d["train_ids"], d["hold_ids"]
    y_reader = d["y_train_reader"]
    y_writer = load_writer_train(train_ids)
    tok = AutoTokenizer.from_pretrained(str(PRETRAIN), local_files_only=True,
                                        use_fast=True)
    if len(t_pred) != len(d["ul_texts"]):
        raise RuntimeError("teacher target rows do not match unlabeled corpus")

    rng = np.random.default_rng(20261106)
    shuf_t = t_pred[rng.permutation(len(t_pred))]

    models, losses = {}, {}
    for arm in ARMS:
        alpha_w = 0.0 if arm == "ctrl" else 0.5
        lam_u = 0.5 if arm in ("cppl", "shuf") else 0.0
        targets = t_pred if arm == "cppl" else shuf_t if arm == "shuf" else t_pred
        model, last = train_student(
            arm, train_ids, d["train_texts"], y_reader, y_writer,
            d["ul_texts"], targets, tok, dev, steps=a.steps,
            alpha_writer=alpha_w, lam_unlabeled=lam_u)
        models[arm] = model
        losses[arm] = last
        print(f"[arm {arm}] alpha_w={alpha_w} lam_u={lam_u} loss={last}", flush=True)

    raw = {arm: predict_reader(models[arm], hold_ids, d["hold_texts"], tok, dev)
           for arm in ARMS}

    sys.path.insert(0, str(COMP2))
    from scripts.emobank.train_emobank_supervised import metric_report  # noqa

    def metrics(yy, pp):
        m = metric_report(yy, pp)
        return {
            "macro_mae": float(m["macro_mae_original_scale"]),
            "macro_pearson": float(np.mean([m[dd]["pearson"] for dd in DIMS])),
            "macro_ccc": float(np.mean([m[dd]["ccc"] for dd in DIMS])),
            "macro_r2": float(np.mean([m[dd]["r2"] for dd in DIMS])),
            "per_dim": {dd: {k: float(m[dd][k]) for k in
                             ("mae", "pearson", "ccc", "r2")} for dd in DIMS},
            "pred_std": {dd: float(pp[:, j].std()) for j, dd in enumerate(DIMS)},
            "true_std": {dd: float(yy[:, j].std()) for j, dd in enumerate(DIMS)},
            "sd_ratio": {dd: float(pp[:, j].std() / max(yy[:, j].std(), 1e-12))
                         for j, dd in enumerate(DIMS)},
            "mean_bias": {dd: float((pp[:, j] - yy[:, j]).mean())
                          for j, dd in enumerate(DIMS)},
            "out_of_range_count": int(m["out_of_range_count"]),
        }

    y_hold = d["y_hold_reader"]
    result = {"raw": {}, "final": {}}
    for arm in ARMS:
        result["raw"][arm] = metrics(y_hold, raw[arm])
        result["final"][arm] = metrics(y_hold, raw[arm])  # no post-processing

    def delta(a_arm, b_arm):
        A, B = result["final"][a_arm], result["final"][b_arm]
        return {
            "d_mae": A["macro_mae"] - B["macro_mae"],
            "d_ccc": A["macro_ccc"] - B["macro_ccc"],
            "d_r2": A["macro_r2"] - B["macro_r2"],
            "d_pearson": A["macro_pearson"] - B["macro_pearson"],
            "per_dim_mae": {dd: A["per_dim"][dd]["mae"] - B["per_dim"][dd]["mae"]
                            for dd in DIMS},
            "per_dim_ccc": {dd: A["per_dim"][dd]["ccc"] - B["per_dim"][dd]["ccc"]
                            for dd in DIMS},
        }

    deltas = {
        "cppl_minus_ctrl": delta("cppl", "ctrl"),
        "cppl_minus_mtl": delta("cppl", "mtl"),
        "cppl_minus_shuf": delta("cppl", "shuf"),
        "mtl_minus_ctrl": delta("mtl", "ctrl"),
        "shuf_minus_mtl": delta("shuf", "mtl"),
    }

    # paired bootstrap over the 100 holdout rows (report only)
    idxs = np.random.default_rng(20261106).integers(0, len(hold_ids),
                                                    size=(a.bootstrap, len(hold_ids)))
    boot = {}
    for name, aa, bb in (("cppl_minus_ctrl", "cppl", "ctrl"),
                         ("cppl_minus_mtl", "cppl", "mtl"),
                         ("cppl_minus_shuf", "cppl", "shuf")):
        dm, dc, dr = [], [], []
        for ix in idxs:
            yb = y_hold[ix]
            ma, pa, ca, ra = fast_macro(yb, raw[aa][ix])
            mb, pb, cb, rb = fast_macro(yb, raw[bb][ix])
            dm.append(ma - mb)
            dc.append(ca - cb)
            dr.append(ra - rb)
        boot[name] = {
            "d_mae": {"mean": float(np.mean(dm)),
                      "ci95": [float(np.percentile(dm, 2.5)),
                               float(np.percentile(dm, 97.5))]},
            "d_ccc": {"mean": float(np.mean(dc)),
                      "ci95": [float(np.percentile(dc, 2.5)),
                               float(np.percentile(dc, 97.5))]},
            "d_r2": {"mean": float(np.mean(dr)),
                     "ci95": [float(np.percentile(dr, 2.5)),
                              float(np.percentile(dr, 97.5))]},
        }

    sd_drop = {dd: result["final"]["ctrl"]["sd_ratio"][dd]
                   - result["final"]["cppl"]["sd_ratio"][dd] for dd in DIMS}
    ddl = deltas
    checks = {
        "P1_cppl_ctrl_mae_le_-0.0020": bool(ddl["cppl_minus_ctrl"]["d_mae"] <= -0.0020),
        "P2_cppl_ctrl_ccc_ge_+0.0050": bool(ddl["cppl_minus_ctrl"]["d_ccc"] >= 0.0050),
        "P3_cppl_mtl_unlabeled_specific": bool(
            ddl["cppl_minus_mtl"]["d_mae"] <= -0.0010
            or ddl["cppl_minus_mtl"]["d_ccc"] >= 0.0030),
        "P4_cppl_shuf_specific": bool(
            ddl["cppl_minus_shuf"]["d_mae"] <= -0.0010
            or ddl["cppl_minus_shuf"]["d_ccc"] >= 0.0030),
        "P5_no_dim_r2_below_-0.10": bool(all(
            result["final"]["cppl"]["per_dim"][dd]["r2"] >= -0.10 for dd in DIMS)),
        "P6_no_sd_ratio_drop_gt_0.03": bool(all(sd_drop[dd] <= 0.03 for dd in DIMS)),
    }
    decision = "GO_CANDIDATE" if all(checks.values()) else "NO-GO"

    df = pd.DataFrame({"id": hold_ids, "fold": 0})
    for j, dd in enumerate(DIMS):
        df[f"y_{dd}"] = y_hold[:, j]
        for arm in ARMS:
            df[f"raw_{arm}_{dd}"] = raw[arm][:, j]
            df[f"final_{arm}_{dd}"] = raw[arm][:, j]
    df.to_parquet(out / "oof_predictions.parquet", index=False)

    res = {
        "candidate": "CPPL (Cross-Perspective Pseudo-Labeling)",
        "task_id": "RESEARCH_0012",
        "level": "seed0_fold0_pilot",
        "decision": decision,
        "checks": checks,
        "arms": {
            "ctrl": "reader-only 96-step matched pure-supervision control",
            "mtl": "reader + 0.5 * writer-label L1, no unlabeled term",
            "cppl": "mtl + 0.5 * frozen-writer-teacher distillation on unlabeled",
            "shuf": "cppl with teacher targets row-permuted (20261106)",
        },
        "weights": {"alpha_writer": 0.5, "lambda_unlabeled": 0.5},
        "result": result, "deltas": deltas, "paired_bootstrap": boot,
        "sd_ratio_drop_vs_ctrl": sd_drop,
        "train_loss_last": losses,
        "steps": a.steps, "bootstrap_B": a.bootstrap,
        "gate0": {"decision": g0["decision"], "checks": g0["checks"],
                  "teacher_preds_sha256": g0["teacher_preds_sha256"],
                  "gradient_ratio": g0["gradient_ratio"]},
        "prereg_path": str(PREREG), "prereg_sha256": sha256_file(PREREG),
        "script_sha256": sha256_file(Path(__file__)),
        "base_ckpt": str(BASE_CKPT), "base_ckpt_sha256": sha256_file(BASE_CKPT),
        "train_ids_sha256": __import__("hashlib").sha256(
            "\n".join(train_ids).encode()).hexdigest(),
        "holdout_ids_sha256": __import__("hashlib").sha256(
            "\n".join(hold_ids).encode()).hexdigest(),
        "label_isolation": {
            "fit_n": 400, "holdout_n": 100,
            "holdout_reader_labels_used_in_fitting": False,
            "holdout_reader_labels_used_for_metrics_only": True,
            "holdout_writer_labels_read": False,
            "unlabeled_hidden_labels_read": False,
            "dev_read": False, "test_read": False,
        },
        "checkpoint_saved": False,
    }
    (out / "cppl_metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "run_config.json").write_text(json.dumps(vars(a), indent=2,
                                                    default=str) + "\n")
    payload = {
        "config_hash": sha256_file(PREREG),
        "prereg_sha256": sha256_file(PREREG),
        "script_sha256": sha256_file(Path(__file__)),
        "metrics": {
            "raw": {k: result["raw"][k] for k in ARMS},
            "final": {k: result["final"][k] for k in ARMS},
            "deltas": deltas, "paired_bootstrap": boot,
            "checks": checks, "train_loss_last": losses,
        },
        "gate1_decision": decision,
    }
    (out / "history_payload.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "decision": decision, "checks": checks,
        "final": {k: {m: result["final"][k][m]
                      for m in ("macro_mae", "macro_ccc", "macro_r2")}
                  for k in ARMS},
        "deltas": {k: {m: v for m, v in dd.items()
                       if m in ("d_mae", "d_ccc", "d_r2")}
                   for k, dd in deltas.items()},
    }, indent=2))
    print("DONE", out)


if __name__ == "__main__":
    main()
