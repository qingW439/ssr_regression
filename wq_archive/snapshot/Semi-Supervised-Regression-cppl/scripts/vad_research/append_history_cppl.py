"""Append one CPPL run line to the shared auto_search run_history.jsonl."""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
from datetime import datetime, timezone, timedelta
from pathlib import Path

HISTORY = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
               "outputs/auto_search/run_history.jsonl")
CST = timezone(timedelta(hours=8))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("gate0", "pilot"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--exit-code", type=int, required=True)
    ap.add_argument("--gpu-seconds", type=float, default=0.0)
    ap.add_argument("--command", default="")
    a = ap.parse_args()
    if not a.command:
        if a.phase == "gate0":
            a.command = ("/root/autodl-tmp/rankup_project/envs/rankup/bin/python "
                         "scripts/vad_research/cppl_gate0.py "
                         "--out-dir outputs/cppl/gate0 --device cuda")
        else:
            a.command = ("/root/autodl-tmp/rankup_project/envs/rankup/bin/python "
                         "scripts/vad_research/train_cppl_fold.py "
                         "--out-dir outputs/cppl/seed0_fold0 --device cuda")
    out = a.out_dir.resolve()
    if a.phase == "gate0":
        rec = json.loads((out / "gate0.json").read_text())
        metrics = {
            "decision": rec["decision"], "checks": rec["checks"],
            "writer_ridge_macro_ccc": rec["writer_ridge_macro_ccc"],
            "writer_ridge_per_dim_ccc": {
                k: v["ccc"] for k, v in rec["ridge_5fold_cv"]["writer"].items()},
            "writer_reader_corr": rec["writer_reader_corr"],
            "writer_reader_mad_1_5": rec["writer_reader_mad_1_5"],
            "teacher_pred_std": rec["teacher"]["pred_std"],
            "teacher_last_l1": rec["teacher"]["last_l1"],
            "gradient_ratio": rec["gradient_ratio"]["ratio"],
        }
        status = "gate0_go" if rec["decision"] == "GO_GATE0" else "no_go"
        run_id = "R20261106-RESEARCH0012-CPPL-GATE0"
        artifacts = [str(out / "gate0.json"), rec["teacher_preds_path"],
                     str(out / "run_config.json")]
        cfg_hash = rec["prereg_sha256"]
        extra = {"prereg_sha256": rec["prereg_sha256"],
                 "gate0_script_sha256": rec["script_sha256"],
                 "base_ckpt": rec["base_ckpt"],
                 "base_ckpt_sha256": rec["base_ckpt_sha256"],
                 "data_sha256": rec["data_sha256"]}
    else:
        rec = json.loads((out / "cppl_metrics.json").read_text())
        metrics = {
            "decision": rec["decision"], "checks": rec["checks"],
            "student_raw": {
                k: {m: rec["result"]["raw"][k][m] for m in
                    ("macro_mae", "macro_pearson", "macro_ccc", "macro_r2")}
                for k in ("ctrl", "mtl", "cppl", "shuf")},
            "student_final": {
                k: {m: rec["result"]["final"][k][m] for m in
                    ("macro_mae", "macro_pearson", "macro_ccc", "macro_r2")}
                for k in ("ctrl", "mtl", "cppl", "shuf")},
            "deltas": {k: {m: v for m, v in dd.items()
                           if m in ("d_mae", "d_ccc", "d_r2", "d_pearson")}
                       for k, dd in rec["deltas"].items()},
            "paired_bootstrap": rec["paired_bootstrap"],
            "train_loss_last": rec["train_loss_last"],
        }
        status = "go_candidate" if rec["decision"] == "GO_CANDIDATE" else "no_go"
        run_id = "R20261106-RESEARCH0012-CPPL-PILOT"
        artifacts = [str(out / "cppl_metrics.json"),
                     str(out / "oof_predictions.parquet"),
                     str(out / "run_config.json"),
                     str(out / "history_payload.json")]
        cfg_hash = rec["prereg_sha256"]
        extra = {"prereg_sha256": rec["prereg_sha256"],
                 "base_ckpt": rec["base_ckpt"],
                 "base_ckpt_sha256": rec["base_ckpt_sha256"],
                 "script_sha256": rec["script_sha256"],
                 "gate0_teacher_preds_sha256": rec["gate0"]["teacher_preds_sha256"]}

    ts = datetime.now(CST).isoformat(timespec="seconds")
    line = {
        "run_id": run_id, "task_id": "RESEARCH_0012",
        "candidate": "CPPL (Cross-Perspective Pseudo-Labeling)",
        "info_source": "EmoBank writer-perspective V/A/D on the same 400 fit sentences "
                       "(auxiliary) + frozen writer teacher distillation on 7562 unlabeled texts; "
                       "official reader VAD remains the only evaluation target",
        "level": f"seed0_fold0_{a.phase}", "status": status,
        "exit_code": a.exit_code, "ts": ts,
        "command": a.command, "config_hash": cfg_hash,
        "metrics": metrics, "artifacts": artifacts,
        "gpu_seconds": a.gpu_seconds, "host": socket.gethostname(),
        "worktree": "/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-cppl",
        "branch": "m1/cppl",
        **extra,
    }
    with open(HISTORY, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    lines = HISTORY.read_text(encoding="utf-8").splitlines()
    print(json.dumps({"appended": run_id, "status": status,
                      "lines_after_append": len(lines),
                      "sha256_after_append": sha256_file(HISTORY)}, indent=2))


if __name__ == "__main__":
    main()
