#!/usr/bin/env python3
"""Run the 38 missing M1 baseline units sequentially, resumable.

No TEST, no DEV selection. Reuses the 7 verified units only after OOF validation.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/rankup_project")
R = ROOT / "Semi-Supervised-Regression-rankup-m1"
COMP2 = ROOT / "Semi-Supervised-Regression-comp2"
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
MANIFEST = ROOT / "m1_baseline_run_manifest.json"
PROTOCOL = ROOT / "m1_baseline_protocol_lock.json"
STATUS = ROOT / "m1_baseline_run_status.json"
LOG = ROOT / "m1_baseline_runner.log"


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_json(p):
    return json.loads(Path(p).read_text())


def write_status(obj):
    STATUS.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def validate_oof(task, require_base):
    p = Path(task["oof"])
    if not p.exists():
        return False, "missing_oof"
    try:
        d = pd.read_parquet(p)
    except Exception as e:
        return False, f"parquet_error:{e}"
    if len(d) != 100:
        return False, f"n={len(d)}"
    cols = {"id", "y_V", "y_A", "y_D", "raw_V", "raw_A", "raw_D"}
    if not cols.issubset(d.columns):
        return False, f"cols={list(d.columns)}"
    man = load_json(task["manifest"])
    hold = set(man["fold_ids"][str(task["fold"])])
    if set(d["id"].astype(str)) != hold:
        return False, "id_mismatch"
    vals = d[["raw_V", "raw_A", "raw_D"]].to_numpy()
    if not np.isfinite(vals).all():
        return False, "nonfinite"
    if require_base and not Path(task["base_ckpt"]).exists():
        return False, "missing_base"
    return True, "ok"


def archive_nonempty(p):
    p = Path(p)
    if p.exists() and any(p.iterdir()):
        dst = p.with_name(p.name + time.strftime("_retry_%Y%m%d_%H%M%S"))
        shutil.move(str(p), str(dst))
        log(f"archived {p} -> {dst}")


def run(cmd, cwd, log_path, timeout=None):
    log("RUN " + " ".join(str(x) for x in cmd))
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("\n$ " + " ".join(str(x) for x in cmd) + "\n")
        f.flush()
        rc = subprocess.run([str(x) for x in cmd], cwd=str(cwd), stdout=f,
                            stderr=subprocess.STDOUT, timeout=timeout).returncode
    return rc, time.time() - t0


def train_one(task, attempt):
    out = Path(task["out_dir"])
    archive_nonempty(out)
    out.mkdir(parents=True, exist_ok=True)
    unit_log = out.parent / (out.name + ".train.log")
    trainer = Path(task["trainer"])
    cmd = [sys.executable, str(trainer),
           "--fold", task["fold"], "--data-seed", task["seed"], "--arm", task["arm"],
           "--manifest", task["manifest"], "--out-dir", str(out),
           "--steps", 3200, "--batch-size", 16, "--lr", 1e-5,
           "--weight-decay", 5e-4, "--layer-decay", 0.75,
           "--arc-weight", 0.2, "--arc-ulb-weight", 1.0,
           "--strong-view", "mask", "--device", "cuda"]
    if task["method"] == "R_full":
        cmd += ["--rda", "--rda-refine-iter", 1024, "--rda-weight", 1.0,
                "--unsup-warm-up", 0.4]
    rc, sec = run(cmd, R, unit_log, timeout=3 * 3600)
    if rc != 0:
        return False, f"train_rc={rc}", sec
    if not (out / "base.pth").exists():
        return False, "missing_base_after_train", sec
    return True, "ok", sec


def readout_one(task, attempt):
    out = Path(task["out_dir"])
    ro = out / "sup96"
    archive_nonempty(ro)
    ro.mkdir(parents=True, exist_ok=True)
    unit_log = out.parent / (out.name + ".readout.log")
    cmd = [sys.executable, str(COMP2 / "scripts/vad_research/train_oof_fold.py"),
           "--fold", task["fold"],
           "--data-seed", task["seed"],
           "--manifest", task["manifest"],
           "--data-root", str(DATA),
           "--pretrain-path", str(UVR),
           "--out-dir", str(ro),
           "--p1-epochs", "0",
           "--jacf-steps", "96",
           "--batch-size", "16",
           "--ulb-batch-size", "64",
           "--eval-batch-size", "32",
           "--lr-p1", "2e-5",
           "--lr-jacf", "5e-6",
           "--weight-decay", "0.01",
           "--lambda-u", "0",
           "--init-ckpt", str(out / "base.pth"),
           "--device", "cuda"]
    rc, sec = run(cmd, COMP2, unit_log, timeout=3600)
    if rc != 0:
        return False, f"readout_rc={rc}", sec
    return True, "ok", sec


def main():
    manifest = load_json(MANIFEST)
    protocol = load_json(PROTOCOL)
    status = {"protocol_hash": protocol["protocol_hash"], "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "tasks": {}, "counts": {}}
    if STATUS.exists():
        old = load_json(STATUS)
        if old.get("protocol_hash") == protocol["protocol_hash"]:
            status = old
    pending = [t for t in manifest["tasks"] if t["status"] == "PENDING"]
    log(f"start pending={len(pending)} reuse={manifest['counts']['reuse']}")

    # Validate reusable units first; do not retrain them.
    for t in manifest["tasks"]:
        if t["status"] != "REUSE":
            continue
        ok, why = validate_oof(t, require_base=False)
        status["tasks"][t["task_id"]] = {"status": "REUSE_VERIFIED" if ok else "REUSE_INVALID",
                                         "reason": why, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        if not ok:
            t["status"] = "PENDING"
            pending.append(t)
        log(f"REUSE {t['task_id']} {why}")
        write_status(status)

    for t in pending:
        tid = t["task_id"]
        if status["tasks"].get(tid, {}).get("status") == "COMPLETED":
            ok, why = validate_oof(t, require_base=True)
            if ok:
                continue
        ok, why = validate_oof(t, require_base=True)
        if ok:
            status["tasks"][tid] = {"status": "COMPLETED", "reason": "already_valid",
                                    "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            write_status(status)
            log(f"SKIP {tid} already valid")
            continue
        started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        status["tasks"][tid] = {"status": "RUNNING", "started": started}
        write_status(status)
        last = None
        for attempt in (1, 2, 3):
            try:
                ok1, why1, sec1 = train_one(t, attempt)
                if ok1:
                    ok2, why2, sec2 = readout_one(t, attempt)
                else:
                    ok2, why2, sec2 = False, "train_failed", 0.0
                okv, whyv = validate_oof(t, require_base=True) if ok2 else (False, why2)
                if okv:
                    status["tasks"][tid] = {
                        "status": "COMPLETED", "reason": "ok", "attempt": attempt,
                        "train_sec": round(sec1, 1), "readout_sec": round(sec2, 1),
                        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                    write_status(status)
                    log(f"DONE {tid} attempt={attempt} train={sec1/60:.1f}m readout={sec2/60:.1f}m")
                    last = None
                    break
                last = f"{why1}/{why2}/{whyv}"
                log(f"FAIL {tid} attempt={attempt}: {last}")
            except Exception as e:
                last = f"exception:{e}"
                log(f"FAIL {tid} attempt={attempt}: {last}")
            time.sleep(10)
        if last is not None:
            status["tasks"][tid] = {"status": "FAILED", "reason": last,
                                    "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            write_status(status)
            log(f"GAVE_UP {tid}: {last}")

    counts = {}
    for v in status["tasks"].values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    status["counts"] = counts
    status["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_status(status)
    log("FINAL " + json.dumps(counts))


if __name__ == "__main__":
    main()


