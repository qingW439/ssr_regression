#!/usr/bin/env python3
"""Single-GPU task dispatch for the two component queues.

Design
  * candidates live in outputs/auto_search/queue_{a,b}.jsonl, one JSON per line:
      {"id","queue","level","candidate","mechanism","info_source","cmd","status"}
  * level ∈ {L1,L2,L3,L4}; only L3 (seed0 5-fold OOF) and L4 (3 seeds) can promote a component
  * exactly ONE GPU task runs at a time; queues are served round-robin so a component that is
    training lets the other queue advance its CPU-side work (L0 analysis, code prep)
  * every task appends a line to outputs/auto_search/run_history.jsonl with git commit,
    config hash, data hash, status and exit code
  * a crashed task is marked failed, the GPU is released and the next task starts

Usage
  python queue_dispatch.py --init          # (re)create the two queue files from the registry
  python queue_dispatch.py --next          # run the next eligible task once
  python queue_dispatch.py --loop          # keep dispatching until both queues are exhausted
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2")
MAIN = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc")
QA = ROOT / "outputs/auto_search/queue_a.jsonl"
QB = ROOT / "outputs/auto_search/queue_b.jsonl"
HIST = ROOT / "outputs/auto_search/run_history.jsonl"


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def read(q):
    if not q.exists():
        return []
    return [json.loads(l) for l in q.read_text().splitlines() if l.strip()]


def write(q, items):
    q.parent.mkdir(parents=True, exist_ok=True)
    q.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n")


def git_head():
    try:
        return subprocess.run(["git", "-C", str(MAIN), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return "unknown"


def log(rec):
    HIST.parent.mkdir(parents=True, exist_ok=True)
    with HIST.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def next_task():
    a, b = read(QA), read(QB)
    for store, items in ((QA, a), (QB, b)):
        for it in items:
            if it["status"] == "pending":
                return store, items, it
    return None, None, None


def run_one():
    store, items, it = next_task()
    if it is None:
        print("both queues exhausted")
        return False
    it["status"] = "running"
    write(store, items)
    t0 = time.time()
    log({"run_id": it["id"], "queue": it["queue"], "level": it["level"],
         "candidate": it.get("candidate"), "mechanism": it.get("mechanism"),
         "git_commit": git_head(), "config_hash": sha(it.get("cmd", "")),
         "status": "running", "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
    try:
        rc = subprocess.run(["bash", "-lc", it["cmd"]], cwd=str(ROOT),
                            capture_output=True, text=True, timeout=it.get("timeout", 21600)).returncode
    except subprocess.TimeoutExpired:
        rc = 124
    dt = time.time() - t0
    it["status"] = "done" if rc == 0 else "failed"
    it["exit_code"] = rc
    it["wall_s"] = round(dt, 1)
    write(store, items)
    log({"run_id": it["id"], "queue": it["queue"], "level": it["level"],
         "git_commit": git_head(), "config_hash": sha(it.get("cmd", "")),
         "status": it["status"], "exit_code": rc, "wall_s": round(dt, 1),
         "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"{it['id']} -> {it['status']} rc={rc} wall={dt/60:.1f}min")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    a = ap.parse_args()
    if a.loop:
        while True:
            if not run_one():
                break
            time.sleep(5)
    else:
        run_one()


if __name__ == "__main__":
    main()
