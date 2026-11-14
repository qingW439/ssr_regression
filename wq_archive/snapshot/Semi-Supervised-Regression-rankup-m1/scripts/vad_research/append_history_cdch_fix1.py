#!/usr/bin/env python3
"""Append the CDCH_FIX1 record to the shared run_history.jsonl under flock."""
import fcntl
import hashlib
import json
import sys
from pathlib import Path

HIST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/"
            "outputs/auto_search/run_history.jsonl")
LOCK = HIST.with_name(HIST.name + ".lock")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    rec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            before = HIST.read_text(encoding="utf-8").splitlines() if HIST.is_file() else []
            for line in before:
                row = json.loads(line)
                if row.get("run_id") == rec["run_id"]:
                    raise SystemExit(f"duplicate run_id {rec['run_id']}")
            with open(HIST, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            after = HIST.read_text(encoding="utf-8").splitlines()
            for line in after:
                json.loads(line)
            print(json.dumps({
                "appended": rec["run_id"],
                "lines_before": len(before),
                "lines_after": len(after),
                "sha256_after": sha_file(HIST),
                "last_line": json.loads(after[-1])["run_id"],
            }, ensure_ascii=False))
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
