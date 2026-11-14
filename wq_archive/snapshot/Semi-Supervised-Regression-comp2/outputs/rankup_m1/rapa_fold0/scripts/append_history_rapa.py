#!/usr/bin/env python3
"""Append one RAPA pilot record to the append-only run_history.jsonl."""
from __future__ import annotations
import json, hashlib
from pathlib import Path
from datetime import datetime, timezone, timedelta

ROOT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2")
OUT = ROOT / "outputs/rankup_m1/rapa_fold0"
HIST = ROOT / "outputs/auto_search/run_history.jsonl"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    m = json.loads((OUT / "RAPA_metrics.json").read_text())
    before = HIST.read_bytes()
    lines_before = before.count(b"\n") + (0 if before.endswith(b"\n") else 1)
    ts = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    rec = {
        "run_id": "R20261111-RESEARCH0023-RAPA",
        "task_id": "RESEARCH_0023",
        "candidate": m["candidate"],
        "level": "seed0_fold0_pilot",
        "status": m["status"].lower(),
        "exit_code": 0,
        "ts": ts,
        "command": "python scripts/vad_research/train_rapa.py (orig/rapa/rand, 1600 steps) + readout_rapa.py (96 steps); CPU Gate 0 retrieval + NRC filter",
        "config_hash": m["config_hash"],
        "metrics": {
            "orig_raw_macro": m["metrics"]["orig_raw"]["macro"],
            "rapa_raw_macro": m["metrics"]["rapa_raw"]["macro"],
            "rand_raw_macro": m["metrics"]["rand_raw"]["macro"],
            "rapa_vs_orig": m["comparisons"]["rapa_vs_orig"],
            "rapa_vs_rand": m["comparisons"]["rapa_vs_rand"],
            "rand_vs_orig": m["comparisons"]["rand_vs_orig"],
            "gates": m["gates"],
        },
        "artifacts": m.get("remote_artifacts", []),
        "prereg": str(OUT / "RAPA_PREREG_20261111.md"),
        "label_isolation": m.get("label_isolation"),
    }
    line = json.dumps(rec, ensure_ascii=False, sort_keys=False) + "\n"
    with open(HIST, "a", encoding="utf-8") as f:
        f.write(line)
    after = HIST.read_bytes()
    lines_after = after.count(b"\n") + (0 if after.endswith(b"\n") else 1)
    out = {
        "record": rec,
        "lines_before": lines_before,
        "lines_after": lines_after,
        "sha256_before": hashlib.sha256(before).hexdigest(),
        "sha256_after": hashlib.sha256(after).hexdigest(),
    }
    (OUT / "RAPA_history_record.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
