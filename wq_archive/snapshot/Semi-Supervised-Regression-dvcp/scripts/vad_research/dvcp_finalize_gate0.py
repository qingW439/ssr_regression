#!/usr/bin/env python3
"""Create the Gate-0-only DVCP summary when the frozen Gate 0 fails.

No training, no GPU.  This is a reporting utility only; it does not change any
frozen threshold or the Gate-0 result.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dvcp_common import CANDIDATE, TASK_ID, now_iso, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs/dvcp"))
    a = ap.parse_args()
    root = a.root.resolve()
    gate = json.loads((root / "gate0" / "gate0.json").read_text())
    idf = json.loads((root / "idf" / "idf_stats.json").read_text())
    if gate["decision"] != "FAIL":
        raise SystemExit("this utility is only for a Gate-0 FAIL")
    summary = {
        "task_id": TASK_ID, "candidate": CANDIDATE, "level": "gate0_only",
        "ts": now_iso(), "decision": "NO-GO", "gate0_decision": gate["decision"],
        "gate1_pass": False,
        "checks": gate["checks"],
        "stop_reason": "Frozen Gate 0 failed at G0.2 (IDF view too close to mean: "
                       "cos=0.9971>0.995, effective weight ratio=0.9857>0.95) and "
                       "G0.4 (dual_dvc MAE worse than mean by +0.00757; dual_dvc "
                       "minus dual_perm = +1.6e-6, no semantic specificity). "
                       "Per prereg no GPU training, no matched-control pilot, no "
                       "seeds 1/2, no five-fold, no tuning.",
        "gate0": gate,
        "idf": {k: idf[k] for k in ("corpus", "dvc", "lbidf", "perm", "isolation")},
        "arms": {}, "deltas": {},
        "note": "Offline frozen-SimCSE ridge screen on the 400 fold-0 fit labels. "
                "This is not a holdout result and no M1 claim is made.",
    }
    write_json(root / "dvcp_summary.json", summary)
    print(json.dumps({"decision": summary["decision"], "checks": summary["checks"],
                      "stop_reason": summary["stop_reason"]}, indent=2))


if __name__ == "__main__":
    main()
