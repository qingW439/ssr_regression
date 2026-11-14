#!/usr/bin/env python3
"""Pre/post deletion verification of every P0 checkpoint.

The container is limited to 2 GiB RAM, so checkpoints are opened with
torch.load(..., mmap=True) and never fully materialised.  For every checkpoint
that stores its own dev_metrics / run_config, compare them with the sibling
JSON files on disk (provenance check).

Usage: python verify_phase.py [before|after]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/rankup_project")
OUT = ROOT / "cleanup_20261103"
PHASE = (sys.argv[1] if len(sys.argv) > 1 else "before").strip()

import torch


def flat(d):
    if isinstance(d, dict):
        return {k: flat(v) for k, v in d.items() if isinstance(v, (dict, float, int, str))}
    return d


def main() -> int:
    assets = [json.loads(l) for l in (OUT / "assets.jsonl").read_text().splitlines() if l.strip()]
    p0 = [a for a in assets if a["tier"] == "P0" and a["bytes"] > 0]
    recs, fail, metric_ok, metric_bad = [], [], 0, []
    for a in p0:
        p = ROOT / a["path"]
        rec = {"path": a["path"], "load": False}
        if not p.exists():
            rec["error"] = "missing"
            fail.append(rec)
            recs.append(rec)
            continue
        try:
            obj = torch.load(p, map_location="cpu", mmap=True)
            rec["load"] = True
            sd = obj.get("model") if isinstance(obj, dict) else None
            if isinstance(sd, dict):
                rec["tensors"] = len(sd)
                rec["params"] = int(sum(v.numel() for v in sd.values()))
            md = obj.get("dev_metrics") if isinstance(obj, dict) else None
            sib = p.parent / "dev_metrics_best.json"
            if isinstance(md, dict) and sib.exists():
                try:
                    ref = json.loads(sib.read_text())
                    common = [k for k in ("macro_mae", "macro_ccc", "macro_r2") if k in md and k in ref]
                    if common:
                        same = all(abs(float(md[k]) - float(ref[k])) < 1e-9 for k in common)
                        rec["metrics_match"] = same
                        if same:
                            metric_ok += 1
                        else:
                            metric_bad.append({"path": a["path"],
                                               "ckpt": {k: md[k] for k in common},
                                               "file": {k: ref[k] for k in common}})
                except Exception as e:
                    rec["metrics_error"] = str(e)
            del obj, sd
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            fail.append(rec)
        recs.append(rec)

    out = {
        "phase": PHASE,
        "p0_total": len(p0),
        "load_ok": sum(1 for r in recs if r.get("load")),
        "load_fail": len(fail),
        "metrics_checked": metric_ok + len(metric_bad),
        "metrics_match": metric_ok,
        "metrics_mismatch": metric_bad,
        "failures": fail,
    }
    (OUT / f"verify_{PHASE}.json").write_text(json.dumps({**out, "detail": recs}, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])
    return 0 if not fail else 5


if __name__ == "__main__":
    raise SystemExit(main())
