#!/usr/bin/env python3
"""Load every P0 checkpoint with torch and record the result."""
import json
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/rankup_project")
OUT = ROOT / "cleanup_20261103"

assets = [json.loads(l) for l in (OUT / "assets.jsonl").read_text().splitlines() if l.strip()]
p0 = [a for a in assets if a["tier"] == "P0" and a["bytes"] > 0]

import torch

print(f"p0 checkpoints: {len(p0)}", flush=True)
recs = []
t0 = time.time()
for i, a in enumerate(p0, 1):
    p = ROOT / a["path"]
    rec = {"path": a["path"], "ok": False}
    try:
        obj = torch.load(p, map_location="cpu")
        rec["ok"] = True
        if isinstance(obj, dict):
            rec["keys"] = list(obj.keys())[:6]
            sd = obj.get("model") or obj.get("state_dict") or obj.get("model_state_dict")
            if isinstance(sd, dict):
                rec["tensors"] = len(sd)
                rec["params"] = int(sum(v.numel() for v in sd.values() if hasattr(v, "numel")))
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    recs.append(rec)
    if i % 10 == 0:
        print(f"[load] {i}/{len(p0)} {time.time()-t0:.0f}s", flush=True)

(OUT / "load_check.json").write_text(json.dumps(recs, indent=1))
ok = sum(1 for r in recs if r["ok"])
print(json.dumps({"total": len(recs), "ok": ok, "fail": len(recs) - ok,
                  "elapsed_s": round(time.time() - t0) , "failures": [r for r in recs if not r["ok"]]},
                 ensure_ascii=False, indent=1))
