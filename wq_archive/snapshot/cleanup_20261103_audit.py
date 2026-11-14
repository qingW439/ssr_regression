#!/usr/bin/env python3
"""Audit all checkpoints under rankup_project: classify P0/P1/P2, hash, and
verify that every P0 checkpoint can be loaded by torch.

Outputs (cleanup_20261103/):
  assets.jsonl           one line per checkpoint
  runs.jsonl             one line per run_config.json
  deletion_manifest.json files authorised for deletion (P1+P2)
  load_check.json        torch.load result per P0 checkpoint
  summary.json           totals per tier / cluster
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/rankup_project")
OUT = ROOT / "cleanup_20261103"
OUT.mkdir(exist_ok=True)

P2_PREFIX = {
    "avrrc": ("rda_", "lvdp_", "diff_shuf05_", "diff_center05_", "diff_a80_",
              "diff_d1_", "diff_d5_", "diff_d10_", "diff_s002_"),
}
ALPHA_SCAN = ("a0.55", "a0.60", "a0.65", "a0.70", "mt_")
EMOBANK_KEEP = ("supervised_lb500_s0", "hetero_v2_control_lb500_s0")


def sha256(path: Path, bs: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bs)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def classify(rel: Path):
    """Return (tier, cluster) for a checkpoint path relative to ROOT."""
    parts = rel.parts
    top = parts[0]
    s = rel.as_posix()
    name = rel.name

    # ---- P2: concluded exploration weights -------------------------------
    if top == "Semi-Supervised-Regression-avrrc":
        sub = parts[3] if len(parts) > 3 else ""
        if sub in ("rda_", "lvdp_") or sub.startswith(("rda_", "lvdp_")) or \
           sub.startswith(("diff_shuf05_", "diff_center05_", "diff_a80_",
                           "diff_d1_", "diff_d5_", "diff_d10_", "diff_s002_")):
            return "P2", "avrrc_exploration"
    if top == "Semi-Supervised-Regression-m1-validity-v2":
        return "P2", "validity_v2"
    if top == "Semi-Supervised-Regression-acvr":
        return "P2", "acvr_artifacts"
    if top == "Semi-Supervised-Regression-vadswap":
        if "/rk_gcf_" in s or "/rk_rda_eval/" in s:
            return "P2", "vadswap_orphans"
    if top == "Semi-Supervised-Regression-lcrankup" and "/lcrankup_m1_s0/" in s:
        return "P2", "lcrankup_broken"

    # ---- P1: intermediate snapshots of kept baselines --------------------
    if top in ("Semi-Supervised-Regression-rank3d", "Semi-Supervised-Regression-rcus3d",
               "Semi-Supervised-Regression-rcus3d-adapt"):
        if name.startswith("model_epoch_") or name == "warmup_model.pth":
            return "P1", "baseline_epochs"
    if top == "Semi-Supervised-Regression-strong-supervised" and name.startswith("model_epoch"):
        return "P1", "baseline_epochs"
    if top == "Semi-Supervised-Regression-avrrc" and len(parts) > 4:
        if parts[3] == "alpha_sweep" and parts[4].startswith(ALPHA_SCAN):
            return "P1", "alpha_scan"
    if top == "Semi-Supervised-Regression":
        if s.startswith("Semi-Supervised-Regression/saved_models/emobank/"):
            run = parts[3] if len(parts) > 3 else ""
            if run not in EMOBANK_KEEP:
                return "P1", "emobank_unreferenced"
    return "P0", "core"


def run_meta(p: Path):
    """Read run_config.json next to the checkpoint (or one level up)."""
    for cand in (p.parent / "run_config.json", p.parent.parent / "run_config.json"):
        if cand.exists():
            try:
                cfg = json.loads(cand.read_text())
            except Exception:
                continue
            return {
                "config": str(cand.relative_to(ROOT)),
                "git_commit": cfg.get("git_commit"),
                "seed": cfg.get("seed"),
                "budget": cfg.get("budget"),
            }
    return {}


def main():
    t0 = time.time()
    do_hash = "--no-hash" not in sys.argv
    do_load = "--no-load" not in sys.argv

    files = []
    for dirpath, _dirnames, filenames in os.walk(ROOT):
        if "/cleanup_20261103" in dirpath:
            continue
        for fn in filenames:
            if fn.endswith((".pth", ".pt", ".ckpt")):
                files.append(Path(dirpath) / fn)
    files.sort()

    assets = []
    for i, p in enumerate(files, 1):
        rel = p.relative_to(ROOT)
        tier, cluster = classify(rel)
        try:
            size = p.stat().st_size
        except OSError:
            size = -1
        if "/envs/" in "/" + rel.as_posix() + "/" or 0 <= size < 100_000:
            tier, cluster = "EXCLUDED", "non_checkpoint"
        digest = sha256(p) if (do_hash and size > 0) else None
        assets.append({
            "path": rel.as_posix(),
            "tier": tier,
            "cluster": cluster,
            "bytes": size,
            "sha256": digest,
            "mtime": int(p.stat().st_mtime) if size >= 0 else None,
            "name": p.name,
            **run_meta(p),
        })
        if i % 25 == 0:
            print(f"[hash] {i}/{len(files)}", flush=True)

    with open(OUT / "assets.jsonl", "w") as f:
        for a in assets:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    # runs index
    runs = []
    for cfg in ROOT.rglob("run_config.json"):
        rel = cfg.relative_to(ROOT)
        if rel.parts and rel.parts[0] == "cleanup_20261103":
            continue
        try:
            c = json.loads(cfg.read_text())
        except Exception:
            c = {}
        d = cfg.parent
        runs.append({
            "run": rel.as_posix().rsplit("/", 1)[0],
            "git_commit": c.get("git_commit"),
            "seed": c.get("seed"),
            "budget": c.get("budget"),
            "has_metrics": (d / "dev_metrics_best.json").exists(),
            "has_history": (d / "training_history.csv").exists(),
            "has_predictions": (d / "dev_predictions_best.csv").exists(),
            "weight": [a["path"] for a in assets if a["path"].startswith(rel.as_posix().rsplit("/", 1)[0] + "/")],
        })
    with open(OUT / "runs.jsonl", "w") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # totals
    summary = {}
    for a in assets:
        k = (a["tier"], a["cluster"])
        s = summary.setdefault(a["tier"], {})
        c = s.setdefault(a["cluster"], {"files": 0, "bytes": 0})
        c["files"] += 1
        c["bytes"] += max(a["bytes"], 0)
    totals = {t: sum(c["bytes"] for c in cs.values()) for t, cs in summary.items()}

    # deletion manifest
    dele = [a for a in assets if a["tier"] in ("P1", "P2")]
    with open(OUT / "deletion_manifest.json", "w") as f:
        json.dump({
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "rule": "P1/P2 only; every path must also exist in assets.jsonl",
            "bytes": sum(max(a["bytes"], 0) for a in dele),
            "files": dele,
        }, f, ensure_ascii=False, indent=1)

    # load check on P0
    load = []
    if do_load:
        try:
            import torch  # noqa
        except Exception as e:  # pragma: no cover
            print("no torch:", e, flush=True)
            torch = None
        if torch is not None:
            p0 = [a for a in assets if a["tier"] == "P0"]
            for i, a in enumerate(p0, 1):
                p = ROOT / a["path"]
                rec = {"path": a["path"], "ok": False}
                try:
                    obj = torch.load(p, map_location="cpu")
                    if isinstance(obj, dict):
                        rec["keys"] = len(obj)
                        rec["meta_keys"] = [k for k in list(obj)[:5] if not hasattr(obj[k], "shape")]
                        sd = obj.get("model") or obj.get("state_dict") or obj.get("model_state_dict")
                        if isinstance(sd, dict):
                            rec["tensors"] = len(sd)
                            rec["params"] = int(sum(v.numel() for v in sd.values()
                                                    if hasattr(v, "numel")))
                    rec["ok"] = True
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {e}"
                load.append(rec)
                if i % 20 == 0:
                    print(f"[load] {i}/{len(p0)}", flush=True)
    with open(OUT / "load_check.json", "w") as f:
        json.dump(load, f, ensure_ascii=False, indent=1)

    ok = sum(1 for r in load if r["ok"])
    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "files": len(assets),
        "totals_bytes": totals,
        "totals_gb": {k: round(v / 1073741824, 2) for k, v in totals.items()},
        "p0_files": sum(1 for a in assets if a["tier"] == "P0"),
        "p1_files": sum(1 for a in assets if a["tier"] == "P1"),
        "p2_files": sum(1 for a in assets if a["tier"] == "P2"),
        "deletion_bytes": sum(max(a["bytes"], 0) for a in dele),
        "deletion_gb": round(sum(max(a["bytes"], 0) for a in dele) / 1073741824, 2),
        "load_ok": ok,
        "load_fail": len(load) - ok,
        "clusters": {t: {c: {"files": v["files"], "gb": round(v["bytes"] / 1073741824, 2)}
                         for c, v in cs.items()} for t, cs in summary.items()},
    }
    (OUT / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
