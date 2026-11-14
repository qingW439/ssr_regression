import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/rankup_project")
R = ROOT / "Semi-Supervised-Regression-rankup-m1"
TRAINER = R / "scripts/vad_research/train_rankup_official.py"
AV = ROOT / "Semi-Supervised-Regression-avrrc/outputs"
OUTROOT = R / "outputs/rankup_m1/calib_repro"
LOG = ROOT / "m1_calib_rebuild.log"

tasks = []
for fold in range(5):
    tasks.append(("b2", 0, fold, f"off_b2_seed0_fold{fold}"))
for fold in (0, 1):
    tasks.append(("b3", 0, fold, f"off_b3_seed0_fold{fold}"))

for arm, seed, fold, name in tasks:
    out = OUTROOT / name
    if (out / "base.pth").exists():
        print("SKIP", name, flush=True)
        continue
    out.mkdir(parents=True, exist_ok=True)
    man = AV / ("p0" if seed == 0 else f"p0_s{seed}") / "fold_manifest.json"
    cmd = [sys.executable, str(TRAINER), "--fold", str(fold), "--data-seed", str(seed),
           "--arm", arm, "--manifest", str(man), "--out-dir", str(out),
           "--steps", "3200", "--batch-size", "16", "--lr", "1e-5",
           "--weight-decay", "5e-4", "--layer-decay", "0.75",
           "--arc-weight", "0.2", "--arc-ulb-weight", "1.0",
           "--strong-view", "mask", "--device", "cuda"]
    t0 = time.time()
    with (LOG).open("a", encoding="utf-8") as f:
        f.write("\n$ " + " ".join(cmd) + "\n"); f.flush()
        rc = subprocess.run(cmd, cwd=str(R), stdout=f, stderr=subprocess.STDOUT).returncode
    print("DONE" if rc == 0 else "FAIL", name, rc, round((time.time()-t0)/60, 1), flush=True)
