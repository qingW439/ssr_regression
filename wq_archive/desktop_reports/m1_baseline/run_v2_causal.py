import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/rankup_project")
PY = ROOT / "envs/rankup/bin/python"
OUTROOT = ROOT / "causal_v2"
LOG = ROOT / "causal_v2.log"

for seed in (0, 1, 2):
    for arm in ("P1", "P2"):
        for fold in (0, 1):
            out = OUTROOT / f"seed{seed}_{arm}_fold{fold}"
            if (out / "result.json").exists():
                print("SKIP", seed, arm, fold, flush=True); continue
            out.mkdir(parents=True, exist_ok=True)
            cmd = [str(PY), str(ROOT / "train_causal_pilot_v2.py"), "--seed", str(seed),
                   "--arm", arm, "--fold", str(fold), "--out-dir", str(out)]
            t0 = time.time()
            with LOG.open("a", encoding="utf-8") as f:
                f.write("\n$ " + " ".join(cmd) + "\n"); f.flush()
                rc = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode
            print("DONE" if rc == 0 else "FAIL", seed, arm, fold, round((time.time() - t0) / 60, 1), flush=True)
