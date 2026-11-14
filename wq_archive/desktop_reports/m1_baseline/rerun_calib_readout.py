import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/rankup_project")
R = ROOT / "Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1"
REPRO = R / "calib_repro"
OUTROOT = R / "calib_readout"
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
AV = ROOT / "Semi-Supervised-Regression-avrrc/outputs"
READOUT = ROOT / "Semi-Supervised-Regression-comp2/scripts/vad_research/train_oof_fold.py"
LOG = ROOT / "m1_calib_readout.log"
METHODS = {"S": "off_b2", "R": "off_b3", "R_full": "off_b3rda"}

for method, prefix in METHODS.items():
    for seed in (0, 1, 2):
        man = AV / ("p0" if seed == 0 else f"p0_s{seed}") / "fold_manifest.json"
        for fold in range(5):
            official = R / f"{prefix}_seed{seed}_fold{fold}/base.pth"
            repro = REPRO / f"{prefix}_seed{seed}_fold{fold}/base.pth"
            ck = official if official.exists() else repro
            out = OUTROOT / f"{method}_seed{seed}_fold{fold}"
            if (out / "jacf_final.pth").exists():
                print("SKIP", method, seed, fold, flush=True)
                continue
            out.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(READOUT), "--fold", str(fold), "--data-seed", str(seed),
                   "--manifest", str(man), "--data-root", str(DATA), "--pretrain-path", str(UVR),
                   "--out-dir", str(out), "--p1-epochs", "0", "--jacf-steps", "96",
                   "--batch-size", "16", "--ulb-batch-size", "64", "--eval-batch-size", "32",
                   "--lr-p1", "2e-5", "--lr-jacf", "5e-6", "--weight-decay", "0.01",
                   "--lambda-u", "0", "--init-ckpt", str(ck), "--save-ckpt", "--device", "cuda"]
            t0 = time.time()
            with LOG.open("a", encoding="utf-8") as f:
                f.write("\n$ " + " ".join(cmd) + "\n"); f.flush()
                rc = subprocess.run(cmd, cwd=str(ROOT / "Semi-Supervised-Regression-comp2"),
                                    stdout=f, stderr=subprocess.STDOUT).returncode
            print("DONE" if rc == 0 else "FAIL", method, seed, fold, round((time.time() - t0) / 60, 1), flush=True)
