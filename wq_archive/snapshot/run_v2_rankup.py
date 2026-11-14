import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/rankup_project")
PY = ROOT / "envs/rankup/bin/python"
R = ROOT / "Semi-Supervised-Regression-rankup-m1"
OUTROOT = R / "outputs/rankup_m1_v2"
COMP2 = ROOT / "Semi-Supervised-Regression-comp2"
DATA = ROOT / "data/emobank_processed"
UVR = ROOT / "pretrained/roberta-base-simcse"
AV = ROOT / "Semi-Supervised-Regression-avrrc/outputs"
LOG = ROOT / "rankup_v2.log"


def run(cmd, cwd, log):
    with log.open("a", encoding="utf-8") as f:
        f.write("\n$ " + " ".join(cmd) + "\n"); f.flush()
        return subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT).returncode


for method, prefix, rda in (("R", "off_b3v2", False), ("R_full", "off_b3rdav2", True)):
    for seed in (0, 1, 2):
        man = AV / ("p0" if seed == 0 else f"p0_s{seed}") / "fold_manifest.json"
        for fold in range(5):
            out = OUTROOT / f"{prefix}_seed{seed}_fold{fold}"
            if (out / "sup96/oof_predictions.parquet").exists():
                print("SKIP", method, seed, fold, flush=True); continue
            out.mkdir(parents=True, exist_ok=True)
            log = OUTROOT / f"{prefix}_seed{seed}_fold{fold}.train.log"
            cmd = [str(PY), str(R / "scripts/vad_research/train_rankup_official_v2.py"),
                   "--fold", str(fold), "--data-seed", str(seed), "--arm", "b3",
                   "--manifest", str(man), "--out-dir", str(out),
                   "--steps", "3200", "--batch-size", "16", "--lr", "1e-5",
                   "--weight-decay", "5e-4", "--layer-decay", "0.75",
                   "--arc-weight", "0.2", "--arc-ulb-weight", "1.0",
                   "--strong-view", "mask", "--device", "cuda"]
            if rda:
                cmd += ["--rda", "--rda-refine-iter", "1024", "--rda-weight", "1.0",
                        "--unsup-warm-up", "0.4"]
            t0 = time.time()
            rc = run(cmd, R, log)
            if rc != 0:
                print("FAIL_TRAIN", method, seed, fold, flush=True); continue
            ro = out / "sup96"; ro.mkdir(exist_ok=True)
            cmd2 = [str(PY), str(COMP2 / "scripts/vad_research/train_oof_fold.py"),
                    "--fold", str(fold), "--data-seed", str(seed),
                    "--manifest", str(man), "--data-root", str(DATA),
                    "--pretrain-path", str(UVR), "--out-dir", str(ro),
                    "--p1-epochs", "0", "--jacf-steps", "96",
                    "--batch-size", "16", "--ulb-batch-size", "64", "--eval-batch-size", "32",
                    "--lr-p1", "2e-5", "--lr-jacf", "5e-6", "--weight-decay", "0.01",
                    "--lambda-u", "0", "--init-ckpt", str(out / "base.pth"), "--device", "cuda"]
            rc2 = run(cmd2, COMP2, log)
            p1 = out / "p1_final.pth"
            if p1.exists():
                p1.unlink()
            print("DONE" if rc2 == 0 else "FAIL_READOUT", method, seed, fold,
                  round((time.time() - t0) / 60, 1), flush=True)

