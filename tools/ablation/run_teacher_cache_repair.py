"""Run only the T-HS units whose verified cache repair changed their targets."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from build_targets import REPO
from ablation_config import config
from budget_protocol import _sha256_file
from run_ablation import admission
from validate_ablation import require
from task_state import run_task
from task_accept import validate_student, validate_repair_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assets = args.assets.resolve()
    require(assets.name == "01_EmoBank", "expected the formal 01_EmoBank asset directory")
    work = args.work.absolute()
    root = (assets / "ablation").resolve()
    require(root in work.resolve().parents and work.resolve() == work, "work must be below 01_EmoBank/ablation")
    out = work / "students"
    manifest_path = work / "repair_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    units = [unit for unit in manifest["folds"] if unit["changed_student_target_entries"]]
    require(manifest["budget"] == 1000 and len(units) == 9, "unexpected repair scope")
    init_hash = _sha256_file(assets / "pretrained/roberta-base-uvr-clean/model.safetensors")
    require(init_hash == config("ablation")["uvr_sha256"], "formal UVR mismatch")
    sizes = []
    for unit in units:
        old = Path(unit["original_result"])
        target = Path(unit["repaired_target"])
        require(target.resolve().parent == work / "targets", "target must be in repair workspace")
        require(_sha256_file(target) == unit["repaired_target_sha256"], "repaired target changed")
        require(_sha256_file(old) == unit["original_result_sha256"], "original result changed")
        require(_sha256_file(old.with_name("oof_predictions.parquet")) == unit["original_oof_sha256"],
                "original OOF changed")
        sizes.append(sum(old.with_name(name).stat().st_size for name in ("base.pth", "readout.pth")))
    gate = admission(work, student_count=len(units), teacher_count=0,
                     student_bytes=max(sizes), teacher_bytes=0)
    print(json.dumps({"units": len(units), "repair_manifest_sha256": _sha256_file(manifest_path),
                      "observed_checkpoint_bytes_sum": sum(sizes), "admission": gate}, indent=2), flush=True)
    if args.check:
        return
    require(gate["gpu_pass"] and gate["storage_pass"], "4090 or storage admission failed")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    require(not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                        cwd=REPO, text=True), "commit the code before running")
    with (work.parent / ".4090.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(parents=True, exist_ok=True)
        results = [run_one(unit, assets, out, init_hash, commit) for unit in units]
        (out / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")


def run_one(unit, assets, out, init_hash, commit):
    name = f"s{unit['seed']}_f{unit['fold']}"
    output = out / name
    log = out / (name + ".log")
    cfg = unit["student_config"]

    def action():
        command = [sys.executable, str(REPO / "src/baselines/train_m1_clean.py"), "--arm", "raw",
                   "--device", "cuda", "--out-dir", str(output), "--targets", unit["repaired_target"]]
        for key in ("budget", "seed", "fold", "steps", "batch_size", "lr", "weight_decay", "layer_decay",
                    "lambda_u", "readout_steps", "readout_lr", "readout_wd"):
            command.extend(("--" + key.replace("_", "-"), str(cfg[key])))
        env = {**os.environ, "WQ_PROJECT_ROOT": str(assets.parent), "WQ_DATASET": "emobank",
               "SSR_ASSETS": str(assets)}
        started = time.monotonic()
        with log.open("x") as stream:
            subprocess.run(command, cwd=REPO, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        before = json.loads(Path(unit["original_result"]).read_text())
        after = json.loads((output / "result.json").read_text())
        old_oof = Path(unit["original_result"]).with_name("oof_predictions.parquet")
        new_oof = output / "oof_predictions.parquet"
        columns = ["y_V", "y_A", "y_D"]
        original = pd.read_parquet(old_oof).set_index("id").sort_index()
        repaired = pd.read_parquet(new_oof).set_index("id").sort_index()
        require(original.index.is_unique and original.index.equals(repaired.index) and
                np.array_equal(original[columns].to_numpy(), repaired[columns].to_numpy()),
                "paired recovery OOF identities or labels differ")
        delta = {metric: after["metrics"][metric] - before["metrics"][metric]
                 for metric in ("mae", "ccc", "pearson", "srcc", "r2")}
        record = {"seed": unit["seed"], "fold": unit["fold"], "code_commit": commit,
                  "uvr_sha256": init_hash, "target_sha256": unit["repaired_target_sha256"],
                  "seconds": time.monotonic() - started, "command": command,
                  "before": before["metrics"], "after": after["metrics"], "delta": delta,
                  "oof_sha256": _sha256_file(output / "oof_predictions.parquet")}
        (output / "repair_comparison.json").write_text(json.dumps(record, indent=2) + "\n")

    def validate():
        validate_student(output, assets, 1000, unit["seed"], unit["fold"])
        validate_repair_record(output)

    run_task(out.parent, f"ths_repair_s{unit['seed']}_f{unit['fold']}",
             [output, log, output / "repair_comparison.json"], log, action, validate)
    return json.loads((output / "repair_comparison.json").read_text())


if __name__ == "__main__":
    main()
