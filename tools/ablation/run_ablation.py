"""Run the fixed 500-label plan after the CPU, 4090, and storage checks."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from build_targets import BudgetProtocol, REPO, build
from ablation_config import config, output_path
from validate_ablation import inspect


def admission(work, *, student_count, teacher_count, student_bytes, teacher_bytes):
    disk = shutil.disk_usage(work.parent)
    required = student_count * student_bytes + teacher_count * teacher_bytes
    overhead = 2 * 1024**3
    gpu = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {
        "cuda_available": torch.cuda.is_available(), "gpu": gpu,
        "free_bytes": disk.free, "checkpoint_bytes": required,
        "minimum_bytes": required + overhead,
        "gpu_pass": torch.cuda.is_available() and len(gpu) == 1 and
                    "RTX 4090" in gpu[0] and "4090D" not in gpu[0] and "4090 D" not in gpu[0],
        "storage_pass": disk.free >= required + overhead,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "work", "ledger"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    work = output_path(args.assets, args.work)
    plan = config("ablation")
    if (plan["budget"], plan["seeds"], plan["folds"], plan["unlabeled"]) != (500, [0, 1, 2], list(range(5)), 6000):
        raise ValueError("ablation configuration differs from the frozen plan")
    report = inspect(args.assets, args.ledger)
    folds = [row for row in report["folds"] if row["budget"] == 500]
    equal = all(row.get("gaussian_targets_equal") for row in folds)
    student_count = 15 if equal else 30
    reference = args.assets / "m1_clean_final/formal/lb500/init-uvr_clean/target-gauss/students"
    checkpoint_sizes = [p.stat().st_size for p in reference.glob("hdtm_*/[br]*.pth")]
    if not checkpoint_sizes:
        raise FileNotFoundError("no formal HDT-M checkpoint available for size measurement")
    checkpoint_bytes = max(checkpoint_sizes)
    admission_report = admission(args.assets / "ablation", student_count=student_count, teacher_count=15,
                                 student_bytes=2 * checkpoint_bytes, teacher_bytes=checkpoint_bytes)
    print(json.dumps({"admission": admission_report, "cpu_issues": report["issues"],
                      "all_targets_identical": equal, "checkpoint_reference_bytes": checkpoint_bytes},
                     indent=2), flush=True)
    if args.check:
        return
    if any(issue.get("budget", 500) == 500 for issue in report["issues"]) or not admission_report["gpu_pass"] or not admission_report["storage_pass"]:
        raise SystemExit("Blocked by CPU, GPU, or storage admission")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, text=True):
        raise SystemExit("Commit the code before running")
    work.parent.mkdir(parents=True, exist_ok=True)
    with (work.parent / ".4090.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work.mkdir()
        (work / "admission.json").write_text(json.dumps(
            {"report": report, "admission": admission_report, "commit": commit, "equivalent": equal}, indent=2))
        execute(args.assets, work, plan, commit, equal)


def execute(assets, work, plan, commit, equal):
    units = [(seed, fold) for seed in plan["seeds"] for fold in plan["folds"]]
    env = {**os.environ, "SSR_ASSETS": str(assets.resolve())}

    def run(script, seed, fold, log, *options):
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(REPO / "src/hdtm" / script), "--assets", str(assets),
                   "--budget", str(plan["budget"]), "--seed", str(seed), "--fold", str(fold), *map(str, options)]
        with log.open("x") as stream:
            subprocess.run(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    def students(variant):
        for seed, fold in units:
            protocol = BudgetProtocol(plan["budget"], seed, fold, root=assets)
            name = f"s{seed}_f{fold}"
            single = variant == "single_teacher"
            source = work / "teachers" / (name + ".npz") if single else protocol.fused_path()
            target = work / variant / "targets" / (name + ".npz")
            build(protocol, source, target, plan["variants"][variant], single)
            out = work / variant / "students" / name
            run("train_hdt.py", seed, fold, work / variant / "logs" / (name + ".log"),
                "--arm", "hdtm", "--variant", variant, "--fused", target, "--out-dir", out)
            record = out / "result.json"
            content = json.loads(record.read_text())
            content["ablation"]["code_commit"] = commit
            record.write_text(json.dumps(content, indent=2) + "\n")

    if not equal:
        students("without_correction")
    for seed, fold in units:
        name = f"s{seed}_f{fold}"
        target = work / "teachers" / (name + ".npz")
        run("train_teacher_hist.py", seed, fold, work / "teachers" / (name + ".log"),
            "--full-outer", "--out", target)
        record = target.with_suffix(".json")
        content = json.loads(record.read_text())
        content["code_commit"] = commit
        record.write_text(json.dumps(content, indent=2) + "\n")
    students("single_teacher")


if __name__ == "__main__":
    main()
