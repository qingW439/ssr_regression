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
from ablation_config import config
from validate_ablation import inspect
from task_state import run_task
from task_accept import validate_student, validate_teacher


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


def checked_work(assets, path):
    """Allow an existing work root so task-level resume is possible."""
    root = (assets.resolve() / "ablation").resolve()
    path = Path(path).absolute()
    if root not in path.parents or path.resolve() != path:
        raise ValueError("work must be a real path below 01_EmoBank/ablation")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "work", "ledger"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    work = checked_work(args.assets, args.work)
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
        work.mkdir(parents=True, exist_ok=True)
        (work / "admission.json").write_text(json.dumps(
            {"report": report, "admission": admission_report, "commit": commit, "equivalent": equal}, indent=2))
        execute(args.assets, work, plan, commit, equal)


def execute(assets, work, plan, commit, equal):
    units = [(seed, fold) for seed in plan["seeds"] for fold in plan["folds"]]
    env = {**os.environ, "SSR_ASSETS": str(assets.resolve())}

    def run_student(variant, seed, fold):
        protocol = BudgetProtocol(plan["budget"], seed, fold, root=assets)
        name = f"s{seed}_f{fold}"
        single = variant == "single_teacher"
        source = work / "teachers" / (name + ".npz") if single else protocol.fused_path()
        target = work / variant / "targets" / (name + ".npz")
        out = work / variant / "students" / name
        log = work / variant / "logs" / (name + ".log")

        def action():
            build(protocol, source, target, plan["variants"][variant], single)
            command = [sys.executable, str(REPO / "src/hdtm/train_hdt.py"),
                       "--assets", str(assets), "--budget", str(plan["budget"]),
                       "--seed", str(seed), "--fold", str(fold), "--arm", "hdtm",
                       "--variant", variant, "--fused", str(target), "--out-dir", str(out)]
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("x") as stream:
                subprocess.run(command, cwd=REPO, env=env, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            record = out / "result.json"
            content = json.loads(record.read_text())
            content["ablation"]["code_commit"] = commit
            record.write_text(json.dumps(content, indent=2) + "\n")

        outputs = [target, target.with_suffix(".json"), out, log]
        run_task(work, f"{variant}_s{seed}_f{fold}", outputs, log, action,
                 lambda: validate_student(out, assets, plan["budget"], seed, fold))

    def run_teacher(seed, fold):
        name = f"s{seed}_f{fold}"
        target = work / "teachers" / (name + ".npz")
        log = work / "teachers" / (name + ".log")

        def action():
            log.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(REPO / "src/hdtm/train_teacher_hist.py"),
                       "--assets", str(assets), "--budget", str(plan["budget"]),
                       "--seed", str(seed), "--fold", str(fold), "--full-outer",
                       "--out", str(target)]
            with log.open("x") as stream:
                subprocess.run(command, cwd=REPO, env=env, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            record = target.with_suffix(".json")
            content = json.loads(record.read_text())
            content["code_commit"] = commit
            record.write_text(json.dumps(content, indent=2) + "\n")

        outputs = [target, target.with_suffix(".json"), log]
        run_task(work, f"teacher_s{seed}_f{fold}", outputs, log, action,
                 lambda: validate_teacher(target, assets, plan["budget"], seed, fold))

    if not equal:
        for seed, fold in units:
            run_student("without_correction", seed, fold)
    for seed, fold in units:
        run_teacher(seed, fold)
    for seed, fold in units:
        run_student("single_teacher", seed, fold)


if __name__ == "__main__":
    main()
