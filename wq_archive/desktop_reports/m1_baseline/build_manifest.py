import csv
import hashlib
import json
import pathlib

BASE = pathlib.Path(__file__).resolve().parent
BASE.mkdir(parents=True, exist_ok=True)
REPO = "/root/autodl-tmp/rankup_project"
R = f"{REPO}/Semi-Supervised-Regression-rankup-m1"
AV = f"{REPO}/Semi-Supervised-Regression-avrrc/outputs"

config = {
    "protocol_version": "M1_CORE_PROTOCOL_V1",
    "dataset": "EmoBank",
    "label_budget": 500,
    "seeds": [0, 1, 2],
    "folds": 5,
    "train_per_fold": 400,
    "holdout_per_fold": 100,
    "encoder": f"{REPO}/pretrained/roberta-base-simcse",
    "encoder_sha256": "5f42264fc2e7dfe7201e4e05fde01b402ee16a10e3eaabcf67116381cddbf499",
    "base_steps": 3200,
    "base_batch_size": 16,
    "base_lr": 1e-5,
    "weight_decay": 5e-4,
    "layer_decay": 0.75,
    "readout_steps": 96,
    "readout_batch_size": 16,
    "readout_lr": 5e-6,
    "checkpoint_selection": "fixed_final_step",
    "primary_metric": "macro_mae",
    "secondary_metrics": ["macro_ccc", "macro_r2", "macro_pearson", "macro_srcc", "per_dim"],
    "dev_use": "forbidden",
    "test_use": "forbidden",
    "ulb_pool": "intersection of lb500_s0/s1/s2 train_ulb ids (6657 ids; 6579 unique texts)",
    "ulb_duplicates": "78 duplicate texts / 51 groups / max repeat 16 (frozen; not removed in main protocol)",
    "manifests": {
        "0": f"{AV}/p0/fold_manifest.json",
        "1": f"{AV}/p0_s1/fold_manifest.json",
        "2": f"{AV}/p0_s2/fold_manifest.json",
    },
    "manifest_sha256": {
        "0": "83ced6c60813c729c42d84396ef843ac2cd9ee288336c2c1869e457a733e4311",
        "1": "6c1ef80d38e353a07aec98bcca22c8f4b1f3dbe19817490dbd6b30b70d0f9a71",
        "2": "67cc11e4e131b4071c78c5f2d53c0596ee46b1115db085b4104d872ead38fabd",
    },
    "labels_sha256": {
        "0": "c7c67afd9c62b71cc7dfd5a31e4958072805f157dc7bf92fa06d52f3ba9fb094",
        "1": "6236c82d38617869054a10a1aed16b199d098592facd6377ec579d9eea10eca5",
        "2": "f2db1e75ae143363cf7f77600666f04085d170e468786f82073574d9f0fb71f9",
    },
    "trainer_sha256": "0c2ea272b894c21cf2d97f91f2c79212374af1c84aae351ba25c7130b35e4fe2",
    "trainer_rda_sha256": "35df6f5d31fb65cb7d1fe8be4a805cec350aaa85e3fa30d63f6c7a40fb34b414",
    "readout_sha256": "046ef22a6c37d805831ea12b97882856ba61874a8194daced9ebbb871c968295",
    "rankup_adaptation_note": "RankUp-3D adapted: 3D VAD output; dimension-wise ARC; token-masking strong view replaces official precomputed augmentation; 96-step frozen readout.",
    "rda_adaptation_note": "3D RDA: per-dimension quantile alignment of unlabeled pseudo-VAD targets to the 400 labeled targets; MSE consistency on strong view; warmup 0.4; weight 1.0; official RDAHook semantics.",
}
config["protocol_hash"] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]

def unit(method, seed, fold, status, arm, trainer="official"):
    out_name = {"S": "off_b2", "R": "off_b3", "R_full": "off_b3rda"}[method]
    out = f"{R}/outputs/rankup_m1/{out_name}_seed{seed}_fold{fold}"
    return {
        "task_id": f"{method}__seed{seed}__fold{fold}__{config['protocol_hash']}",
        "method": method, "seed": seed, "fold": fold, "arm": arm,
        "status": status,
        "trainer": f"{R}/scripts/vad_research/train_rankup_official{'_rda' if method == 'R_full' else ''}.py",
        "manifest": config["manifests"][str(seed)],
        "out_dir": out,
        "base_ckpt": f"{out}/base.pth",
        "oof": f"{out}/sup96/oof_predictions.parquet",
        "readout_config": f"{out}/sup96/run_config.json",
    }

tasks = []
for seed in (0, 1, 2):
    for fold in range(5):
        tasks.append(unit("S", seed, fold, "REUSE" if seed == 0 else "PENDING", "b2"))
for seed in (0, 1, 2):
    for fold in range(5):
        status = "REUSE" if (seed, fold) in ((0, 0), (0, 1)) else "PENDING"
        tasks.append(unit("R", seed, fold, status, "b3"))
for seed in (0, 1, 2):
    for fold in range(5):
        tasks.append(unit("R_full", seed, fold, "PENDING", "b3"))

manifest = {
    "protocol_hash": config["protocol_hash"],
    "generated": "2026-11-11",
    "tasks": tasks,
    "counts": {
        "total": len(tasks),
        "reuse": sum(1 for t in tasks if t["status"] == "REUSE"),
        "pending": sum(1 for t in tasks if t["status"] == "PENDING"),
        "by_method": {m: sum(1 for t in tasks if t["method"] == m) for m in ("S", "R", "R_full")},
    },
}
(BASE / "M1_BASELINE_PROTOCOL_LOCK.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
(BASE / "M1_BASELINE_RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print("protocol", config["protocol_hash"], "tasks", len(tasks), "reuse", manifest["counts"]["reuse"], "pending", manifest["counts"]["pending"])

