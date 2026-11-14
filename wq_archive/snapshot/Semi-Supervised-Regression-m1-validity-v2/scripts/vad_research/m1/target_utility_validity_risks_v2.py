#!/usr/bin/env python3
"""Deterministic readout of absolute MSE for the already locked local branches.

This ancillary replay cannot train a reference model or change batch choices.
It verifies that its incremental benefits match the first frozen evaluation.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.vad_research.m1 import target_utility_validity_v2 as v


def main():
    plan = json.loads((v.DOCS / "M1_TARGET_UTILITY_VALIDITY_V2_RUN_MANIFEST.json").read_text())
    if v.program_hash() != plan["source_sha256"]:
        raise RuntimeError("Original evaluation source hash changed")
    if v.sha(v.SOURCE) != plan["input_sha256"]["train_lb"] or v.sha(v.UNLABELED) != plan["input_sha256"]["train_ulb"]:
        raise RuntimeError("TRAIN source hash changed")
    checkpoint_path = v.OUT / "reference_320_only.pth"
    metadata = json.loads((v.OUT / "reference_metadata.json").read_text())
    if v.sha(checkpoint_path) != metadata["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint changed")
    previous = v.DOCS / "M1_TARGET_UTILITY_VALIDITY_V2_RESULTS.csv"
    if v.sha(previous) != "550c0f4cd69a31d5c967acc91458b0c7ed48c06a536086484b6716c76547dcf7":
        raise RuntimeError("First frozen result changed")
    if (v.DOCS / "M1_TARGET_UTILITY_VALIDITY_V2_RISKS.csv").exists():
        raise FileExistsError("Absolute risk result already exists")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    fit = v.read_selected(plan["split"]["fit_320_ids"])
    probe = v.read_selected(plan["split"]["probe_100_ids"])
    ulb = __import__("pandas").read_parquet(v.UNLABELED, columns=["id", "text"]).reset_index(drop=True)
    collator, ulb_collator = v.make_collators()
    device = torch.device("cuda")
    v.set_seed(v.SPLIT_SEED)
    model, enc, head = v.make_model_optimizers(device)
    unc = v.VADUncertainty().to(device)
    unc.eval()
    for p in unc.parameters():
        p.requires_grad_(False)
    rows = []
    by_key = {}
    with previous.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_key[(int(row["repeat"]), row["unlabeled_dimension"], row["target_dimension"])] = float(row["full_adam_incremental_benefit"])
    for b in plan["local_update"]["repeats"]:
        r = b["repeat"]
        sup = v.batch_gold(fit, b["supervised_indices"], collator, device)
        ub = v.batch_ulb(ulb, b["unlabeled_indices"], ulb_collator, device)
        v.restore_rng(ckpt["rng"])
        for _ in range(r):
            torch.rand(1); torch.rand(1, device=device)
        rng = v.capture_rng()
        errors = {}
        for name, dim in [("S", None), ("V", 0), ("A", 1), ("D", 2)]:
            model.load_state_dict(ckpt["model"], strict=True)
            enc.load_state_dict(ckpt["encoder_optimizer"])
            head.load_state_dict(ckpt["head_optimizer"])
            v.restore_rng(rng)
            enc.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
            supervised, losses, _, _, _ = v.compute_losses(model, unc, sup, ub)
            loss = supervised if dim is None else supervised + v.LAMBDA_U * losses[dim] / 3
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), v.CLIP)
            enc.step(); head.step()
            errors[name] = v.squared_errors(model, probe, collator, device).mean(axis=0)
            for j, target in enumerate(v.DIM):
                rows.append({"repeat": r, "branch": name, "target_dimension": target, "mse": float(errors[name][j])})
        for k in v.DIM:
            for j, target in enumerate(v.DIM):
                observed = float(errors["S"][j] - errors[k][j])
                expected = by_key[(r, k, target)]
                if abs(observed - expected) > 1e-8:
                    raise RuntimeError(f"Incremental benefit replay mismatch: {r} {k} {target} {observed} {expected}")
        print("ABSOLUTE_RISK_REPEAT_DONE", r, flush=True)
    out = v.DOCS / "M1_TARGET_UTILITY_VALIDITY_V2_RISKS.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(json.dumps({"rows": len(rows), "risk_csv_sha256": v.sha(out),
                      "original_source_sha256": v.program_hash(), "checkpoint_sha256": v.sha(checkpoint_path)}))


if __name__ == "__main__":
    main()
