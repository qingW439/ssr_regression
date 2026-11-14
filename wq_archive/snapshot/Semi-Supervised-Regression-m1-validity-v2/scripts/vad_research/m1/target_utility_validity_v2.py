#!/usr/bin/env python3
"""Locked TRAIN-only M1 head-utility versus full Adam update experiment.

Modes: prepare (CPU, IDs only), selftest (CPU), train (one supervised reference
run), evaluate (four reversible one-step updates per prespecified repeat).
Never opens DEV or TEST. All file names are explicit.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, spearmanr
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import transformers

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import GoldData, TextCollator, UnlabeledData
from scripts.vad_research.train_roberta_vad_p2 import UnlabeledCollator
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed
from scripts.vad_research.m0.hpl_core import VADUncertainty
from scripts.vad_research.m1.train_m1_vad import pooled_features
from scripts.vad_research.m1.dimensional_utility import (
    per_dimension_unlabeled, virtual_utility_probe, weighted_dimensional_pseudo_mse,
)

ROOT = REPO.parent
SOURCE = ROOT / "data/emobank_processed/lb500_s0/train_lb.parquet"
UNLABELED = ROOT / "data/emobank_processed/lb500_s0/train_ulb.parquet"
PRETRAIN = ROOT / "pretrained/roberta-base"
P3B = ROOT / "Semi-Supervised-Regression/saved_models/vad_research/p3b_probe400_100_lb500_s0"
OUT = REPO / "saved_models/vad_research/m1_target_validity_v2"
DOCS = REPO / "docs/m1"
DIM = "VAD"
SPLIT_SEED = 20261029
PLAN_SEED = 41001
REPEATS = 4
STEPS = 320
BATCH = 16
ULB_BATCH = 64
META_BATCH = 16
MAX_LENGTH = 128
LR = 5e-6
WEIGHT_DECAY = 1e-5
DROPOUT = 0.1
CLIP = 1.0
LAMBDA_U = 1.0
BOOTSTRAPS = 500
BOOT_SEED = 20261030
EXPECTED_SOURCE = "c7c67afd9c62b71cc7dfd5a31e4958072805f157dc7bf92fa06d52f3ba9fb094"
EXPECTED_ULB = "2d85de9048c5f2de6f4b15220d81e2d77169fd265e4aa64eb336c2ddf2740bf0"
EXPECTED_P3B_TRAIN = "2267918146a9632bd90c3d07b5215badb70dde1799a039ae190ca0f4aa000c6e"
EXPECTED_P3B_PROBE = "54d7fcfc5964d5a4e15bfa31d7c13ff2b0cff7428924ea826ec066ee2cdb18cb"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_hash(ids) -> str:
    return hashlib.sha256(("\n".join(sorted(map(str, ids))) + "\n").encode()).hexdigest()


def git_head() -> str:
    return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()


def program_hash() -> str:
    return sha(Path(__file__).resolve())


def json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def require_hashes(plan):
    if program_hash() != plan["source_sha256"] or git_head() != plan["git_commit"]:
        raise RuntimeError("Source or Git HEAD differs from frozen plan")
    for key, path in [("train_lb", SOURCE), ("train_ulb", UNLABELED),
                      ("pretrained_model", PRETRAIN / "model.safetensors"),
                      ("pretrained_config", PRETRAIN / "config.json")]:
        if sha(path) != plan["input_sha256"][key]:
            raise RuntimeError(f"Input hash changed: {key}")


def saved_ids(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as f:
        return [row["id"] for row in csv.DictReader(f)]


def checked_id_split():
    if sha(SOURCE) != EXPECTED_SOURCE or sha(UNLABELED) != EXPECTED_ULB:
        raise RuntimeError("Fixed TRAIN input hash mismatch")
    all_ids = pd.read_parquet(SOURCE, columns=["id"])["id"].astype(str).tolist()
    ulb_ids = pd.read_parquet(UNLABELED, columns=["id"])["id"].astype(str).tolist()
    if len(all_ids) != 500 or len(set(all_ids)) != 500 or len(ulb_ids) != 7562 or len(set(ulb_ids)) != 7562:
        raise RuntimeError("TRAIN counts/uniqueness mismatch")
    p3b_train = saved_ids(P3B / "teacher_train_ids.csv")
    p3b_probe = saved_ids(P3B / "probe_ids.csv")
    if len(p3b_train) != 400 or len(p3b_probe) != 100:
        raise RuntimeError("P3B count mismatch")
    if ids_hash(p3b_train) != EXPECTED_P3B_TRAIN or ids_hash(p3b_probe) != EXPECTED_P3B_PROBE:
        raise RuntimeError("P3B ID hash mismatch")
    if set(p3b_train) & set(p3b_probe) or set(p3b_train) | set(p3b_probe) != set(all_ids):
        raise RuntimeError("P3B overlap or missing IDs")
    if set(ulb_ids) & set(all_ids):
        raise RuntimeError("Labeled/unlabeled overlap")
    # Fixed subdivision of the original 400, independent of original file order.
    old = np.array(sorted(p3b_train))
    perm = np.random.default_rng(SPLIT_SEED).permutation(400)
    fit = sorted(old[perm[:320]].tolist())
    meta = sorted(old[perm[320:]].tolist())
    probe = sorted(p3b_probe)
    if len(fit) != 320 or len(meta) != 80 or len(probe) != 100:
        raise RuntimeError("320/80/100 count mismatch")
    if set(fit) & set(meta) or set(fit) & set(probe) or set(meta) & set(probe):
        raise RuntimeError("320/80/100 label leakage")
    if set(fit) | set(meta) != set(p3b_train):
        raise RuntimeError("Original P3B 400 split not preserved")
    return fit, meta, probe, ulb_ids


def make_plan():
    fit, meta, probe, ulb = checked_id_split()
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError("Refusing to overwrite prior validity experiment")
    if (DOCS / "M1_TARGET_UTILITY_VALIDITY_V2_RUN_MANIFEST.json").exists():
        raise FileExistsError("Frozen manifest already exists")
    rng_fit = np.random.default_rng(PLAN_SEED)
    rng_ulb = np.random.default_rng(PLAN_SEED + 1)
    rng_meta = np.random.default_rng(PLAN_SEED + 2)
    fit_perm, ulb_perm, meta_perm = rng_fit.permutation(320), rng_ulb.permutation(7562), rng_meta.permutation(80)
    repeats = []
    for r in range(REPEATS):
        repeats.append({
            "repeat": r,
            "supervised_indices": fit_perm[r * BATCH:(r + 1) * BATCH].tolist(),
            "unlabeled_indices": ulb_perm[r * ULB_BATCH:(r + 1) * ULB_BATCH].tolist(),
            "meta_indices": meta_perm[r * META_BATCH:(r + 1) * META_BATCH].tolist(),
        })
    plan = {
        "protocol": "TRAIN-only; prepare reads IDs, train reads only fit labels, evaluate reads meta/probe labels after frozen reference checkpoint",
        "git_commit": git_head(), "source_path": str(Path(__file__).resolve()), "source_sha256": program_hash(),
        "command_prepare": f"{sys.executable} scripts/vad_research/m1/target_utility_validity_v2.py prepare",
        "command_selftest": f"{sys.executable} scripts/vad_research/m1/target_utility_validity_v2.py selftest",
        "command_train": f"{sys.executable} scripts/vad_research/m1/target_utility_validity_v2.py train",
        "command_evaluate": f"{sys.executable} scripts/vad_research/m1/target_utility_validity_v2.py evaluate",
        "input_sha256": {
            "train_lb": sha(SOURCE), "train_ulb": sha(UNLABELED),
            "pretrained_model": sha(PRETRAIN / "model.safetensors"),
            "pretrained_config": sha(PRETRAIN / "config.json"),
            "tokenizer_json": sha(PRETRAIN / "tokenizer.json"),
        },
        "dependencies": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                         "pandas": pd.__version__, "scipy": scipy.__version__,
                         "transformers": transformers.__version__},
        "split": {"p3b_train_sha256": EXPECTED_P3B_TRAIN, "p3b_probe_sha256": EXPECTED_P3B_PROBE,
                  "split_seed": SPLIT_SEED, "fit_320_ids": fit, "meta_80_ids": meta,
                  "probe_100_ids": probe, "fit_id_sha256": ids_hash(fit),
                  "meta_id_sha256": ids_hash(meta), "probe_id_sha256": ids_hash(probe)},
        "reference": {"init": "original roberta-base model.safetensors; new head seed=0",
                      "steps": STEPS, "batch_size": BATCH, "max_length": MAX_LENGTH,
                      "loss": "mean normalized VAD MSE", "optimizer": "separate Adam encoder/head",
                      "lr": LR, "weight_decay": WEIGHT_DECAY, "dropout": DROPOUT,
                      "clip_global_norm": CLIP, "seed": 0,
                      "data_order": "each 320-row epoch torch.randperm generator seed=17000+epoch; no selection"},
        "local_update": {"branches": ["S", "S+V", "S+A", "S+D"], "repeat_count": REPEATS,
                         "supervised_batch_size": BATCH, "unlabeled_batch_size": ULB_BATCH,
                         "meta_batch_size": META_BATCH, "lambda_u": LAMBDA_U,
                         "uncertainty": "VADUncertainty fixed at seed 20261029; no meta fitting",
                         "pseudo_label": "same text eval versus train dropout",
                         "risk": "per-dimension normalized MSE on fixed 100 TRAIN probe",
                         "random_control_row_permutation": [1, 2, 0],
                         "bootstrap_count": BOOTSTRAPS, "bootstrap_seed": BOOT_SEED,
                         "repeats": repeats},
    }
    DOCS.mkdir(parents=True, exist_ok=True)
    json_write(DOCS / "M1_TARGET_UTILITY_VALIDITY_V2_RUN_MANIFEST.json", plan)
    OUT.mkdir(parents=True, exist_ok=False)
    print(json.dumps({"fit": 320, "meta": 80, "probe": 100, "repeats": REPEATS,
                      "git_commit": plan["git_commit"], "source_sha256": plan["source_sha256"]}))


def load_plan():
    path = DOCS / "M1_TARGET_UTILITY_VALIDITY_V2_RUN_MANIFEST.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    require_hashes(plan)
    fit, meta, probe, ulb = checked_id_split()
    split = plan["split"]
    if fit != split["fit_320_ids"] or meta != split["meta_80_ids"] or probe != split["probe_100_ids"]:
        raise RuntimeError("Frozen 320/80/100 split changed")
    return plan


def read_selected(ids):
    # PyArrow filter returns only selected rows; training never materializes
    # the meta or probe labels in Python.
    cols = ["id", "split", "text", "V", "A", "D", "V_norm", "A_norm", "D_norm"]
    frame = pd.read_parquet(SOURCE, columns=cols, filters=[("id", "in", list(ids))])
    frame = frame.sort_values("id").reset_index(drop=True)
    if len(frame) != len(ids) or frame["id"].astype(str).tolist() != list(ids):
        raise RuntimeError("Filtered gold rows differ from frozen IDs")
    return frame


def make_collators():
    tok = AutoTokenizer.from_pretrained(str(PRETRAIN), local_files_only=True, use_fast=True)
    return TextCollator(tok, MAX_LENGTH), UnlabeledCollator(tok, MAX_LENGTH)


def batch_gold(frame, indices, collator, device):
    data = GoldData(frame)
    toks, y, ids = collator([data[int(i)] for i in indices])
    return {k: v.to(device) for k, v in toks.items()}, y.to(device), ids


def batch_ulb(frame, indices, collator, device):
    data = UnlabeledData(frame)
    toks, ids = collator([data[int(i)] for i in indices])
    return {k: v.to(device) for k, v in toks.items()}, ids


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def make_model_optimizers(device):
    model = RobertaVADRegressor(str(PRETRAIN), dropout=DROPOUT, offline=True).to(device)
    enc = torch.optim.Adam(model.encoder.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    head = torch.optim.Adam(model.head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    return model, enc, head


def train_reference(plan):
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable; reference training remains pending")
    checkpoint_path = OUT / "reference_320_only.pth"
    if checkpoint_path.exists():
        raise FileExistsError("Reference checkpoint exists; refusing second training")
    fit = read_selected(plan["split"]["fit_320_ids"])
    collator, _ = make_collators()
    set_seed(0)
    device = torch.device("cuda")
    model, enc, head = make_model_optimizers(device)
    model.train()
    for step in range(STEPS):
        epoch, position = divmod(step, 320 // BATCH)
        order = torch.randperm(320, generator=torch.Generator().manual_seed(17000 + epoch))
        indices = order[position * BATCH:(position + 1) * BATCH].tolist()
        toks, y, _ = batch_gold(fit, indices, collator, device)
        enc.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(**toks), y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite reference loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        enc.step(); head.step()
        if (step + 1) % 40 == 0:
            print(f"reference step {step + 1}/{STEPS} loss={float(loss):.8f}", flush=True)
    ckpt = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "encoder_optimizer": enc.state_dict(), "head_optimizer": head.state_dict(),
            "rng": capture_rng(), "train_steps": STEPS, "plan_sha256": sha(DOCS / "M1_TARGET_UTILITY_VALIDITY_V2_RUN_MANIFEST.json"),
            "source_sha256": program_hash(), "git_commit": git_head(),
            "fit_id_sha256": plan["split"]["fit_id_sha256"]}
    temp = checkpoint_path.with_suffix(".pth.tmp")
    torch.save(ckpt, temp)
    os.replace(temp, checkpoint_path)
    json_write(OUT / "reference_metadata.json", {"checkpoint_sha256": sha(checkpoint_path),
               "train_steps": STEPS, "source_sha256_before_after": [plan["source_sha256"], program_hash()],
               "git_commit": git_head(), "fit_id_sha256": plan["split"]["fit_id_sha256"]})
    require_hashes(plan)
    print("REFERENCE_DONE", sha(checkpoint_path), flush=True)


def compute_losses(model, unc, sup, ulb):
    model.train()
    supervised = F.mse_loss(model(**sup[0]), sup[1])
    model.eval()
    with torch.no_grad():
        weak = model(**ulb[0]).detach()
    model.train()
    strong = model(**ulb[0])
    logvar = unc(strong - weak, strong).detach()
    losses = per_dimension_unlabeled(strong, weak, logvar)
    return supervised, losses, strong, weak, logvar


@torch.inference_mode()
def squared_errors(model, probe, collator, device):
    model.eval()
    out = []
    for start in range(0, 100, 20):
        toks, y, _ = batch_gold(probe, range(start, min(start + 20, 100)), collator, device)
        out.append(((model(**toks) - y) ** 2).cpu().numpy())
    return np.concatenate(out, axis=0)


def rankspearman(x, y):
    if len(set(np.round(x, 14))) < 2 or len(set(np.round(y, 14))) < 2:
        return None
    value = spearmanr(x, y).statistic
    return float(value) if np.isfinite(value) else None


def evaluate(plan):
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable; evaluation remains pending")
    result_path = DOCS / "M1_TARGET_UTILITY_VALIDITY_V2_RESULTS.csv"
    if result_path.exists():
        raise FileExistsError("Result CSV exists; refusing second evaluation")
    checkpoint_path = OUT / "reference_320_only.pth"
    meta_info = json.loads((OUT / "reference_metadata.json").read_text())
    if sha(checkpoint_path) != meta_info["checkpoint_sha256"]:
        raise RuntimeError("Reference checkpoint hash changed")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["plan_sha256"] != sha(DOCS / "M1_TARGET_UTILITY_VALIDITY_V2_RUN_MANIFEST.json"):
        raise RuntimeError("Reference plan hash changed")
    if checkpoint["source_sha256"] != program_hash() or checkpoint["git_commit"] != git_head():
        raise RuntimeError("Reference code provenance mismatch")
    fit = read_selected(plan["split"]["fit_320_ids"])
    meta = read_selected(plan["split"]["meta_80_ids"])
    probe = read_selected(plan["split"]["probe_100_ids"])
    ulb = pd.read_parquet(UNLABELED, columns=["id", "text"]).reset_index(drop=True)
    if len(ulb) != 7562 or set(ulb.id) & (set(fit.id) | set(meta.id) | set(probe.id)):
        raise RuntimeError("Unlabeled data leakage")
    gold_collator, ulb_collator = make_collators()
    device = torch.device("cuda")
    set_seed(SPLIT_SEED)
    model, enc, head = make_model_optimizers(device)
    unc = VADUncertainty().to(device)
    unc.eval()
    for p in unc.parameters():
        p.requires_grad_(False)
    raw = []
    probe_errors = []
    for batch in plan["local_update"]["repeats"]:
        r = batch["repeat"]
        sup = batch_gold(fit, batch["supervised_indices"], gold_collator, device)
        ub = batch_ulb(ulb, batch["unlabeled_indices"], ulb_collator, device)
        mt = batch_gold(meta, batch["meta_indices"], gold_collator, device)
        restore_rng(checkpoint["rng"])
        for _ in range(r):
            torch.rand(1); torch.rand(1, device=device)
        repeat_rng = capture_rng()
        model.load_state_dict(checkpoint["model"], strict=True)
        enc.load_state_dict(checkpoint["encoder_optimizer"]); head.load_state_dict(checkpoint["head_optimizer"])
        restore_rng(repeat_rng)
        _, losses, _, _, _ = compute_losses(model, unc, sup, ub)
        with torch.no_grad():
            meta_x = pooled_features(model, mt[0])
        utility = virtual_utility_probe(model.head, losses, meta_x, mt[1], LR)
        cosine = utility["normalized_matrix"].cpu().numpy()
        raw_matrix = utility["raw_matrix"].cpu().numpy()
        first_order = utility["first_order_matrix"].cpu().numpy()
        errors = {}
        for label, dim in [("S", None), ("V", 0), ("A", 1), ("D", 2)]:
            model.load_state_dict(checkpoint["model"], strict=True)
            enc.load_state_dict(checkpoint["encoder_optimizer"]); head.load_state_dict(checkpoint["head_optimizer"])
            restore_rng(repeat_rng)
            enc.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True)
            supervised, losses_b, _, _, _ = compute_losses(model, unc, sup, ub)
            total = supervised if dim is None else supervised + LAMBDA_U * losses_b[dim] / 3
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            enc.step(); head.step()
            errors[label] = squared_errors(model, probe, gold_collator, device)
        benefit = np.stack([(errors["S"] - errors[k]).mean(axis=0) for k in DIM])
        for k in range(3):
            for j in range(3):
                raw.append({"repeat": r, "unlabeled_dimension": DIM[k], "target_dimension": DIM[j],
                            "head_cosine": float(cosine[k, j]), "head_raw_utility": float(raw_matrix[k, j]),
                            "head_first_order": float(first_order[k, j]), "full_adam_incremental_benefit": float(benefit[k, j]),
                            "sign_match": int(np.sign(cosine[k, j]) == np.sign(benefit[k, j]))})
        probe_errors.append({"S": errors["S"], **{k: errors[k] for k in DIM}})
        print(f"LOCAL_REPEAT_DONE {r} full_benefit={benefit.tolist()}", flush=True)
    # Bootstrap only after all updates and definitions are complete.
    rng = np.random.default_rng(BOOT_SEED)
    for row in raw:
        r = row["repeat"]; k = row["unlabeled_dimension"]; j = DIM.index(row["target_dimension"])
        diff = probe_errors[r]["S"][:, j] - probe_errors[r][k][:, j]
        bs = np.array([diff[rng.integers(0, 100, 100)].mean() for _ in range(BOOTSTRAPS)])
        row["benefit_ci_low"], row["benefit_ci_high"] = [float(x) for x in np.quantile(bs, [0.025, 0.975])]
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw[0]))
        writer.writeheader(); writer.writerows(raw)
    by_repeat = []
    for r in range(REPEATS):
        rows = [x for x in raw if x["repeat"] == r]
        estimate = [x["head_cosine"] for x in rows]
        actual = [x["full_adam_incremental_benefit"] for x in rows]
        perm = [next(x["head_cosine"] for x in rows if x["unlabeled_dimension"] == DIM[[1, 2, 0][DIM.index(y["unlabeled_dimension"])]]
                     and x["target_dimension"] == y["target_dimension"]) for y in rows]
        by_repeat.append({"repeat": r, "sign_match_9": sum(x["sign_match"] for x in rows) / 9,
                          "spearman_9": rankspearman(estimate, actual),
                          "random_permutation_spearman_9": rankspearman(perm, actual),
                          "per_target_spearman": {j: rankspearman(
                              [x["head_cosine"] for x in rows if x["target_dimension"] == j],
                              [x["full_adam_incremental_benefit"] for x in rows if x["target_dimension"] == j]) for j in DIM}})
    positive = [x for x in raw if x["benefit_ci_low"] > 0]
    negative = [x for x in raw if x["benefit_ci_high"] < 0]
    summary = {"status": "INCONCLUSIVE", "reason": "Await interpretation of fixed four-batch signs/ranks and uncertainty",
               "rows": len(raw), "per_repeat": by_repeat, "sign_match_all": sum(x["sign_match"] for x in raw) / len(raw),
               "spearman_all": rankspearman([x["head_cosine"] for x in raw],
                                              [x["full_adam_incremental_benefit"] for x in raw]),
               "ci_excludes_zero_positive": len(positive), "ci_excludes_zero_negative": len(negative),
               "result_csv_sha256": sha(result_path), "checkpoint_sha256": sha(checkpoint_path),
               "source_sha256_before_after": [plan["source_sha256"], program_hash()],
               "git_commit": git_head()}
    json_write(DOCS / "M1_TARGET_UTILITY_VALIDITY_V2_SUMMARY.json", summary)
    require_hashes(plan)
    print("EVALUATION_DONE", json.dumps(summary), flush=True)


def selftest():
    fit, meta, probe, ulb = checked_id_split()
    assert len(fit) == 320 and len(meta) == 80 and len(probe) == 100 and len(ulb) == 7562
    assert not (set(fit) & set(meta) or set(fit) & set(probe) or set(meta) & set(probe))
    # CPU only: gradient path, output orientation and dimensional benefit sign.
    from torch import nn
    from scripts.vad_research.m1.utility_controller import UtilityController
    h = nn.Linear(2, 3, bias=False)
    with torch.no_grad(): h.weight.zero_()
    x = torch.tensor([[1., 0.], [1., 1.], [-1., 0.]])
    p = h(x)
    u = torch.stack([0.5 * (p[i, i] - 1) ** 2 for i in range(3)])
    m = torch.zeros(4, 2); m[:, 0] = 1
    y = torch.ones(4, 3)
    q = virtual_utility_probe(h, u, m, y, LR)
    n = q["normalized_matrix"]
    assert torch.allclose(torch.diag(n), torch.tensor([1., 2 ** -0.5, -1.], dtype=torch.float64))
    w = UtilityController("diagonal", momentum=0).update(n)
    assert w[0] > w[1] > w[2] and w[2] == 0
    s = torch.randn(4, 3, requires_grad=True); weak = torch.randn(4, 3, requires_grad=True)
    lv = torch.randn(4, 3, requires_grad=True)
    loss = weighted_dimensional_pseudo_mse(s, weak, lv.detach(), torch.ones(3))
    grads = torch.autograd.grad(loss, (s, weak, lv), allow_unused=True)
    assert grads[0] is not None and grads[1] is None and grads[2] is None
    print("CPU_SELFTEST_PASS", json.dumps({"fit": len(fit), "meta": len(meta), "probe": len(probe),
                                           "code_sha256": program_hash()}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["selftest", "prepare", "train", "evaluate"])
    args = p.parse_args()
    if args.mode == "selftest": selftest()
    elif args.mode == "prepare": make_plan()
    elif args.mode == "train": train_reference(load_plan())
    elif args.mode == "evaluate": evaluate(load_plan())


if __name__ == "__main__":
    main()
