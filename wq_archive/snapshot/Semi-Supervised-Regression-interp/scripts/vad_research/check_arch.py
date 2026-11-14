#!/usr/bin/env python3
"""Architecture / initialisation-chain audit for raw<->UVR parameter interpolation."""
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path("/root/autodl-tmp/rankup_project")
RAW = ROOT / "pretrained/roberta-base"
UVR = ROOT / "pretrained/roberta-base-simcse"
OUT = ROOT / "Semi-Supervised-Regression-interp/outputs/interp"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    cr = AutoConfig.from_pretrained(RAW, local_files_only=True)
    cu = AutoConfig.from_pretrained(UVR, local_files_only=True)
    mr = AutoModel.from_pretrained(RAW, local_files_only=True).state_dict()
    mu = AutoModel.from_pretrained(UVR, local_files_only=True).state_dict()
    keys = sorted(set(mr) | set(mu))
    missing_r = [k for k in keys if k not in mr]
    missing_u = [k for k in keys if k not in mu]
    shape_bad = [k for k in keys if k in mr and k in mu and mr[k].shape != mu[k].shape]
    dtype_bad = [k for k in keys if k in mr and k in mu and mr[k].dtype != mu[k].dtype]
    diffs = {}
    for k in keys:
        if k in mr and k in mu and mr[k].shape == mu[k].shape and mr[k].is_floating_point():
            d = (mu[k].float() - mr[k].float())
            diffs[k] = {"rel_l2": float(d.norm() / mr[k].float().norm().clamp_min(1e-12)),
                        "max_abs": float(d.abs().max())}
    # alpha=1 must be bitwise identical to UVR
    interp1 = {k: (1.0 * mu[k].float() + 0.0 * mr[k].float() if k in mr else mu[k]) for k in mu}
    exact = all(torch.equal(interp1[k].to(mu[k].dtype), mu[k]) for k in mu)
    tok_r = AutoTokenizer.from_pretrained(RAW, local_files_only=True)
    tok_u = AutoTokenizer.from_pretrained(UVR, local_files_only=True)
    rep = {
        "config_equal": {k: getattr(cr, k) == getattr(cu, k) for k in
                         ("model_type", "architectures", "hidden_size", "num_hidden_layers",
                          "num_attention_heads", "vocab_size", "intermediate_size")},
        "raw_config": {k: getattr(cr, k) for k in
                       ("model_type", "architectures", "hidden_size", "num_hidden_layers",
                        "num_attention_heads", "vocab_size", "intermediate_size")},
        "uvr_config": {k: getattr(cu, k) for k in
                       ("model_type", "architectures", "hidden_size", "num_hidden_layers",
                        "num_attention_heads", "vocab_size", "intermediate_size")},
        "n_keys": len(keys), "missing_in_raw": missing_r, "missing_in_uvr": missing_u,
        "shape_mismatch": shape_bad, "dtype_mismatch": dtype_bad,
        "alpha1_bitwise_equal_uvr": bool(exact),
        "tokenizer_vocab_equal": tok_r.get_vocab() == tok_u.get_vocab(),
        "tokenizer_vocab_sha_raw": hashlib.sha256(
            json.dumps(tok_r.get_vocab(), sort_keys=True).encode()).hexdigest(),
        "tokenizer_vocab_sha_uvr": hashlib.sha256(
            json.dumps(tok_u.get_vocab(), sort_keys=True).encode()).hexdigest(),
        "raw_model_sha256": sha(RAW / "model.safetensors"),
        "uvr_model_sha256": sha(UVR / "model.safetensors"),
        "diff_summary": {
            "mean_rel_l2": float(sum(v["rel_l2"] for v in diffs.values()) / len(diffs)),
            "max_rel_l2": float(max(v["rel_l2"] for v in diffs.values())),
            "min_rel_l2": float(min(v["rel_l2"] for v in diffs.values())),
        },
        "largest_diffs": sorted(diffs.items(), key=lambda kv: -kv[1]["rel_l2"])[:12],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "arch_audit.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
