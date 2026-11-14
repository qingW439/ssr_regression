#!/usr/bin/env python3
"""Materialise theta_alpha as a normal RoBERTa model directory for the frozen recipe."""
import argparse
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path("/root/autodl-tmp/rankup_project")
RAW = ROOT / "pretrained/roberta-base"
UVR = ROOT / "pretrained/roberta-base-simcse"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    raw = AutoModel.from_pretrained(RAW, local_files_only=True).state_dict()
    uvr = AutoModel.from_pretrained(UVR, local_files_only=True).state_dict()
    assert set(raw) == set(uvr)
    sd = {}
    for k, v in uvr.items():
        r = raw[k]
        assert r.shape == v.shape
        sd[k] = (a.alpha * v.float() + (1 - a.alpha) * r.float()).to(v.dtype) if v.is_floating_point() else v.clone()
    cfg = AutoConfig.from_pretrained(UVR, local_files_only=True)
    m = AutoModel.from_config(cfg)
    m.load_state_dict(sd, strict=True)
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(UVR, local_files_only=True).save_pretrained(out)
    print("WROTE", out, "alpha", a.alpha)


if __name__ == "__main__":
    main()
