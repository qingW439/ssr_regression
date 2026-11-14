#!/usr/bin/env python3
"""Verify that the JSR ctrl 1600-step fit reproduces the stored component-1 base.pth.

Compares state-dict tensors (file sha differs because the new checkpoint carries extra keys).
Writes a small JSON next to the pilot outputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    new = torch.load(a.new, map_location="cpu", weights_only=False)["model"]
    ref = torch.load(a.ref, map_location="cpu", weights_only=False)["model"]
    same_keys = list(new.keys()) == list(ref.keys())
    max_diff, worst = 0.0, None
    if same_keys:
        for k in ref:
            d = float((new[k].float() - ref[k].float()).abs().max().item())
            if d > max_diff:
                max_diff, worst = d, k
    out = {"new": str(a.new), "ref": str(a.ref), "same_keys": same_keys,
           "max_abs_diff": max_diff, "worst_key": worst,
           "bitwise_identical": bool(same_keys and max_diff == 0.0)}
    a.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
