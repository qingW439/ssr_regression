#!/usr/bin/env python3
"""Build the GGL teacher-fusion cache (V/A gaussian probs + D linear probs averaged)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src/hdtm'))
from hist_loss import decode_expectation  # noqa: E402


def main():
    out = A / 'm1_hdt_gate/fused_ggl'
    out.mkdir(parents=True, exist_ok=True)
    rep = {}
    for s, f in [(0, 1), (1, 2), (2, 3)]:
        probs = []
        for j in range(4):
            z = np.load(A / f'm1_hdt_gate/teachers_targets/ggl_s{s}_f{f}_j{j}.npz', allow_pickle=True)
            probs.append(torch.tensor(z['u_probs'], dtype=torch.float32))
        Q = torch.stack(probs).mean(0)
        Q = Q / Q.sum(-1, keepdim=True).clamp_min(1e-12)
        val = decode_expectation(torch.log(Q.clamp_min(1e-12)))
        np.savez(out / f'B_s{s}_f{f}.npz',
                 u_ids=np.load(A / 'm1_v2_assets/u_ids.npy', allow_pickle=True),
                 u_probs=Q.numpy().astype(np.float32), u_value=val.numpy().astype(np.float32))
        rep[f's{s}_f{f}'] = {'std': [round(float(x), 4) for x in val.std(0)]}
        print(f's{s}f{f} ok std={rep[f"s{s}_f{f}"]["std"]}', flush=True)
    (A / 'm1_report/GGL_FUSED.json').write_text(json.dumps(rep, indent=2) + '\n')


if __name__ == '__main__':
    main()
