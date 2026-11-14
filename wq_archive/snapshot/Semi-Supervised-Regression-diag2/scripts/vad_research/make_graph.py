#!/usr/bin/env python3
"""Build the label-free UVR-SimCSE kNN graph used by NCCT.

Only unlabeled text features are used.  The graph is a representation-space
neighbour graph, not a pseudo-label graph; no VAD labels are read.
"""
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/rankup_project")
SRC = ROOT / "Semi-Supervised-Regression-vcc/outputs/audit_e0/vcc_gate_features.npz"
OUT = ROOT / "Semi-Supervised-Regression-diag2/outputs/diag2"
K = 10


def main():
    z = np.load(SRC, allow_pickle=True)
    ids = list(z["corpus_ids"])
    F = z["corpus_simcse"].astype(np.float32)
    F = F / np.clip(np.linalg.norm(F, axis=1, keepdims=True), 1e-8, None)
    n = len(F)
    pairs = np.empty((n * K, 2), dtype=np.int32)
    vals = np.empty(n * K, dtype=np.float32)
    ptr = 0
    for i in range(0, n, 512):
        sim = F[i:i + 512] @ F.T
        for r in range(sim.shape[0]):
            row = sim[r]
            row[i + r] = -2.0
            j = np.argpartition(-row, K)[:K]
            j = j[np.argsort(-row[j])]
            pairs[ptr:ptr + K, 0] = i + r
            pairs[ptr:ptr + K, 1] = j
            vals[ptr:ptr + K] = row[j]
            ptr += K
    assert ptr == len(pairs)
    np.savez_compressed(OUT / "uvr_graph_pairs.npz", ids=np.array(ids, dtype=object),
                        pairs=pairs, sim=vals, k=np.array(K),
                        source_sha256=np.array(hashlib.sha256(Path(SRC).read_bytes()).hexdigest()))
    print("WROTE", OUT / "uvr_graph_pairs.npz", pairs.shape, "n=", n, "k=", K)


if __name__ == "__main__":
    main()
