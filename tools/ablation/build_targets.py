"""Build explicit student targets from trusted EmoBank probability archives."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "src/hdtm")]
from ablation_config import output_path
from budget_protocol import BudgetProtocol, _sha256_file, _sha256_list
from hist_loss import bin_centers, decode_corrected

MODES = ("direct_distribution", "expectation_gaussian", "corrected_gaussian")


def probabilities(data, ids):
    q = torch.tensor(data["u_probs"], dtype=torch.float32)
    if list(data["u_ids"]) != ids or q.shape != (6000, 3, 20):
        raise ValueError("probabilities do not match the protocol IDs or shape")
    if not q.isfinite().all() or (q < 0).any() or not torch.allclose(
        q.sum(-1), torch.ones_like(q[..., 0]), atol=1e-5, rtol=0
    ):
        raise ValueError("invalid teacher probabilities")
    return q


def expectation(q):
    return (q * bin_centers(dtype=q.dtype)).sum(-1)


def build(protocol, source, out, mode, single=False):
    out = output_path(protocol.root, out)
    if out.suffix != ".npz":
        raise ValueError("output must end in .npz")
    ids = protocol.load_u_ids()
    with np.load(source, allow_pickle=True) as data:
        q = probabilities(data, ids)
        if single:
            train, hold = protocol.student_unit()
            if list(data["train_ids"]) != list(train["id"]) or len(data["hold_ids"]):
                raise ValueError("single teacher must use exactly the outer training set")
            q = q / q.sum(-1, keepdim=True)
            teacher_hash = _sha256_list(data["train_ids"])
        else:
            teacher_hash = None
        values = expectation(q)
        if mode == "corrected_gaussian":
            values = decode_corrected(q.clamp_min(1e-12).log())
    source_paths = [source] if single else [protocol.teacher_path(j) for j in range(4)]
    identity = {
        "target_mode": mode, "source_sha256": _sha256_file(source),
        "teacher_files": [{"sha256": _sha256_file(p), "path": str(p)} for p in source_paths],
        "teacher_train_ids_sha256": teacher_hash,
        "u_ids_sha256": protocol.u_ids_sha256(), "budget": protocol.budget,
        "seed": protocol.seed, "fold": protocol.fold,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez(stream, u_ids=np.array(ids, dtype=str), u_probs=q.numpy(),
                 u_value=values.numpy(), u_ids_sha256=protocol.u_ids_sha256())
    with out.with_suffix(".json").open("x") as stream:
        json.dump(identity, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "source", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("budget", "seed", "fold"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    build(BudgetProtocol(args.budget, args.seed, args.fold, root=args.assets),
          args.source, args.out, args.mode, args.single)


if __name__ == "__main__":
    main()
