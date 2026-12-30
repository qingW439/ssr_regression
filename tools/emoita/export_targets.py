"""Export the T-HS input from four trusted EmoITA distribution teacher files."""
import argparse
from pathlib import Path
import numpy as np
import torch
from src.hdtm.budget_protocol import BudgetProtocol


def export(root, seed, fold, teachers, output):
    if root.resolve().name != '02_EmoITA' or len(teachers) != 4:
        raise ValueError('Expected the Italian root and four teacher inputs')
    protocol = BudgetProtocol(500, seed, fold, root=root)
    protocol.validate()
    ids = protocol.load_u_ids()
    centers = (np.arange(20) + .5) / 20
    values = []
    for j, path in enumerate(teachers):
        with np.load(path, allow_pickle=True) as data:
            if list(data['train_ids']) != list(protocol.teacher_unit(j)[0].id):
                raise ValueError('Incompatible teacher order or training split')
            if list(data['u_ids']) != list(ids):
                raise ValueError('Unlabeled IDs out of order')
            p, v = data['u_probs'], data['u_pred']
            if p.shape != (6000, 3, 20) or v.shape != (6000, 3):
                raise ValueError('Invalid shape')
            if not np.isfinite(p).all() or not np.isfinite(v).all() or p.min() < 0:
                raise ValueError('Invalid probability or value')
            np.testing.assert_allclose(p.sum(-1), 1., atol=2e-6, rtol=0)
            np.testing.assert_allclose(p @ centers, v, atol=2e-6, rtol=0)
            values.append(torch.from_numpy(v))
    with output.open('xb') as fp:
        np.savez(fp, u_ids=np.asarray(ids), target_raw=torch.stack(values).mean(0).numpy(),
                 seed=seed, fold=fold, budget=500)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('seed', type=int)
    parser.add_argument('fold', type=int)
    parser.add_argument('output', type=Path)
    parser.add_argument('teachers', type=Path, nargs=4)
    args = parser.parse_args()
    export(args.root, args.seed, args.fold, args.teachers, args.output)
