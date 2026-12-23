"""Checkpoint only a single unfinished candidate, including the sampling position."""
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def batches(n, batch_size, seed, consumed=0):
    """Match train_hdt's private, shuffled DataLoader, including short batches."""
    loader = DataLoader(range(n), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    while True:
        for indices in loader:
            if consumed:
                consumed -= 1
            else:
                yield indices


def atomic_write(path, writer):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as tmp:
        writer(tmp)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def save_json(path, value):
    blob = (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    atomic_write(path, lambda f: f.write(blob))


def save_progress(path, identity, step, model, opt, history):
    # Avoid pickle-only NumPy arrays in a weights_only checkpoint.
    name, keys, pos, flag, cached = np.random.get_state()
    payload = dict(identity=identity, step=step, model=model.state_dict(),
                   optimizer=opt.state_dict(), history=history,
                   python=random.getstate(), numpy=(name, keys.tolist(), pos, flag, cached),
                   cpu=torch.get_rng_state(),
                   cuda=torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None)
    atomic_write(path, lambda f: torch.save(payload, f))


def load_progress(path, identity, model, opt):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["identity"] != identity:
        raise ValueError("unit inputs or source changed, abort resume")
    model.load_state_dict(saved["model"], strict=True)
    opt.load_state_dict(saved["optimizer"])
    random.setstate(saved["python"])
    name, keys, pos, flag, cached = saved["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, flag, cached))
    torch.set_rng_state(saved["cpu"])
    if saved["cuda"] is not None:
        torch.cuda.set_rng_state(saved["cuda"])
    return saved["step"], saved["history"]
