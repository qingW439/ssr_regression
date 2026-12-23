import os,random,hashlib,pickle
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from src.hdtm.hist_loss import K,gaussian_target,decode_corrected

ASSETS=Path(os.environ.get('SSR_ASSETS','./assets'))
def objective(logits, value, kind, alpha=None):
    if kind!='ce' or alpha is not None:raise ValueError(kind)
    ce=-(gaussian_target(value)*logits.log_softmax(dim=-1)).sum(-1).mean()
    return ce,dict(ce=ce)

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def checked_prob(p):
    require(p.ndim == 3 and p.shape[1:] == (3, K), "expected (N,3,20)")
    require(torch.isfinite(p).all() and p.min() >= 0, "invalid mass")
    require((p.sum(-1) - 1).abs().max() <= 1e-5, "unnormalized cache")
    return p

def decode(p):
    return decode_corrected(p.clamp_min(1e-12).log())

def digest(value):
    h = hashlib.sha256()

    def add(x):
        if isinstance(x, torch.Tensor):
            h.update(str((tuple(x.shape), x.dtype)).encode())
            h.update(memoryview(x.detach().cpu().contiguous().numpy().reshape(-1)))
        elif isinstance(x, dict):
            for key in sorted(x):
                add(key)
                add(x[key])
        elif isinstance(x, (tuple, list)):
            for part in x:
                add(part)
        else:
            h.update(repr(x).encode())
    add(value)
    return h.hexdigest()

def state(model, opt):
    rng = [random.getstate(), np.random.get_state(), torch.get_rng_state()]
    if next(model.parameters()).is_cuda:
        rng.append(torch.cuda.get_rng_state())
    return dict(model=digest(model.state_dict()), optimizer=digest(opt.state_dict()),
                rng=digest(rng), scheduler=None, amp=False, accumulation=1)

def optimizer_manifest(model, opt, recipe, readout=False):
    names = {id(p): name for name, p in model.named_parameters()}
    seen = set()
    rows = []
    for group_id, group in enumerate(opt.param_groups):
        for p in group["params"]:
            name = names.get(id(p))
            require(name and name not in seen and p.requires_grad, "foreign/duplicate/frozen parameter")
            seen.add(name)
            if readout:
                expected = recipe["readout_lr"]
            else:
                n = len(model.encoder.encoder.layer)
                power = n if name.startswith("encoder.embeddings.") else 0
                if name.startswith("encoder.encoder.layer."):
                    power = n - 1 - int(name.split(".")[3])
                expected = recipe["lr"] * recipe["layer_decay"] ** power
            require(abs(group["lr"] - expected) < 1e-15, f"LR mismatch {name}")
            require(group["weight_decay"] == recipe["readout_wd" if readout else "weight_decay"],
                    "weight decay mismatch")
            rows.append(dict(name=name, group=group_id, lr=group["lr"], wd=group["weight_decay"],
                             elements=p.numel(), requires_grad=p.requires_grad))
    omitted = [k for k in names.values() if k not in seen]
    # Original HistVAD pools last_hidden_state itself. It discards pooler_output.
    require(all(k.startswith("encoder.pooler.") for k in omitted), omitted)
    return dict(parameters=rows, omitted=omitted,
                frozen=[n for n, p in model.named_parameters() if not p.requires_grad])

def fingerprint(dev):
    h = hashlib.sha256()
    h.update(pickle.dumps((random.getstate(), np.random.get_state())))
    h.update(torch.get_rng_state().numpy().tobytes())
    if dev.type == 'cuda':
        h.update(torch.cuda.get_rng_state(dev).cpu().numpy().tobytes())
    return h.hexdigest()

@contextmanager
def observation(model, dev):
    modes = [(m, m.training) for m in model.modules()]
    py, np_state = random.getstate(), np.random.get_state()
    before = fingerprint(dev)
    try:
        with torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
            yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        for m, train in modes:
            m.training = train
        if before != fingerprint(dev):
            raise RuntimeError('evaluation changed RNG state')
