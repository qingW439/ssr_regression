"""RankUp adaptation. All dimensions must have valid predictions before refresh."""
import copy
import hashlib
import json
import numpy as np
import torch


class CoveredRDA:
    period = 1024

    def __init__(self, ids, labels):
        keys = list(map(str, ids))
        if len(set(keys)) != len(keys) or len(keys) != 6000:
            raise ValueError("expected 6000 unique IDs")
        self.gold = torch.as_tensor(labels, dtype=torch.float32).detach().cpu()
        if self.gold.ndim != 2 or self.gold.shape[1] != 3 or not torch.isfinite(self.gold).all():
            raise ValueError("expected finite VAD labels")
        self.gold = self.gold.sort(0).values
        self.identity = hashlib.sha256(json.dumps(keys).encode() + self.gold.numpy().tobytes()).hexdigest()
        self.raw = torch.zeros(len(keys), 3)
        self.valid = torch.zeros(len(keys), dtype=torch.bool)
        self.table = torch.zeros_like(self.raw)
        self.last_refresh = None
        self.next_step = 0

    def state_dict(self):
        return copy.deepcopy(dict(identity=self.identity, period=self.period, raw=self.raw,
                                  valid=self.valid, table=self.table,
                                  last_refresh=self.last_refresh, next_step=self.next_step))

    def load_state_dict(self, state):
        if set(state) != set(self.state_dict()) or state['identity'] != self.identity or state['period'] != self.period:
            raise ValueError("RDA identity mismatch")
        for key in ('raw', 'table', 'valid'):
            x, like = state[key], getattr(self, key)
            if x.shape != like.shape or x.dtype != like.dtype or not torch.isfinite(x).all():
                raise ValueError(key)
        last, step = state['last_refresh'], state['next_step']
        if step < 0 or (last is not None) != bool(state['valid'].all()):
            raise ValueError("invalid coverage")
        if last is not None and not (0 <= last < step <= last + self.period):
            raise ValueError("invalid refresh clock")
        for key in ('raw', 'table', 'valid', 'last_refresh', 'next_step'):
            setattr(self, key, copy.deepcopy(state[key]))

    @torch.no_grad()
    def update(self, step, indices, predictions):
        idx = torch.as_tensor(indices, device='cpu')
        if step != self.next_step or idx.dtype != torch.long or idx.ndim != 1 or not idx.numel():
            raise ValueError("unexpected step or indices")
        if idx.unique().numel() != idx.numel() or idx.min() < 0 or idx.max() >= len(self.raw):
            raise ValueError("bad sample index")
        if predictions.shape != (len(idx), 3) or not torch.isfinite(predictions).all():
            raise ValueError("bad regression values")
        self.raw[idx] = predictions.detach().float().cpu()
        self.valid[idx] = True
        self.next_step += 1
        if not self.valid.all():
            return None
        if self.last_refresh is None or step - self.last_refresh == self.period:
            for d in range(3):
                q = np.interp(np.linspace(0, 1, len(self.raw)),
                              np.linspace(0, 1, len(self.gold)), self.gold[:, d].numpy())
                self.table[torch.argsort(self.raw[:, d]), d] = torch.FloatTensor(q)
            self.last_refresh = step
        return self.table[idx].clone().to(predictions)
