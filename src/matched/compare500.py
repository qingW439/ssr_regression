"""Single-batch kernels for the development comparison. No launcher or queue."""
import copy
import hashlib
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

import wq_paths
from src.baselines.train_m1_clean import RobertaVADRegressor, UVR, param_groups, BudgetProtocol
from src.matched.backbone import RobertaVADArc, layerwise_groups, set_seed
from src.matched.consistency500 import consistency, update_ema
from src.matched.covered_rda import CoveredRDA
from src.matched.pair500 import pair_terms, arc_forward
from src.matched.scalar_clss import terms


class Stream:
    """Reconstruct the current shuffled epoch from the epoch-start generator."""
    def __init__(self, count, size, seed):
        self.gen = torch.Generator().manual_seed(seed)
        self.loader = DataLoader(range(count), batch_size=size, shuffle=True, generator=self.gen)
        self.reset()

    def reset(self):
        self.start = self.gen.get_state()
        self.it = iter(self.loader)
        self.offset = 0

    def take(self):
        if self.offset == len(self.loader):
            self.reset()
        self.offset += 1
        return next(self.it)

    def state(self):
        return self.start.clone(), self.offset

    def restore(self, state):
        start, n = state
        if not 0 <= n <= len(self.loader):
            raise ValueError('bad offset')
        self.gen.set_state(start)
        self.reset()
        for _ in range(n):
            self.take()


def encode(tokenizer, texts, device):
    data = tokenizer(list(texts), padding=True, truncation=True, max_length=128, return_tensors='pt')
    return {k: v.to(device) for k, v in data.items()}


def scalar(model, batch):
    hidden = model.encoder(**batch, return_dict=True).last_hidden_state
    m = batch['attention_mask'][:, :, None].to(hidden)
    pooled = model.dropout((hidden * m).sum(1) / m.sum(1).clamp_min(1))
    return model.head(pooled), pooled


class Unit:
    """Step-level comparison interface. Each scalar axis owns a separate model."""
    def __init__(self, method, seed, fold, device, axis=None):
        if method not in ('mlp', 'pi', 'mt', 'clss', 'rda', 'rcus'):
            raise ValueError(method)
        if seed not in range(3) or fold not in range(5) or wq_paths.DATASET not in ('emobank', 'emoita'):
            raise ValueError('outside 500 comparison scope')
        if (method == 'clss' and axis not in (0, 1, 2)) or (method != 'clss' and axis is not None):
            raise ValueError('axis required only for CLSS')
        set_seed(1000 * seed + fold)
        self.method, self.device, self.axis = method, device, axis
        self.tok = AutoTokenizer.from_pretrained(str(UVR), local_files_only=True, use_fast=True)
        protocol = BudgetProtocol(500, seed, fold)
        tr, _ = protocol.student_unit()
        if len(tr) != 400:
            raise ValueError('wrong split')
        self.y = torch.tensor(tr[['V_norm', 'A_norm', 'D_norm']].values, dtype=torch.float32)
        self.ltext = list(tr.text)
        ids, self.utext = protocol.load_unlabeled() if method != 'mlp' else ([], [])
        if method != 'mlp' and (len(ids) != 6000 or len(set(ids)) != len(ids)):
            raise ValueError('wrong pool')
        signature = [wq_paths.DATASET, 500, method, axis, seed, fold, list(map(str, tr.id)),
                     self.y.tolist(), list(map(str, ids)), self.ltext, self.utext]
        self.identity = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
        self.pair = method in ('rda', 'rcus')
        self.cache = CoveredRDA(ids, self.y) if method == 'rda' else None
        self.batch = 8 if method in ('rcus', 'clss') else 16
        self.teacher = None
        if self.pair:
            model = RobertaVADArc(initialization=UVR)
            group_fn = layerwise_groups
        else:
            model = RobertaVADRegressor(str(UVR), dropout=.1, offline=True)
            if method == 'clss':
                model.head[-1] = torch.nn.Linear(model.head[-1].in_features, 1)
            group_fn = param_groups
        self.model = model.to(device)
        if method == 'mt':
            self.teacher = copy.deepcopy(self.model).eval().requires_grad_(False)
        self.opt = torch.optim.AdamW(group_fn(self.model, 1e-5, .75), weight_decay=.0005)
        covered = [id(p) for g in self.opt.param_groups for p in g['params']]
        omitted = [n for n, p in self.model.named_parameters() if id(p) not in covered]
        if len(set(covered)) != len(covered) or any('.pooler.' not in n for n in omitted):
            raise ValueError('optimizer coverage')
        ls = 1000 * seed + fold if self.pair else 31000 + 100 * seed + fold
        us = (2000 if self.pair else 19000) + 100 * seed + fold
        self.streams = [Stream(400, self.batch, ls)]
        if ids:
            self.streams.append(Stream(6000, 16 if method == 'clss' else self.batch, us))
        self.fold = fold
        self.step = 0
        self.phase = 'base'

    def readout(self):
        if self.phase != 'base':
            raise RuntimeError('readout already started')
        if self.teacher is not None:
            self.model.load_state_dict(self.teacher.state_dict(), strict=True)
        self.model.train()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=5e-6, weight_decay=.01)
        self.phase, self.step = 'readout', 0
        self.streams = [Stream(400, self.batch, 17000 + self.fold)]

    def forward(self, batch):
        if self.pair:
            return arc_forward(self.model, batch)[0]
        if self.axis is not None:
            return scalar(self.model, batch)[0]
        return self.model(**batch)

    def objective(self):
        self.model.train()
        li = self.streams[0].take()
        lb = encode(self.tok, [self.ltext[i] for i in li], self.device)
        y = self.y[li].to(self.device)
        if self.axis is not None:
            y = y[:, self.axis:self.axis + 1]
        info = {'step': self.step, 'phase': self.phase, 'labeled': li.tolist()}
        if self.phase == 'readout' or self.method == 'mlp':
            return {'l1': (F.l1_loss(self.forward(lb), y), 1.)}, info
        ui = self.streams[1].take()
        info['unlabeled'] = ui.tolist()
        ub = encode(self.tok, [self.utext[i] for i in ui], self.device)
        if self.pair:
            return pair_terms(self.model, lb, y, ub, self.tok, ui, self.step, self.cache, info), info
        if self.method == 'clss':
            return terms(*scalar(self.model, lb), y, *scalar(self.model, ub), info), info
        loss = F.l1_loss(self.forward(lb), y)
        return dict(l1=(loss, 1.), consistency=consistency(self.model, self.teacher, ub,
                                                         self.tok, self.step, info)), info

    def update(self, parts):
        if self.step >= (3200 if self.phase == 'base' else 96):
            raise RuntimeError('end of phase')
        self.opt.zero_grad(set_to_none=True)
        total = sum(loss * scale for loss, scale in parts.values())
        if not torch.isfinite(total):
            raise FloatingPointError('loss')
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.opt.step()
        if self.teacher is not None and self.phase == 'base':
            update_ema(self.teacher, self.model)
        self.step += 1
        return float(norm)

    def save(self, file):
        """Serialize synchronously between updates. Caller owns atomic publication."""
        torch.save(dict(version=1, identity=self.identity, model=self.model.state_dict(),
                        phase=self.phase, step=self.step, optimizer=self.opt.state_dict(),
                        cache=self.cache.state_dict() if self.cache else None,
                        teacher=self.teacher.state_dict() if self.teacher is not None else None,
                        streams=[s.state() for s in self.streams], cpu=torch.get_rng_state(),
                        gpu=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                        numpy=np.random.get_state(), python=random.getstate()), file)

    def restore(self, trusted_file):
        """Load only trusted local optimizer snapshots with the same software and device."""
        z = torch.load(trusted_file, map_location='cpu', weights_only=False)
        if z['identity'] != self.identity or z['version'] != 1:
            raise ValueError('different unit')
        if z['phase'] == 'readout' and self.phase == 'base':
            self.readout()
        if self.phase != z['phase']:
            raise ValueError('different phase')
        self.step = z['step']
        self.model.load_state_dict(z['model'], strict=True)
        self.opt.load_state_dict(z['optimizer'])
        if self.teacher is not None:
            self.teacher.load_state_dict(z['teacher'], strict=True)
        if self.cache:
            self.cache.load_state_dict(z['cache'])
            if self.phase == 'base' and self.cache.next_step != self.step:
                raise ValueError('cache clock')
        for s, state in zip(self.streams, z['streams'], strict=True):
            s.restore(state)
        random.setstate(z['python'])
        np.random.set_state(z['numpy'])
        torch.set_rng_state(z['cpu'])
        if z['gpu']:
            torch.cuda.set_rng_state_all(z['gpu'])
