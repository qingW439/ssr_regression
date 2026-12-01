#!/usr/bin/env python3
"""CPU-only functional checks; all artifacts stay in an independent temp directory."""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / 'src/hdtm'), str(REPO / 'tools')]
from budget_protocol import BudgetProtocol
from initialization import resolve_init
from artifact_meta import build_meta, meta_json, parse_meta, validate_meta
from hist_loss import hist_loss, decode_corrected
from lb250_status import check_teacher, _formal_config


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = torch.nn.Embedding(32, 16)
        self.encoder = SimpleNamespace(layer=torch.nn.ModuleList([torch.nn.Linear(16, 16)]))
        self.layer = self.encoder.layer
        self.config = SimpleNamespace(hidden_size=16)

    def forward(self, input_ids, attention_mask=None, return_dict=True, **kwargs):
        x = self.embeddings(input_ids)
        for layer in self.layer:
            x = torch.tanh(layer(x))
        return SimpleNamespace(last_hidden_state=x)


class TinyBase:
    seen_paths = []

    def __init__(self, path, dropout=0.1, offline=True):
        self.seen_paths.append(str(path))
        self.encoder = TinyEncoder()
        self.dropout = torch.nn.Dropout(dropout)


def expect_reject(fn, label):
    try:
        fn()
    except (SystemExit, ValueError, RuntimeError, OSError, KeyError):
        return
    raise AssertionError(f'{label} unexpectedly accepted')


def main():
    torch.manual_seed(123)
    P = BudgetProtocol(500, 0, 1, protocol='v2', init='raw')
    tr, ho = P.student_unit()
    uids, texts = P.load_unlabeled()
    assert len(tr) == 400 and len(ho) == 100 and len(uids) == len(texts) == 6000
    init = resolve_init('raw', 'v2')
    expect_reject(lambda: resolve_init('uvr_legacy', 'v2'), 'legacy UVR')
    try:
        uvr = resolve_init('uvr_v2', 'v2')
        uvr_status = 'PASS'
    except SystemExit:
        uvr, uvr_status = None, 'BLOCKED'
    modules = [
        ('teacher', load('cpu_teacher', 'src/hdtm/train_teacher_hist.py'), 'HistVAD'),
        ('hs', load('cpu_hs', 'src/baselines/train_hist.py'), 'HistVAD'),
        ('hdtm', load('cpu_hdtm', 'src/hdtm/train_hdt.py'), 'HistVAD'),
        ('pce', load('cpu_pce', 'src/hdtm/pretrain_vad_repr.py'), 'VADReprModel'),
    ]
    batch = {'input_ids': torch.randint(0, 32, (3, 7)),
             'attention_mask': torch.ones((3, 7), dtype=torch.long)}
    y = torch.full((3, 3), 0.5)
    checked = []
    for name, mod, cls in modules:
        with patch.object(mod, 'RobertaVADRegressor', TinyBase):
            model = getattr(mod, cls)(init.path)
            out = model(**batch)
            logits = out[0] if isinstance(out, tuple) else out
            assert logits.shape == (3, 3, 20), (name, logits.shape)
            if name == 'hdtm':
                q = torch.softmax(torch.randn_like(logits), dim=-1)
                for arm in ('hdtm', 'hdtd'):
                    target = mod.gaussian_target(decode_corrected(torch.log(q))) if arm == 'hdtm' else q
                    loss = hist_loss(logits, y) + 0.25 * -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()
                    loss.backward(retain_graph=True)
                    checked.append(arm)
            else:
                hist_loss(logits, y).backward()
                checked.append(name)
            assert any(p.grad is not None and torch.isfinite(p.grad).all()
                       for p in model.parameters())
    rankup = load('cpu_rankup', 'scripts/vad_research/train_rankup3d_oof.py')
    with patch.object(rankup.AutoModel, 'from_pretrained', return_value=TinyEncoder()):
        model = rankup.RankUpVAD(str(init.path))
        value, arc = model(**batch)
        assert value.shape == (3, 3) and arc.shape == (3, 3, 2)
        loss = F.l1_loss(value, y) + rankup.soft_ce(rankup.pair_logits(arc, 0),
                                                     rankup.label_pair_targets(y)[:, :, 0]).mean()
        loss.backward()
        assert any(p.grad is not None for p in model.parameters())
        checked.append('rankup')
    assert TinyBase.seen_paths == [str(init.path)] * 4
    # Real fused probability math and independently saved/restored artifacts.
    q = torch.softmax(torch.randn(4, 3, 3, 20), dim=-1).mean(0)
    fused = decode_corrected(torch.log(q))
    meta = build_meta(P, init_sha256=init.weight_sha256, target='gauss')
    with tempfile.TemporaryDirectory(prefix='m1_v2_cpu_') as td:
        root = Path(td)
        np.savez(root / 'fused.npz', q=q.numpy(), value=fused.numpy(), meta=meta_json(meta))
        z = np.load(root / 'fused.npz')
        validate_meta(str(z['meta']), P, {'init_sha256': init.weight_sha256}, 'fused')
        assert np.allclose(decode_corrected(torch.log(torch.from_numpy(z['q']))).numpy(), z['value'])
        torch.save({'meta': meta, 'encoder': {'tiny': torch.ones(1)}}, root / 'pce.pth')
        ck = torch.load(root / 'pce.pth', map_location='cpu', weights_only=False)
        validate_meta(ck['meta'], P, {'init_sha256': init.weight_sha256}, 'pce')
        assert parse_meta(meta_json(meta)) == parse_meta(meta)
        bad = dict(meta, budget=250)
        expect_reject(lambda: validate_meta(bad, P, {}, 'bad-budget'), 'bad budget')
        bad = dict(meta, init_sha256='0' * 64)
        expect_reject(lambda: validate_meta(bad, P, {'init_sha256': init.weight_sha256}, 'bad-init'), 'bad init')
        bad = dict(meta, uids_sha256='0' * 64)
        expect_reject(lambda: validate_meta(bad, P, {}, 'bad-uids'), 'bad upstream')
        (root / 'corrupt.npz').write_bytes(b'corrupt')
        expect_reject(lambda: np.load(root / 'corrupt.npz'), 'corrupt cache')
    assert check_teacher(P, 0), 'missing formal teacher must not be reusable'
    cfg = {'protocol': 'v2', 'budget': 500, 'seed': 0, 'fold': 1, 'init': 'raw',
           'batch_size': 16, 'lr': 1e-5, 'weight_decay': 5e-4, 'layer_decay': 0.75,
           'device': 'cuda', 'arm': 'hs', 'steps': 3200, 'readout_steps': 96,
           'readout_lr': 5e-6, 'readout_wd': 0.01, 'lambda_u': 0.25}
    assert not _formal_config(cfg, P, arm='hs')
    assert _formal_config(dict(cfg, steps=10), P, arm='hs')
    print(json.dumps({'status': 'PASS', 'cpu_paths': checked, 'train_rows': len(tr),
                      'hold_rows': len(ho), 'unlabeled_rows': len(uids),
                      'uvr_v2_status': uvr_status, 'paper_result': False}))


if __name__ == '__main__':
    main()
