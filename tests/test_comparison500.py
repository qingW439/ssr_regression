"""Small deterministic checks. No training or corpus needed."""
import copy
import numpy as np
import torch
from src.matched.scalar_clss import terms, ordinal_safe, ordinal, ranking
from src.matched.consistency500 import strong, consistency, update_ema
from src.matched.compare500 import Stream
from src.matched.covered_rda import CoveredRDA
from src.matched.pair500 import pair_terms


class Tokens:
    mask_token_id = 103
    all_special_ids = [0, 100, 101, 102, 103, 104]


class Pair(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.arc = torch.nn.Linear(4, 6)
        self.regressor = torch.nn.Linear(4, 3)
        self.scale = scale
        self.calls = 0

    def forward(self, ids, mask):
        self.calls += 1
        x = torch.arange(len(ids), dtype=torch.float32)[:, None]
        h = torch.cat([x, x.cos(), x.sin(), x / 2], 1)
        a = self.arc(h).view(-1, 3, 2)
        if self.calls == 2:
            a = a.detach().zero_()
            a[:, :, 0] = x * self.scale
        return self.regressor(h), h, a


def test_pair():
    torch.manual_seed(17)
    np.random.seed(17)
    tok = Tokens()
    ids = torch.tensor([[101, 200, 201, 102, 0]] * 8)
    b = dict(input_ids=ids, attention_mask=ids.ne(0))
    assert strong(b, tok, 1.)['input_ids'][0].tolist() == [101, 103, 103, 102, 0]
    y = torch.rand(8, 3)
    for key in ['rcus', 'rda']:
        for scale in [0., 7.]:
            h = CoveredRDA(range(6000), y) if key == 'rda' else None
            model = Pair(scale)
            info = {}
            out = pair_terms(model, b, y, b, tok, torch.arange(8), 0, h, info)
            assert 'rda' not in out
            loss, weight = out['unlabeled_arc']
            g = torch.autograd.grad(weight * loss, model.arc.weight)[0]
            assert bool(g.norm() > 0) == bool(scale)
            assert info['accepted'] == [56 if scale else 0] * 3
            print('constructed', key, scale, info, float(g.norm()))


def test_clss():
    torch.manual_seed(27)
    for y in [torch.ones(8), torch.arange(8.), torch.arange(8.) // 2]:
        x = torch.randn(8, 6, requires_grad=True)
        info = {}
        v = ordinal_safe(x, y, info)
        assert torch.isfinite(v) and torch.isfinite(torch.autograd.grad(v, x)[0]).all()
        if len(y.unique()) == 4:
            torch.testing.assert_close(v, ordinal.ordinal_entropy(x, y))
        print('ordinal', len(y.unique()), info, float(v.detach()))
    for n in (2, 4, 8, 16):
        counts = dict(raw_f=0, weighted_f=0, raw_p=0, weighted_p=0)
        for i in range(65):
            f = (torch.randn(n, 16) if i else torch.ones(n, 16)).requires_grad_()
            p = (torch.randn(n, 1) if i else torch.ones(n, 1)).requires_grad_()
            parts = terms(torch.rand(8, 1), x, y[:, None], p, f, {})
            for k, z, suffix in [('feature', f, 'f'), ('prediction', p, 'p')]:
                value, weight = parts[k]
                for name, factor in [('raw_', 1.), ('weighted_', weight)]:
                    g = torch.autograd.grad(value * factor, z, retain_graph=True)[0]
                    assert torch.isfinite(g).all()
                    counts[name + suffix] += int(i > 0 and g.norm() > 0)
        print('scalar64', n, counts)
        if n == 2:
            assert not any(counts.values())
    try:
        ordinal_safe(x, torch.rand(8, 3), {})
        raise AssertionError('accepted VAD labels')
    except ValueError:
        pass
    r = torch.randn(8, 8, requires_grad=True)
    d = torch.randn_like(r)
    got = torch.autograd.grad(ranking.TrueRanker.apply(r, 2.), r, d)[0]
    torch.testing.assert_close(got, (ranking.rank_normalised(r + 2 * d) - ranking.rank_normalised(r)) / (2 + 1e-8))


def test_state():
    s = Stream(400, 16, 31000)
    for _ in range(24):
        s.take()
    state = s.state()
    expected = [s.take() for _ in range(3)]
    s.restore(state)
    for v in expected:
        assert torch.equal(v, s.take())
    net = torch.nn.Linear(6, 3)
    teacher = copy.deepcopy(net).requires_grad_(False).eval()
    old = teacher.weight.clone()
    with torch.no_grad():
        net.weight.add_(1.)
    update_ema(teacher, net)
    torch.testing.assert_close(teacher.weight, .99 * old + .01 * net.weight)
    class Two(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = torch.nn.Dropout(.5)
            self.out = []

        def forward(self, x):
            self.out.append(self.m(x))
            return self.out[-1]
    for t in (0, 1, 1280):
        model = Two()
        loss, w = consistency(model, None, dict(x=torch.ones(16, 6, requires_grad=True)), None, t, {})
        left, right = torch.autograd.grad(loss * w, model.out, allow_unused=True)
        assert left is None and bool(right.norm()) == bool(t)


if __name__ == '__main__':
    test_pair()
    test_clss()
    test_state()
    print('PASS')
