import io
import torch
from torch.utils.data import DataLoader
from src.matched.covered_rda import CoveredRDA
from src.external.rda_hook import RDAHook


def check(budget, seed, fold, ids, gold):
    """Replay real index stream with synthetic predictions, no optimizer."""
    h = CoveredRDA(ids, gold)
    ref = [RDAHook(len(ids), gold[:, j].numpy(), 1024) for j in range(3)]
    gen = torch.Generator().manual_seed(2000 + 100 * seed + fold)
    loader = DataLoader(range(6000), 16, shuffle=True, generator=gen)
    it = iter(loader)
    refresh = []
    for step in range(3200):
        if step and step % 375 == 0:
            it = iter(loader)
        idx = next(it)
        y = torch.sin(idx[:, None] * torch.tensor([.2, .3, .5]) + step)
        if step in (373, 374, 375, 1398, 2422):
            buf = io.BytesIO()
            torch.save((h.state_dict(), gen.get_state()), buf)
            buf.seek(0)
            clone = CoveredRDA(ids, gold)
            state, rng = torch.load(buf, weights_only=True)
            clone.load_state_dict(state)
            assert torch.equal(gen.get_state(), rng)
            other = clone.update(step, idx, y)
        z = h.update(step, idx, y)
        assert (z is None) == (step < 374)
        if step in (373, 374, 375, 1398, 2422):
            assert (z is None and other is None) or torch.equal(z, other)
            assert torch.equal(clone.raw, h.raw) and torch.equal(clone.table, h.table)
        if h.last_refresh == step:
            refresh.append(step)
            for d, orig in enumerate(ref):
                orig.pseudo_raw = h.raw[:, d].clone()
                orig.apply_dist_align()
                assert torch.equal(orig.pseudo_refine, h.table[:, d])
    assert refresh == [374, 1398, 2422]
    print('replay', budget, seed, fold, *refresh, 'PASS')


if __name__ == '__main__':
    check(500, 0, 0, range(6000), torch.rand(400, 3))
