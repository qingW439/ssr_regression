"""Public offline checks. Run from the repository root with src on PYTHONPATH."""
import json
from pathlib import Path

import numpy as np
import torch

from src.baselines.train_hpl import strong_view
from src.hdtm.budget_protocol import BudgetProtocol, ProtocolError
from tools.emoita import bc_codec
from tools.emoita.score_oof import score


def test_protocol():
    cfg = json.loads((Path(__file__).resolve().parents[1] / 'configs/emoita/500.json').read_text())
    assert cfg['student'] + cfg['outer'] == cfg['budget'] == 500
    assert cfg['teacher'] * 4 == cfg['student'] * 3
    assert BudgetProtocol(500, root='02_EmoITA').clean.name == 'emoita_clean'
    assert BudgetProtocol(250, root='01_EmoBank').clean.name == 'emobank_protocol_v2_clean'
    try:
        BudgetProtocol(250, root='02_EmoITA')
    except ProtocolError:
        pass
    else:
        raise AssertionError('Italian budget guard missing')
    ids = torch.tensor([[102, 65, 101, 104, 103, 0]])
    batch = dict(input_ids=ids.clone(), attention_mask=ids.ne(0).long())
    tokenizer = type('Tokenizer', (), dict(all_special_ids=[0, 101, 102, 103, 104], mask_token_id=104))
    masked = strong_view(batch, torch.Generator().manual_seed(1), 1., tokenizer)
    assert masked['input_ids'].tolist() == [[102, 104, 101, 104, 103, 0]]
    assert torch.equal(ids, batch['input_ids'])
    assert torch.equal(ids, bc_codec.unpack(bc_codec.pack({'x': ids}))['x'])
    y = [0., .25, .25, 1.]
    np.testing.assert_allclose(score(y, y), [0, 1, 1, 1, 1, 0])


if __name__ == '__main__':
    test_protocol()
    print('PASS EmoITA protocol and token protection')
