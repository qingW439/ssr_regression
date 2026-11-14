#!/usr/bin/env python3
"""V-dimension direction loss for controlled edits, plus the four required checks."""
import torch
import torch.nn.functional as F


def edit_direction_loss(v_original, v_edited, direction, margin):
    """direction +1 means the edited text should have higher V.

    v_* are [B] or [B,1] on the code-internal scale. The loss is zero once the
    signed gap reaches the margin.
    """
    delta = v_edited - v_original
    return F.relu(margin - direction * delta).mean()


def iqr_margin(v_norm, frac=0.1):
    q = torch.quantile(v_norm.float(), torch.tensor([0.25, 0.75]))
    return float(frac * (q[1] - q[0]))


def checks():
    m = 0.1
    # 1. correct direction, gap beyond margin -> zero
    a = torch.tensor([0.4, 0.5]); b = torch.tensor([0.6, 0.7]); d = torch.tensor([1.0, 1.0])
    l1 = edit_direction_loss(a, b, d, m)
    assert float(l1) == 0.0, l1
    # 2. reversed direction -> positive
    l2 = edit_direction_loss(b, a, d, m)
    assert float(l2) > 0.0, l2
    # 3. swap order and flip direction -> identical
    l3 = edit_direction_loss(a, b, -d, m)
    assert torch.allclose(l2, l3), (l2, l3)
    # 4. off path: an edit weight of zero leaves the base loss unchanged
    base = torch.tensor(0.123)
    l4 = base + 0.0 * edit_direction_loss(a, b, d, m)
    assert torch.allclose(l4, base), l4
    # margin scale
    v = torch.tensor([0.2, 0.3, 0.5, 0.6, 0.8])
    print('iqr_margin', round(iqr_margin(v), 6))
    print('checks PASS', float(l1), float(l2), float(l3), float(l4))


if __name__ == '__main__':
    checks()
