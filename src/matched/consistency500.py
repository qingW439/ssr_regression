"""Regression consistency objectives. The first Pi view is the detached target."""
import torch
import torch.nn.functional as F


def strong(batch, tokenizer, probability=.15):
    ids = batch['input_ids']
    keep = torch.isin(ids, ids.new_tensor(tokenizer.all_special_ids))
    eligible = batch['attention_mask'].bool() & ~keep
    sel = eligible & (torch.rand(ids.shape, device=ids.device) < probability)
    return dict(batch, input_ids=ids.masked_fill(sel, tokenizer.mask_token_id))


def consistency(model, teacher, batch, tokenizer, step, info):
    if teacher is None:
        first = model(**batch).detach()
        second = model(**batch)
    else:
        if teacher.training or any(p.requires_grad for p in teacher.parameters()):
            raise ValueError('expected frozen EMA teacher')
        aug = strong(batch, tokenizer)
        with torch.no_grad():
            first = teacher(**batch)
        second = model(**aug)
        info['masked'] = int((aug['input_ids'] != batch['input_ids']).sum())
    info['view_mae'] = float((first - second.detach()).abs().mean())
    return F.mse_loss(second, first), .1 * min(step / 1280, 1.)


@torch.no_grad()
def update_ema(teacher, student):
    for t, s in zip(teacher.parameters(), student.parameters(), strict=True):
        t.mul_(.99).add_(s, alpha=1. - .99)
