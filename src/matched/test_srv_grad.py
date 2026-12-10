import sys
sys.path.insert(0, '/root/autodl-tmp/rankup_project/ssr_compare')
sys.path.insert(0, '/root/autodl-tmp/rankup_project/ssr_compare/src')
sys.path.insert(0, '/root/autodl-tmp/rankup_project/ssr_compare/src/hdtm')
sys.path.insert(0, '/root/autodl-tmp/rankup_project/ssr_compare/src/matched')
import numpy as np, torch, torch.nn.functional as F
from train_srv_slstm import SRV, build_pos2id, encode, VOCAB_NPZ
from budget_protocol import BudgetProtocol

z = np.load(VOCAB_NPZ, allow_pickle=True)
uv = {str(w): i for i, w in enumerate(z['vocab'])}
ue = z['emb'].astype(np.float32)
P = BudgetProtocol(250, 0, 0)
tr, ho = P.student_unit()
_, u = P.load_unlabeled()
v = {'PADDING': 0, 'UNK': 1}
for w in u[:8]:
    for x in w.lower().split():
        if x not in v:
            v[x] = len(v)
emb = np.zeros((len(v), 300), np.float32)
for w, i in v.items():
    if i >= 2:
        emb[i] = ue[uv[w]] if w in uv else 0.1
ids, pos, lens = encode(u[:8], build_pos2id(u[:8]), v)
model = SRV(emb, 50)
model.train()
outer, logits, mu, logvar = model(torch.from_numpy(ids), torch.from_numpy(pos), torch.from_numpy(lens))
tgt = torch.from_numpy(ids)[:, 1:].reshape(-1)
lg = logits[:, :-1].reshape(-1, logits.size(-1))
valid = tgt != 0
ce = F.cross_entropy(lg[valid], tgt[valid])
model.zero_grad()
ce.backward()
print('CE', float(ce))
print('head.weight.grad_norm', model.head.weight.grad.norm().item())
print('z_mean.weight.grad_norm', model.z_mean.weight.grad.norm().item())
print('dec_out.weight.grad_norm', model.dec_out.weight.grad.norm().item())
