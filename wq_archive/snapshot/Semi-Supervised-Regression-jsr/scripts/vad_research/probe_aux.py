import sys, torch, torch.nn.functional as F, pandas as pd
from pathlib import Path
sys.path.insert(0, "/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-jsr")
from transformers import AutoTokenizer
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor

dev = torch.device("cuda")
P = "/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse"
tok = AutoTokenizer.from_pretrained(P, local_files_only=True, use_fast=True)
m = RobertaVADRegressor(P, dropout=0.1, offline=True).to(dev)
print("hidden_dropout_prob", m.encoder.config.hidden_dropout_prob,
      "attn", m.encoder.config.attention_probs_dropout_prob)
print("emb dropout p", m.encoder.embeddings.dropout.p, "training", m.encoder.training)

u = pd.read_parquet("/root/autodl-tmp/rankup_project/data/emobank_processed/lb500_s0/train_ulb.parquet")
texts = u["text"].tolist()[:64]
b = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
b = {k: v.to(dev) for k, v in b.items()}

def pooled(enc, batch):
    st = enc(**batch, return_dict=True).last_hidden_state
    msk = batch["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
    return (st * msk).sum(1) / msk.sum(1).clamp_min(1)

for mode in ("train", "eval"):
    getattr(m, mode)()
    print("mode", mode, "enc.training", m.encoder.training)
    with torch.no_grad():
        z1 = F.normalize(pooled(m.encoder, b), dim=-1)
        z2 = F.normalize(pooled(m.encoder, b), dim=-1)
        print("  view cos mean", float((z1*z2).sum(-1).mean()))
        print("  mean offdiag sim", float(((z1@z1.t())[~torch.eye(64,dtype=bool,device=dev)]).mean()))

m.train()
z1 = F.normalize(pooled(m.encoder, b), dim=-1)
z2 = F.normalize(pooled(m.encoder, b), dim=-1)
logits = z1 @ z2.t() / 0.05
lab = torch.arange(64, device=dev)
loss = 0.5*(F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))
print("train-mode infonce", float(loss), "diag logit", float(logits.diag().mean()),
      "offdiag logit", float((logits[~torch.eye(64,dtype=bool,device=dev)]).mean()))
