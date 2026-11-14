#!/usr/bin/env python3
"""Exploratory probe 2 for Affect-Preserving Augmentation (APA).

Compared with probe 1, affect words may be masked, but a paraphrase is accepted
only if an independent NRC-VAD sentence profile changes by <= tol on every
dimension.  This tests whether generate-and-filter can reach useful coverage
without using EmoBank labels or the supervised base model as a filter.
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoTokenizer, RobertaForMaskedLM

REPO = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2")
sys.path.insert(0, str(REPO))
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor, set_seed  # noqa

DATA = Path("/root/autodl-tmp/rankup_project/data/emobank_processed/lb500_s0")
NRC = Path("/root/autodl-tmp/rankup_project/data/nrc_vad")
RAW = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base")
DAPT = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-dapt")
SIMCSE = Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse")
BASE = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth")
MANIFEST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc/outputs/p0/fold_manifest.json")
OUT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/r15_screen")
NEG = {"not","no","never","none","nobody","nothing","neither","nor","cannot","can't","don't","doesn't","didn't","isn't","wasn't","aren't","weren't","won't","wouldn't","shouldn't","couldn't","hardly","barely","without"}


def load_nrc():
    words = {}
    for dim, fn in (("V","NRC-VAD_valence_English.tsv"),("A","NRC-VAD_arousal_English.tsv"),("D","NRC-VAD_dominance_English.tsv")):
        d = pd.read_csv(NRC/fn, sep="\t", header=None, names=["term","score"])
        for w,s in zip(d.term,d.score): words.setdefault(str(w).lower(),{})[dim]=float(s)
    return words


def load_mlm():
    mlm = RobertaForMaskedLM.from_pretrained(str(RAW), local_files_only=True).to("cuda")
    from safetensors.torch import load_file
    st = load_file(str(DAPT/"model.safetensors"))
    mlm.roberta.load_state_dict(st, strict=False)
    mlm.lm_head.decoder.weight = mlm.roberta.embeddings.word_embeddings.weight
    return mlm


def word_spans(text):
    return [(m.start(),m.end(),m.group(0)) for m in re.finditer(r"[A-Za-z][A-Za-z'\-]*", text)]


def candidates(text,nrc,max_masks=2,protect_affect=True):
    out=[]
    for a,b,w in word_spans(text):
        lw=w.lower()
        if lw in NEG or lw in ENGLISH_STOP_WORDS or len(lw)<3: continue
        if protect_affect and lw in nrc: continue
        ids=TOK(w,add_special_tokens=False)["input_ids"]
        if len(ids)!=1: continue
        out.append((a,b,w,ids[0]))
    return out


def generate(text,mlm,nrc,rng,max_masks=2,protect_affect=False,topk=20,temp=1.0):
    cs=candidates(text,nrc,max_masks=max_masks,protect_affect=protect_affect)
    if not cs: return None, []
    if len(cs)>max_masks:
        idx=rng.choice(len(cs),size=max_masks,replace=False)
        cs=[cs[i] for i in sorted(idx)]
    pieces=[]; last=0; chosen=[]
    for a,b,w,tid in cs:
        pieces.append(text[last:a]); pieces.append(TOK.mask_token); last=b; chosen.append((a,b,w))
    pieces.append(text[last:]); masked="".join(pieces)
    enc=TOK(masked,return_tensors="pt",truncation=True,max_length=128).to("cuda")
    with torch.no_grad():
        logits=mlm(**enc).logits[0]
    pos=(enc["input_ids"][0]==TOK.mask_token_id).nonzero(as_tuple=False).flatten().tolist()
    if len(pos)!=len(chosen): return None, []
    reps=[]
    for p in pos:
        top=[int(t) for t in torch.topk(logits[p]/temp,topk).indices if int(t)>3]
        reps.append(int(rng.choice(top)))
    out=[]; last=0
    for (a,b,w),rid in zip(chosen,reps):
        rep=TOK.decode([rid]).strip()
        out.append(text[last:a]); out.append(rep); last=b
    out.append(text[last:])
    return "".join(out), chosen


def lex_profile(text,nrc):
    vals={d:[] for d in "VAD"}
    for _,_,w in word_spans(text):
        lw=w.lower()
        if lw in nrc:
            for d in "VAD":
                if d in nrc[lw]: vals[d].append(nrc[lw][d])
    return {d:(float(np.mean(vals[d])) if vals[d] else 0.5) for d in "VAD"}


@torch.inference_mode()
def embed(enc,texts,bs=64):
    out=[]
    for k in range(0,len(texts),bs):
        b=TOK(texts[k:k+bs],padding=True,truncation=True,max_length=128,return_tensors="pt").to("cuda")
        st=enc(**b,return_dict=True).last_hidden_state
        m=b["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
        v=(st*m).sum(1)/m.sum(1).clamp_min(1)
        out.append(F.normalize(v,dim=-1).float().cpu())
    return torch.cat(out).numpy()


def main():
    global TOK
    set_seed(20261106)
    OUT.mkdir(parents=True,exist_ok=True)
    TOK=AutoTokenizer.from_pretrained(str(RAW),local_files_only=True,use_fast=True)
    nrc=load_nrc()
    lb=pd.read_parquet(DATA/"train_lb.parquet")
    man=json.loads(MANIFEST.read_text()); hold=set(man["fold_ids"]["0"])
    tr=lb[~lb.id.isin(hold)].reset_index(drop=True)
    mlm=load_mlm(); mlm.eval()
    print("[data]",len(tr),flush=True)

    # coverage of at least one candidate if affect words are allowed
    cov=sum(1 for t in tr.text if candidates(t,nrc,max_masks=2,protect_affect=False))
    print(f"[coverage raw] {cov/len(tr):.4f}",flush=True)

    rng=np.random.default_rng(20261106)
    n_sent=200; accepted=[]; tried=0
    for i in range(n_sent):
        t=tr.text.iloc[i]; po=lex_profile(t,nrc); best=None
        for k in range(4):
            g,ch=generate(t,mlm,nrc,rng,max_masks=2,protect_affect=False)
            tried+=1
            if g is None or g==t: continue
            pg=lex_profile(g,nrc)
            dmax=max(abs(pg[d]-po[d]) for d in "VAD")
            if dmax<=0.05:
                best=(t,g,ch,dmax); break
        if best: accepted.append(best)
    cov_acc=len(accepted)/n_sent
    print(f"[coverage accepted] {cov_acc:.4f} ({len(accepted)}/{n_sent}) tried={tried}",flush=True)
    for t,g,ch,dm in accepted[:8]:
        print("ORIG:",t,"\nGEN :",g,"\nMASK:",[c[2] for c in ch],"dmax=",round(dm,4),"\n",flush=True)

    orig=[a[0] for a in accepted]; gen=[a[1] for a in accepted]
    sim=RobertaVADRegressor(str(SIMCSE),dropout=0.1,offline=True).to("cuda").encoder
    Eo=embed(sim,orig); Eg=embed(sim,gen); cos=(Eo*Eg).sum(-1)
    print(f"[diversity] mean={cos.mean():.4f} min={cos.min():.4f} max={cos.max():.4f}",flush=True)

    base=RobertaVADRegressor(str(SIMCSE),dropout=0.1,offline=True)
    pk=torch.load(BASE,map_location="cpu",weights_only=False); base.load_state_dict(pk["model"],strict=True); base=base.to("cuda")
    @torch.inference_mode()
    def pred(texts):
        out=[]
        for k in range(0,len(texts),64):
            b=TOK(texts[k:k+64],padding=True,truncation=True,max_length=128,return_tensors="pt").to("cuda")
            out.append(base(**b).float().cpu())
        return torch.cat(out).numpy()
    po=pred(orig); pg=pred(gen); d=np.abs(po-pg)
    cors=[float(np.corrcoef(po[:,j],pg[:,j])[0,1]) for j in range(3)]
    print(f"[stability] macro MAE={d.mean():.5f} per-dim={d.mean(0).tolist()} pearson={cors}",flush=True)

    def mlm_loss(texts):
        tot=0.0; n=0
        for k in range(0,len(texts),16):
            b=TOK(texts[k:k+16],padding=True,truncation=True,max_length=128,return_tensors="pt").to("cuda")
            with torch.no_grad(): out=mlm(**b,labels=b["input_ids"])
            tot+=float(out.loss)*len(texts[k:k+16]); n+=len(texts[k:k+16])
        return tot/max(n,1)
    lo=mlm_loss(orig); lg=mlm_loss(gen)
    print(f"[fluency] orig={lo:.4f} gen={lg:.4f}",flush=True)

    payload=dict(n_train=400,n_probe=200,n_accepted=len(accepted),coverage_raw=cov/len(tr),
                 coverage_accepted=cov_acc,
                 diversity=dict(mean=float(cos.mean()),min=float(cos.min()),max=float(cos.max())),
                 stability=dict(macro_mae=float(d.mean()),per_dim=d.mean(0).tolist(),pearson=cors),
                 fluency=dict(orig=lo,gen=lg),
                 examples=[dict(orig=o,gen=g,masked=[c[2] for c in ch],dmax=dm) for o,g,ch,dm in accepted[:12]],
                 note="exploratory probe 2; NRC-VAD profile filter; no EmoBank labels/holdout used; no optimizer step")
    (OUT/"probe_apa2.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n")
    print("WROTE",OUT/"probe_apa2.json",flush=True)


if __name__=="__main__":
    main()
