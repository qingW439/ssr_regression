#!/bin/bash
set -e
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
$PY - <<'PY'
import pandas as pd, numpy as np, re, json
from collections import defaultdict
root="/root/autodl-tmp/rankup_project/data/emobank_processed/lb500_s0"
lb=pd.read_parquet(root+"/train_lb.parquet")
ulb=pd.read_parquet(root+"/train_ulb.parquet")

def parse(i):
    m=re.match(r"^(.*)_(\d+)_(\d+)$", i)
    if not m: return None
    return m.group(1), int(m.group(2)), int(m.group(3))

docs=defaultdict(list)
for src,df in (("lb",lb[["id","text"]]),("ulb",ulb[["id","text"]])):
    for i,t in zip(df["id"],df["text"]):
        p=parse(i)
        if p: docs[p[0]].append((p[1],p[2],i,t,src))
for d in docs: docs[d].sort()
print("n_docs",len(docs), "docs with >=2", sum(1 for d in docs.values() if len(d)>=2))

rows=[]; gaps_prev=[]; gaps_next=[]
for _,r in lb.iterrows():
    p=parse(r["id"])
    if not p:
        rows.append((r["id"],0,0)); continue
    doc,st,en=p; arr=docs[doc]; idx=[k for k,x in enumerate(arr) if x[2]==r["id"]][0]
    prev=arr[idx-1] if idx>0 else None
    nxt=arr[idx+1] if idx+1<len(arr) else None
    gp = st-prev[1] if prev else None
    gn = nxt[1]-en if nxt else None
    if gp is not None: gaps_prev.append(gp)
    if gn is not None: gaps_next.append(gn)
    rows.append((r["id"], int(prev is not None), int(nxt is not None)))
cov=pd.DataFrame(rows,columns=["id","has_prev","has_next"])
print("coverage prev",cov.has_prev.mean(),"next",cov.has_next.mean(),"either",((cov.has_prev+cov.has_next)>0).mean(),"both",((cov.has_prev*cov.has_next)>0).mean())
print("gap prev", pd.Series(gaps_prev).describe().to_dict())
print("gap next", pd.Series(gaps_next).describe().to_dict())

lb["nchar"]=lb.text.str.len(); lb["nword"]=lb.text.str.split().str.len()
print("char len", lb.nchar.describe().to_dict())
print("word len", lb.nword.describe().to_dict())
print("short <=3 words", float((lb.nword<=3).mean()), "<=5", float((lb.nword<=5).mean()))

lab={r.id:(r.V,r.A,r.D) for _,r in lb.iterrows()}
res={}
for side in ("prev","next"):
    xs={0:[],1:[],2:[]}; ys={0:[],1:[],2:[]}
    for _,r in lb.iterrows():
        p=parse(r["id"])
        if not p: continue
        doc,st,en=p; arr=docs[doc]; idx=[k for k,x in enumerate(arr) if x[2]==r["id"]][0]
        nb=arr[idx-1] if side=="prev" and idx>0 else (arr[idx+1] if side=="next" and idx+1<len(arr) else None)
        if nb is None or nb[2] not in lab: continue
        for j in range(3):
            xs[j].append(r[["V","A","D"][j]]); ys[j].append(lab[nb[2]][j])
    res[side]={dim:{"n":len(xs[j]),"r":float(np.corrcoef(xs[j],ys[j])[0,1]) if len(xs[j])>2 else None} for j,dim in enumerate(["V","A","D"])}
print("neighbor label corr", json.dumps(res,indent=2))
PY
