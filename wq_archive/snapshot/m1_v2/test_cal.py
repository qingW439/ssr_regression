#!/usr/bin/env python3
"""Test variance-calibrated frozen readouts."""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT=Path('/root/autodl-tmp/rankup_project'); A=ROOT/'m1_v2_assets'; DATA=ROOT/'data/emobank_processed'; AV=ROOT/'Semi-Supervised-Regression-avrrc/outputs'

def split4(y,seed):
    rng=np.random.default_rng(seed); q=pd.qcut(y[:,0],4,labels=False,duplicates='drop'); gs=[[] for _ in range(4)]
    for k in np.unique(q):
        idx=np.where(q==k)[0]; rng.shuffle(idx)
        for i,ix in enumerate(idx): gs[i%4].append(int(ix))
    return [np.array(sorted(g)) for g in gs]

def met(Y,P):
    P=np.clip(P,0,1)
    return dict(mae=float(np.mean([np.abs(P[:,i]-Y[:,i]).mean()*4 for i in range(3)])),
                ccc=float(np.mean([2*((P[:,i]-P[:,i].mean())*(Y[:,i]-Y[:,i].mean())).mean()/(P[:,i].var()+Y[:,i].var()+(P[:,i].mean()-Y[:,i].mean())**2+1e-12) for i in range(3)])),
                sd=[round(float(P[:,i].std()),3) for i in range(3)], bias=[round(float((P[:,i]-Y[:,i]).mean()*4),3) for i in range(3)])

def ridge(Xtr,Ytr,al):
    mu=Xtr.mean(0,keepdims=True); Xc=Xtr-mu
    W=np.linalg.solve(Xc.T@Xc+al*np.eye(Xc.shape[1]),Xc.T@(Ytr-Ytr.mean(0)))
    return lambda X:(X-mu)@W+Ytr.mean(0)

def affine_cal(P,Y):
    out=np.zeros_like(P); co=[]
    for d in range(3):
        a,b=np.polyfit(P[:,d],Y[:,d],1); out[:,d]=a*P[:,d]+b; co.append((float(a),float(b)))
    return out,co

def main():
    seed=0; fold=0
    lb=pd.read_parquet(DATA/f'lb500_s{seed}/train_lb.parquet'); man=json.loads((AV/'p0/fold_manifest.json').read_text()); hold=set(man['fold_ids'][str(fold)])
    iL=lb.index[~lb['id'].isin(hold)].to_numpy(); X=np.load(A/f'lb_s{seed}_feat.npy'); YL=lb.loc[iL,['V_norm','A_norm','D_norm']].to_numpy(np.float32); XL=X[iL]
    gs=split4(YL,20261111)
    for j in range(4):
        hi=gs[j]; ti=np.concatenate([gs[k] for k in range(4) if k!=j])
        rng=np.random.default_rng(7+j); perm=rng.permutation(len(ti)); nva=60; iva=ti[perm[:nva]]; itr=ti[perm[nva:]]
        best=(1e9,None)
        for al in (0.3,1,3,10,30):
            f=ridge(XL[itr],YL[itr],al); e=float(np.abs(f(XL[iva])-YL[iva]).mean())
            if e<best[0]: best=(e,al)
        f=ridge(XL[ti],YL[ti],best[1])
        Pva=f(XL[iva]); P=f(XL[hi])
        # affine fit on inner-val
        Pc,_=affine_cal(Pva,YL[iva]); Pcal=np.zeros_like(P)
        # recompute with same coefs
        for d in range(3):
            aa,bb=np.polyfit(Pva[:,d],YL[iva][:,d],1); Pcal[:,d]=aa*P[:,d]+bb
        print(j,'alpha',best[1])
        print('  raw  ',json.dumps(met(YL[hi],P)))
        print('  cal  ',json.dumps(met(YL[hi],Pcal)))
        # oracle variance match
        Por=P.copy()
        for d in range(3): Por[:,d]=(P[:,d]-P[:,d].mean())/(P[:,d].std()+1e-9)*YL[hi][:,d].std()+YL[hi][:,d].mean()
        print('  orc  ',json.dumps(met(YL[hi],Por)))

if __name__=='__main__': main()
