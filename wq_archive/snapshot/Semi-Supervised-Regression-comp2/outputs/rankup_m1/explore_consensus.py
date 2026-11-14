import numpy as np, pandas as pd, json, os
ROOT='/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2'
FEAT=os.path.join(ROOT,'outputs/rankup_m1/mrr_fold0/features')
DIMS=['V','A','D']
uvr_lb=np.load(os.path.join(FEAT,'uvr_lb.npy')).astype(np.float32)
uvr_ulb=np.load(os.path.join(FEAT,'uvr_ulb.npy')).astype(np.float32)
uvr_lb/= (np.linalg.norm(uvr_lb,axis=1,keepdims=True)+1e-9)
uvr_ulb/= (np.linalg.norm(uvr_ulb,axis=1,keepdims=True)+1e-9)
lbids=json.load(open(os.path.join(FEAT,'lb_ids.json')))
id2i={x:i for i,x in enumerate(lbids)}

def load(prefix):
    rows=[]
    for f in [1,2,3,4]:
        d=pd.read_parquet(os.path.join(ROOT,prefix.format(f=f))); d['fold']=f; rows.append(d)
    return pd.concat(rows,ignore_index=True)
b2=load('outputs/simcse_e0/seed0_fold{f}/sup_predictions.parquet')
b0=load('outputs/oof_sup_1600_lr1e4_bs64/seed0_fold{f}/sup_predictions.parquet')
dap=load('outputs/dapt_e0/seed0_fold{f}/sup_predictions.parquet')
m=b2.merge(b0,on='id',suffixes=('_b2','_b0')).merge(dap,on='id',suffixes=('','_dap'))
m['ui']=m['id'].map(id2i)
Y=m[['y_'+d+'_b2' for d in DIMS]].to_numpy(float)
P2=m[['p_'+d+'_b2' for d in DIMS]].to_numpy(float)
P0=m[['p_'+d+'_b0' for d in DIMS]].to_numpy(float)
PD=m[['p_'+d for d in DIMS]].to_numpy(float)
folds=m.fold.to_numpy()

def metrics(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return dict(mae=np.abs(p-y).mean()*4,pearson=np.corrcoef(p,y)[0,1],ccc=2*((p-p.mean())*(y-y.mean())).mean()/(p.var()+y.var()+(p.mean()-y.mean())**2+1e-12),r2=1-((y-p)**2).sum()/((y-y.mean())**2).sum())
def report(name,P):
    print(name,{k:round(np.mean([metrics(Y[:,j],P[:,j])[k] for j in range(3)]),6) for k in ['mae','pearson','ccc','r2']})
report('B2',P2); report('median',np.median(np.stack([P2,P0,PD]),axis=0)); report('mean',(P2+P0+PD)/3)
# local std of B2 p among unlabeled neighbours
localstd=[]
for f in [1,2,3,4]:
    sub=m[m.fold==f]
    X=uvr_lb[sub['ui'].to_numpy()]
    p_ulb=np.load(os.path.join(FEAT,f'p_ulb_f{f}.npy')).astype(np.float64)
    sim=X@uvr_ulb.T
    K=50
    idx=np.argpartition(-sim,K,axis=1)[:,:K]
    localstd.append(p_ulb[idx].std(1))
LS=np.concatenate(localstd)
print('localstd',LS.shape,LS.mean(0))
# consensus rules
med=np.median(np.stack([P2,P0,PD]),axis=0)
dist=np.abs(P2-med)
for q in [0.5,0.75,0.9]:
    c=np.quantile(dist,q,axis=0)
    P=P2.copy()
    mask=dist>c
    P[mask]=med[mask]
    report(f'replace top{1-q:.2f} dist',P)
# normalized by local std
for zthr in [0.5,1.0,1.5,2.0]:
    c=zthr*LS
    P=P2.copy(); mask=dist>c; P[mask]=med[mask]
    report(f'replace dist>{zthr}*localstd',P)
# choose B2 vs median via logistic on normalized dist
for zthr in [0.25,0.5,1.0,1.5,2.0]:
    P=P2.copy(); mask=(dist/ (LS+1e-6))>zthr; P[mask]=med[mask]
    report(f'replace z>{zthr}',P)
# weighted by inverse distance to median
for power in [1,2]:
    W=1/(dist+1e-3)**power
    # each view weight = inverse distance of each view to median? median weight huge
    P=(P2*W[:,:,None]).sum(0)/W.sum(0)[None,:]
    report(f'weighted invdist p{power}',P)
# oracle
ae=np.abs(np.stack([P2,P0,PD])-Y[None,:,:]).mean(2)
best=ae.argmin(0); po=np.stack([P2,P0,PD])[best,np.arange(len(Y))]
report('oracle',po)
