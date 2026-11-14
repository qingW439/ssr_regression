import numpy as np, pandas as pd, json, os
ROOT='/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2'
FEAT=os.path.join(ROOT,'outputs/rankup_m1/mrr_fold0/features')
DATA='/root/autodl-tmp/rankup_project/data/emobank_processed/lb500_s0'
DIMS=['V','A','D']
uvr_lb=np.load(os.path.join(FEAT,'uvr_lb.npy'))
uvr_ulb=np.load(os.path.join(FEAT,'uvr_ulb.npy'))
lbids=json.load(open(os.path.join(FEAT,'lb_ids.json')))
id2i={x:i for i,x in enumerate(lbids)}
labels=pd.read_parquet(os.path.join(DATA,'train_lb.parquet'))[['id','text','V_norm','A_norm','D_norm']]
labels['len']=labels['text'].str.len().astype(float)

def metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    mae=np.abs(p-y).mean()*4
    pear=np.corrcoef(p,y)[0,1]
    cov=((p-p.mean())*(y-y.mean())).mean(); ccc=2*cov/(p.var()+y.var()+(p.mean()-y.mean())**2+1e-12)
    r2=1-((y-p)**2).sum()/((y-y.mean())**2).sum()
    return dict(mae=float(mae),pearson=float(pear),ccc=float(ccc),r2=float(r2))

rows=[]
for f in [1,2,3,4]:
    d=pd.read_parquet(os.path.join(ROOT,f'outputs/simcse_e0/seed0_fold{f}/sup_predictions.parquet'))
    d=d.merge(labels,on='id',how='left',suffixes=('','_lab'))
    d['fold']=f
    d['ui']=d['id'].map(id2i)
    assert d['ui'].notna().all() and d['text'].notna().all()
    rows.append(d)
lab=pd.concat(rows,ignore_index=True)
lab['p']=list(lab[[f'p_{d}' for d in DIMS]].to_numpy(float))
lab['y']=list(lab[[f'y_{d}' for d in DIMS]].to_numpy(float))
# verify y matches p file labels
print('max y diff', np.abs(np.array(list(lab['y']))-lab[[f'y_{d}' for d in DIMS]].to_numpy()).max())
uvr_lb=uvr_lb.astype(np.float32); uvr_lb/= (np.linalg.norm(uvr_lb,axis=1,keepdims=True)+1e-9)
uvr_ulb=uvr_ulb.astype(np.float32); uvr_ulb/= (np.linalg.norm(uvr_ulb,axis=1,keepdims=True)+1e-9)

parts=[]
for f in [1,2,3,4]:
    sub=lab[lab.fold==f].reset_index(drop=True)
    X=uvr_lb[sub['ui'].to_numpy()]
    p_ulb=np.load(os.path.join(FEAT,f'p_ulb_f{f}.npy')).astype(np.float64)
    sim=X @ uvr_ulb.T
    p=np.stack(sub['p'].to_numpy())
    feats={}
    for K in [10,50,200]:
        idx=np.argpartition(-sim,K,axis=1)[:,:K]
        pn=p_ulb[idx]  # n,K,3
        mean=pn.mean(1); std=pn.std(1)
        allp=np.concatenate([pn,p[:,None,:]],axis=1)
        rank=(allp < p[:,None,:]).mean(1)
        dk=1-np.take_along_axis(sim, idx, axis=1).mean(1)
        feats[K]=np.stack([mean,std,rank,np.repeat(dk[:,None],3,axis=1)],axis=2)
    for K in [10,50,200]:
        sub[f'K{K}']=list(feats[K])
    parts.append(sub)
lab=pd.concat(parts,ignore_index=True)
folds=lab.fold.to_numpy()
print('n',len(lab))
for d in DIMS:
    print('base',d,metrics(lab[f'y_{d}'],lab[f'p_{d}']))
print('base macro', {k:np.mean([metrics(lab[f'y_{d}'],lab[f'p_{d}'])[k] for d in DIMS]) for k in ['mae','pearson','ccc','r2']})

def cv_ridge(F, target, alpha=10.0):
    pred=np.zeros(len(target))
    for f in [1,2,3,4]:
        tr=folds!=f; va=folds==f
        mu=F[tr].mean(0); sd=F[tr].std(0)+1e-9
        A=np.c_[np.ones(tr.sum()), (F[tr]-mu)/sd]
        B=np.c_[np.ones(va.sum()), (F[va]-mu)/sd]
        w=np.linalg.solve(A.T@A+alpha*np.eye(A.shape[1]), A.T@target[tr])
        pred[va]=B@w
    return pred

lenv=np.log1p(lab['len'].to_numpy(float))
for K in [10,50,200]:
  for mode in ['p_only','p_local','p_rank','full','rank_only_local']:
    preds={}
    for j,d in enumerate(DIMS):
        y=lab[f'y_{d}'].to_numpy(float); p=lab[f'p_{d}'].to_numpy(float)
        L=np.stack(lab[f'K{K}'].to_numpy())
        if mode=='p_only': Z=p[:,None]
        elif mode=='p_local': Z=np.c_[p,L[:,j,0],L[:,j,1],lenv]
        elif mode=='p_rank': Z=np.c_[p,L[:,j,2]]
        elif mode=='full': Z=np.c_[p,L[:,j,0],L[:,j,1],L[:,j,2],lenv,L[:,j,3]]
        elif mode=='rank_only_local': Z=np.c_[p,L[:,j,2],lenv]
        preds[d]=cv_ridge(Z,y,alpha=10.0)
    print(K,mode,{k:round(np.mean([metrics(lab[f'y_{d}'],preds[d])[k] for d in DIMS]),6) for k in ['mae','pearson','ccc','r2']})






