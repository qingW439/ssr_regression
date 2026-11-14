import numpy as np, pandas as pd, json, os
ROOT='/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2'
FEAT=os.path.join(ROOT,'outputs/rankup_m1/mrr_fold0/features')
DATA='/root/autodl-tmp/rankup_project/data/emobank_processed/lb500_s0'
DIMS=['V','A','D']
uvr_lb=np.load(os.path.join(FEAT,'uvr_lb.npy')).astype(np.float32)
uvr_ulb=np.load(os.path.join(FEAT,'uvr_ulb.npy')).astype(np.float32)
uvr_lb/= (np.linalg.norm(uvr_lb,axis=1,keepdims=True)+1e-9)
uvr_ulb/= (np.linalg.norm(uvr_ulb,axis=1,keepdims=True)+1e-9)
lbids=json.load(open(os.path.join(FEAT,'lb_ids.json')))
id2i={x:i for i,x in enumerate(lbids)}
labels=pd.read_parquet(os.path.join(DATA,'train_lb.parquet'))[['id','text']]
labels['len']=labels['text'].str.len().astype(float)

def load(prefix):
    rows=[]
    for f in [1,2,3,4]:
        d=pd.read_parquet(os.path.join(ROOT,prefix.format(f=f)))
        d['fold']=f; rows.append(d)
    return pd.concat(rows,ignore_index=True)

b2=load('outputs/simcse_e0/seed0_fold{f}/sup_predictions.parquet')
b0=load('outputs/oof_sup_1600_lr1e4_bs64/seed0_fold{f}/sup_predictions.parquet')
dap=load('outputs/dapt_e0/seed0_fold{f}/sup_predictions.parquet')
m=b2.merge(b0,on='id',suffixes=('_b2','_b0')).merge(dap,on='id',suffixes=('','_dap'))
m=m.merge(labels,on='id',how='left')
m['ui']=m['id'].map(id2i)
print('merged',len(m),'na',m['ui'].isna().sum())
m['p2']=list(m[['p_'+d+'_b2' for d in DIMS]].to_numpy(float))
m['p0']=list(m[['p_'+d+'_b0' for d in DIMS]].to_numpy(float))
m['pd']=list(m[['p_'+d for d in DIMS]].to_numpy(float))
m['y']=list(m[['y_'+d+'_b2' for d in DIMS]].to_numpy(float))
print('max y diff',np.abs(np.array(list(m['y']))-m[['y_'+d+'_b2' for d in DIMS]].to_numpy()).max())

def metrics(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return dict(mae=np.abs(p-y).mean()*4,pearson=np.corrcoef(p,y)[0,1],ccc=2*((p-p.mean())*(y-y.mean())).mean()/(p.var()+y.var()+(p.mean()-y.mean())**2+1e-12),r2=1-((y-p)**2).sum()/((y-y.mean())**2).sum())

def report(name,P):
    print(name,{k:round(np.mean([metrics(np.array(list(m['y']))[:,j],P[:,j])[k] for j in range(3)]),6) for k in ['mae','pearson','ccc','r2']})
P2=np.stack(m['p2'].to_numpy()); P0=np.stack(m['p0'].to_numpy()); PD=np.stack(m['pd'].to_numpy()); Y=np.stack(m['y'].to_numpy())
report('B2',P2); report('B0',P0); report('DAPT',PD); report('avg3',(P2+P0+PD)/3)

# local features of B2 prediction among unlabeled neighbours
local={}
for f in [1,2,3,4]:
    sub=m[m.fold==f]
    X=uvr_lb[sub['ui'].to_numpy()]
    p_ulb=np.load(os.path.join(FEAT,f'p_ulb_f{f}.npy')).astype(np.float64)
    sim=X @ uvr_ulb.T
    p=np.stack(sub['p2'].to_numpy())
    K=50
    idx=np.argpartition(-sim,K,axis=1)[:,:K]
    pn=p_ulb[idx]
    mean=pn.mean(1); std=pn.std(1)
    allp=np.concatenate([pn,p[:,None,:]],axis=1)
    rank=(allp<p[:,None,:]).mean(1)
    local[f]=(mean,std,rank)
# assemble
LM=[];LS=[];LR=[]
for f in [1,2,3,4]:
    sub=m[m.fold==f]
    mean,std,rank=local[f]
    LM.append(mean); LS.append(std); LR.append(rank)
LM=np.concatenate(LM); LS=np.concatenate(LS); LR=np.concatenate(LR)
print('local shapes',LM.shape)
folds=m.fold.to_numpy()
lenv=np.log1p(m['len'].to_numpy(float))

def cv_ridge(F,Y,alpha=1.0):
    pred=np.zeros_like(Y)
    for f in [1,2,3,4]:
        tr=folds!=f; va=folds==f
        mu=F[tr].mean(0); sd=F[tr].std(0)+1e-9
        A=np.c_[np.ones(tr.sum()),(F[tr]-mu)/sd]
        B=np.c_[np.ones(va.sum()),(F[va]-mu)/sd]
        w=np.linalg.solve(A.T@A+alpha*np.eye(A.shape[1]),A.T@Y[tr])
        pred[va]=B@w
    return pred

for mode in ['p2','p2p0','p2p0pd','stack_dis','stack_local','stack_all']:
    ps=[]
    for j in range(3):
        p2=P2[:,j]; p0=P0[:,j]; pd=PD[:,j]
        if mode=='p2': F=p2[:,None]
        elif mode=='p2p0': F=np.c_[p2,p0]
        elif mode=='p2p0pd': F=np.c_[p2,p0,pd]
        elif mode=='stack_dis': F=np.c_[p2,p0,pd,np.abs(p2-p0),np.abs(p2-pd),np.abs(p0-pd)]
        elif mode=='stack_local': F=np.c_[p2,p0,pd,LM[:,j],LS[:,j],LR[:,j],lenv]
        else: F=np.c_[p2,p0,pd,np.abs(p2-p0),np.abs(p2-pd),np.abs(p0-pd),LM[:,j],LS[:,j],LR[:,j],lenv]
        ps.append(cv_ridge(F,Y[:,j],alpha=1.0))
    report(mode,np.stack(ps,axis=1))

# oracle per-dim view selection
ae=np.abs(np.stack([P2,P0,PD])-Y[None,:,:]).mean(2)
best=ae.argmin(0)
po=np.stack([P2,P0,PD])[best,np.arange(len(Y))]
report('oracle',po)
print('win counts',[int((best==i).sum()) for i in range(3)])
# simple disagreement correlation with best choice
for i,name in enumerate(['B2','B0','DAPT']):
    print(name,'win rate',round(float((best==i).mean()),3))
