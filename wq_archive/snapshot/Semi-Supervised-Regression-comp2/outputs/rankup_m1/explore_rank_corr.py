import numpy as np, pandas as pd, json, os
ROOT='/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2'
FEAT=os.path.join(ROOT,'outputs/rankup_m1/mrr_fold0/features')
DIMS=['V','A','D']
uvr_lb=np.load(os.path.join(FEAT,'uvr_lb.npy')).astype(np.float32)
uvr_ulb=np.load(os.path.join(FEAT,'uvr_ulb.npy')).astype(np.float32)
uvr_lb/= (np.linalg.norm(uvr_lb,axis=1,keepdims=True)+1e-9)
uvr_ulb/= (np.linalg.norm(uvr_ulb,axis=1,keepdims=True)+1e-9)
lbids=json.load(open(os.path.join(FEAT,'lb_ids.json'))); id2i={x:i for i,x in enumerate(lbids)}
rows=[]
for f in [1,2,3,4]:
    d=pd.read_parquet(os.path.join(ROOT,f'outputs/simcse_e0/seed0_fold{f}/sup_predictions.parquet')); d['fold']=f; rows.append(d)
m=pd.concat(rows,ignore_index=True); m['ui']=m['id'].map(id2i)
Y=m[['y_'+d for d in DIMS]].to_numpy(float); P=m[['p_'+d for d in DIMS]].to_numpy(float)
R=[]; S=[]; M=[]
for f in [1,2,3,4]:
    sub=m[m.fold==f]
    X=uvr_lb[sub['ui'].to_numpy()]
    p_ulb=np.load(os.path.join(FEAT,f'p_ulb_f{f}.npy')).astype(np.float64)
    sim=X@uvr_ulb.T; K=50
    idx=np.argpartition(-sim,K,axis=1)[:,:K]; pn=p_ulb[idx]
    p=np.stack(sub[['p_'+d for d in DIMS]].to_numpy())
    allp=np.concatenate([pn,p[:,None,:]],axis=1)
    R.append((allp<p[:,None,:]).mean(1)); S.append(pn.std(1)); M.append(pn.mean(1))
R=np.concatenate(R); S=np.concatenate(S); M=np.concatenate(M)
res=Y-P
for j,d in enumerate(DIMS):
    def corr(a,b):
        return float(np.corrcoef(a,b)[0,1])
    # partial corr residual vs rank controlling p
    Z=np.c_[P[:,j],np.ones(len(P))]
    beta=np.linalg.lstsq(Z,res[:,j],rcond=None)[0]
    rr=res[:,j]-Z@beta
    beta2=np.linalg.lstsq(Z,R[:,j],rcond=None)[0]
    r2=R[:,j]-Z@beta2
    print(d,'corr(res,rank)',round(corr(res[:,j],R[:,j]),4),
          'partial',round(corr(rr,r2),4),
          'corr(res,std)',round(corr(res[:,j],S[:,j]),4),
          'corr(res,mean)',round(corr(res[:,j],M[:,j]),4),
          'corr(|res|,std)',round(corr(np.abs(res[:,j]),S[:,j]),4))
    # by rank quintile residual mean
    q=np.quantile(R[:,j],[0,.2,.4,.6,.8,1.0])
    for i in range(5):
        mask=(R[:,j]>=q[i])&(R[:,j]<q[i+1]) if i<4 else (R[:,j]>=q[i])
        print('  q',i,'n',mask.sum(),'res mean',round(res[mask,j].mean(),4),'mae',round(np.abs(res[mask,j]).mean()*4,4))
