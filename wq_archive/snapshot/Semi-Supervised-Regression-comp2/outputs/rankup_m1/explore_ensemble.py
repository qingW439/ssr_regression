import numpy as np, pandas as pd, os
ROOT='/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2'
DIMS=['V','A','D']
def load(prefix):
    rows=[]
    for f in [1,2,3,4]:
        d=pd.read_parquet(os.path.join(ROOT,prefix.format(f=f)))
        d['fold']=f; rows.append(d)
    return pd.concat(rows,ignore_index=True)
b2=load('outputs/simcse_e0/seed0_fold{f}/sup_predictions.parquet')
b0=load('outputs/oof_sup_1600_lr1e4_bs64/seed0_fold{f}/sup_predictions.parquet')
dap=load('outputs/dapt_e0/seed0_fold{f}/sup_predictions.parquet')
for name,d in [('b2',b2),('b0',b0),('dapt',dap)]:
    print(name, len(d), d['id'].nunique())
m=b2.merge(b0,on='id',suffixes=('_b2','_b0')).merge(dap,on='id',suffixes=('','_dap'))
print('merged',len(m))
def metrics(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return dict(mae=np.abs(p-y).mean()*4,pearson=np.corrcoef(p,y)[0,1],ccc=2*((p-p.mean())*(y-y.mean())).mean()/(p.var()+y.var()+(p.mean()-y.mean())**2+1e-12),r2=1-((y-p)**2).sum()/((y-y.mean())**2).sum())
for name in ['b2','b0','dapt','b2+b0','b2+dapt','b0+dapt','all']:
    ps=[]
    for j,d in enumerate(DIMS):
        if name=='b2': p=m['p_'+d+'_b2'].to_numpy(float)
        elif name=='b0': p=m['p_'+d+'_b0'].to_numpy(float)
        elif name=='dapt': p=m['p_'+d].to_numpy(float)
        elif name=='b2+b0': p=0.5*(m['p_'+d+'_b2']+m['p_'+d+'_b0']).to_numpy(float)
        elif name=='b2+dapt': p=0.5*(m['p_'+d+'_b2']+m['p_'+d]).to_numpy(float)
        elif name=='b0+dapt': p=0.5*(m['p_'+d+'_b0']+m['p_'+d]).to_numpy(float)
        else: p=(m['p_'+d+'_b2']+m['p_'+d+'_b0']+m['p_'+d]).to_numpy(float)/3
        ps.append(p)
    mm={k:np.mean([metrics(m['y_'+d+'_b2'],ps[j])[k] for j,d in enumerate(DIMS)]) for k in ['mae','pearson','ccc','r2']}
    print(name,{k:round(v,6) for k,v in mm.items()})
Y=m[['y_'+d+'_b2' for d in DIMS]].to_numpy(float)
P=np.stack([m[['p_'+d+'_b2' for d in DIMS]].to_numpy(float),m[['p_'+d+'_b0' for d in DIMS]].to_numpy(float),m[['p_'+d for d in DIMS]].to_numpy(float)])
ae=np.abs(P-Y[None,:,:]).mean(2)
best=ae.argmin(0); po=P[best,np.arange(len(Y))]
print('oracle gate',{k:round(np.mean([metrics(Y[:,j],po[:,j])[k] for j in range(3)]),6) for k in ['mae','pearson','ccc','r2']})
for nm,idx in [('b2',0),('b0',1),('dapt',2)]:
    print(nm,'win',int((best==idx).sum()))
