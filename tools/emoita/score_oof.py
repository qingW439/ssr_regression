"""Offline OOF scoring only. No training or access to test data."""
import numpy as np
import pandas as pd
from pathlib import Path
def ranks(x):
    _,index,n=np.unique(x,return_counts=True,return_inverse=True)
    return (np.cumsum(n)-(n-1)/2)[index]
METHODS=('H-S','HPL','T-HS','Single teacher','HDT-D','HDT-M')
KEY=['MAE','CCC','R2','Pearson','SRCC','RMSE']
def score(y,p):
    y,p=np.array(y,dtype=float)*4+1,np.array(p,dtype=float)*4+1
    if not np.isfinite(y+p).all() or y.std()==0 or p.std()==0:raise ValueError('invalid/constant data')
    mse=np.mean((p-y)**2)
    cov=((y-y.mean())*(p-p.mean())).mean()
    values=[np.mean(abs(p-y)),2*cov/(y.var()+p.var()+(p.mean()-y.mean())**2),1-mse/y.var(),np.corrcoef(y,p)[0,1],np.corrcoef(ranks(y),ranks(p))[0,1],mse**.5]
    a,b=pd.Series(y),pd.Series(p)
    ss=((a-b)**2).sum()
    alt=[(a-b).abs().sum()/len(a),2*a.cov(b,ddof=0)/(a.var(ddof=0)+b.var(ddof=0)+(a.mean()-b.mean())**2),
         1-ss/((a-a.mean())**2).sum(),a.corr(b),a.rank(method='average').corr(b.rank(method='average')),(ss/len(a))**.5]
    np.testing.assert_allclose(values,alt,rtol=1e-10,atol=1e-12)
    return values
def evaluate(folder,clean,out):
    import json
    rows=[]
    for s in range(3):
        lb=pd.read_parquet(clean/'labeled'/f'lb500_s{s}.parquet').set_index('id',verify_integrity=True)
        assert len(lb)==500
        ids=json.loads((clean/f'folds/b500_s{s}/fold_manifest.json').read_text())['fold_ids']
        for method in METHODS:
            folds=[]
            for f in range(5):
                path=folder/f's{s}_f{f}'/method/'weights/oof_predictions.parquet'
                z=pd.read_parquet(path).set_index('id',verify_integrity=True)
                assert len(z)==100 and set(z.index)==set(ids[str(f)]) and (z.fold==f).all()
                for d in 'VAD':
                    np.testing.assert_allclose(z['y_'+d],lb.loc[z.index,d+'_norm'],atol=2e-7,rtol=0)
                folds.append(z.loc[ids[str(f)]])
            oof=pd.concat(folds,verify_integrity=True)
            assert len(oof)==500 and set(oof.index)==set(lb.index)
            for f,z in enumerate(folds+[oof]):
                for stage,col in [('Base','base_'),('Final','raw_')]:
                    v=np.array([score(z['y_'+d],z[col+d]) for d in 'VAD'])
                    for d,values in zip(['V','A','D','Macro'],[*v,v.mean(0)]):
                        rows.append([method,s,f if f<5 else -1,stage,d,*values])
    df=pd.DataFrame(rows,columns=['method','seed','fold','stage','dim',*KEY])
    assert len(df)==6*3*6*2*4
    out.mkdir(exist_ok=False,parents=True)
    df.to_csv(out/'absolute.csv',index=False)
    seeds=df[df.fold==-1]
    seeds.groupby(['method','stage','dim'])[KEY].agg(['mean','std']).to_csv(out/'summary.csv')
    idx=['seed','fold','stage','dim']
    ref=df[df.method=='HDT-M'].set_index(idx)[KEY]
    contrasts=[]
    for method in METHODS[:-1]:
        other=df[df.method==method].set_index(idx)[KEY]
        delta=(ref-other)*[-1,1,1,1,1,-1]
        contrasts.append(delta.reset_index().assign(reference=method))
    differences=pd.concat(contrasts)
    differences.to_csv(out/'paired.csv',index=False)
    metrics=[]
    for (method,stage,dim),group in differences.groupby(['reference','stage','dim']):
        q=group[group.fold==-1]
        z=group[group.fold>=0]
        assert len(q)==3 and len(z)==15
        base=seeds.query('method==@method and stage==@stage and dim==@dim').MAE.mean()
        for k in KEY:
            metrics.append([method,stage,dim,k,q[k].mean(),q[k].std(ddof=1),int((q[k]>0).sum()),int((z[k]>0).sum()),q[k].mean()*100/base if k=='MAE' else None])
    pd.DataFrame(metrics,columns=['reference','stage','dim','metric','mean_gain','sd','seed_wins','fold_wins','MAE_gain_pct']).to_csv(out/'paired_summary.csv',index=False)
if __name__=='__main__':
    y=[0.,0.25,0.25,1.]
    np.testing.assert_allclose(score(y,y),[0,1,1,1,1,0])
    assert np.isclose(score(y,[1,.75,.75,0])[4],-1)
    print('PASS arithmetic and tied ranks only')
