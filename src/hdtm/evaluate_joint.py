"""Frozen 500-label OOF analysis. No inference or access to the independent test split."""
from pathlib import Path
import os,json,hashlib,argparse
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from itertools import combinations

M=['MAE','CCC','R2','Pearson','SRCC','RMSE']
EX=['sd_ratio','bias','order','linear','scale','bias_term','ccc_factor','ccc_correlation_loss','ccc_calibration_loss']
CFG=Path(__file__).resolve().parents[2]/'configs/hdtj'
A=Path(os.environ.get('SSR_ASSETS','./assets'))
ARMS=['J0','J1','J2','J3']
PAIRS=[('J1','J0'),('J2','J1'),('J3','J2'),('J3','J0')]
SHARED=Path(os.environ.get('HDTJ_STORE',Path(os.environ.get('HDTJ_HOME','./joint-run'))/'weights'))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        while chunk:=f.read(8*1024**2):h.update(chunk)
    return h.hexdigest()
def agg(q,keys,cols):
    t=q.groupby(keys)[cols].agg(['mean','std'])
    t.columns=['_'.join(c) for c in t.columns]
    return t.reset_index()
def export(out,name,q):
    pd.DataFrame(q).to_csv(out/(name+'.csv'),mode='x',index=False,float_format='%.12g',encoding='utf-8-sig')
def score(y,x):
    v=y.std()
    r=np.corrcoef(y,x)[0,1]
    k=x.std()/v
    b=(x-y).mean()
    z=(b/v)**2
    mse=np.mean((y-x)**2)
    c=2*k/(1+k*k+z)
    a,bx=np.triu_indices(len(x),1)
    true=np.sign(y[a]-y[bx])
    pred=np.sign(x[a]-x[bx])
    order=(1+(true*pred)[true!=0].mean())/2
    row=[abs(x-y).mean(),r*c,1-mse/v**2,r,np.corrcoef(rankdata(y),rankdata(x))[0,1],
         mse**.5,k,b,order,1-r*r,(k-r)**2,z,c,1-r,r*(1-c)]
    assert np.isfinite(row).all() and abs(sum(row[9:12])+row[2]-1)<1e-9
    assert abs(row[1]+sum(row[13:])-1)<1e-9
    return np.array(row)
def array(q,prefix):
    return 1+4*q[[prefix+k for k in 'VAD']].values.astype(float)
def match(q,h,f):
    assert len(q)==len(h)==100 and h.id.is_unique and q.id.is_unique and set(q.id)==set(h.id)
    if 'fold' in q:assert q.fold.eq(f).all()
    q=q.set_index('id').loc[h.id].reset_index()
    np.testing.assert_allclose(array(q,'y_'),array(h,'y_'),atol=1e-6,rtol=0)
    return q
def read_history():
    idx=pd.read_csv(CFG/'inventory.csv')
    assert len(idx)==210 and idx.budget.eq(500).all() and not idx.duplicated(['method','seed','fold']).any()
    units={}
    for v in idx.itertuples():
        p=A/v.file
        assert p.resolve().is_relative_to(A.resolve()) and sha(p)==v.sha256
        units[v.method,v.seed,v.fold]=pd.read_parquet(p)
    return units

def summary(units):
    rows=[];regions=[];sets={};detail=[]
    for method in sorted(set(k[0] for k in units)):
        for s in range(3):
            pieces=[]
            for f in range(5):
                h=units['HDT-M',s,f]
                q=match(units[method,s,f],h,f)
                pieces.append(q.assign(fold=f))
            z=pd.concat(pieces,ignore_index=True)
            assert len(z)==500 and z.id.is_unique
            y=np.concatenate([array(units['HDT-M',s,f],'y_') for f in range(5)])
            phases={'Final':'raw_' if 'raw_V' in z else 'p_'}
            if 'base_V' in z:phases['Base']='base_'
            for phase,pref in phases.items():
                x=array(z,pref)
                assert x.shape==y.shape and np.isfinite(x).all()
                sets[method,s,phase]=y,x
                info=dict(method=method,seed=s,phase=phase)
                stats=np.array([score(t,p) for t,p in zip(y.T,x.T)])
                for i,dim in enumerate(['V','A','D','Macro']):
                    a,b=(y[:,i],x[:,i]) if i<3 else (y.flatten(),x.flatten())
                    scores=stats[i] if i<3 else stats.mean(0)
                    rows.append(dict(**info,dim=dim,**dict(zip(M+EX,scores))))
                    d=abs(np.round(a,6)-3).round(6)
                    for key,r in dict(center=d<.2,transition=(d>=.2)&(d<.5),far=d>=.5).items():
                        e=b[r]-a[r]
                        regions.append(dict(**info,dim=dim,region=key,n=len(e),MAE=abs(e).mean(),bias=e.mean(),RMSE=np.sqrt(np.mean(e**2))))
                if method in ARMS:
                    frame=pd.DataFrame(dict(id=z.id,fold=z.fold,**info))
                    for j,d in enumerate('VAD'):frame['y_'+d]=y[:,j];frame['pred_'+d]=x[:,j]
                    detail.append(frame)
    tab=pd.DataFrame(rows)
    ref=pd.read_csv(CFG/'baseline_by_seed.csv')
    comp=ref.merge(tab.query('phase=="Final"'),on=['method','seed','dim'],validate='1:1')
    assert len(comp)==168
    for k in M:np.testing.assert_allclose(comp[k+'_x'],comp[k+'_y'],atol=5e-9,rtol=0)
    return tab,pd.DataFrame(regions),sets,detail

def contrast(tab,sets):
    pairs=PAIRS+[(a,c) for a in ARMS for c in ('HDT-M','HPL','H-S','H-U','T-HS','HDT-D','RankUp+RDA','SSR-RCUS')]
    rows=[];order=[]
    for m,c in pairs+[(a,a) for a in ARMS]:
        for phase in ['Base','Final']:
            if m==c and phase=='Base':continue
            ref='Base' if m==c else phase
            for s in range(3):
                if (c,s,ref) not in sets:continue
                y,x=sets[m,s,phase];truth,z=sets[c,s,ref]
                assert np.array_equal(y,truth)
                info=dict(candidate=m,control=c,phase=phase,ref_phase=ref,seed=s)
                a,b=np.triu_indices(500,1)
                for dim in ['V','A','D','Macro']:
                    r=tab[(tab.seed==s)&(tab.dim==dim)]
                    t=r[(r.method==m)&(r.phase==phase)].iloc[0]
                    u=r[(r.method==c)&(r.phase==ref)].iloc[0]
                    row=dict(**info,dim=dim)
                    for k in M:
                        gain=(t[k]-u[k])*(-1 if k in ('MAE','RMSE') else 1)
                        row[k+'_gain']=gain
                        row[k+'_pct']=100*gain/abs(u[k]) if abs(u[k])>1e-12 else np.nan
                        row[k+'_win']=int(gain>1e-12)
                    rows.append(row)
                    if dim!='Macro':
                        j='VAD'.index(dim)
                        d=np.sign(y[a,j]-y[b,j])
                        before=d*np.sign(z[a,j]-z[b,j])
                        after=d*np.sign(x[a,j]-x[b,j])
                        for scope,mask in [('OOF',d!=0),('same_fold',(d!=0)&(a//100==b//100))]:
                            l=before[mask];v=after[mask]
                            order.append(dict(**info,dim=dim,scope=scope,n=len(v),corrected=((l<0)&(v>0)).sum(),
                                broken=((l>0)&(v<0)).sum(),old_tied=(l==0).sum(),new_tied=(v==0).sum(),
                                accuracy_before=(1+l.mean())/2,accuracy_after=(1+v.mean())/2,gain=(v-l).mean()/2))
    return pd.DataFrame(rows),pd.DataFrame(order)

def read_runs(root,units,out,check_weights=False):
    probes=[];mix=[];cost=[];teacher=[];pair=[];links=[]
    for s in range(3):
        for f in range(5):
            folder=root/'cache'/f'500_{s}_{f}'
            meta=json.loads((folder/'meta.json').read_text())
            assert sha(folder/'stats.npz')==meta['files']['stats.npz']
            with np.load(folder/'stats.npz') as stats:
                teacher.append(dict(seed=s,fold=f,**{k:float(stats[k].mean()) for k in stats.files if k!='id'},
                        panel_full=float(stats['tc_full'][:64].mean()),max_cycles=max(max(c['cycles'],c['shuffle_cycles']) for c in meta['chunks'])))
            for method in ARMS:
                code=f's{s}_f{f}_{method}'
                p=root/'runs'/code
                result=json.loads((p/'done.json').read_text())
                ident=result['identity']
                assert ident['cache']==meta['files'] and ident['inputs']==meta['identity'] and ident['arm']==method
                assert sha(p/'oof.parquet')==result['oof']
                for stage,path in [('base',p/'base.pth'),('final',SHARED/(code+'.pth'))]:
                    if not check_weights:continue
                    assert path.is_file() and sha(path)==result[stage]
                    links.append(dict(method=method,seed=s,fold=f,stage=stage,sha256=result[stage],bytes=path.stat().st_size,path=str(path)))
                units[method,s,f]=pd.read_parquet(p/'oof.parquet')
                if method=='J0':j0=result['pair']
                if method=='J1':initial=result['pair']
                if method!='J0':assert result['pair']==initial
                assert j0['rng']==result['pair']['rng'] and j0['batches']==result['pair']['batches']
                tag=dict(method=method,seed=s,fold=f)
                pair.append(dict(**tag,code=ident['source'],**result['pair']['initial'],chain=result['pair']['batches'],stream=hashlib.sha256(str(result['pair']['rng']).encode()).hexdigest()))
                trace=result['trace']
                assert [r['step'] for r in trace['base']]==[1]+list(range(400,3201,400)) and len(trace['readout'])==96
                cost.append(dict(**tag,parameters=result['n_params'],seconds=result['seconds'],peak_GiB=result['peak']/2**30,
                       storage_GiB=result['bytes']/2**30,steps_sec=3296/result['seconds']))
                if method=='J0':continue
                for item in trace['base']+[dict(step=3296,monitor=trace['after'],diag={})]:
                    if 'monitor' in item:
                        u=item['monitor']
                        mix.append(dict(**tag,step=item['step'],tc=u['tc'],component_tv=u['component_tv'],min_pair_tv=u['min_pair_tv'],
                            effective=u['effective'],**{'gate'+str(i):w for i,w in enumerate(u['weights'])}))
                    d=item['diag']
                    if not d:continue
                    for layer,v in d['full_vs_ind'].items():
                        probes.append(dict(**tag,step=item['step'],layer=layer,full=v['norm'],ind=v['ref'],relation=v['diff'],
                            relative=v['diff']/v['ref'],cos=v['cos'],pre=item['norm'],post=d['postclip_norm'],gate_grad=d['gate_postclip_norm'],
                            gate_update=d['gate_update'],student_tc=d['util']['tc'],**{'ce_'+k:w for k,w in d['pseudo_ce'].items()}))
    for name,t,groups in [('dynamics',probes,['method','step','layer']),('mixture',mix,['method','step']),('cost',cost,['method'])]:
        q=pd.DataFrame(t)
        export(out,name,q)
        export(out,name+'_summary',q.drop(columns=['seed','fold']).groupby(groups).mean().reset_index())
    assert len(set(v['code'] for v in pair))==1
    export(out,'pair_check',pair);export(out,'teacher',teacher);export(out,'checkpoints',links) if check_weights else None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path);ap.add_argument('out',type=Path)
    ap.add_argument('--history-only',action='store_true')
    ap.add_argument('--check-weights',action='store_true')
    ap.add_argument('--predictions-only',action='store_true')
    args=ap.parse_args()
    out=args.out;out.mkdir(exist_ok=False)
    units=read_history()
    if args.predictions_only:
        assert not args.check_weights and not args.history_only
        for s in range(3):
            for f in range(5):
                for arm in ARMS:
                    folder=args.root/'runs'/f's{s}_f{f}_{arm}'
                    record=json.loads((folder/'done.json').read_text())
                    path=folder/'oof.parquet'
                    assert sha(path)==record['oof'] and record['identity']['arm']==arm
                    units[arm,s,f]=pd.read_parquet(path)
    elif not args.history_only:read_runs(args.root,units,out,args.check_weights)
    tab,regions,sets,detail=summary(units)
    export(out,'by_seed',tab);export(out,'regions',regions)
    export(out,'region_summary',agg(regions,['method','phase','dim','region'],['MAE','RMSE','bias']))
    table=agg(tab,['phase','method','dim'],M+EX)
    table=table[table.method!='HDT-M'].copy()  # J0 is the paired HDT-M row
    for k in M:table[k+'_rank']=table.groupby(['phase','dim'])[k+'_mean'].rank(ascending=k in ('MAE','RMSE'),method='min')
    export(out,'ranking',table.sort_values(['phase','dim','MAE_rank']))
    if not args.history_only:
        export(out,'OOF',pd.concat(detail))
        delta,order=contrast(tab,sets)
        export(out,'by_seed_delta',delta);export(out,'order',order)
        keys=['phase','ref_phase','candidate','control','dim']
        sums=agg(delta,keys,[k+'_gain' for k in M]+[k+'_pct' for k in M])
        wins=delta.groupby(keys)[[k+'_win' for k in M]].sum().reset_index()
        export(out,'contrasts',sums.merge(wins,on=keys))
    print(table.query('phase=="Final" and dim=="Macro"').sort_values('MAE_rank')[['method']+[k+'_mean' for k in M]].to_string(index=False))
if __name__=='__main__':main()
