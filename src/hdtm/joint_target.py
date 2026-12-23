"""Frozen same-ID teacher mixture and independent controls. No gold labels read here."""
from pathlib import Path
import json,os,tempfile
import numpy as np
import torch
from src.hdtm.budget_protocol import BudgetProtocol,_sha256_file as sha
from src.hdtm.joint_runtime import require,checked_prob,decode
from src.hdtm.hist_loss import gaussian_target
from src.hdtm.joint_reconstruction import product,marginals,fit,tc

ROOT=Path(__file__).resolve().parents[2]
CFG=ROOT/'configs/hdtj'
HOME=Path(os.environ.get('HDTJ_HOME','./joint-run')).resolve()
STORE=Path(os.environ.get('HDTJ_STORE',HOME/'weights')).resolve()
KINDS=('ind','raw','full','shuffle')

def mixture(p):
    require(p.shape[1:]==(4,3,20),'teacher axis')
    return sum(product(t) for t in p.unbind(1))/4

def targets(p,g):
    p=p.double()
    p=p/p.sum(-1,keepdim=True)
    g=g.double()
    g=g/g.sum(-1,keepdim=True)
    avg=p.mean(1)
    raw=mixture(p)
    # Fixed, distinct cyclic offsets within each text. Each teacher occurs once per axis.
    alt=mixture(torch.stack([p[:,:,i].roll(i,1) for i in range(3)],2))
    d=(raw-mixture(p[:,[2,0,3,1]])).abs().max()
    require(d<1e-13,'permutation')
    full,n,e=fit(raw,g)
    shuffle,m,f=fit(alt,g)
    data=dict(ind=product(g),raw=raw,full=full,shuffle=shuffle)
    def tv(a,b):return (a-b).abs().flatten(1).sum(1)*.5
    stats=dict(tc_shuffle_pre=tc(alt),tv_raw_ind=tv(raw,product(avg)),tv_raw_shuffle=tv(raw,alt),
               tv_full_ind=tv(full,data['ind']),tv_full_shuffle=tv(full,shuffle),
               ipf_err=e,shuffle_err=f)
    for name,q in {**data,'alt':alt,'ind_pre':product(avg)}.items():
        ref=avg if name in ('raw','alt','ind_pre') else g
        fp=q.float()
        z=fp.double()
        require(z.isfinite().all() and z.min()>=0,'invalid probability')
        err=(marginals(z)-ref).abs().flatten(1).amax(1)
        mass=(z.flatten(1).sum(1)-1).abs()
        require(max(err.max(),mass.max())<=1e-6,name+' FP32 invalid')
        stats['margin_'+name]=err
        stats['mass_'+name]=mass
        stats['tc_'+name]=tc(z/z.flatten(1).sum(1)[:,None,None,None])
    return {k:v.float() for k,v in data.items()},stats,dict(cycles=n,shuffle_cycles=m,permutation=float(d))

def sources(s,f):
    a=BudgetProtocol(500,s,f)
    key=f'500_{s}_{f}'
    pin=json.loads((ROOT/'configs/hdtm/paired_inputs.json').read_text())[key]
    teachers=json.loads((CFG/'teachers.json').read_text())[key]
    for name,path in dict(fused=a.fused_path(),ids=a.u_ids_path,pool=a.ulb_path,split=a.split_path,manifest=a.manifest_path).items():
        require(sha(path)==pin[name],name)
    ids=a.load_u_ids()
    require(len(set(ids))==len(ids)==6000,'ID')
    arr=[]
    for j in range(4):
        path=a.teacher_path(j)
        require(sha(path)==teachers[j],'teacher checksum')
        with np.load(path,allow_pickle=True) as z:
            require(z['u_ids'].tolist()==ids and int(z['budget'])==500,'teacher UID')
            arr.append(checked_prob(torch.from_numpy(z['u_probs'])))
    with np.load(a.fused_path(),allow_pickle=True) as z:
        require(z['u_ids'].tolist()==ids,'fusion UID')
        v=torch.from_numpy(z['u_value'])
        q=checked_prob(torch.from_numpy(z['u_probs']))
    p=torch.stack(arr,1)
    avg=p.mean(1)
    require((avg/avg.sum(-1,keepdim=True)-q).abs().max()<1e-6,'fusion')
    require(v.shape==(6000,3) and v.min()>=0 and v.max()<=1 and (decode(q)-v).abs().max()<1e-6,'decoded center')
    return a,p,v,dict(key=key,pins=pin,teachers=teachers,ids=a.u_ids_sha256(),
                      code=[sha(Path(__file__).with_name(n+'.py')) for n in ('joint_target','joint_reconstruction','hist_loss')])

def load(s,f,create=False):
    a,p,v,info=sources(s,f)
    dest=HOME/'cache'/info['key']
    if create and not dest.exists():
        dest.parent.mkdir(exist_ok=True,parents=True)
        tmp=Path(tempfile.mkdtemp(dir=dest.parent,prefix='build-'+info['key']+'-'))
        out={k:np.lib.format.open_memmap(tmp/(k+'.npy'),mode='w+',dtype='float32',shape=(6000,20,20,20)) for k in KINDS}
        metrics=[];chunks=[]
        for i in range(0,len(p),64):
            try:
                data,row,diag=targets(p[i:i+64],gaussian_target(v[i:i+64]))
            except Exception as ex:
                (tmp/'failure.txt').write_text(f'{i} {ex}')
                raise
            for k,x in data.items():out[k][i:i+len(x)]=x.numpy()
            metrics.append(row);chunks.append(diag)
        for arr in out.values():arr.flush()
        arrays={k:torch.cat([m[k] for m in metrics]).numpy() for k in metrics[0]}
        np.savez(tmp/'stats.npz',id=np.asarray(a.load_u_ids()),**arrays)
        audit={k:[float(fun(x)) for fun in (np.min,np.mean,np.max)] for k,x in arrays.items()}
        for k in ('tv_full_ind','tv_full_shuffle','tv_raw_ind','tv_raw_shuffle','tc_full'):
            require(audit[k][1]>1e-10,'degenerate '+k)
        report=dict(identity=info,stats=audit,chunks=chunks,files={k:sha(tmp/k) for k in ['stats.npz']+[k+'.npy' for k in KINDS]})
        (tmp/'meta.json').write_text(json.dumps(report,allow_nan=False))
        tmp.rename(dest)
    doc=json.loads((dest/'meta.json').read_text())
    require(doc['identity']==info,'wrong cache')
    for k,h in doc['files'].items():require(sha(dest/k)==h,k)
    with np.load(dest/'stats.npz') as z:require(z['id'].tolist()==a.load_u_ids(),'row identity')
    arrays={k:torch.from_numpy(np.load(dest/(k+'.npy'),mmap_mode='c')) for k in KINDS}
    return a,v,arrays,doc

if __name__=='__main__':
    import argparse
    argparse.ArgumentParser(description='Build pinned 500-label targets').parse_args()
    for s in range(3):
        for f in range(5):
            a,v,arrays,doc=load(s,f,True)
            print(s,f,{k:doc['stats'][k][1] for k in ('tc_raw','tc_full','tv_full_ind','tv_full_shuffle')},flush=True)
