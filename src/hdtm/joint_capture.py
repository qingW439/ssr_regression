"""Instrument the actual train_hdt.main first base step in this process only."""
import sys,random,hashlib,pickle
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from src.hdtm import train_hdt as h
from src.hdtm.joint_runtime import require,ASSETS
class StopAfterStep(Exception):pass
class Overlay:
    def __init__(self,src,**fields):self._src=src;self.__dict__.update(fields)
    def __getattr__(self,k):return getattr(self._src,k)
def digest(*things):
    z=hashlib.sha256()
    for t in things:
        if torch.is_tensor(t):
            z.update(str((tuple(t.shape),t.dtype)).encode())
            z.update(t.detach().cpu().contiguous().numpy().tobytes())
        else:z.update(pickle.dumps(t,protocol=4))
    return z.hexdigest()
def rng(gpu):
    return digest(random.getstate(),np.random.get_state(),torch.get_rng_state(),*(torch.cuda.get_rng_state_all() if gpu else []))
def capture(pr,ids,original,selected,mode,work,device):
    calls=dict(labeled=0,pseudo=0,adapter=0,clip=0,adamw=0,forward=0)
    pair={};saved={};stat={'calls':calls,'pair':pair,'mode':mode}
    api=SimpleNamespace()
    groups0,dl0,obj0,loss0=h.param_groups,h.DataLoader,h.ct.objective,h.hist_loss
    def snap(tag,params):
        saved[tag]={k:v.detach().cpu().clone() for k,v in params if v is not None}
        require(all(torch.isfinite(v).all() for v in saved[tag].values()),'nonfinite '+tag)
    def groups(model,lr,decay):
        api.model=model
        groups=groups0(model,lr,decay)
        names={id(p):k for k,p in model.named_parameters()}
        pair['groups']=[dict(lr=g['lr'],names=[names[id(p)] for p in g['params']]) for g in groups]
        snap('init',model.named_parameters())
        pair['initial']=digest(*saved['init'].values())
        def before(module,inputs):
            calls['forward']+=1
            require(calls['forward']<=2 and module.training,'unexpected model call')
            pair['rng'+str(calls['forward'])]=rng(device=='cuda')
        model.register_forward_pre_hook(before)
        return groups
    def loader(*a,**k):
        dl=dl0(*a,**k)
        def only_one():
            t=next(iter(dl))
            if isinstance(a[0],h.UTexts):
                idx,ub=t;api.idx=idx.tolist()
                pair['u_ids']=[ids[i] for i in api.idx]
                pair['unlabeled']=digest(idx,*[ub[k] for k in sorted(ub)])
            else:
                lb,y,info=t
                pair['labeled']=digest(y,*[lb[k] for k in sorted(lb)],info)
            yield t
            raise RuntimeError('second batch forbidden')
        return only_one()
    def supervised(logits,y):
        calls['labeled']+=1
        loss=loss0(logits,y);stat['ce_s']=float(loss.detach())
        return loss
    def pseudo(logits,val,kind,alpha=None):
        require(kind=='ce' and alpha is None and calls['pseudo']==0,'unexpected loss')
        calls['pseudo']+=1
        idx=api.idx;orig=torch.as_tensor(original[idx],device=val.device)
        require(torch.equal(orig,val),'index/target mismatch')
        if mode!='original':
            calls['adapter']+=1
            val=torch.as_tensor(selected[idx],device=val.device)
        api.logits=logits;logits.retain_grad()
        loss,parts=obj0(logits,val,kind,alpha)
        with torch.no_grad():
            g=h.gaussian_target(val)
            ce=-(g*F.log_softmax(logits,-1)).sum(-1)
            require(torch.equal(ce.mean(),loss),'CE mismatch')
            snap('batch',[('value',val),('gaussian',g),('logits',logits),('ce',ce)])
            pair['logits']=digest(logits)
            stat.update(ce_u=float(loss),weighted_ce_u=float(loss)*.25,total=stat['ce_s']+.25*float(loss))
        return loss,parts
    def clip(params,max_norm,*a,**kw):
        require(max_norm==1.0 and calls['clip']==0,'clip')
        calls['clip']+=1
        def grads():return ((k,p.grad) for k,p in api.model.named_parameters())
        snap('pre',grads());snap('logits_grad',[('weighted',api.logits.grad)])
        expected=(api.logits.detach().softmax(-1)-saved['batch']['gaussian'].to(api.logits.device))*(.25/api.logits.shape[0]/3)
        stat['logits_grad_error']=float((api.logits.grad-expected).abs().max())
        require(stat['logits_grad_error']<1e-6,'lambda/gradient')
        g=torch.nn.utils.clip_grad_norm_(params,max_norm,*a,**kw)
        stat['pre_norm']=float(g);snap('post',grads())
        stat['post_norm']=sum(float(v.norm())**2 for v in saved['post'].values())**.5
        return g
    def opt(*a,**kw):
        o=torch.optim.AdamW(*a,**kw)
        require(not o.state and kw['weight_decay']==.0005,'unexpected starting AdamW')
        pair['optimizer']=dict(empty=True,defaults=o.defaults)
        def after(op,args,kwargs):
            calls['adamw']+=1
            require(all(int(u['step'])==1 for u in op.state.values()) and len(op.state)>0,'step count')
            snap('updated',api.model.named_parameters())
            pair['rng_end']=rng(device=='cuda')
            raise StopAfterStep()
        o.register_step_post_hook(after)
        return o
    overlay=Overlay(torch,optim=Overlay(torch.optim,AdamW=opt),nn=Overlay(torch.nn,utils=Overlay(torch.nn.utils,clip_grad_norm_=clip)))
    argv=['train_hdt.py','--assets',str(ASSETS),'--arm','hdtm','--budget',str(pr.budget),'--seed',str(pr.seed),'--fold',str(pr.fold),'--fused',str(pr.fused_path()),'--out-dir',str(work),'--device',device]
    with patch.object(sys,'argv',argv),patch.multiple(h,param_groups=groups,DataLoader=loader,hist_loss=supervised,ct=Overlay(h.ct,objective=pseudo),torch=overlay):
        try:h.main()
        except StopAfterStep:pass
        else:raise RuntimeError('missing stop')
    require(calls==dict(labeled=1,pseudo=1,adapter=int(mode!='original'),clip=1,adamw=1,forward=2),'unexpected path')
    stat['full_target_mean_abs']=(abs(selected-original).astype(float).mean(0)).tolist()
    return stat,saved
