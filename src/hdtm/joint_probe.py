"""One stochastic forward, counterfactual backpropagations. No mutation of the live optimizer."""
import copy
import torch
from src.hdtm.joint_head import joint_log,log_parts
from src.hdtm.joint_loss import joint_ce
from src.hdtm.joint_reconstruction import tc
from src.hdtm.joint_runtime import require
from src.hdtm.joint_runtime import digest

def group(n):
    return 'encoder' if n.startswith('encoder.') else n.split('.')[1]

def metrics(xs,ys):
    def dot(a,b):return torch.stack([torch.dot(x.flatten(),y.flatten()) for x,y in zip(a,b)]).sum()
    dx=[a-b for a,b in zip(xs,ys)]
    u,v,d=dot(xs,xs).sqrt(),dot(ys,ys).sqrt(),dot(dx,dx).sqrt()
    return dict(norm=u.item(),ref=v.item(),diff=d.item(),cos=(dot(xs,ys)/(u*v)).item() if u*v>0 else None)

def compare(a,b):
    require(a.keys()==b.keys(),'unequal gradient coverage')
    out={}
    for g in ('encoder','fc1','fc2','gate','all'):
        keys=[k for k in a if g=='all' or group(k)==g]
        require(keys,g)
        out[g]=metrics([a[k] for k in keys],[b[k] for k in keys])
    return out

@torch.no_grad()
def utilization(z):
    lp,lw=log_parts(z)
    p,w=lp.exp(),lw.exp()
    j=joint_log(z).exp().double()
    j=j/j.sum((1,2,3),keepdim=True)
    dist=torch.stack([(p[:,i]-p[:,k]).abs().sum(-1).mean()*.5 for i in range(4) for k in range(i)])
    return dict(tc=tc(j).mean().item(),component_tv=dist.mean().item(),min_pair_tv=dist.min().item(),
                weights=w.mean(0).tolist(),effective=(-(w*lw).sum(-1)).exp().mean().item())

def relation(model,opt,sup,out,q,short):
    params=dict(model.named_parameters())
    def grad(loss):
        gs=torch.autograd.grad(loss,list(params.values()),allow_unused=True,retain_graph=True)
        return {k:v for k,v in zip(params,gs) if v is not None}
    z=joint_log(out)
    losses={k:joint_ce(z,q[k]) for k in ('ind','full','shuffle')}
    row=dict(util=utilization(out),pseudo_ce={k:v.item() for k,v in losses.items()})
    ind=grad(losses['ind'])
    for k in ('full','shuffle'):
        g=grad(losses[k])
        row[k+'_vs_ind']=compare(g,ind)
        if k=='full' and short:full=g
        if k=='shuffle' and short:row['full_vs_shuffle']=compare(full,g)
        del g
    del ind
    if not short:return row
    del full
    # Independent copies have identical optimizer groups and moment buffers.
    # Match updates by name, including all parameters with gradients.
    row['updates']={}
    for k in ('ind','full','shuffle'):
        total=grad(sup+.25*losses[k])
        m,o=copy.deepcopy((model,opt))
        o.zero_grad(set_to_none=True)
        for n,p in m.named_parameters():
            if n in total:p.grad=total[n].clone()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        post={n:p.grad for n,p in m.named_parameters() if p.grad is not None}
        o.step()
        with torch.no_grad():
            update={n:p-params[n] for n,p in m.named_parameters() if n in total}
        if k=='ind':pre0,post0,up0=total,post,update
        rec=dict(norm=float(norm),before=compare(total,pre0),after=compare(post,post0),delta=compare(update,up0))
        if k=='full':up1=update
        if k=='shuffle':row['updates_full_vs_shuffle']=compare(up1,update)
        row['updates'][k]=rec
        del m,o,post,total,update
    require(row['util']['component_tv']>0 and row['util']['tc']>0,'degenerate student')
    for k in ('full_vs_ind','full_vs_shuffle'):
        require(all(v['diff']>0 and v['norm']>0 for v in row[k].values()),'missing relation gradients')
    require(all(v['diff']>0 for v in row['updates']['full']['delta'].values()),'no update contrast')
    return row
