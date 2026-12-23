"""FP64 IPF on three marginal constraints. No independence fallback."""
import torch

def marginals(q):
    return torch.stack([q.sum((2,3)),q.sum((1,3)),q.sum((1,2))],1)

def product(p):
    return p[:,0,:,None,None]*p[:,1,None,:,None]*p[:,2,None,None,:]

def tc(q):
    # Natural logs, nats. Accept exact zeros.
    return (torch.special.xlogy(q,q)-torch.special.xlogy(q,product(marginals(q)))).flatten(1).sum(1)

def fit(q,g,steps=100,tol=2e-8,eps=1e-12):
    if q.dtype!=torch.float64 or g.dtype!=q.dtype: raise TypeError("IPF requires float64")
    if not (q.isfinite().all() and g.isfinite().all() and q.min()>=0 and g.min()>0):
        raise ValueError("nonfinite or negative mass")
    x=q.clamp_min(eps)
    for it in range(1,steps+1):
        for i,axes in enumerate(((2,3),(1,3),(1,2))):
            den=x.sum(axes)
            if den.min()<=0: raise FloatingPointError("empty support")
            shape=[len(x),1,1,1]
            shape[i+1]=g.shape[-1]
            x.mul_((g[:,i]/den).reshape(shape))
        err=(marginals(x)-g).abs().flatten(1).amax(1)
        if err.max()<=tol:return x,it,err
    raise ArithmeticError(f"IPF failed after {steps} cycles, bad batch indices={(err>tol).nonzero().flatten().tolist()}, maximum={err.max()}")
