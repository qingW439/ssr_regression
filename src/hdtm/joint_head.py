"""Rank-four mixture. All log probabilities stay normalized in log space."""
import torch
from torch import nn
from src.hdtm.hist_loss import K
from src.hdtm import train_hdt as original

class JointHead(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.fc1=old.fc1
        self.act=old.act
        hidden=old.fc2.in_features
        self.fc2=nn.Linear(hidden,4*3*K)
        self.gate=nn.Linear(hidden,4)
        if self.fc2.weight.view(4,-1).unique(dim=0).size(0)!=4:
            raise RuntimeError('components identical')

    def forward(self,x):
        x=self.act(self.fc1(x))
        return self.fc2(x).view(-1,4,3,K),self.gate(x)

def log_parts(out):
    logits,gates=out
    return logits.log_softmax(-1),gates.log_softmax(-1)

def marginal_log(out):
    p,w=log_parts(out)
    return (p+w[:,:,None,None]).logsumexp(1)

def joint_log(out):
    p,w=log_parts(out)
    return (w[:,:,None,None,None]+p[:,:,0,:,None,None]+p[:,:,1,None,:,None]+p[:,:,2,None,None,:]).logsumexp(1)

class Student(original.HistVAD):
    def __init__(self):
        super().__init__()
        # Preserve the original encoder, fc1 and subsequent dropout RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.head=JointHead(self.head)

    def forward(self,**batch):
        out=super().forward(**batch)
        return out if self.training else marginal_log(out)
