"""Identical normalization to original average over three coordinates."""
import torch
from src.hdtm.hist_loss import gaussian_target,hist_loss
from src.hdtm.joint_head import joint_log,marginal_log
from src.hdtm import joint_runtime as runtime

def marginal_ce(out,values):
    return -(gaussian_target(values)*marginal_log(out)).sum(-1).mean()

def supervised(arm,out,y):
    return hist_loss(out,y) if arm=='J0' else marginal_ce(out,y)

def joint_ce(log_joint,target):
    return -(target*log_joint).flatten(1).sum(1).mean()/3

def unsupervised(arm,out,values,q):
    if arm=='J0':return runtime.objective(out,values,'ce')[0]
    if arm=='J1':return marginal_ce(out,values)
    return joint_ce(joint_log(out),q[{'J2':'ind','J3':'full','probe':'shuffle'}[arm]])
