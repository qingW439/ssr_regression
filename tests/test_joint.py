import unittest,tempfile
from pathlib import Path
import torch
from src.hdtm.hist_loss import HistHead,gaussian_target,decode_corrected
from src.hdtm.joint_target import targets,mixture,load
from src.hdtm.joint_reconstruction import fit,marginals,product,tc
from src.hdtm.joint_head import JointHead,joint_log,marginal_log
from src.hdtm.joint_loss import joint_ce,supervised,unsupervised
from src.hdtm.ijcnn_state import batches,load_progress,save_progress
from src.hdtm.joint_runtime import digest

class JointTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(187)
        self.p=torch.randn(6,4,3,20,dtype=torch.float64).softmax(-1)
        self.y=torch.rand(6,3)
        self.g=gaussian_target(self.y.double())
    def test_ipf(self):
        q,s,c=targets(self.p,self.g)
        self.assertLess(c['permutation'],1e-13)
        for k in ('ind','full','shuffle'):
            self.assertLess((marginals(q[k].double())-self.g).abs().max(),1e-6)
        self.assertGreater(s['tv_full_ind'].mean(),1e-5)
        self.assertGreater(s['tv_full_shuffle'].mean(),1e-5)
        with self.assertRaises(ArithmeticError):fit(mixture(self.p),self.g,steps=1,tol=1e-15)
    def test_independent(self):
        z=torch.randn(6,3,20,requires_grad=True)
        q,_,_=targets(self.p,self.g)
        a=z.log_softmax(-1)
        log=a[:,0,:,None,None]+a[:,1,None,:,None]+a[:,2,None,None,:]
        ref=unsupervised('J0',z,self.y,{})
        torch.testing.assert_close(ref,supervised('J0',z,self.y))
        for k in ('ind','full','shuffle'):
            loss=joint_ce(log,q[k])
            torch.testing.assert_close(loss,ref)
            torch.testing.assert_close(torch.autograd.grad(loss,z,retain_graph=True)[0],torch.autograd.grad(ref,z,retain_graph=True)[0],atol=2e-7,rtol=1e-5)
    def test_rank_four(self):
        out=self.p.log().requires_grad_(),torch.zeros(6,4,dtype=torch.float64,requires_grad=True)
        j=joint_log(out)
        torch.testing.assert_close(j.exp(),mixture(self.p))
        torch.testing.assert_close(marginal_log(out).exp(),marginals(j.exp()))
        x=decode_corrected(marginal_log(out))
        torch.testing.assert_close(x,decode_corrected(marginals(j.exp()).log()))
        self.assertGreater(tc(j.exp()).min(),0)
        dz=torch.autograd.grad(joint_ce(j,mixture(self.p).detach()-product(self.p.mean(1)).detach()),out)
        self.assertGreater(min(x.norm() for x in dz),1e-7)
    def test_real(self):
        a,v,q,r=load(0,0)
        y=v[:16]
        z=torch.randn(16,3,20)
        old=-(gaussian_target(y)*z.log_softmax(-1)).sum(-1).mean()
        torch.testing.assert_close(unsupervised('J0',z,y,{}),old,atol=0,rtol=0)
        torch.testing.assert_close(marginals(q['full'][:16]),gaussian_target(y),atol=1e-6,rtol=0)
    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x'
            m=JointHead(HistHead(8))
            o=torch.optim.AdamW(m.parameters())
            def go():
                o.zero_grad()
                loss=supervised('J1',m(torch.randn(6,8)),self.y)
                loss.backward()
                o.step()
                return digest([m.state_dict(),o.state_dict(),torch.get_rng_state()])
            go()
            save_progress(p,'x',1,m,o,[])
            x=go()
            with self.assertRaises(ValueError):load_progress(p,'foreign',m,o)
            load_progress(p,'x',m,o)
            self.assertEqual(go(),x)
            a=batches(35,16,2)
            for i in range(5):next(a)
            self.assertTrue(torch.equal(next(a),next(batches(35,16,2,5))))
if __name__=='__main__':unittest.main(verbosity=2)
