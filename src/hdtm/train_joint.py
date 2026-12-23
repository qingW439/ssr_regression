"""500-label paired study. Run as a module from the pinned repository."""
import argparse,fcntl,sys,subprocess,json,time,os,shutil,gc,hashlib,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.hdtm import train_hdt as h
from src.hdtm.joint_runtime import observation,fingerprint
from src.hdtm.joint_runtime import optimizer_manifest
from src.hdtm.joint_runtime import digest,state
from src.hdtm.ijcnn_state import batches,save_progress,load_progress,save_json
from src.hdtm.joint_head import Student
from src.hdtm.joint_loss import supervised,unsupervised
from src.hdtm.joint_target import HOME,STORE,ROOT,CFG,sha,require,load
from src.hdtm.joint_probe import relation,utilization

PLAN=json.loads((CFG/'plan.json').read_text())
R=h.config('student')
DEV=torch.device('cuda:0')
AUD=HOME/'audit'

def verify():
    files=json.loads((CFG/'sources.json').read_text())
    for path,expected in files.items():
        require(sha(ROOT/path)==expected,'source mismatch '+path)
    require(torch.cuda.is_available(),'CUDA required')
    return sha(CFG/'sources.json')

class Experiment:
    def __init__(self,s,f,code):
        p,self.v,self.cache,meta=load(s,f)
        self.s,self.f=s,f
        pins=meta['identity']['pins']
        require(sha(p.label_path)==pins['labels'] and sha(h.UVR/'model.safetensors')==pins['UVR'],'wrong inputs')
        p.validate()
        tr,self.ho=p.student_unit()
        h.verify_sizes(p,tr,self.ho)
        self.ids,self.texts=p.load_unlabeled()
        self.gold=h.GoldData(tr)
        self.key=dict(source=code,inputs=meta['identity'],cache=meta['files'],recipe=R,train=digest(tr.id.tolist()),torch=str(torch.__version__))
        self.p=p
    def init(self,arm):
        h.set_seed(1000*self.s+self.f)
        self.tok=h.AutoTokenizer.from_pretrained(str(h.UVR),local_files_only=True,use_fast=True)
        self.collate=h.TextCollator(self.tok,128)
        m=(h.HistVAD() if arm=='J0' else Student()).to(DEV)
        o=torch.optim.AdamW(h.param_groups(m,R['lr'],R['layer_decay']),weight_decay=R['weight_decay'])
        return m,o
    def stream(self,start,readout=False):
        offset=100*self.s+self.f
        lb=batches(len(self.gold),16,17000+self.f if readout else 31000+offset,start)
        ul=batches(6000,16,19000+offset,start)
        while True:
            ix=next(lb).tolist()
            b,y,ids=self.collate([self.gold[i] for i in ix])
            b={k:v.to(DEV) for k,v in b.items()}
            y=y.to(DEV)
            if readout:
                yield b,y,ids
                continue
            u=next(ul)
            ub=self.tok([self.texts[i] for i in u.tolist()],padding=True,truncation=True,max_length=128,return_tensors='pt')
            yield b,y,ids,u,{k:v.to(DEV) for k,v in ub.items()}
    def step(self,m,o,arm,batch,n,probe=False,audit=False):
        b,y,ids,u,ub=batch
        m.train()
        o.zero_grad(set_to_none=True)
        sup=supervised(arm,m(**b),y)
        out=m(**ub)
        need=('ind','full','shuffle') if probe else {'J2':('ind',),'J3':('full',)}.get(arm,())
        q={k:self.cache[k][u].to(DEV) for k in need}
        ce=unsupervised(arm,out,self.v[u].to(DEV),q)
        total=sup+R['lam']*ce
        diag={}
        snap=None
        if probe:
            with observation(m,DEV):
                diag=relation(m,o,sup,out,q,audit)
            snap=m.head.gate.weight.detach().clone()
        total.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        if probe:
            diag['gate_postclip_norm']=m.head.gate.weight.grad.norm().item()
            diag['postclip_norm']=torch.stack([p.grad.norm() for p in m.parameters() if p.grad is not None]).norm().item()
        o.step()
        if probe:
            diag['gate_update']=(snap-m.head.gate.weight).norm().item()
            require(diag['gate_update']>0 and diag['gate_postclip_norm']>0,'gate disconnected')
        return dict(step=n,sup=sup.item(),pseudo=ce.item(),total=total.item(),norm=norm.item(),diag=diag)
    def read(self,m,o,arm,batch):
        b,y,_=batch
        m.train()
        o.zero_grad(set_to_none=True)
        loss=supervised(arm,m(**b),y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        o.step()
        return loss.item()
    @torch.no_grad()
    def monitor(self,m,arm):
        if arm=='J0':return {}
        with observation(m,DEV):
            m.eval()
            x=self.tok(self.texts[:64],padding=True,truncation=True,max_length=128,return_tensors='pt')
            z=h.HistVAD.forward(m,**{k:v.to(DEV) for k,v in x.items()})
            return utilization(z)
    def predict(self,m):
        with observation(m,DEV):
            m.eval()
            pred=h.predict_texts(m,self.ho.text.tolist(),self.tok,DEV)
        require(pred.shape==(100,3) and np.isfinite(pred).all(),'OOF shape')
        return pred

def test_old(e,root):
    from src.hdtm import joint_capture as capture
    trace,raw=capture.capture(e.p,e.ids,e.v.numpy(),e.v.numpy(),'original',root/'original','cuda')
    m,o=e.init('J0')
    batch=next(e.stream(0))
    require(trace['pair']['u_ids']==[e.ids[i] for i in batch[3].tolist()],'J0 UIDs')
    rec=e.step(m,o,'J0',batch,1)
    require(rec['sup']==trace['ce_s'] and rec['pseudo']==trace['ce_u'],'J0 loss')
    delta=max((p.detach().cpu()-raw['updated'][n]).abs().max().item() for n,p in m.named_parameters())
    require(delta==0,'J0 parameter mismatch')
    save_json(root/'J0.json',dict(trace=trace,actual=rec,max_difference=delta))
    return digest(m.encoder.state_dict())

def audit(code):
    root=Path(tempfile.mkdtemp(prefix='smoke-',dir=AUD))
    e=Experiment(0,0,code)
    test_old(e,root)
    gc.collect()
    m,o=e.init('J3')
    manifest=optimizer_manifest(m,o,R)
    init=state(m,o)
    stream=e.stream(0)
    log=[]
    for n in range(1,PLAN['audit_steps']+1):
        if n==17:
            path=root/'step16.pt'
            save_progress(path,e.key,16,m,o,log)
            st=state(m,o)
            batch=next(stream)
            e.step(m,o,'J3',batch,n)
            ref=state(m,o)
            k,log=load_progress(path,e.key,m,o)
            require(k==16 and state(m,o)==st,'checkpoint restore')
            stream=e.stream(k)
            resumed=next(stream)
            require(digest(resumed)==digest(batch),'sampler mismatch')
            log.append(e.step(m,o,'J3',resumed,n))
            require(state(m,o)==ref,'update replay')
        else:
            log.append(e.step(m,o,'J3',next(stream),n,n in (1,32),True))
        if n in (1,17,32):
            print('audit',n,log[-1]['total'],flush=True)
            save_json(root/'steps.json',log)
    opt=torch.optim.AdamW(m.parameters(),lr=R['readout_lr'],weight_decay=R['readout_wd'])
    ro=optimizer_manifest(m,opt,R,True)
    loss=e.read(m,opt,'J3',next(e.stream(0,True)))
    e.predict(m)  # Verify prediction type and shape, without scoring or selecting.
    check=dict(source=code,initial=init,unit=e.key,readout_loss=loss,optimizer=manifest,readout_optimizer=ro,
               gpu=torch.cuda.get_device_name(),replay_exact=True,folder=root.name,steps=sha(root/'steps.json'),j0=sha(root/'J0.json'))
    save_json(root/'passed.json',check)
    print('PASS',root.name,flush=True)

def unit(e,arm):
    t0=time.monotonic()
    name=f's{e.s}_f{e.f}_{arm}'
    root=HOME/'runs'/name
    root.mkdir(exist_ok=True)
    final=STORE/(name+'.pth')
    base=root/'base.pth'
    ident=dict(**e.key,arm=arm)
    end=root/'done.json'
    if end.exists():
        prev=json.loads(end.read_text())
        require(prev['identity']==ident and sha(base)==prev['base'] and sha(final)==prev['final'] and sha(root/'oof.parquet')==prev['oof'],'existing result conflict')
        return
    require(min(shutil.disk_usage(p).free for p in (HOME,STORE))>5e9,'space')
    torch.cuda.reset_peak_memory_stats()
    m,o=e.init(arm)
    manifest=optimizer_manifest(m,o,R)
    init=state(m,o)
    history=[]
    start=0
    if base.exists():
        start,history=load_progress(base,ident,m,o)
        require(0<start<=3200 and history[-1]['step']==start,'resume')
    seq=e.stream(start)
    chain=history[-1]['batches'] if history else ''
    elapsed=history[-1]['elapsed'] if history else 0.
    totals=np.zeros(4)
    for n in range(start+1,3201):
        batch=next(seq)
        chain=digest((chain,batch[2],batch[3]))
        row=e.step(m,o,arm,batch,n,arm!='J0' and n in PLAN['probes'])
        totals+=[row[k] for k in ('sup','pseudo','total','norm')]
        if n in PLAN['probes'] or n%400==0:
            row.update(batches=chain,rng=fingerprint(DEV),elapsed=elapsed+time.monotonic()-t0)
            if n%400==0:
                row.update(mean400=(totals/400).tolist(),monitor=e.monitor(m,arm))
                totals.fill(0.)
            history.append(row)
            if n%400==0:
                save_progress(base,ident,n,m,o,history)
                save_json(root/'history.json',history)
            print(name,n,round(row['total'],6),round(row['elapsed'],1),flush=True)
    del o
    pred=e.predict(m)
    opt=torch.optim.AdamW(m.parameters(),lr=R['readout_lr'],weight_decay=R['readout_wd'])
    ro=optimizer_manifest(m,opt,R,True)
    stream=e.stream(0,True)
    losses=[]
    for n in range(96):
        batch=next(stream)
        chain=digest((chain,batch[2]))
        losses.append(e.read(m,opt,arm,batch))
    after=e.monitor(m,arm)
    final_pred=e.predict(m)
    summary=dict(base=history,readout=losses,after=after)
    if final.exists():
        # A previous process committed the final checkpoint but not its manifest.
        ck=torch.load(final,map_location='cpu',weights_only=True)
        require(ck['identity']==ident and ck['step']==96 and digest(ck['model'])==digest(m.state_dict()),'existing final conflict')
        del ck
    else:save_progress(final,ident,96,m,opt,summary)
    pair=dict(batches=chain,rng=[x['rng'] for x in history]+[fingerprint(DEV)],initial=init)
    if arm in ('J2','J3'):
        other=json.loads((root.parent/(name[:-2]+'J1')/'done.json').read_text())
        require(pair==other['pair'],'unpaired seed or batches')
    if arm=='J1':
        other=json.loads((root.parent/(name[:-2]+'J0')/'done.json').read_text())
        require(pair['batches']==other['pair']['batches'] and pair['rng']==other['pair']['rng'],'J0 streams')
    df=pd.DataFrame(dict(id=e.ho.id.tolist(),fold=e.f))
    for j,d in enumerate('VAD'):
        df['y_'+d]=e.ho[d+'_norm'].values.astype('float32')
        df['base_'+d]=pred[:,j]
        df['raw_'+d]=final_pred[:,j]
    path=root/'oof.parquet'
    if path.exists():require(pd.read_parquet(path).equals(df),'prediction conflict')
    else:
        tmp=root/'pending.parquet'
        df.to_parquet(tmp,index=False)
        tmp.rename(path)
    report=dict(identity=ident,base_source=ident['source'],pair=pair,manifest=manifest,readout_optimizer=ro,trace=summary,
                n_params=sum(p.numel() for p in m.parameters()),peak=torch.cuda.max_memory_allocated(),
                seconds=elapsed+time.monotonic()-t0,bytes=base.stat().st_size+final.stat().st_size,
                oof=sha(path),base=sha(base),final=sha(final))
    save_json(end,report)
    print('DONE',name,report['seconds'],flush=True)

def run(code,folder):
    require(Path(folder).name==folder and folder.startswith('smoke-'),'path')
    auditdir=AUD/folder
    passed=json.loads((auditdir/'passed.json').read_text())
    require(passed['source']==code and passed['replay_exact'] and passed['steps']==sha(auditdir/'steps.json') and passed['j0']==sha(auditdir/'J0.json'),'audit required')
    for s in PLAN['seeds']:
        for f in PLAN['folds']:
            e=Experiment(s,f,code)
            for arm in PLAN['arms']:
                unit(e,arm)
                gc.collect()
    print('COMPLETE 60',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--audit',action='store_true')
    action.add_argument('--run-verified')
    args=parser.parse_args()
    for d in (AUD,STORE,HOME/'runs'):d.mkdir(parents=True,exist_ok=True)
    with (HOME/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        code=verify()
        if args.audit:audit(code)
        else:run(code,args.run_verified)
