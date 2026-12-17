"""Isolate saved AdamW moments from learning-rate rewarm on equal replay data."""
import collections,gc,hashlib,json,math,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'native-252m-sft-dec17'))
from frozen_eval_defs import PRE,BIG,DEVICE,forward,prediction,model,paths
T=256; B=4; STEPS=160; SEED=30247; DECAY=.07
data={n:np.load(PRE/f'data/train-{n}.npy',allow_pickle=False,mmap_mode='r') for n in ('wiki','python','stories')}
data['cpython']=np.load(BIG/'cpython-train.npy',allow_pickle=False,mmap_mode='r')
domain=list(data); mix=(.24,.31,.25,.20)
rng=np.random.default_rng(SEED)
schedule=[]
for t in range(STEPS):
    k=domain[int(rng.choice(4,p=mix))]
    schedule.append((k,rng.integers(0,len(data[k])-T-1,B).tolist()))
schedule_sha=hashlib.sha256(json.dumps(schedule).encode()).hexdigest()

def retention(f):
    ret=prediction(f)
    return ret,{n:{k:x[k] for k in ('bits','top1','n')} for n,x in ret.items()}

def compare(ret,base):
    z=np.array([[a[0]-b[0] for a,b in zip(x['windows'],base[n]['windows'])]
                for n,x in ret.items()])
    rng=np.random.default_rng(77201)
    sampled=np.stack([q[rng.integers(0,len(q),(4096,len(q)))].mean(1) for q in z])
    return list(np.quantile(sampled.mean(0),[.025,.975]))

def trial(arm,peak_lr,base):
    m,f=model('252M')
    m.train()
    opt=torch.optim.AdamW(m.parameters(),lr=peak_lr,betas=(.9,.95),weight_decay=DECAY,fused=True)
    steps_at_start=0
    if arm=='resume':
        p,h=paths['252M']
        x=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
        assert x['step']==8192
        opt.load_state_dict(x['optim'])
        steps_at_start=int(next(iter(opt.state.values()))['step'].item())
        assert steps_at_start==8192 and len(opt.state)==len(list(m.parameters()))
        # The optimizer state is the only difference under matched LR.
        for g in opt.param_groups:
            g.update(weight_decay=DECAY,betas=(.9,.95),eps=1e-8,fused=True)
        del x
    with torch.no_grad():
        reads=[(n,p.view(-1)[::4096]) for n,p in m.named_parameters() if p.numel()>=4096]
        initial=[p.clone() for _,p in reads]
    with torch.no_grad(): forward(f,torch.zeros((B,T),device=DEVICE,dtype=torch.long))
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    counts=collections.Counter();first={};trace=[]
    for i,(name,offsets) in enumerate(schedule,1):
        lr=peak_lr*min(1,i/16)*(.25+.75*.5*(1+math.cos(math.pi*i/STEPS)))
        for group in opt.param_groups:group['lr']=lr
        tokens=torch.tensor(np.array([data[name][j:j+T+1] for j in offsets],dtype=np.int64),device=DEVICE)
        counts[name]+=B*T
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(forward(f,tokens[:,:-1]).float().transpose(1,2),tokens[:,1:])
        loss.backward();g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i==1:
            with torch.no_grad():
                ss=torch.stack([((p-v)**2).sum() for (_,p),v in zip(reads,initial)]).sum()
                nn=sum(v.numel() for v in initial)
                first=dict(sampled_params=nn,update_rms=float((ss/nn).sqrt()),grad_norm=float(g),loss=float(loss.detach()))
            del reads,initial
        if i in (1,8,16,32,80,160):
            trace.append(dict(step=i,lr=lr,loss=float(loss.detach().item())))
    torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()
    m.eval()
    full,md=retention(f)
    result=dict(arm=arm,peak_lr=peak_lr,train_seconds=elapsed,steps=STEPS,active_targets=STEPS*T*B,previous_optimizer_steps=steps_at_start,
                first_step=first,trace=trace,peak_allocated_gib=peak/2**30,schedule_sha=schedule_sha,domain_positions=counts,
                macro_bits=statistics.mean(r['bits'] for r in md.values()),paired_95_vs_base=compare(full,base),domains=md)
    del opt,m,f,g,loss
    gc.collect();torch.cuda.empty_cache()
    return result

def main():
    m,f=model('252M');base,plain=retention(f);del m,f;gc.collect();torch.cuda.empty_cache()
    report=dict(untouched_bits=statistics.mean(x['bits'] for x in plain.values()),baseline=plain,
        trials=[],seed=SEED,scope='One replay sample order, both LR schedules fully crossed with same optimizer state initialized or restored. No fresh code, no Muon, no candidate promotion. Held intervals resample windows within domains, not seeds.')
    for arm,lr in (('reset',6.5e-5),('resume',6.5e-5),('resume',1.e-5),('reset',1.e-5)):
        x=trial(arm,lr,base)
        report['trials'].append(x)
        (D/'adamw-resume.json').write_text(json.dumps(report,indent=2)+'\n')
        print(arm,lr,x['macro_bits'],x['first_step'],x['train_seconds'],x['paired_95_vs_base'],flush=True)
if __name__=='__main__':main()

