"""Matched continuation from preserved AdamW state. Isolate only the fresh-source slot."""
import argparse,gc,hashlib,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'native-252m-sft-dec17'))
from frozen_eval_defs import PRE,BIG,DEVICE,forward,prediction,model,sha,paths
PLAN=D/'train'
report=json.loads((PLAN/'manifest.json').read_text())
contract=json.loads((PLAN/'schedule-manifest.json').read_text())
assert sha(PRE/'tokenizer.json')==report['tokenizer_sha256']
assert sha(PLAN/'matched-schedule.npz')==contract['array_file_sha256']
assert sha(PLAN/'train.npy')==report['stats']['train']['tokens_file_sha256']
assert sha(PLAN/'train-documents.jsonl')==report['stats']['train']['docs_file_sha256']
fresh=np.load(PLAN/'train.npy',mmap_mode='r',allow_pickle=False)
doc=[json.loads(x) for x in (PLAN/'train-documents.jsonl').read_text().splitlines()]
plan=np.load(PLAN/'matched-schedule.npz',allow_pickle=False)
old={}
for k in ('wiki','python','stories'):
    p=PRE/'data'/f'train-{k}.npy'
    assert sha(p)==contract['train_arrays'][k]['hash']
    old[k]=np.load(p,mmap_mode='r',allow_pickle=False)
STEPS=1024; WIDTH=512; GRAD_ACC=4; MICRO=2
assert contract['exact_targets_per_arm']==STEPS*WIDTH*GRAD_ACC*MICRO
assert contract['fresh_code_targets']==STEPS*WIDTH*2
assert all(len(plan[k])==STEPS*2 for k in ('code_old','code_new','shared_wiki','shared_python','shared_stories'))
assert not (set(plan['code_old'])&set(plan['shared_python']))
for i,j in plan['code_new']:
    assert j+WIDTH+1<=doc[i]['token_count']
assert len(set(map(tuple,plan['code_new'])))==STEPS*2

def rows(arm,t):
    prefix=[old[k][i:i+WIDTH+1] for k in ('wiki','python','stories') for i in plan['shared_'+k][t*2:t*2+2]]
    if arm=='fresh':
        for i,j in plan['code_new'][t*2:t*2+2]:
            a=doc[i]['offset']+j;prefix.append(fresh[a:a+WIDTH+1])
    else:
        prefix.extend(old['python'][i:i+WIDTH+1] for i in plan['code_old'][t*2:t*2+2])
    # Same per-update permutation in both branches; all positive target labels.
    rot=t%4
    if rot:prefix=prefix[2*rot:]+prefix[:2*rot]
    return np.asarray(prefix,dtype=np.int64)

def reset_stats():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

def lr_at(t):
    if t<STEPS//2:return 1e-5
    return 1e-5*(1-.5*((t-STEPS//2)/(STEPS-STEPS//2-1)))

def summarise_retention(f):
    return {n:{k:x[k] for k in ('bits','n','top1')} for n,x in prediction(f).items()}

@torch.no_grad()
def code_eval(f,part):
    folder=D/part
    section=report['stats'][part]
    p=folder/f'{part}.npy'; ix=folder/f'{part}-documents.jsonl'
    assert sha(p)==section['tokens_file_sha256'] and sha(ix)==section['docs_file_sha256']
    arr=np.load(p,allow_pickle=False,mmap_mode='r')
    rs=[json.loads(l) for l in ix.read_text().splitlines()]
    pkgs={}
    rng=np.random.default_rng(7193745)
    for v in rs:
        pkgs.setdefault(v['package'],[]).extend(v['offset']+i for i in range(0,v['token_count']-WIDTH,WIDTH+1))
    result={}
    for k,z in pkgs.items():
        ii=rng.choice(z,size=min(64,len(z)),replace=False)
        data=np.asarray([arr[i:i+WIDTH+1] for i in ii],dtype=np.int64)
        loss=nt=hits=0.
        for j in range(0,len(data),4):
            q=torch.tensor(data[j:j+4],device=DEVICE)
            scores=forward(f,q[:,:-1])[:,128:].float()
            labels=q[:,129:]
            loss+=float(F.cross_entropy(scores.transpose(1,2),labels,reduction='sum'))
            hits+=int((scores.argmax(-1)==labels).sum())
            nt+=labels.numel()
        result[k]=dict(bits=loss/nt/math.log(2),top1=hits/nt,n=int(nt),windows=len(ii))
    return result

def save_json(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(p)

def finish(base,ends):
    res=dict(protocol=contract,base=base,arms=ends,claim='One matched data comparison. Fixed warm AdamW at low LR. Package LM prediction and general retention are not software task passes.')
    save_json(D/'comparison.json',res)
    return res

def run(arm):
    m,f=model('252M')
    m.train()
    opt=torch.optim.AdamW(m.parameters(),lr=1e-5,betas=(.9,.95),weight_decay=.10,fused=True)
    p,h=paths['252M']
    state=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
    assert state['step']==8192
    opt.load_state_dict(state['optim'])
    assert len(opt.state)==len(list(m.parameters()))
    assert int(next(iter(opt.state.values()))['step'].item())==8192
    del state
    first=0; previous=0.
    resume=D/f'{arm}-partial.pt'
    if resume.exists():
        x=torch.load(resume,weights_only=True,map_location='cpu',mmap=True)
        assert x['data_index']==contract['array_file_sha256'] and x['base_sha256']==h and x['arm']==arm
        m.load_state_dict(x['model']);opt.load_state_dict(x['optim'])
        first=x['completed_updates'];previous=x['train_seconds'];del x
    reset_stats();start=time.monotonic()
    for t in range(first,STEPS):
        if (D/'stop.flag').exists():
            torch.cuda.synchronize()
            save_json(D/'progress.json',dict(state='stopped',arm=arm,next_update=t,train_seconds=previous+time.monotonic()-start))
            raise SystemExit('Stop flag found; existing check points preserved')
        a=rows(arm,t)
        assert a.shape==(MICRO*GRAD_ACC,WIDTH+1)
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:g['lr']=lr_at(t)
        losses=[]
        for j in range(GRAD_ACC):
            v=torch.tensor(a[j*MICRO:j*MICRO+MICRO],device=DEVICE)
            loss=F.cross_entropy(forward(f,v[:,:-1]).float().transpose(1,2),v[:,1:])/GRAD_ACC
            loss.backward();losses.append(loss.detach())
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (t+1)%128==0:
            torch.cuda.synchronize()
            sec=previous+time.monotonic()-start
            progress=dict(state='running',arm=arm,updates=t+1,active_targets=(t+1)*WIDTH*GRAD_ACC*MICRO,
                train_seconds=sec,last_step_loss=float(torch.stack(losses).sum()),lr=lr_at(t),allocated_gib=torch.cuda.max_memory_allocated()/2**30)
            save_json(D/'progress.json',progress);print(json.dumps(progress),flush=True)
        if t+1==512:
            freeze=time.monotonic()
            temp=D/f'{arm}-temp.pt'
            torch.save(dict(completed_updates=t+1,train_seconds=sec, data_index=contract['array_file_sha256'],
                base_sha256=h,arm=arm,model=m.state_dict(),optim=opt.state_dict()),temp)
            temp.replace(resume)
            start+=time.monotonic()-freeze
    torch.cuda.synchronize()
    elapsed=previous+time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()/2**30
    m.eval()
    del opt
    result=dict(train_seconds=elapsed,active_targets=contract['exact_targets_per_arm'],
        projected_tps=contract['exact_targets_per_arm']/elapsed,peak_allocated_gib=peak,
        dev=code_eval(f,'dev'),prior=summarise_retention(f))
    name=D/f'{arm}-weights.pt'; tmp=D/f'{arm}-weights.tmp'
    torch.save(dict(base_sha256=h,arm=arm,data_index=contract['array_file_sha256'],model=m.state_dict()),tmp)
    tmp.replace(name);result['sha256']=sha(name)
    save_json(D/f'{arm}-result.json',result)
    del m,f;gc.collect();torch.cuda.empty_cache()
    return result

def sealed_test(base,ends):
    m,f=model('252M')
    res={'base':code_eval(f,'held')}
    for arm,r in ends.items():
        p=D/f'{arm}-weights.pt'
        assert sha(p)==r['sha256']
        state=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
        m.load_state_dict(state['model']);del state
        res[arm]=code_eval(f,'held')
    save_json(D/'held-result.json',res)
    return res

def main():
    assert np.array_equal(rows('fresh',37)[:2],rows('replay',37)[:2]) or np.array_equal(rows('fresh',37)[-2:],rows('replay',37)[-2:])
    assert int(torch.cuda.mem_get_info()[0])>=13*2**30
    m,f=model('252M')
    base=dict(prior=summarise_retention(f),dev=code_eval(f,'dev'))
    del m,f;gc.collect();torch.cuda.empty_cache()
    save_json(D/'base.json',base)
    ends={}
    for arm in ('replay','fresh'):
        p=D/f'{arm}-result.json'
        ends[arm]=json.loads(p.read_text()) if p.exists() else run(arm)
        finish(base,ends)
    test=sealed_test(base,ends)
    save_json(D/'progress.json',dict(state='complete',arms=list(ends),held_packages=list(test['base'])))
    print(json.dumps({'arms':ends,'held':test}),flush=True)
if __name__=='__main__':main()

