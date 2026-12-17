"""Same-base 252M optimizer continuation; no promotion or model writes."""
from pathlib import Path
import collections,gc,hashlib,json,math,statistics,sys,time
import numpy as np
import torch
from torch.nn import functional as F
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'native-252m-sft-dec17'))
from frozen_eval_defs import PRE,BIG,DEVICE,forward,prediction,model
torch.set_num_threads(4)
T=256; B=4; STEPS=160; seeds=(30247,61711); LR=.000065; WD=.07
CUTOFF=4
mix={'wiki':.24,'python':.31,'stories':.25,'cpython':.20}
data={n:np.load(PRE/f'data/train-{n}.npy',allow_pickle=False,mmap_mode='r') for n in ('wiki','python','stories')}
data['cpython']=np.load(BIG/'cpython-train.npy',allow_pickle=False,mmap_mode='r')
@torch.no_grad()
def polar(z,iters):
 x=z.bfloat16()
 if x.shape[-2]>x.shape[-1]:x=x.mT;flip=True
 else:flip=False
 # Pre-normalization of each matrix retains serial scalar BF16 arithmetic.
 x=torch.stack([a/(a.float().norm()+1e-7) for a in x])
 for _ in range(iters):
  a=x@x.mT
  x=3.4445*x+(-4.7750*a+2.0315*(a@a))@x
 return x.mT if flip else x
@torch.no_grad()
def matrix_step(selected,momentum,layout,lr,iters):
 grad=[p.grad for p in selected];assert all(g is not None for g in grad)
 torch._foreach_lerp_(momentum,grad,.05)
 g=torch._foreach_lerp(grad,momentum,.95)
 del grad
 # Avoid retaining batched temporary updates across all layers simultaneously.
 for shape,index in layout.items():
  for start in range(0,len(index),CUTOFF):
   part=index[start:start+CUTOFF]
   z=polar(torch.stack([g[i] for i in part]),iters).float()
   z*=.2*math.sqrt(max(shape))
   pp=[selected[k] for k in part]
   torch._foreach_mul_(pp,1-lr*WD)
   torch._foreach_add_(pp,list(z.unbind(0)),alpha=-lr)
def state_bytes(opt):
 return sum(x.numel()*x.element_size() for s in opt.state.values() for x in s.values() if torch.is_tensor(x))
def metrics(f):
 return {n:{k:s[k] for k in ('bits','top1','n')} for n,s in prediction(f).items()}
def run(arm,seed,budget=None,nominal=STEPS):
 m,f=model('252M')
 # Untimed warmup identical across arms, no parameter update.
 with torch.inference_mode(): _=forward(f,torch.zeros((B,T),device=DEVICE,dtype=torch.long))
 del _
 m.train()
 by=list(m.named_parameters())
 selected=[p for n,p in by if p.ndim==2 and n!='embed.weight'] if arm.startswith('muon') else []
 ids={id(x) for x in selected}
 adam=[p for n,p in by if id(p) not in ids]
 assert len(adam)+len(ids)==len(by) and any(n=='embed.weight' and id(p) not in ids for n,p in by)
 assert (len(selected)==46) if arm.startswith('muon') else not selected
 # Move state allocation into the actual measured peak; moment setup analogous to Adam's first step.
 moment=None
 shapes=collections.defaultdict(list)
 for j,p in enumerate(selected):shapes[tuple(p.shape)].append(j)
 opt=torch.optim.AdamW(adam,lr=LR,betas=(.9,.95),weight_decay=WD,fused=True)
 r=np.random.default_rng(seed); ds=list(mix);counts=collections.Counter();schedule=[]
 torch.manual_seed(seed)
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
 i=0
 while True:
  i+=1
  lr=LR*min(1,i/16)*(.25+.75*.5*(1+math.cos(math.pi*min(i,nominal)/nominal)))
  n=ds[int(r.choice(len(ds),p=list(mix.values())))]; offsets=r.integers(0,len(data[n])-T-1,B).tolist()
  counts[n]+=B*T;schedule.append((n,offsets))
  z=torch.as_tensor(np.asarray([data[n][j:j+T+1] for j in offsets],dtype=np.int64),device=DEVICE)
  m.zero_grad(set_to_none=True)
  logits=forward(f,z[:,:-1]).float(); loss=F.cross_entropy(logits.transpose(1,2),z[:,1:])
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
  for pg in opt.param_groups:pg['lr']=lr
  opt.step()
  if selected:
   if moment is None:moment=[torch.zeros_like(p) for p in selected]
   matrix_step(selected,moment,shapes,lr,int(arm[-1]))
  if i%16==0 or (budget is None and i>=STEPS):
   torch.cuda.synchronize();secs=time.monotonic()-start
   if (budget is None and i>=STEPS) or (budget is not None and secs>=budget): break
   if i%80==0: print('progress',arm,seed,i,round(secs,2),flush=True)
 peak=torch.cuda.max_memory_allocated();statemem=state_bytes(opt)+sum(p.numel()*p.element_size() for p in (moment or []))
 m.eval()
 ret=metrics(f)
 result=dict(arm=arm,seed=seed,steps=i,seconds=secs,schedule_length=nominal,positions=i*T*B,
             domain_positions=counts,loss=float(loss.detach()),optimizer_state_bytes=statemem,training_peak_bytes=peak,
             macro_bits=statistics.mean(x['bits'] for x in ret.values()),domains=ret,
             schedule_sha=hashlib.sha256(json.dumps(schedule).encode()).hexdigest(),
             first160_sha=hashlib.sha256(json.dumps(schedule[:160]).encode()).hexdigest())
 del m,f,by,selected,adam,opt,moment,loss,logits;gc.collect();torch.cuda.empty_cache()
 print('RESULT',json.dumps(result),flush=True)
 return result
@torch.no_grad()
def controls():
 z=torch.zeros((2,48,92),device=DEVICE)
 assert all(polar(z,i).count_nonzero()==0 for i in (2,5))
 gen=torch.Generator(device=DEVICE).manual_seed(2276)
 z=torch.randn((4,48,92),generator=gen,device=DEVICE)
 for i in (2,5):
  a=polar(z,i);b=torch.cat([polar(q.unsqueeze(0),i) for q in z])
  assert a.shape==z.shape and torch.isfinite(a).all()
  assert torch.allclose(a,b,atol=.025,rtol=.06)
controls()
LR=1e-5
results=[]
for arm in ("adamw","muon2"):
 r=run(arm,30247)
 results.append(r)
(OUT/"low-lr.json").write_text(json.dumps({"peak_lr":LR,"results":results},indent=2)+"\n")