"""Small single-GPU optimizer ablation on the existing native Cedar 7M checkpoint.
References: Keller Jordan, Muon blog/code; Moonshot AI, Muon is Scalable for LLM Training.
Split-gate is a Cedar-specific experiment, not a claim of a novel general optimizer.
"""
from pathlib import Path
import gc,json,math,statistics,sys,time
import numpy as np
import torch
from torch.nn import functional as F
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'native-252m-sft-dec17'))
from frozen_eval_defs import model,PRE,BIG,DEVICE,forward,prediction,sha
MIX={'wiki':.24,'python':.31,'stories':.25,'cpython':.20}
DATA={n:np.load(PRE/f'data/train-{n}.npy',allow_pickle=False,mmap_mode='r') for n in ('wiki','python','stories')}
DATA['cpython']=np.load(BIG/'cpython-train.npy',allow_pickle=False,mmap_mode='r')
T=160; B=8; STEPS=384; SEEDS=(5308,11872); LR=1.0e-4; WD=.05
def maps(m):
 P=list(m.named_parameters())
 matrices=[(n,p) for n,p in P if p.ndim==2 and n!='core.embed.weight']
 other=[(n,p) for n,p in P if p.ndim!=2 or n=='core.embed.weight']
 assert len(P)==len(matrices)+len(other) and set(id(p) for n,p in matrices).isdisjoint(id(p) for n,p in other)
 assert sum(n.endswith('channel.weight') for n,p in matrices)==6 and any(n=='core.embed.weight' for n,p in other)
 assert all(p.ndim==2 for n,p in matrices)
 return P,matrices,other
@torch.no_grad()
def matrix_shape(g):
 x=g.bfloat16()
 transpose=x.shape[0]>x.shape[1]
 if transpose:x=x.mT
 x=x/(x.float().norm()+1e-7)
 for _ in range(5):
  a=x@x.mT
  x=3.4445*x+(-4.7750*a+2.0315*(a@a))@x
 return x.mT if transpose else x
@torch.no_grad()
def update_parts(momentum,grad,slices):
 momentum.lerp_(grad,.05)
 g=torch.lerp(grad,momentum,.95)
 r=[]
 for v in g.chunk(slices,dim=0):
  r.append(matrix_shape(v).float()*(.2*math.sqrt(max(v.shape))))
 return torch.cat(r,dim=0) if slices>1 else r[0]
@torch.no_grad()
def controls():
 z=torch.zeros(12,6,device=DEVICE)
 for branches in (1,2):
  assert update_parts(z.clone(),z,branches).count_nonzero()==0
 g=torch.randn(12,6,device=DEVICE)
 x=update_parts(z.clone(),g,1)
 y=update_parts(z.clone(),g,2)
 assert x.shape==g.shape==y.shape and torch.isfinite(x).all() and torch.isfinite(y).all()
 assert (x-y).abs().max()>0
 left=torch.randn(6,6,device=DEVICE)
 lo=torch.cat((left,torch.zeros_like(left)))
 hi=torch.cat((left,10*torch.randn_like(left)))
 a=update_parts(z.clone(),lo,2);b=update_parts(z.clone(),hi,2)
 # Mechanism control: gate/magnitude halves have independent orthogonalization.
 assert torch.equal(a[:6],b[:6])
controls()
def make_plan(seed):
 rng=np.random.default_rng(seed)
 ds=list(MIX)
 plan=[]
 for j in range(STEPS):
  n=ds[int(rng.choice(len(ds),p=list(MIX.values())))]
  plan.append((n,rng.integers(0,len(DATA[n])-T-1,B).tolist()))
 return plan
def stats(f):
 return {k:{z:v[z] for z in ('bits','top1','n')} for k,v in prediction(f).items()}
def state_bytes(optimizer):
 return sum(x.numel()*x.element_size() for s in optimizer.state.values() for x in s.values() if isinstance(x,torch.Tensor))
def train(seed,arm):
 m,f=model('7M');m.train()
 all_p,matrices,other=maps(m)
 selected=all_p if arm=='adamw' else other
 opt=torch.optim.AdamW([p for _,p in selected],lr=LR,betas=(.9,.95),weight_decay=WD,fused=True)
 moments={} if arm=='adamw' else {n:torch.zeros_like(p) for n,p in matrices}
 plan=make_plan(seed)
 mem_start=torch.cuda.memory_allocated()
 torch.cuda.reset_peak_memory_stats()
 losses=[]; torch.cuda.synchronize();tic=time.monotonic()
 for i,(name,idx) in enumerate(plan,1):
  lr=LR*min(1,i/24)*(.2+.8*.5*(1+math.cos(math.pi*i/STEPS)))
  samples=np.asarray([DATA[name][k:k+T+1] for k in idx],dtype=np.int64)
  t=torch.as_tensor(samples,device=DEVICE)
  m.zero_grad(set_to_none=True)
  out=forward(f,t[:,:-1]).float()
  loss=F.cross_entropy(out.transpose(1,2),t[:,1:])
  loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0,error_if_nonfinite=True)
  for pg in opt.param_groups:pg['lr']=lr
  opt.step()
  if arm!='adamw':
   with torch.no_grad():
    for n,p in matrices:
     if p.grad is None:continue
     parts=2 if arm=='split_muon' and n.endswith('channel.weight') else 1
     d=update_parts(moments[n],p.grad,parts)
     p.mul_(1-lr*WD)
     p.add_(d,alpha=-lr)
  if i%96==0:losses.append(float(loss.detach()))
 torch.cuda.synchronize();seconds=time.monotonic()-tic
 opt_bytes=state_bytes(opt)+sum(x.numel()*x.element_size() for x in moments.values())
 mem_peak=torch.cuda.max_memory_allocated()
 m.eval()
 v=stats(f)
 assert all(math.isfinite(x['bits']) for x in v.values())
 info=dict(seed=seed,arm=arm,seconds=seconds,sampled_positions=STEPS*B*T,loss_snapshots=losses,
  state_bytes=opt_bytes,peak_allocated_bytes=mem_peak,allocation_before_run=mem_start,prediction=v,
  plan_sha=__import__('hashlib').sha256(json.dumps(plan).encode()).hexdigest(),
  heldout_equal_domain_mean_bits=statistics.mean(x['bits'] for x in v.values()))
 del m,f,opt,moments,all_p,matrices,other,selected; gc.collect();torch.cuda.empty_cache()
 return info
orig,f_orig=model('7M'); base=stats(f_orig); del orig,f_orig;gc.collect()
res=dict(design=dict(steps=STEPS,batch=B,length=T,seeds=SEEDS,lr=LR,weight_decay=WD,
 matched='same starting checkpoint, token batches, LR schedule, clipping, BF16 forward and GPU',
 caveat='local application of Muon-style matrix scaling, no per-optimizer LR sweep, 2 seeds, brief continuation of 7.19M; no claim for 252M or from-scratch regime',
 split='for each fused 2D value/gate weight, orthogonalize row halves independently; other hidden matrices normal Muon; embeddings, norm, depthwise parameters AdamW'),
 parent=base,runs=[])
for j,seed in enumerate(SEEDS):
 for arm in (('adamw','muon','split_muon') if j==0 else ('split_muon','muon','adamw')):
  r=train(seed,arm);res['runs'].append(r)
  with (OUT/'progress.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
  print(arm,seed,round(r['seconds'],3),round(r['state_bytes']/2**20,3),round(r['heldout_equal_domain_mean_bits'],5),flush=True)
 for t in range(3):
  assert all(x['plan_sha']==res['runs'][-1]['plan_sha'] for x in res['runs'][-3:])
(OUT/'done.json').write_text(json.dumps(res,indent=2)+'\n')
