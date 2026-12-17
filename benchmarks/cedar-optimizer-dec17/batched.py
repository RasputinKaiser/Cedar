"""Same update algebra as serial pilot; batch same-shaped matrix blocks."""
import collections, gc,json,math,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from opt_defs import (DEVICE, PRE, BIG, B,T,STEPS,LR,WD,DATA,model,forward,maps,update_parts,make_plan,stats,state_bytes)
OUT=Path(__file__).resolve().parent

@torch.no_grad()
def shaped_batch(g):
 x=g.bfloat16()
 flipped=x.size(-2)>x.size(-1)
 if flipped:x=x.mT
 x=torch.stack([v/(v.float().norm()+1e-7) for v in x])
 for _ in range(5):
  a=x@x.mT
  x=3.4445*x+(-4.7750*a+2.0315*(a@a))@x
 return x.mT if flipped else x

def build_layout(matrices,split):
 keys=collections.defaultdict(list)
 by=[]
 for i,(n,p) in enumerate(matrices):
  pieces=2 if split and n.endswith('channel.weight') else 1
  by.append(pieces)
  h=p.shape[0]//pieces
  for j in range(pieces):keys[(h,p.shape[1])].append((i,j,pieces))
 return dict(keys),by

@torch.no_grad()
def post(momenta,gradient,layout):
 group,sizes=layout
 torch._foreach_lerp_(momenta,gradient,.05)
 mixed=torch._foreach_lerp(gradient,momenta,.95)
 pieces=[[None]*j for j in sizes]
 for shape,items in group.items():
  inp=torch.stack([mixed[i].chunk(total,dim=0)[j] if total>1 else mixed[i] for i,j,total in items])
  outputs=shaped_batch(inp).float()*(.2*math.sqrt(max(shape)))
  for (i,j,total),o in zip(items,outputs.unbind(0)):pieces[i][j]=o
 return [p[0] if len(p)==1 else torch.cat(p,dim=0) for p in pieces]
def checks():
 r=torch.Generator(device=DEVICE).manual_seed(84217)
 pieces=[('a.channel.weight',torch.zeros((128,64),device=DEVICE)),('b.channel.weight',torch.zeros((128,64),device=DEVICE)),
         ('c.out.weight',torch.zeros((64,48),device=DEVICE)),('d.out.weight',torch.zeros((48,64),device=DEVICE))]
 g=[torch.randn(p.shape,device=DEVICE,generator=r) for _,p in pieces]
 ret={}
 for split in (False,True):
  dec=build_layout(pieces,split)
  mom=[torch.zeros_like(p) for n,p in pieces]
  other=[x.clone() for x in mom]
  a=[update_parts(i,j,k) for i,j,k in zip(mom,g,dec[1])]
  b=post(other,g,dec)
  assert all(torch.equal(x,y) for x,y in zip(mom,other))
  assert all(torch.isfinite(x).all() and x.shape==y.shape for x,y in zip(b,g))
  diffs=[float((x-y).abs().max()) for x,y in zip(a,b)]
  rms=[float((x-y).square().mean().sqrt()/(x.square().mean().sqrt()+1e-7)) for x,y in zip(a,b)]
  assert max(rms)<.025,(diffs,rms)
  ret[str(split)]=dict(max_absolute=max(diffs),max_relative_rms=max(rms))
 return ret
fit=[]
check=checks()
for split in (False,True):
 m,f=model('7M');m.train()
 allp,mat,other=maps(m)
 params=[p for _,p in mat]; mom=[torch.zeros_like(p) for p in params]
 layout=build_layout(mat,split)
 opt=torch.optim.AdamW([p for _,p in other],lr=LR,betas=(.9,.95),weight_decay=WD,fused=True)
 plan=make_plan(5308)
 torch.cuda.synchronize();t0=time.monotonic()
 torch.cuda.reset_peak_memory_stats()
 for i,(n,idx) in enumerate(plan,1):
  lr=LR*min(1,i/24)*(.2+.8*.5*(1+math.cos(math.pi*i/STEPS)))
  t=torch.as_tensor(np.asarray([DATA[n][k:k+T+1] for k in idx],dtype=np.int64),device=DEVICE)
  m.zero_grad(set_to_none=True)
  z=forward(f,t[:,:-1]).float();cost=F.cross_entropy(z.transpose(1,2),t[:,1:]);cost.backward()
  torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
  for pg in opt.param_groups:pg['lr']=lr
  opt.step()
  with torch.no_grad():
   d=post(mom,[p.grad for p in params],layout)
   torch._foreach_mul_(params,1-lr*WD)
   torch._foreach_add_(params,d,alpha=-lr)
 torch.cuda.synchronize(); secs=time.monotonic()-t0
 peak=torch.cuda.max_memory_allocated()
 m.eval();v=stats(f)
 row=dict(split=split,seconds=secs,peak_bytes=peak,mean_bits=sum(x['bits'] for x in v.values())/len(v),stats=v,
   state_bytes=state_bytes(opt)+sum(x.numel()*x.element_size() for x in mom))
 print(json.dumps(row),flush=True);fit.append(row)
 del m,f,opt,params,mom,allp,mat,other,d;gc.collect();torch.cuda.empty_cache()
(OUT/'batched-results.json').write_text(json.dumps(dict(numerical_control=check,actual_fits=fit),indent=2)+'\n')
