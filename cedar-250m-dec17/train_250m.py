"""Scratch 251.8M Cedar hybrid. Private usable training run with resumable CUDA state."""
import hashlib,json,math,os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
PRE=ROOT.parent/'native-width-dec17'
OUT=ROOT/'run'
OUT.mkdir(exist_ok=True)
W=1024;E=4;VOCAB=4096;LAYERS=18;ATTN={2,5,8,12,17}
T=512;B=2;ACC=4;TARGET=8192;SEED=12290313
DEV='cuda'
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
torch.set_num_threads(4)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
def log(obj):
 s=json.dumps(obj)
 print(s,flush=True)
 with (OUT/'events.jsonl').open('a',encoding='utf8') as f:f.write(s+chr(10))
class Attention(nn.Module):
 def __init__(self):
  super().__init__();self.norm=nn.LayerNorm(W)
  self.qkv=nn.Linear(W,3*W,bias=False);self.out=nn.Linear(W,W,bias=False)
  self.register_buffer('freq',1/10000**(torch.arange(0,64,2,dtype=torch.float32)/64),persistent=False)
 def apply_rope(self,x,c,s):
  u,v=x[...,::2],x[...,1::2]
  return torch.stack((u*c-v*s,u*s+v*c),dim=-1).flatten(-2)
 def forward(self,x):
  b,t,_=x.shape
  y=self.qkv(self.norm(x)).view(b,t,3,16,64).permute(2,0,3,1,4)
  q,k,v=y.unbind(0)
  angle=torch.arange(t,device=x.device,dtype=torch.float32)[:,None]*self.freq
  c=angle.cos().to(q.dtype);s=angle.sin().to(q.dtype)
  out=F.scaled_dot_product_attention(self.apply_rope(q,c,s),self.apply_rope(k,c,s),v,is_causal=True)
  return x+self.out(out.transpose(1,2).contiguous().view(b,t,W))
class Block(nn.Module):
 def __init__(self,i):
  super().__init__();d=2**(i%6)
  self.l=nn.LayerNorm(W)
  self.depth=nn.Conv1d(W,W,3,groups=W,dilation=d)
  self.left=2*d
  self.u=nn.Linear(W,2*E*W,bias=False)
  self.d=nn.Linear(E*W,W,bias=False)
  self.attn=Attention() if i in ATTN else None
 def forward(self,x):
  z=self.depth(F.pad(self.l(x).transpose(1,2),(self.left,0))).transpose(1,2)
  a,b=self.u(z).chunk(2,dim=-1)
  x=x+self.d(a*F.silu(b))
  return self.attn(x) if self.attn is not None else x
class Cedar250(nn.Module):
 def __init__(self):
  super().__init__();self.embed=nn.Embedding(VOCAB,W)
  self.blocks=nn.ModuleList([Block(i) for i in range(LAYERS)])
  self.final=nn.LayerNorm(W)
  self.apply(self.init)
  for block in self.blocks:
   nn.init.normal_(block.d.weight,0,.02/math.sqrt(2*LAYERS))
   if block.attn is not None:nn.init.normal_(block.attn.out.weight,0,.02/math.sqrt(2*(LAYERS+len(ATTN))))
 @staticmethod
 def init(m):
  if isinstance(m,(nn.Linear,nn.Embedding)):nn.init.normal_(m.weight,0,.02)
 def forward(self,x):
  q=self.embed(x)
  for m in self.blocks:q=m(q)
  return F.linear(self.final(q),self.embed.weight)
SOURCES={
 'wiki':(1,PRE/'data/train-wiki.npy',PRE/'data/test-wiki.npy'),
 'python':(1,PRE/'data/train-python.npy',PRE/'data/test-python.npy'),
 'stories':(1,PRE/'data/train-stories.npy',PRE/'data/test-stories.npy'),
 'cpython':(1,ROOT/'cpython-train.npy',ROOT/'cpython-held.npy'),
}
@torch.no_grad()
def eval_short(m,arrays,seed):
 m.eval();ret={}
 for j,(name,x) in enumerate(arrays.items()):
  rng=np.random.default_rng(seed+j);idx=rng.integers(0,len(x)-T-1,16)
  losses=[];correct=0;count=0
  for k in range(0,len(idx),B):
   arr=torch.tensor(np.array([np.asarray(x[i:i+T+1],dtype=np.int64) for i in idx[k:k+B]]),device=DEV)
   with torch.autocast(DEV,dtype=torch.bfloat16):
    logits=m(arr[:,:T])[:,255::8].float()
   y=arr[:,256::8];losses.extend(F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='none').tolist())
   correct+=int((logits.argmax(-1)==y).sum());count+=y.numel()
  ret[name]={'bpt':round(float(np.mean(losses))/math.log(2),5),'top1':round(correct/count,5),'n':count}
 m.train();return ret
def save(m,opt,manifest,step,elapsed,rng):
 f=OUT/'latest.pt'; temp=OUT/'latest.partial.pt'
 payload={'model':m.state_dict(),'optim':opt.state_dict(),'manifest':manifest,'step':step,'seconds':elapsed,'rng':rng.bit_generator.state,'torch_cuda':torch.cuda.get_rng_state()}
 torch.save(payload,temp);os.replace(temp,f)
 # Marker assembled after atomic replace. Any interrupted write is rejected rather than treated as good.
 (OUT/'latest.sha256').write_text(sha(f)+chr(10),encoding='ascii')
 log(dict(event='saved',step=step,positions=step*B*T*ACC,checkpoint=f.name,file_bytes=f.stat().st_size))
def main():
 ds={n:{'train':sha(a),'held':sha(b)} for n,(_,a,b) in SOURCES.items()}
 train={n:np.load(a,mmap_mode='r') for n,(_,a,b) in SOURCES.items()}
 held={n:np.load(b,mmap_mode='r') for n,(_,a,b) in SOURCES.items()}
 m=Cedar250().to(DEV)
 opt=torch.optim.AdamW(m.parameters(),lr=2e-4,betas=(.9,.95),weight_decay=.10,fused=True)
 n=sum(v.numel() for v in m.parameters())
 assert 245_000_000<n<255_000_000,n
 manifest=dict(parameters=n,init='random_from_scratch',seed=SEED,tokenizer_sha256=sha(PRE/'tokenizer.json'),
  data_sha256=ds,data_positions={n:len(x) for n,x in train.items()},context=T,micro_batch=B,accumulate=ACC,budget_steps=TARGET,budget_positions=TARGET*B*T*ACC,
  architecture='18-layer gated causal convolution (width 1024) + five rotary attention blocks at 16x64',objective='causal next-token',mode='BF16 CUDA; FP32 parameters and optimizer')
 rng=np.random.default_rng(SEED+71); start_step=0; elapsed=0.
 if (OUT/'latest.pt').exists():
  p=OUT/'latest.pt';assert sha(p)==(OUT/'latest.sha256').read_text().strip()
  x=torch.load(p,weights_only=True,map_location='cpu');assert x['manifest']==manifest
  m.load_state_dict(x['model']);opt.load_state_dict(x['optim']);rng.bit_generator.state=x['rng'];torch.cuda.set_rng_state(x['torch_cuda'])
  start_step=x['step'];elapsed=x['seconds'];del x
  log(dict(event='resume',step=start_step))
 else:
  (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
  log(dict(event='start',gpu=torch.cuda.get_device_name(0),**manifest))
  log(dict(event='validation',step=0,results=eval_short(m,held,92283)))
 m.train();torch.cuda.synchronize();clock=time.monotonic()
 domains=list(train)
 for step in range(start_step,TARGET):
  s=step+1
  if (OUT/'stop.flag').exists():
   torch.cuda.synchronize();sec=elapsed+time.monotonic()-clock
   save(m,opt,manifest,step,sec,rng)
   log(dict(event='stopped',step=step,train_seconds=sec))
   return
  opt.zero_grad(set_to_none=True)
  peak=2.8e-4
  mix=(.24,.31,.25,.20)
  lr=(1e-5+(peak-1e-5)*.5*(1+math.cos(math.pi*step/TARGET)))*min(1,s/200)
  for pg in opt.param_groups:pg['lr']=lr
  partial=[]
  for _ in range(ACC):
   a=train[domains[int(rng.choice(4,p=mix))]]
   ix=rng.integers(0,len(a)-T-1,B)
   z=torch.tensor(np.array([np.asarray(a[i:i+T+1],dtype=np.int64) for i in ix]),device=DEV)
   with torch.autocast(DEV,dtype=torch.bfloat16):out=m(z[:,:T])
   loss=F.cross_entropy(out.float().flatten(0,1),z[:,1:].flatten())/ACC
   loss.backward();partial.append(loss.detach())
  grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.0,error_if_nonfinite=True)
  opt.step()
  if s in (1,8,32,64,128) or s%128==0:
   torch.cuda.synchronize();sec=elapsed+time.monotonic()-clock
   log(dict(event='train',step=s,positions=s*B*T*ACC,train_seconds=round(sec,3),loss=round(float(torch.stack(partial).sum()),5),
     peak_allocated_gib=round(torch.cuda.max_memory_allocated()/2**30,3),peak_reserved_gib=round(torch.cuda.max_memory_reserved()/2**30,3),lr=lr))
  if s in (256,512,1024) or s%1024==0 or s==TARGET:
   torch.cuda.synchronize();sec=elapsed+time.monotonic()-clock; paused=time.monotonic()
   save(m,opt,manifest,s,sec,rng)
   log(dict(event='validation',step=s,results=eval_short(m,held,92283)))
   if s==TARGET:log(dict(event='final_holdout_windows',step=s,results=eval_short(m,held,887622)))
   clock+=time.monotonic()-paused
 (OUT/'done.json').write_text(json.dumps({'status':'completed','steps':TARGET}),encoding='ascii')
if __name__=='__main__':main()
