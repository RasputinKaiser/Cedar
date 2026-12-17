"""One resumable CUDA continuation, native Cedar plus zero-init causal attention."""
from pathlib import Path
from dataclasses import dataclass
from array import array
import json,hashlib,time,math,os,sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model import CedarLM

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'long-run'
OUT.mkdir(exist_ok=True)
CFG=json.loads((ROOT/'plan.json').read_text())['model']
CFG_W={**CFG,'width':CFG['width']*2}
CHECK=ROOT/'wide-1024.pt'
assert torch.cuda.is_available()
DEV='cuda'
torch.set_num_threads(4)
torch.manual_seed(172627)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
B=16
C=192
MAX=16384
SAMPLE_SEED=1726251
DATA={'wiki':(4,ROOT/'data/train-wiki.npy',ROOT/'data/test-wiki.npy'),
      'python':(8,ROOT/'data/train-python.npy',ROOT/'data/test-python.npy'),
      'stories':(4,ROOT/'data/train-stories.npy',ROOT/'data/test-stories.npy')}
USE_BF=torch.cuda.is_bf16_supported()
AMP=torch.bfloat16 if USE_BF else torch.float32
SRC_SHA=hashlib.sha256(CHECK.read_bytes()).hexdigest()
TOK_SHA=hashlib.sha256((ROOT/'tokenizer.json').read_bytes()).hexdigest()
def log(item):
 print(json.dumps(item),flush=True)
 with (OUT/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(item)+chr(10))

class Extended(nn.Module):
 def __init__(self):
  super().__init__()
  self.core=CedarLM(CFG_W)
  width=CFG_W['width']
  self.pre=nn.LayerNorm(width)
  self.qkv=nn.Linear(width,3*192,bias=False)
  self.output=nn.Linear(192,width,bias=False)
  nn.init.zeros_(self.output.weight)
  self.register_buffer('omega',1/(10000**(torch.arange(0,48,2,dtype=torch.float32)/48)),persistent=False)
 def rope(self,x):
  ang=torch.arange(x.size(-2),device=x.device,dtype=torch.float32)[:,None]*self.omega
  c=ang.cos().to(x.dtype);s=ang.sin().to(x.dtype)
  a,b=x[...,::2],x[...,1::2]
  return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)
 def encode(self,x,attention=True):
  h=self.core.embed(x)
  for l in self.core.blocks:h=l(h)
  if attention:
   z=self.qkv(self.pre(h)).view(x.size(0),x.size(1),3,4,48).permute(2,0,3,1,4)
   q,k,v=z.unbind(0)
   delta=F.scaled_dot_product_attention(self.rope(q),self.rope(k),v,is_causal=True)
   h=h+self.output(delta.transpose(1,2).contiguous().view(x.size(0),x.size(1),192))
  return self.core.final(h)
 def logits(self,x,attention=True):
  return F.linear(self.encode(x,attention),self.core.embed.weight)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def stock(ckpt):
 x=torch.load(ckpt,weights_only=True,map_location='cpu');m=CedarLM(x['settings']);m.load_state_dict(x['model']);return m.eval().to(DEV)
def verify_bundle():
 for line in (ROOT/'checksums.txt').read_text().splitlines():
  expected,name=line.split(maxsplit=1)
  p=ROOT/name
  assert sha(p)==expected,(name,'source checksum changed')
 return {k:{'train':sha(a),'heldout':sha(b)} for k,(_,a,b) in DATA.items()}
manifest={'architecture':'native wide conv + 4x48 causal attention with rotary position', 'params':None,
 'source_sha256':SRC_SHA,'tokenizer_sha256':TOK_SHA,'context':C,'batch':B,'steps':MAX,
 'sample_seed':SAMPLE_SEED,'precision':str(AMP),'sources':verify_bundle()}
@torch.no_grad()
def verify_init(a,b):
 v=torch.Generator(device=DEV).manual_seed(72217);t=torch.randint(20,4000,(6,256),device=DEV,generator=v)
 x=a(t);y=b.logits(t)
 d=float((x-y).abs().max().cpu()); same=int((x.argmax(-1)==y.argmax(-1)).sum().cpu())
 assert d<=1e-6 and same==x.numel()//x.size(-1),(d,same)
 return dict(max_delta=d,positions=same)
@torch.no_grad()
def evaluate(model,seed=218781,attention=True):
 model.eval()
 res={}
 for index,(domain,(_,_,f)) in enumerate(DATA.items()):
  a=np.load(f,mmap_mode='r');rng=np.random.default_rng(seed+index)
  ix=rng.integers(0,len(a)-C-1,256)
  ls=[];start=0;right=0;n=0
  for sub in range(0,len(ix),B):
   z=torch.tensor(np.array([np.asarray(a[j:j+C+1],dtype=np.int64) for j in ix[sub:sub+B]]),device=DEV)
   # Keep evaluation FP32 and measure interior tokens at fixed positions across all runs.
   y=z[:,49::4];out=F.linear(model.encode(z[:,:C],attention)[:,48::4],model.core.embed.weight).float()
   ls.extend(F.cross_entropy(out.flatten(0,1),y.flatten(),reduction='none').tolist())
   right+=int((out.argmax(-1)==y).sum());n+=y.numel()
  res[domain]={'bpt':round(float(np.mean(ls))/math.log(2),6),'top1':round(right/n,6),'n':n}
 return res
def save(model,opt,step,seconds,rngs):
 payload={'model':model.state_dict(),'optim':opt.state_dict(),'manifest':manifest,'steps':step,'seconds':seconds,'rngs':[r.bit_generator.state for r in rngs],'cuda_rng':torch.cuda.get_rng_state()}
 path=OUT/f'checkpoint-{step:05}.pt';tmp=OUT/f'.checkpoint-{step:05}.tmp'
 torch.save(payload,tmp);os.replace(tmp,path)
 digest=sha(path)
 (OUT/f'checkpoint-{step:05}.sha256').write_text(digest+chr(10))
 return str(path.name),digest
def train():
 bootstrap=torch.load(CHECK,weights_only=True,map_location='cpu')
 model=Extended();model.core.load_state_dict(bootstrap['model']);model.to(DEV)
 manifest['params']=sum(p.numel() for p in model.parameters())
 opt=torch.optim.AdamW(model.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=.01,fused=True)
 rngs=[np.random.default_rng(SAMPLE_SEED+i) for i in range(3)]
 samples=[(count,np.load(f,mmap_mode='r')) for count,f,_ in DATA.values()]
 existing=sorted(OUT.glob('checkpoint-*.pt'))
 offset=0; spent=0.
 if existing:
  target=existing[-1]
  assert sha(target)==target.with_suffix('.sha256').read_text().strip()
  prev=torch.load(target,weights_only=True,map_location='cpu')
  assert prev['manifest']==manifest
  model.load_state_dict(prev['model']);opt.load_state_dict(prev['optim'])
  for r,s in zip(rngs,prev['rngs']):r.bit_generator.state=s
  torch.cuda.set_rng_state(prev['cuda_rng'])
  offset=prev['steps'];spent=prev['seconds']
  log(dict(event='resumed',steps=offset,checkpoint=target.name))
 else:
  v=stock(CHECK);model.eval();initial=verify_init(v,model);del v
  (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
  log(dict(event='start',**manifest,identity=initial,gpu=torch.cuda.get_device_name(0)))
  log(dict(event='validation',step=0,data=evaluate(model),ranking_only=True))
 model.train();torch.cuda.synchronize()
 start=time.monotonic()
 for z in range(offset,MAX):
  rows=[]
  for rng,(count,a) in zip(rngs,samples):
   ix=rng.integers(0,len(a)-C-1,count)
   rows.extend(np.asarray(a[i:i+C+1],dtype=np.int64) for i in ix)
  x=torch.tensor(np.array(rows),dtype=torch.long,device=DEV)
  frac=z/MAX
  rate=(2e-5+1.45e-4*.5*(1+math.cos(math.pi*frac)))*min(1,(z+1)/400)
  for p in opt.param_groups:p['lr']=rate
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=AMP,enabled=USE_BF):
   q=model.logits(x[:,:C])
  loss=F.cross_entropy(q.float().flatten(0,1),x[:,1:].flatten())
  loss.backward()
  norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
  opt.step()
  step=z+1
  if step%512==0:
   torch.cuda.synchronize();secs=spent+time.monotonic()-start
   log(dict(event='train',step=step,token_positions=step*B*C,training_seconds=round(secs,3),loss=round(float(loss.detach()),5),lr=rate))
  if step in (2048,4096,8192,12288,16384):
   torch.cuda.synchronize();secs=spent+time.monotonic()-start
   cs=time.monotonic();path,digest=save(model,opt,step,secs,rngs)
   log(dict(event='checkpoint',step=step,token_positions=step*B*C,training_seconds=round(secs,3),path=path,sha256=digest))
   log(dict(event='validation',step=step,data=evaluate(model),ranking_only=True))
   if step==MAX:
    # Independent held-out probe sample within the original frozen test sets, once at the final checkpoint.
    log(dict(event='final_separate_windows',step=step,with_attention=evaluate(model,seed=867112),attention_off=evaluate(model,seed=867112,attention=False)))
   model.train();start+=time.monotonic()-cs
 (OUT/'done.json').write_text(json.dumps({'step':MAX,'status':'completed'}))
if __name__=='__main__':train()
