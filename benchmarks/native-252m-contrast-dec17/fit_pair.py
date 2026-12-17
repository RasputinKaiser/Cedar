"""Matched positive-only vs contrastive update with prompt-order counterfactuals."""
import gc, hashlib, itertools, json, math, re, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
OUT=Path(__file__).resolve().parent; LAB=OUT.parent
sys.path.insert(0,str(LAB/'native-252m-sft-dec17'))
from frozen_eval_defs import PRE, BIG, enc, decode, model, forward, prediction, generate, judge, scenarios, sha, DEVICE
from train_code import clip_output
P=LAB/'native-252m-order-dec17/composed.pt'
DIGEST='732e26aa4d8b9b94f274339db11d3b49612405547ebe7292c13f005ab3ab89aa'
assert sha(P)==DIGEST
L=160; B=4; STEPS=320; SEED=1897707
TRAIN=[('add','floor'),('add','cap'),('add','abs'),('mul','floor'),('mul','cap'),('floor','neg'),('cap','abs'),('cap','neg')]
FRESH=[('add','neg'),('mul','abs'),('floor','cap'),('floor','abs'),('abs','neg')]
assert not {frozenset(x) for x in TRAIN}&{frozenset(x) for x in FRESH}
variables='amount count level boxes reading height rate width records span margin temperature balance request shipments estimate volume figure stock meters credits tickets'.split()
def exp(k,x,n):
 return {'add':f'{x} + ({n})','mul':f'{x} * ({n})','floor':f'max({x}, {n})','cap':f'min({x}, {n})','abs':f'abs({x})','neg':f'-{x}','identity':x}[k]
def apply(k,x,n):
 if k=='add':return x+n
 if k=='mul':return n*x
 if k=='floor':return x if x>=n else n
 if k=='cap':return x if x<=n else n
 if k=='abs':return abs(x)
 if k=='neg':return -x
 return x
def phrase(k,n,t):
 pools={'add':(f'add {n}',f'apply an offset of {n}',f'shift by {n}'),
 'mul':(f'multiply by {n}',f'apply multiplier {n}',f'apply weight {n}'),
 'floor':(f'floor the value at {n}',f'raise any number below {n} to {n}',f'use {n} as the lower bound'),
 'cap':(f'cap the value at {n}',f'lower any number above {n} to {n}',f'use {n} as the upper bound'),
 'abs':('take absolute value','use the magnitude','drop the sign'),
 'neg':('negate the value','flip its sign','take its additive inverse'),
 'identity':('keep it unchanged','leave that number intact','make no further change')}
 return pools[k][t%3]
def build(tag,v,a,n,b,j,style,wording,pool):
 sig=f'def {tag}({v}):'
 one,two=phrase(a,n,wording),phrase(b,j,wording)
 if style==0:msg=f'Implement this helper. First {one}. Then {two}. Return the result.'
 elif style==1:msg=f'Draft rule (superseded): {two}; then {one}. Owner correction: {one}; after that, {two}. Return the corrected result.'
 elif style==2:msg=f'Step sequence for {tag}: {one}; {two}. The first step feeds the second. Return the final value.'
 elif style==3:msg=f'Change the meter helper. The sequence starts by doing this: {one}. Apply this to its output: {two}. The test checks both steps.'
 else:msg=f'The work order that put {two} before {one} was canceled. Use this order on the incoming value: {one} before you {two}. Output the last value.'
 return msg+f'\n{sig}\n'
def body(v,a,i,b,j):return f'    result = {exp(a,v,i)}\n    return {exp(b,"result",j)}\n'
def orig(a,i,b,j):return lambda x:apply(b,apply(a,x,i),j)
def target(a):
 return enc(a+'\n###\n')
def make(group,i,role,seed):
 rng=np.random.default_rng(seed+i)
 a,b=group
 if int(rng.integers(0,2)) and role=='fit':a,b=b,a
 off=k=7 if role=='fit' else 22
 x=int(rng.integers(k,k+9));y=int(rng.integers(k,k+9))
 if a in ('mul','cap') or (a=='add' and i%2):x=-x
 if b in ('mul','cap') or (b=='add' and i%2):y=-y
 v=variables[int(rng.integers(len(variables)))]
 name=f'work_{i:04x}' if role=='fit' else f'fixture_{i+9217}'
 # Freeze the two byte-for-byte answer bodies and both orderings before fitting.
 style=int(rng.integers(0,3)) if role=='fit' else 3+i%2
 w=int(rng.integers(0,2)) if role=='fit' else 2
 take=lambda k,n,z,m:build(name,v,k,n,z,m,style,w,None)
 ax,bx=take(a,x,b,y),take(b,y,a,x)
 ya,yb=body(v,a,x,b,y),body(v,b,y,a,x)
 sig=f'def {name}({v}):'
 ax_o,bx_o=orig(a,x,b,y),orig(b,y,a,x)
 points=[-91,-43,-24,-11,-3,0,1,2,9,13,25,47,88]
 assert any(ax_o(z)!=bx_o(z) for z in points),(a,b,x,y)
 tid=f'{role}-{i}'
 c={'entry_point':name,'task_id':tid}
 tests=[(x,) for x in points]
 for truth,our,their in ((ax_o,ya,yb),(bx_o,yb,ya)):
  scenarios[tid]=(tests,truth)
  assert judge(sig+'\n'+our,c)[0]=='pass' and judge(sig+'\n'+their,c)[0]=='wrong'
 del scenarios[tid]
 return {'id':tid,'name':name,'sig':sig,'a':a,'b':b,'x':x,'y':y,'prompts':[ax,bx],'bodies':[ya,yb],'points':points,'style':style}
fit=[make(TRAIN[i%len(TRAIN)],i,'fit',SEED) for i in range(2560)]
sealed=[make(FRESH[i%len(FRESH)],i,'sealed',SEED+123) for i in range(40)]
(OUT/'sealed.json').write_text(json.dumps(sealed,indent=2)+'\n')
(OUT/'fit-manifest.json').write_text(json.dumps(dict(seed=SEED,steps=STEPS,pilot='one seed, both fit arms same starts, group draws and total forward positions',sequence=L,quadruples_per_step=B,base=DIGEST,train_groups=TRAIN,test_groups=FRESH,groups_fit=len(fit),groups_held=len(sealed)),indent=2)+'\n')
fitseq=[[(enc(p),target(y)) for p in v['prompts'] for y in v['bodies']] for v in fit]
assert max(len(p)+len(a) for s in fitseq for p,a in s)<L
stock={n:np.load(PRE/f'data/train-{n}.npy',allow_pickle=False,mmap_mode='r') for n in ('wiki','python','stories')}
stock['cpython']=np.load(BIG/'cpython-train.npy',allow_pickle=False,mmap_mode='r')
def initialise():
 m,f=model('252M')
 state=torch.load(P,weights_only=True,mmap=True,map_location='cpu')
 m.load_state_dict(state['model']);del state
 return m,f
def scores(f,rs):
 # Normalize each continuation by its own token count; code scaffold identical.
 w=max(len(p)+len(y)-1 for p,y in rs)
 z=forward(f,torch.as_tensor([(p+y[:-1]+[0]*w)[:w] for p,y in rs],device=DEVICE)).float()
 rows=[]
 for i,(p,y) in enumerate(rs):
  s=F.log_softmax(z[i,len(p)-1:len(p)-1+len(y)],dim=-1)
  rows.append(float(s.gather(-1,torch.as_tensor(y,device=DEVICE)[:,None]).mean()))
 return rows
@torch.inference_mode()
def measure(label,m,f):
 result=[]
 for start in range(0,len(sealed),8):
  bs=sealed[start:start+8]
  rr=[(enc(p),target(y)) for d in bs for p in d['prompts'] for y in d['bodies']]
  r=scores(f,rr)
  gens=generate(f,[p for d in bs for p in d['prompts']],44)
  for i,d in enumerate(bs):
   a,b,c,e=r[i*4:i*4+4]
   o=[a>b,e>c]
   actual=[]
   for k,(text,ids) in enumerate(gens[i*2:i*2+2]):
    mode=k
    first,second=((d['a'],d['x']),(d['b'],d['y'])) if k==0 else ((d['b'],d['y']),(d['a'],d['x']))
    scenarios[d['id']]=([(u,) for u in d['points']],orig(*first,*second))
    norm=decode(enc(d['prompts'][k]))
    stitched=decode(enc(d['prompts'][k])+ids)
    body0=stitched[len(norm):] if stitched.startswith(norm) else text
    body0=clip_output(body0)
    out=re.split(r'\n(?=[a-zA-Z_])',body0,maxsplit=1)[0]
    v=judge(d['sig']+'\n'+out,{'task_id':d['id'],'entry_point':d['name']})
    actual.append(dict(output=body0,verdict=v,success=v[0]=='pass'))
   result.append(dict(**d,ranking=o,rank_both=all(o), margins=[a-b,e-c],generation=actual))
 l=len(result)
 stats=dict(groups=l,rank_direct=sum(r['ranking'][0] for r in result),rank_reverse=sum(r['ranking'][1] for r in result),rank_both=sum(r['rank_both'] for r in result),
 gen_direct=sum(r['generation'][0]['success'] for r in result),gen_reverse=sum(r['generation'][1]['success'] for r in result),
 gen_both=sum(all(x['success'] for x in r['generation']) for r in result))
 ret=prediction(f)
 stats['retention']={k:{a:b for a,b in v.items() if a not in ('windows','offsets')} for k,v in ret.items()}
 (OUT/(label+'-raw.json')).write_text(json.dumps(result,indent=2)+'\n')
 print(label+' EVAL '+json.dumps(stats),flush=True);return stats
def train(arm):
 m,f=initialise(); m.train()
 rng=np.random.default_rng(SEED+17);torch.manual_seed(SEED)
 opt=torch.optim.AdamW(m.parameters(),lr=4e-5,betas=(.9,.95),weight_decay=.05,fused=True)
 t=time.monotonic();n=0;seen=set();trace=[]
 for step in range(1,STEPS+1):
  X=[];Y=[]
  replay=step%6==0
  if replay:
   a=stock[list(stock)[(step//6)%4]]
   for i in rng.integers(0,len(a)-L-1,(B*4,)):
    z=np.asarray(a[i:i+L+1],dtype=np.int64).tolist()
    X.append(z[:-1]);Y.append(z[1:])
  else:
   for i in rng.integers(0,len(fitseq),B):
    i=int(i);seen.add(i)
    for p,y in fitseq[i]:
     pad=L+1-len(p)-len(y)
     X.append((p+y+[0]*pad)[:-1]);Y.append(([-100]*len(p)+y+[-100]*pad)[1:])
  x=torch.as_tensor(X,device=DEVICE);y=torch.as_tensor(Y,device=DEVICE)
  rate=(2e-5+.5*3e-5*(1+math.cos(math.pi*step/STEPS)))*min(1,step/12)
  for pg in opt.param_groups:pg['lr']=rate
  opt.zero_grad(set_to_none=True);z=forward(f,x).float()
  err=F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='none')
  masks=y.ne(-100)
  s=-(err.sum(1)/masks.sum(1))
  if replay: loss=-s.mean()
  else:
   score=s.view(B,2,2)
   d0=score[:,0,0]-score[:,0,1]
   d1=score[:,1,1]-score[:,1,0]
   ml=-(score[:,0,0].mean()+score[:,1,1].mean())*.5
   # Positive-only sees the very same forwards; negatives receive gradients
   # only in the second arm, which rewards both flips and a separated margin.
   con=F.softplus(.7-5*torch.stack([d0,d1],-1)).mean()
   loss=ml if arm=='positive' else ml+.7*con
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
  n+=int(masks.sum())
  if step%64==0:
   torch.cuda.synchronize()
   l=dict(arm=arm,step=step,seconds=time.monotonic()-t,loss=float(loss.detach()),seen=len(seen),label_positions_scored=n)
   with (OUT/'progress.jsonl').open('a') as file:file.write(json.dumps(l)+'\n')
   trace.append(l);print(json.dumps(l),flush=True)
 torch.cuda.synchronize();elapsed=time.monotonic()-t; del opt; m.eval()
 ck=OUT/(arm+'.pt'); assert not ck.exists()
 torch.save(dict(model=m.state_dict(),steps=STEPS,contrastive=arm!='positive',parent=DIGEST),ck)
 h=sha(ck)
 (OUT/(arm+'.sha256')).write_text(h+'\n')
 stats=measure(arm,m,f)
 stats['fit']={'seconds':elapsed,'seen_groups':len(seen),'steps':STEPS,'forward_positions':STEPS*B*4*L,'scored_positions':n,'sha256':h}
 (OUT/(arm+'-summary.json')).write_text(json.dumps(stats,indent=2)+'\n')
 del m,f;gc.collect();torch.cuda.empty_cache()
 return stats
m,f=initialise();out={'parent':measure('parent',m,f)}
del m,f;gc.collect();torch.cuda.empty_cache()
for arm in ('positive','contrast'):out[arm]=train(arm)
(OUT/'done.json').write_text(json.dumps(out,indent=2)+'\n')
