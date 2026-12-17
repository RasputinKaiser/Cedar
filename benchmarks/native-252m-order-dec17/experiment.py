import collections, gc, hashlib, json, math, re, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

OUT=Path(__file__).resolve().parent
PREV=OUT.parent/'native-252m-sft-dec17'
sys.path.insert(0,str(PREV))
from frozen_eval_defs import model, DEVICE, PRE, BIG, enc, decode, forward, generate, prediction, sha, judge, scenarios
from train_code import clip_output

S=384; B=12; L=176; SEED=63581; START_HASH='ac2a04c4eec2fc007fd4a79835924c6a0a87ba50c81d453756dbcca427b9fd71'
I='identity'
O=['add','mul','floor','cap','abs','neg']
TRAIN=[('add','floor'),('add','cap'),('add','abs'),('mul','floor'),('mul','cap'),('mul','neg'),('floor','neg'),('cap','abs')]
# 'mul' and 'neg' commute, so deliberately do not teach it as a counterfactual pair.
TRAIN.remove(('mul','neg'))
TRAIN.append(('cap','neg'))
HOLD=[('add','neg'),('mul','abs'),('floor','cap'),('floor','abs'),('abs','neg')]
assert not {frozenset(x) for x in TRAIN}&{frozenset(x) for x in HOLD}
assert {x for p in TRAIN for x in p}==set(O)
def express(o,v,n):
 return {'identity':v,'add':f'{v} + ({n})','mul':f'{v} * ({n})','floor':f'max({v}, {n})','cap':f'min({v}, {n})','abs':f'abs({v})','neg':f'-{v}'}[o]
def apply(o,x,n):
 if o==I:return x
 if o=='add':return x+n
 if o=='mul':return x*n
 if o=='floor':return x if x>=n else n
 if o=='cap':return x if x<=n else n
 if o=='abs':return abs(x)
 if o=='neg':return -x
 raise ValueError(o)
def brief(o,k,variant):
 if variant==0:
  return {'identity':'Leave the value unchanged','add':f'Add {k} to the value','mul':f'Multiply the value by {k}','floor':f'Raise anything below {k} to {k}','cap':f'Lower anything above {k} to {k}','abs':'Take the absolute value','neg':'Change the sign of the value'}[o]
 if variant==1:
  return {'identity':'Keep the current value as-is','add':f'Shift the result by {k}','mul':f'Scale the current result by {k}','floor':f'Clamp from below at {k}','cap':f'Clamp from above at {k}','abs':'Use magnitude, ignoring sign','neg':'Negate the result'}[o]
 return {'identity':'leave it as it is','add':f'increase it by the signed offset {k}','mul':f'use {k} as a multiplier','floor':f'use {k} as a lower bound','cap':f'use {k} as an upper bound','abs':'return its distance from zero','neg':'reverse its sign'}[o]
def answer(v,a,i,b,j):
 return f'    result = {express(a,v,i)}\n    return {express(b,"result",j)}\n'
def oracle(a,i,b,j):
 return lambda x:apply(b,apply(a,x,i),j)
def contract(name):
 return {'task_id':name,'entry_point':name}
def normalize(vals):
 return [(int(v),) for v in vals]

rng=np.random.default_rng(SEED)
names='beam tally aisle panel signal tool ticket gauge shelf lift inlet notch tray trim plot trace order pass print spool mark dock rail slot'.split()
vars='x n amount reading units length load count value score output entry width height depth size weight stock level flow'.split()
rows={'single':[],'composed':[]};seen={k:set() for k in rows}; manifest_rows=[]
for idx in range(4096):
 a,b=TRAIN[(idx//2)%len(TRAIN)]
 if idx%2:a,b=b,a
 i,j=map(int,rng.integers(-9,10,size=2))
 if i in (0,1,-1):i=3 if a!='mul' else -3
 if j in (0,1,-1):j=2 if b!='mul' else -2
 n=f'calc_{names[idx%len(names)]}_{idx:04}'
 v=vars[int(rng.integers(0,len(vars)))]
 sig=f'def {n}({v}):'
 form=int(rng.integers(2))
 def make(a,i,b,j):
  p=f'Implement the Python helper below. Step 1: {brief(a,i,form)}. Step 2: {brief(b,j,form)}. Return the resulting number.\n{sig}\n'
  q=answer(v,a,i,b,j)
  c=contract(n)
  scenarios[n]=(normalize([-13,-4,-1,0,1,4,13]),oracle(a,i,b,j))
  assert judge(sig+'\n'+q,c)[0]=='pass',(n,a,b)
  del scenarios[n]
  p0,q0=enc(p),enc(q+'\n###\n')
  assert len(p0)+len(q0)<L
  return p0,q0
 rows['composed'].append(make(a,i,b,j))
 # Each graph edge is traversed both ways. Alternate whether the one live
 # operation is first or second, keeping the same two-line answer scaffold.
 rows['single'].append(make(a,i,I,0) if (idx//(2*len(TRAIN)))%2==0 else make(I,0,b,j))
 manifest_rows.append((a,i,b,j,v,n,form))
assert len(rows['single'])==len(rows['composed'])==4096

# Freeze the evaluation before updating any weights. Both operations on every
# held graph edge are seen separately in both training arms. Connections are new.
pairs=[]; locks=[]; witnesses=0
for pair_set, edges,count in [('unseen_pairs',HOLD,5),('known_pairs',TRAIN,2)]:
 for a,b in edges:
  for sample in range(count):
   grid=list(range(-20,21))+[27,-28]
   if set((a,b))=={'floor','cap'}: i,j=(12+sample, -12-sample) if a=='floor' else (-12-sample,12+sample)
   else:i,j=11+sample,-11-sample
   if b=='mul':j=-2-sample
   if a=='mul':i=-2-sample
   fa,fb=oracle(a,i,b,j),oracle(b,j,a,i)
   different=[x for x in grid if fa(x)!=fb(x)]
   assert different,(a,b,i,j)
   witnesses+=len(different)
   tag=f'check_{a}_{b}_{sample}'
   v=['parcel','margin','exposure','delta','balance'][sample%5]
   sig=f'def {tag}({v}):'
   c=contract(tag)
   for flip,(p,k,q,m) in enumerate([(a,i,b,j),(b,j,a,i)]):
    inputs=normalize(grid)
    scenarios[tag]=(inputs,oracle(p,k,q,m))
    gold=answer(v,p,k,q,m)
    reverse=answer(v,q,m,p,k)
    assert judge(sig+'\n'+gold,c)[0]=='pass' and judge(sig+'\n'+reverse,c)[0]=='wrong'
    for fmt in (0,1):
     if fmt==0:
      prompt=f'For this helper, take its input and {brief(p,k,2)}. After that, {brief(q,m,2)}. Return the final value.\n{sig}\n'
     else:
      prompt=f'Earlier plan: {brief(q,m,0)} before you {brief(p,k,2)}. Correction: disregard that plan. The actual order is: start by doing this, {brief(p,k,1)}, and only after that, {brief(q,m,1)}. Return the final result.\n{sig}\n'
     pairs.append((dict(group=tag,panel=pair_set,flip=flip,format=fmt,a=p,x=k,b=q,y=m,arg=v,prefix=prompt,sig=sig,gold=gold,reverse=reverse),inputs))
for a in O:
 for k in (13,-13):
  tag=f'check_one_{a}_{k+20}'
  sig=f'def {tag}(parcel):'
  prompt=f'Take parcel and {brief(a,k,2)}. Return the result as a number.\n{sig}\n'
  locks.append((dict(group=tag,panel='single_transfer',flip=0,format=0,a=a,x=k,b=I,y=0,arg='parcel',prefix=prompt,sig=sig,gold=answer('parcel',a,k,I,0)),normalize(range(-18,19))))
CFG={'seed':SEED,'steps_per_arm':S,'batch':B,'sequence_length':L,'context':512,
 'train_pairs':[list(p) for p in TRAIN],'unseen_pairs':[list(p) for p in HOLD],
 'train_count_per_arm':4096,'gold_control_eval_cases':len(pairs),
 'noncommuting_witness_values':witnesses,'base_sha256':START_HASH,
 'conditions':{'single':'Each example shows one primitive plus an identity step; fixed two-line code shell. All six primitives represented.',
               'composed':'Each example joins the two primitives, examples balanced over both directions.'},
 'admission':'No promotion: a single-seed diagnostic. A viable candidate must improve complete unseen groups, reach at least 50% group success, then repeat on new task families with no >0.15 bits/token regression in any retained domain.'}
(OUT/'design.json').write_text(json.dumps(CFG,indent=2)+'\n')
(OUT/'frozen-eval.json').write_text(json.dumps([v[0] for v in pairs+locks],indent=2)+'\n')
(OUT/'train-index.json').write_text(json.dumps(manifest_rows)+'\n')
for name,rows0 in rows.items():
 (OUT/f'train-{name}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows0))

@torch.inference_mode()
def evaluate(f):
 out=[];allrows=pairs+locks
 for j in range(0,len(allrows),10):
  chunk=allrows[j:j+10]
  generated=generate(f,[r[0]['prefix'] for r in chunk],52)
  exprs=[]
  for (record,_),(text,ids) in zip(chunk,generated):
   full=decode(enc(record['prefix'])+ids)
   pre=decode(enc(record['prefix']))
   s=full[len(pre):] if full.startswith(pre) else text
   s=clip_output(s)
   found=re.split(r'\n(?=[a-zA-Z_])',s,maxsplit=1)[0]
   exprs.append((s,found))
  # Batch score the reference and its reversed-order counterexample separately
  # from free generation; a prediction rank is never a functional pass.
  req=[]
  for record,_ in chunk:
   p=enc(record['prefix'])
   for key in ('gold','reverse'):
    if "reverse" in record:req.append((p,enc(record[key]),key))
  likelihood=[]
  if req:
   size=max(len(p)+len(y)-1 for p,y,_ in req)
   inp=torch.as_tensor([p+y[:-1]+[0]*(size-len(p)-len(y)+1) for p,y,_ in req],device=DEVICE)
   logits=forward(f,inp).float()
   for i,(p,y,k) in enumerate(req):
    l=logits[i,len(p)-1:len(p)-1+len(y)].log_softmax(-1)
    yy=torch.as_tensor(y,device=DEVICE)
    likelihood.append(float(l.gather(-1,yy[:,None]).mean()))
  index=0
  for ((r,x),(s,body)) in zip(chunk,exprs):
   name=r['group']
   scenarios[name]=(x,oracle(r['a'],r['x'],r['b'],r['y']))
   result=judge(r['sig']+'\n'+body,contract(name))
   delta=None
   if 'reverse' in r:delta=likelihood[index]-likelihood[index+1];index+=2
   out.append(dict(**r,completion=s,verdict=result,reference_delta=delta))
  assert index==len(likelihood)
 return out

def summary(results):
 s={}
 for pane in ('unseen_pairs','known_pairs','single_transfer'):
  group=collections.defaultdict(list)
  sub=[r for r in results if r['panel']==pane]
  for r in sub:group[r['group']].append(r)
  s[pane]={'passing_groups':sum(all(x['verdict'][0]=='pass' for x in rs) for rs in group.values()),
           'groups':len(group),'passing_cases':sum(x['verdict'][0]=='pass' for x in sub),'cases':len(sub),
           'right_order_rank_groups':sum(all(x['reference_delta'] is not None and x['reference_delta']>0 for x in rs) for rs in group.values()),
           'parseable_cases':sum(x['verdict'][0] in ('wrong','pass') for x in sub)}
 return s

def write(label,model0,f,timing=None):
 e=evaluate(f)
 retention=prediction(f)
 s=dict(summary(e),retention={k:{a:b for a,b in v.items() if a not in ('windows','offsets')} for k,v in retention.items()},training=timing)
 (OUT/(label+'-raw.json')).write_text(json.dumps(e,indent=2)+'\n')
 (OUT/(label+'-summary.json')).write_text(json.dumps(s,indent=2)+'\n')
 print(label+' RESULTS '+json.dumps(s),flush=True)
 return s

def train(arm):
 m,f=model('252M');m.train();torch.manual_seed(SEED)
 g=np.random.default_rng(SEED+99)
 stock={n:np.load(PRE/f'data/train-{n}.npy',allow_pickle=False,mmap_mode='r') for n in ('wiki','python','stories')}
 stock['cpython']=np.load(BIG/'cpython-train.npy',allow_pickle=False,mmap_mode='r')
 opt=torch.optim.AdamW(m.parameters(),lr=9e-5,betas=(.9,.95),weight_decay=.05,fused=True)
 time0=time.monotonic();labels=replay=0;selected=set(); metrics=[]
 for i in range(1,S+1):
  X=[];Y=[]
  if i%6==0:
   pool=stock[list(stock)[(i//6)%4]]
   for k in g.integers(0,len(pool)-L-1,B):
    z=np.asarray(pool[k:k+L+1],dtype=int).tolist()
    X.append(z[:-1]);Y.append(z[1:]);replay+=L
  else:
   for k in g.integers(0,len(rows[arm]),B):
    k=int(k);selected.add(k);p,y=rows[arm][k]; pad=L+1-len(p)-len(y)
    X.append((p+y+[0]*pad)[:-1]);Y.append(([-100]*len(p)+y+[-100]*pad)[1:]);labels+=len(y)
  x=torch.as_tensor(X,device=DEVICE);y=torch.as_tensor(Y,device=DEVICE)
  lr=(2.5e-5+.5*6.5e-5*(1+math.cos(math.pi*i/S)))*min(1,i/20)
  for pg in opt.param_groups:pg['lr']=lr
  opt.zero_grad(set_to_none=True);z=forward(f,x).float()
  loss=F.cross_entropy(z.transpose(1,2),y,ignore_index=-100)
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0,error_if_nonfinite=True);opt.step()
  if i%64==0:
   torch.cuda.synchronize()
   line=dict(arm=arm,steps=i,seconds=time.monotonic()-time0,loss=float(loss.detach()),answer_labels=labels)
   with (OUT/'progress.jsonl').open('a') as file:file.write(json.dumps(line)+'\n')
   print(json.dumps(line),flush=True);metrics.append(line)
 torch.cuda.synchronize(); t=time.monotonic()-time0
 m.eval();del opt
 ck=OUT/(arm+'.pt');assert not ck.exists()
 torch.save(dict(model=m.state_dict(),config=CFG,metrics=metrics,arm=arm,steps=S),ck)
 h=sha(ck);(OUT/(arm+'.sha256')).write_text(h+'\n')
 s=write(arm,m,f,dict(seconds=t,answer_labels=labels,replay_labels=replay,positions=S*B*L,seen_examples=len(selected),sha256=h))
 del f,m;gc.collect();torch.cuda.empty_cache()
 return s
if __name__=='__main__':
 m,f=model('252M')
 res={'base':write('base',m,f)}
 del f,m;gc.collect();torch.cuda.empty_cache()
 for a in ('single','composed'):res[a]=train(a)
 (OUT/'done.json').write_text(json.dumps(dict(config=CFG,results=res),indent=2)+'\n')
