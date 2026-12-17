"""Post-train a separate native Cedar 252M checkpoint on verified benign code exercises."""
import ast, collections, itertools, random, re
from pathlib import Path
import gc, hashlib, json, math, sys, time
import numpy as np
import torch
from torch.nn import functional as F

HOME=Path.home()/'Cedar-Lab'
OUT=Path(__file__).resolve().parent
PANEL=HOME/'benchmarks/native-252m-match-dec17/compare.py'
# Import the evaluation definitions with the benchmark runner guarded, not its driver.
sys.path.insert(0,str(OUT))
from frozen_eval_defs import (PRE,BIG,DEVICE,Cedar250,model,enc,decode,generate,prediction,
 judge,scenarios,methods,sha,CASES,first_body,forward)
methods.update({'strip':str.strip,'startswith':str.startswith,'endswith':str.endswith,'replace':str.replace,'count':str.count})
STEPS=384; BATCH=12; LENGTH=176
rng=random.Random(781158)
def render(name,args,desc,fmt):
 sig=f'def {name}({", ".join(args)}):'
 return [
  f'Task: {desc}\nSignature: {sig}\nReturn only Python code.\nAnswer:\n',
  f'Write a Python function, with this signature: {sig}\n{desc}\nCode:\n',
  f'User: {desc} Keep the signature {sig}\nAssistant:\n',
  f'Brief: {desc}\nImplement {sig}\nOutput:\n',
 ][fmt]
def generated(mode,a,b,n,q):
 # Returns contract text, body, independently written oracle, varied test inputs.
 if mode==0:return f'Add {n} to {a}.',f'return {a} + {n}',lambda x:x+n,[(x,) for x in (-17,-1,0,1,12)]
 if mode==1:return f'Subtract {b} from {a}, then multiply by {n}.',f'return ({a} - {b}) * {n}',lambda x,y:(x-y)*n,[(x,y) for x,y in ((1,1),(5,3),(-1,1),(3,8),(20,-2))]
 if mode==2:return f'Return "{q}" if {a} is at least {n}; otherwise return "hold".',f'return "{q}" if {a} >= {n} else "hold"',lambda x:q if x>=n else 'hold',[(x,) for x in (-2,n-1,n,n+1,23)]
 if mode==3:return f'Multiply {a} by {b}, and return the product plus {n}.',f'return {a} * {b} + {n}',lambda x,y:x*y+n,[(x,y) for x,y in ((0,0),(5,3),(-1,1),(3,8),(20,-2))]
 if mode==4:return f'Return a list containing {n} times each value in {a}, in order.',f'return [v * {n} for v in {a}]',lambda xs:[n*x for x in xs],[(x,) for x in ([],[0],[n,2,-2],[-1,-1,5,8])]
 if mode==5:return f'Return the number of integers in {a} strictly less than {n}.',f'return sum([1 for v in {a} if v < {n}])',lambda xs:sum(x<n for x in xs),[(x,) for x in ([],[0],[n,2,-2],[-1,-1,n-1,n+1])]
 if mode==6:return f'Return {a} in uppercase.',f'return {a}.upper()',lambda x:x.upper(),[(s,) for s in ('','  Blue ','x2','mIx','space d') ]
 if mode==7:return f'Return {a} with each occurrence of "{q}" changed to "x".',f'return {a}.replace("{q}", "x")',lambda x:x.replace(q,'x'),[(s,) for s in ('',q,q+'  Blue ',q*3,'unrelated')]
 if mode==8:return f'Drop {n} from {a} and never return a value below {b}.',f'return max({a} - {n}, {b})',lambda x,y:max(x-n,y),[(x,y) for x,y in ((1,1),(5,3),(-1,1),(3,8),(20,-2))]
 if mode==9:return f'From the list {a}, keep values equal to {n}, preserving order.',f'return [v for v in {a} if v == {n}]',lambda xs:[x for x in xs if x==n],[(x,) for x in ([],[0],[n,2,-2],[-1,-1,n,n])]
 if mode==10:return f'Return the remainder when {a} is divided by {n}.',f'return {a} % {n}',lambda x:x%n,[(x,) for x in (-27,-1,0,n,n+1,19)]
 if mode==11:return f'Combine strings {a} and {b} with "{q}" between them.',f'return {a} + "{q}" + {b}',lambda x,y:x+q+y,[('', ''),('a','b'),('',q),('one',' two ')]
 if mode==12:return f'Return true if {a} starts with "{q}"; return false otherwise.',f'return {a}.startswith("{q}")',lambda x:x.startswith(q),[(x,) for x in ('',q,q+'r','r'+q,'bob')]
 if mode==13:return f'Return the smaller of {a} and {b}, plus {n}.',f'return min({a}, {b}) + {n}',lambda x,y:min(x,y)+n,[(x,y) for x,y in ((1,1),(5,3),(-1,1),(3,8),(20,-2))]
 if mode==14:return f'Return the sum of all values in {a} greater than {n}.',f'return sum([v for v in {a} if v > {n}])',lambda xs:sum(x for x in xs if x>n),[(x,) for x in ([],[0],[n,2,-2],[-1,-1,n+1,n+2])]
 if mode==15:return f'Take absolute value of {a} before subtracting {n}.',f'return abs({a}) - {n}',lambda x:abs(x)-n,[(x,) for x in (-27,-1,0,n,n+1,19)]
 if mode==16:return f'Trim whitespace from both ends of {a}.',f'return {a}.strip()',lambda x:x.strip(),[(x,) for x in ('',' a','a ','\n B\t',' Z z ')]

WORDS='orchard cabinet lantern shipment railing ledger studio shuttle fountain docket basket pane column corridor bench schedule locker canopy booth window path order field tray gauge roof'.split()
VERBS='adjust derive estimate bound summarize convert record scale translate produce transform collect normalize build compute'.split()
VARS='amount rate count value reading total distance raw cost levels marks heights items labels stage size factor selection base left right letter code text content'.split()
domain=['Inventory cleanup','Studio import','Workshop scratch file','Library utility','Floor inspection','Shipping preview','Game prototype','Draft worksheet','Volunteer roster','Toolroom ledger']
def make_train():
 rows=[];seen=set();counts=collections.Counter();input_checks=0
 while len(rows)<6400:
  mode=rng.randrange(17);a,b=rng.sample(VARS,2);n=rng.randint(2,17);q=rng.choice(('oak','tile','red','up','-',' / ','_'))
  name=rng.choice(VERBS)+'_'+rng.choice(WORDS)
  args=[a,b] if mode in (1,3,8,11,13) else [a]
  desc,body,oracle,inputs=generated(mode,a,b,n,q)
  desc=(rng.choice(domain)+': '+desc) if rng.random()<.42 else desc
  sig=f'def {name}({", ".join(args)}):'
  reply=sig+'\n    '+body+'\n'
  p=render(name,args,desc,rng.randrange(4))
  key=sha_text(p+'|'+reply)
  if key in seen:continue
  c={'task_id':'training-'+str(len(rows)),'entry_point':name}
  scenarios[c['task_id']]=(inputs,oracle)
  assert judge(reply,c)[0]=='pass',(c,reply,judge(reply,c))
  del scenarios[c['task_id']]
  ids=enc(p); target=enc(reply+'\n###\n')
  if len(ids)+len(target)+1>LENGTH:continue
  seen.add(key);counts[str(mode)]+=1;input_checks+=len(inputs)
  rows.append((ids,target))
 return rows,dict(verified_contracts=len(rows), oracle_input_checks=input_checks, family_counts=counts,train_digest=sha_text('\n'.join(sorted(seen))))
def sha_text(x):return hashlib.sha256(x.encode()).hexdigest()

# Groups below are written before training and not generated by the train families.
def held():
 specs=[
  ('slack_cost','gross, allowance, fee','Subtract the allowance from gross, floor that subtotal at zero, then add fee.',
   'max(gross - allowance, 0) + fee','gross - allowance + fee',[(g,a,f) for g in (-4,0,2,9) for a in (0,4,9) for f in (0,2)], lambda g,a,f:max(g-a,0)+f),
  ('approval_marker','units, room','Return "over" when units exceed room, "exact" when they are equal, and "under" otherwise.',
   '"over" if units > room else ("exact" if units == room else "under")','"over" if units >= room else "under"',[(x,y) for x in range(6) for y in range(6)],lambda x,y:'over' if x>y else 'exact' if x==y else 'under'),
  ('crew_tag','letter, wing','Trim both strings and return the lowercase result of joining them with a colon.',
   'letter.strip().lower() + ":" + wing.strip().lower()','letter.lower() + ":" + wing.lower()', [(a,b) for a in ('','  BLUE',' X ','z') for b in ('',' A ','bay','W1 ')],lambda a,b:(a.strip()+':'+b.strip()).lower()),
  ('filter_width','sizes, floor, ceiling','Keep values that are at least floor but strictly less than ceiling, preserving order.',
   '[v for v in sizes if floor <= v < ceiling]','[v for v in sizes if floor <= v <= ceiling]',[(v,x,y) for v in ([],[-2,-1,0,1,2,2],[9,2,1],[3,5,8]) for x,y in ((0,2),(-2,1),(1,9),(3,3))],lambda v,x,y:[a for a in v if x<=a<y]),
  ('deficit_points','numbers, threshold','For each number below threshold, add its shortfall from threshold. Return the sum of those shortfalls.',
   'sum([threshold - x for x in numbers if x < threshold])','sum([x for x in numbers if x < threshold])',[(v,n) for v in ([],[0,0],[7,3,1],[1,2,3],[-3,-4,5]) for n in (-1,0,2,10)],lambda v,t:sum(max(0,t-x) for x in v)),
  ('energy_delta','level, gain, reserve','Multiply level by gain, subtract reserve, then return the absolute value.',
   'abs(level * gain - reserve)','abs(level * gain) - reserve',[(n,g,r) for n in (-4,0,4) for g in (-2,0,2) for r in (-1,0,8)],lambda n,g,r:abs(n*g-r)),
  ('track_padding','size, brick','Return how many units must be added to size to reach the next multiple of brick. Return zero if already divisible. brick is positive.',
   '(-size) % brick','size % brick',[(n,b) for n in (0,1,2,3,12,19,20) for b in (2,3,5,8)],lambda n,b:next(i for i in range(b) if (n+i)%b==0)),
  ('bench_span','measurements','Return the difference between largest and smallest measurements. Empty input returns 0.',
   'max(measurements)-min(measurements) if measurements else 0','max(measurements) if measurements else 0',[(v,) for v in ([],[2],[2,5],[-5,-2],[-9,0,8],[1,1,1])],lambda x:max(x)-min(x) if x else 0),
  ('normalize_bay','label','Trim whitespace, then replace spaces with hyphens, then return uppercase text.',
   'label.strip().replace(" ", "-").upper()','label.replace(" ", "-").strip().upper()',[(x,) for x in ('',' b  ','end bay',' pink dove ',' GL 5\t')],lambda x:x.strip().replace(' ','-').upper()),
  ('retained_labels','tags, stem','Return tags that start with stem after trimming, but keep each original tag unchanged in the returned list.',
   '[v for v in tags if v.strip().startswith(stem)]','[v.strip() for v in tags if v.strip().startswith(stem)]',[(xs,t) for xs in ([],[' blue','b','b-1','x'],['ok',' OK','  green  ']) for t in ('','b','o','O','g')],lambda xs,t:[v for v in xs if v.strip().startswith(t)]),
  ('cost_if_needed','requested, stock, price','Return the price of the shortfall: zero if stock meets demand, otherwise the missing quantity times price.',
   'max(requested - stock, 0) * price','(requested - stock) * price',[(r,s,p) for r in (0,5,20) for s in (0,5,10) for p in (0,1,2,7)],lambda r,s,p:(r-s)*p if r>s else 0),
  ('nonempty_cabin','labels','Count labels that remain nonempty after whitespace is trimmed.',
   'sum([1 for v in labels if v.strip()])','len(labels)',[(v,) for v in ([],[''],[' ','ok',''],['a',' b ','\t','\t c'])],lambda v:len(list(filter(bool,(s.strip() for s in v))))),
 ]
 out=[]
 for name,args,desc,gold,bad,inputs,oracle in specs:
  sig=f'def {name}({args}):'
  c={'task_id':'sealed-'+name,'entry_point':name}
  scenarios[c['task_id']]=(inputs,oracle)
  a=sig+'\n    return '+gold+'\n'; b=sig+'\n    return '+bad+'\n'
  assert judge(a,c)[0]=='pass' and judge(b,c)[0]=='wrong',(c,judge(a,c),judge(b,c))
  prompts=[f'Please implement {sig}\n{desc}\nGive me the Python function, with no commentary.\nPython:\n',
           f'Implement this helper. Behavior: {desc}\nDeclaration: {sig}\nImplementation:\n']
  out.append((c,prompts,sig,desc))
 return out

def clip_output(text):
 text=re.split(r'\n\s*###(?:\s|$)',text,maxsplit=1)[0]
 text=re.sub(r'^\s*'+chr(96)*3+r'(?:python|py)?\s*\n','',text)
 text=text.split(chr(96)*3,1)[0]
 return text.strip('\n')

@torch.inference_mode()
def task_eval(f,panel):
 ev=[]
 for fmt in (0,1):
  for start in range(0,len(panel),6):
   chunk=panel[start:start+6]
   got=generate(f,[x[1][fmt] for x in chunk],72)
   for (c,p,sig,desc),(s,ids) in zip(chunk,got):
    result=judge(clip_output(s),c)
    ev.append({'id':c['task_id'],'format':fmt,'prompt':p[fmt],'completion':s,'judge':result})
 rows=[]
 for c,src,yes,no in CASES:
  raw,ids=generate(f,[src],72)[0]
  sewn=decode(enc(src)+ids)
  norm=decode(enc(src))
  tail=sewn[len(norm):] if sewn.startswith(norm) else raw
  rows.append({'id':c['task_id'],'prompt':src,'completion':tail,'judge':judge(src+first_body(tail),c)})
 return ev,rows

def measures(f,panel):
 x,y=task_eval(f,panel)
 p=prediction(f)
 return {'unseen':x,'prior':y,'retention':{k:{a:b for a,b in v.items() if a not in ('windows','offsets')} for k,v in p.items()}}

def main():
 panel=held()
 rows,src=make_train()
 config=dict(steps=STEPS,batch=BATCH,seq_length=LENGTH,precision='BF16 autocast, FP32 optimizer',base_sha256=sha(BIG/'run/latest.pt'),**src)
 (OUT/'corpus-and-run.json').write_text(json.dumps(config,indent=2)+'\n')
 (OUT/'authored-train-tokenized.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
 r=np.random.default_rng(127727)
 torch.manual_seed(127788)
 p,f=model('252M')
 print('Measured frozen baseline',flush=True)
 init=measures(f,panel)
 (OUT/'before.json').write_text(json.dumps(init,indent=2)+'\n')
 stock={n:np.load(PRE/f'data/train-{n}.npy',allow_pickle=False,mmap_mode='r') for n in ('wiki','python','stories')}
 stock['cpython']=np.load(BIG/'cpython-train.npy',allow_pickle=False,mmap_mode='r')
 opt=torch.optim.AdamW(p.parameters(), lr=8e-5,betas=(.9,.95),weight_decay=.05,fused=True)
 p.train()
 nlabels=0;used=set();elapsed=0;metrics=[]
 global_start=time.monotonic()
 for i in range(1,STEPS+1):
  start=time.monotonic()
  xs=[];ys=[]
  if i%8==0:
   pool=stock[list(stock)[(i//8)%4]]
   for ix in r.integers(0,len(pool)-LENGTH-1,BATCH):
    ids=np.asarray(pool[ix:ix+LENGTH+1],dtype=int).tolist()
    xs.append(ids[:-1]);ys.append(ids[1:])
  else:
   for ix in r.integers(0,len(rows),BATCH):
    ix=int(ix);used.add(ix);q,a=rows[ix]
    x=q+a+[0]*(LENGTH+1-len(q)-len(a))
    y=[-100]*len(q)+a+[-100]*(LENGTH+1-len(q)-len(a))
    xs.append(x[:-1]);ys.append(y[1:])
  target=torch.as_tensor(ys,device=DEVICE)
  t=torch.as_tensor(xs,device=DEVICE)
  rate=(3e-5+.5*(8e-5-3e-5)*(1+math.cos(math.pi*i/STEPS)))*min(1,i/20)
  for group in opt.param_groups:group['lr']=rate
  opt.zero_grad(set_to_none=True)
  z=forward(f,t).float()
  loss=F.cross_entropy(z.transpose(1,2),target,ignore_index=-100)
  if not torch.isfinite(loss).item():raise RuntimeError('Nonfinite training loss')
  loss.backward()
  torch.nn.utils.clip_grad_norm_(p.parameters(),1.0,error_if_nonfinite=True);opt.step()
  torch.cuda.synchronize();elapsed+=time.monotonic()-start
  nlabels+=int((target!=-100).sum())
  if i%32==0:
   row=dict(step=i, loss=float(loss.detach()), compute_seconds=elapsed, supervised_positions=nlabels, distinct_verified_tasks=len(used))
   metrics.append(row);print(json.dumps(row),flush=True)
   with (OUT/'progress.jsonl').open('a') as file:file.write(json.dumps(row)+'\n')
 p.eval(); del opt
 candidate=OUT/'cedar252m-code-sft.pt'
 assert not candidate.exists()
 torch.save({'model':p.state_dict(),'config':config,'train_seconds':elapsed,'metrics':metrics},candidate)
 data_sha=sha(candidate)
 (OUT/'cedar252m-code-sft.sha256').write_text(data_sha+'\n')
 print('Post-training tests',flush=True)
 after=measures(f,panel)
 (OUT/'after.json').write_text(json.dumps(after,indent=2)+'\n')
 def compact(x):
  return {'unseen_total':sum(a['judge'][0]=='pass' for a in x['unseen']),'both_wordings':sum(all(d['judge'][0]=='pass' for d in x['unseen'] if d['id']==k) for k in {d['id'] for d in x['unseen']}),'prior':sum(a['judge'][0]=='pass' for a in x['prior']),'retention':x['retention']}
 summary={'status':'complete','before':compact(init),'after':compact(after),'checkpoint_sha256':data_sha,'tasks_seen':len(used),'fit_seconds':elapsed,'fit_and_post_seconds':time.monotonic()-global_start,'config':config,'label_positions':nlabels}
 (OUT/'done.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)

if __name__=='__main__': main()
