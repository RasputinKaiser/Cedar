import collections,json,re,sys
from pathlib import Path
import torch
out=Path(__file__).resolve().parent
lab=out.parent
sys.path.insert(0,str(lab/'native-252m-sft-dec17'))
from frozen_eval_defs import model,sha,enc,decode,judge,scenarios,forward,DEVICE
from train_code import clip_output
p=lab/'native-252m-order-dec17/composed.pt'
assert sha(p)==p.with_suffix('.sha256').read_text().strip()
with (lab/'native-252m-order-dec17/composed-familiar-format-raw.json').open() as f: cases=json.load(f)
def op(name,val,num):
 return {'add':lambda:val+num,'mul':lambda:val*num,'floor':lambda:max(val,num),'cap':lambda:min(val,num),'abs':lambda:abs(val),'neg':lambda:-val}[name]()
def truth(r):
 return lambda x:op(r['b'],op(r['a'],x,r['x']),r['y'])
def clean(s):return re.split(r'\n(?=[a-zA-Z_])',clip_output(s),maxsplit=1)[0]
@torch.inference_mode()
def gen(f,prompts,limit=52):
 rows=[enc(p) for p in prompts];orig=[list(r) for r in rows]
 outs=[[] for r in rows]
 stop=[False]*len(rows)
 for i in range(limit):
  l=max(map(len,rows)); ids=torch.tensor([r+[0]*(l-len(r)) for r in rows],device=DEVICE)
  end=torch.tensor([len(r)-1 for r in rows],device=DEVICE)
  z=forward(f,ids)[torch.arange(len(rows),device=DEVICE),end].float()
  z[:,:2]=-torch.inf
  tokens=z.argmax(-1).tolist()
  for j,k in enumerate(tokens):
   if stop[j]:continue
   rows[j].append(k);outs[j].append(k)
   stop[j]=bool(re.search(r'\n\s*###(?:\s|$)',decode(outs[j])))
  if all(stop):break
 return [(decode(a+b)[len(decode(a)):],b,s) for a,b,s in zip(orig,outs,stop)]
m,f=model('252M');w=torch.load(p,map_location='cpu',weights_only=True,mmap=True);m.load_state_dict(w['model']);del w
ALL={}
for mode,extra in [('normal',''),('indent','    '),('scaffold','    result = ')]:
 rows=[]
 for i in range(0,len(cases),10):
  chunk=cases[i:i+10]
  for r,(text,ids,stop) in zip(chunk,gen(f,[c['prefix']+extra for c in chunk])):
   # Preserve the actual trailing prefix whitespace if the tokenizer preserves it.
   b=clean(extra+text)
   ident=r['group'];scenarios[ident]=([(x,) for x in list(range(-20,21))+[27,-28]],truth(r))
   v=judge(r['sig']+'\n'+b,{'task_id':ident,'entry_point':ident})
   rows.append(dict(group=ident,flip=r['flip'],verdict=v,completion=text,token_ids=ids,stop_marker=stop))
 ALL[mode]=rows
 print(mode,collections.Counter(x['verdict'][0] for x in rows),'stop',sum(x['stop_marker'] for x in rows),flush=True)
(out/'prefix-rollout.json').write_text(json.dumps(ALL,indent=2)+'\n')
