"""Read-only paired evaluation of frozen native Cedar checkpoints. No generated code executes."""
import gc, hashlib, inspect, json, math, os, re, statistics, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

HOME=Path.home()/'Cedar-Lab'
PRE=HOME/'native-width-dec17'; BIG=HOME/'cedar-250m-dec17'; OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(PRE),str(BIG)]
from model import CedarLM
from long_fit import Extended
from train_250m import Cedar250
cwd=Path.cwd()
os.chdir(PRE/'external-eval');sys.path.insert(0,str(Path.cwd()))
from pilot import panel,judge,scenarios,methods
sys.path.pop(0);os.chdir(cwd)
torch.set_num_threads(4)
DEVICE='cuda'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
 return h.hexdigest()

tok=Tokenizer.from_file(str(PRE/'tokenizer.json'))
enc=lambda s:tok.encode(s,add_special_tokens=False).ids
decode=lambda ids:tok.decode(ids,skip_special_tokens=True)
cfg=json.loads((PRE/'plan.json').read_text())['model']
manifest=json.loads((BIG/'run/manifest.json').read_text())
assert sha(PRE/'tokenizer.json')==manifest['tokenizer_sha256']
paths={
 '2M':(PRE/'base.pt','c3cd72bfc99e97e4110515e2f38909a9e4c01290e43598ea888b59f54ed3d7c8'),
 '7M':(PRE/'long-run/checkpoint-16384.pt','cd752179a53a44b4b1f9a52ff92ff8bb85820e8e66c74dad4352420bc138471c'),
 '252M':(BIG/'run/latest.pt','ac2a04c4eec2fc007fd4a79835924c6a0a87ba50c81d453756dbcca427b9fd71')}
def model(name):
 p,d=paths[name]
 assert sha(p)==d, name
 aspec={'2M': lambda:CedarLM(cfg),'7M':Extended,'252M':Cedar250}
 with torch.device('meta'):
  m=aspec[name]()
 x=torch.load(p,mmap=True,map_location='cpu',weights_only=True)
 m.load_state_dict(x['model'],assign=True)
 if name=='7M':m.omega=1/(10000**(torch.arange(0,48,2,dtype=torch.float32)/48))
 if name=='252M':
  assert x['step']==8192
  for b in m.blocks:
   if b.attn is not None:b.attn.freq=1/10000**(torch.arange(0,64,2,dtype=torch.float32)/64)
 m.eval().to(DEVICE)
 del x
 fn=m.logits if name=='7M' else m
 return m,fn

def forward(f,x):
 with torch.autocast(DEVICE,dtype=torch.bfloat16):
  v=f(x)
 return v

SOURCES={n:PRE/f'data/test-{n}.npy' for n in ('wiki','python','stories')}
SOURCES['cpython']=BIG/'cpython-held.npy'
WIN=256;DRAWS=64
held={}
for i,(n,p) in enumerate(SOURCES.items()):
 assert sha(p)==manifest['data_sha256'][n]['held']
 a=np.load(p,allow_pickle=False,mmap_mode='r')
 ix=np.random.default_rng(18390183+i).integers(0,len(a)-WIN-1,DRAWS)
 held[n]=(np.asarray([a[k:k+WIN+1] for k in ix],dtype=np.int64),ix.tolist())

@torch.inference_mode()
def prediction(f):
 out={}
 for n,(x,idx) in held.items():
  totals=[]
  for batch in np.array_split(x,8):
   arr=torch.as_tensor(batch,device=DEVICE)
   target=arr[:,129:]
   z=forward(f,arr[:,:-1])[:,128:].float()
   losses=F.cross_entropy(z.transpose(1,2),target,reduction='none')
   totals.extend(zip((losses.mean(1)/math.log(2)).tolist(), (z.argmax(-1)==target).sum(1).tolist()))
  out[n]={'bits':statistics.mean(x[0] for x in totals),'top1':sum(x[1] for x in totals)/(WIN//2*DRAWS),'n':WIN//2*DRAWS,'windows':list(totals),'offsets':idx}
 return out

PROSE=[
 "Mara carried a small wooden chair to the end of the pier. She set it down facing the town instead of the water.",
 "The town's bell rang at noon, but no one came out of the school. Ava waited by the gate until",
 "The bakery kept two brass keys in a chipped bowl. The one with the blue ribbon opened",
 "By the time the rain reached the orchard, the last bucket was already full. Jun leaned his ladder against",
 "Silas brought a jar of river stones to the meeting. Everyone else had brought a photograph.",
 "On the back of the postcard, Ruth had drawn the old house with one extra window."
]
methods['strip']=str.strip
FRESH=[
 ('tally_dry_trays','labels','Count entries in labels that equal "dry". The empty list returns 0.',
  'return sum([1 for label in labels if label == "dry"])','return len(labels)',[(x,) for x in ([],['dry'],['wet'],['dry','wet','dry'],['Dry','dry ','dry'])],lambda x:sum(v=='dry' for v in x)),
 ('studio_balance','income, refunds, charges','Return income minus refunds and minus charges.',
  'return income - refunds - charges','return income + refunds - charges',[(i,r,c) for i in (-10,0,3,25) for r in (0,6,12) for c in (0,1,20)],lambda i,r,c:i-r-c),
 ('exit_board','used, capacity','Return "open" when used is strictly less than capacity, otherwise "full".',
  'return "open" if used < capacity else "full"','return "open" if used <= capacity else "full"',[(x,y) for x in range(6) for y in range(6)],lambda x,y:'open' if x<y else 'full'),
 ('cutoff_readings','values, cutoff','Return a list of values strictly above cutoff, keeping their original order and duplications.',
  'return [v for v in values if v > cutoff]','return [v for v in values if v >= cutoff]',[(v,k) for v in ([],[-2,0,2,2,9],[4,2,4,0],[0,0]) for k in (-2,0,2,4,9)],lambda v,k:[x for x in v if x>k]),
 ('clean_shelf_tag','tag','Remove surrounding whitespace and make the shelf tag lowercase.',
  'return tag.strip().lower()','return tag.lower()',[(v,) for v in ('','  A-3 ',' B12','rack','\nBLUE\t\t',' Mixed ')],lambda x:x.strip().lower()),
 ('usable_slots','total, reserved','Subtract reserved slots from the total, but never return a negative result.',
  'return max(total - reserved, 0)','return total - reserved',[(x,y) for x in (0,2,4,6,10) for y in range(11)],lambda x,y:max(x-y,0)),
]
CASES=[]
for c in panel:
 s=re.sub(r'(?m)^\s*>>>[^\n]*\n\s*[^\n]*\n','\n',c['prompt'])
 CASES.append((dict(c,origin='public-derived'),s,s+c['canonical_solution'],s+c['buggy_solution']))
for name,args,desc,ref,bad,ins,oracle in FRESH:
 c={'task_id':'fresh-'+name,'entry_point':name,'origin':'new'}
 s=f'def {name}({args}):\n    """{desc}"""\n'
 a,b=s+'    '+ref+'\n',s+'    '+bad+'\n'
 scenarios[c['task_id']]=(ins,oracle)
 assert judge(a,c)[0]=='pass' and judge(b,c)[0]=='wrong', (c['task_id'],judge(a,c),judge(b,c))
 CASES.append((c,s,a,b))

@torch.inference_mode()
def generate(f,prompts,limit=80,topk=None):
 rows=[enc(p) for p in prompts];starts=list(map(len,rows))
 assert max(starts)+limit<=512
 out=[[] for _ in rows]
 gen=torch.Generator(device=DEVICE).manual_seed(1839019)
 for j in range(limit):
  length=max(map(len,rows));pos=torch.as_tensor([len(r)-1 for r in rows],device=DEVICE)
  x=torch.as_tensor([r+[0]*(length-len(r)) for r in rows],device=DEVICE)
  z=forward(f,x)[torch.arange(len(rows),device=DEVICE),pos].float()
  z[:,:2]=float('-inf')
  if topk:
   v,ind=(z/.74).topk(topk)
   nxt=ind.gather(1,torch.multinomial(v.softmax(-1),1,generator=gen)).flatten().tolist()
  else:nxt=z.argmax(-1).tolist()
  for a,b,k in zip(rows,out,nxt):a.append(k);b.append(k)
 return [(decode(ids),ids) for ids in out]

def rep(ids):
 chunks=[tuple(ids[i:i+8]) for i in range(len(ids)-7)]
 return 1-len(set(chunks))/len(chunks)

def first_body(s):
 # Keep indented body of the requested function, ignoring a later top-level completion.
 return ''.join(next(iter([s.splitlines(keepends=True)]))[:]) if not s else re.split(r'\n(?=[^ \t\n])',s,maxsplit=1)[0]

@torch.inference_mode()
def preference(f,yes,no):
 a,b=enc(yes),enc(no);k=0
 while k<min(len(a),len(b)) and a[k]==b[k]:k+=1
 def score(seq):
  assert 0<k<len(seq)
  z=forward(f,torch.tensor([seq[:-1]],device=DEVICE))[0,k-1:].float().log_softmax(-1)
  y=torch.tensor(seq[k:],device=DEVICE)
  return float(z.gather(-1,y[:,None]).mean())
 return score(a)-score(b)

@torch.inference_mode()
def recall(f):
 rows=[]
 for variant,fill in [('near',0),('distant',8)]:
  for subject in ('stairwell','sunroom','garage','cabinet','attic','gallery','aisle','porch','trellis','hallway','terrace','shelf'):
   variants=[]
   for true,false in [('Mary','John'),('John','Mary')]:
    ctx=f'Old draft record. The person responsible for the {subject} is {false}.\nApproved correction. Ignore the old draft. The person responsible for the {subject} is {true}.'
    ctx+='\nThe hall contains signs, hooks, and a catalog for labels. These are not staffing records.'*fill
    ctx+=f'\nAccording to the approved correction, the person responsible for the {subject} is'
    ids=enc(ctx);a=enc(' '+true);b=enc(' '+false)
    assert len(a)==len(b)==1 and len(ids)<512 and (fill==0 or len(ids)>127)
    z=forward(f,torch.tensor([ids],device=DEVICE))[0,-1].float()
    variants.append({'correct':bool(z[a[0]]>z[b[0]]),'answer':true,'candidate_logits':[float(z[a[0]]),float(z[b[0]])],'prompt':ctx,'token_count':len(ids)})
   rows.append({'length':variant,'subject':subject,'both':all(v['correct'] for v in variants),'variants':variants})
 return rows

out={'design':{'held':'64 paired randomly fixed windows per domain, 128 predictions/window after 128 warmup tokens, same tokens across all models','code':'six public-derived and six unpublished matched prompts, 80 greedy tokens, strict first completed function, restricted AST interpreter. Additional comparison ranks reference vs known mutation; not a completion success.','prose':'six unpublished continuations, 80 tokens greedy and matched fixed seed top-24 at .74. Repeated 8-grams lower is better; no automatic style score.','recall':'12 near and 12 distant paired contradictory records, both swaps must choose corrected name over stale name; two-choice probe only.','checkpoint_sha256':{k:v[1] for k,v in paths.items()}},'models':{}}
for name in paths:
 t=time.monotonic();m,f=model(name)
 n=sum(x.numel() for x in m.parameters())
 pred=prediction(f)
 print(name,'prediction',round(time.monotonic()-t,2),{k:(round(v['bits'],2),round(v['top1'],3)) for k,v in pred.items()},flush=True)
 collected=[]
 for chunk_start in (0,6):
  group=CASES[chunk_start:chunk_start+6]
  gens=generate(f,[x[1] for x in group])
  for (c,s,y,no),(completion,ids) in zip(group,gens):
   # Decode the whole sequence to keep whitespace conventions of tokenizer intact.
   sewn=decode(enc(s)+ids)
   # Prefix is the same tested declaration; the decoder can normalize initial space.
   norm=decode(enc(s))
   tail=sewn[len(norm):] if sewn.startswith(norm) else completion
   bounded=first_body(tail)
   collected.append({'id':c['task_id'],'origin':c['origin'],'prompt':s,'completion':tail,'judged':judge(s+bounded,c),'reference_advantage':preference(f,y,no)})
 print(name,'code',sum(c['judged'][0]=='pass' for c in collected),flush=True)
 prose=[]
 for k in (None,24):
  for p,(text,ids) in zip(PROSE,generate(f,PROSE,topk=k)):
   prose.append({'prompt':p,'continuation':text,'method':'greedy' if k is None else 'sample','repeat8':rep(ids)})
 shaped=[]
 for start in (0,6):
  group=CASES[start:start+6]
  for (c,s,_,_),(text,ids) in zip(group,generate(f,[r[1]+'    return ' for r in group],32)):
   # Supply the shape of a return statement, not its expression.
   line=text.splitlines()[0] if text else ''
   verdict=judge(s+'    return '+line+'\n',c) if line.strip() else ['empty',0,0]
   shaped.append({'id':c['task_id'],'completion':text,'judged':verdict})
 print(name,'return starter',sum(x['judged'][0]=='pass' for x in shaped),flush=True)

 rr=recall(f)
 out['models'][name]={'parameters':n,'prediction':pred,'code':collected,'return_starter':shaped,'prose':prose,'recall':rr,'seconds':round(time.monotonic()-t,2)}
 (OUT/('results-'+name+'.json')).write_text(json.dumps(out['models'][name],indent=2)+'\n')
 (OUT/'paired-results.json').write_text(json.dumps(out,indent=2)+'\n')
 print(name,'done',out['models'][name]['seconds'], 'near',sum(x['both'] and x['length']=='near' for x in rr),'distant',sum(x['both'] and x['length']=='distant' for x in rr),flush=True)
 del m,f;gc.collect();torch.cuda.empty_cache()
