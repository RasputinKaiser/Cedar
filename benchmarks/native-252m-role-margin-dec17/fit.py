"""Matched full-weight 252M pilot: focus the training loss on the role flip."""
import ast,itertools,json,math,operator,random,re,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
D=Path(__file__).resolve().parent
LAB=D.parent
sys.path.insert(0,str(LAB/'native-252m-sft-dec17'))
from frozen_eval_defs import PRE,BIG,DEVICE,enc,decode,model,forward,prediction

SEED=4309201
STEPS=288
B=8
L=176
NAMES=("reeds shard basin slate deck copper plank glaze grain ribbon weave ridge keel moss pane clamp axel reed kettle spring cherry gravel beam frame vase speck tap chart trench cord".split(),
       "sprocket lilac burl silver vane chalk bracket toggle socket strap gutter bolt bark pine mica crystal brass almond flint wool linen peg splint cuff lamp hinge jewel rail drift tinsel".split())
DOMAINS=(("food warehouse stock","apples received","apples spoiled","apples transferred in"),
         ("rail yard","wagons cleared","wagons sent away","wagons returned"),
         ("ticket counter","seats sold","cancellations","seats reissued"),
         ("water board","volume pumped","volume lost","reserve volume"),
         ("print shop","sheets printed","rejected sheets","sheets supplied"),
         ("fishery","fish landed","fish released","fish transferred in"),
         ("library inventory","books acquired","books removed","books recovered"),
         ("solar farm","cells installed","cells removed","cells salvaged"),
         ("ceramics studio","pots glazed","pots cracked","pots replaced"),
         ("bus garage","trips scheduled","trips canceled","trips added"),
         ("orchard", "fruit harvested","fruit discarded","fruit received"),
         ("grain mill","sacks packed","sacks rejected","sacks returned"),
         ("rehearsal hall","seats opened","seats blocked","seats added"),
         ("ice rink","passes sold","refunds issued","passes reinstated"))
TRAIN_OP=('linear','after','abs','floor')
HELD_OP=('nested','cap')
PLOT={
    'linear':lambda a,b,c,k,j:f'{a} - {k} * {b} + {j} * {c}',
    'after':lambda a,b,c,k,j:f'{a} + {k} * {b} - {j} * {c}',
    'abs':lambda a,b,c,k,j:f'abs({a} - {b}) + {j} * {c}',
    'floor':lambda a,b,c,k,j:f'max({a}, {b}) - {j} * {c}',
    'nested':lambda a,b,c,k,j:f'({a} - {b}) * {k} + {j} * {c}',
    'cap':lambda a,b,c,k,j:f'min({a}, {b}) + {j} * {c}',
}
VALUES={
    'linear':lambda a,b,c,k,j:a-k*b+j*c,
    'after':lambda a,b,c,k,j:a+k*b-j*c,
    'abs':lambda a,b,c,k,j:abs(a-b)+j*c,
    'floor':lambda a,b,c,k,j:max(a,b)-j*c,
    'nested':lambda a,b,c,k,j:(a-b)*k+j*c,
    'cap':lambda a,b,c,k,j:min(a,b)+j*c,
}
def instructions(op,a,b,c,k,j,w):
    first={
      'linear':(f'Start with {a}, deduct {k} times {b}',f'{a} minus ({b} times {k})'),
      'after':(f'Start with {a}, add {k} times {b}',f'{a} plus ({b} times {k})'),
      'abs':(f'Take the absolute difference of {a} and {b}',f'use the magnitude of {a} minus {b}'),
      'floor':(f'Take the larger of {a} and {b}',f'choose the higher value between {a} and {b}'),
      'nested':(f'Subtract {b} from {a} and multiply that difference by {k}',f'weight the difference between {a} and {b} by {k}, preserving the sign of {a} minus {b}'),
      'cap':(f'Take the smaller of {a} and {b}',f'choose the lower value between {a} and {b}')
    }[op][w%2]
    sign='minus' if op in ('after','floor') else 'plus'
    return f'{first}; then {sign} {j} times {c}.'
GRID=list(itertools.permutations((-13,3,19)))+list(itertools.permutations((0,-8,57)))
VALID_CALLS={'abs':(abs,1),'min':(min,2),'max':(max,2)}
BIN={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul}
def parse(text,names):
    if len(text)>800:raise ValueError
    tree=ast.parse(text.strip(),mode='eval')
    if len(list(ast.walk(tree)))>60:raise ValueError
    uses=[]
    ops=[]
    def check(n):
        if isinstance(n,ast.Name):
            uses.append(n.id)
            return lambda d:d[n.id]
        if type(n) is ast.Constant and type(n.value)is int and abs(n.value)<=1000:
            return lambda d:n.value
        if type(n) is ast.BinOp and type(n.op) in BIN:
            op=BIN[type(n.op)];ops.append(type(n.op).__name__)
            x,y=check(n.left),check(n.right);return lambda d:op(x(d),y(d))
        if type(n) is ast.UnaryOp and type(n.op) in (ast.UAdd,ast.USub):
            op=operator.neg if type(n.op)is ast.USub else operator.pos
            x=check(n.operand);return lambda d:op(x(d))
        if type(n) is ast.Call and type(n.func)is ast.Name and n.func.id in VALID_CALLS and not n.keywords:
            op,k=VALID_CALLS[n.func.id]
            if len(n.args)!=k:raise ValueError
            ops.append(n.func.id)
            xs=[check(x) for x in n.args];return lambda d:op(*(x(d) for x in xs))
        raise ValueError
    run=check(tree.body)
    return uses,ops,lambda args:run(dict(zip(names,args)))

def construct(i,split):
    rng=random.Random(SEED+i+{'fit':0,'transfer':900000,'novel':1910000,'seen':2800000}[split])
    new=split in ('transfer','novel')
    place,a,b,c=DOMAINS[rng.randrange(8,len(DOMAINS)) if new else rng.randrange(8)]
    names=tuple(rng.sample(NAMES[int(new)],3))
    args=tuple(rng.sample(names,3))
    mention=rng.sample(range(3),3)
    op=rng.choice(HELD_OP if split=='novel' else TRAIN_OP)
    k,j=rng.sample(range(2,10),2)
    alias=(1,2) if op in ('floor','cap','abs') else (0,1)
    alt=list(names)
    alt[alias[0]],alt[alias[1]]=alt[alias[1]],alt[alias[0]]
    roles=(names,tuple(alt))
    expr=[PLOT[op](*v,k,j) for v in roles]
    sources=[]
    specs=[]
    gold_arrays=[]
    for position,order in enumerate(roles):
        name_role={n:s for n,s in zip(order,(a,b,c))}
        keys=[args[idx] for idx in mention]
        spec='; '.join(f'{name_role[n]}: {n}' for n in keys)
        rule=instructions(op,a,b,c,k,j,i)
        if i%3==0 and not new: context=f'{place}. {rule}\nInputs: {spec}.'
        elif i%3==1 and not new:context=f'Input map: {spec}.\nFor {place}: {rule}'
        else:context=f'{place} work order.\n{spec}.\nCalculation: {rule}'
        prefix=f'{context}\ndef total({", ".join(args)}):\n    return'
        p=enc(prefix)
        y,z=(enc(' '+s+'\n') for s in expr)
        d=next(t for t,(x,f) in enumerate(zip(y,z)) if x!=f)
        assert 0<len(p) and max(len(y),len(z))+len(p)<=L and d+len(p)-1>=0
        good,bad=(y,z) if position==0 else (z,y)
        inputs=[tuple(dict(zip(order,values))[arg] for arg in args) for values in GRID]
        outputs=[VALUES[op](*values,k,j) for values in GRID]
        gold=expr[position];foil=expr[1-position]
        using,operators,run=parse(gold,args)
        _,_,counter=parse(foil,args)
        assert all(run(v)==g for v,g in zip(inputs,outputs))
        assert any(counter(v)!=g for v,g in zip(inputs,outputs))
        sources.append(dict(prefix=p,good=good,bad=bad,diverge=d,role_set=order,inputs=inputs,outputs=outputs,uses=using,operators=operators))
    return sources

HAS=['wiki','python','stories','cpython']
REPLAY=[np.load(PRE/f'data/train-{n}.npy',allow_pickle=False,mmap_mode='r') for n in HAS[:3]]
REPLAY.append(np.load(BIG/'cpython-train.npy',allow_pickle=False,mmap_mode='r'))
def batch(rows,n,rng,step):
    x=[];y=[];where=[]
    for g in rows:
        for z in g:
            q,t,neg,j=z['prefix'],z['good'],z['bad'],z['diverge']
            seq=q+t
            x.append(seq[:-1]+[0]*(L-len(seq)+1))
            y.append([-100]*(len(q)-1)+t+[-100]*(L-len(seq)+1))
            where.append((len(x)-1,len(q)+j-1,t[j],neg[j]))
    while len(x)<B:
        a=REPLAY[(step//3+n)%4];k=int(rng.integers(0,len(a)-L-1))
        q=np.asarray(a[k:k+L+1],dtype=np.int64).tolist()
        x.append(q[:-1]);y.append(q[1:]);n+=1
    return torch.tensor(x,device=DEVICE),torch.tensor(y,device=DEVICE),torch.tensor(where,device=DEVICE)

@torch.inference_mode()
def assess(f,panels):
    out={}
    for name,gs in panels.items():
        rows=[]
        for i in range(0,len(gs),6):
            ss=[z for g in gs[i:i+6] for z in g]
            orig=[r['prefix'] for r in ss]
            counter_prompts=[(z['prefix'],answer) for z in ss for answer in (z['good'],z['bad'])]
            t=max(len(p)+len(a)-1 for p,a in counter_prompts)
            xx=torch.tensor([(p+a[:-1]+[0]*t)[:t] for p,a in counter_prompts],device=DEVICE)
            log=forward(f,xx).float().log_softmax(-1)
            scores=[float(log[j,len(p)-1:len(p)-1+len(a)].gather(1,torch.tensor(a,device=DEVICE)[:,None]).mean())
                    for j,(p,a) in enumerate(counter_prompts)]
            del log
            cur=[p[:] for p in orig];ys=[[] for _ in cur];done=[False]*len(cur)
            for _ in range(36):
                t=max(map(len,cur))
                x=torch.tensor([p+[0]*(t-len(p)) for p in cur],device=DEVICE)
                z=forward(f,x)[torch.arange(len(cur),device=DEVICE),torch.tensor([len(p)-1 for p in cur],device=DEVICE)]
                z[:,:2]=-torch.inf
                for j,k in enumerate(z.argmax(-1).tolist()):
                    if not done[j]:
                        cur[j].append(k);ys[j].append(k)
                        done[j]='\n' in decode(ys[j])
                if all(done):break
            for j,(o,y,r) in enumerate(zip(orig,ys,ss)):
                s=decode(o+y)[len(decode(o)):].split('\n',1)[0].strip()
                rec=dict(rank=scores[2*j]>scores[2*j+1],syntax=False,names=False,role_order=False,operators=False,behavior=False,oracle=False)
                try:
                    ast.parse(s,mode='eval')
                    rec['syntax']=True
                    # Inputs were frozen in signature order. Store actual argument order separately.
                    sig=decode(o).split('def total(')[-1].split(')')[0].split(', ')
                    use,ops,run=parse(s,sig)
                    rec['names']=set(use)==set(sig)
                    rec['role_order']=use==r['uses']
                    rec['operators']=ops==r['operators']
                    rec['behavior']=rec['names'] and all(run(x)==v for x,v in zip(r['inputs'],r['outputs']))
                    if len(set(use))==3:
                        rec['oracle']=any(all(parse(s,p)[2](x)==v for x,v in zip(r['inputs'],r['outputs'])) for p in itertools.permutations(sorted(set(use))))
                except (SyntaxError,ValueError,RecursionError,KeyError):
                    pass
                rows.append(rec)
        out[name]={'n':len(rows),'pairs':len(rows)//2,**{k:[sum(z[k] for z in rows[::2]),sum(z[k] for z in rows[1::2]),sum(a[k] and b[k] for a,b in zip(rows[::2],rows[1::2]))] for k in rows[0]}}
    return out

def main():
    fit=[construct(i,'fit') for i in range(1200)]
    panels={k:[construct(i,k) for i in range(32)] for k in ('transfer','novel','seen')}
    report=dict(parameters=251781120,controls='Independent integer oracle checks on both name mappings; original and swapped briefs have identical signature, candidate expressions, arithmetic and constants.',
                metrics='Each metric is [direct, swapped, both] for matched prompt pairs; rank is assisted between two supplied candidates; generation starts after known signature and return.',
                comparisons={})
    for arm in ('base','sft','role_margin'):
        m,f=model('252M')
        elapsed=0;supervised=0;unique=set();hist=[]
        if arm!='base':
            rng=np.random.default_rng(SEED+291);opt=torch.optim.AdamW(m.parameters(),lr=5e-5,betas=(.9,.95),weight_decay=.05,fused=True)
            m.train();torch.cuda.synchronize();start=time.perf_counter()
            for step in range(1,STEPS+1):
                indices=rng.integers(len(fit),size=3)
                unique.update(map(int,indices))
                X,Y,W=batch([fit[i] for i in indices],0,rng,step)
                opt.zero_grad(set_to_none=True)
                z=forward(f,X).float()
                ce=F.cross_entropy(z.flatten(0,1),Y.flatten())
                b,p,a,n=W.T
                margin=F.softplus(1.0-z[b,p,a]+z[b,p,n]).mean()
                loss=ce+(.35 if arm=='role_margin' else 0.)*margin
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
                supervised+=int((Y!=-100).sum())
                if step%96==0:
                    hist.append(dict(step=step,ce=float(ce.detach()),margin_penalty=float(margin.detach())))
                    print(arm,step,hist[-1],flush=True)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            del opt,z,loss,ce,margin
        m.eval();s=assess(f,panels)
        ret={k:{'bits':v['bits'],'top1':v['top1']} for k,v in prediction(f).items()}
        report['comparisons'][arm]=dict(seconds=elapsed,forward_positions=B*L*STEPS if arm!='base' else 0,
             supervised_targets=supervised,unique_paired_rows=len(unique),history=hist,panels=s,retention=ret)
        print(arm,json.dumps(report['comparisons'][arm]),flush=True)
        (D/'results.json').write_text(json.dumps(report,indent=2)+'\n')
        if arm!='base':
            # Keep candidates for independent tests, never replace parent/default.
            torch.save({'model':{k:v.cpu() for k,v in m.state_dict().items()},'metrics':report['comparisons'][arm]},D/f'{arm}.pt')
        del m,f
        torch.cuda.empty_cache()
if __name__=='__main__':main()

