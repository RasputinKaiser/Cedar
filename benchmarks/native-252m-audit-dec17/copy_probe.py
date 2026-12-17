"""Frozen behavioral probe for arbitrary symbol copying, not a head identification test."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'native-252m-sft-dec17'))
from frozen_eval_defs import model,forward,DEVICE

def cases(gap,k,n=120):
    rng=np.random.default_rng(2314970+gap*7+k)
    rows=[];choices=[];gold=[]
    for _ in range(n):
        s=rng.choice(np.arange(80,2400),gap+2*k+2,replace=False).tolist()
        key,foil=s[:k],s[k:2*k]
        a,b=s[-2:]
        pad=s[2*k:-2]
        assert len(pad)==gap
        order=int(rng.integers(0,2))
        for swap in (0,1):
            y,z=(a,b) if not swap else (b,a)
            pair=key+[y]+foil+[z] if not order else foil+[z]+key+[y]
            rows.append(pair+pad+key)
            choices.append([a,b]);gold.append(swap)
    return rows,choices,gold

@torch.inference_mode()
def scores(fn,rows,choices):
    diffs=[];full=[]
    for i in range(0,len(rows),12):
        ids=torch.tensor(rows[i:i+12],device=DEVICE)
        z=forward(fn,ids)[:,-1].float()
        sel=torch.tensor(choices[i:i+12],device=DEVICE)
        p=z.gather(1,sel)
        diffs.extend((p[:,0]-p[:,1]).cpu().tolist())
        full.extend(z.argmax(-1).cpu().tolist())
    return np.asarray(diffs),full

def summary(diffs,full,choices,gold):
    truth=diffs*np.where(np.asarray(gold)==0,1,-1)
    paired=truth.reshape(-1,2)
    # With the assignments swapped, a context-independent two-choice guess gets
    # exactly one right (unless a tie) and never gets both.
    rng=np.random.default_rng(907)
    effects=paired.mean(axis=1)
    boot=effects[rng.integers(0,len(effects),(4096,len(effects)))].mean(axis=1)
    return dict(n=len(truth),correct=int((truth>0).sum()),ties=int((truth==0).sum()),
                both_correct=int((paired>0).all(axis=1).sum()),pairs=len(paired),
                full_vocab_top1=sum(v==opts[g] for v,opts,g in zip(full,choices,gold)),
                mean_logit_advantage=float(effects.mean()),
                paired_bootstrap95_mean_margin=[float(x) for x in np.quantile(boot,[.025,.975])])

def main():
    panels={(gap,k):cases(gap,k) for gap in (8,48,144,320) for k in (1,3)}
    report={}
    for label in ('7M','252M'):
        m,fn=model(label)
        for mode in (('intact','no_attention') if label=='252M' else ('intact',)):
            hooks=[]
            if mode=='no_attention':
                hooks=[b.attn.register_forward_hook(lambda _,x,y:x[0]) for b in m.blocks if b.attn is not None]
            try:
                report[label+'-'+mode]={}
                for (gap,k),(rows,choice,gold) in panels.items():
                    raw,full=scores(fn,rows,choice)
                    stat=summary(raw,full,choice,gold)
                    report[label+'-'+mode][f'gap{gap}_key{k}']=stat
                    print(label,mode,gap,k,stat,flush=True)
            finally:
                for hook in hooks:hook.remove()
        del m,fn
    result=dict(note="Counterfactual token assignments; gap is filler length, actual lookup distance also includes key/foil tokens. All-attention bypass is coarse; results do not identify individual heads or training transitions.",panels=report)
    (D/'copy-probe.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()

