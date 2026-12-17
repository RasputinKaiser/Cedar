"""Same briefs with names swapped between vocabularies; no training or AST repair."""
import json
import torch
from fit import D, construct, assess, model, NAMES
import fit

def run():
    # construct uses the same seeded draws for both versions. The held domain,
    # wording, operations, constants and positional permutations stay fixed.
    panels={}
    original=NAMES[1][:]
    try:
        panels['unseen_names']=[construct(i,'transfer') for i in range(32)]
        fit.NAMES[1][:]=NAMES[0]
        panels['seen_names']=[construct(i,'transfer') for i in range(32)]
    finally:
        fit.NAMES[1][:]=original
    for a,b in zip(panels['unseen_names'],panels['seen_names']):
        for x,y in zip(a,b):
            assert x['inputs']==y['inputs'] and x['outputs']==y['outputs']
            assert tuple(sorted(x['role_set']))!=tuple(sorted(y['role_set']))
    results={}
    for arm in ('sft','role_margin'):
        m,f=model('252M')
        ck=torch.load(D/f'{arm}.pt',weights_only=True,map_location='cpu',mmap=True)
        m.load_state_dict(ck['model']);del ck
        results[arm]=assess(f,panels)
        print(arm,json.dumps(results[arm]),flush=True)
        del m,f
    (D/'name_transfer.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':run()

