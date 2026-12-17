"""Paired uncertainty for held code. Cluster resampling by original source document."""
import json,math
import numpy as np
import torch
from torch.nn import functional as F
from continuation import D,WIDTH,DEVICE,forward,model,sha,report

@torch.inference_mode()
def run():
    expected=json.loads((D/'held-result.json').read_text())
    a=D/'held/held.npy';b=D/'held/held-documents.jsonl'
    assert sha(a)==report['stats']['held']['tokens_file_sha256']
    assert sha(b)==report['stats']['held']['docs_file_sha256']
    arr=np.load(a,mmap_mode='r',allow_pickle=False)
    K=json.loads((D/'comparison.json').read_text())
    rng=np.random.default_rng(7193745)
    groups={}
    for i,v in enumerate(b.read_text().splitlines()):
        r=json.loads(v)
        groups.setdefault(r['package'],[]).extend((r['offset']+off,i) for off in range(0,r['token_count']-WIDTH,WIDTH+1))
    focus={}
    for k,g in groups.items():
        ii=rng.choice(len(g),size=min(64,len(g)),replace=False)
        focus[k]=([g[j][0] for j in ii],[g[j][1] for j in ii])
    m,f=model('252M')
    loss={}
    for arm in ('base','replay','fresh'):
        if arm!='base':
            path=D/f'{arm}-weights.pt'
            assert sha(path)==K['arms'][arm]['sha256']
            state=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
            m.load_state_dict(state['model']);del state
        vals={}
        for k,(windows,docs) in focus.items():
            w=np.asarray([arr[i:i+WIDTH+1] for i in windows],dtype=np.int64)
            seq=[]
            for batch in range(0,len(w),4):
                q=torch.tensor(w[batch:batch+4],device=DEVICE)
                z=forward(f,q[:,:-1])[:,128:].float()
                n=F.cross_entropy(z.transpose(1,2),q[:,129:],reduction='none').double()
                seq.extend((n.mean(1)/math.log(2)).cpu().tolist())
            assert abs(np.mean(seq)-expected[arm][k]['bits'])<1e-6
            vals[k]=np.array(seq)
        loss[arm]=vals
    summary={}
    for k,(_,docs) in focus.items():
        result={}
        docids=np.array(sorted(set(docs)))
        idx={d:[i for i,v in enumerate(docs) if v==d] for d in docids}
        for ref in ('base','replay'):
            delta=loss['fresh'][k]-loss[ref][k]
            vals=np.array([delta[idx[d]].sum() for d in docids])
            counts=np.array([len(idx[d]) for d in docids])
            draw=np.random.default_rng(378111).integers(0,len(docids),size=(4096,len(docids)))
            ci=np.quantile(vals[draw].sum(1)/counts[draw].sum(1),[.025,.975]).tolist()
            result['fresh_minus_'+ref]=dict(delta_bpt=float(delta.mean()),cluster_ci95=ci)
        summary[k]=dict(windows=len(docs),documents=len(docids),contrasts=result)
    res=dict(notes='Paired doc-cluster bootstrap on the fixed sampled windows. These intervals describe held-source sampling uncertainty, not random-seed or real coding uncertainty; lower BPT is better.',
             held=summary)
    (D/'held-paired.json').write_text(json.dumps(res,indent=2)+'\n')
    print(json.dumps(res))
if __name__=='__main__':run()

