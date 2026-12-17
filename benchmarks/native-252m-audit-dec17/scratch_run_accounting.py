"""Exact sampler replay and architecture accounting for the frozen scratch run."""
import json,math
from pathlib import Path
import numpy as np
import torch
from train_250m import Cedar250, ROOT, PRE, B, T, ACC, TARGET, SEED, sha

def main():
    manifest=json.loads((ROOT/'run/manifest.json').read_text())
    p=ROOT/'run/latest.pt'
    assert sha(p)==(ROOT/'run/latest.sha256').read_text().strip()
    state=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
    assert state['step']==TARGET and state['manifest']==manifest
    arrays=manifest['data_positions']
    rng=np.random.default_rng(SEED+71)
    domains=list(arrays)
    delta={k:np.zeros(n+1,dtype=np.int32) for k,n in arrays.items()}
    draws=dict.fromkeys(domains,0)
    for _ in range(TARGET*ACC):
        key=domains[int(rng.choice(4,p=(.24,.31,.25,.20)))]
        starts=rng.integers(0,arrays[key]-T-1,B)+1
        for s in starts:
            delta[key][s]+=1;delta[key][s+T]-=1
        draws[key]+=B*T
    assert state['rng']==rng.bit_generator.state
    assert sum(draws.values())==manifest['budget_positions']
    data={}
    for key,n in arrays.items():
        c=delta[key].cumsum()
        covered=int(np.count_nonzero(c))
        assert int(c.sum())==draws[key]
        data[key]=dict(source_positions=n,positions_seen=covered,target_exposures=draws[key],
                       exposures_per_source_position=draws[key]/n,coverage=covered/n)
    with torch.device('meta'):
        model=Cedar250()
    params=dict.fromkeys(['embedding_tied','depthwise_causal_conv','gated_projection','attention_projection','normalization'],0)
    for k,p in model.named_parameters():
        group=('embedding_tied' if k=='embed.weight' else 'depthwise_causal_conv' if '.depth.' in k else
               'attention_projection' if '.attn.qkv.' in k or '.attn.out.' in k else
               'gated_projection' if '.u.' in k or '.d.' in k else 'normalization')
        params[group]+=p.numel()
        assert state['model'][k].shape==p.shape
    n=sum(params.values())
    assert n==manifest['parameters']
    seen=sum(v['positions_seen'] for v in data.values())
    total=sum(draws.values())
    dense=n-params['normalization']-params['depthwise_causal_conv']
    # Approximation: dense projections plus ideal triangular causal attention matmuls.
    # Excludes normalization, gating, conv, non-matmul costs, and implementation overhead.
    width=1024
    attn_layers=5
    dense_flop=6*dense
    attn_flop=6*width*attn_layers*(T+1)
    report=dict(parameters=params,total_parameters=n,
     samples=data,total_target_exposures=total,distinct_sampled_positions=seen,
     corpus_positions=sum(arrays.values()),exposures_per_parameter=total/n,distinct_positions_per_parameter=seen/n,
     fit_seconds=state['seconds'],training_positions_per_second=total/state['seconds'],
     estimated_projected_tflops_per_second=(dense_flop+attn_flop)*total/state['seconds']/1e12,
     notes=['Distinct sampled target positions do not imply distinct text or vocabulary tokens.',
       'Data replay matches final stored RNG. Overlapping windows do not constitute sequential epochs.',
       'FLOP rate is a modeled arithmetic estimate, not GPU counters or measured hardware utilization.'])
    out=Path(__file__).resolve().parent/'scratch-run-accounting.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
if __name__=='__main__':
    main()

