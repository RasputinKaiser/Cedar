"""Short footprint measurement only. No checkpoint writes or useful-context claim."""
import json,time
from pathlib import Path
import torch
from torch.nn import functional as F
from train_250m import Cedar250, ROOT,sha

def main():
    path=ROOT/'run/latest.pt'
    assert sha(path)==(ROOT/'run/latest.sha256').read_text().strip()
    x=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    m=Cedar250().cuda().train()
    m.load_state_dict(x['model']); del x
    opt=torch.optim.AdamW(m.parameters(),lr=0,fused=True)
    result=[]
    for length in (512,1024,2048,4096,8192):
        free,total=torch.cuda.mem_get_info()
        if free<5*2**30:
            break
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        def step():
            opt.zero_grad(set_to_none=True)
            ids=torch.randint(2,4096,(1,length+1),device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=m(ids[:,:-1])
            F.cross_entropy(z.float().flatten(0,1),ids[:,1:].flatten()).backward()
            opt.step()
        try:
            step();torch.cuda.synchronize()
            start=time.perf_counter()
            for _ in range(3):step()
            torch.cuda.synchronize()
            sec=time.perf_counter()-start
            row=dict(context=length,seconds_per_microstep=sec/3,token_positions_per_second=3*length/sec,
                     peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                     peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        except torch.cuda.OutOfMemoryError:
            result.append(dict(context=length,status='oom'))
            break
        result.append(row);print(json.dumps(row),flush=True)
    report=dict(gpu=torch.cuda.get_device_name(),microbatch=1,accumulation=1,
                mode="BF16 autocast; FP32 model and fused AdamW state; LR zero. Random input; warmup then three steps. Memory/timing only.",
                measurements=result)
    (Path(__file__).resolve().parent/'context-footprint.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()

