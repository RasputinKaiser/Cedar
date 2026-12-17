"""Smoke-check native fused AdamW state precision on the actual Cedar host."""
import json
from pathlib import Path
import torch
from torch.optim import _functional as of
def test(dtype):
    p=torch.ones(32,device="cuda",dtype=torch.float32)
    grad=torch.full_like(p,.01)
    m=torch.zeros_like(p,dtype=dtype)
    v=torch.zeros_like(p,dtype=dtype)
    step=torch.zeros((),device="cuda",dtype=torch.float32)
    try:
        of.adamw([p],[grad],[m],[v],[],[step],fused=True,amsgrad=False,beta1=.9,beta2=.95,lr=1.e-3,weight_decay=.0,eps=1.e-8,maximize=False)
        torch.cuda.synchronize()
        return dict(supported_on_this_host=True,updated=bool((p!=1).all()),moment_dtype=str(m.dtype))
    except RuntimeError as e:
        return dict(supported_on_this_host=False,error=str(e))
def main():
    r=dict(torch=torch.__version__,device=torch.cuda.get_device_name(),parameter_and_gradient_dtype='float32',
           fp32_moment=test(torch.float32),bf16_moment=test(torch.bfloat16),
           scope='One native functional fused step; not a test of bitsandbytes, foreach fallback, or algorithm quality.')
    (Path(__file__).resolve().parent/'adamw-state-dtype.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r))
if __name__=='__main__':main()

