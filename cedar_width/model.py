"""Portable native Cedar width-pair architecture (no weights or tokenizer included).

Same model classes and parameter formula as the December 21 checkpoint code.
The inspection entry point allocates on the meta device and writes no artifacts.
"""
import json, math
import torch
from torch import nn
from torch.nn import functional as F

WIDTHS=(1024,1472)
VOCAB=4096
ATTN=(2,5,8,12,17)
LAYERS=18
HEAD=64
E=4
CONTEXT=512
SEED=421401

class Attention(nn.Module):
 def __init__(self,w):
  super().__init__();assert w%HEAD==0
  self.heads=w//HEAD
  self.norm=nn.LayerNorm(w)
  self.qkv=nn.Linear(w,3*w,bias=False)
  self.out=nn.Linear(w,w,bias=False)
  self.register_buffer('freq',1/10000**(torch.arange(0,HEAD,2,dtype=torch.float32)/HEAD),persistent=False)
 @staticmethod
 def rope(x,c,s):
  u,v=x[...,::2],x[...,1::2]
  return torch.stack((u*c-v*s,u*s+v*c),dim=-1).flatten(-2)
 def forward(self,x):
  b,t,w=x.shape
  q,k,v=self.qkv(self.norm(x)).view(b,t,3,self.heads,HEAD).permute(2,0,3,1,4).unbind(0)
  angle=torch.arange(t,device=x.device,dtype=torch.float32)[:,None]*self.freq.float()
  c,s=angle.cos().to(q.dtype),angle.sin().to(q.dtype)
  a=F.scaled_dot_product_attention(self.rope(q,c,s),self.rope(k,c,s),v,is_causal=True)
  return x+self.out(a.transpose(1,2).contiguous().view(b,t,w))

class Block(nn.Module):
 def __init__(self,w,i):
  super().__init__()
  dilation=2**(i%6);self.left=2*dilation
  self.l=nn.LayerNorm(w);self.depth=nn.Conv1d(w,w,3,groups=w,dilation=dilation)
  self.u=nn.Linear(w,2*E*w,bias=False);self.d=nn.Linear(E*w,w,bias=False)
  self.attn=Attention(w) if i in ATTN else None
 def forward(self,x):
  z=self.depth(F.pad(self.l(x).transpose(1,2),(self.left,0))).transpose(1,2)
  a,b=self.u(z).chunk(2,dim=-1)
  x=x+self.d(a*F.silu(b))
  return self.attn(x) if self.attn is not None else x

class CedarWidth(nn.Module):
 def __init__(self,w):
  super().__init__()
  if w not in WIDTHS:raise ValueError(w)
  self.embed=nn.Embedding(VOCAB,w)
  self.blocks=nn.ModuleList([Block(w,i) for i in range(LAYERS)])
  self.final=nn.LayerNorm(w)
  self.apply(self.init)
  for block in self.blocks:
   nn.init.normal_(block.d.weight,0,.02/math.sqrt(2*LAYERS))
   if block.attn is not None:nn.init.normal_(block.attn.out.weight,0,.02/math.sqrt(2*(LAYERS+len(ATTN))))
 @staticmethod
 def init(m):
  if isinstance(m,(nn.Linear,nn.Embedding)):nn.init.normal_(m.weight,0,.02)
 def forward(self,x):
  if x.ndim!=2 or not 1<=x.shape[1]<=CONTEXT:raise ValueError(x.shape)
  q=self.embed(x)
  for m in self.blocks:q=m(q)
  return F.linear(self.final(q),self.embed.weight)

def formula(w):
 return VOCAB*w+LAYERS*(3*E*w*w+6*w)+len(ATTN)*(4*w*w+2*w)+2*w


def inspect():
    with torch.device("meta"):
        counts=[sum(t.numel() for t in CedarWidth(w).parameters()) for w in WIDTHS]
    assert counts == [formula(w) for w in WIDTHS] == [251781120,517566976]
    return {"widths": list(WIDTHS), "parameters": counts, "vocab": VOCAB,
            "context": CONTEXT, "convolution_blocks": LAYERS,
            "attention_block_indices": list(ATTN), "head_dim": HEAD,
            "heads": [w//HEAD for w in WIDTHS], "expansion": E,
            "scope": "architecture only; no fit or inference benchmark"}

if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
