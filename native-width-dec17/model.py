import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self,width,dilation,expansion):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.conv=nn.Conv1d(width,width,3,groups=width,dilation=dilation)
        self.left=2*dilation
        self.channel=nn.Linear(width,width*expansion*2,bias=False)
        self.mix=nn.Linear(width*expansion,width,bias=False)
    def forward(self,x):
        h=self.norm(x)
        h=self.conv(F.pad(h.transpose(1,2),(self.left,0))).transpose(1,2)
        v,g=self.channel(h).chunk(2,dim=-1)
        return x+self.mix(v*F.silu(g))

class CedarLM(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        w=cfg['width']
        self.embed=nn.Embedding(cfg['vocab'],w)
        self.blocks=nn.ModuleList(Block(w,d,cfg['expansion']) for d in cfg['dilations'])
        self.final=nn.LayerNorm(w)
        self.apply(self._init)
        for b in self.blocks:
            nn.init.normal_(b.mix.weight,std=.025/(len(self.blocks)**.5))
    @staticmethod
    def _init(m):
        if isinstance(m,(nn.Embedding,nn.Linear)):
            nn.init.normal_(m.weight,std=.025)
    def forward(self,x):
        x=self.embed(x)
        for block in self.blocks:x=block(x)
        return F.linear(self.final(x),self.embed.weight)
