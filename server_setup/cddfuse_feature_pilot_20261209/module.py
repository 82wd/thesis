"""Capacity-matched feature adaptation; CDDFuse-inspired, not its architecture."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, channels=768, hidden=32, small_output=False):
        super().__init__()
        self.down=nn.Conv2d(channels,hidden,1)
        self.local=nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden)
        self.up=nn.Conv2d(hidden,channels,1)
        self.act=nn.GELU()
        nn.init.normal_(self.up.weight,std=.001 if small_output else 0.)
        nn.init.zeros_(self.up.bias)

    def forward(self,x):return self.up(self.act(self.local(self.act(self.down(x)))))


class Adapter(nn.Module):
    def __init__(self,kind,channels=768,hidden=32):
        super().__init__();assert kind in ['ordinary','split','correlation']
        self.kind=kind
        self.b=Block(channels,hidden,True);self.d=Block(channels,hidden,True)
        self.fb=Block(channels,hidden);self.fd=Block(channels,hidden)

    def decompose(self,x):return .5*x+.1*self.b(x),.5*x+.1*self.d(x)

    def forward(self,r,t):
        br,dr=self.decompose(r);bt,dt=self.decompose(t)
        bs=br+bt;ds=dr+dt;f=bs+ds
        u,v=(.5*f,.5*f) if self.kind=='ordinary' else (bs,ds)
        return f+.1*(self.fb(u)+self.fd(v)),(br,dr,bt,dt)


def correlation(a,b):
    a=a.flatten(2);b=b.flatten(2)
    a=a-a.mean(-1,keepdim=True);b=b-b.mean(-1,keepdim=True)
    numerator=(a*b).sum(-1)
    denominator=((a.square().sum(-1)+1e-8)*(b.square().sum(-1)+1e-8)).sqrt()
    return (numerator/denominator).mean()


def auxiliary(parts,r,t):
    br,dr,bt,dt=parts
    rec=((br+dr-r).square().mean()/r.square().mean().clamp_min(1e-8)+
         (bt+dt-t).square().mean()/t.square().mean().clamp_min(1e-8))/2
    cb=correlation(br,bt);cd=correlation(dr,dt)
    return rec,cd.square()/(cb+1.01),cb,cd
