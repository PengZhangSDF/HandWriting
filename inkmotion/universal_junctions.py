# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-character prediction of where the pen joins, leaves or re-enters.

Use spatial histograms of lifts, down events, long uninterrupted motion
and the ink crossing each region. Compare against other hands writing
the same glyph. Retain geometry in a separate per-component branch.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .universal_structure import description,roles,measure,D
from .universal_path import stations
N=5
OPTIC=N*N+20
SIZE=OPTIC+N*N*6


def grid(xy,mass):
    q=(xy+48)*(N/96)-.5
    k=q.floor().long()
    u=q-k
    out=mass.new_zeros(len(q),N*N,mass.shape[-1])
    for dx,dy in ((0,0),(0,1),(1,0),(1,1)):
        wt=(1-(u[:,:,0]-dx).abs())*(1-(u[:,:,1]-dy).abs())
        idx=(k[:,:,0]+dx).clamp(0,N-1)+(k[:,:,1]+dy).clamp(0,N-1)*N
        out.scatter_add_(1,idx[:,:,None].expand_as(mass),mass*wt[:,:,None])
    return out.transpose(1,2).flatten(1)


def trace(p):
    x,t=p[:,:,:2],p[:,:,2]
    first=(t!=0)&F.pad(t[:,:-1]<=0,(1,0),value=True)
    last=t<0
    lifts=grid(x,torch.stack([first,last],2).float())
    xy,number,arc,extent=stations(p,128)
    # Require continuity across a full window. No interpolation over a lift.
    step=(10*128/extent.clamp_min(1)).round().long().clamp(1,63)
    j=torch.arange(128,device=p.device)[None]
    i=(j-step).clamp_min(0)
    k=(j+step).clamp_max(127)
    start=xy.gather(1,i[:,:,None].expand(-1,-1,2))
    end=xy.gather(1,k[:,:,None].expand(-1,-1,2))
    valid=(number.gather(1,i)==number.gather(1,k))&(j>=step)&(j+step<128)
    v=F.normalize(xy-start,dim=2)
    w=F.normalize(end-xy,dim=2)
    direction=F.normalize(end-start,dim=2)
    bend=1-(v*w).sum(2)
    mass=torch.cat([valid[:,:,None],bend[:,:,None],direction],2)*valid[:,:,None]
    cross=grid(xy,mass*extent[:,:,None]/1280)
    return torch.cat([lifts,cross],1)


def image(c,im):
    a=im.float()
    ink=F.adaptive_avg_pool2d(a[:,None],(N,N)).flatten(1)
    ink=ink/ink.mean(1,keepdim=True).clamp_min(.001)
    spatial=measure(c,im)[:,:4*D].reshape(len(im),4,D)[:,:,:5]
    return torch.cat([ink,spatial.flatten(1)],1)


def normalize(x):
    mean=x.mean(0)
    floor=x.new_tensor([.12]*(N*N)+[.025,.035,.035,.019,.019]*4+[.09]*(N*N*6))
    std=x.std(0,unbiased=False).clamp_min(floor)
    return ((x-mean)/std).clamp(-3.5,3.5),mean,std


class Junctions(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.form=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,48),nn.LayerNorm(48))
        self.key=nn.Linear(48,48)
        self.query=nn.Linear(48,48)
        self.value=nn.Sequential(nn.Linear(48+SIZE+1,256),nn.SiLU(),nn.Linear(256,192))
        self.out=nn.Sequential(nn.Linear(192+SIZE+48+1,384),nn.SiLU(),nn.Dropout(.1),
                               nn.Linear(384,256),nn.SiLU(),nn.Linear(256,SIZE))

    def forward(self,source,target,values,online,match,valid):
        x=self.form(source)
        q=self.form(target)
        b,n=source.shape[:2]
        logits=(self.key(x).reshape(b,n,4,12)*self.query(q).reshape(b,1,4,12)).sum(3)/12**.5
        logits=logits+match[:,:,None]*x.new_tensor([0.,0.,1.5,3.5])
        w=logits.masked_fill(~valid[:,:,None],-1.e5).softmax(1)
        visible=torch.cat([values[:,:,:OPTIC],values[:,:,OPTIC:]*online[:,:,None]],2)
        z=self.value(torch.cat([x,visible,online[:,None].expand(-1,n,1)],2)).reshape(b,n,4,48)
        ctx=(w[:,:,:,None]*z).sum(1).flatten(1)
        mean=(visible*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        return self.out(torch.cat([q,mean,ctx,online],1))
