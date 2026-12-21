# SPDX-License-Identifier: AGPL-3.0-only
"""Train a conditional trajectory distribution from anonymous reference glyphs."""
import numpy as np
import torch
from torch import nn
from .universal_path import VISION, TRAJECTORY
from . import parts
from handwriting.pen import pen_model as pm

SIZE=VISION+TRAJECTORY


def typography(c):
    """Only structural roles and orientation, never a learned glyph ID."""
    q=pm.shape(c)
    n=len(q)
    d=q[:,1:]-q[:,:-1]
    a=np.arctan2(d[:,:,1],d[:,:,0])
    length=np.linalg.norm(d,axis=2)
    h=np.arange(8)*np.pi/4
    align=np.maximum(np.cos(a[:,:,None]-h),0)**6
    density=(align*length[:,:,None]).sum((0,1))/max(1.,length.sum())
    stretch=(align.mean(1)*length.sum(1)[:,None]).max(0)/65.
    op,_=parts.layout(c)
    sym=np.asarray([op==s for s in parts.OPS],dtype='f')
    return np.r_[sym,n/12,length.sum()/360,density*3.,stretch].astype('f')


def kin(c):
    return set((k,s[:1]) for k,s,n in parts.parts(c) if s and len(s)<3)


class Evidence(nn.Module):
    """Estimate a new glyph's joint motion profile from other characters.

    Four attention heads group the reference examples by the target structure.
    The output is a distribution around the hand's tendencies for this glyph,
    not the unconditional average for that glyph.
    """
    def __init__(self,dim):
        super().__init__()
        self.geom=nn.Sequential(nn.Linear(dim,80),nn.SiLU(),nn.Linear(80,64))
        self.query=nn.Linear(64,64)
        self.key=nn.Linear(64,64)
        self.value=nn.Sequential(nn.Linear(64+SIZE+1,160),nn.SiLU(),nn.Linear(160,128))
        self.out=nn.Sequential(nn.Linear(128+64+SIZE+1,384),nn.SiLU(),nn.Dropout(.08),
                               nn.Linear(384,256),nn.SiLU(),nn.Linear(256,2*SIZE))

    def forward(self,observations,structure,query,similar,valid,mode):
        n=len(observations)
        visible=torch.cat([observations[:,:,:VISION],observations[:,:,VISION:]*mode[:,None]],2)
        h=self.geom(structure)
        q=self.geom(query)
        v=self.value(torch.cat([h,visible,mode[:,None].expand(-1,h.size(1),1)],2))
        k=self.key(h).view(n,-1,4,16)
        logits=(k*self.query(q).view(n,1,4,16)).sum(3)/4.
        # Give two heads access to related components in the same position.
        logits=logits+similar[:,:,None]*logits.new_tensor([0.,0.,1.,2.])
        weights=logits.float().masked_fill(~valid[:,:,None],-1.e4).softmax(1)
        ctx=(weights[:,:,:,None]*v.view(n,-1,4,32)).sum(1).flatten(1)
        avg=(visible*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        z=self.out(torch.cat([q,ctx,avg,mode],1)).float()
        delta,spread=z.chunk(2,1)
        return delta+.5*avg,spread.clamp(-1.4,.65)
