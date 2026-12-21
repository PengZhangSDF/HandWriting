# SPDX-License-Identifier: AGPL-3.0-only
"""Recover pen lifts and bends near contact ends from static evidence.

Targets come from recorded contact sequences. The regressor compares a
character image with its public mean and learns a residual in units of
the same-character population spread. The glyph and hand IDs are absent.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .universal_train import layer,Residual
FLOOR=[.7,.09,.11,.08,.07,.07]


def measures(p):
    """Resample each tail at fixed distances, counting only in-contact edges."""
    xy,t=p[:,:,:2],p[:,:,2]
    d=(xy.roll(-1,1)-xy)*(t>0)[:,:,None]
    length=d.norm(dim=2)
    total=length.cumsum(1)
    start=total-length
    base=(start*F.pad(t[:,:-1]<=0,(1,0),value=True)).cummax(1).values
    end=t<0
    count=end.sum(1).float()
    arc=total-base
    def at(step):
        u=torch.maximum(total-step,base)
        j=torch.searchsorted(total.contiguous(),u.contiguous(),right=True).clamp_max(total.size(1)-1)
        ratio=(u-start.gather(1,j))/length.gather(1,j).clamp_min(.001)
        ix=j[:,:,None].expand(-1,-1,2)
        return xy.gather(1,ix)+d.gather(1,ix)*ratio[:,:,None]
    near=at(5)
    far=at(15)
    before=F.normalize(near-far,dim=2)
    after=F.normalize(xy-near,dim=2)
    turn=(before*after).sum(2).clamp(-1,1)
    usable=end&(arc>=15)
    n=usable.sum(1).clamp_min(1.)
    reversal=(1-turn)*.5
    hooks=usable&(turn<.25)
    first=F.pad(end[:,:-1].long().cumsum(1),(1,0))==0
    fraction=(length*first).sum(1)/total[:,-1].clamp_min(1.)
    return torch.stack([count,fraction,(reversal*usable).sum(1)/n,
                        (hooks&(after[:,:,1]<-.25)).sum(1)/n,
                        (hooks&(after[:,:,0]<-.25)).sum(1)/n,
                        (end&(arc<11)).sum(1)/count.clamp_min(1.)],1)


def unit(x):
    mean=x.mean(0)
    sd=x.std(0,unbiased=False).clamp_min(x.new_tensor(FLOOR))
    return ((x-mean)/sd).clamp(-3,3),mean,sd


class Caps(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(layer(2,24),Residual(24),layer(24,48,2),Residual(48),
                                layer(48,72,2),Residual(72),Residual(72))
        self.out=nn.Sequential(nn.Linear(144,96),nn.SiLU(),nn.Linear(96,len(FLOOR)))

    def forward(self,x,ref):
        def norm(a):
            return a/a.amax((2,3),keepdim=True).clamp_min(.01)
        u=self.stem(torch.cat([norm(x),norm(ref)],1)).float()
        return self.out(torch.cat([u.mean((2,3)),u.square().mean((2,3))],1)).float()
