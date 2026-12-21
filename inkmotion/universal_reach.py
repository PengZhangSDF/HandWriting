# SPDX-License-Identifier: AGPL-3.0-only
"""Position and direction of projecting strokes in two independent public folds."""
from functools import lru_cache
import torch
from torch.nn import functional as F
from .universal_path import stations
VISIBLE=8*6+6
DYNAMIC=8*6+6
DIM=VISIBLE+DYNAMIC


@lru_cache(4)
def axes(device):
    a=torch.arange(8,device=device)*torch.pi/4
    return torch.stack([a.cos(),a.sin()])


@lru_cache(4)
def bins(device):
    d=torch.arange(48,device=device).float()-23.5
    y,x=torch.meshgrid(d,d,indexing='ij')
    return ((torch.stack([x,y],2).reshape(-1,2)@axes(device)).T+33.5).round().long().clamp(0,67)


def visible(images):
    """Directional ink quantiles, independent of any assumed stroke order."""
    im=images.float()
    im=im/im.amax((1,2),keepdim=True).clamp_min(1.e-5)
    w=im.flatten(1)
    proj=im.new_zeros(len(w),8,68)
    proj.scatter_add_(2,bins(im.device)[None].expand(len(w),-1,-1),w[:,None].expand(-1,8,-1))
    cdf=proj.cumsum(2)/w.sum(1)[:,None,None].clamp_min(.01)
    q=im.new_tensor([.50,.75,.88,.96,.994]).expand(len(im),8,-1).contiguous()
    median,core,shoulder,edge,tip=torch.searchsorted(cdf.contiguous(),q).float().unbind(2)
    size=(core+core.roll(4,1)-67).mean(1,keepdim=True).clamp_min(4.)
    # Scale is set by central ink, so a single long mark remains observable.
    fields=[(median-33.5)/18,(core-median)/18,(shoulder-core)/size,
            (edge-shoulder)/size,(tip-shoulder)/size,(tip-median)/size]
    for v in (.18,.46):
        mask=(im>v).float()[:,None]
        area=mask.sum((2,3))
        vertices=F.max_pool2d(mask,2,1,1).sum((2,3))
        sides=F.max_pool2d(mask,(1,2),1,(0,1)).sum((2,3))+F.max_pool2d(mask,(2,1),1,(1,0)).sum((2,3))
        fields.extend([vertices+area-sides,(sides-2*area)/100,area/size.square()])
    return torch.cat(fields,1)


def directed(p):
    """Measure contact starts, exits and continuous long runs on equal terms."""
    xy,k,arc,total=stations(p,160)
    pos=xy-xy.mean(1,keepdim=True)
    unit=pos.norm(dim=2).median(1).values.clamp_min(6.)[:,None,None]
    axis=axes(p.device)
    radial=(pos/unit)@axis
    first=F.pad(k[:,1:]!=k[:,:-1],(1,0),value=True)
    last=F.pad(first[:,1:],(0,1),value=True)
    fields=[(radial*s[:,:,None]).amax(1) for s in (first,last)]
    f=torch.arange(xy.size(1),device=p.device)[None]
    delta=xy.roll(-1,1)-xy
    chord=F.normalize(delta,dim=2)
    direction=(chord@axis).clamp_min(0).pow(6)
    fields.append((direction*(~last)[:,:,None]).mean(1))
    turns=[]
    for radius in [4.,13.]:
        step=(radius*xy.size(1)/total.clamp_min(.1)).round().long().clamp(1,159)
        end=(f+step).clamp_max(159)
        start=(f-step).clamp_min(0)
        ok=(k.gather(1,end)==k)&(k.gather(1,start)==k)&(f>=step)&(f+step<160)
        before=xy-xy.gather(1,start[:,:,None].expand(-1,-1,2))
        after=xy.gather(1,end[:,:,None].expand(-1,-1,2))-xy
        dot=(F.normalize(before,dim=2)*F.normalize(after,dim=2)).sum(2).clamp(-1,1)
        turns.extend([((1-dot)*ok).mean(1),((dot<.25)&ok).float().mean(1)])
        vector=after+before
        straight=(vector.norm(dim=2)/(arc.gather(1,end)-arc.gather(1,start)).clamp_min(.1)).clamp(0,1)
        aligned=(F.normalize(vector,dim=2)@axis).clamp_min(0).pow(6)*(straight.pow(4)*ok)[:,:,None]
        fields.append(aligned.mean(1))
        if radius==13.:
            fields.append((aligned*radial.clamp_min(0)).amax(1))
    return torch.cat([*fields,torch.stack([(p[:,:,2]<0).float().sum(1),total[:,0]/100,*turns],1)],1)


def normalize(values):
    floor=values.new_tensor([.036]*48+[.5,.05,.06]*2+[.12]*16+[.01]*24+[.08]*8+
                            [.6,.09,.015,.01,.015,.01])
    mu=values.mean(0)
    sd=values.std(0,unbiased=False).clamp_min(floor)
    return ((values-mu)/sd).clamp(-4,4),mu,sd
