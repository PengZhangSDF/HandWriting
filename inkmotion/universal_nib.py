# SPDX-License-Identifier: AGPL-3.0-only
"""Infer turn-specific line mass or measured tablet dynamics from local context."""
from __future__ import annotations
import numpy as np
import torch
from . import brush,geometry as geo
from .universal import tensor,graphic
from handwriting.pen import pencil_dynamics as pd


def key(x):
    # Orientation, contact progress, entry and exit, and change of direction
    # at three distances. No pen identity or absolute character position.
    return np.column_stack([x[:,2:3],np.log1p(x[:,3:4]),x[:,4:10],x[:,10:22]]).astype('f')


def memory(examples,model,book):
    dynamic=examples[0].lines is not None
    records=[]
    sizes=[]
    for item in examples:
        if dynamic:
            if item.sensors is None:
                continue
            for (q,x),p,values in zip(geo.directed_features(item.lines,.9),item.lines,item.sensors,strict=True):
                if len(p)<3:
                    continue
                a=pd.arc(p)
                grid=np.linspace(0,a[-1],len(q))
                ok=(grid<=a[-2])&(grid<a[-1])
                # The lift is not a zero pressure observation.
                if not ok.any():
                    continue
                measured=np.column_stack([np.interp(grid[ok],a[:-1],v[:-1]) for v in values.T])
                records.append(np.column_stack([key(x[ok]),np.ones(ok.sum()),measured]))
        elif item.full_photo is not None:
            bank=model.bank(item.label,book)
            q=graphic(tensor(item.image[None,None])/255.)
            r=graphic(tensor(bank['images'][:,None])/255.)
            scores,ids=(q@r.T)[0].topk(min(3,len(r)))
            sample=brush.sections(item.full_photo,bank['points'][ids.cpu().numpy()],scores.cpu().numpy())
            if sample is None:
                continue
            x,ratio,w,size=sample
            records.append(np.column_stack([key(x),w,ratio.clip(.15,2.8)]))
            sizes.append(size)
    if not records:
        return None
    a=np.vstack(records)
    ix=np.linspace(0,len(a)-1,min(7500,len(a)),dtype=int)
    return dict(data=tensor(a[ix]),width=None if dynamic else float(np.clip(np.median(sizes),.7,4.)))


def sample(memory,lines):
    table=memory['data']
    target=tensor(np.vstack([key(x) for p,x in geo.directed_features(lines,.9)]))
    k=target.size(1)
    d,ix=torch.cdist(target,table[:,:k]).topk(min(36,len(table)),largest=False)
    # Match a distribution of nearby contexts while retaining real turn sites.
    scale=d[:,-1:].clamp_min(.3)
    w=torch.exp(-2*(d/scale).square())*table[ix,k]
    w=w/w.sum(1,keepdim=True).clamp_min(.001)
    local=(table[ix,k+1:]*w[:,:,None]).sum(1)
    confidence=torch.exp(-.5*d[:,0].square())
    return local.cpu().numpy(),confidence.cpu().numpy()


def photo_accents(memory,lines,base):
    """Match the spread of measured widths within phases of the contact.

    Mean nearest-neighbour widths blur brief attacks. Estimate robust local
    contrast and relative phase thickness only when supported by sections.
    Never infer timing or absolute force from these optical measurements.
    """
    table=memory['data'].cpu().numpy()
    source=table[:,:-2]
    mass=table[:,-2]
    ratio=table[:,-1]
    query=np.vstack([key(x) for _,x in geo.directed_features(lines,.9)])
    if len(source)<32 or len(query)!=len(base):
        return base
    def phase(x):
        # Columns 2 and 5 indicate proximity to first/last contact. The
        # central dot products describe local changes of heading.
        use=(x[:,2]>.08)|(x[:,5]>.08)
        return np.where(use,np.where(x[:,2]>=x[:,5],0,1),
                        np.where(x[:,10]<.5,2,3))
    types=phase(source)
    desired=phase(query)
    widths=base.copy()
    for j in range(4):
        use=(types==j)&(mass>.12)
        take=desired==j
        if use.sum()<16 or not take.any():
            continue
        y=ratio[use]
        w=mass[use]
        optical=brush.weighted_median(y,w)*memory['width']
        spread=brush.weighted_median(np.abs(y*memory['width']-optical),w)
        median=np.median(base[take])
        deviation=base[take]-median
        variability=np.median(abs(deviation))
        gain=np.clip(spread/max(.1,variability),1.,2.)
        shift=(optical-median)*len(y)/(len(y)+64)
        widths[take]=median+shift+gain*deviation
    # Preserve separation across lifts even when two endpoints coincide.
    parts=np.split(widths,np.cumsum([len(geo.station(s,.9)[0]) for s in lines])[:-1])
    smooth=[np.convolve(np.pad(s,1,mode='edge'),[.2,.6,.2],'valid') for s in parts]
    return np.concatenate(smooth).clip(.24,4.5)
