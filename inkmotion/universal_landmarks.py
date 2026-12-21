# SPDX-License-Identifier: AGPL-3.0-only
"""Stroke endpoint and crossing distributions from canonical-to-real alignment.

Use pointwise oriented compatibility (including pen direction) at prescribed
entry, middle, exit and canonical crossing locations. Estimate full empirical
distributions to distinguish a collapsed main stroke from common cursive use.
"""
from functools import lru_cache
import numpy as np
import torch
from handwriting.pen import pen_model as pm
from . import geometry as geo


@lru_cache(9000)
def landmarks(c):
    p=pm.shape(c)
    d=geo.length(np.diff(p,axis=1)).sum(1)
    u=geo.unit(np.gradient(p,axis=1))
    at=np.array([1,len(p[0])//2,len(p[0])-2])
    q=p[:,at].reshape(-1,2)
    v=u[:,at].reshape(-1,2)
    kinds=np.tile(np.arange(3),len(p))
    ids=np.repeat(np.arange(len(p)),3)
    cross=[]
    for i in range(len(p)):
        if d[i]<20:continue
        for j in range(i+1,len(p)):
            if d[j]<20:continue
            dist=geo.length(p[i,1:-1,None]-p[j,None,1:-1])
            a,b=np.unravel_index(dist.argmin(),dist.shape)
            if dist[a,b]>4.5:continue
            a+=1
            b+=1
            if abs(u[i,a]@u[j,b])>.75:continue
            mid=(p[i,a]+p[j,b])*.5
            cross.extend([(i,mid,u[i,a]),(j,mid,u[j,b])])
    if cross:
        ids=np.r_[ids,[r[0] for r in cross]]
        kinds=np.r_[kinds,np.full(len(cross),3)]
        q=np.vstack([q,*[r[1] for r in cross]])
        v=np.vstack([v,*[r[2] for r in cross]])
    return q.astype('f'),v.astype('f'),ids,kinds,d


def errors(c,paths):
    q,v,*_=landmarks(c)
    point=torch.as_tensor(q,device=paths.device)
    heading=torch.as_tensor(v,device=paths.device)
    result=[]
    for p in paths.split(96):
        xy=p[:,:,:2]
        d=xy.roll(-1,1)-xy
        col=d.transpose(1,2)
        dot=point@col-(xy*d).sum(2)[:,None]
        l2=d.square().sum(2)[:,None].clamp_min(.0001)
        ratio=(dot/l2).clamp(0,1)
        dist=point.square().sum(1)[None,:,None]+xy.square().sum(2)[:,None]-2*(point@xy.transpose(1,2))
        closest=(dist-ratio*(2*dot-ratio*l2)).clamp_min(.001).sqrt()
        alignment=heading@col/l2.sqrt()
        loss=closest+7*(1-alignment).clamp_min(0)
        loss=loss.masked_fill(p[:,None,:,2]<=0,80.)
        result.append(loss.amin(2))
    return torch.cat(result)
