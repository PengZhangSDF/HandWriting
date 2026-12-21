# SPDX-License-Identifier: AGPL-3.0-only
"""Measure the true motion of a whole nominal stroke, section or component.

A component inherits only contacts that traverse its time interval. Standard
medians define the names of the intervals, not the handwriting within them.
"""
from __future__ import annotations
from functools import lru_cache
import torch
import torch.nn.functional as F
import numpy as np
from .segments27 import align,median
from .parts import description, OPS
from .analogy26 import kin
from . import geometry as geo

NS=9
WIDTH=32+NS*4


@lru_cache(12000)
def partition(c):
    n=len(median(c))
    ranges=[(i,i+1) for i in range(n)]
    op,ids=description(c)
    if len(ids)==n and op and op[0] in OPS:
        for a in range(3):
            idx=[i for i,v in enumerate(ids) if v and v[0]==a]
            if len(idx)>1 and idx[-1]-idx[0]+1==len(idx):
                ranges.append((idx[0],idx[-1]+1))
            if a and idx and idx[0]>1:
                ranges.append((0,idx[0]))
    if n>2:ranges.extend([(0,2),(n-2,n)])
    if n>=4:
        ranges.extend([(0,n-2),(2,n)])
    if n>=5:
        ranges.extend([(0,n-3),(n-3,n),(2,n-2)])
    if n>=6:
        ranges.extend([(0,3),(3,n),(2,n-3)])
    if n>=8:
        ranges.extend([(0,n-1),(n-4,n)])
    ranges=list(dict.fromkeys((a,b) for a,b in ranges if b-a<n or n==1))
    ranges.append((0,n))
    return tuple(dict.fromkeys(ranges))


@lru_cache(12000)
def template(c):
    m=median(c)
    base=kin(c)[:,:2].astype(np.int64)
    n=len(m)
    all_=[]
    codes=[]
    span=[]
    angular=[]
    length=geo.length(np.diff(m,axis=1)).sum(1)
    first=geo.unit(m[:,4]-m[:,0])
    last=geo.unit(m[:,-1]-m[:,-4])
    for a,b in partition(c):
        k=b-a
        seq=m[a:b].reshape(-1,2)
        pivot=(seq.min(0)+seq.max(0))*.5
        d=np.ptp(seq,axis=0)
        shape=np.hstack([geo.unit(m[a:b,-1]-m[a:b,0]),first[a:b],last[a:b]])
        t=np.linspace(0,k-1,4).round().astype(int)
        points=seq[np.linspace(0,len(seq)-1,7).round().astype(int)]
        theta=shape[t]
        here=all_
        all_.append(np.r_[pivot/36,d/72,seq[0]/36,seq[-1]/36,
                      (points-pivot).flatten()/30,theta.flatten(),
                      first[a],last[b-1],first[b] if b<n else [0.,0.],
                      last[a-1] if a else [0.,0.],length[a:b].sum()/200,
                      np.log(k),np.log(n),a/n,b/n,float(a==0),float(b==n),
                      float(a==1),float(b==n-1),float(k==1)])
        token=np.stack([base[a],base[b-1],base[b] if b<n else [0,0],
                      base[a-1] if a else [0,0]]).flatten()
        codes.append(token)
        span.append([a,b])
    return np.asarray(all_,'f'),np.asarray(codes,'i'),np.asarray(span,'i')


def segments(c,p,fit=None):
    # Fully vectorized time-interval features for all ordinary and compound ranges.
    if fit is None:fit=align(c,p)
    cuts,links,good,mid,points,ok=fit
    endpoints=p.new_tensor(partition(c),dtype=torch.long)
    s,e=endpoints.T
    b,h=len(p),len(s)
    lhs=cuts[:,s]
    rhs=cuts[:,e]
    xy=p[:,:,:2]
    t=p[:,:,2]
    alive=t!=0
    direction=(xy.roll(-1,1)-xy)*(t>0)[:,:,None]
    length=direction.norm(dim=2)
    end=length.cumsum(1)
    total=end[:,-1:].clamp_min(.1)
    arc=end-length
    enter=alive&F.pad(t[:,:-1]<0,(1,0),value=True)
    leave=t<0
    at=arc[:,None]/total[:,:,None]
    active=(at>=lhs[...,None]-1.e-5)&(at<=rhs[...,None]+1.e-5)&alive[:,None]
    active&=~((leave&~enter)[:,None]&(at<lhs[...,None]+1.e-5)&(lhs[...,None]>0))
    active&=~((enter&~leave)[:,None]&(at>rhs[...,None]-1.e-5)&(rhs[...,None]<1))
    exists=active.any(2)
    low=xy[:,None].masked_fill(~active[...,None],100.).amin(2)
    high=xy[:,None].masked_fill(~active[...,None],-100.).amax(2)
    cen=(high+low)*.5
    span=high-low
    steps=p.size(1)
    start=active.float().argmax(2)
    stop=steps-active.flip(2).float().argmax(2)-1
    who=torch.arange(b,device=p.device)[:,None]
    a=xy[who,start]
    z=xy[who,stop]
    duration=(rhs-lhs)*total
    moves=active&leave[:,None]
    hops=moves.sum(2).float()-links[:,e].float()
    chain=(active&enter[:,None]).sum(2).float()
    # Each end is an actual corner or lift. Interior samples are within pen motion.
    grid=torch.linspace(.001,.999,NS,device=p.device)
    times=(lhs[:,:,None]+(rhs-lhs)[:,:,None]*grid)*total[:,:,None]
    pos=torch.searchsorted(end,times.flatten(1).contiguous(),right=True).clamp_max(steps-1).view(b,h,NS)
    axis=F.normalize(direction,dim=-1)
    v=axis[who[:,:,None],pos]
    sampled=xy[who[:,:,None],pos]+v*(times-arc[who[:,:,None],pos])[...,None]
    u=F.pad(axis[:,:-1],(0,0,1,0))
    bend=(1-(u*axis).sum(2))*~(leave|enter)*alive
    reversals=(active&(bend[:,None]>1.55)).sum(2)
    crossed=(active&(bend[:,None]>.8)).sum(2)
    deficit=duration-(z-a).norm(dim=2)
    mask=F.pad(good.cumsum(1),(1,0))
    quality=(mask[:,e]-mask[:,s])/(e-s)
    continuity=torch.stack([links[:,s],links[:,e],hops,chain,duration/75,
                lhs,rhs,quality],2)
    # Local approach/exit directions. Measure an isolated dot as a dot.
    summary=torch.cat([cen/36,span/48,a/36,z/36,(z-a)/48,
                low/36,high/36,continuity,
                (v[:,:,:3].mean(2)),(v[:,:,-3:].mean(2)),
                (reversals/3)[:,:,None],(crossed/6)[:,:,None],
                (deficit/80)[:,:,None],sampled.mean(2)/36,(duration/total)[:,:,None]],2)
    assert summary.shape[-1]==32
    detail=torch.cat([(sampled-cen[:,:,None])/24,v],3).flatten(2)
    x=torch.cat([summary,detail],2)*exists[:,:,None]
    return x,start,stop,exists


def stats(x,mask):
    n=mask.sum(0).clamp_min(1)[:,None]
    mu=(x*mask[:,:,None]).sum(0)/n
    sd=(((x-mu).square()*mask[:,:,None]).sum(0)/n).sqrt()
    return torch.cat([mu,sd.clamp_min(.045)],1)


def normalize(raw,data):
    m,d=data.chunk(2,-1)
    return ((raw-m)/d).clamp(-3.95,3.95)
