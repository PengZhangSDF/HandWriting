# SPDX-License-Identifier: AGPL-3.0-only
"""Evidence from geometrically recurring sequences, including open components.

A match is a sequence of at least two strokes in a different character, found
by geometry of ordinary dictionary medians. A reference votes on the motions
in the shared subsequence only. Front and back boundaries use unambiguous
first/last contact samples when available. No paths are pasted into the query.
"""
from __future__ import annotations
from functools import lru_cache
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from handwriting.pen import pen_model as pm
from .analogy26 import kin
from .fragments26 import F_DIM
from .anchors26 import D
from .geometry import length,unit
from .universal import tensor


@lru_cache(12000)
def shapes(c):
    x=pm.shape(c)
    n=len(x)
    q=x[:,[0,3,6,9,-1]]
    v=unit(x[:,2:]-x[:,:-2])
    return q,v,kin(c)[:,:2]


@lru_cache(65536)
def patterns(c,r):
    if c==r:
        return ()
    q,d,key=shapes(c)
    x,u,name=shapes(r)
    n,m=len(q),len(x)
    # All length-two windows. A short near match must have compatible neighbours.
    agree=(d[:,None]*u[None]).sum(3).mean(2)
    pairs=((key[:,None,1]>0)&(key[:,None,1]==name[None,:,1])|
           (key[:,None,0]==name[None,:,1])|(key[:,None,1]==name[None,:,0]))
    near=pairs|(agree>.73)
    src,dst=np.nonzero(near[:-1,:-1]&near[1:,1:])
    groups=[]
    for a,b in zip(src.tolist(),dst.tolist()):
        for k in range(2,min(8,n-a,m-b)+1):
            i,j=a+k,b+k
            if not near[i-1,j-1]:
                break
            left,top=q[a:i],x[b:j]
            cm=left.mean((0,1))
            tm=top.mean((0,1))
            w,h=[np.ptp(p,axis=(0,1)).clip(10) for p in (left,top)]
            scale=(w/h).clip(.6,1.8)
            diff=(top-tm)*scale-(left-cm)
            geometry=np.sqrt(np.mean(diff**2))
            common=np.diag(pairs[a:i,b:j]).mean()
            direction=1.-np.diag(agree[a:i,b:j]).mean()
            if (geometry>6.8 and common<.6) or direction>.50:
                continue
            bonus=(1.+.60*(a==0 and b==0)+.9*(i==n and j==m))
            strength=bonus*(1+.72*(k-2))*(1+1.55*common)*np.exp(
                -.5*(geometry/4.7)**2-3.65*max(0,direction)-.44*length(np.log(scale))-
                .43*length(tm-cm)/30)
            if strength<.33:
                continue
            groups.append((float(strength),a,b,k))
    # Keep at most one overlapping match per reference and region.
    used=set()
    out=[]
    for strength,a,b,k in sorted(groups,reverse=True):
        if len(set(range(a,a+k))&used)>=k/2:
            continue
        out.append((strength,a,b,k))
        used.update(range(a,a+k))
    return tuple(out)


def matching(c,labels):
    options=defaultdict(list)
    for i,r in enumerate(labels):
        for weight,x,y,k in patterns(c,r):
            options[x,k].append((weight,i,y))
    regions=[]
    for (start,k),vals in options.items():
        values=sorted(vals,reverse=True)[:8]
        total=sum(v[0] for v in values)
        reliability=1.-np.exp(-total/2.5)
        if reliability>.28:
            regions.append((reliability,start,k,values))
    return sorted(regions,reverse=True)[:5]


def resample(p,low,high,count):
    xy=p[:,:,:2]
    t=p[:,:,2]
    vec=(xy.roll(-1,1)-xy)*(t>0)[...,None]
    d=vec.norm(dim=-1)
    arc=d.cumsum(1)
    scale=arc[:,-1:].clamp_min(.1)
    # low and high in fractions of total pen-down distance.
    z=(torch.arange(count,device=p.device)+.5)/count
    s=(low[:,None]+(high-low)[:,None]*z)*scale
    ix=torch.searchsorted(arc,s.contiguous(),right=True).clamp_max(p.size(1)-1)
    parts=F.pad((t[:,:-1]<0).long().cumsum(1),(1,0)).gather(1,ix)
    def read(t):
        return t.gather(1,ix[...,None].expand(-1,-1,2))
    offset=(arc.gather(1,ix)-s)/d.gather(1,ix).clamp_min(.001)
    actual=read(xy)+read(vec)*(1-offset[...,None]).clamp(0,1)
    return actual,parts,F.normalize(read(vec),dim=2)


def endpoints(p,guide,a,k):
    # Nearest boundary in writing order. The median clock of each nominal
    # stroke gives a more stable split than a rectangular crop at crossings.
    clock=guide[:,:,[4,30,56]].sort(2).values
    centre=clock[:,:,1]
    n=clock.shape[1]
    def cut(i):
        if i<=0:
            return p.new_zeros(len(p))
        if i>=n:
            return p.new_ones(len(p))
        # Search real lifts near each boundary, with a fallback for genuine ligatures.
        stop=p[:,:,2]<0
        d=((p[:,:,:2].roll(-1,1)-p[:,:,:2]).norm(dim=2)*(p[:,:,2]>0)).cumsum(1)
        d=d/d[:,-1:].clamp_min(.1)
        t0=centre[:,:i].amax(1)
        t1=centre[:,i:].amin(1)
        mid=(t0+t1)*.5
        z=mid[:,None]-d
        score=z.abs().masked_fill((~stop)|(d<=.002)|(d>=.998),2.)
        gap,idx=score.min(1)
        near=d.gather(1,idx[:,None])[:,0]
        return torch.where(gap<(.23/n+.013),near,mid)
    return cut(a),cut(a+k)


def descriptor(c,p,guide,a,k):
    lo,hi=endpoints(p,guide,a,k)
    q,parts,v=resample(p,lo,hi,32)
    bounds=pm.shape(c)[a:a+k].reshape(-1,2)
    span=p.new_tensor(np.ptp(bounds,axis=0)).clamp_min(15)
    middle=p.new_tensor((bounds.min(0)+bounds.max(0))*.5)
    # Location relative to the requested slot and internal shape after scale correction.
    size=(q.amax(1)-q.amin(1)).clamp_min(3)
    centroid=q.mean(1)
    xy=(q-centroid[:,None])/(size[:,None]*.6+span[None,None]*.4)
    spatial=(centroid-middle)/span
    angular=torch.cat([v[:,:6].mean(1),v[:,-6:].mean(1),v.mean(1)],1)
    diff=(q[:,4:]-q[:,:-4])/span
    hold=(parts[:,4:]==parts[:,:-4])
    speed=diff*hold[:,:,None]
    pen=(parts-parts[:,:1]).float()
    lift=(parts[:,1:]!=parts[:,:-1]).float()
    geom=torch.cat([spatial,(size/span).log(),angular*.35,pen[:,-1:]*.24],1)
    ok=(hi-lo>.04)&torch.isfinite(geom).all(1)
    return geom,xy.flatten(1),v.flatten(1),speed.flatten(1),lift,ok


def target_params(st):
    f,z,_=st.paths
    mu,sd=f[:,-2*F_DIM:].chunk(2,1)
    return z[:,D:]*sd+mu


def tracks(styles,pool):
    from .gesture_events import padded
    c=pool.char
    known={}
    groups=[]
    for s in styles:
        if s.labels not in known:
            known[s.labels]=matching(c,s.labels)
        groups.append(known[s.labels])
    # Collect like requests so all population comparisons can share GPU kernels.
    table=defaultdict(list)
    for i,(s,parts) in enumerate(zip(styles,groups)):
        for trust,a,k,refs in parts:
            for w,j,b in refs:
                table[s.labels[j],a,b,k].append((i,j,w,trust))
    bank=tensor(pool.bank['points'])
    guides=pool.path_evidence[-1]
    sums=bank.new_zeros(len(styles),len(bank))
    detail=sums.clone()
    weight=sums[:,:1].clone()
    pos=bank.new_zeros(len(styles),len(kin(c)),2)
    norm=pos[:,:,:1].clone()
    src=[target_params(s) for s in styles]
    indices=[np.cumsum([0]+[len(kin(r)) for r in s.labels]) for s in styles]
    cache={}
    for (r,a,b,k),data in table.items():
        if (a,k) not in cache:
            cache[a,k]=descriptor(c,bank,guides,a,k)
        query=cache[a,k]
        old=padded([styles[i].examples[j].lines for i,j,*_ in data])
        label=torch.stack([src[i][indices[i][j]:indices[i][j+1]] for i,j,*_ in data])
        ref=descriptor(r,old,label,b,k)
        ix=torch.tensor([e[0] for e in data],device=bank.device)
        weights=bank.new_tensor([e[2]*e[3] for e in data])[:,None]*ref[-1][:,None]
        # Absolute pen shape and coarse bottom or top location have separate roles.
        distances=[torch.cdist(x,y,p=1)/x.size(1) for x,y in zip(ref[:-1],query[:-1])]
        loc,xy,v,velocity,lift=distances
        error=.45*loc+.46*xy+.18*v+.22*velocity+.20*lift
        local=.25*loc+.14*xy+.26*v+.41*velocity+.4*lift
        def rank(err):
            return -((err-err.mean(1,keepdim=True))/err.std(1,keepdim=True,unbiased=False).clamp_min(.02)).clamp(-3.,3.)
        sums[ix]+=rank(error)*weights
        detail[ix]+=rank(local)*weights
        weight[ix]+=weights
        pos[ix,a:a+k,:]+=ref[0][:,None,:2].clamp(-.4,.4)*weights[:,None]
        norm[ix,a:a+k]+=weights[:,None]
    return dict(score=sums/(weight+2),local=detail/(weight+2),regions=pos/(norm+2),support=weight)
