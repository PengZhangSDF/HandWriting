# SPDX-License-Identifier: AGPL-3.0-only
"""Offer alternatives at physical contacts before selecting a whole path.

The broad search runs over the public pool, including alternatives that
differ by a single lift. Repeated component signals are compared *after*
normalizing for the scale of the component in the two characters.
"""
from __future__ import annotations
from functools import lru_cache
from collections import defaultdict
import torch
from torch.nn import functional as F
import numpy as np
from .analogy26 import kin
from .neighborhood27 import selection
from .warp26 import annotations
from .universal_path import stations


def diversify(pool,desc,j,rating,top=42,extra=55):
    """Keep the highest-ranked examples of multiple pen-lift patterns."""
    primary=rating.topk(min(len(rating),top)).indices
    if desc is None or desc['n']<2 or len(primary)==len(rating):return primary
    # The true pen count disambiguates trajectories that used an
    # unconventional order or crossed a nominal boundary more than once.
    z=desc['bank']
    hits=z[:,:desc['n']-1,15]
    overlap=z[:,-1,16]
    v=z[:,:desc['n'],2:4]
    mean=desc['frame'][:desc['n'],2:4]
    dev=desc['frame'][:desc['n'],70:72]
    states=((v-mean)/(dev+.04)).clamp(-2.,2.)
    signatures=torch.cat([hits*2.8,overlap[:,None]*2.2,states.flatten(1)*.55],1)
    dist=torch.cdist(signatures,signatures)
    near=(dist<.85*desc['n']**.5).float()
    keep=(dist<2.2).float()
    # Penalize being near many higher-ranked candidates. This penalty is
    # only a diversity device, not a bonus in the final comparison.
    above=(rating[:,None]<rating[None]).float()
    rank=.82*rating-1.15*(near*above).sum(1).log1p()-.4*(keep*above).sum(1).log1p()
    rank[primary]=-torch.inf
    add=rank.topk(min(extra,len(rating)-len(primary))).indices
    return torch.cat([primary,add])


@lru_cache(384)
def repeated(c,letters):
    """Exact sharing, with allowance for the last stroke changing direction.

    If only the first half of a nominal group is the same (for example an
    upward flick in place of a downward slash), stop at the last shared turn.
    """
    if c in letters:raise ValueError('Cannot use the query as support')
    query=kin(c)
    ids=query[:,:2].astype(np.int32)
    n=len(query)
    groups=defaultdict(list)
    for r in letters:
        y=kin(r)
        other=y[:,:2].astype(np.int32)
        a,b=ids.T
        u,v=other.T
        direct=(a[:,None]==v)|(b[:,None]==u)
        sibling=(b[:,None]==v)&(v!=0)
        compatible=direct|sibling
        direction=query[:,8:14]@y[:,8:14].T/3.
        compatible&=(direction>.35)
        for left,right in zip(*np.nonzero(compatible),strict=True):
            if left and right and compatible[left-1,right-1]:continue
            k=1
            while left+k<n and right+k<len(y) and compatible[left+k,right+k]:k+=1
            if k<2:continue
            direct_=np.diag(direct[left:left+k,right:right+k]).all()
            align=np.diag(direction[left:left+k,right:right+k]).mean()
            if align<.60:continue
            matching=(int(left==right==0)+int(left+k==n and right+k==len(y)))
            w=(1.+.43*matching+.41*direct_)*align
            groups[int(left),int(left+k)].append((float(w),r,int(right),int(right+k),bool(direct_)))
    ordered=[]
    for (a,b),hits in groups.items():
        strong=tuple(sorted(hits,reverse=True)[:7])
        level=max(s[0] for s in strong)*min(4,b-a)**.6*(1+.21*min(3,len(hits)-1))
        ordered.append((level,a,b,strong))
    return tuple(sorted(ordered,reverse=True)[:5])


def traits(p):
    xy,ok,first,last,length,u,v,arc,left,right,part,time,total=annotations(p)
    low=xy.masked_fill(~ok[:,:,None],100.).amin(1)
    high=xy.masked_fill(~ok[:,:,None],-100.).amax(1)
    size=high-low
    centre=(low+high)*.5
    normal=(size*.79+.21*size.amax(1,keepdim=True)).clamp_min(8.)
    loc=(xy-centre[:,None])/normal[:,None]
    # Turning angles are measured without introducing any new line across a lift.
    bends=(1.-(u*v).sum(2)).clamp(0,2)*(~(first|last)&ok)
    tang=F.normalize((u+v)/normal[:,None],dim=2)
    live=first|last|(bends>1.15)
    category=torch.stack([first,last,bends*.51],2)
    event=torch.cat([loc,tang*.16,category*.52,time[...,None]*.77],2)
    edge=torch.stack([loc[:,0],loc[torch.arange(len(p),device=p.device),ok.sum(1)-1]],1)
    # Directional ink samples, including repeated movements at one point.
    q,idx,t,_=stations(p,32)
    w=torch.searchsorted((arc+length),t.contiguous(),right=True).clamp_max(p.size(1)-1)
    orient=u.gather(1,w[:,:,None].expand(-1,-1,2))
    motion=F.normalize(orient/normal[:,None],dim=2)
    direction=torch.cat([(q-centre[:,None])/normal[:,None],motion*.23,(t/total)[...,None]*.92],2)
    return event,live,edge,direction,centre,size,total


def plans(style,c):
    out=[]
    for strength,a,b,options in repeated(c,tuple(sorted(style.ranges27))):
        group=[]
        for w,r,s,e,direct in options:
            p,y,left,right,ok=style.ranges27[r]
            lo=left[s]
            hi=right[e-1]
            src=selection(p[None],lo[None],hi[None])
            valid=ok[s:e].all()&(hi-lo>=4)
            quality=y[s:e,21].mean().clamp(.15,1.)
            support=(.22+.77*quality)*valid
            observation=traits(src)
            # A pen following an incomplete part into the next one cannot
            # safely tell us the exact release point in the new role.
            intact=(y[s,14]+y[e-1,15])*.5
            trust=w*support*(.70+.30*intact)
            active=observation[1][0]
            unique=(observation[0][0,active],*observation[2:])
            group.append((trust,unique,y[s:e-1,15],direct))
        out.append((strength,a,b,group))
    return out


def similarity(q,ref):
    event,live,edge,motion,centre,size,total=q
    z,a,d,x,s,t=ref
    # Distance in both directions. Only count actual starts, exits and
    # corners as events. A crossing has no such label.
    du=torch.cdist(event,z[None])
    penalty=du.amin(2).masked_fill(~live,0.).sum(1)/live.sum(1).clamp_min(1)
    cost=du.masked_fill(~live[:,:,None],10.).amin(1).mean(1)
    delta=torch.cdist(motion,d)
    flow=.5*(delta.amin(1).mean(1)+delta.amin(2).mean(1))
    anchors=(edge-a).norm(dim=2).mean(1)
    room=(size-s).norm(dim=1)+(centre-x).norm(dim=1)
    width=((size+9)/(s+9)).log()
    aspect=(width[:,0]-width[:,1]).abs()
    return torch.stack([.5*(penalty+cost),flow,anchors,aspect,room/72.],1)


def echoes(p,measured,references):
    y,start,stop,ok=measured
    votes=p.new_zeros(len(p),5)
    scale=0.
    for strength,a,b,group in references:
        left=start[:,a]
        right=stop[:,b-1]
        portion=selection(p,left,right)
        shape=traits(portion)
        desire=y[:,a:b-1,15]
        clear=ok[:,a:b].all(1)&(right-left>2)
        local=torch.zeros_like(votes)
        mass=0.
        for confidence,ref,contact,direct in group:
            event,flow,anchors,aspect,placement=similarity(shape,ref).T
            shift=(desire-contact).abs()
            # Contact position within the sequence matters even if the
            # number of pen-down strokes is the same.
            hit=-shift.mean(1)
            placement=placement if not direct else placement*.22
            parts=-1.24*event-1.61*flow-.48*anchors
            full=parts-.28*aspect-.45*placement
            motion=-1.95*event-1.44*flow-.30*anchors
            strict=parts*(1. if direct else .37)
            local+=torch.stack([parts,full,motion,strict,hit],1)*confidence
            mass=mass+confidence
        trust=mass/(mass+.64)
        weight=min(1.37,strength/3.1)
        votes+=(local/(mass+.02)-.78*~clear[:,None])*trust*weight
        scale+=weight
    return votes/max(1.,scale**.72)
