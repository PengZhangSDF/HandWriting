# SPDX-License-Identifier: AGPL-3.0-only
"""Public stroke variations with an explicit change of pen contact.

The boundary must be present in both source trajectories. A reliable physical
lift in each source permits combining different sections even when the two
air movements do not agree. Never put adjacent ink through a new pen-down
edge and never truncate a long character to fit a tensor.
"""
from __future__ import annotations
import torch
from .splice27 import centered,valid_shapes
from .token27 import partition,median
from .exchange27 import combine


def split_points(c):
    n=len(median(c))
    if n<2:return []
    # Prefer larger continuous geometric intervals. Offer alternatives
    # to the first and last two contacts regardless of their popularity.
    order=[]
    for a,b in partition(c):
        if b-a>1 and b-a<n:
            if a==0:order.append(b)
            if b==n:order.append(a)
    return list(dict.fromkeys([n-1,1,*order,n//2]))[:6]


def bookends(c,desc,j,bank,score,candidates,limit=172):
    boundaries=split_points(c)
    if not boundaries:return None
    y=desc['bank']
    q=desc['estimate'][j]
    mu=desc['mu'][j]
    z=desc['z']
    n=desc['n']
    cols=torch.arange(n,device=bank.device)
    ok=desc['valid'][:,:n]
    head=desc['start']
    tail=desc['stop']
    width=bank.size(1)
    height=score.size(0)
    # A dissenting contact may not be in the strongest whole glyphs.
    # Rank free prefixes and suffixes by their *own* observable features.
    p=desc['contacts'][j,:n,1]
    match=(1-p)+(2*p-1)*y[:,:n,15]
    body=(mu[None,:n]*z[:,:n]-.165*z[:,:n].square()).mean(2)
    energy=(.77*body+.47*match)*ok
    certainty=(y[:,:n,21]+.1).clamp(.1,1.)
    energy=energy+.20*certainty-.33*~ok
    # Prefix or suffix may be the distinctive section. Deduct the
    # unmatched part's contribution from its original log-likelihood.
    pos=[]
    m=min(13,height)
    lift_count=(bank[:,:,2]<0).sum(1)
    for k in boundaries:
        lift=(y[:,k-1,15]>.5)&(y[:,k,14]>.5)
        boundary=head[:,k]
        next_to=tail[:,k-1]
        occupied=(bank[:,:,2]!=0).sum(1)
        allowed=lift&(next_to+1==boundary)&(boundary>=2)&(boundary<occupied-1)
        allowed&=(bank.gather(1,next_to[:,None,None].expand(-1,1,3))[:,0,2]<0)
        allowed&=ok[:,k-1]&ok[:,k]
        share=y[:,k,19].clamp(.17,.84)
        before=energy[:,:k].mean(1)
        after=energy[:,k:n].mean(1)
        a=((score-score.max())*.42+before*(.8+.38*k**.5)).masked_fill(~allowed,-1.e5)
        b=((score-score.max())*.42+after*(.8+.38*(n-k)**.5)).masked_fill(~allowed,-1.e5)
        i=a.topk(m).indices[:,None]
        t=b.topk(m).indices[None]
        # Assess both endpoints forming the new air gap relative to their
        # distribution in intact public characters at this boundary.
        start=bank[torch.arange(height,device=bank.device),boundary,:2]
        end=bank[torch.arange(height,device=bank.device),next_to,:2]
        dist=(start[i]-start[t]).norm(dim=2)+(end[i]-end[t]).norm(dim=2)
        timing=(share[i]-share[t]).abs()
        w=(share[i]+share[t])*.5
        rank=score[i]*w+score[t]*(1.-w)
        risk=.066+dist*.0047+.31*timing+.083*(1.-p[k-1])
        gap=(start[t]-end[i]).norm(dim=-1)
        width_check=boundary[i]+occupied[t]-boundary[t]
        keep=allowed[i]&allowed[t]&(i!=t)&(width_check<=width)
        keep&=(dist<48.)&(timing<.22)&(gap<74.)
        valid=keep.flatten()
        pick=(rank+.45*before[i]+.45*after[t]-risk).flatten().masked_fill(~valid,-1.e5)
        ix=pick.topk(min(len(pick),max(20,limit//len(boundaries)))).indices
        left=i[ix//m,0]
        right=t[0,ix%m]
        pos.append((left,right,next_to[left],boundary[right],rank.flatten()[ix],risk.flatten()[ix],valid[ix]))
    s,t,x,y,prior,risk,ok=[torch.cat(col) for col in zip(*pos,strict=True)]
    ix=torch.where(ok)[0]
    out=combine(bank[s[ix]],x[ix],bank[t[ix]],y[ix],ok[ix],width)
    if not valid_shapes(out).all():raise ValueError('Incomplete lift recombination')
    return centered(out),prior[ix],risk[ix]


def strike(seq,desc,measured,j):
    """Score the physical lift, ordered length and location, including
    lower-confidence passages on the two sides of a repeated stroke."""
    raw,start,stop,valid=measured
    n=desc['n']
    score=raw.new_zeros(len(seq))
    if n<=1:return score,score,score
    left=desc['contacts'][j,:n-1,1]
    right=desc['contacts'][j,1:n,0]
    prob=.5*(left+right)
    obs=raw[:,:n-1,15]
    fit=prob*obs+(1-prob)*(1-obs)
    short=(raw[:,1:n,18]+raw[:,:n-1,18])
    ok=valid[:,1:n]&valid[:,:n-1]&(short>.15)
    quality=.5+.25*(raw[:,1:n,21]+raw[:,:n-1,21])
    edge=torch.linspace(1,1,n-1,device=raw.device)
    edge[0]=1.45
    edge[-1]=1.57
    weight=(.66+.34*ok)*quality*edge
    div=weight.sum(1).clamp_min(.2).pow(.75)
    absolute=(weight*(fit-.5)).sum(1)/div
    center=desc['frame'][:n-1,15]
    typical=center*obs+(1-center)*(1-obs)
    differential=(weight*(fit-typical)).sum(1)/div
    terminal=(fit[:,0]+fit[:,-1]-1.)
    return absolute,differential,terminal
