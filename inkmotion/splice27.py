# SPDX-License-Identifier: AGPL-3.0-only
"""Make new pen paths from compatible passages in the public alphabet.

Paths may meet at a common lift, or mid-contact when their incoming and
outgoing tangents and positions agree. Keep the physical contacts on both
sides of the rendezvous. The position correction is tapered near a join.
This operation uses no examples, author keys, prompts, or query handwriting.
"""
from __future__ import annotations
import torch
from .warp26 import annotations


def valid_shapes(p):
    xy,sign=p[:,:,:2],p[:,:,2]
    last=(sign!=0).sum(1,keepdim=True)
    actual=torch.arange(sign.size(1),device=p.device)[None]<last
    proper=((sign!=0)==actual).all(1)
    complete=sign.gather(1,(last-1).clamp_min(0))[:,0]<0
    return proper&complete&((sign==0)|(sign.abs()==1)).all(1)&torch.isfinite(p).all((1,2))


def centered(p):
    xy=p[:,:,:2]
    mask=p[:,:,2:]!=0
    low=xy.masked_fill(~mask,1.e3).amin(1,keepdim=True)
    high=xy.masked_fill(~mask,-1.e3).amax(1,keepdim=True)
    z=(xy-.5*(low+high))*(72./(high-low).amax(2,keepdim=True).clamp_min(.1))
    return torch.cat([z*mask,p[:,:,2:]],2)


def features(p):
    # Position before the cut, approximate entering and exiting direction,
    # progress from either end and the gap to the following stroke.
    xy,ok,enter,leave,length,u,v,arc,left,right,ids,t,total=annotations(p)
    jump=xy.roll(-1,1)-xy
    boundary=leave&ok.roll(-1,1)&~enter
    boundary[:,-1]=False
    running=ok&~leave&~enter&(length>.4)&(length.roll(1,1)>.4)
    timing=(t>.085)&(t<.915)
    # A pen-up gap matches another pen-up gap, including its two endpoints.
    d=torch.cat([xy,u*5.6,v*5.6,t[...,None]*42,boundary[...,None]*80,
                 jump*.37*boundary[...,None],u.roll(-1,1)*3.5*boundary[...,None]],2)
    return d,(boundary|running)&timing,arc,boundary,ok


def matches(p,source,target,width=None):
    f,allow,s,boundary,valid=features(p)
    a,b=f[source],f[target]
    # Match a pivot from A and B. For two curved paths, a single nearest
    # point may always lie near the centre. Offer left and right alternatives.
    cost=(a.square().sum(2)[:,:,None]+b.square().sum(2)[:,None]-2*a@b.transpose(1,2)).clamp_min(0)
    cost.masked_fill_(~allow[source,:,None]|~allow[target,None,:],1.e6)
    j=torch.arange(p.size(1),device=p.device)
    t=f[source,:,6]/42
    cost.masked_fill_((j[:,None]-j[None,:])>((width or p.size(1))-valid[target].sum(1))[:,None,None],1.e6)
    gap,col=cost.min(2)
    slots=[]
    for lo,hi in [(.08,.395),(.395,.66),(.66,.922)]:
        best,x=gap.masked_fill((t<lo)|(t>=hi),1.e6).min(1)
        y=col.gather(1,x[:,None])[:,0]
        slots.append((best,x,y))
    best,x,y=[torch.cat(rows) for rows in zip(*slots,strict=True)]
    a,b=source.repeat(len(slots)),target.repeat(len(slots))
    # Opposite traversal or a sharp corner becoming a U-turn is never allowed.
    inside=~boundary[a,x]
    prev=f[a,x,4:6]/5.6
    next_=f[b,y,2:4]/5.6
    uu=(f[a,x,2:4]*f[b,y,2:4]).sum(1)/(5.6**2)
    vv=(f[a,x,4:6]*f[b,y,4:6]).sum(1)/(5.6**2)
    delta=f[b,y,:2]-f[a,x,:2]
    raise_=torch.where(inside,36.,64.)
    good=(best<raise_)&(delta.norm(dim=1)<6.)&((~inside)|((uu>.71)&(vv>.71)))
    return a,b,x,y,best,good,boundary[a,x],s


def connect(p,records,selected,width):
    a,b,x,y,cost,ok,lift,arc=records
    a,b,x,y,cost,lift=[q[selected] for q in (a,b,x,y,cost,lift)]
    gap=p[b,y,:2]-p[a,x,:2]
    j=torch.arange(width,device=p.device)[None]
    prefix=j<=x[:,None]
    suffix=j+(y-x)[:,None]
    idx=torch.where(prefix,j,suffix).clamp(0,p.size(1)-1)
    from_=torch.where(prefix,a[:,None],b[:,None])
    out=p[from_,idx].clone()
    active=prefix|((suffix<p.size(1))&(suffix>=0))
    out*=active[...,None]
    # Taper translations on the two sides. For a paired lift there is
    # no geometric join and no inserted edge, just the original gap.
    pos=arc[from_,idx]
    mid=torch.where(prefix,arc[a,x,None],arc[b,y,None])
    rate=(1.-(pos-mid).abs()/22.).clamp_min(0.)
    taper=rate.square()*(3.-2.*rate)
    d=.5*gap*(~lift[:,None])
    offset=taper*torch.where(prefix,1.,-1.)
    out[:,:,:2]+=d[:,None,:]*offset[...,None]*(out[:,:,2:]!=0)
    return centered(out),cost,lift


def propose(bank,ids,base,count=220):
    # Operate on at most 80 vertices when finding joints, but never cut
    # off the end of a long contact. Very long glyphs use fewer proposals.
    n=len(ids)
    subset=bank[ids]
    valid=(subset[:,:,2]!=0)
    cap=int(valid.sum(1).max())
    if n<2 or cap<5:
        return subset,base[ids],torch.zeros(n,device=bank.device),None
    order=torch.arange(n,device=bank.device)
    a,b=torch.meshgrid(order,order,indexing='ij')
    use=(a!=b)&((a<10)|(b<10))
    a,b=a[use],b[use]
    p=subset[:,:cap]
    records=matches(p,a,b,bank.size(1))
    src,dst,x,y,cost,ok,lift,arc=records
    share=(arc[src,x]/arc[src,-1].clamp_min(1.)).clamp(.2,.8)
    tier=share*base[ids[src]]+(1-share)*base[ids[dst]]
    sort=tier-.003*cost
    ix=sort.masked_fill(~ok,-1.e4).topk(min(len(sort),count)).indices
    ix=ix[ok[ix]]
    width=bank.size(1)
    out,distance,at_lift=connect(p,records,ix,width)
    prior=torch.cat([base[ids],tier[ix]])
    risks=torch.cat([cost.new_zeros(n),.025+.0017*distance+.012*~at_lift])
    return torch.cat([subset,out]),prior,risks,(ids[src[ix]],ids[dst[ix]],x[ix],y[ix],at_lift)
