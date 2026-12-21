# SPDX-License-Identifier: AGPL-3.0-only
"""A joint distribution over the actual sequence of contact boundaries.

Partition by contact count *and* ordered lift position. Match the writer's
repertoire of reductions to public variants without treating consecutive
binary joins as independent. The underlying path must remain a real sample.
"""
import torch
import numpy as np
from torch.nn import functional as F
from handwriting.pen import pen_model as pm
from .universal import tensor


def boundaries(p):
    xy,t=p[:,:,:2],p[:,:,2]
    length=torch.linalg.vector_norm(xy.roll(-1,1)-xy,dim=2)*(t>0)
    acc=length.cumsum(1)
    fraction=acc/acc[:,-1:].clamp_min(.1)
    count=(t<0).sum(1)
    # One-hot records for lift rank. Do not include final release.
    order=(t<0).int().cumsum(1)-1
    idx=order.clamp(0,23).long()
    usable=(t<0)&(order<count[:,None]-1)&(order<24)
    vals=torch.cat([fraction[:,:,None],xy/72],2)*usable[:,:,None]
    result=xy.new_zeros(len(xy),24,3)
    result.scatter_add_(1,idx[:,:,None].expand_as(vals),vals)
    return count,result


def density(p):
    count,marks=boundaries(p)
    xy=p[:,:,:2]
    # A pair of contacts can have the same length but end in different
    # components. Integrate both coordinates in the transition kernel.
    support=count.new_zeros(len(count)).float()
    for size in count.unique():
        idx=torch.where(count==size)[0]
        if size==1:
            support[idx]=len(idx)
            continue
        active=marks[idx,:min(int(size)-1,24)]
        d=active[:,None]-active[None]
        offset=(d[:,:,:,0]/.105).square()+(d[:,:,:,1:]/.27).square().sum(3)
        logk=-.5*offset.clamp_max(6).mean(2)
        support[idx]=logk.exp().sum(1)
    return count,support


def robust_preference(c,obs,ref,raw):
    # A tendency towards connecting or separating can be relative to
    # complexity. Give more weight to references of comparable complexity.
    n=len(pm.shape(c))
    sizes=tensor([len(pm.shape(k)) for k in ref['labels']])
    weight=(1+((sizes-n)/3).square()).reciprocal()
    rank=(weight*ref['counts']).sum()/weight.sum()
    target=raw[:,0].mean()+rank*raw[:,0].std(unbiased=False)
    return target.clamp(1.,float(raw[:,0].max()))


def likelihood(c,p,ref,raw,details):
    count,support=density(p)
    target=robust_preference(c,count,ref,raw)
    # Estimate conditional density *within* each count; compare counts
    # separately using their public frequencies and writer-relative prior.
    pop=torch.bincount(count)
    freq=pop[count].float()
    mode=(support/freq).clamp_min(.02).log()
    scale=count.float().std(unbiased=False).clamp_min(1.)
    prior=(freq/freq.max()).log()
    center=-(count-target).square()/(2*scale.square())
    contrast=(count-count.float().mean()).square()/(2*scale.square())
    vote=prior+center+.5*contrast
    details['joint_count']=float(target)
    return 2.6*mode+1.5*vote


def position(c,p,details):
    """For labelled strokes with a stable direction use soft endpoint support.

    Use the start and end of each *actual* contact. The first stroke need
    not be isolated and the next may begin in another part of the glyph.
    """
    xy=p[:,:,:2]
    k=p[:,:,2]
    low=F.pad(k[:,:-1]<0,(1,0),value=True)&(k!=0)
    high=k<0
    q=tensor(pm.shape(c))
    n=len(q)
    if n<2:
        return xy.new_zeros(len(xy))
    prob=tensor(details['predicted_same_contact'])
    missing=1-tensor(details['predicted_coverage']).clamp(0,1)
    def cost(mask,points,release):
        # A joint assignment: extra lifts and absent lifts cost different
        # amounts. Permit ellipses and connecting sweeps to move the end.
        x=xy[mask]
        owners=torch.nonzero(mask)[:,0]
        active=(1-prob)*(1-missing[1:] if not release else 1-missing[:-1])
        edge=torch.cat([active,prob.new_ones(1)]) if release else torch.cat([prob.new_ones(1),active])
        dist=torch.cdist(x,points)
        value=(-.5*(dist/11.).square()).exp()
        match=(value*edge).amax(1)
        loss=match.new_zeros(len(xy))
        loss.scatter_add_(0,owners,1-match)
        coverage=match.new_zeros(len(xy),len(edge))
        coverage.scatter_reduce_(0,owners[:,None].expand_as(value),value,reduce='amax')
        return (loss+(edge*(1-coverage)).sum(1))/max(n**.5,1.)
    return cost(low,q[:,0],False)+cost(high,q[:,-1],True)


def separation(c,p,refs,details):
    """A dynamic one-contact chain can traverse even a wide visual gap.
    Reserve evidence about blank bands for actual static input only.
    """
    from .universal_analogy_reader import division,boundary,same_slot
    target=division(c)
    if not target or any(e.lines is not None for e in refs.values()):
        return 0.
    axis,mid,n=target
    matches=[]
    for i,k in same_slot(c,refs):
        rule=division(k)
        if i!=1 or not rule or rule[2]!=n:
            continue
        limit=boundary(refs[k],axis,rule[1])
        matches.append(limit[1] if limit else 0.)
    if not matches or np.median(matches)<3.:
        return 0.
    xy,t=p[:,:,axis],p[:,:,2]
    lo=xy.masked_fill(t==0,1000).flip(1).cummin(1).values.flip(1)
    hi=xy.masked_fill(t==0,-1000).cummax(1).values
    ends=(t[:,:-1]<0)&(t[:,1:]!=0)
    cuts=lo[:,1:]-hi[:,:-1]
    location=.5*(lo[:,1:]+hi[:,:-1])
    cost=((mid-location).abs()/12+(-cuts/10).clamp_min(0)).masked_fill(~ends,4.)
    details['clearance_sources']=matches
    return cost.amin(1).clamp_max(4.)


def entry(c,p,details):
    """Order the first two canonical strokes, using their oriented runs.

    A repeated zigzag can visually cover both but visit them in reverse.
    Only use evidence when the geometry separates the two directions.
    """
    q=tensor(pm.shape(c))
    if len(q)<2:
        return 0.
    u=q[:2,-1]-q[:2,0]
    if float(u.norm(dim=1).min())<12:
        return 0.
    axes=F.normalize(u,dim=1)
    if float(axes[0]@axes[1])>-.55:
        return 0.
    xy,t=p[:,:,:2],p[:,:,2]
    delta=(xy.roll(-1,1)-xy)*(t>0)[:,:,None]
    length=delta.norm(dim=2)
    progress=length.cumsum(1)-length
    # Compare the initial run with the expected heading; a short flourish
    # is allowed but a whole approach from the opposite side is costly.
    run=u[0].norm()
    v=F.normalize(delta,dim=2)
    projected=(v@axes[0])*length
    region=(progress<run*1.15)&(t>0)
    backward=(-projected).clamp_min(0)*region
    forward=projected.clamp_min(0)*region
    penalty=(backward.sum(1)-forward.sum(1))/run
    details['ordered_entry']=True
    return (penalty+.5).clamp(0,1.5)
