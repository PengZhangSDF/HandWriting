# SPDX-License-Identifier: AGPL-3.0-only
"""Estimate uncertainty in stroke geometry from purely optical observations.

A photograph cannot prove a particular contact state. Measure on public
trajectories how predictive the images of the *other letters* are and keep
the population prior when these visual relationships are weak.
"""
from __future__ import annotations
from collections import defaultdict
import torch
from .token27 import partition,median,segments,normalize,stats
from .evidence27 import linears
from .transfer27 import cohort,public_rows,support_fields,tensor
from .variants27 import strike


def guess(model,book,styles,pool,weight):
    if any(s.online or pool.char in s.labels for s in styles):raise ValueError('Expected independent photographs')
    group=cohort(pool.bank['writer'])
    idx=public_rows(pool.bank['writer'],group)
    good=idx>=0
    if int(good.sum())<len(group)*.68:return None
    bank=tensor(pool.bank['points'])
    c=pool.char
    y,_,_,ok=segments(c,bank)
    frame=stats(y,ok)
    z=normalize(y,frame).clamp(-2.68,2.68)*ok[:,:,None]
    target=z[idx[good],:,:32].flatten(1)
    kernels=support_fields(model,book,styles,group)
    groups=defaultdict(list)
    for j,s in enumerate(styles):
        labels=tuple(sorted(set(s.labels)&kernels.keys()))
        groups[labels].append(j)
    centre,dev=frame.chunk(2,-1)
    post=(weight@z.flatten(1)).reshape(len(styles),*z.shape[1:])
    mean=post[:,:,:32].clone()
    quality=torch.zeros_like(mean)
    for labels,ids in groups.items():
        if len(labels)<6:continue
        gram=torch.stack([kernels[r][0][good][:,good] for r in labels])
        w,a,q=linears(target,gram)
        measure=torch.stack([kernels[r][1][ids][:,good] for r in labels])
        x=(w@measure.flatten(1)).reshape(len(w),len(ids),-1)
        estimate=(x@a).sum(0).reshape(len(ids),-1,32)
        trust=((q-.068)*1.89).clamp(.0,1.).reshape(-1,32)
        mean[ids]=torch.lerp(mean[ids],1.32*estimate,.84*trust)
        quality[ids]=trust
    estimate=centre+dev*torch.cat([mean,post[:,:,32:]],2)
    importance=(quality*.81).clamp(.0,.9)
    prob=torch.lerp(centre[:,14:16],estimate[:,:,14:16],.71+.29*quality[:,:,14:16]).clamp(.03,.97)
    return dict(frame=frame,n=len(median(c)),layout=torch.tensor(partition(c),device=bank.device),
                estimate=estimate,sd=-importance*.52,contacts=prob,rel=quality)


def grade(c,seq,desc,j):
    zeros=seq.new_zeros(len(seq))
    if desc is None:return {k:zeros for k in ('hit','specific','edge','structure','span','gesture')}
    measured=segments(c,seq)
    y=measured[0]
    active=measured[-1]
    match,variation,edge=strike(seq,desc,measured,j)
    shift=normalize(y,desc['frame'])[:,:,:32].clamp(-2.8,2.8)
    target=normalize(desc['estimate'][j],desc['frame'])[:,:32]
    relevance=desc['rel'][j]
    error=(shift-target*1.31).abs()
    importance=(.54+.72*relevance)*active[:,:,None]
    sim=(shift*target*.81-.49*torch.where(error<1.,error.square()*.5,error-.5))*importance
    width=sim[:,:,:4].mean((1,2))
    body=sim[:,:,:14].mean((1,2))
    motion=sim[:,:,14:].mean((1,2))
    return dict(hit=match,specific=variation,edge=edge,structure=body,span=width,gesture=motion)
