# SPDX-License-Identifier: AGPL-3.0-only
"""Use reliable repeated stroke neighbourhoods as read-only style evidence.

All content matches are computed from canonical medians without writer names,
query handwriting or metrics. Each support can vote only for the matching
parts of the query. Draw on complete pen-down paths from the public bank.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch
from handwriting.pen import pen_model as pm
from .geometry import unit,length
from .parts import description,parse,OPS
from .fragments26 import F_DIM
from .anchors26 import D
from .ribbon26 import addresses
from .ribbon_reader26 import evidence, rankings


@lru_cache(12000)
def kin(c):
    q=pm.shape(c)
    n=len(q)
    # Bend profiles distinguish a descending hook, an unhooked vertical, and
    # the first leg of an enclosure even when their central segment coincides.
    d=unit(q[:,3:]-q[:,:-3])
    axis=np.hstack([unit(q[:,4]-q[:,0]),unit(q[:,7]-q[:,4]),unit(q[:,-1]-q[:,-4])])
    a=length(np.diff(q,axis=1)).sum(1)
    centres=q.mean(1)
    ids=addresses(c)
    # Include rare non-Unicode strokes when the stroke order is described.
    tag,order=description(c)
    if len(order)==n and tag and tag[0] in OPS:
        for j,k in enumerate(parse(tag)[1:]):
            if not isinstance(k,str) or k in '？?':
                continue
            idx=[i for i,r in enumerate(order) if r and r[0]==j]
            if len(idx)>1 and not ids[idx,1].any():
                ids=ids.copy()
                ids[idx,1]=ord(k)*64+np.arange(len(idx))
    arr=np.column_stack([ids,centres,a,np.arange(n)/max(1,n-1),
                         np.arange(n)==0,np.arange(n)==n-1,axis,d.reshape(n,-1)])
    return arr.astype('f')


def agreement(c,examples,device):
    q=torch.as_tensor(kin(c),device=device)
    u=torch.as_tensor(np.concatenate([kin(k) for k in examples]),device=device)
    # Compare single strokes and matching ordered pairs. Column 5 is the
    # ordinal in the character, columns 6 and 7 are boundary indicators.
    dist=((q[:,None,2:4]-u[None,:,2:4])/21).square().sum(2)
    aspect=((q[:,None,4]+15)/(u[None,:,4]+15)).log().abs()
    time=(q[:,None,5]-u[None,:,5]).abs()
    ends=(q[:,None,6:8]-u[None,:,6:8]).abs().sum(2)
    axis=((q[:,None,8:14]-u[None,:,8:14]).square().sum(2)/3)
    curve=((q[:,None,14:]-u[None,:,14:]).square().mean(2)*2)
    whole=((q[:,None,0]==u[None,:,1])|(q[:,None,1]==u[None,:,0])).float()
    part=((q[:,None,1]>0)&(q[:,None,1]==u[None,:,1])).float()
    related=(part+whole).clamp_max(1)
    affinity=(-.55*dist-1.5*aspect-1.8*time-.75*ends-2*curve-1.7*axis).exp()
    same=(related*(-.11*dist-.34*aspect-.24*time-.28*ends-.6*curve).exp())
    w=(5*affinity**2+22*same**2)
    # An ordered pair crossing between two example characters is not a join.
    pair=w*0
    if len(q)>1 and len(u)>1:
        pair[:-1,:-1]=(w[:-1,:-1]*w[1:,1:]).sqrt()*(1-u[None,:-1,7])
    return w,pair,same


def matching_styles(styles,pool):
    labels=tuple(dict.fromkeys(k for s in styles for k in s.labels))
    c=pool.char
    dev=pool.observations.device
    values=agreement(c,labels,dev)
    a=np.cumsum([0]+[len(kin(k)) for k in labels])
    keys={k:np.arange(a[i],a[i+1]) for i,k in enumerate(labels)}
    records=[]
    for style in styles:
        # When an example is missing, only the available columns are gathered.
        cols=np.concatenate([keys[k] for k in style.labels])
        w,p,s=[x[:,cols] for x in values]
        x,z,_=style.paths
        m,sd=x[:,-2*F_DIM:].chunk(2,1)
        raw=z[:,D:]*sd+m
        # Remove the measured component's baseline. Repeated deviations from
        # population pen position are useful even with a differently sized part.
        def vote(weights,z):
            return (weights@z)/(2.4+weights.sum(1,keepdim=True))
        def reliability(weights):
            mass=weights.sum(1)
            return (mass/(4.+mass)).clamp_max(1.)
        records.append((vote(w,z),vote(p,z),vote(w,raw),reliability(w),reliability(p),s.sum(1)))
    return tuple(torch.stack(g) for g in zip(*records,strict=True))


def similarity(z,goal):
    # Saturate rare directions while rewarding a deliberate shared deviation
    # from the average, so a tiny loop is not interchangeable with a corner.
    ref=goal[:,None].clamp(-2.1,2.1)
    val=z[None].clamp(-2.8,2.8)
    return ((ref*val)-.16*(val*val)).mean(-1)


def signatures(styles,pool,a):
    q,z,names,keys,y=pool.path_evidence
    e=a['paths']
    n=len(q)
    target,adj,raw,wt,pair,count=matching_styles(styles,pool)
    # Match actual order of contacts, including a lift before the last flick.
    connections=[1,D+79]
    join=similarity(z[:,:,connections],adj[:,:,connections])
    focus=(1.+count.clamp_max(3)*.65)
    use=pair*focus
    relation=(join*use[:,None]).sum(2)/use.sum(1,keepdim=True).clamp_min(.7).sqrt()
    body=similarity(z,target)
    strong=(wt*focus)
    global_=(body*strong[:,None]).sum(2)/strong.sum(1,keepdim=True).clamp_min(.7).sqrt()
    # Entrance and exit vectors for isolated leading and trailing gestures.
    front=[D+i for i in range(16,26)]
    back=[D+52+i for i in range(6,16)]
    end=similarity(z[:,-1,back],target[:,-1,back])*wt[:,-1:]
    start=similarity(z[:,0,front],target[:,0,front])*wt[:,:1]
    point=similarity(z[:,:,[4,5,7,14,15]],target[:,:,[4,5,7,14,15]])
    pos=(point*strong[:,None]).sum(2)/strong.sum(1,keepdim=True).clamp_min(1).sqrt()
    # A matching final component gives direct evidence for the distance
    # through which a return hook turns, even when the body is quite different.
    value=global_+.31*relation+.22*pos+.6*end+.38*start
    return dict(match=value,contact=relation,final=end,first=start,body=global_,
                position=pos,stats=(target,adj,raw,wt,pair,count))
