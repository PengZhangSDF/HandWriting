# SPDX-License-Identifier: AGPL-3.0-only
"""Model cross-character dependencies of physical, locally aligned landmarks.

For each region separately, estimate how much of the variation of the
public exemplars can be recovered from corresponding variations at each
of the other letters. The small-rank projections depend on the known
alphabet, but never on the reference values or the query handwriting.
"""
from __future__ import annotations
from collections import defaultdict
import torch
import numpy as np
from .token27 import segments, normalize, stats
from .transfer27 import public_rows,cohort,public,tensor
from .rhythm27 import matches


def library(model,book,r,group):
    if not hasattr(model,'corpora27'):model.corpora27={}
    db=model.corpora27
    key=(r,tuple(group))
    if key not in db:
        item=public(r,book,model.allowed,model.exclude)
        idx=public_rows(item['writer'],group)
        if len(db)>=320:del db[next(iter(db))]
        if (idx>=0).sum().item()<len(group)*.7:
            db[key]=None
            return None
        paths=tensor(item['points'])[idx]
        y,a,b,ok=segments(r,paths)
        keep=ok&(idx>=0)[:,None]
        meta=stats(y,keep)
        z=normalize(y,meta).clamp(-2.6,2.6)*keep[:,:,None]
        db[key]=(z[:,:,:32].permute(1,2,0).contiguous().half(),meta)
    return db[key]


def relation(a,z,prior,test):
    # y is [part, component, public]; solve a sparse system for each motion.
    # Keep strong correlations but penalize accidental correlations of
    # unrelated quantities (e.g. an upper horizontal and a lower dot).
    d=a.size(1)
    n=a.size(-1)
    fit=z.flatten(0,1)
    y=a.flatten(0,1)
    cov=y@fit.T/n
    diag=(torch.arange(d,device=a.device)[:,None]==torch.arange(d,device=a.device))
    marked=diag.repeat(len(a),len(z))
    scale=prior.repeat_interleave(d,dim=0).repeat_interleave(d,dim=1)
    weight=(.86+.14*scale)
    rank=cov.abs()*weight+.018*scale+.039*marked+.023*(cov>0)*marked+.039*marked*scale
    k=min(14,len(fit))
    v,key=rank.topk(k)
    effect=cov.gather(1,key)
    bias=v-effect.abs()*weight.gather(1,key)
    energy=(v-2.91/(n**.5)).clamp_min(0)
    size=torch.eye(k,device=z.device)
    data=fit[key]
    gram=data@data.transpose(1,2)/n
    # Let genuinely recurrent associations dominate isolated coincidences.
    regular=.14+.58*(.052/(energy+.052))
    rhs=effect*energy/(energy+.043)
    common=torch.linalg.solve(gram+size*regular[:,:,None],rhs[:,:,None])[:,:,0]
    predicted=(common*effect).sum(1).clamp(0,1).sqrt()
    estimates=(test.flatten(1)[:,key]*common).sum(2)
    return estimates.reshape(len(test),len(a),d),predicted.reshape(len(a),d)


def calculate(model,styles,pool,desc,book):
    c=pool.char
    if any(c in st.labels for st in styles):raise ValueError('Independent cues required')
    group=cohort(pool.bank['writer'])
    idx=public_rows(pool.bank['writer'],group)
    n=len(group)
    if int((idx>=0).sum())<n*.7:return None
    labels=sorted(set().union(*(st.ranges27.keys() for st in styles)))
    source={r:value for r in labels if (value:=library(model,book,r,group)) is not None}
    if not source:return None
    groups=defaultdict(list)
    for j,st in enumerate(styles):groups[tuple(sorted(st.ranges27.keys()&source.keys()))].append(j)
    target=(desc['z'][idx,:,:32].clamp(-2.65,2.65)*desc['valid'][idx,:,None]*(idx>=0)[:,None,None]).permute(1,2,0)
    guess=desc['mu'][:,:,:32].clone()
    trust=torch.zeros_like(guess)
    for refs,use in groups.items():
        if len(refs)<4:continue
        data=[]
        observations=[]
        prior=matches(c,refs)
        weight=[]
        for r in refs:
            z,frame=source[r]
            data.append(z.float())
            ex=torch.stack([styles[j].ranges27[r][1] for j in use])
            valid=torch.stack([styles[j].ranges27[r][-1] for j in use])
            observations.append(normalize(ex,frame)[:,:,:32].clamp(-2.65,2.65)*valid[...,None])
            links=np.zeros((len(target),len(z)),'f')
            for i,rows in prior.items():
                for value,label,k,exact in rows:
                    if label==r:
                        links[i,k]=min(1.,value+.26*exact)
            weight.append(links)
        matrix=torch.cat(data)
        seen=torch.cat(observations,1)
        prob=tensor(np.hstack(weight))
        # Avoid a huge pairwise matrix on long characters.
        out=[relation(a,matrix,link,seen) for a,link in zip(target.split(6),prob.split(6),strict=True)]
        guess[use]=torch.cat([r[0] for r in out],1)
        trust[use]=torch.cat([r[1] for r in out],0)
    return guess,trust


def reinforce(desc,links,prior=None,boost=1.):
    if links is None:return desc
    z,trust=links
    out=desc.copy()
    base,scale=desc['frame'].chunk(2,1)
    conf=((trust-.17)*1.61).clamp(.06,.73)
    mean=desc['mu'][:,:,:32]
    if prior is not None:
        near=(prior@desc['z'].flatten(1)).view_as(desc['mu'])
        mean=.69*mean+.31*near[:,:,:32]
    robust=torch.lerp(mean,z*1.38,conf)
    shape=torch.cat([robust*boost,desc['mu'][:,:,32:]],2)
    est=base+shape*scale
    logit=desc['contacts']
    q=torch.lerp(logit,(base[:,14:16]+scale[:,14:16]*z[:,:,14:16]*1.38).clamp(.02,.98),
                 conf[:,:,14:16]*.68)
    out.update(mu=shape,estimate=est,contacts=q,rel=trust)
    return out
