# SPDX-License-Identifier: AGPL-3.0-only
"""Shared projections to infer body and gesture, with public residual tests."""
from __future__ import annotations
from collections import defaultdict
import torch
from .measure27 import facts,expect
from .transfer27 import public_rows,cohort,support_fields
from .universal import tensor


def linears(templates,gram):
    # Gram matrices are made only from public rows of different characters.
    # Each embedding can receive an extra vote if it covaries specifically
    # with this character's motion. No writing to the model weights.
    n=templates.shape[0]
    diag=torch.eye(n,device=templates.device)
    gram=gram/gram.diagonal(dim1=1,dim2=2).mean(1).clamp_min(.001)[:,None,None]
    rows=(gram*(1-diag)).flatten(1)
    joint=rows.mean(0)
    y=(templates@templates.T/templates.size(1)*(1-diag)).flatten()
    rem=y-joint*((y@joint)/joint.square().sum().clamp_min(.01))
    gain=(rows@rem)/(rows.norm(dim=1)*y.norm()).clamp_min(.001)
    equal=torch.ones_like(gain)/len(gain)
    related=(gain*83.).softmax(0)
    direct=(gain*214.).softmax(0)
    weights=torch.stack([equal,.50*equal+.50*related,.25*equal+.75*direct])
    factors=gram.new_tensor([.11,.21,.39])
    x=(weights@gram.flatten(1)).reshape(len(weights),n,n)
    inverse=torch.linalg.inv(x+diag*factors[:,None,None])
    projection=inverse@templates
    # Exact leave-one-public-row-out errors for each output dimension.
    deviations=projection/inverse.diagonal(dim1=1,dim2=2).clamp_min(.002)[:,:,None]
    predictions=templates-deviations
    vx=predictions.square().mean(1)
    vy=templates.square().mean(0)
    corr=(predictions*templates).mean(1)
    quality=((corr.clamp_min(0.).square())/(vx*vy+.0006)).sqrt()
    mix=((quality-quality.mean(0))*21).softmax(0)
    factor=((corr+.017)/(vx+.022)).clamp(.2,1.55)
    return weights,projection*(factor*mix)[:,None],(quality*mix).sum(0)


def pose(model,styles,pool,prior,book):
    group=cohort(pool.bank['writer'])
    index=public_rows(pool.bank['writer'],group)
    obs=facts(tensor(pool.bank['points']))
    recipe={k:expect(t,prior) for k,t in obs.items()}
    for v in recipe.values():
        v['goal']=v['posterior'].clone()
        v['trust']=torch.zeros_like(v['posterior'])
    if (index>=0).sum()<len(index)*.7:return recipe
    kernels=support_fields(model,book,styles,group)
    groups=defaultdict(list)
    for i,s in enumerate(styles):
        labels=tuple(sorted(set(s.labels)&kernels.keys()))
        if len(labels)>=6:groups[labels].append(i)
    base=torch.cat([v['z'] for v in recipe.values()],1)
    z=base[index]*(index>=0)[:,None]
    sizes=[v['z'].size(1) for v in recipe.values()]
    for labels,use in groups.items():
        gram=torch.stack([kernels[c][0] for c in labels])
        w,common,quality=linears(z,gram)
        measure=torch.stack([kernels[c][1][use] for c in labels])
        x=(w@measure.flatten(1)).reshape(len(w),len(use),len(group))
        estimate=(x@common).sum(0)
        confidence=((quality-.083)*1.73).clamp(.0,1.)
        for k,y,q in zip(recipe,estimate.split(sizes,1),confidence.split(sizes),strict=True):
            v=recipe[k]
            v['goal'][use]=torch.lerp(v['posterior'][use],1.25*y,.79*q)
            v['trust'][use]=q
    return recipe
