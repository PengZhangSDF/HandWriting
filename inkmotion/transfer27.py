# SPDX-License-Identifier: AGPL-3.0-only
"""Shared cross-content statistics. This is a public, label-conditioned prior.

Keys pair different *public* characters into population rows. No ID is
required for a user's examples. Every projection is computed from the
public corpus, before applying it to the same input alphabet. A user
observation cannot change a projection, an error bar, or the training set.
"""
from __future__ import annotations
from collections import defaultdict
import torch
import torch.nn.functional as F
import numpy as np
from .maps27 import capture, split, P
from .universal import public, tensor
from .gesture_events import padded
from .paper27 import images


def derive(x,online):
    s=x[:,:P]
    a=s[:,:,:16]
    if not online:
        # Never compare unobserved pen times to known contact times.
        return [a.flatten(1),s[:,:,16:48].flatten(1)]
    t=x[:,P:-1]
    return [a.flatten(1),s[:,:,16:48].flatten(1),s[:,:,48:80].flatten(1),
            s[:,:,80:].flatten(1),t[:,:,:80].flatten(1),t[:,:,80:].flatten(1),x[:,-1]]


def public_rows(ids,population):
    # Repeated acquisitions are one population observation. Keep the
    # first record in the public archive, irrespective of its geometry.
    row={}
    for i,k in enumerate(ids):
        row.setdefault(int(k),i)
    return torch.tensor([row.get(w,-1) for w in population],device='cuda')


def cohort(ids):
    groups=[g['train_writers'][:n] for g,n in zip(split()['populations'],(600,240),strict=True)]
    s=set(map(int,ids))
    return max(groups,key=lambda g:len(s.intersection(g)))


def standard(x,idx,y):
    known=idx>=0
    q=x[idx[known]]
    mu=q.mean(0)
    sd=q.std(0,unbiased=False)
    scale=(sd+.72*sd.mean()).clamp_min(.015)
    a=((x[idx]-mu)/scale).clamp(-3.5,3.5)*known[:,None]
    b=((y-mu)/scale).clamp(-3.5,3.5)
    norm=a.square().sum(1).mean().clamp_min(.001).sqrt()
    return a/norm,b/norm


def make_kernel(x,y,ids,online,prior=None):
    # Linear RKHS with separate normalization for each observed modality.
    # Public and held-out matrices never share a row or a normalizer.
    src=derive(x,online)
    out=derive(y,online)
    w=(.23,.09,.16,.17,.125,.125,.10) if online else (.68,.32)
    pairs=[standard(a,ids,b) for a,b in zip(src,out,strict=True)]
    a,b=[torch.cat([v*(f**.5) for v,f in zip(col,w,strict=True)],1) for col in zip(*pairs,strict=True)]
    return (a@a.T if prior is None else prior),b@a.T


def population_input(model,book,styles,template):
    key=tuple(template)
    if not hasattr(model,'library27'):model.library27={}
    share=model.library27
    online=styles[0].online
    labels=tuple(sorted(set().union(*(st.labels for st in styles))))
    positions=[{e.label:e for e in s.examples} for s in styles]
    photos=[images(st) for st in styles]
    by_letter={}
    for c in labels:
        use=[i for i,pos in enumerate(positions) if c in pos]
        ex=[positions[i][c] for i in use]
        cache=(c,key)
        if cache not in share:
            bank=public(c,book,model.allowed,model.exclude)
            idx=public_rows(bank['writer'],template)
            if len(share)>=320:
                del share[next(iter(share))]
            if (idx>=0).sum().item()<.66*len(template):
                share[cache]=None
                continue
            source=capture(tensor(bank['images'])[:,None],tensor(bank['points']))
            # The gram matrix depends only on the public bank and input
            # modality. Never store a reference observation in this cache.
            share[cache]=idx,source.half(),{}
        if share[cache] is None:continue
        idx,source,public_grams=share[cache]
        im=tensor(np.stack([photos[i][c] for i in use]))[:,None]
        measured=capture(im,padded([e.lines for e in ex]) if online else None)
        prior,seen=make_kernel(source.float(),measured,idx,online,public_grams.get(online))
        public_grams[online]=prior
        observe=prior.new_zeros(len(styles),len(template))
        observe[use]=seen
        by_letter[c]=(prior,observe)
    return by_letter


def support_fields(model,book,styles,group):
    """Memoize only in the owning transient context, never on a model.

    Public kernels may be shared. Never place a view of all users on a
    single reference context. Only that user's own vector is retained.
    """
    key=tuple(group)
    todo=[st for st in styles if key not in getattr(st,'transfer27',{})]
    if todo:
        v=population_input(model,book,todo,group)
        for i,s in enumerate(todo):
            if not hasattr(s,'transfer27'):s.transfer27={}
            s.transfer27[key]={c:(x,y[i].clone()) for c,(x,y) in v.items() if c in s.labels}
    items=[s.transfer27[key] for s in styles]
    kernels={}
    for c in sorted(set().union(*(s.keys() for s in items))):
        x=next(s[c][0] for s in items if c in s)
        y=torch.stack([s[c][1] if c in s else x.new_zeros(len(group)) for s in items])
        kernels[c]=x,y
    return kernels


def projections(labels,kernels,c,target):
    # Estimate transfer reliability with the off-diagonal public gram matrices.
    # Relatedness, ridge shrinkage and all transforms below are identical for
    # everyone holding out the same set of characters.
    n=len(target)
    z=target.flatten(1)
    gram=z@z.T/z.size(1)
    gram.fill_diagonal_(0.)
    all_=torch.stack([kernels[r][0] for r in labels])
    all_=all_/all_.diagonal(dim1=1,dim2=2).mean(1).clamp_min(.01)[:,None,None]
    align=F.cosine_similarity((all_*(1.-torch.eye(n,device=z.device))).flatten(1),gram.flatten()[None],dim=1)
    # Remove the dominant across-content correlation before ranking related pairs.
    joint=all_.mean(0)
    diag=torch.eye(n,device=z.device)
    u=(joint*(1-diag)).flatten()
    g=gram.flatten()
    res=g-u*(u@g)/(u@u).clamp_min(.001)
    affinity=F.cosine_similarity((all_*(1-diag)).flatten(1),res[None],dim=1)
    equal=torch.ones_like(align)/len(align)
    scaled=(affinity*53).softmax(0)
    nearest=(affinity*140).softmax(0)
    weights=torch.stack([equal,equal*.68+scaled*.32,scaled,equal*.4+nearest*.6])
    aggregate=(weights@all_.flatten(1)).reshape(len(weights),n,n)
    strength=z.new_tensor([.068,.129,.46,.28])
    reg=aggregate+strength[:,None,None]*diag
    left=torch.linalg.solve(reg,z.expand(len(weights),-1,-1))
    prediction=aggregate@left
    # Diagonal of the ridge projection gives exact leave-one-out residuals.
    shrink=strength[:,None]*torch.linalg.inv(reg).diagonal(dim1=1,dim2=2)
    leave=z-(z-prediction)/shrink.clamp_min(.03)[:,:,None]
    numerator=(leave*z).sum(1)
    denom=leave.square().sum(1).clamp_min(.01)
    trust=((numerator+8)/(denom+10)).clamp(.05,1.45)
    public_gain=(2*leave*z-leave.square()).mean((1,2))
    return weights,left,trust,public_gain,affinity


def forecast(model,book,styles,pool,f):
    if any(pool.char in s.labels for s in styles):raise ValueError('Repeated query')
    group=cohort(pool.bank['writer'])
    idx=public_rows(pool.bank['writer'],group)
    if (idx>=0).sum()<len(group)*.66:return None
    kernels=support_fields(model,book,styles,group)
    sets=defaultdict(list)
    for i,s in enumerate(styles):
        sets[tuple(sorted(set(s.labels)&kernels.keys()))].append(i)
    z=f['z']
    target=z[idx]*(idx>=0)[:,None,None]
    predicted=z.new_zeros(4,len(styles),*z.shape[1:])
    calibrated=torch.zeros_like(predicted)
    records=[]
    for labels,use in sets.items():
        if len(labels)<5:continue
        w,transform,trust,gain,affinity=projections(labels,kernels,pool.char,target)
        seen=torch.stack([kernels[c][1][use] for c in labels])
        part=(w@seen.flatten(1)).reshape(w.size(0),len(use),len(group))
        values=part@transform
        predicted[:,use]=values.reshape_as(predicted[:,use])
        calibrated[:,use]=(values*trust[:,None]).reshape_as(predicted[:,use])
        near=affinity.topk(min(6,len(labels)))
        records.append(dict(n=len(use),alphabet=len(labels),
                       related=[(labels[i],round(v,3)) for v,i in zip(near.values.tolist(),near.indices.tolist())],
                       quality=gain.tolist()))
    return predicted,calibrated,records


def physical_dist(f,estimate):
    mu,sd=f['meta'].chunk(2,-1)
    src=f['z']
    def cosine(a,b):
        return F.normalize(a.flatten(1),dim=1)@F.normalize(b.flatten(1),dim=1).T
    x=estimate*sd+mu
    y=src*sd+mu
    # Actual ink mass, directional strokes, landings and releases, pen travel.
    ink=cosine(x[:,:P,:16],y[:,:P,:16])
    dynamics=cosine(x[:,:P,48:80],y[:,:P,48:80])
    contact=cosine(x[:,:P,80:112],y[:,:P,80:112])
    turn=cosine(x[:,:P,112:],y[:,:P,112:])
    clock=cosine(x[:,P:-1,:80],y[:,P:-1,:80])
    # Width/height, first and last locations, total ink and pen-up count.
    a,b=[u[:,-1] for u in (x,y)]
    error=(a[:,None]-b[None]).abs()
    envelope=error[:,:,:16].mean(2)
    count=error[:,:,112]
    headtail=error[:,:,-8:].mean(2)
    return dict(ink=ink,path=dynamics,lifts=contact,clock=clock,turn=turn,size=envelope,count=count,ends=headtail)


def preference(data):
    return (4.5*data['ink']+1.1*data['path']+.82*data['lifts']+.46*data['clock']+
           .26*data['turn']-1.18*data['size']-.46*data['count']-.25*data['ends'])
