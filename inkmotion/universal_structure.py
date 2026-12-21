# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-character matching of handwritten components on the extended fold."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from handwriting.pen import pen_model as pm
from handwriting.pen import pen_structure
from . import parts
SLOTS=4
D=11
INPUT=SLOTS*D+2


@lru_cache(6000)
def roles(c):
    op,names,groups=pen_structure.components(c)
    if len(groups)!=len(pm.shape(c)) or not op or len(names)>3:
        return '',(),np.zeros(len(pm.shape(c)),dtype=np.int32)
    return op,names,groups


def planes(c,device):
    """Soft support across boundaries. Missing labels use whole ink only."""
    op,names,groups=roles(c)
    q=torch.as_tensor(pm.shape(c),device=device)
    axis=torch.arange(48,device=device,dtype=torch.float32)*2-47
    y,x=torch.meshgrid(axis,axis,indexing='ij')
    grid=torch.stack([x,y],-1).reshape(-1,2)
    dist=torch.cdist(grid,q.flatten(0,1)).view(len(grid),len(q),-1).amin(2)
    basis=torch.zeros(len(grid),SLOTS,device=device)
    basis[:,0]=1
    if names:
        groups=torch.as_tensor(groups,device=device)
        sub=torch.stack([dist.masked_fill(groups[None]!=j,1.e4).amin(1) for j in range(len(names))],1)
        basis[:,1:len(names)+1]=(-sub/4.).softmax(1)
    # Coverage is measured on the ink side of each region. A gap near
    # the median can reflect an omission, a displacement, or both.
    near=torch.exp(-dist.amin(1).square()/72)
    x,y=x.flatten()/36,y.flatten()/36
    fields=torch.stack([torch.ones_like(x),x,y,x*x,x*y,y*y,near,
                        (x<0).float(),(y<0).float(),x.abs(),y.abs()],1)
    return (basis[:,:,None]*fields[:,None,:]).flatten(1)


def measure(c,images):
    grid=planes(c,images.device)
    ink=images.float().flatten(1)
    ink=ink/ink.amax(1,keepdim=True).clamp_min(.001)
    length=ink.sum(1,keepdim=True).clamp_min(.01)
    a=(ink@grid).view(len(ink),SLOTS,D)
    mass=a[:,:,:1]
    ratio=mass/length[:,:,None]
    u=a[:,:,1:]/mass.clamp_min(.01)
    x,y,xx,xy,yy=u[:,:,:5].unbind(2)
    sx=(xx-x.square()).clamp_min(0).sqrt()
    sy=(yy-y.square()).clamp_min(0).sqrt()
    observed=torch.cat([ratio,torch.stack([x,y,sx,xy-x*y,sy],2),u[:,:,5:]],2)
    # Axis-aligned outline spans record unusually narrow or flat bodies.
    binary=ink.view(-1,48,48)>.19
    spans=[]
    for axis in [1,2]:
        present=binary.any(axis).float()
        spans.append((48-present.argmax(1)-present.flip(1).argmax(1)).float()/36)
    return torch.cat([observed.flatten(1),torch.stack(spans,1)],1)


def normalized(a):
    mean=a.mean(0)
    floor=a.new_tensor([.025,.03,.03,.016,.008,.016,.03,.04,.04,.025,.025]*SLOTS+[.03,.03])
    sd=a.std(0,unbiased=False).clamp_min(floor)
    return ((a-mean)/sd).clamp(-3.5,3.5),mean,sd


@lru_cache(6000)
def description(c):
    op,names,groups=roles(c)
    q=pm.shape(c)
    span=np.ptp(q,axis=(0,1))/72
    size=[]
    for i in range(3):
        sub=q[groups==i] if i<len(names) else q[:0]
        size.extend(np.r_[sub.mean((0,1))/36,np.ptp(sub,axis=(0,1))/72,len(sub)/12]
                    if len(sub) else np.zeros(5))
    return np.r_[[op==k for k in parts.OPS],len(q)/12,span,size].astype('f')


class Transfer(nn.Module):
    """Contrast a real writer's query against alternative hands for that glyph."""
    def __init__(self,d):
        super().__init__()
        self.form=nn.Sequential(nn.Linear(d,80),nn.SiLU(),nn.Linear(80,64))
        self.q=nn.Linear(64,64)
        self.k=nn.Linear(64,64)
        self.v=nn.Sequential(nn.Linear(64+INPUT,160),nn.SiLU(),nn.Linear(160,128))
        self.predict=nn.Sequential(nn.Linear(64+128+INPUT,256),nn.SiLU(),nn.Dropout(.1),
                                   nn.Linear(256,128),nn.SiLU(),nn.Linear(128,64+INPUT))
        self.observe=nn.Sequential(nn.Linear(INPUT+64,160),nn.SiLU(),nn.Linear(160,64))

    def forward(self,x,src,tgt,shared,mask,choices):
        b,n,_=x.shape
        h=self.form(src)
        g=self.form(tgt)
        logits=(self.q(g).view(b,1,4,16)*self.k(h).view(b,n,4,16)).sum(-1)/4
        logits=logits+shared[:,:,None]*logits.new_tensor([0.,0.,1.5,3.])
        w=logits.float().masked_fill(~mask[:,:,None],-1.e4).softmax(1)
        z=self.v(torch.cat([x,h],-1)).view(b,n,4,32)
        ctx=(w[:,:,:,None]*z).sum(1).flatten(1)
        avg=(x*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        code,forecast=self.predict(torch.cat([g,ctx,avg],1)).float().split([64,INPUT],1)
        y=self.observe(torch.cat([choices,g[:,None].expand(-1,choices.size(1),-1)],-1)).float()
        return 12*F.cosine_similarity(code[:,None],y,dim=2),forecast


class StructureReader:
    def __init__(self,params):
        net=Transfer(params['dim'])
        net.load_state_dict(params['state'])
        self.net=net.eval().requires_grad_(False).cuda()
        self.statistics={}

    def candidates(self,c,bank):
        images=torch.as_tensor(bank['images'],device='cuda')
        obs=measure(c,images)
        a,mean,sd=normalized(obs)
        geom=torch.cat([torch.as_tensor(description(c),device='cuda'),mean[-2:]])
        self.statistics[c]=(mean,sd,geom)
        return a

    def reference(self,model,book,examples):
        x,geom=[],[]
        for e in examples:
            if e.label not in self.statistics:
                self.candidates(e.label,model.bank(e.label,book))
            mu,sd,g=self.statistics[e.label]
            obs=measure(e.label,torch.as_tensor(e.image[None],device='cuda'))[0]
            x.append(((obs-mu)/sd).clamp(-3.5,3.5))
            geom.append(g)
        return dict(x=torch.stack(x)[None],geom=torch.stack(geom)[None],
                    labels=[e.label for e in examples])

    def infer(self,c,style,options,details):
        t=options['structure']
        mu,sd,g=self.statistics[c]
        labels=style['labels']
        if c in labels:
            raise ValueError('Reference overlap')
        def names(ch):
            op,parts,_=roles(ch)
            return {(op,i,n) for i,n in enumerate(parts) if n not in '？?'}
        query=names(c)
        common=[bool(query&names(k)) for k in labels]
        shared=torch.tensor([common],device=t.device)
        logits,target=self.net(style['x'],style['geom'],g[None],shared,
                               torch.ones_like(shared),t[None])
        if not torch.isfinite(logits).all():
            raise ValueError('Invalid structure likelihood')
        proposal=mu+sd*target[0]
        details.update(structure_evidence_range=float(logits.max()-logits.min()),
                       matching_radicals=[k for k,ok in zip(labels,common) if ok],
                       inferred_extent=proposal[-2:].tolist(),
                       component_positions=proposal[:-2].view(SLOTS,D)[1:1+len(roles(c)[1]),1:5].tolist())
        # Both matching terms in the main decoder are contrastive logits.
        return logits[0]-logits.mean()
