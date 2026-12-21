# SPDX-License-Identifier: AGPL-3.0-only
"""Train a single layout decoder over paired handwriting by different authors.

Use the other writer's glyph as the source. Target style comes from a
non-overlapping support partition of the same public handwriting series.
No per-writer fitting; all writers share the same encoder and field decoder.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .universal import shape_stats, tensor
from . import geometry as geo


def features(im):
    """Distribution of mass and empty space at multiple scales."""
    row=im.mean(3)
    col=im.mean(2)
    v=torch.cat([row,col],1)
    cdf=v.cumsum(-1)/v.sum(2,keepdim=True).clamp_min(.001)
    return torch.cat([F.avg_pool1d(cdf,4).flatten(1),shape_stats(im)],1)


def condition(z,residual):
    return torch.cat([6*F.normalize(z,dim=1),residual.clamp(-2.8,2.8)],1)


def coords(a):
    axis=torch.linspace(-1,1,24,device=a.device)
    y,x=torch.meshgrid(axis,axis,indexing='ij')
    return torch.stack([x,y])[None].expand(len(a),-1,-1,-1)


def limited(f):
    d1=f.diff(dim=3).square().sum(1).amax((1,2))
    d2=f.diff(dim=2).square().sum(1).amax((1,2))
    lipschitz=((d1+d2)+1.e-6).sqrt()*(f.size(-1)-1)/96.
    return f*(.64/lipschitz.clamp_min(.01)).clamp_max(1.)[:,None,None,None]


def at(f,xy):
    return F.grid_sample(f,xy[:,None]/48,mode='bilinear',padding_mode='border',
                         align_corners=True).squeeze(2).transpose(1,2)


def optical_islands(im):
    import cv2
    _,lab,stats,_=cv2.connectedComponentsWithStats((im>54).astype('uint8'),8)
    area=np.bincount(lab.ravel(),minlength=len(stats))[1:]
    area=area[area>=3]
    return [len(area),np.sqrt(area).sum()/max(1,np.sqrt(area.sum())),area.max(initial=0)/max(1,area.sum())]


class LayoutReader:
    def __init__(self,state,public_context,ids):
        self.net=Layout()
        self.net.load_state_dict(state)
        self.net=self.net.eval().requires_grad_(False).cuda()
        self.public_context=public_context.cuda()
        self.indices={int(k):i for i,k in enumerate(ids)}
        self._norms={}
        self._islands={}

    def reference(self,model,book,examples,style):
        features_observed=[]
        disconnected=[]
        for r in examples:
            if r.label not in self._norms:
                bank=model.bank(r.label,book)
                x=features(tensor(bank['images'])[:,None]/255.)
                u=tensor([optical_islands(a) for a in bank['images'][::6]])
                self._norms[r.label]=(x.mean(0),x.std(0).clamp_min(.02),
                                      u.mean(0),u.std(0).clamp_min(.08))
            mu,sd,n,s=self._norms[r.label]
            residual=(features(tensor(r.image)[None,None]/255.)[0]-mu)/sd
            features_observed.append(residual.clip(-2.8,2.8))
            disconnected.append(((tensor(optical_islands(r.image))-n)/s).clamp(-2.8,2.8))
        features_observed=torch.stack(features_observed)
        return dict(style=condition(style['z'].mean(0,keepdim=True),features_observed.mean(0,keepdim=True)),
                    residual=features_observed,islands=torch.stack(disconnected))

    def infer(self,episode,options,attn,score):
        bank=options['bank']
        s=episode['layout']
        im=tensor(bank['images'])[:,None]/255.
        mode=int(episode['online'])
        source_ids=torch.tensor([self.indices.get(int(w),-1) for w in bank['writer']],device='cuda')
        reference=self.public_context[source_ids.clamp_min(0),mode]*(source_ids>=0)[:,None]
        # Local homologues enter as observations. Global writer posture and
        # word-specific spatial positioning remain separate.
        r=s['residual']
        target=attn@r
        layout=features(im)
        norm=((layout-layout.mean(0))/layout.std(0).clamp_min(.02)).clip(-3.,3.)
        proto=s['style'].clone()
        proto[:,128:]=target
        shape_error=((norm-target).abs()*target.abs().clip(.15,2.))
        deviation=shape_error[:,:24].mean(1)+.64*shape_error[:,24:].mean(1)
        # A broad, compact or unorthodox form may deviate from the average.
        # Use an anonymous local exemplar distribution for the final choice.
        value=score-1.15*deviation
        if not mode:
            observed=attn@s['islands']
            identity=(int(bank['ids'][0]),int(bank['ids'][-1]),len(bank['ids']))
            if identity not in self._islands:
                self._islands[identity]=tensor([optical_islands(a) for a in bank['images']])
            key=self._islands[identity]
            z=((key-key.mean(0))/key.std(0).clamp_min(.08)).clamp(-3.,3.)
            value=value-.88*torch.abs(z-observed).mean(1)
        ix=int(value.argmax())
        delta=proto-reference[ix:ix+1]
        f,spatial=self.net(im[ix:ix+1],im.mean(0,keepdim=True),delta)
        return ix,f,spatial

    def transform(self,lines,flow):
        # All original lifts remain distinct and points that coincided still
        # coincide. Sample the field densely enough to keep pen curvature.
        pieces=[geo.station(s,.85)[0] for s in lines]
        q=tensor(np.vstack(pieces))[None]
        deformed=(q+at(flow,q))[0].cpu().numpy()
        out=np.split(deformed,np.cumsum(list(map(len,pieces)))[:-1])
        return geo.center(out,74.)


class Layout(nn.Module):
    def __init__(self):
        super().__init__()
        self.src=nn.Sequential(nn.Conv2d(4,48,3,padding=1),nn.SiLU(),
            nn.Conv2d(48,80,3,stride=2,padding=1),nn.GroupNorm(8,80),nn.SiLU())
        self.style=nn.Sequential(nn.Linear(162,256),nn.SiLU(),nn.Linear(256,160))
        self.encoder=nn.Sequential(nn.Conv2d(80,96,3,padding=1),nn.SiLU(),nn.Conv2d(96,96,3,padding=1),
            nn.GroupNorm(8,96),nn.SiLU())
        self.refine=nn.Sequential(nn.Conv2d(96,64,3,padding=1),nn.SiLU(),nn.Conv2d(64,2,3,padding=1))
        self.shape=nn.Sequential(nn.Linear(162,128),nn.SiLU(),nn.Linear(128,34))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self,img,ref,style):
        x=F.avg_pool2d(torch.cat([img,ref],1),2)
        x=self.src(torch.cat([x,coords(x)],1))
        a,b=self.style(style).chunk(2,dim=1)
        x=(1+a[:,:,None,None])*x+b[:,:,None,None]
        h=self.encoder(x)
        field=self.refine(h).float()
        return limited(F.avg_pool2d(10.*torch.tanh(field),3,1,1,count_include_pad=False)),self.shape(style).float()
