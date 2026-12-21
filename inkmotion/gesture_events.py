# SPDX-License-Identifier: AGPL-3.0-only
"""Infer contacts and reduced stroke coverage from directed continuous segments."""
from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
from . import geometry as geo
from handwriting.pen import pen_model as pm


def tensor(a):
    return torch.as_tensor(a,dtype=torch.float32,device='cuda')


def padded(glyphs):
    data = [geo.pack(geo.center(g,72.)) for g in glyphs]
    p = np.zeros((len(data),max(map(len,data)),3),dtype='f')
    for i,a in enumerate(data):
        p[i,:len(a)] = a
    return tensor(p)


def canonical(c):
    # Use the same canonical stroke samples for every writer and input modality.
    q = pm.shape(c)
    return tensor(q),tensor(geo.unit(np.gradient(q,axis=1)))


@torch.inference_mode()
def events(c,p):
    """Soft evidence, not ground truth. Ignore lifts when projecting onto ink.
    Join measures support from the same pen contact at successive stroke locations.
    A skipped middle stroke can be followed by the same contact two strokes later.
    """
    q,axis = canonical(c)
    n,k = q.shape[:2]
    q,axis = q.flatten(0,1),axis.flatten(0,1)
    out = []
    for z in p.split(96):
        xy,t = z[:,:,:2],z[:,:,2]
        seg = (xy.roll(-1,1)-xy)*(t>0)[:,:,None]
        d = seg.square().sum(-1).clamp_min(1.e-5)
        dx = q.square().sum(1)[None,:,None]+xy.square().sum(-1)[:,None]-2*(q@xy.transpose(1,2))
        proj = q@seg.transpose(1,2)-(xy*seg).sum(-1)[:,None]
        u = (proj/d[:,None]).clamp(0,1)
        distance = (dx - u*(2*proj-u*d[:,None])).clamp_min(.001).sqrt()
        cos = axis@F.normalize(seg,dim=-1).transpose(1,2)
        cost = distance + 4.5*(1-cos)
        cost.masked_fill_((t==0)[:,None],1.e4)
        best,index = cost.min(2)
        index = index.view(-1,n,k)
        support = torch.sigmoid((9.2-best.view(-1,n,k))/2.1)
        contact = F.pad((t[:,:-1]<0).long().cumsum(1),(1,0))
        ids = contact.gather(1,index.flatten(1)).view(-1,n,k)
        # Use the middle of each stroke to avoid counting endpoint crossings.
        middle = slice(2,-2)
        def same_contact(step):
            left,right = ids[:,:-step,middle,None],ids[:,step:,None,middle]
            a,b = index[:,:-step,middle,None],index[:,step:,None,middle]
            mask = (left==right) & (b>=a)
            wt = support[:,:-step,middle,None]*support[:,step:,None,middle]
            return (mask*wt).sum((2,3))/(wt.sum((2,3))+.5)
        coverage = support.mean(-1)
        join = same_contact(1)
        skip = same_contact(2) if n>1 else coverage[:,:0]
        out.append(torch.cat([coverage,join,skip],dim=1))
    return torch.cat(out)
