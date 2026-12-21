# SPDX-License-Identifier: AGPL-3.0-only
"""Generic public transfer of directional reach, stroke arrangement and shape."""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .universal_reach import VISIBLE, DIM
from . import parts
from .universal_structure import description
from .universal_evidence import typography
INPUT=DIM+16
PHOTO=VISIBLE+8
COMPONENTS=128


def component_form(c):
    out=np.zeros(COMPONENTS,'f')
    for name,role,_ in parts.parts(c):
        if not role:
            continue
        token=(name,role[:1])
        h=hashlib.blake2b(('|'.join(token)).encode(),digest_size=16,person=b'ink-reach-v1').digest()
        for off in (0,4,8):
            index=int.from_bytes(h[off:off+4],'little')%COMPONENTS
            sign=1. if h[12+off//4]&1 else -1.
            out[index]+=sign
    out=np.sign(out)*np.log1p(np.abs(out))
    return out


def descriptors(chars):
    return np.stack([np.r_[description(c),typography(c),component_form(c)] for c in chars])


class ReachTransfer(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.form=nn.Sequential(nn.Linear(dim,128),nn.SiLU(),nn.Linear(128,96),nn.LayerNorm(96))
        self.query=nn.Linear(96,96)
        self.key=nn.Linear(96,96)
        self.value=nn.Sequential(nn.Linear(96+INPUT+1,160),nn.SiLU(),nn.Linear(160,128))
        self.out=nn.Sequential(nn.Linear(128+96+INPUT+1,256),nn.SiLU(),nn.Dropout(.08),
                               nn.Linear(256,192),nn.SiLU(),nn.Linear(192,2*INPUT+1))

    def forward(self,x,src,tgt,valid,mode):
        b,n,_=x.shape
        h=self.form(src)
        g=self.form(tgt)
        hs=src[:,:,-COMPONENTS:]
        gt=tgt[:,-COMPONENTS:]
        x=torch.cat([x[:,:,:PHOTO],x[:,:,PHOTO:]*mode[:,None,None]],2)
        relation=F.cosine_similarity(hs,gt[:,None],dim=-1).clamp_min(0)
        logits=(self.query(g).view(b,1,4,24)*self.key(h).view(b,n,4,24)).sum(-1)/4
        logits=logits+relation[:,:,None]*logits.new_tensor([0.,0.8,1.5,2.5])
        v=self.value(torch.cat([h,x,mode[:,None,None].expand(-1,n,1)],2)).view(b,n,4,32)
        weight=logits.float().masked_fill(~valid[:,:,None],-1.e4).softmax(1)
        context=(weight[:,:,:,None]*v).sum(1).flatten(1)
        avg=(x*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)
        out=self.out(torch.cat([g,context,avg,mode[:,None]],1)).float()
        mean,scale=out[:,:-1].chunk(2,1)
        return mean+.5*avg,scale.clamp(-1.6,.8),out[:,-1]


def combine(x,marks):
    return torch.cat([x[...,:VISIBLE],marks[...,:8],x[...,VISIBLE:],marks[...,8:]],-1)
