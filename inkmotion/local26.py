# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-attention from nominal stroke neighbourhoods to observed gestures."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F
from .anchors26 import D


class GestureReader(nn.Module):
    def __init__(self,dim,width=96):
        super().__init__()
        self.width=width
        self.form=nn.Sequential(nn.Linear(dim,width),nn.LayerNorm(width),nn.SiLU(),
                                nn.Linear(width,width),nn.LayerNorm(width))
        self.read=nn.Sequential(nn.Linear(width+D+1,width),nn.SiLU(),nn.Linear(width,width))
        self.key=nn.Linear(width,width)
        self.ask=nn.Linear(width,width)
        self.focus=nn.Linear(width,width)
        self.value=nn.Linear(width,width)
        self.update=nn.Sequential(nn.Linear(2*width,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
        self.output=nn.Sequential(nn.Linear(3*width,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.10),
                                  nn.Linear(192,128),nn.SiLU(),nn.Linear(128,2*D))

    def forward(self,forms,z,valid,query,online):
        b,n,d=forms.shape
        x=self.form(forms)
        q=self.form(query)
        obs=self.read(torch.cat([x,z,online[:,None,:].expand(-1,n,1)],-1))
        def heads(t):
            return t.view(b,-1,4,self.width//4).transpose(1,2)
        mask=valid[:,None,None,:]
        def attend(q,k,v):
            return F.scaled_dot_product_attention(heads(q),heads(k),heads(v),
                attn_mask=mask).transpose(1,2).reshape(b,-1,self.width)
        # First compare stroke geometry, then check observations in context.
        a=attend(self.ask(q),self.key(x),obs)
        question=self.update(torch.cat([q,a],-1))
        near=attend(self.focus(question),self.key(x)+obs,self.value(obs))
        change,spread=self.output(torch.cat([q,a,near],-1)).float().chunk(2,-1)
        return change,spread.clamp(-1.3,.6)
