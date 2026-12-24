# SPDX-License-Identifier: AGPL-3.0-only
"""Direction/spacing, style and content encoder for 48px ink masks."""
import torch
from torch import nn
import torch.nn.functional as F


def conv(cin,cout,stride=1,k=3):
    return nn.Sequential(nn.Conv2d(cin,cout,k,stride,k//2,bias=False),
                         nn.BatchNorm2d(cout),nn.SiLU())


class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.body = nn.Sequential(conv(c,c),nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c))

    def forward(self,x):
        return F.silu(x+self.body(x))


class Encoder(nn.Module):
    """Styles pool textures and relative spacing. Reading features keep layout."""
    def __init__(self,style_only=False):
        super().__init__()
        self.level1 = nn.Sequential(conv(1,24),conv(24,40,2),Block(40))
        self.level2 = nn.Sequential(conv(40,72,2),Block(72),Block(72))
        self.level3 = nn.Sequential(conv(72,112,2),Block(112),Block(112))
        self.texture = nn.Sequential(conv(112,96,k=1),Block(96))
        self.style = nn.Sequential(nn.Linear(416,256,bias=False),nn.BatchNorm1d(256),nn.SiLU(),
                                   nn.Linear(256,128,bias=False),nn.BatchNorm1d(128))
        if not style_only:
            self.read = nn.Sequential(conv(112,160),Block(160),conv(160,192,2),Block(192))
            self.project = nn.Sequential(nn.Linear(192*3*3,256,bias=False),nn.BatchNorm1d(256))

    def forward(self,x,*,features=False,style_only=False):
        a = self.level1(x)
        b = self.level2(a)
        c = self.level3(b)
        t = self.texture(c)
        stats = []
        for k in (a,b,t):
            v = k.float()
            stats.extend((v.mean((2,3)),(v.square().mean((2,3))+1.e-5).sqrt()))
        style = self.style(torch.cat(stats,1)).float()
        if style_only or not hasattr(self,'read'):
            return style
        last = self.read(c)
        content = self.project(last.flatten(1)).float()
        if features:
            return style,content,(a,b,c,last)
        return style,content

    @torch.no_grad()
    def summarize(self,stack,batch=64):
        z = torch.cat([self(v,style_only=True) for v in stack.split(batch)])
        return z.mean(0,keepdim=True)
