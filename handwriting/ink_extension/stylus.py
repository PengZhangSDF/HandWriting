# SPDX-License-Identifier: AGPL-3.0-only
"""Reference-guided stroke rewriter. Shares no alphabet or author embeddings."""
import torch
from torch import nn
import torch.nn.functional as F


def conv(i,o,k=3,s=1):
    return nn.Conv2d(i,o,k,s,k//2,bias=True)


class Guided(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(c//16,c),nn.SiLU(),conv(c,c))
        self.norm = nn.GroupNorm(c//16,c)
        self.mod = nn.Linear(160,2*c)
        self.second = conv(c,c)
        nn.init.zeros_(self.second.bias)
        nn.init.normal_(self.second.weight,0.,.002)

    def forward(self,x,s):
        a,b = self.mod(s)[:,:,None,None].chunk(2,1)
        y = F.silu(self.norm(self.first(x))*(1.+a)+b)
        return x+self.second(y)


def twice(a):
    return F.interpolate(a,scale_factor=2,mode='nearest')


class Stylus(nn.Module):
    """Translate an author layout into handwriting in a single forward pass."""
    def __init__(self,width=48):
        super().__init__()
        self.width = width
        a,b,c = width,width*2,width*3
        self.style = nn.Sequential(nn.Linear(128,160),nn.SiLU(),nn.Linear(160,160),nn.SiLU())
        self.stem = conv(14,a)
        self.one = Guided(a)
        self.two = Guided(a)
        self.level2 = conv(a,b,s=2)
        self.three = Guided(b)
        self.four = Guided(b)
        self.level3 = conv(b,c,s=2)
        self.five = Guided(c)
        self.six = Guided(c)
        self.middle = Guided(c)
        self.expand = conv(c+b,b)
        self.seven = Guided(b)
        self.eight = Guided(b)
        self.combine = conv(b+a,a)
        self.nine = Guided(a)
        self.ten = Guided(a)
        self.out = nn.Sequential(nn.GroupNorm(a//16,a),nn.SiLU(),conv(a,4))
        u = torch.linspace(-1.,1.,24)
        y,x = torch.meshgrid(u,u,indexing='ij')
        self.register_buffer('pos',torch.stack([x,y])[None],persistent=False)

    def forward(self,content,layout,style,noise):
        s = self.style(style)
        pos = self.pos
        if content.shape[-2:]!=(48,48):
            pos = F.interpolate(pos,size=(content.shape[2]//2,content.shape[3]//2),
                                mode='bilinear',align_corners=True)
        h = torch.cat((3.*(content-.14),3.*(layout-.13),.42*noise),1)
        inp = torch.cat((F.pixel_unshuffle(h,2),pos.expand(len(h),-1,-1,-1)),1)
        a = self.stem(inp.contiguous(memory_format=torch.channels_last))
        a = self.two(self.one(a,s),s)
        b = self.four(self.three(self.level2(a),s),s)
        c = self.middle(self.six(self.five(self.level3(b),s),s),s)
        out = self.expand(torch.cat((twice(c),b),1))
        out = self.eight(self.seven(out,s),s)
        out = self.combine(torch.cat((twice(out),a),1))
        out = self.ten(self.nine(out,s),s)
        return F.pixel_shuffle(self.out(out),2).float()+4.8*layout-3.45
