# SPDX-License-Identifier: AGPL-3.0-only
"""Predict continuous character proportions, stroke directions and local spacing."""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


def block(cin,c,stride=1):
    return nn.Sequential(nn.Conv2d(cin,c,3,stride,1,bias=False),nn.BatchNorm2d(c),nn.SiLU())


class Layer(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.first = block(c,c)
        self.second = nn.Sequential(nn.Conv2d(c,c,3,padding=1,bias=False),nn.BatchNorm2d(c))
        self.input = nn.Linear(128,c*2)

    def forward(self,x,z):
        u,v = self.input(z)[:,:,None,None].chunk(2,1)
        y = self.first(x)
        return F.silu(x+self.second(y*(1.+u)+v))


def up(x):
    return F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)


class Anchor(nn.Module):
    def __init__(self):
        super().__init__()
        grid = torch.linspace(-1.,1.,96)
        yy,xx = torch.meshgrid(grid,grid,indexing='ij')
        xy = torch.stack((xx,yy))
        self.register_buffer('grid',xy[None],persistent=False)
        self.register_buffer('xy',F.avg_pool2d(xy,2)[None],persistent=False)
        self.head = nn.Sequential(block(4,32,2),block(32,48))
        self.lower = Layer(48)
        self.middle = nn.Sequential(block(48,72,2),block(72,72))
        self.mid = Layer(72)
        self.last = nn.Sequential(block(72,112,2),block(112,112))
        self.deep = Layer(112)
        self.back = Layer(112)
        self.affine = nn.Sequential(nn.Linear(240,128),nn.SiLU(),nn.Linear(128,4))
        self.restore = block(112+72,72)
        self.adjust = Layer(72)
        self.fuse = block(72+48,48)
        self.final = Layer(48)
        self.local = nn.Conv2d(48,3,3,padding=1)
        for k in (self.affine[-1],self.local):
            nn.init.zeros_(k.bias)
            nn.init.zeros_(k.weight)

    def field(self,x,z):
        source = F.avg_pool2d(x,2)
        feat = torch.cat([source*3.,F.avg_pool2d(source,5,1,2)*4.,self.xy.expand(len(x),-1,-1,-1)],1)
        lo = self.lower(self.head(feat),z)
        mid = self.mid(self.middle(lo),z)
        top = self.back(self.deep(self.last(mid),z),z)
        a = self.affine(torch.cat([top.float().mean((2,3)),z],1))
        matrix = a.float().tanh().reshape(-1,2,2)*.27
        y = self.adjust(self.restore(torch.cat([up(top),mid],1)),z)
        h = self.final(self.fuse(torch.cat([up(y),lo],1)),z)
        raw = self.local(h).float().tanh()
        # Limit curvature on the 24x24 grid so small counters do not close up.
        smooth = .28*raw+.72*F.avg_pool2d(raw,3,1,1,count_include_pad=False)
        return matrix,smooth

    def forward(self,x,z,amount=1.,detail=1.,jitter=None,side=48,ink_adjust=1.):
        mat,field = self.field(x,z)
        h = F.interpolate(field,size=x.shape[-2:],mode='bicubic',align_corners=False)
        linear = torch.matmul(mat,self.grid.flatten(2)).float().view(-1,2,96,96)
        warp = self.grid+amount*(linear+h[:,:2]*.148*detail)
        if jitter is not None:
            warp = warp+jitter
        adjusted = h[:,2:]*.42*ink_adjust
        thin = -F.max_pool2d(-x,3,1,1)
        thick = F.max_pool2d(x,3,1,1)
        shift = x+adjusted.clamp_min(0.)*(thick-x)+adjusted.clamp_max(0.)*(x-thin)
        placed = F.grid_sample(shift,warp.permute(0,2,3,1),align_corners=True)
        if side==48:
            ink = F.avg_pool2d(placed,2)
        else:
            ink = F.interpolate(placed,size=(side,side),mode='bilinear',antialias=True,align_corners=False)
        return ink,field,mat


def restore(path,device):
    state = torch.load(path,map_location='cpu',weights_only=True)
    model = Anchor()
    model.load_state_dict(state['ema'])
    return model.to(device=device,memory_format=torch.channels_last).eval().requires_grad_(False)
