# SPDX-License-Identifier: AGPL-3.0-only
"""Learned nib. Reconstruct antialiased impressions from low-resolution handwriting."""
import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.body = nn.Sequential(nn.SiLU(),nn.Conv2d(c,c,3,padding=1),
                                  nn.SiLU(),nn.Conv2d(c,c,3,padding=1))

    def forward(self,x):
        return x+.35*self.body(x)


class Pen(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        c = width
        self.width = c
        self.ink = nn.Conv2d(1,c,3,padding=1)
        self.pen = nn.Sequential(nn.Linear(3,c),nn.SiLU(),nn.Linear(c,c))
        self.stroke = nn.Sequential(*(Residual(c) for _ in range(5)))
        self.edge = nn.Sequential(nn.SiLU(),nn.Conv2d(c,2*c,3,padding=1),nn.PixelShuffle(2),
                                  Residual(c//2),nn.SiLU(),nn.Conv2d(c//2,4,3,padding=1),nn.PixelShuffle(2))
        self.register_buffer('center',torch.tensor([[.01,1.,.92]]),persistent=False)
        self.register_buffer('scale',torch.tensor([[10.,2.5,6.]]),persistent=False)

    def forward(self,image,pressure):
        x = self.ink(2.6*(image-.135))
        y = x+self.pen((pressure-self.center)*self.scale)[:,:,None,None]
        return self.edge(self.stroke(y)).float()-2.5

    def render(self,image,pressure,sharpness=1.65):
        return (self(image,pressure)*sharpness).sigmoid()
