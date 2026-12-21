# SPDX-License-Identifier: AGPL-3.0-only
"""Learn transfer of directed pen movement and content support from public paths.

The same hand supplies evidence for a different glyph. Counterexamples include
corrupted contact order, missing regions, false joins and bowed lines. Real
handwritten abbreviations remain positives even far from typeset structure.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .universal_path import stations
N=144


def encode_path(p):
    xy,k,_,_=stations(p,N)
    down=F.pad(k[:,1:]==k[:,:-1],(0,1),value=False)
    return xy,down


def directions(xy,down):
    return F.normalize(xy.roll(-1,1)-xy,dim=2)*down[:,:,None]


def maps(xy,down):
    """A distribution of start, end, directed and undirected ink evidence."""
    after=directions(xy,down)
    starts=~F.pad(down[:,:-1],(1,0),value=False)
    ends=~down
    coords=((xy+48)/4).long().clamp(0,23)
    ids=coords[:,:,0]+24*coords[:,:,1]
    vertical=after[:,:,1:2]
    horizontal=after[:,:,:1]
    values=torch.cat([torch.ones_like(horizontal),after,horizontal.square()-vertical.square(),
                      2*horizontal*vertical,starts[:,:,None],ends[:,:,None]],2)
    grid=xy.new_zeros(len(xy),7,576)
    grid.scatter_add_(2,ids[:,None].expand(-1,7,-1),values.transpose(1,2))
    return F.avg_pool2d(grid.view(-1,7,24,24),3,1,1)


def features(xy,down,ref):
    """Only on-paper chord directions. A gap has its own two channels."""
    before=F.pad(down[:,:-1],(1,0),value=False)
    columns=[xy/36,down[:,:,None],before[:,:,None]]
    after=xy.roll(-1,1)-xy
    columns.extend([directions(xy,down),after*(~down)[:,:,None]/50])
    # No terminal-to-first air stroke.
    columns[-1][:,-1]=0
    pen=(~before).long().cumsum(1)
    for step in (3,8,16):
        active=(pen==pen.roll(-step,1)).clone()
        active[:,-step:]=False
        delta=(xy.roll(-step,1)-xy)*active[:,:,None]
        columns.extend([F.normalize(delta,dim=2),delta/30])
    samples=F.grid_sample(ref,xy[:,None]/48,align_corners=False).squeeze(2).transpose(1,2)
    diff=maps(xy,down)-ref
    local=F.grid_sample(diff,xy[:,None]/48,align_corners=False).squeeze(2).transpose(1,2)
    return torch.cat([*columns,samples,local],2).transpose(1,2).contiguous()


def population_map(p):
    return maps(*encode_path(p)).mean(0,keepdim=True)


class PathNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv1d(34,64,5,padding=2),nn.GroupNorm(8,64),nn.SiLU(),
            nn.Conv1d(64,96,5,padding=2,stride=2),nn.GroupNorm(8,96),nn.SiLU(),
            nn.Conv1d(96,128,5,padding=2,stride=2),nn.GroupNorm(8,128),nn.SiLU(),
            nn.Conv1d(128,128,5,padding=2),nn.GroupNorm(8,128),nn.SiLU())
        self.decode=nn.Sequential(nn.Linear(384,192),nn.SiLU(),nn.Dropout(.1),nn.Linear(192,101))

    def forward(self,x):
        y=self.layers(x).float()
        code=self.decode(torch.cat([y.mean(2),y.std(2),y.amax(2)],1)).float()
        return F.normalize(code[:,:96],dim=1),code[:,96:]
