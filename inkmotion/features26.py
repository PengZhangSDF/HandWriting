# SPDX-License-Identifier: AGPL-3.0-only
"""Label-free ink measurements for the shared, cross-character decoder.

Arc samples only interpolate a pen-down edge. The optical branch sees ink
alone. Reference and candidate coordinates must use a 72-unit bounding box.
"""
from __future__ import annotations
import json
import torch
import torch.nn.functional as F
from .universal_path import stations
from .universal_sources import OUT, BASE
from .corpus import digest

RELEASE = BASE/'shared_models'/'ink24'
DEST = OUT/'stroke26'
RASTER = 100
SIGHT = RASTER + 12*9 + 12 + 12
MOVE = 10*16 + 10 + 16*2 + 12 + 8
DIM = SIGHT + MOVE
SPLIT = RELEASE/'public-split.json'


def visual(im):
    """Optical density, edge orientations in space, and the ink envelope."""
    x = im.float()
    x = x/x.amax((2,3),keepdim=True).clamp_min(.01)
    a = F.avg_pool2d(x,3,1,1)
    mass = a.mean((2,3),keepdim=True).clamp_min(.001)
    tile = F.avg_pool2d(a[:,:,4:44,4:44],4)
    thumb = (tile/mass).flatten(1)
    u,v = a.roll(1,3)-a.roll(-1,3),a.roll(1,2)-a.roll(-1,2)
    angles = torch.arange(12,device=x.device,dtype=x.dtype)*(torch.pi/12)
    sin,cos = (g[None,:,None,None] for g in (angles.sin(),angles.cos()))
    amp = (u*sin-v*cos).abs()
    w = amp.amax(1,keepdim=True)
    direction = (amp/w.clamp_min(.01))**14*w/w.mean((2,3),keepdim=True).clamp_min(.001)
    hist = F.avg_pool2d(direction,16).flatten(1)
    # Ignore very faint outliers when measuring the horizontal and vertical extents.
    envelope = []
    for weights in [x[:,0].sum(1),x[:,0].sum(2)]:
        cdf = weights.cumsum(1)/weights.sum(1,keepdim=True).clamp_min(.01)
        q = [(cdf<t).float().sum(1) for t in (.004,.08,.25,.75,.92,.996)]
        envelope.append(torch.stack(q,1)/36)
    return torch.cat([thumb,hist,direction.mean((2,3)),*envelope],1)


def grid(x):
    # Overlap neighbouring cells so that a bend crossing a boundary stays smooth.
    centres = x.new_tensor([-30.,-10.,10.,30.])
    w = (1-(x[...,None]-centres).abs()/20).relu()
    return (w[:,:,0,:,None]*w[:,:,1,None,:]).flatten(2)


def kinetic(p):
    xy,ids,arc,total = stations(p,144)
    n = xy.shape[1]
    i = torch.arange(n,device=p.device)[None]
    step = (n*5/total.clamp_min(1.)).round().long().clamp(1,n//4)
    def sample(sign):
        j = (i+step*sign).clamp(0,n-1)
        keep = ids.gather(1,j)==ids
        z = xy.gather(1,j[...,None].expand(-1,-1,2))-xy
        return F.normalize(z*sign,dim=2)*keep[...,None]
    left,right = sample(-1),sample(1)
    dx,dy = F.normalize(left+right,dim=2).unbind(2)
    straight = (left*right).sum(2).clamp(-1,1)
    both = (left.square().sum(2)>.5)&(right.square().sum(2)>.5)
    turn = (1-straight)*both
    hor,ver = dx.relu()**9,dy.relu()**9
    diag = ((dy-dx)*.707107).relu()**7
    other = ((dy+dx)*.707107).relu()**7
    fields = torch.stack([hor,hor*dy*3,ver,ver*dx*3,diag,other,(-dx).relu(),
                          (-dy).relu(),turn,straight.relu()**6],2)
    spatial = fields.transpose(1,2)@grid(xy)*(16/n)
    # Explicit pen-up and pen-down distributions keep adjacent slashes separate.
    state = p[:,:,2]
    start = (state!=0)&F.pad(state[:,:-1]<0,(1,0),value=True)
    stop = state<0
    marks = torch.stack([start,stop],1).float()@grid(p[:,:,:2])
    count = stop.sum(1,keepdim=True)
    angle = torch.arange(8,device=p.device,dtype=p.dtype)*(torch.pi/4)
    direction = torch.stack([angle.cos(),angle.sin()])
    reach = (((p[:,:,:2]@direction)/36)*stop[...,None]).amax(1)
    delta = p[:,1:,:2]-p[:,:-1,:2]
    pause = (state[:,:-1]<0)&(state[:,1:]!=0)
    jump = torch.linalg.vector_norm(delta,dim=-1)*pause
    span = torch.linalg.vector_norm(delta,dim=-1)*(state[:,:-1]>0)
    before = span.cumsum(1)-span
    lengths = span.cumsum(1)-(before*start[:,:-1]).cummax(1).values
    stats = torch.cat([count/8,total/300,lengths.amax(1,keepdim=True)/total.clamp_min(1),
                     jump.sum(1,keepdim=True)/250],1)
    # Time-ordered direction evidence, including backtracking at the beginning/end.
    phases = torch.stack([dx,dy],2)
    bins = phases.reshape(len(p),4,n//4,2).mean(2)
    return torch.cat([spatial.flatten(1),fields.mean(1),marks.flatten(1),stats,reach,bins.flatten(1)],1)


def features(images,points=None):
    v = visual(images)
    y = kinetic(points) if points is not None else v.new_zeros(len(v),MOVE)
    return torch.cat([v,y],1)


def split():
    data = json.loads(SPLIT.read_bytes())
    train,hold = map(set,(data['train_writers'],data['unseen_writers']))
    assert train.isdisjoint(hold)
    assert train==set().union(*(set(g['train_writers']) for g in data['populations']))
    return data
