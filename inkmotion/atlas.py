# SPDX-License-Identifier: AGPL-3.0-only
"""An online handwriting prior trained without any of the target writer's characters.

Predict pen direction, starts/ends and pen-lift frequency from raster examples,
jointly with writer identity. The paired input is an average over handwritten
versions of the same character. No printed glyph, character classifier or OCR.
"""
import torch
from torch.nn import functional as F


def targets(p):
    """Integrate directed edges and air gaps separately. Single-point dots survive."""
    xy, state = p[:,:,:2], p[:,:,2]
    b = len(p)
    draw, end = state>0, state<0
    start = (state!=0) & ~F.pad(draw[:,:-1],(1,0))
    delta = (xy.roll(-1,1)-xy)*draw[:,:,None]
    length = torch.linalg.vector_norm(delta,dim=2)
    stats = torch.stack([(end.sum(1)-6.)/4., (length.sum(1)-380.)/160.],1)
    # Per-sample splats for start/end and line integrals for direction.
    k = 8
    at = (torch.arange(k,device=xy.device)+.5)/k
    pos = xy[:,:,None]+at[:,None]*delta[:,:,None]
    w = length[:,:,None].expand(-1,-1,k)/k
    vec = delta[:,:,None,:].expand(-1,-1,k,-1)/k
    h = 24
    def index(q):
        xi,yi = ((q+48)*.25).long().clamp(0,h-1).unbind(-1)
        return (xi+yi*h).reshape(b,1,-1)
    ink = p.new_zeros((b,3,h*h))
    value = torch.cat([w[...,None],vec],3).reshape(b,-1,3).transpose(1,2)
    ink.scatter_add_(2,index(pos).expand(-1,3,-1),value)
    events = p.new_zeros((b,2,h*h))
    events.scatter_add_(2,index(xy).expand(-1,2,-1),torch.stack([start,end],1).float())
    a = F.avg_pool2d(ink.view(b,3,h,h),3,1,1)
    motion = torch.cat([a[:,:1].clamp(max=2.),a[:,1:]/a[:,:1].clamp_min(.1)],1)
    hits = events.view(b,2,h,h)
    hits = (hits*.8+F.avg_pool2d(hits,3,1,1)*3).clamp(max=1.)
    return stats,motion,hits
