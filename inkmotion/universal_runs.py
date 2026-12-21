# SPDX-License-Identifier: AGPL-3.0-only
"""Directional run statistics, keeping the actual lifts and reversals."""
import torch
from torch.nn import functional as F
from .universal_path import stations
from .universal_reach import axes
from .universal_marks import marks
from .universal_reach import visible
BINS=16


def long_runs(p):
    """Longest near-monotonic excursion per orientation, including within a chain.

    A reset occurs for every true gap and every change of heading outside
    the cone. Even brief segments pointing the opposite way cannot contribute.
    """
    xy,k,_,_=stations(p,144)
    d=xy[:,1:]-xy[:,:-1]
    u=axes(p.device)
    project=d@u
    down=k[:,1:]==k[:,:-1]
    # Set the reference scale from the core, independent of terminal reach.
    centered=xy-xy.mean(1,keepdim=True)
    body=centered.norm(dim=-1).median(1).values.clamp_min(6.)
    angle=F.normalize(d,dim=2)@u
    # Unit-vector rounding at exactly 45 degrees must not break a full run
    # on just one side of the circle. Shared boundaries belong to both bins.
    hit=(angle>=2**-.5-1.e-6)&down[:,:,None]
    extent=(project*hit).cumsum(1)
    start=extent.masked_fill(hit,0).cummax(1).values
    run=(extent-start).amax(1)
    total=d.norm(dim=2)*down
    length=total.sum(1)
    counts=(p[:,:,2]<0).sum(1)
    contact=F.pad((p[:,:-1,2]<0).long().cumsum(1),(1,0))
    arc=(p[:,:,:2].roll(-1,1)-p[:,:,:2]).norm(dim=2)*(p[:,:,2]>0)
    lengths=torch.zeros_like(arc).scatter_add_(1,contact,arc)
    share=lengths.amax(1)/arc.sum(1).clamp_min(.1)
    # Per-contact path/direct distance. Straight projections cannot stand in
    # for a long, tightly folded single contact or many short detached strokes.
    turning=(1-(F.normalize(d[:,1:],dim=2)*F.normalize(d[:,:-1],dim=2)).sum(2)).clamp(0,2)
    energy=(turning*down[:,1:]*down[:,:-1]).sum(1)
    return torch.cat([counts[:,None],run/72.,run/body[:,None],share[:,None],
                      (length/360)[:,None],(energy/20)[:,None]],1)


def visual(c,im):
    # A sequence of extrema from a static crop cannot establish stroke order.
    o=visible(im)
    w=marks(c,im,None)
    return torch.cat([o[:,48:],w],1)


def record(c,images,p):
    return torch.cat([visual(c,images),long_runs(p)],1)
