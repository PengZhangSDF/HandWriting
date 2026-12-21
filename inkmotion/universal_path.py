# SPDX-License-Identifier: AGPL-3.0-only
"""Density-independent path and raster observations shared by every hand."""
import torch
from torch.nn import functional as F


def stations(p,n=192):
    """Integrate only pen-down edges. Return xy, contact number and arc position."""
    state=p[:,:,2]
    xy=p[:,:,:2]
    d=(xy.roll(-1,1)-xy)*(state>0)[:,:,None]
    l=torch.linalg.vector_norm(d,dim=2)
    total=l.cumsum(1)
    end=total[:,-1:]
    u=(torch.arange(n,device=p.device)+.5)/n
    a=u[None]*end
    ind=torch.searchsorted(total,a,right=True).clamp_max(p.size(1)-1)
    t=1-(total.gather(1,ind)-a)/l.gather(1,ind).clamp_min(1.e-6)
    ix=ind[:,:,None].expand(-1,-1,2)
    pos=xy.gather(1,ix)+d.gather(1,ix)*t[:,:,None]
    number=F.pad((state[:,:-1]<0).int().cumsum(1),(1,0)).gather(1,ind)
    return pos,number,a,end


def movement(p):
    pos,contact,arc,extent=stations(p)
    n=pos.size(1)
    stop=p[:,:,2]<0
    axis=torch.arange(n,device=p.device)[None]
    center=pos.mean(1,keepdim=True)
    scale=pos.std(1,unbiased=False,keepdim=True).clamp_min(5.)
    end=(p[:,:,:2]-center)/scale
    radial=torch.linalg.vector_norm(end,dim=2)
    start=(p[:,:,2]!=0)&F.pad(p[:,:-1,2]<=0,(1,0),value=True)
    ends=[(radial*s).amax(1,keepdim=True) for s in (start,stop)]
    dirs=torch.arange(8,device=p.device)*torch.pi/4
    dirs=torch.stack([dirs.cos(),dirs.sin()])
    reach=((end@dirs)*stop[:,:,None]).amax(1)
    # A long return arc inside a contact never counts as a long straight run.
    fields=[stop.sum(1,keepdim=True).float(),extent,*ends,reach]
    for radius in [5.,14.]:
        step=(radius*n/extent.clamp_min(1.)).round().long().clamp_min(1)
        i=(axis-step).clamp_min(0)
        j=(axis+step).clamp_max(n-1)
        a=contact.gather(1,i)==contact
        b=contact.gather(1,j)==contact
        before=pos-pos.gather(1,i[:,:,None].expand(-1,-1,2))
        after=pos.gather(1,j[:,:,None].expand(-1,-1,2))-pos
        v=F.normalize(before,dim=-1)
        w=F.normalize(after,dim=-1)
        straight=(v*w).sum(2).clip(-1,1)
        valid=(a&b&(axis>=step)&(axis+step<n))
        # Use chord length as well as angle, so an S-shaped wiggle does not
        # disappear simply because both ends point in the same direction.
        chord=before+after
        linear=torch.linalg.vector_norm(chord,dim=2)/(arc.gather(1,j)-arc.gather(1,i)).clamp_min(.01)
        weight=valid.float()
        turn=(1-straight)*weight
        run=linear.clamp_max(1).pow(5)*weight
        fields.extend([x.mean(1,keepdim=True) for x in
                       (weight,turn,(turn>.8).float(),(turn>1.6).float(),run)])
        align=(F.normalize(chord,dim=2)@dirs).clamp_min(0).pow(8)
        fields.extend([(align*run[:,:,None]).mean(1),(align*run[:,:,None]).amax(1)])
    return torch.cat(fields,1)


def optical(img):
    """Continuous mass, gaps, loops and projections, including diagonal reach."""
    z=img[:,0]
    axis=torch.arange(z.size(1),device=z.device)-.5*(z.size(1)-1)
    y,x=torch.meshgrid(axis,axis,indexing='ij')
    # Normalise exposure. Use probabilities, retaining faint, fast strokes.
    t=(z/z.amax((1,2),keepdim=True).clamp_min(.15)).clamp(0,1)
    mass=t.flatten(1)
    weight=mass/mass.sum(1,keepdim=True).clamp_min(.01)
    fields=[]
    for grid in (x,y,(x+y)*.707107,(y-x)*.707107):
        g=grid.flatten()
        center=(weight@g)[:,None]
        v=g[None]-center
        sd=(weight*v.square()).sum(1,keepdim=True).clamp_min(1.).sqrt()
        u=v/sd
        fields.extend([center,sd,(weight*u.pow(3)).sum(1,keepdim=True),
                       (weight*u.pow(4)).sum(1,keepdim=True)])
        for side in [u,-u]:
            fields.append((side*(mass>.18)).amax(1,keepdim=True))
    # Binary 8-connected Euler characteristic at two exposure thresholds.
    for k in [.17,.41]:
        a=(t>k).float()[:,None]
        sq=a.sum((2,3))
        vertices=F.max_pool2d(a,2,1,1).sum((2,3))
        edges=F.max_pool2d(a,(1,2),1,(0,1)).sum((2,3))+F.max_pool2d(a,(2,1),1,(1,0)).sum((2,3))
        fields.extend([vertices-edges+sq,edges-2*sq])
    # Integrated thickness influences the perimeter less than raw black area.
    for scale in (3,7,13):
        support=F.max_pool2d(t[:,None],scale,1,scale//2)
        fields.append((support-t[:,None]).sum((2,3)))
    return torch.cat(fields,1)

VISION=31
TRAJECTORY=54


def observe(img,p):
    return torch.cat([optical(img),movement(p)],1)


def norm_stats(data):
    # Floors protect a rare stroke or invariant tiny dot from numeric noise.
    floor=data.new_tensor([.18,.18,.05,.1,.08,.08]*4+[.5,3.,.5,3.,5.,10.,20.]
                          +[.6,9.,.1,.1]+[.15]*8+([.014]*5+[.008]*8+[.06]*8)*2)
    return data.mean(0),data.std(0,unbiased=False).clamp_min(floor)
