# SPDX-License-Identifier: AGPL-3.0-only
"""Non-parametric pen-down path refinement using shared posterior alignment.

The source and every neighbour are independent public candidates. Movement
is solved on whole contacts; no path is cut, joined, or replaced with a
reference. Nearby ink, time, direction and pen state constrain the alignment.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F
import numpy as np
from . import geometry as geo
from .universal import tensor
from .ink25 import calibrate


def points(p):
    xy,t=p[:,:,:2],p[:,:,2]
    forward=(xy.roll(-1,1)-xy)*(t>0)[:,:,None]
    d=forward.norm(dim=2)
    before=d.cumsum(1)-d
    phase=before/d.sum(1,keepdim=True).clamp_min(.1)
    enter=(t!=0)&F.pad(t[:,:-1]<0,(1,0),value=True)
    exit_=t<0
    forward=F.normalize(forward,dim=2)
    back=F.pad(forward[:,:-1],(0,0,1,0))
    tail=torch.where(exit_[:,:,None],back,forward)
    head=torch.where(enter[:,:,None],forward,back)
    return torch.cat([xy,head*4.6,tail*4.6,enter[:,:,None]*6.5,exit_[:,:,None]*6.5,
                      phase[:,:,None]*20],2)


def flow(pool,ids,prob,k=60):
    bank=tensor(pool.bank['points'])
    desc=points(bank)
    valid=bank[:,:,2]!=0
    n=int(valid.sum(1).max())
    desc=desc[:,:n]
    valid=valid[:,:n]
    k=min(len(bank),k)
    w,i=prob.topk(k,dim=1)
    weights=w/w.sum(1,keepdim=True).clamp_min(1.e-8)
    out=[]
    for a,b,c in zip(ids.split(12),i.split(12),weights.split(12),strict=True):
        q=desc[a]
        r=desc[b]
        # Compare bends as well as their endpoints. Ignore all padded records.
        d2=(q.square().sum(-1)[:,None,:,None]+r.square().sum(-1)[:,:,None,:]-
            2*q[:,None]@r.transpose(-1,-2)).clamp_min(0)
        d2.masked_fill_(~valid[b][:,:,None],1.e6)
        cost,ix=d2.min(-1)
        ref=r[...,:2].gather(2,ix[...,None].expand(-1,-1,-1,2))
        # Heavy tails downweight distant alternatives without discarding rare variants.
        good=(1+cost/145).reciprocal()*c[:,:,None]
        delta=((ref-q[:,None,:,:2])*good[...,None]).sum(1)/good.sum(1).clamp_min(.05)[...,None]
        out.append(delta*valid[a][:,:,None])
    return torch.cat(out).cpu().numpy()


def regularize(seq,delta):
    xy=np.vstack(seq)
    n=len(xy)
    d=delta[:n].astype('d')
    eye=np.eye(n)
    L=eye.copy()
    offset=0
    for p in seq:
        m=len(p)
        if m>1:
            grid=eye[offset:offset+m]
            dist=geo.length(np.diff(p,axis=0)).clip(2)
            first=np.diff(grid,axis=0)/dist[:,None]
            L+=13*first.T@first
            if m>2:
                cos=(geo.unit(np.diff(p,axis=0))[1:]*geo.unit(np.diff(p,axis=0))[:-1]).sum(1)
                second=np.diff(first,axis=0)
                weights=4+70*(cos.clip(0,1)**2)
                L+=second.T@(weights[:,None]*second)
        offset+=m
    # Two contacts may cross at a point without being joined. Couple the
    # change in position there, preserving the existing ink separation.
    d2=np.square(xy[:,None]-xy).sum(2)
    couple=1.1*np.exp(-d2/36)
    L+=np.diag(couple.sum(1))-couple
    shift=np.linalg.solve(L,d).astype('f')
    shift*=np.minimum(1.,6.5/np.maximum(.01,geo.length(shift)))[:,None]
    return np.split(shift,np.cumsum([len(s) for s in seq])[:-1])


def steer(seq,goal):
    """Estimate axis corrections on long straight uninterrupted runs only."""
    vec=[]
    for s in seq:
        p,d=geo.station(s,1.)
        if len(p)<13:
            continue
        z=p[12:]-p[:-12]
        vec.extend(z[geo.length(z)>11.3])
    if not vec:
        return seq
    angles=np.arctan2(*np.array(vec).T[::-1])
    shear=[]
    for a,prior in zip((angles,np.pi/2-angles),goal,strict=True):
        z=(a+np.pi/2)%np.pi-np.pi/2
        weights=np.exp(-.5*((z-prior)/.225)**2)
        adjust=((prior-z)*weights).sum()/(5+weights.sum())
        shear.append(np.clip(.94*adjust,-.145,.145))
    matrix=np.float32([[1,shear[1]],[shear[0],1]])
    return geo.center([s@matrix.T for s in seq],72.)


def candidates(pool,styles,ids,a):
    prob=a['posterior']
    delta=flow(pool,ids,prob)
    p=tensor(pool.bank['points'][:,:,:2])
    dims=(p.amax(1)-p.amin(1)).clamp_min(1.)
    ratio=(prob@torch.log(dims[:,0]/dims[:,1])).exp().cpu().numpy()
    for i,(k,style) in enumerate(zip(ids.tolist(),styles,strict=True)):
        seq=geo.center(geo.strokes(pool.bank['points'][k]),72.)
        yield seq,regularize(seq,delta[i]),ratio[i],style.slant


def adapt(seq,shift,ratio,slant,alpha=.8,amount=.45,strong=True):
    moved=[s+alpha*d for s,d in zip(seq,shift,strict=True)]
    moved=steer(moved,slant) if strong else calibrate(moved,slant)
    w,h=np.ptp(np.vstack(moved),axis=0)
    if min(w,h)>5:
        x=float(np.clip((ratio*h/w)**amount,.82,1.22))
        moved=[s*np.float32([x,1]) for s in moved]
    moved=geo.center(moved,72.)
    return [geo.smooth_line(s,.25,1.65) for s in moved]
