# SPDX-License-Identifier: AGPL-3.0-only
"""Render the change of width between down-strokes and light upstrokes.

A continuous pressure sample belongs to exactly one contact. Read a window
on either side of the current station so a fast connecting return can be
distinguished from a turn at the base of a downstroke. Purely in context.
"""
from __future__ import annotations
import numpy as np
import torch
from . import geometry as geo
from .universal import tensor


def features(xy):
    arc=np.r_[0.,geo.length(np.diff(xy,axis=0)).cumsum()]
    end=arc[-1]
    gap=end-arc
    pos=arc/max(end,1)
    terms=[np.column_stack([.85*pos,.55*np.log1p(end/46)*np.ones_like(pos),
                           1.65*np.exp(-arc/4),np.exp(-arc/18),1.45*np.exp(-gap/4),
                           .7*np.exp(-gap/17)]),.53*xy/36]
    def at(d):
        return np.stack([np.interp(arc+d,arc,x) for x in xy.T],1)
    for radius,w in [(4,1.),(11,.84),(24,.58),(44,.34)]:
        a,b=(xy-at(-radius))/radius,(at(radius)-xy)/radius
        terms.extend([a*w,b*w])
    return np.column_stack(terms).astype('f')


def memory(examples):
    # Unmodified pressure measurements from other letters only. Do not count
    # the release event as zero pressure at the very end of the last edge.
    keys=[e for e in examples if e.lines is not None and e.sensors is not None]
    if not keys:
        return None
    if len(keys)>128:
        keys=[keys[i] for i in np.linspace(0,len(keys)-1,128,dtype=int)]
    records=[]
    for e in keys:
        for p,s in zip(e.lines,e.sensors,strict=True):
            if len(p)<3:
                continue
            arc=np.r_[0.,geo.length(np.diff(p,axis=0)).cumsum()]
            if arc[-2]<1.:
                continue
            q,station=geo.station(p,1.26)
            ok=station<=arc[-2]
            press=np.interp(station[ok],arc[:-1],s[:-1,0]).clip(0,1)
            measured=.60+4.40*press**.70
            records.append(np.column_stack([features(q)[ok],measured]))
    if not records:
        return None
    bank=np.vstack(records)
    if len(bank)<150:
        return None
    ids=np.linspace(0,len(bank)-1,min(len(bank),16384),dtype=int)
    return tensor(bank[ids])


def estimate(bank,rows):
    q=tensor(np.vstack([features(v[:,:2]) for v in rows]))
    d,ix=torch.cdist(q,bank[:,:-1]).topk(min(48,len(bank)),largest=False)
    w=torch.softmax(-2.7*(d/d[:,-1:].clamp_min(.3)).square(),1)
    values=bank[ix,-1]
    sort,rank=values.sort(1)
    cumulative=w.gather(1,rank).cumsum(1)
    quant=lambda t:sort.gather(1,(cumulative<t).sum(1,keepdim=True).clamp_max(d.size(1)-1)).flatten()
    median=quant(.50)
    lo,hi=quant(.20),quant(.80)
    area=(w*values).sum(1)
    measured=.70*median+.30*area
    # A weak light return surrounded by stronger strokes is easily over-inked.
    left,right=q[:,8:10],q[:,10:12]
    up=(-.5*(left[:,1]+right[:,1])-.06).clamp(0,.95)
    fast=(q[:,0]>.065)&(q[:,0]<.96)
    lift=up*fast*(.46+.54*((median-lo)/(hi-lo).clamp_min(.12)).clamp(0,1))
    confidence=torch.exp(-.20*d[:,0].square())
    return torch.stack([measured,lo,hi,lift,confidence],1).cpu().numpy()


def accents(rows,bank,intensity=.84):
    if bank is None:
        return rows
    params=estimate(bank,rows)
    desk=float(bank[:,-1].median())
    out=[]
    cuts=np.cumsum(list(map(len,rows)))[:-1]
    for v,e in zip(rows,np.split(params,cuts),strict=True):
        xy,old,press,speed=v[:,:2],v[:,2],v[:,3],v[:,4]
        arc=np.r_[0.,geo.length(np.diff(xy,axis=0)).cumsum()]
        val,lo,hi,lift,confidence=e.T
        centre=desk+(val-desk)*1.26
        w=centre-lift*(val-lo)*1.52
        weight=(.58+.28*confidence)*intensity
        smooth=np.convolve(np.pad(w,2,mode='edge'),[.08,.23,.38,.23,.08],'valid')
        # Retain a small velocity accent, without turning every slow corner
        # into a heavy blob. No sensor channel is written by this renderer.
        ink=smooth*(1+.012*(5-speed).clip(-7,4))
        if arc[-1]>4:
            ink*=1.-.28*np.exp(-arc/1.75)
            ending=(.53+.026*speed-.70*press).clip(.25,.83)
            ink*=1.-ending*np.exp((arc-arc[-1])/(1.8+.14*speed.clip(0,10)))
        width=(old+weight*(ink-old)).clip(.27,4.5)
        out.append(np.column_stack([xy,width,press,speed]).astype('f'))
    return out
