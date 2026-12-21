# SPDX-License-Identifier: AGPL-3.0-only
"""Corrections to long frame edges supported by several other letters.

Only adjust continuous, nearly linear edges. A short hook before or after
the run is translated with the adjoining endpoint. Do not use any writer id
or a list of special characters.
"""
from __future__ import annotations
import numpy as np
from . import geometry as geo
from .sections26 import roles


def inspect(s,axis):
    if len(s)<2:
        return None
    # Ignore an exit flick after the extreme point. Keep a short entry flick
    # on the same side even if it reverses the main direction.
    j=int(s[:,axis].argmax())
    i=int(s[:j+1,axis].argmin())
    p=s[i:j+1]
    delta=p[-1]-p[0]
    d=delta[axis]
    if d<19 or abs(delta[1-axis])>.45*d:
        return None
    arc=np.r_[0.,geo.length(np.diff(s,axis=0)).cumsum()]
    if arc[j]-arc[i]>d*1.27 or arc[-1]-arc[j]+arc[i]>min(.52*d,18):
        return None
    fraction=((arc-arc[i])/(arc[j]-arc[i])).clip(0,1)
    # Interpolate the shift, not the trajectory itself.
    grid=np.linspace(arc[i],arc[j],9)
    z=np.stack([np.interp(grid,arc,t) for t in s.T],1)
    return z,fraction


def shape(c,style,seq,amount=.74):
    op,ids,groups=roles(c)
    if not style.online or op not in ('⿴','⿷','⿵','⿶') or not ids or len(seq)<2:
        return seq
    others=[]
    for ex in style.examples:
        other,names,region=roles(ex.label)
        if other==op and names and names[0]==ids[0] and len(ex.lines)>1:
            others.append(ex.lines)
    if len(others)<3:
        return seq
    ans=list(seq)
    limits=np.ptp(np.vstack(seq),axis=0).clip(12)
    for idx,axis in [(0,1),(-1,0)]:
        initial=inspect(seq[idx],axis)
        if initial is None:
            continue
        x,t=initial
        observations=[]
        for group in others:
            info=inspect(group[idx],axis)
            if info is None:
                continue
            z=info[0]/np.ptp(np.vstack(group),axis=0).clip(12)*limits
            if abs(z[:,1-axis].mean()-x[:,1-axis].mean())<15:
                observations.append(z)
        if len(observations)<3:
            continue
        curves=np.stack(observations)
        centre=np.median(curves,axis=0)
        slopes=curves[:,-1,1-axis]-curves[:,0,1-axis]
        scale=np.median(abs(slopes-np.median(slopes)))
        # The width, modest curvature and slant are independently visible.
        # If examples disagree, do not flatten a personal slant.
        reliability=np.clip(1.12-scale/9,.14,1.)
        motion=centre-x
        mean=motion[:,1-axis].mean()
        lateral=(motion[:,1-axis]-mean)*reliability+.36*mean
        advance=np.linspace(motion[0,axis],motion[-1,axis],len(x))
        motion[:,axis]=advance.clip(-8,8)*.69
        motion[:,1-axis]=lateral.clip(-6,6)
        shifts=np.stack([np.interp(t,np.linspace(0,1,len(x)),v) for v in motion.T],1)
        change=(seq[idx]+amount*shifts).astype('f')
        if inspect(change,axis) is not None:
            ans[idx]=change
    return geo.center(ans,72.)
