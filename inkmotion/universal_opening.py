# SPDX-License-Identifier: AGPL-3.0-only
"""Infer the reach and descent of an opening stroke from other characters."""
from functools import lru_cache
import numpy as np
from handwriting.pen import pen_model as pm
from . import geometry as geo
from .universal_envelope import strokes_in_photo
from .universal_photo_parts import box
from .universal_articulation import arc


@lru_cache(10000)
def top_line(c):
    q=pm.shape(c)
    if len(q)<2:return
    p=q[0]
    v=p[-1]-p[0]
    width=np.ptp(q[:,:,0])
    if p[:,1].mean()>-18 or v[0]<.7*width or np.ptp(p[:,1])>.34*v[0]:return
    return float(np.ptp(p[:,0])),float(np.ptp(p[:,0])/max(width,1.))


def horizontal(e):
    spec=top_line(e.label)
    if not spec or e.lines is not None:return
    # Read whole near-horizontal spans. Do not count the vertical stem,
    # a connected bottom stroke, or an interval across an empty column.
    candidates=[]
    for p in strokes_in_photo(e):
        mid,size=box(p)
        if mid[1]>-17 or size[0]<15 or size[1]>.48*size[0] or arc(p)>size[0]*1.4:continue
        candidates.append((size[0],p))
    if not candidates:return
    _,q=max(candidates,key=lambda v:v[0])
    return float(np.ptp(q[:,0]))


def roof(c,lines,refs,details):
    spec=top_line(c)
    if not spec or spec[1]<.9 or len(lines)<2:return lines
    p=lines[0]
    x0=p[:,0].min()
    width,height=np.ptp(p,axis=0)
    if width<8 or p[-1,0]<=p[0,0] or height>.48*width or p[:,1].mean()>-16:return lines
    samples={k:w for k,e in refs.items() if (w:=horizontal(e))}
    if len(samples)<4:return lines
    # Reject spurious branches with the lower quartile, then estimate the
    # reach of the broadest class using width relative to each exemplar.
    absolute=np.array(list(samples.values()))
    relative=np.array([w/top_line(k)[0] for k,w in samples.items()])
    # A short first bar can be normal in a narrow component. Compare
    # relative lengths before using absolute lengths as an upper bound.
    if width>=spec[0]*np.quantile(relative,.25):return lines
    goal=min(spec[0]*np.median(relative),np.quantile(absolute,.8))
    if goal<=width:return lines
    anchor=.5*(p[:,0].min()+p[:,0].max())
    # Keep the contact with the upright at the same location. The bar
    # expands on both sides without stretching any part of the stem.
    stem=lines[1]
    if np.ptp(stem[:,1])>34 and stem[0,1]<-10 and x0<stem[0,0]<x0+width:
        anchor=stem[0,0]
    out=p.copy()
    out[:,0]=anchor+(p[:,0]-anchor)*goal/width
    details['opening_span']=dict(sources=samples,original=float(width),goal=float(goal))
    other=lines[1:]
    template=pm.shape(c)
    if (np.ptp(stem[:,1])>34 and np.ptp(stem[:,0])<.35*np.ptp(stem[:,1]) and
            geo.length(template[0]-template[1,0]).min()<5.):
        # Keep an observed pen lift even if both contacts visibly touch.
        s=geo.station(out,.5)[0]
        corner=s[geo.length(s-stem[0]).argmin()]
        if 0<stem[0,1]-corner[1]<.35*width:
            u=(stem[:,1]-stem[:,1].min())/np.ptp(stem[:,1])
            other=[stem+(corner-stem[0])*(1-u[:,None])**2]+other[1:]
    return geo.center([out]+other,74.)


@lru_cache(10000)
def inclination(k):
    q=pm.shape(k)
    if len(q)<2:return
    u,v=q[:2,-1]-q[:2,0]
    if u[0]>=-7 or u[1]<=3 or q[0,:,1].mean()>=-14 or q[1,0,1]>=-5 or v[1]<=15:return
    return float(np.arctan2(u[1],-u[0])),float(v[1]),float(np.ptp(q[0,:,0]))


def downward(e):
    spec=inclination(e.label)
    if not spec:return
    paths=e.lines[:1] if e.lines else sorted(strokes_in_photo(e),key=lambda s:s[:,1].min())
    for p in paths:
        if e.lines is None and p[-1,1]<p[0,1]:p=p[::-1]
        j=int(p[:,1].argmin())
        if p[j,1]>-17 or j==len(p)-1 or not -29<=p[j,0]<=8:continue
        s=p[j:]
        ids=np.flatnonzero(s[:,1]-s[0,1]>min(28,np.ptp(s[:,1])*.8))
        if not len(ids):continue
        v=s[ids[0]]-s[0]
        if v[1]>13 and v[0]<0:return float(np.arctan2(v[1],-v[0])),s


def descending(c,lines,refs,details):
    spec=inclination(c)
    if not spec or spec[1]<32 or spec[0]>np.pi/4 or len(lines)<2:return lines
    samples={k:v for k,e in refs.items() if (v:=downward(e))}
    if len(samples)<4:return lines
    p=lines[0]
    if p[0,1]>-16 or p[0,0]<-10:return lines
    before=p[0]
    if 'returning_shell' in details:
        # Estimate the first descent separately from the observed return.
        # Morph only the approach, keep low point and pen-up unchanged.
        j=int(p[:,1].argmax())
        if p[j,1]-before[1]<38 or p[j,0]>before[0]-10:return lines
        upper=p[:j+1]
        raw=np.float32([v[0] for v in samples.values()])
        goal=float(np.median(raw))
        reach=np.tan(np.pi/2-goal)
        level=float(np.ptp(upper[:,1]))
        # The downstroke settles toward vertical after the opening slash.
        # Fit its slope on the first half, match the low point smoothly.
        y=np.maximum.accumulate(upper[:,1])
        x=(y-before[1])/level
        slope=np.abs(p[j,0]-before[0])/level
        if slope<=reach:return lines
        s=p.copy()
        # The angle was observed over the first 28 pixels. Integrate
        # the initial slope up to this depth and ease into the upright.
        knee=min(28./level,.5)
        portion=np.maximum(0.,x-knee)/(1.-knee)
        integral=x-.5*(1.-knee)*portion**2
        s[:j+1,0]=p[j,0]+level*reach*(.5*(1.+knee)-integral)
        s[:j+1,1]=y
        # A return along a downstroke should stay close to its new
        # centreline, then leave it naturally on the way to the bar.
        tail=p[j+1:]
        branch=np.flatnonzero(tail[:,1]<np.median(y))
        if len(branch):
            last=int(branch[0])
            sub=tail[:last]
            if len(sub):
                delta=np.interp(sub[:,1],y,s[:j+1,0]-upper[:,0])
                fade=np.clip((sub[:,1]-np.median(y))/(level*.25),0.,1.)
                s[j+1:j+1+last,0]+=delta*fade
        result=[s,*lines[1:]]
        ref=list(samples)
    else:
        # A detached, shallow first mark above a long vertical can be a
        # mis-segmentation. Require an actual unbroken exemplar with both
        # canonical strokes in the same orientation, spanning most of the
        # glyph height. Preserve a separate covering bar.
        if any(e.lines is not None for e in refs.values()):return lines
        second=lines[1]
        if p[-1,0]>p[0,0]-10 or np.ptp(p[:,1])>20 or np.ptp(second[:,1])<30:return lines
        if np.ptp(second[:,0])>np.ptp(second[:,1])*.45:return lines
        donors={}
        for k,(angle,s) in samples.items():
            a,h,_=inclination(k)
            if a>=np.pi/4 or h<32 or abs(a-spec[0])>.35:continue
            if s[-1,1]-s[0,1]<46 or np.ptp(s[:,0])>33 or angle<np.pi/4:continue
            if arc(s)>np.ptp(s[:,1])*1.4:continue
            donors[k]=(angle,s)
        if not donors:return lines
        k=min(donors,key=lambda k:abs(inclination(k)[2]-spec[2]))
        goal,s=donors[k]
        anchor=np.array([second[:,0].min(),before[1]])
        out=s-np.array([s[-1,0],s[0,1]])+anchor
        if not np.isfinite(out).all():return lines
        ref=list(donors)
        details['opening_source']=k
        result=[out,*lines[2:]]
    details['opening_angle']=dict(sources=ref,angle_deg=float(np.degrees(goal)),contacts=len(result))
    return geo.center(result,74.)


def transfer(c,lines,refs,online,details):
    if c in refs:raise ValueError('Reference overlaps query')
    if not online:lines=roof(c,lines,refs,details)
    return descending(c,lines,refs,details)
