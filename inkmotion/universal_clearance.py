# SPDX-License-Identifier: AGPL-3.0-only
"""Transfer relative whitespace inside an enclosure with sloping edges."""
import numpy as np
from .universal_structure import roles
from .universal_analogy_reader import same_slot
from .universal_enclosure import contour,station


def level(p,x):
    # Resample by pen-down arc, so pauses and long straight chords have
    # comparable influence. A short return at the end cannot dominate.
    s=station(p,45)
    q=np.sort(s[:,0])
    if q[-1]-q[0]<10:return
    a=s[:,0,None]-s[None,:,0]
    b=s[:,1,None]-s[None,:,1]
    use=a>.4*(q[-1]-q[0])
    slope=np.median(b[use]/a[use])
    return np.median(s[:,1]+(x[:,None]-s[:,0])*slope,axis=1)


def inside(lines):
    if not lines or len(lines)<4:return
    frame=contour(lines)
    if frame is None:return
    _,origin,extent,_=frame
    floor=lines[-1]
    # The bottom bar must be an independent contact, drawn left to right.
    if (floor[-1,0]-floor[0,0]<.35*extent[0] or floor[:,1].min()<0 or
        np.ptp(floor[:,1])>.65*np.ptp(floor[:,0])):return
    top=lines[1][:int(lines[1][:,1].argmin())+1]
    q=np.vstack([station(p,25) for p in lines[2:-1]])
    x,y=q.T
    roof=level(top,x)
    base=level(floor,x)
    if roof is None or base is None:return
    height=base-roof
    if height.min()<22 or np.ptp(y)<6:return
    if x.min()<origin[0]-3 or x.max()>origin[0]+extent[0]+3:return
    a=np.min(y-roof)
    b=np.min(base-y)
    if a<-3 or b<-3 or a+b<6:return
    return float(a),float(b),float(a/(a+b))


def position(c,lines,refs,details):
    if c in refs:raise ValueError('Overlapping enclosure support')
    if roles(c)[0]!='⿴':return lines
    current=inside(lines)
    if not current:return lines
    marks={}
    for i,k in same_slot(c,refs):
        if i:continue
        obs=inside(refs[k].lines)
        if obs:marks[k]=obs[2]
    if len(marks)<3:return lines
    a,b,ratio=current
    lo,goal,hi=np.quantile(list(marks.values()),[.25,.5,.75])
    if lo<=ratio<=hi:return lines
    delta=(a+b)*goal-a
    if abs(delta)<1:return lines
    out=[*lines[:2],*[p+np.float32([0,delta]) for p in lines[2:-1]],lines[-1]]
    new=inside(out)
    if not new or min(new[:2])<1:return lines
    details['enclosed_spacing']=dict(sources=marks,before=[a,b],after=list(new[:2]),delta_y=float(delta))
    return out
