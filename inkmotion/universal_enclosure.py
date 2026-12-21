# SPDX-License-Identifier: AGPL-3.0-only
"""A writer's repeated contour of a shared enclosure, from online contacts.

Only replace the two complete outer contacts when they are separate from
the insert. Preserve any authored tilt, bowed edges and pen returns.
"""
import numpy as np
from . import geometry as geo
from .universal_analogy_reader import same_slot
from .universal_structure import roles


def station(p,n=18):
    a=np.r_[0.,geo.length(np.diff(p,axis=0)).cumsum()]
    d=np.linspace(0,a[-1],n)
    return np.stack([np.interp(d,a,r) for r in p.T],1)


def contour(lines):
    if not lines or len(lines)<3:return
    a,b=lines[:2]
    if min(len(a),len(b))<3:return
    left=int(a[:,1].argmax())
    low=int(b[:,1].argmax())
    high=int(b[:low+1,1].argmin())
    if not (left and 0<high<low):return
    if a[:,0].max()>-5 or a[left,1]-a[0,1]<18 or a[0,1]>4:return
    if b[0,0]>=0 or b[0,1]>-5 or b[high,1]>-19 or b[high,0]-b[0,0]<10:return
    if b[low,1]-b[high,1]<38 or b[low,0]<2 or b[low:,1].min()<b[low,1]-21:return
    if b[high:low+1,0].min()<-1:return
    x0=np.median(a[:left+1,0])
    x1=np.median(b[high:low+1,0])
    top=b[high,1]
    bottom=b[low,1]
    span=np.array([x1-x0,bottom-top])
    if span[0]<18 or span[1]<42:return
    origin=np.array([x0,top])
    def norm(p):return (p-origin)/span
    # Align four phases. A rounded corner need not be a sharp change of
    # tangent. Estimate the highest point and turn back from the lowest.
    phases=[station(a[:left+1]),station(b[:high+1]),station(b[high:low+1]),
            station(a[left:],6),station(b[low:],6)]
    return norm(np.vstack(phases)),origin,span,(norm(a),norm(b))


def transfer(c,lines,refs,details):
    if c in refs:raise ValueError('Target found in enclosing examples')
    if roles(c)[0]!='⿴':return lines
    current=contour(lines)
    if current is None:return lines
    samples={}
    for i,k in same_slot(c,refs):
        if i!=0:continue
        r=contour(refs[k].lines)
        if r is not None:samples[k]=r
    if len(samples)<3:return lines
    seq,origin,span,_=current
    profiles=np.stack([x[0] for x in samples.values()])
    median=np.median(profiles,axis=0)
    costs=geo.length(profiles-median).mean(1)
    error=geo.length(seq-median).mean()
    if error<=np.median(costs):return lines
    k=list(samples)[int(costs.argmin())]
    # Keep the paired outer contacts from a single example, including
    # each turn and the curvature of its actual return. The new axes
    # follow the target's previously inferred component proportions.
    left,right=[np.float32(p*span+origin) for p in samples[k][3]]
    # Transfer edge curvature without copying a donor's individual
    # margin below the left vertical into a differently sized insert.
    height=np.ptp(lines[0][:,1])
    left[:,1]=lines[0][:,1].max()+(left[:,1]-left[:,1].max())*(height/np.ptp(left[:,1]))
    inner=np.vstack(lines[2:-1] or lines[2:])
    if inner[:,0].min()<origin[0]-2 or inner[:,0].max()>origin[0]+span[0]+2:return lines
    if inner[:,1].min()<origin[1] or inner[:,1].max()>origin[1]+span[1]+3:return lines
    out=[left,right,*lines[2:]]
    details['enclosure_contour']=dict(source=k,sources=list(samples),error=float(error),
        median_deviation=float(np.median(costs)),chosen_deviation=float(costs.min()))
    return geo.center(out,74.)
