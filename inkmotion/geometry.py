# SPDX-License-Identifier: AGPL-3.0-only
"""Geometry of ordered, variable-length strokes. All coordinates are y-down."""
import cv2
import numpy as np


def length(v):
    return np.linalg.norm(v,axis=-1)


def unit(v):
    return v/np.maximum(1.e-6,length(v))[...,None]


def strokes(plan):
    """CASIA path (x, y, next_down). Keep dots. Never connect across a lift."""
    q = plan[plan[:,2]!=0].astype('f')
    if not len(q) or q[-1,2]!=-1 or np.any(np.abs(q[:,2])!=1):
        raise ValueError('invalid stroke termination')
    return np.split(q[:,:2],1+np.flatnonzero(q[:-1,2]<0))


def pack(lines):
    q = np.concatenate(lines).astype('f')
    state = np.ones(len(q),'f')
    state[np.cumsum([len(s) for s in lines])-1] = -1
    return np.column_stack([q,state])


def center(lines,scale=None):
    q = np.concatenate(lines)
    mid = (q.max(0)+q.min(0))/2
    k = 1 if scale is None else scale/max(.01,float(np.ptp(q,axis=0).max()))
    return [np.float32((s-mid)*k) for s in lines]


def smooth_line(p, epsilon=.52, radius=1.25):
    """Remove subpixel reversals and round corners locally, leaving long lines straight."""
    if len(p)<3:
        return p
    a = cv2.approxPolyDP(p.astype('f'),epsilon,False).reshape(-1,2)
    if len(a)<3:
        return a
    v = np.diff(a,axis=0)
    n = length(v)
    turns = (unit(v[:-1])*unit(v[1:])).sum(1)
    # Avoid flattening sharp backtracking gestures. Short edges retain their extent.
    d = np.minimum(.38*np.minimum(n[1:],n[:-1]),radius*(1.3+.75*turns))
    b = a[1:-1]
    u,w = b-d[:,None]*unit(v[:-1]),b+d[:,None]*unit(v[1:])
    q = np.stack([u,.25*(u+w)+.5*b,w],1)
    return np.vstack([a[0],q.reshape(-1,2),a[-1]]).astype('f')


def station(s, step=1.1):
    """Sample a single line in arc length, keeping the original endpoints."""
    t = np.r_[0.,np.cumsum(length(np.diff(s,axis=0)))]
    if t[-1]<.01:
        return s[:1].astype('f'),np.zeros(1,'f')
    u = np.linspace(0,t[-1],max(2,int(np.ceil(t[-1]/step)+1)),dtype='f')
    return np.column_stack([np.interp(u,t,d) for d in s.T]).astype('f'),u


def render(lines, widths, opacity=None, scale=4, softness=.36, *, half_side=48):
    """Subpixel variable-width polyline renderer with round joins and tapered ends."""
    side = 2*half_side*scale
    canvas = np.zeros((side,side),'u1')
    if opacity is None:
        opacity = [np.ones(len(s),'f') for s in lines]
    for s,w,o in zip(lines,widths,opacity,strict=True):
        if len(s)!=len(w) or len(o)!=len(w):
            raise ValueError('brush alignment mismatch')
        p = np.rint((s+half_side)*scale-.5).astype('i')
        r = np.maximum(.2,w*scale/2-.25)
        k = np.clip(np.rint(o*255),0,255).astype('i')
        if len(p)>1:
            v = unit(np.diff(s,axis=0))
            v = np.column_stack([-v[:,1],v[:,0]])*r[:-1,None]
            u = np.column_stack([-unit(np.diff(s,axis=0))[:,1],
                                 unit(np.diff(s,axis=0))[:,0]])*r[1:,None]
            quads = np.rint(np.stack([p[:-1]+v,p[:-1]-v,p[1:]-u,p[1:]+u],1)).astype('i')
            for poly,val in zip(quads,np.maximum(k[:-1],k[1:])):
                cv2.fillConvexPoly(canvas,poly,int(val),cv2.LINE_8)
        for pt,rad,val in zip(p,np.rint(r).astype('i'),k):
            cv2.circle(canvas,tuple(pt),int(rad),int(val),-1)
    if softness>0:
        canvas = cv2.GaussianBlur(canvas,(0,0),softness*scale)
    return cv2.resize(canvas,(2*half_side,2*half_side),interpolation=cv2.INTER_AREA)


def directed_features(lines, step=1.1):
    """Unit tangents, reach, local reversals, transition directions and arc progress."""
    result = []
    for j,s in enumerate(lines):
        p,a = station(s,step)
        n = len(p)
        def diff(dist):
            left,right = (np.clip(np.arange(n)+t,0,n-1) for t in (-dist,dist))
            return unit(p-p[left]),unit(p[right]-p)
        b = a[-1]-a
        u = a/np.maximum(a[-1],.01)
        cols = [p/36, u[:,None], np.repeat([[n*step/50]],n,axis=0),
                np.exp(-a[:,None]/np.array([[1.6,5,12]])),
                np.exp(-b[:,None]/np.array([[1.6,5,12]]))]
        for distance in (3,8,15):
            back,fore = diff(max(1,round(distance/step)))
            v = unit(back+fore)
            turn = np.stack([(back*fore).sum(1),back[:,0]*fore[:,1]-back[:,1]*fore[:,0]],1)
            cols.extend([v,turn])
        for off,dist in [(-1,a),(1,b)]:
            if 0<=j+off<len(lines):
                jump = (lines[j+off][0]-p[-1]) if off>0 else (p[0]-lines[j+off][-1])
            else:
                jump = np.zeros(2,'f')
            cols.append(np.exp(-dist[:,None]/8)*jump/35.)
        result.append((p,np.concatenate(cols,axis=1).astype('f')))
    return result
