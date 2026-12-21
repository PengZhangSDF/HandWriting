# SPDX-License-Identifier: AGPL-3.0-only
"""Spatial handwriting evidence for the incremental ink24 decoder."""
import numpy as np
from . import geometry as geo


def measure(images):
    # Mode of the orientation distribution, estimated separately on each axis.
    import cv2
    xx=[]
    for im in images:
        a=cv2.GaussianBlur(im.astype('f')/255,(5,5),.75)
        gx=cv2.Sobel(a,cv2.CV_32F,1,0)
        gy=cv2.Sobel(a,cv2.CV_32F,0,1)
        v,w,u=[cv2.GaussianBlur(t,(9,9),1.8) for t in (gx*gx,gy*gy,gx*gy)]
        d=np.hypot(v-w,2*u)
        keep=(d>.025)&(d>.63*(v+w))
        xx.append(np.stack([.5*np.arctan2(-2*u,w-v)[keep],d[keep]]))
    theta,weights=np.hstack(xx)
    result=[]
    for s in (theta,(np.pi-theta)%np.pi-np.pi/2):
        angle=0.
        for width in (.23,.15,.11,.085):
            mass=np.exp(-.5*((s-angle)/width)**2)*weights
            angle=(s*mass).sum()/max(.01,mass.sum())
        result.append(float(angle))
    return np.array(result)


def calibrate(lines,target):
    # Joint affine correction preserves crossings. Only trust runs with at least
    # 14 units of uninterrupted pen travel and little curvature.
    vec=[]
    for s in lines:
        p,_=geo.station(s,1.)
        if len(p)<16: continue
        d=p[15:]-p[:-15]
        vec.extend(d[geo.length(d)>13.8])
    if not vec:return lines
    angles=np.arctan2(*np.array(vec).T[::-1])
    shear=[]
    for a,goal in zip((angles,np.pi/2-angles),target):
        z=(a+np.pi/2)%np.pi-np.pi/2
        weight=np.exp(-.5*((z-goal)/.19)**2)
        correction=((goal-z)*weight).sum()/(14+weight.sum())
        shear.append(np.clip(.78*correction,-.095,.095))
    matrix=np.array([[1,shear[1]],[shear[0],1]],'f')
    scale=max(np.ptp(np.vstack(lines),axis=0))
    return geo.center([s@matrix.T for s in lines],scale)
