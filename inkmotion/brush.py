# SPDX-License-Identifier: AGPL-3.0-only
"""Learn an individual's pen profile along a directed path.

Training photographs supervise only local ink mass. High-confidence cross sections
explain variation within each glyph, separate from the overall scale of the scan.
Optional paperink data provide actual pressure and elapsed time with their own
supervision. Point density in the external copybook is never treated as speed.
"""
import cv2
import numpy as np
from . import geometry as geo


def cross_sections(image, lines, proposal):
    """Directed transects with ridge recentering, coverage, and crossing rejection."""
    p = np.concatenate([a for a,_ in lines])
    x = np.concatenate([b for _,b in lines])
    tangent = x[:,10:12]
    normal = np.column_stack([-tangent[:,1],tangent[:,0]])
    t = np.arange(-6.,6.01,.4,dtype='f')
    def sample(grid):
        return cv2.remap(image,np.float32(grid+47.5),None,cv2.INTER_LINEAR).astype('f')/255.
    # Reject overlap with another branch. Local turns of the same path do not
    # count as crossings unless the remote piece comes back alongside it.
    branch = np.repeat(np.arange(len(lines)),[len(v) for v,_ in lines])
    idx = np.arange(len(p))
    d2 = (p*p).sum(1)
    r = d2[:,None]+d2[None]-2*p@p.T
    r[(branch[:,None]==branch[None]) & (np.abs(idx[:,None]-idx[None])<9)] = 1.e4
    isolation = np.clip((np.sqrt(np.maximum(0,r.min(1)))-2.4)/2.9,0,1)
    grid = p[:,None]+normal[:,None]*t[None,:,None]
    a = sample(grid)
    # Require nearby image support. Estimate transverse offset on both sides.
    peak = (a-.047*t*t).argmax(1)
    peak_offset = t[peak]
    mid = p+normal*peak_offset[:,None]
    a = sample(mid[:,None]+normal[:,None]*t[None,:,None])
    centre = len(t)//2
    valid = a>.155
    left = np.cumprod(valid[:,:centre+1][:,::-1],1)[:,::-1]
    right = np.cumprod(valid[:,centre:],1)
    region = np.concatenate([left[:,:-1],right],1)
    width = (a*region).sum(1)*.4
    mass = a*region
    offset = (mass*t).sum(1)/np.maximum(mass.sum(1),.01)
    # Dominant tangent inferred from a local structure tensor.
    field = cv2.GaussianBlur(image.astype('f')/255.,(5,5),.9)
    gx,gy = (cv2.Sobel(field,cv2.CV_32F,i,j,ksize=3) for i,j in [(1,0),(0,1)])
    xx,yy,xy = (cv2.GaussianBlur(z,(11,11),1.78) for z in [gx**2,gy**2,gx*gy])
    ix,iy = np.rint(mid+47.5).astype('i').clip(0,95).T
    agreement = ((normal[:,0]**2*xx[iy,ix]+normal[:,1]**2*yy[iy,ix]+
                2*normal[:,0]*normal[:,1]*xy[iy,ix])/(xx[iy,ix]+yy[iy,ix]+.002))
    weight = isolation*np.clip((agreement-.47)/.35,0,1)
    weight *= np.clip((3.6-abs(peak_offset+offset))/2.1,0,1)
    weight *= np.clip(a[:,centre]/.46,0,1)
    weight *= (width>.33)&(width<7.8)&(left[:,0]==0)&(right[:,-1]==0)
    # Direction ambiguity is penalized separately from local shape agreement.
    if proposal is not None:
        directions = proposal[iy,ix]
        cos = (directions*tangent).sum(1)
        weight *= np.clip(.48+.52*cos,.08,1.)
    use = weight>.04
    return np.float32(x[use]),np.float32(width[use]),np.float32(weight[use])


def agreement(plans):
    direction = np.zeros((96,96,2),'f')
    for plan in plans:
        for stroke in geo.strokes(plan):
            if len(stroke)<=1:
                continue
            p,t = geo.station(stroke,1.)
            if len(p)<=1:
                continue
            v = geo.unit(np.gradient(p,axis=0))
            x,y = np.rint(p+47.5).astype('i').clip(0,95).T
            np.add.at(direction,(y,x),v)
    direction = cv2.GaussianBlur(direction,(11,11),1.75)
    return direction/np.maximum(.42,geo.length(direction))[...,None]


def weighted_median(y,w):
    idx = np.argsort(y)
    return float(y[idx[np.searchsorted(np.cumsum(w[idx]),.5*w.sum())]])


def sections(tile,paths,scores):
    direction = agreement(paths)
    xs,ys,ws = [],[],[]
    for path,score in zip(paths[:3],scores[:3]):
        lines = geo.directed_features(geo.strokes(path),step=1.2)
        x,y,w = cross_sections(tile,lines,direction)
        xs.append(x)
        ys.append(y)
        ws.append(w*np.exp((score-scores[0])*52))
    x,y,w = map(np.concatenate,(xs,ys,ws))
    if w.sum()<8:
        return None
    size = weighted_median(y,w)
    return x,y/size,w,size
