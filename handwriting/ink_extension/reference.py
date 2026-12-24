# SPDX-License-Identifier: AGPL-3.0-only
"""Use different characters of one author. Never query a target handwriting record."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256

import cv2
import numpy as np
from .content import center


@dataclass(frozen=True)
class Reference:
    masks: np.ndarray
    pressure: tuple[float,float]
    source_count: int
    aspect: float
    ink: float
    spread: tuple[float,float]


def tablet(trace):
    """Rasterize pen-down only, at the exact scale used by the training masks."""
    if (trace.ndim!=2 or trace.shape[1]<3 or len(trace)<2 or not np.isfinite(trace).all()
            or not np.isin(trace[:,2],(-1,1)).all() or trace[-1,2]!=-1):
        raise ValueError('字扩展参考的平板分笔无效')
    points = trace[:,:2].astype('f')
    span = float(np.ptp(points,axis=0).max())
    if span<.00001:
        raise ValueError('参考笔迹没有有效跨度')
    xy = (points-(points.min(0)+points.max(0))*.5)*(72./span)
    parts = np.split(np.rint((xy+47.5)*8).astype('i'),np.flatnonzero(trace[:-1,2]<0)+1)
    image = np.zeros((96,96),'u1')
    cv2.polylines(image,[a if len(a)>1 else a[[0,0]] for a in parts],False,255,2,cv2.LINE_AA,shift=3)
    return cv2.resize(image,(48,48),interpolation=cv2.INTER_AREA)


def paper(image):
    if image.ndim!=2 or image.dtype!=np.uint8 or not image.any():
        raise ValueError('字扩展的纸笔参考需要非空单字灰度图')
    a = center(image)
    # Estimate line width across the whole sample. Pixel distance peaks round to
    # the same value for most fine strokes, even if one scan is much lighter.
    ink = (a>127).astype('u1')
    contours = cv2.findContours(ink,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
    perimeter = sum(cv2.arcLength(c,True) for c in contours)
    width = 2.*float(a.sum())/255./max(1.,perimeter)
    adjust = np.clip((width-3.74)*.43,-.87,1.15) if perimeter>10 else 0.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    op = cv2.erode if adjust>0 else cv2.dilate
    r = abs(float(adjust))
    if r>1.:
        a = op(a,kernel)
        r -= 1.
    a = cv2.addWeighted(a,1.-r,op(a,kernel),r,0.)
    return cv2.resize(a,(48,48),interpolation=cv2.INTER_AREA)


def pressure_profile(samples):
    if not samples:
        return 0.,1.
    values = np.concatenate(samples)
    if not np.isfinite(values).all() or values.min()<0. or values.max()>1.:
        raise ValueError('笔迹参考的压力记录不在 0 至 1 内')
    valid = values[values>0]
    if len(valid)<9 or np.ptp(valid)<.015:
        return 0.,1.
    a,b,c = np.percentile(valid,[15,50,85])
    trust = min(1.,len(valid)/90)
    return float(np.clip(b-.22,-.092,.14)*trust),float(1.+np.clip((c-a)/.267-1.,-.35,.55)*trust)


def geometry(mask):
    y,x = np.nonzero(mask>64)
    if len(x)<2:
        return [0.,0.,0.,0.]
    h,w = 1+np.ptp(y),1+np.ptp(x)
    mass = mask.astype('f')/255.
    return [w/h,float(mass.sum()/mask.size),float(x.std()),float(y.std())]


def angles(masks):
    """Small corrections for strongly rising horizontals and leaning stems."""
    a = np.stack([cv2.resize(m,(96,96),interpolation=cv2.INTER_LINEAR) for m in masks])
    g = np.stack([cv2.GaussianBlur(v,(5,5),1.) for v in a]).astype('f')/255.
    gx = g[:,1:-1,2:]-g[:,1:-1,:-2]
    gy = g[:,2:,1:-1]-g[:,:-2,1:-1]
    theta = (np.degrees(np.arctan2(-gx,gy))+90.)%180.-90.
    weights = gx*gx+gy*gy
    def mu(bias):
        v = (theta-bias+90.)%180.-90.
        p = weights*np.exp(-(v/24.)**2)
        return float(np.median((p*v).sum((1,2))/p.sum((1,2)).clip(1.e-6)))
    trust = min(1.,len(a)/24.)
    return tuple(float(k) for k in np.clip(np.radians([mu(0.)*.75+1.,mu(90.)*.72-.4])*trust,-.086,.085))


def select(data,excluded=(),limit=96):
    """Fixed label-independent sampling order across all devices and batch sizes."""
    order = sorted(set(data)-set(excluded),key=lambda c:sha256(c.encode('utf8')).digest())
    if not order:
        raise ValueError('字扩展至少需要一个异字参考')
    return order[:limit]


def build(data,mode,excluded=(),limit=96):
    dynamic = mode in ('ipad','inkr4-ipad')
    if not dynamic and mode not in ('photo','inkr4-photo'):
        raise ValueError('字扩展仅支持平板或纸笔参考')
    selected = select(data,excluded,limit)
    tiles = []
    measured = []
    pressure = []
    for c in selected:
        a = data[c]
        if dynamic:
            t = tablet(a)
            if a.shape[1]>=4:
                pressure.append(a[:,3])
        else:
            t = paper(a)
        geom = geometry(t)
        if geom[1]>0:
            tiles.append(t)
            measured.append(geom)
    if not tiles:
        raise ValueError('没有有效的字扩展参考')
    values = np.asarray(measured)
    ok = (values[:,1]>.022)&(values[:,1]<.36)&(values[:,0]>.14)&(values[:,0]<3.1)
    if ok.sum() < max(3,len(selected)//2):
        ok[:] = True
    aspect,ink,sx,sy = np.median(values[ok],axis=0).tolist()
    masks = np.stack(tiles)[ok]
    masks.setflags(write=False)
    return Reference(masks,pressure_profile(pressure),len(selected),aspect,ink,(sx,sy))
