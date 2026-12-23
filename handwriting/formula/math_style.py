# SPDX-License-Identifier: AGPL-3.0-only
"""Profile-local estimates for mathematical handwriting. No photo stored."""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


@dataclass(frozen=True)
class Style:
    lean: float = 0.0        # rightward rise per unit of height
    aspect: float = 1.0
    weight: float = .069
    wobble: float = .032


def measure(mask):
    y,x = np.nonzero(mask)
    if len(x)<12 or np.ptp(y)<8:
        return None
    w,h = np.ptp(x)+1,np.ptp(y)+1
    # Gradient points normal to the pen. Use near-vertical segments only.
    a = np.pad(np.uint8(mask)*255,4)
    blurred = cv2.GaussianBlur(a,(7,7),1.25)
    gx,gy = [cv2.Sobel(blurred,cv2.CV_32F,*d) for d in ((1,0),(0,1))]
    good = (abs(gx)>120)&(abs(gy)<.58*abs(gx))
    lean = float(np.median(gy[good]/gx[good])) if good.sum()>12 else 0.
    dist = cv2.distanceTransform(np.uint8(a>0),cv2.DIST_L2,5)
    ridge = (dist>0)&(dist>=cv2.dilate(dist,np.ones((3,3),np.uint8)))
    return lean,float(w/h),float((2*np.median(dist[ridge])-.65)/h)


@lru_cache(6)
def _chinese(path,mode,revision):
    from handwriting.render import ink_r4_refs
    _,refs = ink_r4_refs.load(path,mode,revision)
    from handwriting.formula.math_transfer import describe, summarize
    rows = []
    desc = []
    for c in sorted(refs)[:120]:
        a = refs[c]
        if mode=='inkr4-ipad':
            xy = a[:,:2]
            xy = np.int32(6+(xy-xy.min(0))*82/max(1,np.ptp(xy,0).max()))
            mask = np.zeros((96,96),np.uint8)
            for s in np.split(xy,np.flatnonzero(a[:,2]<0)+1):
                if len(s): cv2.polylines(mask,[s],False,1,3)
        else:
            mask = a>90
        desc.append(describe(np.uint8(mask)*255 if mode=='inkr4-ipad' else a))
        row = measure(mask)
        if row: rows.append(row)
    return (np.median(rows,0) if rows else (0,1,.045)),summarize(desc)


def reference(profile,mode):
    from handwriting.render import ink_r4_refs, ink_release
    path = ink_release.personal_file(profile,mode)
    return _chinese(path,mode,ink_r4_refs.stamp(path)) if path else ((0,1,.045),None)


def baseline(chinese,letters):
    lean,aspect,weight = chinese
    aspect = 1+.35*(aspect-1)
    weight = .063+.45*(weight-.045)
    rows = [measure(a>90) for c,a in letters.items() if c.isalnum()]
    if any(rows):
        l,r,w = np.median([q for q in rows if q],0)
        lean = .35*lean+.65*l
        aspect = .55*aspect+.45*r/.68
        weight = .55*weight+.45*w
    wobble = .032
    params = np.clip([lean,aspect,weight,wobble],[-.32,.76,.046,.012],[.32,1.23,.108,.06])
    return Style(*map(float,params))
