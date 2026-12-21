# SPDX-License-Identifier: AGPL-3.0-only
"""Bring the optical input to the public library's apparent line width.

Estimate a single ink-area to edge-length ratio from the reference images.
No direction, path timing or hidden trajectory is reconstructed. Work with
a copy at the original resolution and close no explicit stroke gaps.
"""
from __future__ import annotations
import cv2
import numpy as np


def strength(x):
    # Equivalent radius in units of the standard 48px tile. Dark corners
    # contribute area, both sides of a fine stroke contribute to perimeter.
    gx=np.diff(x,axis=2,append=0.)
    gy=np.diff(x,axis=1,append=0.)
    area=x.sum((1,2))
    mass=np.hypot(gx,gy).sum((1,2))
    eligible=(area>=15.)&(mass>=24.)
    if not eligible.any():return .94
    return float(np.median(area[eligible]/mass[eligible]))


def images(st):
    if st.online:return {e.label:e.image for e in st.examples}
    if hasattr(st,'images27'):return st.images27
    raw=[]
    for e in st.examples:
        data=e.full_photo if getattr(e,'full_photo',None) is not None else e.image
        x=np.array(data,dtype=np.float32,copy=True)
        if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Expected a finite grayscale ink image')
        if x.shape!=(96,96):x=cv2.resize(x,(96,96),interpolation=cv2.INTER_LINEAR)
        peak=max(float(np.percentile(x,99.5)),float(x.max())*.68,.01)
        raw.append(np.clip(x/peak,0.,1.))
    y=np.stack(raw)
    def shrink(a):return a.reshape(len(a),48,2,48,2).mean((2,4))
    base=strength(shrink(y))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    operation=cv2.dilate if base<.94 else cv2.erode
    alt=np.stack([operation(v,kernel) for v in y])
    # Shared normalization for the images of this input, no adjustment
    # from generated outputs, identity, query letter, or the evaluation set.
    target=.94
    extreme=strength(shrink(alt))
    frac=np.clip((target-base)/(extreme-base) if abs(extreme-base)>.03 else 0.,0.,.92)
    x=np.clip((shrink(y+frac*(alt-y))-.035)*1.14,0.,1.)
    st.images27={e.label:v for e,v in zip(st.examples,np.rint(x*255).astype('u1'),strict=True)}
    return st.images27
