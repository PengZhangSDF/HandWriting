# SPDX-License-Identifier: AGPL-3.0-only
"""Public candidate trajectories and content hashes."""
from hashlib import sha256
import os
from .online import WORK, normalize
import numpy as np
import cv2

CACHE = WORK/'online-v1'
MAX_N = 160


def digest(data):
    return sha256(data).hexdigest()


def cache_path(c):
    return CACHE/f'{ord(c):05x}.npz'


def draw_small(a):
    out = np.zeros((96,96),np.uint8)
    xy = np.rint((a[:,:2]+47.5)*8).astype(np.int32)
    p = np.split(xy,np.flatnonzero(a[:-1,3]>.5)+1)
    # Single-point dots are strokes in the online data.
    cv2.polylines(out,[s if len(s)>1 else s[[0,0]] for s in p],False,255,2,cv2.LINE_AA,shift=3)
    return cv2.resize(out,(48,48),interpolation=cv2.INTER_AREA)


def public_bank(c,book,cache=True):
    file = cache_path(c)
    if cache and file.is_file():
        with np.load(file,allow_pickle=False) as z:
            if z['label'].item()!=c:
                raise ValueError('mismatched public data')
            return {k:z[k] for k in ('points','writer','ids','images')}
    ids,points,writers,ims = [],[],[],[]
    for i in book.ids_for(c):
        a,w = book.read(i,c)
        if len(a)>MAX_N or np.ptp(a[:,:2],axis=0).max()<3:
            continue
        a = normalize(a)
        b = np.zeros((MAX_N,3),'f4')
        b[:len(a),:2]=a[:,:2]
        # +1 for pen down to next point, -1 for lift, 0 for padding.
        b[:len(a),2] = 1-2*a[:,3]
        points.append(b)
        ids.append(i)
        writers.append(w)
        ims.append(draw_small(a))
    if not ids:
        raise KeyError(c)
    data=dict(points=np.asarray(points,dtype='f2'),ids=np.array(ids,'i4'),
              writer=np.array(writers,'i4'),images=np.stack(ims))
    if cache:
        file.parent.mkdir(parents=True,exist_ok=True)
        tmp=file.with_suffix(f'.{os.getpid()}.npz')
        np.savez(tmp,label=c,**data)
        os.replace(tmp,file)
    return data
