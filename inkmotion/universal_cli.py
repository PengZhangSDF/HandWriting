# SPDX-License-Identifier: AGPL-3.0-only
"""Apply one frozen model to any folder of labelled handwriting examples."""
from __future__ import annotations
import json
import cv2
import numpy as np
from PIL import Image,ImageOps
from . import paperink, line_data
from .universal import Example
from .corpus import digest
from handwriting.pen import pencil_dynamics as pd
from handwriting.pen import pen_model as pm


def photo(path):
    with Image.open(path) as f:
        a=np.array(ImageOps.exif_transpose(f).convert('L'))
    border=np.r_[a[0],a[-1],a[:,0],a[:,-1]]
    if np.median(border)>128:
        a=255-a
    ink=(a.astype('f')-np.median(np.r_[a[0],a[-1],a[:,0],a[:,-1]])).clip(0,255)
    nonzero=ink[ink>35]
    if not len(nonzero):
        raise ValueError('Blank photo')
    ink=np.uint8((ink*255/max(65.,np.percentile(nonzero,96))).clip(0,255))
    y,x=np.nonzero(ink>=65)
    mid=np.array([x.max()+x.min(),y.max()+y.min()])*.5
    gain=72./max(1.,np.ptp(x),np.ptp(y))
    return cv2.warpAffine(ink,np.column_stack([np.eye(2)*gain,47.5-mid*gain]),(96,96))


def example(label,path,mode):
    if mode=='photo':
        from .universal_proportions import image_extent
        item=Example.photo(label,photo(path))
        item.source_extent=image_extent(path)
        return item
    page=paperink.read(path)
    if page.data.get('label')!=label:
        raise ValueError('Single-glyph pressure example does not match label')
    return trace_example(label,line_data.clean(page))


def trace_example(label,lines):
    """Encode the same cleaned pen channels for single cells and reviewed glyphs."""
    xy=np.vstack([s[:,:2] for s in lines])
    unit=max(1.,np.ptp(xy,axis=0).max())
    sensor=[]
    for s in lines:
        distance=pd.arc(s[:,:2])/unit
        clock=(s[:,2]-s[0,2])/1000
        l,r=np.maximum(0.,distance-.04),np.minimum(distance[-1],distance+.04)
        speed=(r-l)/(np.interp(r,distance,clock)-np.interp(l,distance,clock)).clip(.001)
        sensor.append(np.column_stack([s[:,3],speed.clip(0.,18.)]))
    item=Example.trace(label,[s[:,:2] for s in lines],sensor)
    item.source_extent=np.ptp(xy,axis=0)
    return item


def manifest(path,mode,exclude,limit):
    if mode=='photo' and path.is_dir():
        inputs=[]
        for f in sorted(path.rglob('*.png')):
            stem=f.stem.split('-')[0]
            if len(stem)==1:
                c=stem
            elif len(stem) in (4,5) and all(a in '0123456789abcdefABCDEF' for a in stem):
                c=chr(int(stem,16))
            else:
                continue
            inputs.append((c,f))
    else:
        rows=json.loads(path.read_text('utf-8-sig'))
        inputs=[]
        for r in rows:
            loc=(path.parent/r['path']).resolve()
            if not loc.is_relative_to(path.parent.resolve()):
                raise ValueError('Example is outside input folder')
            if 'sha256' in r and digest(loc.read_bytes())!=r['sha256']:
                raise ValueError('Source file hash mismatch')
            inputs.append((r['text'],loc))
    records={}
    for c,p in inputs:
        if len(c)==1 and c in pm.medians() and c not in exclude:
            records.setdefault(c,p)
    if not records:
        raise ValueError('No distinct labelled examples outside the query')
    keys=sorted(records)
    subset=np.linspace(0,len(keys)-1,min(len(keys),limit),dtype=int)
    return [example(keys[j],records[keys[j]],mode) for j in subset]
