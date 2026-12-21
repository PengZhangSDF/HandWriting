# SPDX-License-Identifier: AGPL-3.0-only
"""Pen-tip calibration from cross-sections of aligned training ink."""
import cv2
import numpy as np

from handwriting.pen import pen_structure as geom


def category(c):
    p,_,_,_,axes = geom.describe(c)
    span = p[:,-1]-p[:,0]
    dx,dy = span.T
    length = np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)
    simple = np.linalg.norm(span,axis=1) > length*.91
    # Horizontal, vertical, left/right sweep, turn, isolated short marks.
    return np.select([length<14,axes[:,:,0].sum(1)==geom.K,axes[:,:,1].sum(1)==geom.K,
                      simple & (dx<0) & (dy>0),simple & (dx>0) & (dy>0)],
                     [5,0,1,2,3],default=4)


def measure(tile,guide):
    """Estimate local width without counting a nearby parallel stroke.

    Use the connected profile around the center, reject wide junctions,
    misaligned samples and parts that run off the measurement strip.
    """
    direction = np.gradient(guide,axis=1)
    normal = np.stack([-direction[...,1],direction[...,0]],-1)
    normal /= np.maximum(np.linalg.norm(normal,axis=2,keepdims=True),.05)
    grid = guide[:,:,None,:]+47.5+normal[:,:,None,:]*np.linspace(-5,5,21)[None,None,:,None]
    lines = cv2.remap(tile,grid.reshape(-1,21,2).astype(np.float32),None,cv2.INTER_LINEAR)/255.
    center = lines[:,10]
    active = lines>.29
    left = np.cumprod(active[:,10::-1],1)
    right = np.cumprod(active[:,10:],1)
    extent = left.sum(1)+right.sum(1)-1
    widths = (left*lines[:,10::-1]+right*lines[:,10:]).sum(1)-center
    reject = (extent>13) | (extent<3) | (left[:,-1]!=0) | (right[:,-1]!=0) | (center<.43)
    return np.where(reject,np.nan,widths*.25).reshape(guide.shape[:2])


def fit(labels,refs,guides):
    cats = np.concatenate([category(c) for c in labels])
    samples = np.concatenate([measure(image,guide[0]) for image,guide in zip(refs,guides)])
    median = np.nanmedian(samples)
    if not np.isfinite(median) or median<.3:
        return [[1.]*geom.K for _ in range(6)]
    values = []
    for i in range(6):
        group = samples[cats==i]
        # A weak prior prevents rare stroke classes determining a writer's style.
        v = np.nanmedian(np.vstack([group,np.full((8,geom.K),median)]),axis=0)
        values.append(np.clip(v/median,.48,1.45).tolist())
    return values


def descriptors(c):
    p = geom.describe(c)[0]
    center = p.mean(1)
    span = np.ptp(p,axis=1)
    return np.column_stack([center/30.,span/30.,((p[:,::3]-center[:,None])/13.).reshape(len(p),-1)])


def profiles(labels,refs,guides):
    """Keep characteristic width changes from well-supported pen motions."""
    import torch
    cats = np.concatenate([category(c) for c in labels])
    samples = np.concatenate([measure(image,guide[0]) for image,guide in zip(refs,guides)])
    keys = np.concatenate([descriptors(c) for c in labels])
    bank = {}
    for code in range(6):
        select = (cats==code)&(np.isfinite(samples).sum(1)>=10)
        if select.sum()<4:
            continue
        curves = samples[select]
        # Interpolate masked junctions, remove the mean pressure already
        # in the neural prediction and cap the influence of a single scan.
        for row in curves:
            ix = np.flatnonzero(np.isfinite(row))
            row[:] = np.interp(np.arange(geom.K),ix,row[ix])
        curves -= np.median(curves,axis=1,keepdims=True)
        residual = curves-np.median(curves,axis=0)
        residual = np.clip(residual,-.65,.65)
        bank[code] = (torch.from_numpy(keys[select].astype('float32')),
                      torch.from_numpy(residual.astype('float32')))
    return bank


def variations(c,cats,bank):
    result = np.zeros((len(cats),geom.K),np.float32)
    if not bank:
        return result
    vectors = descriptors(c)
    for code in np.unique(cats):
        if code not in bank:
            continue
        keys,values = bank[code]
        delta = vectors[cats==code,None]-keys.numpy()[None]
        dist = np.sum(delta*delta,axis=2)
        ids = np.argmin(dist,axis=1)
        result[cats==code] = values.numpy()[ids]/(1.+.4*dist.min(1)[:,None])
    return result


def proportions(labels,guides,generated):
    """Learn typical travel by motion type from the aligned template paths."""
    def lengths(p):
        return np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)
    groups = np.concatenate([category(c) for c in labels])
    target = lengths(np.concatenate([p for p,_,_ in guides]))
    base = lengths(np.concatenate(generated))
    ratio = target/np.maximum(base,1.)
    result = []
    for code in range(6):
        selected = (groups==code)&(ratio>.27)&(ratio<2.5)
        median = np.median(np.r_[ratio[selected],np.ones(10)])
        result.append(float(np.clip(median,.86,1.22)))
    return result
