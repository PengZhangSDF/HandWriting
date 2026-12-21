# SPDX-License-Identifier: AGPL-3.0-only
"""Estimate writer-specific stroke travel and connectivity on matched characters."""
import cv2
import numpy as np

from handwriting.pen import pen_model as pm
from handwriting.pen import pen_style as ps

KEYS = ('width','x_scale','y_scale','sweep','reach','join','slant')
NEUTRAL = (1.,1.,1.,0.,0.,0.,0.)


def traits(a):
    # The largest connected fraction is a proxy for continuity. Crossings
    # also contribute, so always check it together with ink mass and geometry.
    mask = (a>90).astype('uint8')
    _,cc,stats,_ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:,4] >= 7
    keep[0] = False
    y,x = np.nonzero(keep[cc])
    if not len(x):
        return np.zeros(7)
    area = stats[keep,4]
    w,h = np.ptp(x)+1,np.ptp(y)+1
    return np.array([area.max()/area.sum(), len(area), w, h, max(w,h)/(x.std()+y.std()+1),
                     a.sum()/255, (np.mean((x-x.mean())*(y-y.mean()))/(y.var()+25))])


def describe(images):
    return np.stack([traits(a) for a in images])


def summary(data):
    names = ('connected','components','width','height','reach','ink','shear')
    return dict(zip(names,np.round(data.mean(0),5).tolist()))


def travel(path, values):
    p,k,w = path
    width,sx,sy,sweep,reach,gap,slant = values
    p = p.copy()
    p[...,0] = p[...,0]*sx+slant*p[...,1]
    p[...,1] *= sy
    # Move the extremities more than the central body. Only long movements
    # get the full extension along the tangent.
    extent = np.linalg.norm(p,axis=2,keepdims=True)
    p *= 1+reach*np.clip((extent-19)/21,0,1)
    length = np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1,keepdims=True)
    scale = sweep*np.clip((length-12)/29,0,1)
    for edge,near in ((-1,-3),(0,2)):
        d = p[:,edge]-p[:,near]
        shift = scale*d/np.maximum(3.,np.linalg.norm(d,axis=1,keepdims=True))
        p[:,edge] += shift
        p[:,(edge+near)//2] += .42*shift
    if gap and len(p)>1:
        # Only bridge short gaps with a continuation in the actual direction
        # of travel. Never draw a chord across a radical or into a lifted dot.
        ends = p[:,-1].copy()
        d = ends-p[:,-3]
        toward = p[None,:,:,:]-ends[:,None,None,:]
        distance = np.linalg.norm(toward,axis=-1)
        forward = (toward*d[:,None,None,:]).sum(-1)
        aligned = forward > .60*distance*np.linalg.norm(d,axis=1)[:,None,None]
        candidates = aligned & (distance<=gap) & (distance>1.5)
        candidates &= (np.abs(np.arange(len(p))[:,None]-np.arange(len(p)))==1)[:,:,None]
        candidates &= (k>.60)[None,:,None] & (k>.60)[:,None,None] & (length>11)[:,:,None]
        ids = np.flatnonzero(candidates.any((1,2)))
        if len(ids):
            idx = np.where(candidates,distance,1e3)[ids].reshape(len(ids),-1).argmin(1)
            move = toward[ids,idx//pm.K,idx%pm.K]
            p[ids,-2] += .32*move
            p[ids,-1] += move*.91
    return (np.clip(p,-41,41),k,w),(width,.78)


def compare(images, refs, target):
    data = describe(images)
    dice = ps.scores(images,refs).mean(0)
    delta = (data-target)/[.16,1.6,9.,9.,.21,210.,.2]
    # Evaluate population bias and per-glyph deviations, to prevent a
    # global shift from hiding a mismatch on individual characters.
    error = .68*np.abs(delta.mean(0)).mean()+.32*np.abs(delta).mean()
    return np.r_[dice,error],data


def estimate(paths,refs):
    if len(paths)<72:
        return None,dict(confirmed=False, samples=len(paths))
    order = np.random.default_rng(3467).permutation(len(paths))
    n = min(128,len(paths)//2)
    def evaluate(ids):
        samples = [paths[i] for i in ids]
        ys = np.asarray(refs)[ids]
        target = describe(ys)
        def run(params):
            images = [ps.render(travel(path,params)) for path in samples]
            return compare(images,ys,target)
        return run,target
    trial,_ = evaluate(order[:n])
    cur = NEUTRAL
    start = trial(cur)[0]
    def objective(scores):
        return scores[:2].mean()-.105*scores[2]
    best = objective(start)
    # Bounded, writer-independent search. Evaluate the actual rasterizer.
    for j,grid in ((0,[.92,1.07,1.14]),(1,[.96,1.04,1.09,1.14]),
                   (2,[.96,1.03,1.07]),(3,[-1.,1.25,2.5,4.]),
                   (4,[-.055,.045,.095,.15]),(5,[4.,6.,8.]),
                   (6,[-.045,-.022,.022,.045]),(0,[.88,.94,1.,1.06,1.12])):
        for value in grid:
            params = (*cur[:j],value,*cur[j+1:])
            if params==cur:
                continue
            stats,_ = trial(params)
            score = objective(stats)
            if score>best+.00012 and np.all(stats[:2]>=start[:2]):
                best,cur = score,params
    test,target = evaluate(order[n:2*n])
    base,before = test(NEUTRAL)
    score,after = test(cur)
    ok = bool(score[2]<base[2] and np.all(score[:2]>=base[:2]) and objective(score)>objective(base))
    info = dict(confirmed=ok, fit=n, check=n, values=dict(zip(KEYS,cur)),
                before=base.tolist(), after=score.tolist(), measured=summary(target),
                original=summary(before), predicted=summary(after))
    return cur if ok else None,info
