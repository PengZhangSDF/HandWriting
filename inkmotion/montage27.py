# SPDX-License-Identifier: AGPL-3.0-only
"""Rank compatible public trajectories using anonymous spatial and temporal evidence."""
from __future__ import annotations
import numpy as np
import torch
import cv2
from .reader27 import logit, baseline
from .maps27 import capture, normalize
from .transfer27 import forecast, preference, physical_dist
from .gesture_events import events
from .universal import tensor


def draw(paths):
    data=paths.cpu().numpy()
    imgs=np.zeros((len(data),48,48),'u1')
    for j,seq in enumerate(data):
        im=np.zeros((96,96),'u1')
        pts=np.rint((seq[:,:2]+47.5)*8).astype(np.int32)
        ends=np.flatnonzero(seq[:,2]<0)+1
        if len(ends)==0:raise ValueError('Path has no releases')
        rows=np.split(pts[:ends[-1]],ends[:-1])
        cv2.polylines(im,[s if len(s)>1 else s[[0,0]] for s in rows],False,255,2,cv2.LINE_AA,shift=3)
        imgs[j]=cv2.resize(im,(48,48),interpolation=cv2.INTER_AREA)
    return tensor(imgs)[:,None]


def target(model,styles,pool,old,f,book):
    # Each entry has one query only; no original or mark is available here.
    score,p,a,links=old
    z=f['z']
    note=forecast(model,book,styles,pool,f)
    if note is not None:
        raw,adj,meta=note
        cross=.55*adj[1]+.45*adj[3]
    else:
        cross=f['mu']
    geometry=.47*f['mu']+.53*cross
    prior=preference(physical_dist(f,cross))
    s=score+1.02*prior+.016*f['all']
    logits=.41*logit(p)+.29*f['all']+1.15*score+1.1*prior
    w=logits.softmax(1)
    wt=(logits*.74).softmax(1)
    mean=(wt@z.flatten(1)).reshape_as(geometry)
    lookup=.52*mean+.48*geometry
    return s,w,lookup,cross


def score_one(model,f,pool,i,paths,observed,wt,expected,cross):
    # The same map encoder processes both unaltered and recombined paths.
    net=model.field
    meta=f['meta']
    ref=net.layout(meta[None])
    z=normalize(observed,meta)
    key=net.candidates(z[:,None],ref)
    aligned=[u[i:i+1] for u in f['pred']]
    u,v=net.match(aligned,key)
    form=u[0,0]+v[0,0]
    local=dict(z=z,meta=meta)
    def shape_dist(estimate):
        return physical_dist(local,estimate[None])
    pop=shape_dist(cross)
    cost=shape_dist(expected)
    x=preference(cost)[0]
    detail=preference(pop)[0]
    movement=(cost['lifts']+cost['clock']*.60+cost['path']*.67+cost['turn']*.38-
              .65*cost['count']-.45*cost['ends'])[0]
    obs=events(pool.char,paths)
    bank=pool.descriptors[-1]
    count=pool.anchors[1].size(1)
    def gap(part):
        t=bank[:,part]
        q=obs[:,part]
        if not q.size(1):return q.new_zeros(len(obs))
        # Expected disagreement with actual pen contacts in the support
        # distribution, including ambiguous cases at overlaps.
        return -(torch.cdist(q,t,p=1)@wt)/q.size(1)
    joint=gap(slice(count,2*count-1))
    region=gap(slice(0,count))
    extra=gap(slice(2*count-1,None))
    contour=1.45*joint+1.85*region+.75*extra
    return dict(form=form,x=x,detail=detail,movement=movement,contour=contour,
                joint=joint,region=region)
