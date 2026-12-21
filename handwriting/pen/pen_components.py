# SPDX-License-Identifier: AGPL-3.0-only
"""Recover recurrent components from separate regions of real training ink."""
from collections import defaultdict

import cv2
import numpy as np
import torch

from handwriting.pen import pen_structure as geom
from handwriting.pen import pen_trace


def slots(c):
    op, names, groups = geom.components(c)
    if op not in ('⿰','⿱'):
        return
    for j,name in enumerate(names):
        subset = groups==j
        if name!='？' and 2 <= subset.sum() <= 8 and (~subset).any():
            yield op+str(j)+name,subset


def _segment(tile, guide, group):
    # Label entire connected marks. Refuse a crop if either side of the
    # component boundary has substantial support in the same ink region.
    def distance(paths):
        mask = np.ones((96,96),np.uint8)
        cv2.polylines(mask,list(np.rint(paths+47.5).astype(np.int32)),False,0,1)
        return cv2.distanceTransform(mask,cv2.DIST_L2,5)
    own,other = distance(guide[group]),distance(guide[~group])
    _,labels,stats,_ = cv2.connectedComponentsWithStats(np.uint8(tile>83))
    keep = []
    for idx,area in enumerate(stats[1:,4],1):
        if area < 7:
            continue
        part = labels==idx
        prob = np.mean(own[part]<other[part])
        if .18 < prob < .82:
            return
        if prob >= .82:
            keep.append(idx)
    if not keep:
        return
    ink = np.uint8(np.isin(labels,keep))
    return tile*cv2.dilate(ink,np.ones((3,3),np.uint8))


def _box(p):
    q = p.reshape(-1,2)
    lo = q.min(0)
    size = q.max(0)-lo
    return lo+size/2, np.maximum(size,2.)


def _normalize(q):
    center,size = _box(q)
    return (q-center)/np.maximum(size,8.)


def _descriptor(q):
    plane = np.zeros((40,40),np.uint8)
    for line in q:
        cv2.polylines(plane,[np.rint(line*30+19.5).astype('int32')],False,255,2)
    return cv2.GaussianBlur(plane.astype('float32')/255.,(9,9),1.8).ravel()


def _directions(p, points):
    """Verify that each sizeable leg of a turn has a local counterpart.

    Fitted traces can run in either direction. A point near a crossing is
    insufficient to verify a missing parallel bar or a folded stroke.
    """
    starts = np.flatnonzero(points[1:,3]==0)
    if not len(starts):
        return False
    a,b = points[starts,:2],points[starts+1,:2]
    vector = (b-a)/np.maximum(.01,np.linalg.norm(b-a,axis=1,keepdims=True))
    mid = (a+b)*.5
    for line in p:
        knots = cv2.approxPolyDP(np.float32(line),2.4,False).reshape(-1,2)
        for u,v in zip(knots,knots[1:]):
            length = np.linalg.norm(v-u)
            if length<6:
                continue
            tangent = (v-u)/length
            near = mid-(u+v)*.5
            along = np.abs(near@tangent)
            across = np.abs(near@np.array([-tangent[1],tangent[0]]))
            if not np.any((np.abs(vector@tangent)>.71)&(along<length*.5+1)&(across<5)):
                return False
    return True


def bank(labels, tiles, guides, predicted):
    # Learn a consensus trajectory and offset within each left/right/top/bottom
    # slot. A poor cut or a single unconfirmed example is never reused.
    library = defaultdict(list)
    for c,tile,(guide,_,_),p in zip(labels,tiles,guides,predicted):
        for key,mask in slots(c):
            part = _segment(tile,guide,mask)
            if part is None:
                continue
            trace = pen_trace.fit(part)
            if trace is None:
                continue
            pts = trace.numpy()
            coord = pts[:,:2]-47.5
            mid,size = _box(coord)
            anchor,extent = _box(p[mask])
            stretch = size/extent
            if np.any(abs(mid-anchor)>10) or np.any(stretch<.47) or np.any(stretch>1.75):
                continue
            radius = np.median(pts[:,2])
            if not .6 < radius < 2.65:
                continue
            q = _normalize(coord)
            lines = np.split(q,np.flatnonzero(pts[1:,3])+1)
            feat = _descriptor(lines)
            prior = _descriptor(_normalize(p[mask]))
            coverage = (feat@prior)*2/(feat@feat+prior@prior+1e-6)
            if coverage < .40:
                continue
            # Reject a component which lost a major stroke in the segmentation.
            predicted_length = np.linalg.norm(np.diff(p[mask],axis=1),axis=2).sum()
            length = np.linalg.norm(np.diff(coord,axis=0),axis=1)[pts[1:,3]==0].sum()
            if length < predicted_length*.62 or length > predicted_length*1.62:
                continue
            # Even a strong match can hide a missing dot. Each guide stroke
            # must have ink support, including short ones at the edge.
            distances = cv2.distanceTransform(np.uint8(part<80),cv2.DIST_L2,5)
            x,y = np.rint(guide[mask]+47.5).astype(np.int32).clip(0,95).transpose(2,0,1)
            if (distances[y,x]<3.2).mean(1).min()<.5:
                continue
            rel = np.column_stack([q,pts[:,2]/radius,pts[:,3]]).astype(np.float32)
            library[key].append((feat,mid-anchor,stretch,coverage,rel))
    verified = {}
    for key, candidates in library.items():
        if len(candidates)<2:
            continue
        vec,offset,stretch,score,records = zip(*candidates)
        v = np.stack(vec)
        d = (v*v).sum(1)
        agreement = 2*(v@v.T)/(d[:,None]+d[None,:]+1.e-6)
        consensus = (agreement.sum(1)-1)/(len(d)-1)
        rank = .55*consensus+.45*np.array(score)
        best = rank.argmax()
        if rank[best] < .63 or consensus[best] < .48:
            continue
        verified[key] = dict(points=torch.from_numpy(records[best]), count=len(candidates),
                             offset=np.median(offset,0).clip(-4,4).tolist(),
                             scale=np.median(stretch,0).clip(.8,1.16).tolist(),
                             quality=float(rank[best]))
    return verified


def place(c, coords, radii, library):
    """Return a component trace only if the projected slot remains clear."""
    keep = np.ones(len(coords),bool)
    records = []
    for key,mask in slots(c):
        if key not in library:
            continue
        info = library[key]
        record = info['points'].clone()
        v = record.numpy()
        mid,size = _box(coords[mask])
        center = mid+np.array(info['offset'])*.56
        v[:,:2] = v[:,:2]*(size*np.array(info['scale']))+center
        if np.abs(v[:,:2]).max()>43:
            continue
        # Check support again at the target aspect ratio. Neither the
        # reference ink nor the projected strokes should lose a whole limb.
        own = np.linalg.norm(coords[mask,:,None,:]-v[None,None,:,:2],axis=-1).min(-1)
        if (own<6.).mean(1).min()<.42:
            continue
        if not _directions(coords[mask],v):
            continue
        # Do not insert a component across an unrelated stroke or vice versa.
        distance = np.linalg.norm(v[:,None,:2]-coords[~mask].reshape(1,-1,2),axis=2)
        if distance.min()<1.4 or (distance.min(1)<3.).mean()>.09:
            continue
        if any(np.linalg.norm(other.numpy()[None,:,:2]-47.5-v[:,None,:2],axis=2).min()<2.5
               for other in records):
            continue
        v[:,:2] += 47.5
        v[:,2] = np.clip(v[:,2]*np.median(radii[mask]),.54,2.5)
        records.append(record)
        keep[mask] = False
    return keep,records
