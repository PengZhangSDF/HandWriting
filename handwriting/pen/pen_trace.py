# SPDX-License-Identifier: AGPL-3.0-only
"""Fit pressure paths to the connected ink of reviewed samples.

The graph is undirected: a photograph gives no reliable time order. Junctions
share their coordinates, including under the stochastic displacement field.
"""
import cv2
import numpy as np
import torch
from handwriting.render import neural


def skeleton(mask):
    mask = mask.copy()
    for _ in range(32):
        count = 0
        for table in neural._THIN:
            code = cv2.filter2D(mask, -1, neural._NEIGHBORS)
            remove = cv2.LUT(code, table) & mask
            count += cv2.countNonZero(remove)
            mask -= remove
        if not count:
            break
    return mask


def chains(mask):
    # Trace every edge, including loops with no degree-one vertex. Omit the
    # diagonal shortcut across an existing right-angle connection.
    w = mask.shape[1]
    nodes = set(np.flatnonzero(mask).tolist())
    graph = {}
    for p in sorted(nodes):
        graph[p] = [p+d for d in (-w, -1, 1, w) if p+d in nodes]
        for i in (-1, 1):
            for j in (-w, w):
                if p+i+j in nodes and p+i not in nodes and p+j not in nodes:
                    graph[p].append(p+i+j)
    starts = [p for p in graph if len(graph[p]) != 2]
    for start in starts+list(graph):
        while graph[start]:
            line = [start]
            p = start
            while graph[p]:
                nxt = graph[p].pop()
                graph[nxt].remove(p)
                line.append(nxt)
                p = nxt
                if len(graph[p]) != 1 or p == start:
                    break
            yield np.column_stack((np.asarray(line)%w, np.asarray(line)//w)).astype('float32')


def fit(ref, width=1.):
    # Subpixel center lines. Preserve isolated dots, even when thinning
    # collapses their entire component to one point.
    a = cv2.resize(ref, (192,192), interpolation=cv2.INTER_CUBIC)
    _,cc,stats,centers = cv2.connectedComponentsWithStats((a>97).astype('uint8'))
    keep = stats[:,4] >= 16
    keep[0] = False
    mask = keep[cc].astype('uint8')
    mask[[0,-1],:] = 0
    mask[:,[0,-1]] = 0
    radius = cv2.distanceTransform(mask,cv2.DIST_L2,5)
    thin = skeleton(mask)
    segments = []
    used = set()
    for line in chains(thin):
        x,y = line[0].astype('int32')
        used.add(int(cc[y,x]))
        # Smooth raster stair-steps, retaining junctions, strong corners and
        # the very ends of long strokes. Insert knots on long straight runs.
        if len(line)>3:
            line[1:-1] = .25*line[:-2]+.5*line[1:-1]+.25*line[2:]
        ids = cv2.approxPolyDP(line,1.18,False).reshape(-1,2)
        if np.array_equal(line[0],line[-1]) and len(ids)>1:
            ids = np.vstack((ids,ids[0]))
        if len(ids)<2:
            ids = line[[0,-1]]
        pts = [ids[0]]
        for u,v in zip(ids,ids[1:]):
            count = max(1,int(np.ceil(np.linalg.norm(v-u)/8)))
            pts.extend(u+(v-u)*t/count for t in range(1,count+1))
        p = np.float32(pts)
        x,y = p.round().astype('int32').T
        # Local radius varies with pressure. Smooth through the junction
        # where the distance transform can otherwise overestimate width.
        r = np.maximum(.9,radius[y,x]-.26)
        if len(r)>2:
            r[1:-1] = .25*r[:-2]+.5*r[1:-1]+.25*r[2:]
        segments.append(np.column_stack((p*.5-.25, r*.5*width)))
    for j in np.flatnonzero(keep):
        if j not in used:
            x,y = centers[j]*.5-.25
            r = np.sqrt(stats[j,4]/np.pi)*.5*width
            segments.append(np.float32([[x,y,r],[x,y,r]]))
    if not segments:
        return None
    data = np.vstack(segments)
    ends = np.cumsum([len(a) for a in segments])
    starts = np.zeros(len(data),np.float32)
    starts[np.r_[0,ends[:-1]]] = 1
    return torch.from_numpy(np.column_stack((data,starts)).astype('float32'))


def render(record, rng=None):
    v = record.numpy()
    p = v[:,:2]
    pressure = 1.
    if rng is not None:
        # One smooth field per character, never independent stroke noise.
        # Common coordinates at intersections move together.
        x,y = (p-48).T/39
        basis = np.column_stack((x,y,x*y,x*x-.32,y*y-.32))
        p = p+np.clip(basis@rng.normal(0,.62,(5,2)),-2.2,2.2)
        pressure = rng.uniform(.96,1.04)
    # Corner cutting on the same path only. Endpoints remain anchored.
    a = np.flatnonzero(v[1:,3]==0)
    b = a+1
    q = np.column_stack((p,v[:,2]))
    u,w = q[a],q[b]
    near = u*.73+w*.27
    far = u*.27+w*.73
    left = np.where(v[a,3:4]>0,u,(near+np.roll(far,1,axis=0))*.5)
    right = np.where(np.r_[v[1:,3],1][b,None]>0,w,(far+np.roll(near,-1,axis=0))*.5)
    seg = np.stack((left,near,far,right),axis=1)
    points = np.rint((seg[:,:,:2]+.375)*4).astype('int32')
    widths = np.clip(np.rint(seg[:,:,2].mean(1)*8*pressure-1),2,45).astype('int32')
    image = np.zeros((384,384),np.uint8)
    for k in np.unique(widths):
        cv2.polylines(image,list(points[widths==k]),False,244,int(k),cv2.LINE_AA)
    return cv2.resize(cv2.GaussianBlur(image,(5,5),1.1),(96,96),interpolation=cv2.INTER_AREA)
