# SPDX-License-Identifier: AGPL-3.0-only
"""Infer ordered strokes inside a strongly separated photo component.

Only draw edges with evidence of ink on a thinned pixel graph. Pair
opposing branches locally. Position is inferred separately from shape.
"""
import numpy as np
from handwriting.pen import pen_model as pm
from . import geometry as geo
from .universal_photo_parts import prefix,split,isolate,box,skeleton,match,signature,roles,same_slot
from .universal_analogy_reader import boundary


def edges(points):
    vertices=set(map(tuple,np.rint(points+47.5).astype(int).tolist()))
    graph={v:[] for v in vertices}
    for x,y in vertices:
        for dx,dy in [(1,0),(0,1),(1,1),(-1,1)]:
            u=(x+dx,y+dy)
            if u not in vertices:continue
            if dx and dy and ((x+dx,y) in vertices or (x,y+dy) in vertices):continue
            graph[x,y].append(u)
            graph[u].append((x,y))
    for v in graph:graph[v].sort()
    consumed=set()
    trails=[]
    for v in sorted(graph,key=lambda r:(len(graph[r])==2,r[1],r[0])):
        for nxt in graph[v]:
            if (v,nxt) in consumed:continue
            trail=[v]
            while True:
                last=trail[-1]
                consumed.update([(last,nxt),(nxt,last)])
                trail.append(nxt)
                if len(graph[nxt])!=2 or nxt==v:break
                nxt=next(a for a in graph[nxt] if a!=last)
            trails.append(trail)
    # At a true intersection pair the two most collinear branches.
    while True:
        ends={}
        for j,p in enumerate(trails):
            if p[0]==p[-1]:continue
            for reverse in (False,True):
                branch=p[::-1] if reverse else p
                vec=geo.unit(np.float32(branch[min(6,len(branch)-1)])-branch[0])
                ends.setdefault(branch[0],[]).append((j,reverse,vec))
        pairs=[]
        for branches in ends.values():
            for k,(a,r,u) in enumerate(branches):
                for b,t,v in branches[k+1:]:
                    if a!=b and u@v<-.30:
                        pairs.append((float(u@v),a,b,r,t))
        if not pairs:break
        _,a,b,r,t=min(pairs)
        left=trails[a] if r else trails[a][::-1]
        right=trails[b][::-1] if t else trails[b]
        trails[a]=left+right[1:]
        del trails[b]
    out=[]
    for p in trails:
        if len(p)<4:continue
        line=geo.smooth_line(np.float32(p)-47.5,.97,1.6)
        # OpenCV can return the initial point just once for a closed loop.
        # Restore its last edge only when it existed in the source graph.
        if p[0]==p[-1] and not np.array_equal(line[0],line[-1]):
            line=np.vstack([line,line[0]])
        out.append(line)
    return out


def ordered(c,lines):
    n,_,_=prefix(c)
    q=pm.shape(c)[:n]
    origin,size=box(q.reshape(-1,2))
    mid,span=box(np.vstack(lines))
    q=(q-origin)/size.clip(4)*span+mid
    def assign(p):
        costs=[]
        for flip in [False,True]:
            line=p[::-1] if flip else p
            for j,s in enumerate(q):
                loss=geo.length(s[0]-line[0])+geo.length(s[-1]-line[-1])
                costs.append((loss,j,flip))
        _,j,flip=min(costs)
        line=p[::-1] if flip else p
        return (j,float(line[0,1])),line
    return [p for k,p in sorted(map(assign,lines),key=lambda item:item[0])]


def reversed_slot(c,refs):
    # Mirror only the component search zone. Keep the actual strokes in
    # writing direction, and require physical whitespace on both inputs.
    name=roles(c)[1][0]
    if not name or name in ('？','?'):return
    n,mid,span=prefix(c)
    for k,e in refs.items():
        op,names,g=roles(k)
        if op!='⿰' or len(names)!=2 or names[1]!=name or int((g==1).sum())!=n:continue
        if not np.any(g==0) or np.any(np.diff(g)<0):continue
        q=pm.shape(k)
        anchor=(q[g==0,:,0].max()+q[g==1,:,0].min())/2
        bound=boundary(e,0,anchor)
        if not bound or bound[1]<4:continue
        xy=np.column_stack(np.nonzero(skeleton(e)))[:,::-1].astype('f')-47.5
        pts=xy[xy[:,0]>bound[0]]
        if len(pts)<12:continue
        pos,extent=box(pts)
        if (extent/span.clip(3)).min()<.5 or (extent/span.clip(3)).max()>1.75:continue
        yield k,(pts,pos,extent,1,bound[1])


def graph_prefix(c,lines,refs,details):
    cut=split(c,lines)
    if not cut:return
    n,mid,size=prefix(c)
    sources={k:a for i,k in same_slot(c,refs) if i==0 and (a:=isolate(refs[k]))}
    other=False
    if not sources:
        sources=dict(reversed_slot(c,refs))
        other=True
    if not sources:return
    if len(sources)<3:
        # Most of an isolated component must be visible to trust a lone example.
        sources={k:a for k,a in sources.items() if a[4]>=5 and len(a[0])>=30 and a[2][1]>=.67*size[1]}
    if not sources:return
    geom=np.stack([np.r_[v[1],v[2],v[3],v[4]] for v in sources.values()])
    goal=np.median(geom,axis=0)
    candidates=[]
    basis={k:signature(v[0]) for k,v in sources.items()}
    for k,(pts,pos,span,pieces,gap) in sources.items():
        strokes=edges(pts)
        if not strokes or len(strokes)>n+1 or len(strokes)<pieces:continue
        if (np.ptp(np.vstack(strokes),axis=0)<.84*span).any():continue
        err=np.median([match(basis[k],s) for s in basis.values()])
        err+=np.abs(np.log(span/goal[2:4])).sum()+abs(pieces-goal[4])
        candidates.append((err,k,strokes))
    if not candidates:return
    _,k,strokes=min(candidates,key=lambda a:a[0])
    p,sz=box(np.vstack(strokes))
    target=goal[:2].copy()
    if other:
        target=mid.copy()
        # The original donor was on the opposite side. Preserve its
        # proportions subject to the available width of the destination.
        goal[2:4]=np.minimum(goal[2:4],size*1.15)
    placed=ordered(c,[(a-p)*(goal[2:4]/sz.clip(3))+target for a in strokes])
    tail=lines[cut:]
    left,right=[np.vstack([geo.station(p,.7)[0] for p in group]) for group in [placed,tail]]
    gap=float(np.clip(goal[5],3.,9.))
    dx=left[:,None,0]-right[:,0]
    dy=np.abs(left[:,None,1]-right[:,1])
    move=float((dx+np.sqrt((gap**2-dy**2).clip(0)))[dy<gap].max(initial=0.))
    if move>goal[2]:return
    out=geo.center([p-[move,0.] for p in placed]+tail,74.)
    details['traced_component']=dict(sources=list(sources),shape=k,other_slot=other,old_contacts=cut,
        contacts=len(placed),span=goal[2:4].tolist(),offset=move)
    return out


def dynamic_span(c,lines,refs,details):
    """Resize a distinct radical only for consistent segmentation evidence."""
    cut=split(c,lines)
    if not cut:return lines
    samples={}
    for i,k in same_slot(c,refs):
        if i:continue
        e=refs[k]
        if e.lines is None:continue
        j=split(k,e.lines)
        if j!=cut:continue
        p=np.vstack(e.lines[:j])
        span=np.ptp(p,axis=0)
        if span.min()<4:continue
        samples[k]=span
    if len(samples)<4:return lines
    middle,span=box(np.vstack(lines[:cut]))
    low,typical,high=np.percentile(list(samples.values()),[25,50,75],axis=0)
    # Keep normal within-hand variation. Width alone is ambiguous for a
    # flying end while the height of the whole radical is more stable.
    if low[1]<=span[1]<=high[1] or span.min()<3:return lines
    ratio=np.clip(typical/span,.62,1.5)
    out=[(p-middle)*ratio+middle for p in lines[:cut]]+lines[cut:]
    details['prefix_extent']=dict(sources=list(samples),contacts=cut,original=span.tolist(),
                                  observed=typical.tolist(),scale=ratio.tolist())
    return geo.center(out,74.)


def terminal_preference(refs):
    from .universal_analogy_reader import photo_tails
    values={}
    for k,e in refs.items():
        if e.lines is not None:continue
        q=pm.shape(k)
        for s in q:
            if s[-1,1]<12 or abs(s[-1,0])<10:continue
            side=np.sign(s[-1,0])
            v=s[-1]-s[-len(s)//2]
            if v[0]*side<9 or v[1]<12:continue
            axis=geo.unit(v)
            for p in photo_tails(e):
                distance=geo.length(p[-1]-s[-1])
                if distance>18:continue
                if geo.unit(p[-7]-p[0])@axis<.72:continue
                rise=float(p[:,1].max()-p[-1,1])
                if k not in values or distance<values[k][0]:
                    values[k]=(distance,side,rise)
    return {side:np.asarray([r for d,x,r in values.values() if side==x]) for side in [-1,1]}


def diagonal_end(c,lines,preferences,details):
    q=pm.shape(c)
    out=list(lines)
    for i,p in enumerate(lines):
        if len(p)<4:continue
        j=int(p[:,1].argmax())
        if j<1 or j==len(p)-1:continue
        side=np.sign(p[j,0])
        if p[j,1]<14 or abs(p[j,0])<10:continue
        rise=p[j,1]-p[-1,1]
        if rise<2.5:continue
        a=np.r_[0,np.cumsum(geo.length(np.diff(p,axis=0)))]
        if a[j]<23 or a[-1]-a[j]>.45*a[j]:continue
        k=max(0,int(np.searchsorted(a,a[j]-23))-1)
        v=p[j]-p[k]
        if v[0]*side<8 or v[1]<13 or geo.length(v)<.77*(a[j]-a[k]):continue
        # Preserve a canonical hook. The stroke can be internal in writing
        # order, as long as the actual contact ends here.
        target=min(q,key=lambda s:geo.length(s[-1]-p[j]))
        if geo.length(target[-1]-p[j])>16:continue
        suffix=target[-1]-target[len(target)//2]
        if geo.unit(suffix)@geo.unit(v)<.78 or target[:,1].max()-target[-1,1]>2:continue
        evidence=preferences[side]
        if len(evidence)<6 or np.quantile(evidence,.75)>=rise*.5:continue
        out[i]=p[:j+1]
        details.setdefault('diagonal_end',[]).append(dict(index=i,observations=len(evidence),
                rise=float(rise),reference_p75=float(np.quantile(evidence,.75))))
    return geo.center(out,74.) if 'diagonal_end' in details else lines
