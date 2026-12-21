# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-character reuse of isolated movements. No recorded stroke is split."""
import numpy as np
from handwriting.pen import pen_model as pm
from . import geometry as geo,parts
from .universal_photo_parts import box,split,prefix,roles,same_slot
from .universal_envelope import strokes_in_photo


def arc(p):
    return float(geo.length(np.diff(p,axis=0)).sum())


def profile(group):
    mid,span=box(np.vstack(group))
    rows=[]
    for p in group:
        d=np.r_[0.,geo.length(np.diff(p,axis=0)).cumsum()]
        grid=np.linspace(0,d[-1],12)
        rows.append(np.column_stack([np.interp(grid,d,u) for u in p.T]))
    return (np.vstack(rows)-mid)/span.clip(5.)


def representative(candidates):
    v=np.stack([profile(s) for s in candidates.values()])
    center=np.median(v,axis=0)
    delta=geo.length(v-center)
    sizes=np.array([np.ptp(np.vstack(s),axis=0) for s in candidates.values()])
    typical=np.median(sizes,axis=0)
    score=delta.mean(1)+np.abs(np.log((sizes+3)/(typical+3))).mean(1)
    return list(candidates)[int(score.argmin())],typical


def dotted_prefix(c,lines,refs,details):
    # Keep the actual distance between the dot and the next down event.
    rule=prefix(c)
    if not rule or rule[0]!=2 or split(c,lines)!=2:return lines
    if arc(pm.shape(c)[0])>19 or arc(lines[0])>25:return lines
    candidates={}
    for i,k in same_slot(c,refs):
        if i:continue
        a=refs[k].lines
        if a is None or split(k,a)!=2 or arc(a[0])>25:continue
        if a[0][:,1].max()>=a[1][0,1] or np.ptp(a[1][:,1])<8:continue
        candidates[k]=a[:2]
    if len(candidates)<4:return lines
    k,span=representative(candidates)
    sample=candidates[k]
    mid,size=box(np.vstack(sample))
    goal,_=box(np.vstack(lines[:2]))
    if size.min()<3:return lines
    out=[(p-mid)*np.clip(span/size,.75,1.3)+goal for p in sample]
    details['dotted_prefix']=dict(sources=list(candidates),shape=k,
                  pen_gap=float(out[1][0,1]-out[0][-1,1]),lengths=[arc(p) for p in out])
    return geo.center(out+lines[2:],74.)


def lower_contact(k,lines):
    if len(lines)<2:return
    op,names,g=roles(k)
    if op!='⿱' or len(names)!=2 or (g==1).sum()!=2 or not (g[-2:]==1).all():return
    # Require both arms of a folded group and a separate, preceding bar.
    q=pm.shape(k)
    base=q[-3]
    if np.ptp(base[:,0])<2*np.ptp(base[:,1]) or np.ptp(base[:,0])<24:return
    h,n=box(q[-2:].reshape(-1,2))
    p=lines[-1]
    pos,size=box(p)
    if size.min()<9 or (size/n.clip(5)).max()>1.85 or np.linalg.norm(pos-h)>18:return
    if p[:,1].min()<base[:,1].mean()-10 or lines[-2][:,1].mean()>h[1]:return
    j=int(p[:,0].argmin())
    if j<1 or j+1==len(p) or p[j,1]-p[0,1]<7 or p[-1,0]-p[j,0]<10:return
    if np.ptp(lines[-2][:,0])<.45*np.ptp(base[:,0]):return
    return p


def folded_end(c,lines,refs,details):
    p=lower_contact(c,lines)
    if p is None:return lines
    samples={}
    for i,k in same_slot(c,refs):
        if i!=1 or refs[k].lines is None:continue
        s=lower_contact(k,refs[k].lines)
        if s is not None:samples[k]=[s]
    if len(samples)<2:return lines
    k,typical=representative(samples)
    s=samples[k][0]
    anchor,orig=box(p)
    center,size=box(s)
    # Use the lower group's own height. Position its first event at the
    # same distance from the preceding bar as in the destination.
    scale=np.clip(typical/size,.72,1.35)
    q=(s-center)*scale+anchor
    q[:,1]+=np.clip(p[0,1]-q[0,1],-6.,6.)
    details['folded_end']=dict(sources=list(samples),shape=k,original=orig.tolist(),span=np.ptp(q,axis=0).tolist())
    return geo.center(lines[:-1]+[q],74.)


def inner(c):
    structure,labels=parts.description(c)
    if not structure.startswith('⿸'):return
    leaves=[(k,n) for k,s,n in parts.parts(c) if s=='i' and 2<=n<=4]
    if not leaves:return
    name,n=leaves[0]
    if len(labels)<=n or any(a!=[1] for a in labels[-n:]):return
    q=pm.shape(c)
    if len(q)!=len(labels):return
    middle,size=box(q[-n:].reshape(-1,2))
    if middle[1]<10 or size.min()<12:return
    return name,n,middle,size


def inside(k,lines,photo=False):
    spec=inner(k)
    if not spec:return
    _,n,mid,size=spec
    def accepts(p):
        center,span=box(p)
        return (np.max(span/(size+5))<1.6 and center[1]>mid[1]-.58*size[1]
            and center[0]>mid[0]-.67*size[0] and p[:,1].min()>mid[1]-1.2*size[1])
    if photo:
        pieces=[p for p in lines if accepts(p)]
    else:
        pieces=[]
        for p in lines[::-1]:
            if not accepts(p):break
            pieces.insert(0,p)
    if len(pieces)<2 or len(pieces)>n or len(pieces)==len(lines):return
    center,span=box(np.vstack(pieces))
    if (span/size).min()<.45 or (span/size).max()>1.9:return
    if photo:
        # Order each complete isolated path by public endpoint proximity.
        q=pm.shape(k)[-n:]
        def order(p):
            return min((float(geo.length(q[j,0]-v[0])+geo.length(q[j,-1]-v[-1])),j,flip)
                       for j in range(n) for flip,v in enumerate((p,p[::-1])))
        pieces=[p[::-1] if order(p)[2] else p for p in sorted(pieces,key=lambda a:order(a)[1])]
    return pieces


def open_inner(c,lines,refs,details):
    original=inside(c,lines)
    if not original:return lines
    name,n,middle,size=inner(c)
    sources={}
    for k,e in refs.items():
        rule=inner(k)
        if not rule or rule[0]!=name:continue
        p=inside(k,e.lines if e.lines is not None else strokes_in_photo(e),e.lines is None)
        if p:sources[k]=p
    if len(sources)<2:return lines
    # Select an observed outline whose proportion matches the other
    # examples. The same outline may have a different contact count.
    scales=np.array([np.ptp(np.vstack(v),axis=0)/inner(k)[3] for k,v in sources.items()])
    goal=size*np.median(scales,axis=0)
    k=min(sources,key=lambda a:np.linalg.norm(np.log((np.ptp(np.vstack(sources[a]),axis=0)+2)/(goal+2))))
    center,span=box(np.vstack(sources[k]))
    body=list(lines[:-len(original)])
    target=middle.copy()
    # Do not leave a covering bar stranded at the height implied by a
    # distorted donor. Recover its relation to the inset from the medians.
    bar=body[-1]
    standard=pm.shape(c)[-n-1]
    if np.ptp(standard[:,0])>2*np.ptp(standard[:,1]) and np.ptp(bar[:,0])>1.5*np.ptp(bar[:,1]):
        old=bar[:,1].mean()
        body[-1]=bar+[0.,standard[:,1].mean()-old]
    # Keep the interior clear of the side and underneath the covering bar.
    left=[j for j,p in enumerate(body) if p[:,0].mean()<0 and np.ptp(p[:,1])>25]
    if left:
        j=max(left,key=lambda i:np.ptp(body[i][:,1]))
        p=body[j]
        # Estimate the side's lower end from isolated peer envelopes.
        limits=[]
        for label in sources:
            e=refs[label]
            paths=e.lines if e.lines is not None else strokes_in_photo(e)
            pts=np.vstack(paths)
            side=pts[pts[:,0]<inner(label)[2][0]-.55*inner(label)[3][0]]
            if len(side):limits.append(np.percentile(side[:,1],96))
        if limits and p[-1,1]>0 and p[:,1].max()-p[-1,1]<.3*np.ptp(p[:,1]):
            diff=np.median(limits)-p[:,1].max()
            if diff>3:
                t=((p[:,1]-p[:,1].min())/np.ptp(p[:,1])).clip(0,1)
                body[j]=p+np.column_stack([-.5*diff*t**2,diff*t**2])
    out=[(p-center)*np.clip(goal/span,.72,1.35)+target for p in sources[k]]
    details['inner_component']=dict(sources=list(sources),shape=k,contacts=len(out),target=goal.tolist())
    return geo.center(body+out,74.)


def top_groups(c):
    return {name for name,s,n in parts.parts(c) if s in ('t','rt') and n==2}


def short_marks(c,lines,refs,details):
    # A pair of opposing, short strokes above another part. Do not cut a
    # longer contact that also writes the body of the character.
    names=top_groups(c)
    if not names:return lines
    q=pm.shape(c)
    pairs=[(i,s,t) for i,(s,t) in enumerate(zip(q,q[1:])) if
          max(s[:,1].max(),t[:,1].max())<-14 and s[-1,0]>s[0,0] and t[-1,0]<t[0,0]
          and s[0,0]<t[0,0] and max(arc(s),arc(t))<22]
    if len(pairs)!=1:return lines
    _,s,t=pairs[0]
    pairs2=[(j,a,b) for j,(a,b) in enumerate(zip(lines,lines[1:])) if
          max(a[:,1].max(),b[:,1].max())<-4 and a[0,0]<b[0,0] and a[-1,0]>=a[0,0]
          and b[-1,0]<b[0,0] and max(arc(a),arc(b))<44 and
          max(geo.length(a[0]-s[0]),geo.length(b[0]-t[0]))<17]
    if len(pairs2)!=1:return lines
    idx,a,b=pairs2[0]
    samples={}
    for k,e in refs.items():
        if not names.intersection(top_groups(k)):continue
        group=e.lines if e.lines is not None else strokes_in_photo(e)
        top=[p for p in group if p[:,1].min()<-24 and p[:,1].max()<-10 and 2<=arc(p)<30]
        if len(top)!=2:continue
        l,r=sorted(top,key=lambda u:u[:,0].mean())
        if r[:,0].mean()-l[:,0].mean()<6:continue
        samples[k]=[arc(l),arc(r)]
    if len(samples)<3:
        # Pen input often joins the pair into a single contact. Estimate
        # free dot lengths from other short, top-aligned down events.
        slots=[{},{}]
        for k,e in refs.items():
            if e.lines is None:continue
            for p in e.lines:
                v=p[-1]-p[0]
                if p[0,1]>-22 or p[:,1].max()>-6 or v[1]<3 or arc(p)>30:continue
                j=int(v[0]<0 and abs(v[0])>.45*v[1])
                ideal=[u for u in pm.shape(k) if u[0,1]<-20 and
                      (u[-1,0]<u[0,0])==bool(j) and 3<arc(u)<22 and u[-1,1]>u[0,1]]
                if not ideal or min(geo.length(u[0]-p[0]) for u in ideal)>12:continue
                slots[j][k]=arc(p)
        if min(map(len,slots))<4:return lines
        goal=[np.median(list(v.values())) for v in slots]
        upper=[np.percentile(list(v.values()),75) for v in slots]
        sources=sorted(set(slots[0])|set(slots[1]))
    else:
        goal=np.median(list(samples.values()),axis=0)
        upper=np.percentile(list(samples.values()),75,axis=0)
        sources=list(samples)
    change=[]
    out=list(lines)
    for j,p in enumerate([a,b]):
        if arc(p)<upper[j]:continue
        out[idx+j]=(p-p[0])*(goal[j]/arc(p))+p[0]
        change.append(j)
    if not change:return lines
    details['short_marks']=dict(sources=sources,original=[arc(a),arc(b)],typical=np.asarray(goal).tolist())
    return geo.center(out,74.)


def transfer(c,lines,refs,online,details):
    if c in refs:raise ValueError('Query in reference set')
    if online:
        lines=dotted_prefix(c,lines,refs,details)
        lines=folded_end(c,lines,refs,details)
    lines=open_inner(c,lines,refs,details)
    return short_marks(c,lines,refs,details)
