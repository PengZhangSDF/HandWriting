# SPDX-License-Identifier: AGPL-3.0-only
"""Render detached, variable-radius pen strokes without raster warping."""
import cv2
import numpy as np
import torch
from handwriting.pen import pen_structure as geom
from handwriting.pen import pen_model as pm
from handwriting.pen import pen_components
from handwriting.pen import pen_trace
from handwriting.pen import pen_pressure

K = geom.K


def restore(state,dev):
    models = []
    for weights in state['weights']:
        m = geom.PartsNet()
        m.load_state_dict(weights)
        models.append(m.eval().to(dev))
    return tuple(models)


@torch.inference_mode()
def paths(models, chars):
    dev = next(models[0].parameters()).device
    out = []
    for start in range(0,len(chars),64):
        group = chars[start:start+64]
        x = geom.batch(group,dev)
        pred = [m(x) for m in models]
        positions, widths = [torch.stack(z).mean(0).cpu().numpy() for z in list(zip(*pred))[:2]]
        for i,c in enumerate(group):
            n = len(geom.describe(c)[0])
            out.append((positions[i,:n].copy(),widths[i,:n].copy()))
    return out


def hybrid(models, base, chars):
    local = paths(models,chars)
    # The stroke-context regressor knows the writer's typical short forms.
    # The component model contributes new endpoints and all pressure profiles.
    return [(p,w,legacy[0]) for (p,w),legacy in zip(local,base)]


def estimate(models, engine, labels, refs):
    from handwriting.pen import pen_transfer
    targets = pen_transfer.describe(refs)
    width = np.array([a.sum()/255./max(1,pen_trace.skeleton(np.uint8(a>90)).sum()) for a in refs])
    base = pm.predict(engine[0],None,labels,return_paths=True,unmodified=True)
    items = hybrid(models,base,labels)
    aspects, pressures = [], []
    for p,w,b in items:
        sx,sy = np.ptp(.7*b+.3*p,axis=(0,1))
        aspects.append((sx+3)/(sy+3))
        pressures.append(float(w.mean()))
    ratio = np.median((targets[:,2]/targets[:,3])/aspects)
    variation = np.std(np.clip(width,1.35,5.4))
    style = dict(aspect=float(np.clip(ratio,.92,1.12)), width=float(np.clip(np.median(width),2.1,4.1)),
                 spread=float(np.clip(variation,.28,.95)), pressure=float(np.median(pressures)),
                 connected=float(targets[:,0].mean()),mass=float(np.median(targets[:,5])))
    guides = pm.predict(*engine,labels,return_paths=True,unmodified=True)
    style['tips'] = pen_pressure.fit(labels,refs,guides)
    style['profiles'] = pen_pressure.profiles(labels,refs,guides)
    predicted = [shape(c,item,style)[0] for c,item in zip(labels,items)]
    style['travel'] = pen_pressure.proportions(labels,guides,predicted)
    style['library'] = pen_components.bank(labels, refs, guides, predicted)
    return style


def support(source,q,same):
    # Robust relative position constraint. Small detached marks should
    # follow the local displacement field of the longer strokes around them.
    d2 = ((source[:,None,:,None]-source[None,:,None])**2).sum(-1)
    kin = np.exp(-d2/180.)*(.3+.7*(same>0))[:,:,None,None]
    kin[np.diag_indices(len(q))] = 0
    delta = q-source
    mean = np.einsum('ijab,jbd->iad',kin,delta)
    total = kin.sum((1,3))
    offset = mean/np.maximum(total[:,:,None],.01)
    difference = (offset-delta)*np.minimum(1,total[:,:,None]/5)
    # Restrain only outliers. Most local offsets are intentional.
    length = np.linalg.norm(np.diff(source,axis=1),axis=2).sum(1)
    correction = difference.mean(1)
    allowance = np.minimum(5.,length*.105+1.8)[:,None]
    shift = correction*np.maximum(0,1-allowance/np.maximum(.01,np.linalg.norm(correction,axis=1,keepdims=True)))
    return q+shift[:,None,:]*.58


def clearance(q,source,same,lift,cats):
    # Dots with deliberate white space in the source should not be swallowed
    # by a longer stroke, or become a horizontal bar crossing the stem.
    if len(q)<2:
        return
    def squared(p):
        return np.sum((p[:,None,:,None]-p[None,:,None])**2,axis=-1)
    ref = squared(source)
    current = squared(q)
    idx = np.arange(len(q))
    ref[idx,idx] = 1e6
    current[idx,idx] = 1e6
    free = ref.min((2,3))>4.5**2
    for j in np.flatnonzero(cats==5):
        distances = np.where(free[j,:,None,None],current[j],1e6)
        i,k,t = np.unravel_index(distances.argmin(),distances.shape)
        gap = np.sqrt(distances[i,k,t])
        if gap >= 5.2:
            continue
        # A signed separation avoids pushing a dot that has already
        # crossed a stem further into the opposite side.
        anchor = source[j].mean(0)
        other = source[i,np.linalg.norm(source[i]-anchor,axis=1).argmin()]
        direction = (anchor-other)/max(.5,np.linalg.norm(anchor-other))
        q[j] += direction*min(5.5,5.2-(q[j,k]-q[i,t])@direction)
    # Re-seat an endpoint only at an original contact, within one
    # component. Do not bridge unrelated nearby strokes.
    ids = np.flatnonzero(cats!=5)
    strength = .82*(1-lift)
    if strength<=.05 or len(ids)<2:
        return
    for edge in [0,-1]:
        d = np.where((same>0)[:,:,None] & (cats!=5)[None,:,None],ref[:,:,edge],1.e6)
        i,t = np.divmod(d.reshape(len(q),-1).argmin(1),K)
        drift = q[i,t]-q[:,edge]
        gap = np.linalg.norm(drift,axis=1)
        use = (d[idx,i,t]<3.2**2)&(gap<8.5)&(gap>2.1)&(cats!=5)
        step = np.clip(strength*(1-1.5/np.maximum(gap,1.)),0,.78)
        shift = drift[use]*step[use,None]
        q[use,edge] += shift
        q[use,1 if edge==0 else -2] += .51*shift


def retain_turns(source,q,simple):
    # A correct overall length does not imply a complete fold. Constrain
    # the projected travel of each leg, including the short end of a hook.
    for j in np.flatnonzero(~simple):
        p = source[j]
        turns = cv2.approxPolyDP(p,2.6,False).reshape(-1,2)
        if len(turns)<3:
            continue
        idx = np.linalg.norm(p[:,None]-turns[None],axis=-1).argmin(0)
        for a,b in zip(idx,idx[1:]):
            if b<=a:
                continue
            d = p[b]-p[a]
            size = np.linalg.norm(d)
            direction = d/max(1.,size)
            deficit = min(.65*size,.43*size+3.5)-direction@(q[j,b]-q[j,a])
            if deficit<=0:
                continue
            blend = np.clip((np.arange(K)-a)/(b-a),0,1)-.5
            q[j] += blend[:,None]*direction*min(7.,deficit)


def sweeps(c):
    """A long left-falling arc may have a nearly vertical endpoint chord."""
    src = pm.shape(c)
    chord = src[:,-1]-src[:,0]
    length = np.linalg.norm(chord,axis=1)
    normal = np.column_stack((-chord[:,1],chord[:,0]))/np.maximum(length[:,None],1)
    deviation = ((src-src[:,:1])*normal[:,None]).sum(-1)
    # Ignore the calligraphic entrance at the first knot. Require a sustained
    # arc through the middle and a tangent heading left at the exit.
    return ((chord[:,1]>19)&(chord[:,0]<-3)&
            (deviation[:,4:9].mean(1)<-np.maximum(3.5,.079*length))&
            (src[:,-1,0]-src[:,-4,0]<-4))


def shape(c, item, style, *, finish=True):
    p,w,base = item
    typical = style['pressure']
    lift = np.clip((.7-style['connected'])/.22,0.,1.)
    source,_,projection,same,axes = geom.describe(c)
    mix = float(np.clip(style.get('path_mix', .12+.09*lift), 0., 1.))
    q = mix*p+(1-mix)*base
    q = support(source,q,same)
    # Preserve curvature through turns while constraining axis-aligned runs.
    smooth = q.copy()
    smooth[:,1:-1] = .25*q[:,:-2]+.50*q[:,1:-1]+.25*q[:,2:]
    # A bent hook or sweeping diagonal must not be mistaken for a succession
    # of independent verticals and horizontals.
    straight = np.clip(axes.sum(-1,keepdims=True),0,1)
    simple = axes.sum(1).max(1)>=K
    curved = sweeps(c) & simple
    simple[curved] = False
    straight[curved] = 0
    if curved.any():
        src = pm.shape(c)[curved]
        chord = np.linspace(src[:,0],src[:,-1],K,axis=1)
        axis = np.linspace(q[curved,0],q[curved,-1],K,axis=1)
        smooth[curved] = .52*smooth[curved]+.48*(axis+src-chord)
    straight[~simple] *= .19
    straight[simple] *= 1-.56*lift
    # Fit the axis to the whole stroke, so that a flick at either end
    # does not move a long bar away from its intended crossing.
    t = np.linspace(-1.,1.,K,dtype=np.float32)
    line = q[simple].mean(1,keepdims=True)+t[None,:,None]*(
        (t[None,:,None]*q[simple]).sum(1,keepdims=True)/(t@t))
    fitted = projection@q
    fitted[simple] += (.72-.46*lift)*(line-fitted[simple])
    q = (1-straight)*smooth+straight*fitted
    retain_turns(source,q,simple)
    # Prevent shortening on unseen strokes from degenerating to a speck.
    src = source[:,-1]-source[:,0]
    chord = q[:,-1]-q[:,0]
    length = np.linalg.norm(src,axis=1,keepdims=True)
    along = src/np.maximum(1.,length)
    missing = np.maximum(0, np.minimum(.67*length, .50*length+2.)-(along*chord).sum(1,keepdims=True))
    q += missing[:,None]*along[:,None]*np.linspace(-.5,.5,K,dtype=np.float32)[None,:,None]
    # Lengthen free, long strokes. A tip near another stroke is left alone.
    for edge, near in ((0,2),(-1,-3)):
        point = q[:,edge]
        direction = point-q[:,near]
        unit = direction/np.maximum(np.linalg.norm(direction,axis=-1,keepdims=True),1.)
        forward = q[None]-point[:,None,None]
        dist = np.linalg.norm(forward,axis=3)
        others = ~np.eye(len(q),dtype=bool)[:,:,None]
        facing = (unit[:,None,None,:]*forward).sum(-1)>.2*dist
        space = np.where(others&facing,dist,1e3).min((1,2))[:,None]
        reach = np.clip((length-12)/28,0,1)*(2.9-2.6*lift)
        delta = unit*np.minimum(reach,np.maximum(0,space-4))
        q[:,edge] += delta
        q[:,(edge+near)//2] += .48*delta
    direct = projection[simple] @ q[simple]
    q[simple] = direct+(.83*lift)*np.clip(q[simple]-direct,-1.5,1.5)
    # Give a descending open sweep room to flick at the exit without
    # rounding the interior bars or changing a bend into a hook.
    cats = pen_pressure.category(c)
    cats[curved] = 2
    scale = np.float32(style.get('travel',[1.]*6))[cats,None]
    # Preserve short accents and the full span of an isolated principal
    # stroke. Individual pen lifts are estimated separately from pen width.
    change = (scale-1.)*(.68+.34*lift)
    change = np.maximum(change, np.minimum(0.,.63*length/np.maximum(1.,np.linalg.norm(
        q[:,-1]-q[:,0],axis=1,keepdims=True))-1))
    change *= np.clip((75-length)/20,.22,1.)
    q += (q-q.mean(1,keepdims=True))*change[:,None]
    sweep = (cats==2) & (q[:,-1,1]>8) & (q[:,-1,0]<-6) & (space[:,0]>5)
    tail = np.clip((length[sweep]-20)/26,0,1)*(1-lift)
    q[sweep,-3:] += tail[:,:,None]*np.float32([[-.9,.1],[-3.,-.35],[-5.3,-4.6]])
    clearance(q,source,same,lift,cats)
    q[simple] += (1.-lift)*((projection[simple]@q[simple])-q[simple])
    # Keep an upward flick distinct from a vertical. This matters especially
    # on the last mark of the water radical. Leave a clear pen lift above it.
    rising = (src[:,0]>4) & (src[:,1]<-12) & simple
    if rising.any():
        start,end = q[rising,0],q[rising,-1]
        dx = np.maximum(0,(start[:,1]-end[:,1])*.48-(end[:,0]-start[:,0]))
        start[:,0] -= dx*.43
        end[:,0] += dx*.57
        end[:,1] += np.maximum(0,start[:,1]-end[:,1]-15)*.35
        q[rising] = np.linspace(start,end,K,axis=1)
    size = np.ptp(q,axis=(0,1))
    center = (q.min((0,1))+q.max((0,1)))*.5
    q = (q-center*.48)*np.clip((71/max(1,size.max()))**.48,.92,1.12)
    q[...,0] *= (1+.60*(style['aspect']-1))
    q[...,1] += q[...,0]*.027
    q *= 1.+.021*lift
    pressure = (w.mean()-typical)*style['spread']*3.50
    mean = .5*style['width']-.37-.146*lift+np.clip(pressure,-.5,.48)
    profile = (w-w.mean())*(1.58-.42*lift)
    profile[:,0] += .115*lift+.265
    profile[:,-1] += .07*lift+.245
    profile = cv2.resize(profile,(K,len(q)),interpolation=cv2.INTER_LINEAR)
    tip = np.float32(style['tips'])[cats]
    relief = pen_pressure.variations(c,cats,style.get('profiles'))
    r = np.clip(mean+profile+.92*(tip-tip.mean())+(.68-.42*lift)*relief,.53,2.57).astype(np.float32)
    if style.get('guard'):
        from handwriting.pen import pen_guard
        pen_guard.separate(c,q,p,style['guard'])
        if finish:
            pen_guard.smooth(c,q,style['guard'])
            pen_guard.detach(c,q,r,style['guard'])
    return q,r


def outline(p, r):
    # Sweep trapezoids between pressure stations. Shared disks close the
    # joins, with subpixel radii even at the narrowest pen exit.
    im = np.zeros((384,384),np.uint8)
    xy = (p+48.)*4-.5
    radius = 4*r
    dxy = np.diff(xy,axis=1)
    norm = dxy/np.maximum(np.linalg.norm(dxy,axis=-1,keepdims=True),1e-4)
    ortho = np.stack([-norm[...,1],norm[...,0]],-1)
    v = ortho*radius[:,:-1,None]
    u = ortho*radius[:,1:,None]
    a,b = xy[:,:-1],xy[:,1:]
    corners = np.stack([a+v,a-v,b-u,b+u],2)
    for poly in np.rint(corners.reshape(-1,4,2)).astype('int32'):
        cv2.fillConvexPoly(im,poly,255)
    for (x,y),rad in zip(np.rint(xy.reshape(-1,2)).astype('int32'), np.maximum(1,np.rint(radius.ravel()-.42).astype('int32'))):
        cv2.circle(im,(x,y),int(rad),255,-1)
    return cv2.resize(cv2.GaussianBlur(im,(13,13),2.18),(96,96),interpolation=cv2.INTER_AREA)


def render(c, item, style, rng=None):
    q, r = shape(c,item,style,finish=False)
    keep,records = pen_components.place(c,q,r,style.get('library',{}))
    if style.get('guard'):
        # A subpixel change to a diagonal must not switch an entire radical.
        from handwriting.pen import pen_guard
        pen_guard.smooth(c,q,style['guard'],keep)
        pen_guard.detach(c,q,r,style['guard'],keep,records)
    transform = np.eye(2,dtype=np.float32)
    pressure = 1.
    if rng is not None:
        transform += rng.normal(0,.012,(2,2))
        pressure = rng.uniform(.966,1.034)
    scale = max([np.abs(q @ transform).max()] +
                [np.abs((v.numpy()[:,:2]-47.5) @ transform).max() for v in records])
    transform *= min(1.,43/max(float(scale),1.))
    image = outline(q[keep] @ transform,r[keep]*pressure) if keep.any() else np.zeros((96,96),np.uint8)
    for record in records:
        v = record.numpy()
        v[:,:2] = (v[:,:2]-47.5) @ transform + 47.5
        v[:,2] *= pressure
        np.maximum(image,pen_trace.render(record),out=image)
    return image
