# SPDX-License-Identifier: AGPL-3.0-only
"""Location-aware choices with a separate branch for component proportions."""
import numpy as np
import torch
from handwriting.pen import pen_model as pm
from . import parts,geometry as geo
from .universal import tensor
from .gesture_events import padded
from .universal_junctions import Junctions,description,roles,trace,image,normalize,OPTIC,N
from .universal_caps import Caps,measures,unit
from .universal_analogy_reader import same_slot,boundary,cloud,aspect


def profile(x):
    return [round(float(v),4) for v in x]


def recursive_end(c):
    # Keep the terminal component even for an incomplete IDS tree.
    suffix=[(slot,name,n) for name,slot,n in parts.parts(c)
            if slot and set(slot)=={'r'} and 2<=n<len(pm.shape(c))]
    if not suffix:
        return None
    slot,name,n=max(suffix)
    q=pm.shape(c)
    a,b=q[:-n],q[-n:]
    mid=(a[:,:,0].max()+b[:,:,0].min())/2
    if b[:,:,0].mean()<=0 or mid<0 or a[:,:,0].max()-b[:,:,0].min()>8:
        return None
    return name,n,float(mid),b


def suffix_match(c,lines,refs,rec):
    target=recursive_end(c)
    if not target:
        return lines
    name,n,mid,q=target
    # The existing exact-part reader already covers fully annotated slots.
    if name in roles(c)[1]:
        return lines
    options=[]
    for k,e in refs.items():
        if e.lines is None:
            continue
        ref=recursive_end(k)
        if not ref or ref[:2]!=(name,n):
            continue
        sep=boundary(e,0,ref[2])
        if not sep:
            continue
        x,gap=sep
        group=[p for p in e.lines if p[:,0].min()>x]
        if not group or len(group)>n or group[-1] is not e.lines[-1]:
            continue
        options.append((abs(mid-ref[2]),k,group,ref[3],gap))
    if not options:
        return lines
    _,k,b,src,gap=min(options)
    cuts=[i for i in range(1,len(lines)) if np.vstack(lines[i:])[:,0].min()>mid-10
          and np.vstack(lines[:i])[:,0].max()<mid+10]
    if not cuts:
        return lines
    cut=min(cuts,key=lambda j:abs(np.vstack(lines[j:])[:,0].min()-mid)+
            abs(np.vstack(lines[:j])[:,0].max()-mid))
    a=lines[:cut]
    ratio=(np.ptp(q,axis=(0,1))/np.ptp(src,axis=(0,1)).clip(3)).clip(.65,1.5)
    center=(src.min((0,1))+src.max((0,1)))/2
    move=(q.min((0,1))+q.max((0,1)))/2
    block=[(p-center)*ratio+move for p in b]
    offset=np.float32([np.vstack(a)[:,0].max()+gap-np.vstack(block)[:,0].min(),0])
    rec['nested_source']=k
    return geo.center(a+[p+offset for p in block],74.)


def connected_exit(c,lines,refs,record):
    """Borrow the outgoing run from a matched component without lifting.

    A final gesture may be the end of a long chain. Align the beginning
    of the shared run, retain the prefix and splice at the matched turn.
    No line is drawn between two unrelated contacts.
    """
    if len(lines)!=1:
        return lines
    q=pm.shape(c)[-1]
    chord=q[-1]-q[0]
    axis=int(np.argmax(abs(chord)))
    if abs(chord[axis])<32:
        return lines
    direction=geo.unit(chord)
    normal=np.float32([-direction[1],direction[0]])
    def suffix(p):
        u=p@direction
        lower=int(u.argmax())
        if lower<1:
            return None
        l=np.r_[0,np.cumsum(geo.length(np.diff(p,axis=0)))]
        advance=u[lower]-u[:lower]
        distance=l[lower]-l[:lower]
        eligible=(advance>=.55*abs(chord[axis]))&(advance>.83*distance)
        if not eligible.any():
            return None
        ids=np.flatnonzero(eligible)
        j=int(ids[np.argmax(advance[ids])])
        return j,lower
    line=lines[0]
    match=suffix(line)
    if not match:
        return lines
    start,stop=match
    if start<1 or geo.length(line[start]-q[0])>20:
        return lines
    opts=[]
    for i,k in same_slot(c,refs):
        e=refs[k]
        if e.lines is None or i!=int(roles(c)[2][-1]) or i!=int(roles(k)[2][-1]):
            continue
        other=pm.shape(k)[-1]
        if geo.unit(other[-1]-other[0])@direction<.9:
            continue
        p=e.lines[-1]
        result=suffix(p)
        if result is None:
            continue
        j,t=result
        tail=p[j:]-p[j]
        if geo.length(p[j]-other[0])>20:
            continue
        r=(line[stop]-line[start])@direction/max(1.,float((p[t]-p[j])@direction))
        if not .65<r<1.55:
            continue
        opts.append((geo.length(other[0]-q[0])+geo.length(other[-1]-q[-1]),k,tail*r))
    if not opts:
        return lines
    _,k,tail=min(opts,key=lambda v:v[0])
    result=np.vstack([line[:start],line[start]+tail])
    record['chain_suffix']=dict(source=k,start=int(start),continuity_preserved=True)
    return geo.center([result],74.)


def component_geometry(c,lines,refs,record):
    # Shared left or upper components vote on position in the writing
    # square. Transport via a smooth map even on a continuous contact.
    op,names,g=roles(c)
    if op not in ('⿰','⿱') or len(names)!=2:
        return lines
    axis=int(op=='⿱')
    q=pm.shape(c)
    if not (g==0).any() or not (g==1).any():
        return lines
    refs0=[k for i,k in same_slot(c,refs) if i==0]
    if len(refs0)<3:
        return lines
    def stats(k,xy):
        r=pm.shape(k)
        labels=roles(k)[2]
        if not (labels==0).any() or not (labels==1).any():
            return None
        dist=[]
        for j in [0,1]:
            canonical=r[labels==j].reshape(-1,2)
            d=xy[:,None]-canonical
            dist.append(np.sqrt((d*d).sum(2).min(1)))
        weight=1/(1+np.exp(np.clip((dist[0]-dist[1])/3,-25,25)))
        a=xy[weight>.65]
        if len(a)<5:
            return None
        lo,hi=np.percentile(a,[5,95],axis=0)
        return (lo+hi)*.5,hi-lo,weight
    samples=[]
    for k in refs0:
        value=stats(k,cloud(refs[k]))
        if value:
            samples.append(np.r_[value[0],value[1]])
    if len(samples)<3:
        return lines
    goal=np.median(samples,axis=0)
    data=stats(c,np.vstack([geo.station(s,1.)[0] for s in lines]))
    p=np.vstack(lines)
    weights=stats(c,p)
    if not weights or not data:
        return lines
    center,width,_=data
    delta=np.clip(goal[:2]-center,-9.,9.)
    scale=np.clip((goal[2:]-width)/np.maximum(width,8.),-.35,.45)
    step=(delta+(p-center)*scale)*weights[2][:,None]
    # Limit local strain at component boundaries.
    changes=np.split(step,np.cumsum(list(map(len,lines)))[:-1])
    out=[]
    for s,d in zip(lines,changes):
        strain=geo.length(np.diff(d,axis=0))/geo.length(np.diff(s,axis=0)).clip(.5)
        out.append(s+d*min(1.,.60/max(.01,float(strain.max(initial=0.)))))
    record['local_component']=dict(anchors=refs0,displacement=delta.tolist(),scale=(scale+1).tolist())
    return geo.center(out,74.)


class JunctionReader:
    def __init__(self,model,caps):
        net=Junctions(model['dim'])
        net.load_state_dict(model['state'])
        self.net=net.cuda().eval().requires_grad_(False)
        reg=Caps()
        reg.load_state_dict(caps)
        self.reg=reg.cuda().eval().requires_grad_(False)
        self.stats={}

    def candidates(self,c,bank):
        p=tensor(bank['points'])
        im=tensor(bank['images'])
        z,a,b=normalize(torch.cat([image(c,im),trace(p)],1))
        raw=measures(p)
        u,mu,sd=unit(raw)
        self.stats[c]=(a,b,mu,sd,im.mean(0))
        return z,u,raw

    def reference(self,model,examples,book):
        labels=[e.label for e in examples]
        for c in labels:
            if c not in self.stats:
                self.candidates(c,model.bank(c,book))
        on=examples[0].lines is not None
        images=tensor(np.stack([e.image for e in examples]))
        opt=torch.stack([image(c,im[None])[0] for c,im in zip(labels,images)])
        a,b,mu,sd,avg=[torch.stack(v) for v in zip(*(self.stats[c] for c in labels))]
        if on:
            p=padded([e.lines for e in examples])
            z=(torch.cat([opt,trace(p)],1)-a)/b
            observed=(measures(p)-mu)/sd
        else:
            z=torch.cat([(opt-a[:,:OPTIC])/b[:,:OPTIC],torch.zeros_like(a[:,OPTIC:])],1)
            # Offset and scale calibration from the same ink inputs, with
            # and without exposure augmentation. Avoid large unobserved
            # short-mark predictions dominating the actual contact count.
            base=self.reg(images[:,None],avg[:,None])
            smooth=self.reg(torch.nn.functional.avg_pool2d(images[:,None],3,1,1),avg[:,None])
            observed=base/(1+abs(smooth-base))
        return dict(labels=labels,x=z.clamp(-3.5,3.5)[None],counts=observed[:,0].clamp(-2,2),
                    forms=tensor(np.stack([description(c) for c in labels]))[None],
                    online=tensor([[float(on)]]),cap=observed.clamp(-2,2).mean(0))

    def score(self,c,episode,options,details):
        ref=episode['junctions']
        z,u,raw=options['junctions']
        labels=ref['labels']
        def keys(k):
            op,names,_=roles(k)
            return {(op,j,v) for j,v in enumerate(names) if v not in '？?'}
        now=keys(c)
        match=tensor([[float(bool(now&keys(k))) for k in labels]])
        pred=self.net(ref['forms'],tensor(description(c))[None],ref['x'],ref['online'],
                      match,torch.ones_like(match,dtype=torch.bool))[0]
        score=z@pred/3
        # Per-character quantiles, with a bounded penalty. In particular
        # the image-only branch never treats a predicted short mark as a
        # request to insert a stroke.
        cap=ref['cap']
        gain=torch.log1p(u.square()/4)-torch.log1p((u-cap).square()/4)
        exits=gain[:,2:5].mean(1)
        recovery=2.5*(gain[:,0]+.5*gain[:,1]+exits)
        details['regional']=dict(cap=profile(cap),ink=profile(pred[:N*N]),
                                 layout=profile(pred[N*N:OPTIC]),contacts=profile(pred[OPTIC:]))
        # Discourage out-of-order matches when a reversed connection
        # would substitute a neighbouring stroke for an enclosed one.
        n=len(pm.shape(c))
        event=episode.get('edge_pool')
        if event is not None and n>1:
            intent=tensor(details['predicted_same_contact'])
            observed=event[:,n:2*n-1]
            departure=((observed-intent).abs()-.20).clamp_min(0)
            score=score-2*departure.sum(1)/n**.5
        from .universal_partitions import likelihood,position,separation,entry
        p=tensor(options['bank']['points'])
        return (score+recovery+likelihood(c,p,ref,raw,details)-position(c,p,details)
                -separation(c,p,episode['analogy'],details)-entry(c,p,details))

    @staticmethod
    def place(c,lines,refs,details):
        rec=details['regional']
        out=connected_exit(c,lines,refs,rec)
        out=suffix_match(c,out,refs,rec)
        out=component_geometry(c,out,refs,rec)
        frame=details['analogy'].get('frame')
        if frame:
            # The inside stroke separation omits curved corners. Use the
            # entire observed envelope to include their contribution.
            values=[]
            for k in frame['sources']:
                xy=cloud(refs[k])
                w,h=np.ptp(xy,axis=0)
                if h>10:
                    values.append((w/h)/aspect(k))
            if values:
                w,h=np.ptp(np.vstack(out),axis=0)
                goal=aspect(c)*np.median(values)
                ratio=np.clip(goal*h/max(w,1.),.7,1.5)
                out=geo.center([np.float32(s*[ratio,1.]) for s in out],74.)
                rec['envelope_scale']=float(ratio)
        details.update(retained_contacts=len(out),output_span=np.ptp(np.vstack(out),axis=0).tolist())
        return out
