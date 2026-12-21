# SPDX-License-Identifier: AGPL-3.0-only
"""Anonymous shared trajectory decoder, dynamic and optical inputs.

The support set is a collection of other letters. All distributions and
projection operators come from the public bank or frozen checkpoints.
There is no update to any model parameter or reference trajectory here.
"""
from __future__ import annotations
import torch
import numpy as np
from .cadence27 import plans,echoes,diversify
from .neighborhood27 import cues
from .accents27 import suggestions,tracing
from .imitate27 import effects,accord,imitate
from .optical27 import guess,grade
from .material27 import guides,imagine,scores,segments,tensor,appearance,drift,parts,extent,tips
from .splice27 import valid_shapes
from .condition_reader27 import scores as event_scores,adjust as proportion
from .finish27 import flourish


def options(model,st,pool,prep,j):
    # Create splices and direct substitutions only from the main pool.
    p,t,r,k=imagine(model,st,pool,prep,j)
    desc=prep['desc']
    if desc is not None:
        rating=prep['index'][j]
        bank=tensor(pool.bank['points'])
        ids=diversify(pool,desc,j,rating,42,72)
        ref=plans(st,pool.char)
        if ref:
            layout=tuple(desc[s] for s in ('bank','start','stop','valid'))
            votes=echoes(bank,layout,ref)
            rank=votes[:,1]*3.9+votes[:,3]*1.56+.71*votes[:,4]+rating*.44
            rank[ids]=-torch.inf
            extra=rank.topk(min(36,len(bank)-len(ids))).indices
            ids=torch.cat([ids,extra])
        ids=ids[42:]
        raw=prep['tier'][j][ids]
        # Keep the original candidates' relative priorities. A weak
        # whole-letter prior may still have a well-supported local action.
        p,t,r,k=[torch.cat([a,b]) for a,b in zip((p,t,r,k),(bank[ids],raw,raw*0,k.new_zeros(len(ids))),strict=True)]
    s,m=scores(model,st,pool,prep,j,p,t,r,k)
    if desc is not None:
        measure=segments(pool.char,m)
        s['echoes']=echoes(m,measure,ref)
        s['cues']=cues(pool.char,st,m,measure)
    return s,m


def stroke_error(p,info,j):
    reading=info['contact']
    centre=reading['base'][1]+reading['goal'][j,1]*reading['scale'][1]
    count=(p[:,:,2]<0).float().sum(1)
    gap=count-9.*centre
    return -(gap.abs()+.15*gap.square())/(1.+.14*(9.*centre).clamp_min(1.))


def tablet(s,m,prep,j,relations,c):
    """Rank the geometry after a trial displacement, before fine adjustment."""
    prior,risk=s['prior'],s['risk']
    mix=.41*s['rhythm']+.26*s['accent']+.32*s['repeat']+.34*s['fit']
    tap=s['actual']*1.4+s['distinct']*1.14+.23*s['edge']
    movement=(.33*prior+.55*s['action']+.72*mix+.48*s['strength']+.68*s['hit']+
              .38*s['letter']+.58*s['location']+.46*s['active']-.66*risk)
    t=s['touch']
    v=s['visual']
    contrast=s['contrast']
    seams=(s['kind']==2)
    observed=(s['kind']==3)
    contact=.38*s['contact']+.42*s['nearest']+.75*mix+9*t+4*v+.30*s['repeat']
    action=.22*s['mild']+.33*s['nearest']+.45*s['contact']
    # Compare both an intact movement and the same trajectory's printed
    # appearance. A population average can hide uncommon pen returns.
    joints=contact+.72*tap+.15*seams
    pose=movement+10*t+6*v+1.08*tap+.19*seams
    own=movement+.75*s['accent']+1.28*s['repeat']+6*v+10*contrast+.16*observed+.48*tap
    detail=.60*action+.58*mix+.55*s['fit']+1.33*tap+10*t+.65*s['repeat']+.11*seams+.10*observed
    centre=.25*joints+.31*pose+.17*own+.27*detail
    breaks=.73*contact+.43*s['fit']+1.81*tap+.56*s['repeat']+.24*seams+.18*observed
    shape=.92*action+.38*mix+7*v+3*t+6*contrast+.6*tap+.65*s['similar']
    match,lift,related,position=s['cues'].T
    part,_,motion,whole,boundary=s['echoes'].T
    count=stroke_error(m,prep['data'],j)
    rank=(.70*centre+.14*breaks+.14*shape+.57*match+.35*related+.35*lift+
          .21*position+.52*count+.94*part+.55*motion+.51*boundary+.31*whole)
    # An embedded part can be especially informative if its entire motion
    # begins and ends at genuine lifts, without entering the surrounding box.
    if any(row[-1] for _,_,_,group in relations for row in group):
        cue,agree,intact=accord(m,segments(c,m),relations).T
        rank=rank+3.75*cue+1.38*agree+6.2*intact
    return rank


def optical(s,m,prep,j,c):
    core=.73*s['prior']+.95*s['action']-.82*s['risk']
    flow=.39*s['prior']+.81*s['action']+.35*s['movement']-.66*s['risk']
    image=core+10*s['visual']
    form=core+8*s['visual']+4*s['contrast']+.39*s['fit']
    signs=flow+4*s['touch']+6*s['visual']+.69*s['fit']
    d=grade(c,m,prep['desc'],j)
    likely=1.18*d['hit']+.80*d['specific']+.22*d['edge']
    locations=d['span']*.8+1.25*d['structure']+d['gesture']*.66
    return (.34*image+.26*signs+.40*form+1.47*likely+
            .43*locations+.37*stroke_error(m,prep['data'],j))


def place(c,styles,p,prep,observations=None,relations=None,net=None):
    online=styles[0].online
    details=prep['desc']
    data=prep['data']
    q=parts(c,p,details,data,.86,1.70 if online else 1.53)
    # A 20 x 20 map is small. Use fixed-order accumulation for its coordinate
    # gradients, avoiding atomic accumulation at a direction change on CUDA.
    moved=drift(q.cpu(),prep['forecast'].cpu(),steps=7,amplitude=.87,profile='balance').to(q.device)
    moved=tips(moved,data,.12 if online else .10,1.17)
    if online and details is not None:
        if any(observations):
            moved=tracing(c,moved,observations,.52,marks=2.52)
        if any(relations):
            moved=imitate(c,moved,relations,.46)
        if net is not None:
            moved=proportion(c,moved,net,details,.75,1.60)
    moved=extent(moved,data,.30,1.30)
    if not valid_shapes(moved).all() or not torch.equal(p[:,:,2],moved[:,:,2]):
        raise ValueError('Trajectory correction changed a pen state')
    paths=appearance(c,styles,moved,axes=.86)
    return [flourish(c,st,seq) for st,seq in zip(styles,paths,strict=True)]


def validate(c,styles):
    if not styles:raise ValueError('No reference observations')
    for s in styles:
        if not s.labels or len(set(s.labels))!=len(s.labels) or c in s.labels:
            raise ValueError('Expected distinct non-query observations')
        if (s.online!=styles[0].online or tuple(e.label for e in s.examples)!=tuple(s.labels)
                or any((e.lines is not None)!=s.online for e in s.examples)):
            raise ValueError('Inconsistent reference mode or labels')


@torch.inference_mode()
def generate(model,styles,pool,book):
    """Each reference set follows exactly the same path as a studio request.

    Device reductions at different batch sizes can cross a threshold in
    a pen contact or a sampling interval. Keep the entire forward pass
    at a fixed batch size, sharing only the immutable public material.
    """
    validate(pool.char,styles)
    return [_forward(model,[st],pool,book)[0] for st in styles]


@torch.inference_mode()
def _forward(model,styles,pool,book,prior=None):
    c=pool.char
    validate(c,styles)
    if np.isin(pool.bank['writer'],model.exclude).any():
        raise ValueError('Unexpected template writer')
    compatible=[any(t in model.map_stats and
                    (not st.online or (t in model.table27 and t in model.habit_stats))
                    for t in st.labels) for st in styles]
    if not all(compatible):
        from .decode26 import generate as earlier
        if len(styles)==1:return earlier(model,styles,pool)
        return generate(model,styles,pool,book)
    prep=guides(model,styles,pool,prior,book)
    online=styles[0].online
    if not online:
        paper=guess(model,book,styles,pool,prep['weight'])
    chosen=[]
    lines=[]
    references=[]
    for j,st in enumerate(styles):
        score,moved=options(model,st,pool,prep,j)
        if online:
            links=effects(c,st,model.table27,prep['desc'])
            lines.append(suggestions(c,st,model.table27,prep['desc']))
            preferences=tablet(score,moved,prep,j,links,c)
            if hasattr(model,'conditional'):
                d=event_scores(model.conditional,prep['desc'],segments(c,moved),j)
                hit,common,angle,out,shape,prior_shape=d.T
                vote=1.36*hit+.46*common+1.03*angle+.31*out+1.03*shape+.42*prior_shape
                preferences=preferences+.79*vote
            references.append(links)
        else:
            preferences=optical(score,moved,dict(prep,desc=paper),j,c)
        if not torch.isfinite(preferences).all():raise ValueError('Invalid proposal score')
        chosen.append(moved[preferences.argmax()])
    if not online:prep['desc']=paper
    return place(c,styles,torch.stack(chosen),prep,lines,references,getattr(model,'conditional',None))
