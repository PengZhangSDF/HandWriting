# SPDX-License-Identifier: AGPL-3.0-only
"""Read a bank for one request, with no access to held originals.

This module returns a finite choice between complete ink passages. Different
public letters may share a component. A short angular movement must survive
both image and directional ranking. Ranking after geometry correction keeps
positions and true contacts distinct.
"""
from __future__ import annotations
import torch
from .habit_reader27 import compare
from .drawing27 import drift,metric,guide,maps
from .local27 import distance,score_parts
from .arrange27 import appearance,running,votes
from .montage27 import target,score_one,draw,capture,tensor,normalize,baseline
from .splice27 import propose,valid_shapes
from .exchange27 import borrow,common,segments
from .evidence27 import pose
from .measure27 import cost
from .shape27 import extent, parts, tips
from .relation27 import calculate,reinforce
from .variants27 import bookends,strike


def ordering(net,report,desc,pool,s,w):
    d=compare(net,report,w)
    part=score_parts(distance(net,pool.char,desc))
    fav=s+.32*part['fit']+.18*part['section']+.16*part['start']
    rhythm=(.042*d['style']+.019*d['terminal']+.42*d['physical']+.51*d['ends']+
            .47*d['axis']+.52*d['fit'])
    return fav+rhythm,d


def preference(v):
    detail=(.53*v['fit']+.41*v['axis']+.46*v['physical']+.34*v['body']+
            .61*v['ends'])
    score=.047*v['style']+.014*v['terminal']+detail
    expressive=.068*v['local']+.052*v['terminal']+.13*v['physical']+.4*v['ends']
    return score[0],expressive[0]


def guides(model,styles,pool,old,book):
    if not styles or any(pool.char in st.labels or st.online!=styles[0].online for st in styles):
        raise ValueError('Reference mode mismatch or repeated query')
    if old is None:old=baseline(model,styles,pool)
    f=model.field_forecast(styles,pool)
    if f is None:return None
    s,w,mean,cross=target(model,styles,pool,old,f,book)
    desc=model.read_pieces(styles,pool)
    habit=model.forecast(styles,pool) if styles[0].online else None
    if desc is not None and habit is not None:
        links=calculate(model,styles,pool,desc,book)
        desc=reinforce(desc,links,w,1.04)
        index,shared=ordering(model,habit,desc,pool,s,w)
        weight=(.79*w.clamp_min(1.e-24).log()+.126*shared['style']+.30*index).softmax(1)
        # A common realisation can otherwise overwhelm a well-supported
        # alternative before the local fit has even been estimated.
        tier=.52*s+.48*index
    else:
        index=tier=s
        weight=w
    data=pose(model,styles,pool,weight,book)
    ink=model.predict_ink(pool,f,weight)
    forecast=guide(ink,.29,.22)
    return dict(field=f,tier=tier,index=index,weight=weight,expected=mean,cross=cross,
                desc=desc,habit=habit,data=data,ink=ink,forecast=forecast)


def imagine(model,style,pool,prep,j,k=42,count=168):
    bank=tensor(pool.bank['points'])
    rating=prep['index'][j]
    tier=prep['tier'][j]
    c=pool.char
    desc=prep['desc']
    ids=rating.topk(min(k,len(rating))).indices
    seq,prob,risk,_=propose(bank,ids,tier,count)
    source=torch.zeros(len(seq),device=seq.device,dtype=torch.long)
    source[len(ids):]=1
    if desc is not None and desc['n']>1:
        alternates=bookends(c,desc,j,bank,tier,ids,limit=132)
        ref=borrow(model,style,c,desc,j,bank,tier,ids)
        for kind,out in [(2,alternates),(3,ref)]:
            if out is None:continue
            seq,prob,risk=[torch.cat([a,b]) for a,b in zip((seq,prob,risk),out[:3],strict=True)]
            source=torch.cat([source,source.new_full((len(out[0]),),kind)])
    if not valid_shapes(seq).all().item():raise ValueError('Invalid assembled stroke')
    return seq,prob,risk,source


def scores(model,style,pool,prep,j,seq,prior,risk,source):
    c=pool.char
    f,desc,habit=[prep[t] for t in ('field','desc','habit')]
    weight=prep['weight'][j]
    observed=capture(draw(seq),seq)
    raw=score_one(model,f,pool,j,seq,observed,weight,prep['expected'][j],prep['cross'][j])
    z=normalize(observed,f['meta'])
    ctx={a:f[a][j:j+1].expand(len(seq),-1,-1) for a in ('h','mu','log')}
    moved=running(model,ctx,seq,z)
    im=maps(moved)
    visual=metric(im,prep['forecast'][j],'balance')
    touch=metric(im,prep['forecast'][j],'motion')
    originality=visual-metric(im,prep['ink']['base'],'balance')
    s=(.029*raw['form']+.86*raw['x']+.32*raw['detail']+.23*raw['movement']+.65*raw['contour'])
    score=dict(prior=prior,risk=risk,visual=visual,touch=touch,contrast=originality,
               action=s,movement=raw['movement'],maps=raw['form'],contour=raw['contour'])
    if desc is not None:
        measurements=segments(c,seq)
        local=distance(model,c,desc,j,seq,measurements)
        options=votes(raw,local,prior,risk)
        score.update({k:q[0] for k,q in options.items()})
        repeat=common(model,style,c,desc,measurements[0],measurements[-1])
        absolute,rel,terminal=strike(seq,desc,measurements,j)
        score.update(repeat=.62*repeat['pose']+.38*repeat['lift'],similar=repeat['pose'],
                actual=absolute,distinct=rel,edge=terminal,hit=local['hit'][0],location=local['span'][0],
                letter=local['style'][0],active=local['dynamics'][0],strength=local['surprise'][0])
    if habit is not None:
        verified=compare(model,habit,weight[None],moved,j)
        rhythm,accent=preference(verified)
        score.update(rhythm=rhythm,accent=accent,tail=verified['ends'][0],
                     pace=verified['physical'][0],tangent=verified['axis'][0])
    details=cost(prep['data'],moved,j,1.33)
    fit=(.51*details['body']+.45*details['contact']+.39*details['axis']+
         .50*details['slant']+.30*details['tip']+.45*details['head']+.51*details['tail'])
    score.update(fit=fit,kind=source,**{'obs_'+k:v for k,v in details.items()})
    return score,moved
