# SPDX-License-Identifier: AGPL-3.0-only
"""Shared body-part forecasts. Never infer physical contacts from a crossing."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from .pieces27 import DIM, Pieces, affinity
from .token27 import partition,template,segments,stats,normalize
from .revise27 import PenReader,parameters,digest,DEST
from .gesture_events import padded
from .universal import tensor
from .segments27 import median


def descriptor(c,frame):
    shape,ids,_=template(c)
    return torch.cat([tensor(shape),frame],1),torch.tensor(ids,device=frame.device)


def describe(st,library):
    if not st.online:
        raise ValueError('Physical transitions require actual contact references')
    if hasattr(st,'piece27'):return st.piece27
    rows=[]
    if len(st.examples)!=len(st.labels):raise ValueError('Wrong support')
    p=padded([e.lines for e in st.examples])
    for i,c in enumerate(st.labels):
        if c not in library:continue
        vals,_,_,keep=segments(c,p[i:i+1])
        frame=library[c].cuda()
        meta,ids=descriptor(c,frame)
        rows.append((meta,ids,normalize(vals[0],frame),keep[0]))
    if not rows:return None
    st.piece27=tuple(torch.cat(col) for col in zip(*rows,strict=True))
    return st.piece27


def retrieve(styles,q,index,library,k=40):
    describe_batch(styles,library)
    result=[]
    for style in styles:
        desc=describe(style,library)
        if desc is None:return None
        ref,code,x,ok=desc
        score,common=affinity(q[:,None,:DIM],index[:,None],ref[None,:,:DIM],code[None])
        val,ix=score.topk(min(k,len(ref)),dim=1)
        weight=torch.stack([val.clamp(-10,8),common.gather(1,ix)],2)
        keep=ok[ix]
        n=k-ix.size(1)
        result.append(tuple(F.pad(a,(0,0,0,n)) for a in [ref[ix],x[ix],weight,keep[...,None]]))
    return tuple(torch.stack(col) for col in zip(*result,strict=True))


def describe_batch(styles,library):
    """Share alignment work by character, not information between observations."""
    todo=[s for s in styles if not hasattr(s,'piece27')]
    if not todo:return
    tasks={}
    rows=[{} for s in todo]
    for i,s in enumerate(todo):
        if not s.online:raise ValueError('Expected dynamic input')
        for c,ex in zip(s.labels,s.examples,strict=True):
            if c!=ex.label:raise ValueError('Mismatched labels')
            if c in library:tasks.setdefault(c,[]).append((i,ex.lines))
    for c,group in tasks.items():
        frame=library[c].cuda()
        meta,ids=descriptor(c,frame)
        p=padded([s[1] for s in group])
        w=p.size(1)
        p=F.pad(p,(0,0,0,max(160,w)-w))
        vals,start,stop,keep=segments(c,p)
        for j,(i,_) in enumerate(group):
            rows[i][c]=(meta,ids,normalize(vals[j],frame),keep[j])
            if not hasattr(todo[i],'ranges27'):todo[i].ranges27={}
            todo[i].ranges27[c]=(p[j].clone(),vals[j].clone(),start[j].clone(),stop[j].clone(),keep[j].clone())
    for s,row in zip(todo,rows,strict=True):
        seq=[row[c] for c in s.labels if c in row]
        s.piece27=tuple(torch.cat(col) for col in zip(*seq,strict=True)) if seq else None


def aspects(h,joint,frame,bank,ok,pred,logs,layout,query):
    mean,sd=frame.chunk(2,1)
    estimate=mean+sd*pred
    contact=joint.sigmoid()
    n=len(estimate)
    ns=len(query)
    r=len(mean)
    support=layout[:,0]
    pen_mask=(support>0)
    # Draw a boundary once even if several part intervals end there.
    relative=torch.ones_like(support,dtype=torch.float32)
    relative[:ns]=1.75
    relative[-1]=.8
    reliability=(.55+.45*estimate[:,:,21].clamp(0,1))*relative[None]
    return dict(estimate=estimate,contacts=contact,bank=bank,valid=ok,
                mu=pred,sd=logs,frame=frame,weights=reliability,layout=layout,
                n=ns,hidden=h)


class LocalReader(PenReader):
    def __init__(self,name='atlas'):
        super().__init__(name)
        file=DEST/'gesture.pt'
        ck=parameters(file,'gesture27/1')
        path=DEST/'pieces.pt'
        if ck['pieces']!=digest(path.read_bytes()):raise ValueError('Wrong shared part measurements')
        self.table27=parameters(path,'piece27/1')['stats']
        self.pieces=Pieces()
        self.pieces.load_state_dict(ck['state'])
        self.pieces.requires_grad_(False).eval().cuda()
        self.sha=digest((self.sha+digest(file.read_bytes())).encode())

    @torch.inference_mode()
    def read_pieces(self,styles,pool):
        if any(pool.char in s.labels for s in styles):
            raise ValueError('The query is present in the examples')
        if not styles[0].online:return None
        p=tensor(pool.bank['points'])
        c=pool.char
        bank,start,stop,ok=segments(c,p)
        frame=stats(bank,ok)
        q,code=descriptor(c,frame)
        v=retrieve(styles,q,code,self.table27)
        if v is None:return None
        b,r=len(styles),len(q)
        key,x,prior,mask=[a.flatten(0,1) for a in v]
        h,mu,log,contact=self.pieces.read(q.repeat(b,1),key,x[:,None],prior,mask.transpose(1,2))
        h,mu,log,contact=[a.view(b,r,-1) for a in (h,mu,log,contact)]
        z=normalize(bank,frame)
        logits=self.pieces.match(h.transpose(0,1),q,z.transpose(0,1))
        layout=torch.tensor(partition(c),device=p.device)
        out=aspects(h,contact,frame,bank,ok,mu,log,layout,median(c))
        out.update(logits=logits.permute(1,2,0),z=z,start=start,stop=stop)
        return out


def distance(model,c,local,i=None,paths=None,measurements=None):
    if paths is None:
        y,ok,z,logits=[local[k] for k in ('bank','valid','z','logits')]
        rows=slice(None)
    else:
        y,start,stop,ok=measurements if measurements is not None else segments(c,paths)
        z=normalize(y,local['frame'])
        rows=slice(i,i+1)
        q,ids=descriptor(c,local['frame'])
        logits=model.pieces.match(local['hidden'][rows].transpose(0,1),q,z.transpose(0,1)).permute(1,2,0)
    weights=local['weights'][rows]
    n=local['n']
    prob=local['contacts'][rows]
    mu=local['mu'][rows]
    sg=local['sd'][rows]
    def summarize(x,mask=None):
        w=weights[:,None]*ok[None]
        if mask is not None:w=w*mask
        return (w*x).sum(2)/w.sum(2).clamp_min(.1)
    delta=(z[None]-mu[:,None])*(-sg[:,None]).exp()
    loss=F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none',beta=1.2)
    pen=y[:,:n-1,15]
    pred=(prob[:,1:n,0]+prob[:,:n-1,1])*.5
    common=local['bank'][:,:n-1,15].mean(0)
    likelihood=pred[:,None]*pen+(1-pred[:,None])*(1-pen)
    neutral=common*pen+(1-common)*(1-pen)
    variation=(likelihood.clamp_min(.05).log()-neutral.clamp_min(.05).log()).sum(2)/(1+n*.33)**.65
    absolute=(likelihood-.5).sum(2)/(1+n*.33)**.65
    cost=loss[:,:,:,0:14].mean(3)
    # A return across a long vertical is costly in ink, even with the
    # correct landing position and contact state. Account for that separately.
    motion=loss[:,:,:,16:21].mean(3)*.5+.5*loss[:,:,:,22:32].mean(3)
    end=loss[:,:,:,32:].mean(3)
    head=(z[None,:,:,:14]*mu[:,None,:,:14]).mean(3)
    body=local['layout'][:,1]-local['layout'][:,0]
    return dict(style=summarize(logits),span=summarize(-cost),dynamics=summarize(-motion),
                travel=summarize(-end),surprise=variation,hit=absolute,offset=summarize(head),
                part=summarize(-cost,body>1),runs=summarize(-cost,body==1))


def score_parts(data):
    v=data
    evidence=v['surprise']*.26+v['hit']*.37
    region=.15*v['style']+.69*v['span']+.51*v['dynamics']+.47*v['travel']
    return dict(fit=region+evidence,start=.22*v['style']+evidence*2.2+.67*v['dynamics'],
            section=1.45*v['part']+.65*v['offset']+.9*v['runs']+.15*v['style']+evidence*.6,
            gesture=.27*v['style']+.64*v['offset']+.8*v['dynamics']+.25*v['surprise'])
