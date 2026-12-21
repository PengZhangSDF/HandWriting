# SPDX-License-Identifier: AGPL-3.0-only
"""Read frozen map forecasts. Candidate comparisons never use author metadata."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from .field27 import Field
from .maps27 import DEST, SPLIT, digest, P, capture, population, normalize
from .gesture_events import padded
from .universal import tensor
from .junction_reader26 import MotionReader
from .deform26 import guided
from .returns26 import penalty
from .paper27 import images


def parameters(file,kind):
    raw=torch.load(file,map_location='cpu',weights_only=True)
    if raw['schema']!=kind or raw['split']!=digest(SPLIT.read_bytes()):
        raise ValueError('Wrong public model or population split')
    return raw


def baseline(model,styles,pool):
    score,p,a=guided(model,styles,pool)
    if styles[0].online:
        f=model.gestures(styles,pool)
        contact=(.035*f['transfer']+.035*f['like']+.26*f['hit']+
                 .21*f['print']+.48*f['focus'])
        score=score+contact-.85*penalty(styles,pool)
    else:
        f={}
    return score,p,a,f


def logit(out):
    return out.clamp_min(1.e-24).log()


def disagreement(z,mu,log):
    # Smooth robust distance, separating paper, pen-up, motion and outline.
    # c x L x D vs b x L x D
    d=(z[None]-mu[:,None])*(-log[:,None]).exp()
    e=F.smooth_l1_loss(d,torch.zeros_like(d),reduction='none',beta=1.35)
    def avg(x):return x.mean((2,3))
    a=e[:,:,:P]
    t=e[:,:,P:-1]
    return dict(ink=avg(a[:,:,:,:16]),edge=avg(a[:,:,:,16:48]),
                path=avg(a[:,:,:,48:80]),lift=avg(a[:,:,:,80:112]),turn=avg(a[:,:,:,112:]),
                time=avg(t),full=e[:,:,-1].mean(-1),extent=e[:,:,-1,:16].mean(-1),
                start=t[:,:,0].mean(-1),finish=t[:,:,-1].mean(-1))


def evidence(meta,pred,z,key,net):
    maps,profile=net.match(pred,key)
    local,whole=maps[0].float(),profile[0].float()
    h,mu,log=pred[:3]
    dist=[disagreement(z,m[:,0],s[:,0]) for m,s in zip(mu.split(12),log.split(12),strict=True)]
    error={k:torch.cat([e[k] for e in dist]) for k in dist[0]}
    ink=.33*error['ink']+.20*error['edge']+.18*error['path']+.12*error['extent']+.17*error['full']
    motion=.36*error['lift']+.08*error['turn']+.26*error['time']+.15*error['start']+.15*error['finish']
    return dict(local=local,global_=whole,all=local+whole,error=error,ink=ink,motion=motion,pred=pred,
                meta=meta,h=h[:,0],mu=mu[:,0],log=log[:,0],z=z)


class Reader(MotionReader):
    def __init__(self,name='atlas',file=None):
        super().__init__(name)
        if file is None:file=DEST/'field.pt'
        ck=parameters(file,'field27/1')
        path=DEST/'map-stats.pt'
        if ck['stats']!=digest(path.read_bytes()):
            raise ValueError('Wrong shared map data')
        self.field=Field(**ck['arch'])
        self.field.load_state_dict(ck['state'])
        self.field.requires_grad_(False).eval().cuda()
        self.map_stats=parameters(path,'maps27/1')['stats']
        self.sha=digest((self.sha+digest(file.read_bytes())).encode())
        self.field_signature=digest(file.read_bytes())

    @torch.inference_mode()
    def describe_maps(self,s):
        if hasattr(s,'maps27'):
            return s.maps27
        examples=s.examples
        assert len(examples)==len(s.labels)
        ok=[i for i,c in enumerate(s.labels) if c in self.map_stats]
        if not ok:
            return None
        ex=[examples[i] for i in ok]
        meta=torch.stack([self.map_stats[e.label] for e in ex]).cuda()
        photos=images(s)
        img=tensor(np.stack([photos[e.label] for e in ex]))[:,None]
        observed=capture(img,padded([e.lines for e in ex]) if s.online else None)
        z=normalize(observed,meta)
        v=self.field.layout(meta)
        online=torch.tensor([s.online],device=v.device)
        h=self.field.encode(z[None],v,online)
        s.maps27=self.field.remember(h,v,torch.ones(1,len(v),device=v.device,dtype=torch.bool))
        return s.maps27

    @torch.inference_mode()
    def field_forecast(self,styles,pool):
        if any(pool.char in s.labels for s in styles):
            raise ValueError('Independent reference samples required')
        bank=pool.bank
        x=capture(tensor(bank['images'])[:,None],tensor(bank['points']))
        meta=population(x[None],torch.ones((1,len(x)),device=x.device,dtype=torch.bool))[0]
        z=normalize(x,meta)
        net=self.field
        layout=net.layout(meta[None])
        key=net.candidates(z[:,None],layout)
        predictions=[]
        for st in styles:
            memory=self.describe_maps(st)
            if memory is None:return None
            predictions.append(net.decode(memory,layout))
        pred=tuple(torch.cat(col) for col in zip(*predictions,strict=True))
        return evidence(meta,pred,z,key,net)
