# SPDX-License-Identifier: AGPL-3.0-only
"""Label-free motion forecast for public candidate paths."""
from __future__ import annotations
import torch
from .habits27 import document
from .habit_net27 import Habit
from .drawing27 import Painter
from .reader27 import DEST,parameters,digest
from .maps27 import normalize,population
from .gesture_events import padded
from .universal import tensor


class HabitReader(Painter):
    def __init__(self,name='atlas'):
        super().__init__(name)
        path=DEST/'habit.pt'
        ck=parameters(path,'habit27/1')
        if ck['stats']!=digest((DEST/'habit-stats.pt').read_bytes()):raise ValueError('Wrong gesture summaries')
        self.habit=Habit().cuda()
        self.habit.load_state_dict(ck['state'])
        self.habit.requires_grad_(False).eval()
        self.habit.sha=digest(path.read_bytes())
        self.sha=digest((self.sha+self.habit.sha).encode())
        self.habit_stats=parameters(DEST/'habit-stats.pt','habits27/1')['stats']

    def observation(self,style):
        if not style.online:raise ValueError('Physical gestures require a trace')
        if hasattr(style,'habit27'):return style.habit27
        selected=[e for e in style.examples if e.label in self.habit_stats]
        if not selected:return None
        meta=torch.stack([self.habit_stats[e.label] for e in selected]).cuda()
        x=padded([e.lines for e in selected])
        z=normalize(document(x),meta)
        frame=self.habit.frame(meta)
        obs=self.habit.encode(z[None],frame)
        ok=torch.ones((1,len(x)),device=x.device,dtype=torch.bool)
        style.habit27=self.habit.remember(obs,frame,ok)
        return style.habit27

    @torch.inference_mode()
    def forecast(self,styles,pool):
        if any(pool.char in st.labels for st in styles):
            raise ValueError('Independent references required')
        if not styles[0].online:return None
        x=tensor(pool.bank['points'])
        measurement=document(x)
        meta=population(measurement[None],torch.ones((1,len(x)),device=x.device,dtype=torch.bool))[0]
        vals=normalize(measurement,meta)
        base=self.habit.frame(meta[None])
        answers=[]
        for st in styles:
            keys=self.observation(st)
            if keys is None:return None
            answers.append(self.habit.ask(base,keys))
        output=tuple(torch.cat(a) for a in zip(*answers,strict=True))
        bank=self.habit.candidates(vals[:,None],base)
        logits=self.habit.compare(output,bank)
        return dict(meta=meta,levels=measurement,z=vals,pred=output,base=base,logits=logits)


def compare(model,report,w=None,p=None,i=None):
    if p is None:
        x=report['z']
        pred=report['pred']
        a,b,c=report['logits']
    else:
        pred=tuple(t[i:i+1] for t in report['pred'])
        x=normalize(document(p),report['meta'])
        bank=model.habit.candidates(x[:,None],report['base'])
        a,b,c=model.habit.compare(pred,bank)
    mean,scale=[t[:,0] for t in pred[:2]]
    if w is not None:
        nearby=(w@report['z'].flatten(1)).reshape_as(mean)
        mean=.70*mean+.30*nearby
    result=[]
    for mu,s in zip(mean.split(6),scale.split(6),strict=True):
        t=x[None]-mu[:,None]
        z=(t*(-s[:,None]).exp()).abs()
        reward=x[None]*mu[:,None]*(-s[:,None]).exp()
        fit=.53*reward-.71*torch.where(z<1.,z.square()*.5,z-.5)
        contact=fit[:,:,:,:18].mean((2,3))
        body=fit[:,:,:14,36:51].mean((2,3))
        axis=fit[:,:,:,51:83].mean((2,3))
        tail=fit[:,:,14:16].mean((2,3))
        other=fit[:,:,:,:].mean((2,3))
        result.append((contact,body,axis,tail,other))
    contact,body,axis,tail,global_=[torch.cat(u) for u in zip(*result,strict=True)]
    style=a[0]+b[0]+c[0]*.29
    return dict(style=style,base=b[0],local=a[0],terminal=c[0],physical=contact,
                body=body,axis=axis,ends=tail,fit=global_)
