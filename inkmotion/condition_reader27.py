# SPDX-License-Identifier: AGPL-3.0-only
"""Adjust expectations for a genuine lift, a continuous turn, or a short dot."""
from __future__ import annotations
import torch
from torch.nn import functional as F
from .reader27 import DEST,parameters,digest
from .habit_reader27 import HabitReader
from .conditional27 import Proportions,pattern,signs
from .local27 import descriptor,segments,normalize
from .contour27 import smooth
from .warp26 import annotations


class EventReader(HabitReader):
    def __init__(self,name='atlas'):
        super().__init__(name)
        path=DEST/'conditional.pt'
        ck=parameters(path,'conditional27/1')
        if ck['gesture']!=digest((DEST/'gesture.pt').read_bytes()):
            raise ValueError('Wrong part reader')
        self.conditional=Proportions()
        self.conditional.load_state_dict(ck['state'])
        self.conditional.eval().requires_grad_(False).cuda()
        self.sha=digest((self.sha+digest(path.read_bytes())).encode())

    @torch.inference_mode()
    def read_pieces(self,styles,pool):
        result=super().read_pieces(styles,pool)
        if result is None:return None
        q,_=descriptor(pool.char,result['frame'])
        meta=self.pieces.features(q)
        h,mu,log,contact=[result[k].transpose(0,1) for k in ('hidden','mu','sd','contacts')]
        base,context=self.conditional.context(meta,h,mu,log,contact.logit(eps=1.e-6))
        result['choices']=torch.stack([base,context],2).transpose(0,1)
        result['early']=result['mu']
        return result


def distributions(net,desc,measured,j=None):
    features=desc['choices']
    if j is not None:
        features=features[j:j+1].expand(len(measured),-1,-1,-1)
    h=features.transpose(1,2)
    kind=pattern(measured)[:,None].expand(-1,2,-1)
    arrows=signs(measured)[:,None].expand(-1,2,-1,-1)
    est,sd,ang=net.predict(h,kind,arrows)
    likelihood=net.check(h).log_softmax(-1).gather(-1,kind[...,None])[...,0]
    slope=ang.log_softmax(-1).gather(-1,arrows[...,None])[...,0].mean(-1)
    return est,sd,likelihood,slope


def scores(net,desc,measures,j):
    """Score changes against both the public norm and the shared forecast."""
    y,_,_,ok=measures
    est,sd,logprob,angles=distributions(net,desc,y,j)
    n=desc['n']
    z=normalize(y,desc['frame'])
    delta=(z[:,None]-est)*(-sd*.86).exp()
    likelihood=-F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none',beta=.96)-.69*sd
    geom=likelihood[:,:,:,:14].mean(-1)
    fine=likelihood[:,:,:,32:].mean(-1)
    shape=.73*geom+.27*fine
    a,b=desc['layout'].T
    weight=(.21+.79*(b-a==1))*(1.+.41*(a==0)+.54*(b==n))
    power=weight*ok*(.58+.42*y[:,:,21].clamp(0.,1.))
    def summarize(s):
        diff=(s[:,1]-s[:,0]).clamp(-1.75,1.75)
        return ((diff*power).sum(1)/power.sum(1).clamp_min(.1),
                (s[:,1].clamp_min(-5.)*power).sum(1)/power.sum(1).clamp_min(.1))
    mark,prob=summarize(logprob)
    angle,turn=summarize(angles)
    own,prior=summarize(shape)
    return torch.stack([mark,prob,angle,turn,own,prior],1)


def expected(net,desc,y,power=1.46):
    estimate,log,events,arrows=distributions(net,desc,y)
    base,forecast=estimate.unbind(1)
    # Retain a fraction of the cross-character population correction. A
    # nonzero population shift here often reflects grouping by contact.
    mu,sd=desc['frame'].chunk(2,1)
    inferred=(desc['estimate']-mu)/sd
    residual=inferred-desc['early']
    target=base+power*(forecast-base)+.55*residual
    value=mu+sd*target.clamp(-2.74,2.74)
    trust=(1.04-.67*log[:,1,:,:14].exp().mean(-1)).clamp(.12,.89)
    return value,trust


def adjust(c,p,net,desc,amount=.85,power=1.51):
    if desc is None or desc['n']<2:return p
    y,start,stop,valid=segments(c,p)
    estimate,belief=expected(net,desc,y,power)
    xy,live,enter,leave,length,u,v,arc,left,right,part,time,total=annotations(p)
    m=desc['n']
    a,b=desc['layout'].T
    count=b-a
    head=(a==0)
    tail=(b==m)
    singles=count==1
    area=(head|tail)
    width=y[:,:,2:4]*48
    span=estimate[:,:,2:4]*48
    centre=y[:,:,:2]*36
    offset=(estimate[:,:,:2]*36-centre).clamp(-9.,9.)
    scale=((span-width)/(width+3.)).clamp(-.45,.54)
    # Do not shrink a passing stroke into a point if that mark didn't
    # begin and end at actual releases.
    y0,y1=y[:,:,4:6]*36,y[:,:,6:8]*36
    t0,t1=estimate[:,:,4:6]*36,estimate[:,:,6:8]*36
    align=F.cosine_similarity(y1-y0,t1-t0,dim=2).clamp(0,1)
    straight=((y1-y0).norm(dim=2)/(y[:,:,18]*75).clamp_min(1.)).clamp(0,1)
    motion=(align*straight)**1.4
    closed=enter.gather(1,start)&leave.gather(1,stop)&(part.gather(1,start)==part.gather(1,stop))
    index=torch.arange(p.size(1),device=p.device)
    within=(index>=start[:,:,None])&(index<=stop[:,:,None])&live[:,None]
    cover=offset[:,:,None]+scale[:,:,None]*(xy[:,None]-centre[:,:,None])
    begin=arc.gather(1,start)
    end=arc.gather(1,stop)
    along=((arc[:,None]-begin[:,:,None])/(end-begin).clamp_min(1.)[:,:,None]).clamp(.0,1.)
    chord=torch.lerp((t0-y0)[:,:,None,:],(t1-y1)[:,:,None,:],along[...,None])
    mixing=(.57*motion+.24*closed)*singles
    move=torch.lerp(cover,chord,mixing[:,:,None,None])
    mask=valid&(start<stop)&(count<m)&(y[:,:,18]>.036)
    quality=(y[:,:,21]+.18).clamp(.1,1.)
    strength=mask*quality*belief*(.43+1.41*singles+.46*area+.91*closed)
    weight=within*strength[...,None]
    shift=(move.clamp(-9.,9.)*weight[...,None]).sum(1)/(weight.sum(1)[...,None]+.52)
    return smooth(p,shift*amount)
