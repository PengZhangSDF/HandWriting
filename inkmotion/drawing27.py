# SPDX-License-Identifier: AGPL-3.0-only
"""Visual forecast and bounded adjustment of OUTPUT COORDINATES only.

The integrator is a deterministic deformation of a printed glyph. The
fixed energy and constraints are shared by everyone. All model outputs
are detached before differentiating with respect to paper coordinates.
No gradient reaches any reference, model tensor, or persistent cache.
"""
from __future__ import annotations
import torch
from torch.nn import functional as F
from .local27 import LocalReader
from .reader27 import parameters,DEST,digest
from .visual27 import Completion,maps,target_ink,compare
from .warp26 import annotations
from .splice27 import centered
from .universal import tensor


class Painter(LocalReader):
    def __init__(self,name='atlas'):
        super().__init__(name)
        file=DEST/'visual.pt'
        ck=parameters(file,'visual27/1')
        if ck['field']!=self.field_signature:raise ValueError('Wrong map predictor')
        self.visual=Completion()
        self.visual.load_state_dict(ck['state'])
        self.visual.eval().requires_grad_(False).cuda()
        self.sha=digest((self.sha+digest(file.read_bytes())).encode())

    @torch.inference_mode()
    def predict_ink(self,pool,f,prior):
        field=target_ink(tensor(pool.bank['points']))
        v=torch.cat([f['h'],f['mu'],f['log']],-1)
        mean=field.mean(0,keepdim=True)
        sd=field.std(0,unbiased=False,keepdim=True)
        estimate=self.visual(v[:,None],mean,sd)[:,0]
        nearby=(prior@field.flatten(1)).reshape_as(estimate)
        return dict(estimate=estimate,nearby=nearby,base=mean,actual=field)


def metric(x,goal,profile='balance'):
    wt={'balance':[1.45,1.02,1.03,.29,.30,.19,.11,.70],
        'motion':[.92,.79,1.04,.68,.76,.36,.24,.5],
        'detail':[1.72,1.12,1.22,.20,.24,.23,.11,.6],
        'ink':[2.05,1.15,.80,.12,.15,.12,.03,.65]}
    a=compare(x,goal)
    w=a.new_tensor(wt[profile])
    return a@w/w.sum()


def guide(ink,nearness=.33,contrast=.12):
    y=ink['estimate']*(1-nearness)+ink['nearby']*nearness
    return ((1+contrast)*y-contrast*ink['base']).clamp_min(0.)


def regularity(p):
    xy,ok,enter,leave,length,u,v,arc,left,right,part,time,total=annotations(p)
    n=p.size(1)
    same=p[:,:-1,2]>0
    eye=torch.eye(n,device=p.device)
    diff=torch.diff(eye,dim=0)
    # A single displacement around a bend, with extra freedom at a physical lift.
    strength=(15./(length[:,:-1].square()+4))*same
    smooth=diff.T@(strength[:,:,None]*diff)
    d=torch.diff(diff[None]/length[:,:-1,None].clamp_min(1.7),dim=1)
    keep=(u*v).sum(2)[:,1:-1].relu()
    penalty=(2.+73.*keep.square())*(same[:,1:]&same[:,:-1])
    smooth=smooth+d.transpose(1,2)@(penalty[:,:,None]*d)
    gap=torch.cdist(xy,xy)
    close=.54*torch.exp(-gap.square()/32)*ok[:,:,None]*ok[:,None]
    medium=.037*torch.exp(-gap.square()/245)*ok[:,:,None]*ok[:,None]
    link=close+medium
    matrix=eye+smooth+torch.diag_embed(link.sum(2))-link
    return torch.linalg.inv(matrix),ok,length,u,v


def elastic(x,ok,length,u,v):
    t=x[:,:,2]
    pos=x[:,:,:2]
    next_=(pos.roll(-1,1)-pos)*(t>0)[...,None]
    d=next_.norm(dim=2)
    vector=F.normalize(next_,dim=2,eps=.08)
    prev=F.pad(vector[:,:-1],(0,0,1,0))
    dot=(prev*vector-u*v).sum(2)
    # Distortion of stroke length, orientation and curvature. Long strokes
    # tolerate an extension without creating a new bend in the middle.
    tension=((d-length)/(length+3.)).square()
    tilt=(vector-u).square().sum(2)*length/(length+1.)
    count=ok.sum(1).clamp_min(1.)
    return ((.16*tension+.072*tilt+.25*dot.square())*ok).sum(1)/count


def drift(path,goal,steps=12,amplitude=1.,profile='balance',intermediate=False):
    # Bounded updates on independent polylines, no training optimizer or
    # parameter state. The context is always an image forecast, never a query image.
    if steps<1:return path
    with torch.inference_mode(False),torch.enable_grad():
        p=path.detach().clone()
        forecast=goal.detach().clone()
        inverse,ok,length,u,v=regularity(p)
        zero=torch.zeros_like(p[:,:,:2])
        displacement=zero.clone()
        history=[]
        previous=zero
        for j in range(steps):
            move=displacement.detach().requires_grad_(True)
            out=centered(torch.cat([p[:,:,:2]+move,p[:,:,2:]],2))
            contour=metric(maps(out),forecast,profile)
            # Correlated shifts act almost rigidly on a narrow box.
            amp=(move.square().sum((1,2))/ok.sum(1).clamp_min(1.))
            energy=contour-.52*elastic(out,ok,length,u,v)-amp*.00056
            gradient,=torch.autograd.grad(energy.sum(),(move,))
            smooth=inverse@gradient
            # The update is independent of the other examples in this batch.
            norm=(smooth.square().sum((1,2))/ok.sum(1).clamp_min(1.)).sqrt()
            factor=(1.-.78*(j/max(1,steps-1)))*amplitude
            step=smooth/(norm[:,None,None]+.00041)
            step=step/(1.+step.norm(dim=2,keepdim=True)*.21)
            change=step*.77*factor+.24*previous
            previous=change
            delta=move.detach()+change
            delta=.84*delta+.16*(inverse@delta)
            displacement=delta*(6.7/delta.norm(dim=2,keepdim=True).clamp_min(6.7))*ok[...,None]
            if intermediate:history.append(centered(torch.cat([p[:,:,:2]+displacement,p[:,:,2:]],2)).detach())
        value=centered(torch.cat([p[:,:,:2]+displacement,p[:,:,2:]],2)).detach()
        if not torch.equal(value[:,:,2],p[:,:,2]) or not torch.isfinite(value).all():
            raise ValueError('Invalid output displacement')
        return history if intermediate else value
