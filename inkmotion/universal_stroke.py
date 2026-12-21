# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-character event attention and endpoint-aware retrieval, no adaptation."""
from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
from .universal_relations import Relations,standard,photo_posterior
from .gesture_events import tensor,events,padded
from .universal import geo_torch
from handwriting.pen import pen_model as pm


def detached_features(img):
    """Observe white intervals on multiple scales, including narrow air gaps."""
    # Raster-connected islands are evidence of visible discontinuity, not of
    # stroke order. A crossing and an actual pen contact are separate targets.
    import cv2
    counts=[]
    for threshold in (48,110):
        fg=np.uint8(img>threshold)
        _,_,stats,_=cv2.connectedComponentsWithStats(fg,connectivity=8)
        counts.append((stats[1:,cv2.CC_STAT_AREA]>=2).sum())
    return counts


def terminals(p):
    """Measure protrusions of actual ends, not maxima inside a connecting arc."""
    xy=p[:,:,:2]
    t=p[:,:,2]
    down=t>0
    d=xy.roll(-1,1)-xy
    length=geo_torch(d)*down
    w=length/length.sum(1,keepdim=True).clamp_min(.1)
    mid=xy+.5*d
    center=(mid*w[:,:,None]).sum(1)
    std=((mid-center[:,None]).square()*w[:,:,None]).sum(1).sqrt().clamp_min(6.)
    dev=(xy-center[:,None])/std[:,None]
    start=(t!=0)&F.pad(t[:,:-1]<=0,(1,0),value=True)
    end=t<0
    both=(start|end)
    outgoing=d
    backward=-d.roll(1,1)
    direction=torch.where(start[:,:,None],-outgoing,-backward)
    align=(F.normalize(direction,dim=2)*F.normalize(dev,dim=2)).sum(2).clip(0,1)
    run=geo_torch(dev)*both*(.6+.4*align)
    ext=run.amax(1)
    internal=(geo_torch(dev)*down*(~both)).amax(1)
    span=torch.stack([(dev[:,:,0]*both).amax(1),(-dev[:,:,0]*both).amax(1),
                      (dev[:,:,1]*both).amax(1),(-dev[:,:,1]*both).amax(1)],1)
    return torch.cat([ext[:,None],internal[:,None],span],1)


class StrokeReader:
    def __init__(self,params,events_only=False):
        model=Relations(params['dim'])
        model.load_state_dict(params['state'])
        self.net=model.eval().requires_grad_(False).cuda()
        self.events_only=events_only
        self.cache={}

    def population(self,c,bank):
        if c not in self.cache:
            p=tensor(bank['points'])
            ev=events(c,p)
            x,mu,sd=standard(c,ev)
            z=None if self.events_only else terminals(p)
            islands=None if self.events_only else tensor([detached_features(im) for im in bank['images']])
            self.cache[c]=dict(x=x,mu=mu,sd=sd,events=ev,ends=z,islands=islands)
        return self.cache[c]

    def context(self,refs,model,book):
        values,features,reach,gaps=[],[],[],[]
        for ex in refs:
            bank=model.bank(ex.label,book)
            pool=self.population(ex.label,bank)
            z=pool['ends']
            if ex.lines is None:
                img=tensor(ex.image[None,None])/255.
                atlas=tensor(bank['images'][:,None])/255.
                e=photo_posterior(img,atlas,pool['events'])[0]
                if not self.events_only:
                    end=photo_posterior(img,atlas,z)[0]
            else:
                p=padded([ex.lines])
                e=events(ex.label,p)[0]
                if not self.events_only:
                    end=terminals(p)[0]
            if not self.events_only:
                reach.append((end-z.mean(0))/z.std(0).clamp_min(.17))
                observed=tensor(detached_features(ex.image))
                islands=pool['islands']
                gaps.append((observed-islands.mean(0))/islands.std(0).clamp_min(.7))
            y=((e-pool['mu'])/pool['sd']).clamp(-2.8,2.8)
            features.append(pool['x'])
            values.append(torch.stack([y,torch.full_like(y,float(ex.lines is not None))],1))
        if self.events_only:
            return dict(events=torch.cat(values),keys=torch.cat(features))
        return dict(events=torch.cat(values),keys=torch.cat(features),
                    strokes=torch.stack(reach).clamp(-2.8,2.8).mean(0),
                    islands=torch.stack(gaps).clamp(-2.8,2.8).mean(0))

    def infer(self,c,style,options,details,events_only=False):
        pool=self.population(c,options['bank'])
        x=style['keys']
        mask=torch.ones(1,len(x),dtype=torch.bool,device=x.device)
        delta=self.net(x[None],style['events'][None],mask,pool['x'][None])[0]
        mu,sd=pool['mu'],pool['sd']
        target=(mu+delta.clip(-2.5,2.5)*sd).clamp(0,1)
        e=pool['events']
        n=len(pm.shape(c))
        # Weighted disagreement on actual boundaries, not a single scalar
        # reflecting the total number of links in the character.
        loss=(e[:,:n]-target[:n]).abs().mean(1)
        if n>1:
            active=e[:,n:2*n-1]
            prob=target[n:2*n-1]
            extra=(1-prob)*active
            lost=prob*(1-active)
            loss=loss+(extra+lost).sum(1)/max(1.,(n/4)**.6)
        if n>2:
            loss=loss+.65*(e[:,2*n-1:]-target[2*n-1:]).abs().mean(1)
        details.update(predicted_coverage=target[:n].tolist(),
                       predicted_same_contact=target[n:2*n-1].tolist(),
                       predicted_spanning_contact=target[2*n-1:].tolist())
        if events_only:
            return loss
        end=pool['ends']
        shape=(end-end.mean(0))/end.std(0).clamp_min(.17)
        mismatch=(shape-style['strokes']).abs()
        penalty=.44*mismatch[:,0]+.20*mismatch[:,1]+.18*mismatch[:,2:].mean(1)
        separate=pool['islands']
        gap=(separate-separate.mean(0))/separate.std(0).clamp_min(.7)
        gapcost=(gap-style['islands']).abs().mean(1)
        details.update(inferred_terminal_reach=style['strokes'].tolist())
        return 1.48*loss+penalty+.58*gapcost
