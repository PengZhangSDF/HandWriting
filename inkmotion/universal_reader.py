# SPDX-License-Identifier: AGPL-3.0-only
"""Anonymous motion-based decoding. Never bend or add a connection to a sample."""
from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
from .universal import tensor
from .universal_evidence import Evidence, kin, typography
from .universal_path import movement,observe,optical,norm_stats,VISION,TRAJECTORY
from .gesture_events import padded


class MotionReader:
    def __init__(self,state):
        net=Evidence(state['dim'])
        net.load_state_dict(state['state'])
        self.net=net.eval().requires_grad_(False).cuda()
        self.cache={}

    def population(self,c,bank,query=False):
        if c not in self.cache or (query and 'actual' not in self.cache[c]):
            image=tensor(bank['images'])[:,None]/255.
            v=observe(image,tensor(bank['points']))
            mu,sd=norm_stats(v)
            body=dict(mu=mu,sd=sd)
            if query:
                body['actual']=((v-mu)/sd).clamp(-3.5,3.5)
            self.cache[c]=body
        return self.cache[c]

    def reference(self,model,book,examples):
        signs=[]
        for ex in examples:
            if ex.label not in self.cache:
                self.population(ex.label,model.bank(ex.label,book))
            signs.append(self.cache[ex.label])
        images=tensor(np.stack([ex.image for ex in examples]))[:,None]/255.
        shape=optical(images)
        online=examples[0].lines is not None
        timing=movement(padded([e.lines for e in examples])) if online else None
        values=torch.cat([shape,timing],1) if online else F.pad(shape,(0,TRAJECTORY))
        mu,sd=[torch.stack([s[k] for s in signs]) for k in ('mu','sd')]
        normalized=((values-mu)/sd).clamp(-3.5,3.5)
        if not online:
            normalized[:,VISION:]=0.
        return dict(signs=normalized[None],structure=tensor(np.stack([typography(e.label) for e in examples]))[None],
                    relatives=[kin(e.label) for e in examples],mode=shape.new_tensor([[float(online)]]))

    def infer(self,c,style,options,events,similarity,details):
        ref=style['motion']
        pool=self.population(c,options['bank'],query=True)
        same=kin(c)
        pairs=tensor([[bool(same & k) for k in ref['relatives']]])
        valid=torch.ones_like(pairs,dtype=torch.bool)
        mu,s=self.net(ref['signs'],ref['structure'],tensor(typography(c))[None],pairs,valid,ref['mode'])
        pred=pool['mu']+mu[0]*pool['sd']
        actual=pool['actual']
        z=(actual-mu)*(-s).exp()
        loss=2.5*torch.log1p(z.square()/4)
        # Aggregate by families of measurements. Adjacent direction bins are
        # correlated, so a histogram counts as one observation, not eight.
        mass=loss[:,:24].reshape(-1,4,6).mean(2).sum(1)
        breaks=loss[:,24:28].view(-1,2,2).mean(1).sum(1)+loss[:,28:31].mean(1)
        motion=loss[:,VISION:]
        count=motion[:,0]+motion[:,1]
        if 'chains' in style:
            # The histogram already accounts for contact count. A second
            # central-tendency term would suppress rarer connected variants.
            count=motion[:,1]
        reach=motion[:,2:4].mean(1)+motion[:,4:12].mean(1)
        scales=motion[:,12:].reshape(-1,2,21)
        turns=scales[:,:,:5].mean(2).sum(1)
        long=scales[:,:,5:].reshape(-1,2,2,8).mean(3).sum((1,2))
        # The temperature is the one learned against same-glyph alternatives.
        affinity=15*similarity
        energy=mass+breaks+count+reach+turns+long
        score=affinity-energy-events
        if 'capture_scores' in options:
            options['capture_scores'](score)
        if 'route_score' in options:
            score=options['route_score'](score)
        ix=int(score.argmax())
        details.update(expected_contacts=float(pred[VISION].clamp_min(1)),
                       expected_pen_down_length=float(pred[VISION+1].clamp_min(0)),
                       expected_terminal_projection=pred[VISION+4:VISION+12].tolist(),
                       expected_turn_evidence=pred[VISION+13:VISION+16].tolist(),
                       observed_turn_evidence=(pool['mu']+actual[ix]*pool['sd'])[VISION+13:VISION+16].tolist(),
                       unchanged_contact_topology=True)
        if not torch.isfinite(score).all():
            raise ValueError('Nonfinite motion likelihood')
        return ix
