# SPDX-License-Identifier: AGPL-3.0-only
"""Compare a conditional writing distribution with the same-glyph population."""
import numpy as np
import torch
from .universal import tensor
from .universal_reach import visible,directed,normalize,VISIBLE,DYNAMIC
from .universal_reach_transfer import ReachTransfer,descriptors,combine,PHOTO
from .universal_marks import marks,normalized
from .gesture_events import padded
from .geometry import center


class ReachReader:
    def __init__(self,state):
        net=ReachTransfer(state['dim'])
        net.load_state_dict(state['state'])
        self.net=net.eval().requires_grad_(False).cuda()
        self.stats={}

    def candidates(self,c,bank):
        images=tensor(bank['images'])
        p=tensor(bank['points'])
        base=torch.cat([visible(images),directed(p)],1)
        x,mu,sd=normalize(base)
        y,a,b=normalized(marks(c,images,p))
        self.stats[c]=(combine(mu,a),combine(sd,b),tensor(descriptors([c])[0]))
        return combine(x,y)

    def reference(self,model,book,examples):
        online=examples[0].lines is not None
        images=tensor(np.stack([e.image for e in examples]))
        points=padded([e.lines for e in examples]) if online else None
        optic=visible(images)
        obs=[]
        content=[]
        if online:
            motion=directed(points)
        for i,e in enumerate(examples):
            if e.label not in self.stats:
                self.candidates(e.label,model.bank(e.label,book))
            mu,sd,desc=self.stats[e.label]
            y=marks(e.label,images[i:i+1],points[i:i+1] if online else None)[0]
            if online:
                x=combine(torch.cat([optic[i],motion[i]]),y)
            else:
                x=torch.cat([optic[i],y,mu[PHOTO:]])
            obs.append(((x-mu)/sd).clamp(-4.,4.))
            content.append(desc)
        return dict(x=torch.stack(obs)[None],geometry=torch.stack(content)[None],
                    mode=images.new_tensor([float(online)]))

    def extent(self,c,style,details):
        x=style['x']
        valid=torch.ones(x.shape[:2],dtype=torch.bool,device=x.device)
        value=self.net(x,style['geometry'],self.stats[c][2][None],valid,style['mode'])[2][0]
        if not torch.isfinite(value) or value<=0:
            raise ValueError('Invalid extent')
        details['estimated_extent']=float(value)

    def infer(self,c,style,options,details):
        x=style['x']
        mu,sd,query=self.stats[c]
        valid=torch.ones(x.shape[:2],dtype=torch.bool,device=x.device)
        mean,spread,extent=self.net(x,style['geometry'],query[None],valid,style['mode'])
        actual=options['reach']
        # Likelihood ratio, so common shapes do not automatically win over
        # individual long runs. Correlated direction bins count as a family.
        centered=actual-actual.mean(0)
        def cost(z):
            return 1.8*torch.log1p(z.square()/4)
        # Compare with an unconditioned reference using the same dispersion,
        # avoiding a spurious preference for rare shapes when log-scales differ.
        prior=cost(centered*(-spread).exp())
        informed=cost((actual-mean)*(-spread).exp())
        relative=prior-informed
        def groups(v):
            return v.reshape(len(v),-1,8).mean(2).sum(1)
        body=groups(relative[:,:48])
        gaps=relative[:,48:VISIBLE].reshape(-1,2,3).mean(1).sum(1)
        missing=relative[:,VISIBLE:PHOTO].reshape(-1,2,4).mean(1).sum(1)
        reach=groups(relative[:,PHOTO:PHOTO+48])
        events=relative[:,PHOTO+48:PHOTO+DYNAMIC]
        count=events[:,:2].sum(1)
        turn=events[:,2:].reshape(-1,2,2).mean(1).sum(1)
        contacts=relative[:,PHOTO+DYNAMIC:].reshape(-1,4,2).mean(2).sum(1)
        score=body+gaps+missing+reach+count+turn+contacts
        if not torch.isfinite(score).all() or not torch.isfinite(extent).all():
            raise ValueError('Nonfinite projection evidence')
        target=mu+sd*mean[0]
        details.update(inferred_directional_tip=target[40:48].tolist(),
                       predicted_ink_support=target[VISIBLE:PHOTO].tolist(),
                       inferred_short_contacts=target[-8:-6].tolist(),
                       inferred_turns=target[-4:].tolist(),estimated_extent=float(extent[0]),
                       reach_score_range=[float(score.min()),float(score.max())])
        return score-score.mean()

    @staticmethod
    def place(raw,details):
        # One isotropic factor per glyph. No new joints, warping or terminal edits.
        lines=center(raw,min(86.,max(1.,68.*details['estimated_extent'])))
        details.update(output_span=np.ptp(np.vstack(lines),axis=0).tolist(),
                       retained_contacts=len(lines))
        return lines
