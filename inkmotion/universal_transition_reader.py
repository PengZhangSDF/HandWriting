# SPDX-License-Identifier: AGPL-3.0-only
"""Compare complete public routes under an anonymous collection of other glyphs."""
import numpy as np
import torch
from .universal import tensor
from .gesture_events import padded
from .universal_structure import roles
from .universal_transitions import Routes, description, visible, transitions, standard, codes, prior, STATIC, WINDOWS, CHANNELS


def relatives(c):
    op,names,_=roles(c)
    return {(op,i,name) for i,name in enumerate(names) if name not in '？?'}


class TransitionReader:
    def __init__(self,state):
        net=Routes(state['dim'])
        net.load_state_dict(state['state'])
        self.net=net.eval().requires_grad_(False).cuda()
        self.stats={}

    def candidates(self,c,bank):
        p=tensor(bank['points'])
        im=tensor(bank['images'])
        x=torch.cat([visible(im),transitions(p)],1)
        ok=torch.ones((1,len(p)),device=p.device,dtype=torch.bool)
        mu,sd=standard(x[None],ok)
        self.stats[c]=(mu[0],sd[0])
        count=codes(x)
        return ((x-mu)/sd).clamp(-3.5,3.5),count,prior(count[None],ok)

    def reference(self,model,examples,book):
        labels=[e.label for e in examples]
        for c in labels:
            if c not in self.stats:self.candidates(c,model.bank(c,book))
        mu,sd=[torch.stack(v) for v in zip(*(self.stats[c] for c in labels))]
        im=visible(tensor(np.stack([e.image for e in examples])))
        on=examples[0].lines is not None
        seq=transitions(padded([e.lines for e in examples])) if on else mu[:,STATIC:]
        z=(torch.cat([im,seq],1)-mu)/sd
        return dict(z=z.clamp(-3.5,3.5)[None],online=tensor([[float(on)]]),
            forms=tensor(np.stack([description(c) for c in labels]))[None],keys=[relatives(c) for c in labels])

    def predict(self,c,refs,data):
        z,count,hist=data
        kin=relatives(c)
        match=tensor([[bool(k&kin) for k in refs['keys']]])
        logits,routes,guess=self.net(refs['forms'],tensor(description(c))[None],refs['z'],
             refs['online'],match,torch.ones_like(match,dtype=torch.bool),hist)
        present=torch.bincount(count,minlength=hist.size(1))>0
        posterior=logits[0].masked_fill(~present,-1.e4).log_softmax(0)
        score=self.net.compare(routes,z[None])[0]
        return posterior,score,guess.view(WINDOWS,CHANNELS)

    def rank(self,c,episode,options,details):
        data=options['transitions']
        logp,score,guess=self.predict(c,episode['transitions'],data)
        z,count,hist=data
        # Factor the likelihood into (number of contacts) and (route given
        # number). Cancel the learned normalizer within each count. Never
        # reward a group merely for having more templates in the library.
        mass=score.new_zeros(len(logp))
        mass.scatter_add_(0,count,(score-score.max()).exp())
        size=torch.bincount(count,minlength=len(logp)).clamp_min(1)
        local=score-score.max()-(mass[count]/size[count]).clamp_min(1.e-12).log()
        details['ordered_routes']=dict(probabilities=logp.exp().tolist(),
             preferred=int(logp.argmax())+1,release_residual=guess[:,0].tolist())
        return logp[count]+local
