# SPDX-License-Identifier: AGPL-3.0-only
"""Use predicted stroke neighbourhoods in the selection of intact public paths."""
import numpy as np
import torch
from .universal_stroke_context import layout, sample, raster, standard, StrokeContext
from .gesture_events import padded


def projection(x):
    """Whiten overlapping measurements with a regularized empirical covariance."""
    x=x.flatten(1)
    x=x-x.mean(0)
    cov=x.T@x/max(len(x),1)
    # A prior of one marginal noise variance regularizes redundant sites.
    cov.diagonal().add_(1)
    return torch.linalg.solve(cov,x.T).T


class ContextReader:
    def __init__(self,state):
        net=StrokeContext(state['dim'])
        net.load_state_dict(state['state'])
        self.net=net.eval().requires_grad_(False).cuda()
        self.norms={}

    def population(self,c,bank):
        im=torch.as_tensor(bank['images'],device='cuda')
        p=torch.as_tensor(bank['points'],device='cuda',dtype=torch.float32)
        x=sample(c,raster(im,p))
        mean,sd=standard(x)
        self.norms[c]=(mean,sd)
        return ((x-mean)/sd).clamp(-3,3)

    def candidates(self,c,bank):
        return projection(self.population(c,bank))

    def reference(self,model,examples,book):
        online=examples[0].lines is not None
        im=torch.as_tensor(np.stack([r.image for r in examples]),device='cuda')
        p=padded([r.lines for r in examples]) if online else None
        fields=raster(im,p)
        keys=[]
        values=[]
        for i,e in enumerate(examples):
            c=e.label
            if c not in self.norms:self.population(c,model.bank(c,book))
            mu,sd=self.norms[c]
            keys.append(layout(c)[1])
            values.append(((sample(c,fields[i:i+1])[0]-mu)/sd).clamp(-3,3))
        return (torch.as_tensor(np.vstack(keys),device='cuda')[None],torch.cat(values)[None],
                fields.new_tensor([[float(online)]]))

    def score(self,c,memory,projection_matrix,extra):
        keys,x,mode=memory
        query=torch.as_tensor(layout(c)[1],device=keys.device)[None]
        # Condition on anonymous observations, then remove the response to an
        # average hand with identical reference text and sensor availability.
        valid=torch.ones(2,x.size(1),device=keys.device,dtype=torch.bool)
        a,b=self.net(keys.expand(2,-1,-1),torch.cat([x,torch.zeros_like(x)]),valid,
                     query.expand(2,-1,-1),mode.expand(2,1))
        gain=projection_matrix@(a-b).flatten()
        extra['stroke_context']=dict(support_strokes=x.size(1),query_strokes=len(a),
            sites=len(a)*3,deviations=(a-b).view(len(a),3,-1).tolist(),
            log_odds_range=[float(gain.min()),float(gain.max())])
        return gain
