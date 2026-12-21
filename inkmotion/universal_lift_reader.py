# SPDX-License-Identifier: AGPL-3.0-only
"""Project the ordinal reader's evidence onto the unseen query distribution."""
import torch
import numpy as np
from .universal_lift_posterior import Lifts, histogram, cdf_grid
from .universal_analogy_reader import division, boundary
from .universal import tensor


class LiftReader:
    def __init__(self,state):
        model=Lifts()
        model.load_state_dict(state)
        self.model=model.eval().requires_grad_(False).cuda()
        self.shared={}
        self.calibrations={}

    def stats(self,c,bank):
        counts=(tensor(bank['points'])[:,:,2]<0).sum(1)[None]
        hist=histogram(counts,counts>0)[0]
        mean=tensor(bank['images']).mean(0)
        self.shared[c]=(hist,mean)
        return hist,mean

    def observe(self,examples,hist,mean):
        im=tensor(np.stack([e.image for e in examples]))[:,None]/255.
        # Marginalize over exposure instead of choosing a stroke width that
        # favours a particular interpretation.
        views=[im,im.pow(.72),im.pow(1.45)]
        pred=torch.stack([self.model(v,mean[:,None]/255.,hist) for v in views])
        prob=pred.masked_fill(hist[None]==0,-1.e4).softmax(2).mean(0)
        weights=cdf_grid(hist)
        r=((prob/hist.clamp_min(.0001))[:,:,None]*weights).sum(1)
        return prob,r/r.sum(1,keepdim=True).clamp_min(.01)

    def reference(self,model,refs,book):
        from .universal_photo_peers import groups,evidence,calibration,descriptors
        from .universal_envelope import strokes_in_photo
        from .universal import Example,trace_image
        labels=[c for c in groups(refs) if c in book.spans]
        if not labels:return {}
        samples=[]
        space=[]
        islands=[]
        visible=[]
        for c in labels:
            axis,mid,_=division(c)
            if c not in self.calibrations:
                bank=model.bank(c,book)
                self.stats(c,bank)
                self.calibrations[c]=calibration(bank,axis)
            e=refs[c]
            # Compare topology at the width of public training traces.
            # The unmodified image is used to measure physical boundaries.
            paths=strokes_in_photo(e)
            samples.append(Example(c,trace_image(paths)) if paths else e)
            visible.append(descriptors(e.full_photo if e.full_photo is not None else
                                       np.repeat(np.repeat(e.image,2,axis=0),2,axis=1),axis))
            space.append(bool(boundary(e,axis,mid)))
            islands.append(int(evidence(e.image,axis)[0]))
        hist,mean=[torch.stack(x) for x in zip(*(self.shared[c] for c in labels))]
        prob,ranks=self.observe(samples,hist,mean)
        return dict(labels=labels,ranks=ranks,hist=hist,prob=prob,space=space,islands=islands,
                    visible=visible,tables=[self.calibrations[c] for c in labels])
