# SPDX-License-Identifier: AGPL-3.0-only
"""Predict whole contact classes before comparing free-form stroke paths."""
import numpy as np
import torch
from .universal import tensor
from .universal_chains import Distribution,standard,PHOTO,COUNT,descriptors
from .universal_runs import visual,long_runs,record
from .universal_structure import roles
from .gesture_events import padded


def whitespace(images):
    """Measure sparse internal channels in horizontal and vertical projection.

    Each interval needs ink on both sides. Intervals left by a missing half
    are background and cannot receive credit as extra component spacing.
    """
    x=images.float()
    values=[]
    for profile in (x.sum(1),x.sum(2)):
        prob=profile/profile.sum(1,keepdim=True).clamp_min(.01)
        middle=prob.cumsum(1)-.5*prob
        interior=(middle>.15)&(middle<.85)
        emptiness=(-prob*72).exp()*interior
        run=torch.arange(x.size(2),device=x.device)[None]+1
        space=run-(run*(emptiness<.5)).cummax(1).values
        values.extend([emptiness.sum(1),space.amax(1).float()])
    return torch.stack(values,1)


def allocate(prob):
    """Softly match each character to the predicted mixture for the passage.

    Sorted aggregate quantiles span rare and frequent styles. This matching
    uses no target examples or identities. It never adds a stroke to a glyph.
    """
    if len(prob)<=1:
        return [None]*len(prob)
    from scipy.optimize import linear_sum_assignment
    prob=prob.astype(float)
    prob/=prob.sum(1,keepdims=True)
    db=np.arange(prob.shape[1])
    slots=np.searchsorted(prob.sum(0).cumsum(),np.arange(len(prob))+.5)
    # Neighbouring counts are admissible when a class has no viable writing.
    weight=np.exp(-np.abs(db[:,None]-slots[None,:]))
    cost=-np.log((prob@weight).clip(1.e-12))
    row,col=linear_sum_assignment(cost)
    result=np.empty(len(row),int)
    result[row]=slots[col]
    return result.tolist()


class ChainReader:
    def __init__(self,state):
        net=Distribution(state['dim'])
        net.load_state_dict(state['state'])
        self.net=net.eval().requires_grad_(False).cuda()
        self.cache={}

    def candidates(self,c,bank):
        image=tensor(bank['images'])
        x=record(c,image,tensor(bank['points']))
        _,mu,sd,idx,prior=standard(x[None],torch.ones((1,len(x)),device=x.device,dtype=torch.bool))
        gap=whitespace(image)
        typical=gap.mean(0)
        spread=gap.std(0,unbiased=False).clamp_min(.65)
        self.cache[c]=(mu[0],sd[0],tensor(descriptors([c])[0]),typical,spread)
        return dict(idx=idx[0],prior=prior[0],gap=(gap-typical)/spread,raw=x)

    def reference(self,model,book,examples):
        online=examples[0].lines is not None
        im=tensor(np.stack([e.image for e in examples]))
        dynamic=long_runs(padded([e.lines for e in examples])) if online else None
        intervals=whitespace(im)
        geometry=[]
        values=[]
        groups=[]
        gaps=[]
        for j,e in enumerate(examples):
            if e.label not in self.cache:
                self.candidates(e.label,model.bank(e.label,book))
            mu,sd,desc,typical,spread=self.cache[e.label]
            image=visual(e.label,im[j:j+1])[0]
            obs=torch.cat([image,dynamic[j] if online else mu[PHOTO:]])
            values.append(((obs-mu)/sd).clamp(-4,4))
            geometry.append(desc)
            groups.append(roles(e.label)[0])
            gaps.append(((intervals[j]-typical)/spread).clamp(-3,3))
        return dict(online=im.new_tensor([float(online)]),values=torch.stack(values)[None],
                    forms=torch.stack(geometry)[None],gaps=torch.stack(gaps),groups=groups)

    def predict(self,c,style,options):
        values=style['values']
        query=self.cache[c][2]
        return self.net(style['forms'],query[None],values,
                        torch.ones(values.shape[:2],dtype=torch.bool,device=query.device),
                        style['online'],options['chains']['prior'][None])[0]

    def passage(self,style,choices):
        keys=sorted(choices)
        if not keys:
            return {}
        logp=[self.predict(c,style,choices[c]) for c in keys]
        prob=torch.stack([p[COUNT] for p in logp]).exp().cpu().numpy()
        return dict(zip(keys,zip(logp,allocate(prob),strict=True),strict=True))

    def infer(self,c,style,options,assignment,details):
        pool=options['chains']
        logp,slot=assignment if assignment is not None else (self.predict(c,style,options),None)
        idx=pool['idx']
        ratio=logp-pool['prior'].clamp_min(1.e-9).log()
        evidence=ratio.gather(1,idx.T).T
        # Marginalise evidence over the actual length of each directional run.
        runs=pool['raw'][:,15:23]
        weight=runs/runs.sum(1,keepdim=True).clamp_min(.01)
        direction=((evidence[:,15:23]+evidence[:,23:31])*weight).sum(1)
        coverage=evidence[:,6:14].reshape(-1,2,4).mean(1).sum(1)
        islands=evidence[:,:6].reshape(-1,2,3).mean(1).sum(1)
        score=direction+coverage+islands+evidence[:,31:].sum(1)
        op=roles(c)[0]
        if op in ('⿰','⿲','⿱','⿳'):
            same=tensor([v==op for v in style['groups']])
            observed=(style['gaps']*same[:,None]).sum(0)/same.sum().clamp_min(1)
            part=slice(0,2) if op in ('⿰','⿲') else slice(2,4)
            diff=pool['gap'][:,part]-observed[part]
            score-=2.5*torch.log1p(diff.square()/4).mean(1)
            details['estimated_separation']=observed[part].tolist()
        contact=idx[:,COUNT]
        score+=logp[COUNT,contact]
        if slot is not None:
            score-=(contact-slot).abs()
        details.update(contact_distribution=logp[COUNT].exp().tolist(),
                       passage_contact_hint=slot+1 if slot is not None else None)
        return score-score.mean()

    @staticmethod
    def explain(options,ix,details):
        x=options['chains']['raw'][ix]
        details.update(longest_directional_runs=x[15:23].tolist(),longest_contact_share=float(x[31]))
