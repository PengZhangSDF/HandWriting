# SPDX-License-Identifier: AGPL-3.0-only
"""Anonymous, frozen path likelihoods. Only public data may enter the cache."""
import torch
from torch.nn import functional as F
from .universal_continuity import PathNet,encode_path,features,population_map
from .universal import tensor,graphic
from .universal_stroke import detached_features
from .gesture_events import padded


class ContinuityReader:
    def __init__(self,state):
        net=PathNet()
        net.load_state_dict(state)
        self.net=net.eval().requires_grad_(False).cuda()
        self.atlas={}

    def population(self,c,bank):
        if c not in self.atlas:
            ref=population_map(tensor(bank['points']))
            islands=tensor([detached_features(im) for im in bank['images']])
            self.atlas[c]=(ref,islands.mean(0),islands.std(0,unbiased=False).clamp_min(.7))
            if len(self.atlas)>128:
                del self.atlas[next(iter(self.atlas))]
        return self.atlas[c]

    def encode(self,p,ref):
        xy,down=encode_path(p)
        return self.net(features(xy,down,ref.expand(len(p),-1,-1,-1)))

    @torch.inference_mode()
    def reference(self,model,book,examples):
        codes=[]
        gaps=[]
        for e in examples:
            bank=model.bank(e.label,book)
            ref,mu,sd=self.population(e.label,bank)
            if e.lines is None:
                # Marginalise possible contact orders instead of treating the
                # best image match as a measured sequence.
                pool=graphic(tensor(bank['images'])[:,None]/255.)
                target=graphic(tensor(e.image[None,None])/255.)[0]
                val,ix=(pool@target).topk(min(12,len(pool)))
                code,_=self.encode(tensor(bank['points'])[ix],ref)
                codes.append((56*val).softmax(0)@code)
            else:
                codes.append(self.encode(padded([e.lines]),ref)[0][0])
            gaps.append((tensor(detached_features(e.image))-mu)/sd)
        return dict(code=F.normalize(torch.stack(codes).mean(0),dim=0),
                    gaps=torch.stack(gaps).clamp(-2.8,2.8).mean(0))

    def candidates(self,c,bank):
        ref,mu,sd=self.population(c,bank)
        code,logits=self.encode(tensor(bank['points']),ref)
        islands=tensor([detached_features(im) for im in bank['images']])
        return code,logits.log_softmax(1),(islands-mu)/sd

    @staticmethod
    def score(style,options,details):
        codes,logp,gaps=options['continuity']
        # Temperatures match the public training objectives. The four
        # corruption alternatives compete with genuine ink in the softmax.
        similarity=12*(codes@style['code'])
        breaks=2.5*torch.log1p((gaps-style['gaps']).square()/4).mean(1)
        score=similarity+logp[:,0]-breaks
        details.update(continuity_score_range=[float(score.min()),float(score.max())],
                       observed_separation=style['gaps'].tolist())
        return score-score.mean()

    @staticmethod
    def explain(options,ix,details):
        names=('original','reversed','missing','bridged','bowed')
        details['path_classifier']=dict(zip(names,options['continuity'][1][ix].exp().tolist()))
