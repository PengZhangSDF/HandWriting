# SPDX-License-Identifier: AGPL-3.0-only
"""Read-only shared predictor for online and paper references.

Each reference is centred against same-content population measurements.
The forward pass never takes writer identity or the target handwriting.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F
from .atlas26 import Atlas
from .features26 import DEST, SIGHT, RASTER, features, digest, split, SPLIT
from .universal import public,tensor
from .gesture_events import padded,events
from .ink25 import measure


def weight_file(name='atlas'):
    return DEST/(name+'.pt')


@dataclass
class Style:
    labels: tuple
    values: torch.Tensor
    bases: torch.Tensor
    valid: torch.Tensor
    slant: np.ndarray
    online: bool


@dataclass
class Pool:
    char: str
    bank: dict
    base: torch.Tensor
    observations: torch.Tensor
    keys: torch.Tensor
    descriptors: tuple


def descriptors(c,x,b,images):
    # Visual, directional, lift and contact features have independent scales.
    thumb=F.normalize(F.avg_pool2d(images,5,2,padding=2).flatten(1),dim=1)
    coarse=F.normalize(F.avg_pool2d(images,9,3,padding=4).flatten(1),dim=1)
    orient=F.normalize(x[:,RASTER:RASTER+108],dim=1)
    path=F.normalize(x[:,SIGHT:SIGHT+160],dim=1)
    marks=F.normalize(x[:,SIGHT+170:SIGHT+202],dim=1)
    stats=x[:,SIGHT+202:SIGHT+206]
    if c:
        ev=events(c,b)
    else:
        ev=stats
    return thumb,coarse,orient,path,marks,stats,ev


def ev_similarity(p):
    # Mean absolute gap on the same ordered stroke pairs.
    return 1.-torch.cdist(p,p,p=1)/max(1,p.shape[1])


def relation(pool):
    a,b,o,p,m,s,e=pool.descriptors
    seq=ev_similarity(e)
    stroke=ev_similarity(s)
    return (.25*(a@a.T)+.2*(b@b.T)+.10*(o@o.T)+.10*(p@p.T)+
            .11*(m@m.T)+.15*seq+.09*stroke)


class SharedInk:
    def __init__(self,name='atlas'):
        f=weight_file(name)
        ck=torch.load(f,map_location='cpu',weights_only=True)
        data=split()
        self.sha=digest(f.read_bytes())
        if ck['schema']!='atlas26/1' or ck['split']!=digest(SPLIT.read_bytes()):
            raise ValueError('Mismatch between shared weights and public split')
        self.net=Atlas(**ck['architecture'])
        self.net.load_state_dict(ck['state'])
        self.net.eval().requires_grad_(False).cuda()
        self.allowed=np.array(data['train_writers'])
        self.exclude=np.array(data['unseen_writers'])
        self.stats={}
        summary=torch.load(DEST/'population.pt',map_location='cpu',weights_only=True)
        if summary['labels']!=data['chars'] or summary['split']!=ck['split']:
            raise ValueError('Wrong population statistics')
        self.stats=dict(zip(summary['labels'],summary['stats'].cuda().float(),strict=True))

    def raw(self,c,book):
        bank=public(c,book,self.allowed,self.exclude)
        if np.isin(bank['writer'],self.exclude).any():
            raise ValueError('Excluded writer in template bank')
        im=tensor(bank['images'])[:,None]/255.
        p=tensor(bank['points'])
        x=features(im,p)
        return bank,x,p,im

    @torch.inference_mode()
    def context(self,examples,book):
        if not examples:
            raise ValueError('An anonymous reference set is required')
        labels=tuple(e.label for e in examples)
        if len(labels)!=len(set(labels)):
            raise ValueError('Duplicate support character')
        online=examples[0].lines is not None
        if any((e.lines is not None)!=online for e in examples):
            raise ValueError('References must be all static or all dynamic')
        for c in labels:
            if c not in self.stats:
                _,x,_,_=self.raw(c,book)
                self.stats[c]=torch.stack([x.mean(0),x.std(0,unbiased=False)])
        mu,sd=torch.stack([self.stats[c] for c in labels]).unbind(1)
        images=np.stack([e.image for e in examples])
        p=padded([e.lines for e in examples]) if online else None
        x=features(tensor(images)[:,None]/255.,p)
        b=self.net.standard(mu)
        vals=self.net.reference(self.net.norm(x,mu,sd),b,x.new_full((len(x),1),float(online)))
        return Style(labels,vals,b,torch.ones(len(labels),device=x.device,dtype=torch.bool),
                     measure(images),online)

    @torch.inference_mode()
    def candidates(self,c,book):
        bank,x,p,im=self.raw(c,book)
        mu,sd=x.mean(0),x.std(0,unbiased=False)
        z=self.net.norm(x,mu,sd)
        b=self.net.standard(mu)
        keys=self.net.candidates(z,b)
        pool=Pool(c,bank,b,z,keys,descriptors(c,x,p,im))
        pool.raw=x
        return pool

    @torch.inference_mode()
    def score(self,styles,pool):
        if any(pool.char in st.labels for st in styles):
            raise ValueError('The query character cannot be its own style reference')
        seq=torch.nn.utils.rnn.pad_sequence
        def stack(field):
            return seq([getattr(s,field) for s in styles],batch_first=True)
        q,delta=self.net.attend(stack('values'),stack('bases'),stack('valid'),pool.base[None])
        score=self.net.match(q,pool.keys[None])[0]
        return score,delta[:,0]

    @torch.inference_mode()
    def infer(self,styles,pool):
        score,delta=self.score(styles,pool)
        return proposals(pool,score,delta)


def proposals(pool,score,delta):
    similarity=relation(pool)
    prob=(.80*score).softmax(1)
    consensus=prob@similarity
    support=consensus+.003*score
    near=delta@pool.observations.T/pool.observations.size(1)
    return dict(direct=score,typical=similarity.mean(0).expand_as(score),consensus=consensus,
                blend=support,expect=near-.20*pool.observations.square().mean(1)[None]+.010*score)
