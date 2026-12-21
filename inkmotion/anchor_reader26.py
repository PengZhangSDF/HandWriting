# SPDX-License-Identifier: AGPL-3.0-only
"""Local joint and position evidence. No per-writer fit or persistent user state."""
from __future__ import annotations
import torch
from torch.nn import functional as F
from .anchors26 import D, actual, standard
from .features26 import DEST,digest,SPLIT
from .local26 import GestureReader
from .gesture_events import padded
from .universal import tensor,public
from .ink26 import SharedInk, relation


class WriterIndependent(SharedInk):
    def __init__(self,name='atlas'):
        super().__init__(name)
        path=DEST/'local.pt'
        ck=torch.load(path,weights_only=True,map_location='cpu')
        if ck['schema']!='local26/1' or ck['split']!=digest(SPLIT.read_bytes()):
            raise ValueError('Local model split is not compatible')
        self.sha=digest((self.sha+digest(path.read_bytes())).encode())
        self.local=GestureReader(ck['dim'])
        self.local.load_state_dict(ck['state'])
        self.local.eval().requires_grad_(False).cuda()
        self.spec=torch.load(DEST/'anchor-stats.pt',weights_only=True,map_location='cpu')['stats']

    @torch.inference_mode()
    def context(self,examples,book):
        style=super().context(examples,book)
        keys=[]
        observations=[]
        if style.online:
            all_points=padded([e.lines for e in examples])
        for i,e in enumerate(examples):
            c=e.label
            if not style.online or c not in self.spec:
                bank=public(c,book,self.allowed,self.exclude)
            if c not in self.spec:
                data=actual(c,tensor(bank['points']))
                self.spec[c]=standard(c,data)[0].cpu()
            keys.append(self.spec[c])
            if style.online:
                observations.append(actual(c,all_points[i:i+1])[0])
            else:
                im=tensor(bank['images'])[:,None]
                paper=tensor(e.image)[None,None]
                v=F.normalize(F.avg_pool2d(im,5,2,2).flatten(1),dim=1)
                q=F.normalize(F.avg_pool2d(paper,5,2,2).flatten(1),dim=1)
                prob,ids=(v@q.T).flatten().topk(min(len(im),18))
                x=actual(c,tensor(bank['points'][ids.cpu().numpy()]))
                observations.append((x*(prob*51).softmax(0)[:,None,None]).sum(0))
        source=torch.cat(keys).cuda().float()
        mu,sd=source[:,-2*D:].chunk(2,-1)
        z=((torch.cat(observations)-mu)/sd).clamp(-3.95,3.95)
        style.strokes=(source,z)
        return style

    @torch.inference_mode()
    def candidates(self,c,book):
        pool=super().candidates(c,book)
        y=actual(c,tensor(pool.bank['points']))
        x,mu,sd=standard(c,y)
        pool.anchors=x,y,mu,sd
        return pool

    @torch.inference_mode()
    def estimate(self,styles,pool):
        if any(pool.char in s.labels for s in styles):
            raise ValueError('Self reference')
        forms,values=zip(*(s.strokes for s in styles))
        pad=torch.nn.utils.rnn.pad_sequence
        src,z=pad(forms,batch_first=True),pad(values,batch_first=True)
        keep=torch.arange(src.shape[1],device=src.device)[None]<src.new_tensor([len(t) for t in forms])[:,None]
        mode=src.new_tensor([float(s.online) for s in styles])[:,None]
        x=pool.anchors[0]
        return self.local(src,z,keep,x[None].expand(len(src),-1,-1),mode)

    @torch.inference_mode()
    def infer(self,styles,pool):
        logits,change=self.score(styles,pool)
        delta,spread=self.estimate(styles,pool)
        return components(pool,logits,change,delta,spread)


def components(pool,logits,change,delta,spread):
    x,y,mu,sd=pool.anchors
    n=mu.shape[0]
    scale=max(1.,(n/5)**.5)
    z=((y-mu)/sd).clamp(-3.5,3.5)
    est=delta*sd+mu
    # Infer adjacent links and the probability of omitting a stroke between contacts.
    link=(y[None,:,:-1,1]-est[:,None,:-1,1].clamp(0,1)).square().sum(2)/scale
    skip=(y[None,:,:-2,2]-est[:,None,:-2,2].clamp(0,1)).square().sum(2)/scale
    joint=link+.36*skip
    loss=((z[None]-delta[:,None])*(-spread[:,None]).exp()).square()
    landmark=loss[:,:,:,16:24].mean((2,3))
    angle=loss[:,:,:,8:16].mean((2,3))
    pen=loss[:,:,:,3:8].mean((2,3))
    coverage=loss[:,:,:,0].mean(2)
    deviation=.26*landmark+.19*angle+.19*pen+.12*coverage
    # Scale coherence by the covariance of actual candidates. Do not count
    # several locations on a straight stroke as independent votes.
    whole=z.flatten(1)
    whitened=whole.T@whole/len(whole)
    whitened.diagonal().add_(1.3)
    radial=delta.flatten(1)@torch.linalg.solve(whitened,whole.T)
    posterior=(.74*logits+.36*radial).softmax(1)
    expectation=posterior@relation(pool)
    counts=pool.descriptors[-2][:,0]*8
    prior=(change[:,None,SIGHT_COUNT]-pool.observations[None,:,SIGHT_COUNT]).abs()
    count=((posterior@counts)[:,None]-counts[None]).abs()/scale
    return dict(expectation=expectation,logits=logits,joint=joint,angle=angle,
                landmark=landmark,deviation=deviation,radial=radial,count=count,prior=prior,posterior=posterior,
                estimates=est,spread=spread,change=change)
from .features26 import SIGHT
SIGHT_COUNT=SIGHT+202


def test_scores(a):
    pure=a['expectation']
    med=pure+.0015*a['logits']-.007*a['count']
    where=med-.045*a['joint']
    loc=med-.050*a['deviation']
    anchor=where-.040*a['deviation']-.010*a['prior']
    firm=pure-.08*a['joint']-.014*a['count']-.028*a['deviation']
    return dict(pure=pure,where=where,loc=loc,anchor=anchor,firm=firm)
