# SPDX-License-Identifier: AGPL-3.0-only
"""A frozen multiwriter reader of contact-level paths, without identity inputs."""
from __future__ import annotations
import numpy as np
import torch
from .features26 import digest,SPLIT,DEST
from .gesture_events import padded
from .selector26 import Selector,rankings
from .fragments26 import F_DIM,trajectory,standard
from .anchors26 import D
from .ribbon26 import addresses,correspondence,Ribbon
from .universal import tensor


class PathReader(Selector):
    def __init__(self,name='atlas'):
        super().__init__(name)
        path=DEST/'ribbon.pt'
        ck=torch.load(path,map_location='cpu',weights_only=True)
        block=torch.load(DEST/'fragments.pt',map_location='cpu',weights_only=True)
        if ck['schema']!='ribbon26/1' or ck['split']!=digest(SPLIT.read_bytes()) or block['split']!=ck['split']:
            raise ValueError('Incompatible shared contact reader')
        self.sha=digest((self.sha+digest(path.read_bytes())).encode())
        self.reader=Ribbon(ck['dim'])
        self.reader.load_state_dict(ck['state'])
        self.reader.eval().requires_grad_(False).cuda()
        self.fstats=block['stats']

    @torch.inference_mode()
    def context(self,examples,book):
        st=super().context(examples,book)
        st.examples=tuple(examples)
        if st.online:
            p=padded([e.lines for e in examples])
            stats=[]
            paths=[]
            indexes=[]
            for j,c in enumerate(st.labels):
                if c not in self.fstats:
                    b=self.raw(c,book)
                    self.fstats[c]=standard(c,trajectory(c,b[2]))[0].cpu()
                stats.append(self.fstats[c][:,-2*F_DIM:])
                paths.append(trajectory(c,p[j:j+1])[0])
                indexes.append(addresses(c))
            form,z=st.strokes
            columns=torch.cat(stats).cuda()
            m,s=columns.chunk(2,dim=1)
            measured=torch.cat(paths)
            st.centres=measured[:,30]
            obs=((measured-m)/s).clamp(-3.95,3.95)
            st.paths=(torch.cat([form,columns],1),torch.cat([z,obs],1),
                      torch.from_numpy(np.concatenate(indexes)).cuda())
        return st

    @torch.inference_mode()
    def signals(self,pool,styles):
        if not all(s.online and pool.char not in s.labels for s in styles):
            raise ValueError('Independent trajectory examples are required')
        if not hasattr(pool,'path_evidence'):
            q=pool.char
            actual=trajectory(q,tensor(pool.bank['points']))
            source,residual=standard(q,actual)
            keys,y,m,sd=pool.anchors
            form=torch.cat([keys,source[:,-2*F_DIM:]],1)
            z=torch.cat([((y-m)/sd).clamp(-3.95,3.95),residual],2)
            options=self.reader.bank(form,z)
            names=torch.from_numpy(addresses(q)).cuda()
            pool.path_evidence=(form,z,names,options,actual)
        form,z,names,options,actual=pool.path_evidence
        group=len(styles)
        stack=torch.nn.utils.rnn.pad_sequence
        records,values,ids=zip(*(s.paths for s in styles))
        x,v,k=[stack(a,batch_first=True) for a in (records,values,ids)]
        keep=torch.arange(x.size(1),device=x.device)<x.new_tensor([len(t) for t in records])[:,None]
        same=correspondence(names[None].expand(group,-1,-1),k)
        h,d,scale=self.reader.decode(form[None].expand(group,-1,-1),x,v,keep,same)
        logits,local=self.reader.compare_group(h,options,keep.new_ones(len(form)))
        return dict(logits=logits,local=local.transpose(0,1),shift=d,spread=scale,matches=same.sum(2))

    @torch.inference_mode()
    def judge(self,styles,pool):
        base=super().judge(styles,pool)
        if all(st.online for st in styles):
            base['paths']=self.signals(pool,styles)
        return base


def evidence(pool,stats):
    extra=stats['paths']
    q,z,names,keys,y=pool.path_evidence
    n=len(q)
    d=extra['shift']
    sd=extra['spread']
    sub=(z[None]-d[:,None])*(-sd[:,None]).exp()
    cost=torch.nn.functional.smooth_l1_loss(sub,torch.zeros_like(sub),beta=1.35,reduction='none')
    # The first attack and last hook often agree across unrelated characters.
    loss=cost[:,:,:,D:].mean(3)
    local=extra['local']
    strokes=extra['matches'].clamp_max(4)
    final=loss[:,:,-1]
    initial=loss[:,:,0]
    family=(loss*strokes[:,None]).sum(2)/(1+strokes.sum(1)[:,None])
    preference=(local*strokes[:,:,None]).sum(1)/(1+strokes.sum(1)[:,None])
    special=preference-8*family
    match=extra['logits']
    edge=local[:,-1]+.52*local[:,0]-7*(final+.52*initial)
    unit=match-4*loss.mean(2)
    return dict(special=special,edge=edge,unit=unit,family=family,local=local,
                custom=.56*unit+.16*edge+.28*special)
