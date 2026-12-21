# SPDX-License-Identifier: AGPL-3.0-only
"""Evaluate the same shared passage reader against independent support sets."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from .features26 import DEST, SPLIT, digest
from .deform26 import InkReader
from .transitions26 import guides,measure,norm,describe,WIDTH as W
from .junction26 import Junction,affinity
from .gesture_events import padded
from .universal import tensor


class MotionReader(InkReader):
    def __init__(self,name='atlas'):
        super().__init__(name)
        file=DEST/'junction.pt'
        src=DEST/'passages.pt'
        ck=torch.load(file,map_location='cpu',weights_only=True)
        if (ck['schema']!='junction26/1' or ck['split']!=digest(SPLIT.read_bytes())
                or ck['table']!=digest(src.read_bytes())):
            raise ValueError('Incompatible anonymous junction model')
        self.links=Junction(ck['dim'])
        self.links.load_state_dict(ck['state'])
        self.links.requires_grad_(False).eval().cuda()
        self.sites=torch.load(src,map_location='cpu',weights_only=True)['stats']
        self.sha=digest((self.sha+digest(file.read_bytes())).encode())

    @torch.inference_mode()
    def encode_links(self,st):
        if hasattr(st,'joints'):
            return st.joints
        if not st.online:
            raise ValueError('Only pen input has known physical lifts')
        out=[]
        p=padded([e.lines for e in st.examples])
        start=0
        for i,c in enumerate(st.labels):
            _,code,shape=guides(c)
            n=len(shape)-1
            clock=st.centres[start:start+n]
            start+=n
            raw=measure(c,p[i:i+1],clock[None])[0]
            if c in self.sites:
                meta=self.sites[c].cuda()
                z=norm(raw,meta)
                ok=torch.ones(n+1,dtype=torch.bool,device=p.device)
            else:
                # Missing population distributions carry no vote.
                meta=raw.new_zeros(n+1,W*2)
                z=raw*0
                ok=torch.zeros(n+1,dtype=torch.bool,device=p.device)
            out.append((torch.cat([tensor(shape),meta],1),torch.tensor(code,device=p.device),z,ok))
        st.joints=tuple(torch.cat(v) for v in zip(*out,strict=True))
        return st.joints

    @torch.inference_mode()
    def gestures(self,styles,pool):
        c=pool.char
        if any(c in st.labels or not st.online for st in styles):
            raise ValueError('Independent motion references required')
        if not hasattr(pool,'junctions'):
            raw=measure(c,tensor(pool.bank['points']),pool.path_evidence[-1][:,:,30])
            meta=describe(c,raw)
            _,code,shape=guides(c)
            q=torch.cat([tensor(shape),meta],1)
            ids=torch.tensor(code,device=q.device)
            pool.junctions=q,ids,norm(raw,meta).transpose(0,1),raw.transpose(0,1)
        q,ids,bank,raw=pool.junctions
        n=len(q)
        b=len(styles)
        k=q.size(1)-2*W
        support=[]
        for st in styles:
            x,keys,z,ok=self.encode_links(st)
            rank,match=affinity(q[:,None,:k],ids[:,None],x[None,:,:k],keys[None])
            val,index=rank.masked_fill(~ok[None],-1.e4).topk(min(x.size(0),24),dim=1)
            good=val>-100.
            prior=torch.stack([val,match.gather(1,index)],2)
            # Batch size or order cannot change which references are used.
            diff=24-index.shape[1]
            support.append((F.pad(x[index],(0,0,0,diff)),F.pad(z[index],(0,0,0,diff)),
                            F.pad(prior,(0,0,0,diff)),F.pad(good,(0,diff))))
        ex,obs,motif,mask=(torch.stack(part).flatten(0,1) for part in zip(*support,strict=True))
        h,delta,log,logits=self.links.decode(q.repeat(b,1),ex,obs[:,None],motif,mask[:,None])
        h=h.view(b,n,-1).transpose(0,1)
        score=self.links.predict(h,q,bank)
        def view(v):
            return v.reshape(b,n,-1).transpose(0,1)
        expected=view(delta)
        error=(bank[:,None]-expected[:,:,None])*(-view(log)[:,:,None]).exp()
        err=F.smooth_l1_loss(error,torch.zeros_like(error),reduction='none',beta=1.25)
        # Probability for the actual number of lifts, allowing more than two.
        count=raw[:,:,0].round().long().clamp(0,3)
        prob=view(logits).softmax(2)
        pred=prob.gather(2,count[:,None].expand(-1,b,-1))
        center=(F.one_hot(count,4).float().mean(1)[:,None]*prob).sum(2,keepdim=True)
        evidence=(pred-center)
        contrast=pred.clamp_min(.025).log()-F.one_hot(count,4).float().mean(1).clamp_min(.025).log().gather(1,count)[:,None]
        contact=raw[:,:,1]
        mu,sd=q[:,-2*W:].chunk(2,1)
        wanted=(expected[:,:,1]*sd[:,1:2]+mu[:,1:2]).clamp(0,1)
        relative=(wanted-mu[:,1:2])[:,:,None]*(contact-mu[:,1:2])[:,None]
        # Explicit terminal/initial passages and anonymous body movements.
        penalty=.59*err.mean(3)+.41*err[:,:,:,:12].mean(3)
        valid=mask.any(1).view(b,n).T
        def fuse(v):
            return (v*valid[:,:,None]).sum(0)/valid.sum(0).clamp_min(1).sqrt()[:,None]
        detail=score-4.5*penalty
        return dict(transfer=fuse(detail),like=fuse(score),
                    hit=fuse(evidence),print=fuse(contrast.clamp(-2,2)),
                    focus=fuse(relative),lifts=fuse(-err[:,:,:,:8].mean(3)),
                    ends=.5*(detail[0]+detail[-1]),positions=prob.permute(1,0,2),
                    tally=count.T)
