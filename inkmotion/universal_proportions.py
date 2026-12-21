# SPDX-License-Identifier: AGPL-3.0-only
"""Relative glyph dimensions from public recordings before normalization."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .universal_structure import description
from .universal_evidence import typography
from .universal import tensor


def form(c):
    return np.r_[description(c),typography(c)[12:]].astype('f')


class RelativeSize(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.content=nn.Sequential(nn.Linear(d,128),nn.SiLU(),nn.Linear(128,96),nn.LayerNorm(96))
        self.read=nn.Sequential(nn.Linear(99,96),nn.SiLU(),nn.Linear(96,96))
        self.query=nn.Linear(96,96)
        self.key=nn.Linear(96,96)
        self.predict=nn.Sequential(nn.Linear(192,160),nn.SiLU(),nn.Linear(160,96),nn.SiLU(),nn.Linear(96,2))

    def forward(self,src,measured,valid,query):
        k=self.content(src)
        q=self.content(query)
        v=self.read(torch.cat([k,measured],2))
        def heads(a):
            return a.view(len(a),-1,4,24).transpose(1,2)
        ctx=F.scaled_dot_product_attention(heads(self.query(q)),heads(self.key(k)),heads(v),
                                           attn_mask=valid[:,None,None,:])
        return self.predict(torch.cat([q,ctx.transpose(1,2).reshape_as(q)],2)).float()


def image_extent(path):
    from PIL import Image,ImageOps
    with Image.open(path) as im:
        a=np.array(ImageOps.exif_transpose(im).convert('L'))
    if np.median(np.r_[a[0],a[-1],a[:,0],a[:,-1]])>128:
        a=255-a
    y,x=np.nonzero(a>65)
    if len(x)<2:
        return None
    return np.array([np.ptp(x),np.ptp(y)],'f')


def relative_sizes(examples):
    values=np.zeros((len(examples),3),'f')
    for group in {e.source_group for e in examples}:
        indices=[i for i,e in enumerate(examples) if e.source_group==group]
        use=[i for i in indices if examples[i].source_extent is not None
             and np.max(examples[i].source_extent)>0]
        for i in indices:
            y,x=np.where(examples[i].image>48)
            if not len(y):
                raise ValueError('Empty exemplar')
            span=np.array([np.ptp(x),np.ptp(y)])
            values[i,:2]=span/max(1,span.max())
        if len(use)>=4:
            sizes=np.stack([examples[i].source_extent for i in use])
            typical=np.median(sizes.max(1))
            values[use,:2]=(sizes/typical).clip(0,2)
            values[use,2]=1
    return values


def steady(line):
    """Remove minor lateral noise on near-linear runs without erasing a hook."""
    import cv2
    if len(line)<3:
        return line.copy()
    # A near-linear piece of a sustained arc can look like jitter when
    # viewed on its own. Exclude continuous same-sign turns before splitting.
    steps=np.diff(line,axis=0)
    valid=np.linalg.norm(steps,axis=1)>.05
    angles=np.unwrap(np.arctan2(steps[valid,1],steps[valid,0]))
    bends=np.diff(angles)
    substantial=bends[np.abs(bends)>.06]
    if (len(substantial)>=2 and abs(substantial.sum())>.42 and
        (np.all(substantial>0) or np.all(substantial<0))):
        return line.copy()
    anchors=cv2.approxPolyDP(line.astype('f'),2.3,False).reshape(-1,2)
    out=line.copy()
    start=0
    for end in anchors[1:]:
        if start>=len(line)-1:
            break
        idx=start+1+np.argmin(((line[start+1:]-end)**2).sum(1))
        a=line[start:idx+1]
        v=a[-1]-a[0]
        chord=np.linalg.norm(v)
        if chord>=16 and len(a)>2:
            u=((a-a[0])@v)/chord**2
            proj=a[0]+u[:,None]*v
            drift=np.linalg.norm(a-proj,axis=1)
            # Preserve intentional arcs, reversals, overshoots and cusps.
            if (np.diff(u)>=0).all() and drift.max()<min(2.3,.085*chord):
                out[start+1:idx]=(.2*a+.8*proj)[1:-1]
        start=idx
    return out


class ProportionReader:
    def __init__(self,params):
        net=RelativeSize(params['dim'])
        net.load_state_dict(params['state'])
        self.net=net.eval().requires_grad_(False).cuda()

    def reference(self,model,book,examples):
        desc=torch.stack([torch.cat([tensor(form(e.label)),model.structure.statistics[e.label][0][-2:]])
                          for e in examples])
        return dict(desc=desc[None],values=tensor(relative_sizes(examples))[None])

    def candidates(self,c,bank,structure):
        im=tensor(bank['images'])>48
        spans=[]
        for ax in [1,2]:
            present=im.any(ax).float()
            spans.append((48-present.argmax(1)-present.flip(1).argmax(1)).float()/36)
        xy=torch.stack(spans,1).clamp_min(.01)
        ratio=xy[:,0].log()-xy[:,1].log()
        return dict(desc=torch.cat([tensor(form(c)),xy.mean(0)]),ratio=ratio)

    def infer(self,c,style,options,extra):
        candidates=options['proportions']
        x=style['values']
        valid=torch.ones(x.shape[:2],dtype=torch.bool,device=x.device)
        predicted=self.net(style['desc'],x,valid,candidates['desc'][None,None])[0,0].clamp(.03,1.6)
        extra.update(predicted_relative_dimensions=predicted.tolist(),
                     measured_support_count=int(x[0,:,2].sum()))
        ratio=predicted[0].log()-predicted[1].log()
        actual=candidates['ratio']
        z=(actual-ratio)/actual.std(unbiased=False).clamp_min(.08)
        return -2.5*torch.log1p(z.square()/4)

    def scale(self,raw,extra):
        from .geometry import center
        # Preserve the part structure of the selected hand. Only the global
        # width and height change, and straight lines stay straight.
        lines=[steady(s) for s in center(raw,72.)]
        dim=np.asarray(extra['predicted_relative_dimensions'])
        size=np.ptp(np.vstack(lines),axis=0)
        uniform=dim.max()*68/size.max()
        change=(68*dim/np.maximum(size,1.)/uniform).clip(.78,1.24)
        factor=uniform*np.sqrt(change)
        factor*=min(1.,86/max(.01,(size*factor).max()))
        out=center([s*factor for s in lines])
        extra.update(output_span=np.ptp(np.vstack(out),axis=0).tolist(),
                     size_factors=factor.tolist(),retained_contacts=len(out))
        return out
