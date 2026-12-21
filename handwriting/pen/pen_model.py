# SPDX-License-Identifier: AGPL-3.0-only
"""Trainable pen paths. Content is a sequence of strokes, with no glyph IDs."""
import json
import gzip
from functools import lru_cache
from handwriting import PROJECT_ROOT
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

K=12
SIZE=96
DATA=PROJECT_ROOT/'assets'/'medians.json.gz'

@lru_cache(None)
def medians():
    with gzip.open(DATA,'rt',encoding='utf8') as f:
        return json.load(f)['paths']


def resample(points):
    p=np.float32(points)
    p[:,1]*=-1
    # Strip short flourishes at the beginning and end of brush-font strokes.
    p=cv2.approxPolyDP(p,16,False).reshape(-1,2)
    if len(p)<2:
        p=np.float32(points)[[0,-1]]*[1,-1]
    for side in [1,-1]:
        q=p[::side]
        if len(q)>2:
            a,b=np.diff(q,axis=0)[:2]
            if np.linalg.norm(a)<56 and np.dot(a,b)<.48*np.linalg.norm(a)*np.linalg.norm(b):
                p=q[1:][::side]
    dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    return np.stack([np.interp(np.linspace(0,dist[-1],K),dist,q) for q in p.T],axis=1)


@lru_cache(10000)
def shape(c):
    a=np.stack([resample(p) for p in medians()[c]])
    a-=(a.max((0,1))+a.min((0,1)))/2
    a*=np.array([.8,1.])
    a*=72/max(np.ptp(a,axis=(0,1)).max(),1)
    return a.astype('float32')


def batch(chars,dev):
    count=max(len(shape(c)) for c in chars)
    arr=np.zeros((len(chars),count,K,2),np.float32)
    for i,c in enumerate(chars):
        a=shape(c)
        arr[i,:len(a)]=a
    return torch.from_numpy(arr).to(dev)


def geometry(x):
    lengths=torch.linalg.vector_norm(x.diff(dim=2),dim=3).sum(2)
    return lengths,(lengths>0.01).float()


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(K*2+10,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU())
        self.context=nn.Linear(96,32)
        self.readout=nn.Sequential(nn.Linear(96*3+32,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),
                                   nn.Linear(96,K*2+4))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self,x):
        length,valid=geometry(x)
        count=valid.sum(1,keepdim=True).clamp_min(1)
        center=x.mean(2)
        rel=(x-center.unsqueeze(2))/16
        span=(x[:,:,-1]-x[:,:,0])/32
        wh=(x.amax(2)-x.amin(2))/32
        order=torch.cumsum(valid,1)/count
        features=torch.cat([rel.flatten(2),center/25,span,wh,
            torch.stack([length/50,order,count.expand_as(order)/10,
                         (length<17).float()],2)],2)
        z=self.local(features)*valid.unsqueeze(2)
        avg=self.context(z.sum(1)/count).unsqueeze(1).expand(-1,x.size(1),-1)
        seq=F.pad(z,(0,0,1,1))
        features=torch.cat([z,seq[:,:-2],seq[:,2:],avg],2)
        raw=self.readout(F.dropout(features,.22,training=self.training))
        delta=raw[:,:,:2*K].reshape_as(x).tanh()*10
        # Allow trimming from either endpoint and learning the likelihood of omission.
        trim=.35*torch.sigmoid(raw[:,:,2*K:2*K+2]-2.1)
        t=torch.linspace(0,1,K,device=x.device)
        u=trim[:,:,0:1]+(1-trim.sum(2,keepdim=True))*t
        dist=(u.unsqueeze(-1)-t)*(K-1)
        weights=F.relu(1-dist.abs())
        path=weights@x+delta
        keep=torch.sigmoid(raw[:,:,-2]+2.1+length.clamp(max=40)*.05)*valid
        width=1.05+.34*raw[:,:,-1].tanh()
        return path,keep,width,trim,delta


class Ensemble(nn.Module):
    def __init__(self,nets):
        super().__init__()
        self.nets=nn.ModuleList(nets)

    def forward(self,x):
        predictions=[net(x) for net in self.nets]
        return tuple(torch.stack(a).mean(0) for a in zip(*predictions))


def render(path,keep,width,side=48,samples=34):
    """Separable Gaussian splats with arc-length weights and soft ink overlap."""
    B,S=path.shape[:2]
    p=F.interpolate(path.flatten(0,1).transpose(1,2),samples,mode='linear',align_corners=True)
    p=p.transpose(1,2).reshape(B,S,samples,2)
    ds=torch.linalg.vector_norm(p.diff(dim=2),dim=-1)
    ds=.5*(F.pad(ds,(1,0),value=2)+F.pad(ds,(0,1),value=2))
    sigma=width*(1 if side==96 else 1.21)
    density=ds*keep.unsqueeze(-1)/sigma.unsqueeze(-1)*.69
    axis=(torch.arange(side,device=p.device,dtype=p.dtype)+.5)*(96/side)-48
    d=(p.unsqueeze(-1)-axis)/sigma[:,:,None,None,None]
    a=torch.exp(-.5*d.square()).flatten(1,2)
    h=a[:,:,0,:]
    v=a[:,:,1,:]*density.flatten(1,2).unsqueeze(-1)
    img=v.transpose(1,2)@h
    return (1-torch.exp(-img)).unsqueeze(1)


def draw(paths,probs,widths,rng=None,*,exit_pressure=.78,scale=1.):
    """Render subpixel paths with pen pressure, preserving natural pen lifts."""
    im=np.zeros((SIZE*4,SIZE*4),np.uint8)
    omit=omission(paths,probs)
    for i,(ps,keep,width) in enumerate(zip(paths,probs,widths)):
        if i in omit:
            continue
        q=ps.copy()
        q[1:-1]=.2*ps[:-2]+.6*ps[1:-1]+.2*ps[2:]
        if rng is not None:
            delta=rng.normal(size=(3,2))*[.83,.87]
            q+=cv2.resize(delta.astype('float32'),(2,K),interpolation=cv2.INTER_CUBIC)
            width*=rng.uniform(.92,1.06)
        q=np.rint((q+48)*4).astype('int32')
        # Subtle pressure changes along the pen motion, with a tapered exit.
        w=float(.55*width+.45)*11.6*scale
        for lo,hi,pressure in ((0,3,.91),(2,8,1.03),(7,10,.96),(9,K,exit_pressure)):
            cv2.polylines(im,[q[lo:hi]],False,238,max(4,round(w*pressure)),cv2.LINE_AA)
    return cv2.resize(cv2.GaussianBlur(im,(5,5),1.04),(SIZE,SIZE),interpolation=cv2.INTER_AREA)


def omission(paths,probs):
    if len(paths)<4:
        return set()
    lengths=np.linalg.norm(np.diff(paths,axis=1),axis=2).sum(1)
    return set([i for i in np.argsort(probs) if probs[i]<.37 and lengths[i]<19][:max(1,len(paths)//7)])



def restore(state,dev):
    if state['version'] not in (1,2,3,4):
        raise ValueError('不支持的逐笔模型版本')
    net=Ensemble([Dynamics() for _ in range(state['ensemble_size'])])
    net.load_state_dict(state['model'])
    if state['version']>=2:
        net.adaptive=state['adaptive']
    if state.get('unseen'):
        net.unseen=restore(state['unseen'],dev)
    if state['version']==4:
        from handwriting.pen import pen_nib
        parts = state['parts']
        net.parts = (pen_nib.restore(parts,dev),parts['style'])
        net.protected = frozenset(net.adaptive['protected'])
    if 'pencil_dynamics' in state:
        if 'sentence_transfer_v1' in state['pencil_dynamics']:
            from handwriting.pen.pencil_transfer import TransferPencil as Pencil
        else:
            from handwriting.pen.pencil_dynamics import Pencil
        net.pencil = Pencil(state['pencil_dynamics'])
    detail={k:v.to(dev) for k,v in state['detail'].items()} if state['detail'] else None
    if detail is not None and 'motion' not in detail:
        from handwriting.pen.pen_detail import motion_bank
        detail['motion']=motion_bank(detail['centers'],detail['solution'])
    return net.eval().to(dev),detail


@torch.inference_mode()
def predict(net,detail,chars,seed=None,return_paths=False,*,unmodified=False,refine=True):
    from handwriting.pen import pen_detail
    dev=next(net.parameters()).device
    rng=np.random.default_rng(seed) if seed is not None else None
    paths=[]
    for start in range(0,len(chars),64):
        group=chars[start:start+64]
        x=batch(group,dev)
        unseen=getattr(net,'unseen',None)
        protected = getattr(net,'protected',None)
        if unseen and protected is None:
            protected = net.adaptive['protected']
        novel=[c not in protected for c in group] if unseen else []
        if novel and all(novel):
            result=pen_detail.correct(x,*unseen)
        else:
            result=pen_detail.correct(x,net,detail)
            if any(novel):
                ids=torch.tensor(novel,device=dev)
                for dest,src in zip(result,pen_detail.correct(x[ids],*unseen)):
                    dest[ids]=src
        tensors=[a.cpu().numpy() for a in result]
        for i,c in enumerate(group):
            paths.append(tuple(q[i,:len(shape(c))] for q in tensors))
    if not unmodified and hasattr(net,'adaptive'):
        from handwriting.pen import pen_style
        generated = {}
        adjusted = {}
        if hasattr(net,'parts'):
            from handwriting.pen import pen_nib
            models, style = net.parts
            if not refine and 'guard' in style:
                style = dict(style, guard=None)
            ids = [i for i,c in enumerate(chars) if c not in net.protected]
            items = pen_nib.hybrid(models,[paths[i] for i in ids],[chars[i] for i in ids])
            generated = {i:(item,style) for i,item in zip(ids,items)}
            if style.get('guard'):
                from handwriting.pen import pen_guard
                # A template fallback can have a high image score even when
                # its stems overlap. Check the actual path, never proxy paths
                # for skeleton traces. Keep the normal inference batch intact.
                repair = {}
                for i,c in enumerate(chars):
                    if i in generated or c in net.adaptive.get('traces',{}):
                        continue
                    item = pen_style.resolve(net.adaptive,c,paths[i])
                    if pen_guard.collapsed(c,item[0],style['guard']):
                        repair[i] = item
                for i,(p,_) in zip(repair,pen_nib.paths(models,[chars[i] for i in repair])):
                    path, pressure = repair[i]
                    adjusted[i] = pen_guard.recover(chars[i],path,p,style['guard']), pressure
        if hasattr(net,'pencil') and not return_paths:
            output=[]
            for i,c in enumerate(chars):
                if c in net.pencil.records or c in net.pencil.variants:
                    output.append(net.pencil.render(c,None,rng))
                elif i in generated:
                    points,_=pen_nib.shape(c,*generated[i])
                    output.append(net.pencil.render(c,points,rng))
                else:
                    output.extend(pen_style.apply(net.adaptive,[c],[paths[i]],rng,False))
            return output
        return pen_style.apply(net.adaptive,chars,paths,rng,return_paths,generated,adjusted)
    if return_paths:
        return paths
    return [draw(*args,rng=rng) for args in paths]
