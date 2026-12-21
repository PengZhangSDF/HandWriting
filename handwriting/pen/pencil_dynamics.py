# SPDX-License-Identifier: AGPL-3.0-only
"""Direction-aware Pencil renderer. Checkpoints opt in individually."""
import numpy as np
import torch
from torch import nn
from inkmotion import geometry as geo
from handwriting.pen import pen_structure


def features(char):
    q, x, _, same, _ = pen_structure.describe(char)
    jumps = q[1:,0]-q[:-1,-1]
    n = geo.length(jumps)
    a = geo.unit(q[:-1,-1]-q[:-1,-4])
    b = geo.unit(q[1:,3]-q[1:,0])
    j = geo.unit(jumps)
    return np.float32(np.column_stack([
        x[:-1], x[1:], jumps/25, n/25, (same.diagonal(1)>0),
        a, b, j, (a*b).sum(1), (a*j).sum(1), (b*j).sum(1)]))


def classifier(dim):
    return nn.Sequential(nn.Linear(dim,64),nn.SiLU(),nn.Dropout(.24),
                         nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))


def brush():
    return nn.Sequential(nn.Linear(26,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),
                         nn.Linear(96,48),nn.SiLU(),nn.Linear(48,2))


def arc(s):
    return np.r_[0.,geo.length(np.diff(s,axis=0)).cumsum()]


def width(p, v, xy):
    # Zero pressure on up is an event boundary. Release shape depends on
    # preceding contact pressure and measured speed, never the zero itself.
    d = arc(xy)
    r = np.maximum(0,d[-1]-d)
    taper = 1 - np.exp(-r / (1.25 + .33*np.clip(v,0,9)))
    onset = 1 - .38*np.exp(-d/1.8)
    dynamic = np.clip(1.0+.045*(4.8-v),.75,1.24)
    release = np.clip(.46-.038*v+.8*(p-.18),.11,.66)
    w = (.54+5.9*np.clip(p,0,1)**.78)*dynamic*onset*(release+(1-release)*taper)
    w = np.maximum(w,.97*np.minimum(1.,r/3.2))
    if d[-1]<5:
        w=np.maximum(w,1.0)
    return np.float32(np.clip(w,.20,4.5))


def join(a,b):
    """Short tangent-matched transition, limited to adjacent predicted strokes."""
    start,end=a[-1],b[0]
    dist=geo.length(end-start)
    length=min(4.8,dist*.38)
    u=start+geo.unit(a[-1]-a[-3])*length
    v=end-geo.unit(b[2]-b[0])*length
    t=np.linspace(0,1,12,dtype='f')[1:-1,None]
    r=1-t
    return np.vstack([a,r**3*start+3*r*r*t*u+3*r*t*t*v+t**3*end,b])


def decompose(c):
    op,names,groups=pen_structure.components(c)
    if op not in ('⿰','⿱'):
        return
    for j,name in enumerate(names):
        ids=np.flatnonzero(groups==j)
        if name!='？' and 2<=len(ids)<=9 and np.all(np.diff(ids)==1):
            yield op+str(j)+name,ids


def box(q):
    return (q.min(0)+q.max(0))*.5,np.maximum(np.ptp(q,axis=0),3)


def component_bank(records):
    """Keep whole pen-down sequences. Never cut a curve to fit the IDS boundary."""
    from handwriting.pen import pen_model
    bank={}
    for c,record in records.items():
        raw=record.numpy()
        lines=np.split(raw,np.flatnonzero(raw[:-1,-1])+1)
        q=pen_model.shape(c)
        for key,ids in decompose(c):
            other=np.delete(q,ids,axis=0).reshape(-1,2)
            part=q[ids].reshape(-1,2)
            if not len(other): continue
            chosen=[]
            for s in lines:
                dist=geo.length(s[:,None,:2]-part).min(1)
                alt=geo.length(s[:,None,:2]-other).min(1)
                if np.mean(dist<alt)>=.84 and np.median(dist)<9:
                    chosen.append(s)
            if not chosen or len(chosen)>len(ids)+1: continue
            data=np.vstack(chosen).copy()
            pos=data[:,:2]
            center,size=box(pos)
            ref,extent=box(part)
            ratio=size/extent
            if np.max(abs(center-ref))>11 or ratio.min()<.4 or ratio.max()>2: continue
            pos[:]=(pos-center)/size
            cover=geo.length(part[:,None]-(pos*extent+ref)).min(1)
            if np.max(np.median(cover.reshape(len(ids),-1),1))>6.8: continue
            # Check coverage in both directions so a single crossing cannot
            # substitute for a detached dot or a separate horizontal bar.
            dist=geo.length(part[:,None]-(pos*extent+ref))
            if np.quantile(dist.min(0),.9)>7.5: continue
            if len(chosen)*2<len(ids): continue
            score=cover.mean()+.6*abs(np.log(ratio)).sum()
            bank.setdefault(key,[]).append((float(score),c,torch.from_numpy(data)))
    return {k:min(v,key=lambda x:x[0])[1:] for k,v in bank.items()}


def unpack(data):
    records=np.split(data,np.flatnonzero(data[:-1,-1])+1)
    lines=[r[:,:2] for r in records]
    widths=[width(r[:,2],r[:,3],r[:,:2])*r[0,4] for r in records]
    return lines,widths


class Pencil:
    def __init__(self,state):
        self.records=state['records']
        self.variants=state.get('variants',{})
        self.parts=state['parts'] if 'parts' in state else component_bank(self.records)
        self.scale=state['scale']
        self.threshold=state['threshold']
        self.mean,self.std=state['mean'],state['std']
        self.link=classifier(len(self.mean)).eval()
        self.link.load_state_dict(state['link'])
        self.sensor=brush().eval()
        self.sensor.load_state_dict(state['brush'])

    def connection_plan(self, c):
        z=(torch.from_numpy(features(c))-self.mean)/self.std
        score=self.link(z).flatten().sigmoid().numpy()
        groups=pen_structure.components(c)[2]
        return (groups[:-1] == groups[1:]) & (score >= self.threshold)

    @torch.inference_mode()
    def paths(self,c,q,rng=None):
        if c in self.variants:
            variants=self.variants[c]
            i=int(rng.integers(len(variants))) if rng is not None else 0
            return unpack(variants[i].numpy())
        if c in self.records:
            return unpack(self.records[c].numpy())
        replacements={}
        omit=set()
        for key,ids in decompose(c):
            if key not in self.parts: continue
            _,record=self.parts[key]
            data=record.numpy().copy()
            part=q[ids].reshape(-1,2)
            center,size=box(part)
            data[:,:2]=data[:,:2]*size+center
            other=np.delete(q,ids,axis=0).reshape(-1,2)
            if not len(other): continue
            nearest=geo.length(other[:,None]-data[None,:,:2]).min(1)
            if (nearest<2.4).mean()>.13: continue
            replacements[int(ids[0])]=unpack(data)
            omit.update(ids)
        connections=self.connection_plan(c)
        selected=[q[0]]
        indices=[0]
        bridges=[[]]
        for k,b in enumerate(q[1:]):
            a=selected[-1]
            gap=geo.length(b[0]-a[-1])
            if (k not in omit and k+1 not in omit and connections[k] and gap<26
                    and len(bridges[-1])<2):
                curve=join(a,b)
                d=arc(curve)
                bridges[-1].append((d[len(a)-1],d[len(a)+10]))
                selected[-1]=curve
            else:
                selected.append(b)
                indices.append(k+1)
                bridges.append([])
        lines,x=zip(*geo.directed_features(selected,step=.9))
        output=self.sensor(torch.from_numpy(np.concatenate(x))).numpy()
        segments=np.split(output,np.cumsum(list(map(len,lines)))[:-1])
        widths=[]
        for s,sensors,joins in zip(lines,segments,bridges):
            p=np.clip(sensors[:,0]/4,.025,.72)
            v=np.expm1(sensors[:,1].clip(0,3))
            w=width(p,v,s)*self.scale
            d=arc(s)
            for lo,hi in joins:
                light=np.clip(np.minimum(d-lo,hi-d)/max(.5,(hi-lo)*.28),0,1)
                w*=1-.60*light
            widths.append(w)
        result=[]; pens=[]
        for i,s,w in zip(indices,lines,widths):
            if i in replacements:
                result.extend(replacements[i][0])
                pens.extend(replacements[i][1])
            elif i not in omit:
                result.append(s)
                pens.append(w)
        return result,pens

    def render(self,c,q,rng):
        lines,widths=self.paths(c,q,rng)
        matrix=np.eye(2,dtype='f')
        gain=1.
        if rng is not None:
            matrix+=rng.normal(0,.011,(2,2)).astype('f')
            gain=rng.uniform(.967,1.033)
        size=np.abs(np.concatenate(lines)@matrix).max()
        matrix*=min(1.,43/max(1.,size))
        return geo.render([s@matrix for s in lines],[w*gain for w in widths],scale=6,softness=.18)
