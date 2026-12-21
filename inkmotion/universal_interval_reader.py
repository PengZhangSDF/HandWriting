# SPDX-License-Identifier: AGPL-3.0-only
"""Contact-specific tablet reach estimated on other letters."""
import numpy as np
import torch
from . import geometry as geo
from .universal_contact_lengths import observations,Lengths


def matches(c,lines):
    pts=geo.pack(geo.center(lines,72.))
    x,l,ok,j,i=observations(c,torch.from_numpy(pts)[None])
    return x,l[0],ok[0],j[0],i[0]


def crosses(p,q):
    """Strict intersections of visible line segments, excluding air."""
    def side(a,b,x):
        u=b-a
        v=x-a
        return u[...,0]*v[...,1]-u[...,1]*v[...,0]
    a,b=p[:-1,None],p[1:,None]
    x,y=q[None,:-1],q[None,1:]
    return bool(((side(a,b,x)*side(a,b,y)<0)&(side(x,y,a)*side(x,y,b)<0)).any())


class ReachIntervals:
    def __init__(self,state):
        net=Lengths()
        net.load_state_dict(state)
        self.net=net.eval().requires_grad_(False)

    @staticmethod
    def reference(examples):
        keys=[]
        lengths=[]
        used=[]
        for e in examples:
            if not e.lines:continue
            x,l,ok,*_=matches(e.label,e.lines)
            if not ok.any():continue
            keys.append(x[ok])
            lengths.append(l[ok])
            used.extend([e.label]*int(ok.sum()))
        if len(used)<12:return
        return torch.cat(keys),torch.cat(lengths),used

    @torch.inference_mode()
    def estimate(self,x,memory):
        forms,lengths,_=memory
        valid=torch.ones(1,len(forms),dtype=torch.bool)
        return self.net(forms[None],lengths[None],valid,x[None])[0]

    def transfer(self,c,lines,memory,details):
        if memory is None:return lines
        if c in memory[2]:raise ValueError('Query in length references')
        from .universal_contact_lengths import design
        form=design(c)
        # Limit intervention to fully independent major horizontal bars.
        # Long connected gestures and supplementary strokes stay intact.
        ids=np.flatnonzero((form[:,2]>.95)&(form[:,4]>=.8*form[:,7])&(form[:,-1]>.5))
        if not len(ids):return lines
        goals=self.estimate(torch.from_numpy(form[ids,:-1]),memory).numpy()
        out=list(lines)
        changes=[]
        unit=np.ptp(np.vstack(lines),axis=0).max()/72.
        if unit<=0:return lines
        used=set()
        for k,interval in zip(ids,goals,strict=True):
            u=form[k,2:4]
            v=np.array([-u[1],u[0]])
            center=form[k,:2]*36
            candidates=[]
            for i,p in enumerate(lines):
                if i in used:continue
                z=p/unit
                cover=np.ptp(z@u)
                if cover<10 or np.ptp(z@v)>.4*cover or (z[-1]-z[0])@u<.65*cover:continue
                offset=z.mean(0)-center
                if abs(offset@v)>9 or abs(offset@u)>17:continue
                candidates.append((i,cover))
            if len(candidates)!=1:continue
            i,width=candidates[0]
            low,mid,high=interval
            # Only restore an under-represented run. Preserve long reaches
            # and abbreviated forms supported by the estimated spread.
            if not (width<low-.5*(high-low) and width>=.5*mid and high<=72):continue
            p=lines[i]
            a=p@u
            anchor=(a.max()+a.min())*.5
            y=p+(a-anchor)[:,None]*u*(mid/width-1)
            if not np.isfinite(y).all():continue
            # An extended endpoint cannot cross a neighbouring stroke to
            # reach a population median. Retain the original topology.
            if any(crosses(p,r)!=crosses(y,r) for j,r in enumerate(out) if i!=j):continue
            out[i]=y
            used.add(i)
            changes.append(dict(stroke=int(k),contact=i,observed=float(width),quartiles=interval.tolist(),
                reference_count=len(memory[2]),distinct_characters=len(set(memory[2]))))
        if not changes:return lines
        details['contact_intervals']=changes
        return geo.center(out,72.*unit)
