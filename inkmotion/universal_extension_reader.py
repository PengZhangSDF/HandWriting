# SPDX-License-Identifier: AGPL-3.0-only
"""Predict projections, preserving the topology of the selected contact path."""
import numpy as np
import torch
from .universal_extensions import ExtensionNet,arrange,content
from .universal_structure import roles,D
from . import geometry as geo


def interpolate(v,d):
    angle=(np.arctan2(v[1],v[0])*4/np.pi)%8
    i=int(np.floor(angle))
    return d[i%8]+(angle-i)*(d[(i+1)%8]-d[i%8])


def landmarks(a):
    """Split only at turns. Keep all original points in the reconstruction."""
    if len(a)<2:
        return [0]
    import cv2
    q=cv2.approxPolyDP(a.astype('f'),1.8,False).reshape(-1,2)
    indices=[0]
    for point in q[1:-1]:
        j=indices[-1]+1
        if j>=len(a)-1:
            break
        indices.append(j+int(((a[j:]-point)**2).sum(1).argmin()))
    if indices[-1]!=len(a)-1:
        indices.append(len(a)-1)
    return indices


def project(lines,delta):
    """Move straight segment tips and the outside vertex of true reversals.

    Adjacent anchors share their displacement. The changes between anchors
    are linear in chord position, preserving the direction of straight runs.
    """
    result=[]
    center=np.median(np.vstack(lines),axis=0)
    for line in lines:
        ids=landmarks(line)
        if len(ids)<2:
            result.append(line.copy())
            continue
        anchors=line[ids]
        v=anchors[1:]-anchors[:-1]
        length=geo.length(v)
        unit=geo.unit(v)
        move=np.zeros_like(anchors)
        for i in range(len(v)+1):
            if i==0:
                tangent=-unit[0]
                span=length[0]
                heading=unit[0]
                role=0
            elif i==len(v):
                tangent=unit[-1]
                span=length[-1]
                heading=unit[-1]
                role=1
            else:
                # A cusp can be the outer tip of a long stroke followed by a
                # fast return. A normal right-angle corner stays anchored.
                if unit[i]@unit[i-1]>-.48:
                    continue
                tangent=geo.unit(unit[i-1]-unit[i])
                heading=unit[i-1]
                span=min(length[i-1],length[i])
                role=1
            if span<6.:
                continue
            projection=(anchors[i]-center)@tangent
            if projection<0:
                continue
            q=interpolate(tangent,delta[:,role])
            stroke=interpolate(heading,delta[:,2])
            exposure=min(1.,projection/16)
            demand=exposure*(q+stroke)
            move[i]=tangent*np.clip(demand,-.16*span,.4*span)
        out=line.copy()
        for j,(lo,hi) in enumerate(zip(ids,ids[1:])):
            seg=line[lo:hi+1]
            t=(((seg-seg[0])@unit[j])/max(.01,length[j])).clip(0,1)
            out[lo:hi+1]=seg+move[j]+t[:,None]*(move[j+1]-move[j])
        result.append(out)
    return result


def conditional_delta(pred,actual,scale,center):
    # The upper conditional quantile can extrapolate long strokes. A reach
    # that already falls between the median and that quantile is retained.
    mid=pred[:,:3]
    high=np.maximum(pred[:,3:],mid)
    # Unusually prominent strokes are allowed to use the corresponding tail.
    rank=((actual+.5)/2.).clip(0,1)
    goal=mid+rank*(high-mid)
    diff=goal-actual
    direction=np.where(diff>0,np.maximum(diff,0),np.minimum(0.,mid-actual)*.16)
    body=max(5.,center)
    tip=direction[:,0]*scale[:,0]*body
    end=direction[:,1]*scale[:,1]*body
    stroke=direction[:,2]*scale[:,2]*body
    return np.stack([tip,.5*(tip+end),.5*stroke],1).clip(-3.,7.)


class ExtensionReader:
    def __init__(self,params):
        net=ExtensionNet()
        net.load_state_dict(params)
        self.net=net.eval().requires_grad_(False).cuda()
        self.cache={}

    def candidates(self,c,model,bank,chains,reach):
        # Reuse population moments from the other frozen readers.
        mu,sd,*_=model.reach.stats[c]
        run_mu,run_sd,*_=model.chains.cache[c]
        form=content(chains['raw'][None],torch.ones((1,len(reach)),dtype=torch.bool,device=reach.device))[0]
        scale=torch.stack([sd[40:48],sd[70:78],run_sd[23:31]],1)
        self.cache[c]=(form,scale)
        # Eight photo-mark values precede the motion measurements in reach.
        base=torch.cat([reach[:,:54],reach[:,62:116]],1)
        runs=((chains['raw']-run_mu)/run_sd).clamp(-4,4)
        return arrange(base,runs)

    def reference(self,model,book,examples,episode):
        values=episode['reach']['x'][0]
        x=arrange(torch.cat([values[:,:54],values[:,62:116]],1),episode['chains']['values'][0])
        forms=[]
        for e in examples:
            if e.label not in self.cache:
                bank=model.bank(e.label,book)
                pr=model.chains.candidates(e.label,bank)
                f=content(pr['raw'][None],torch.ones((1,len(bank['ids'])),dtype=torch.bool,device=x.device))[0]
            else:
                f=self.cache[e.label][0]
            forms.append(f)
        return dict(x=x[None],form=torch.stack(forms)[None],mode=episode['chains']['online'])

    def predict(self,c,ref):
        form,_=self.cache[c]
        x=ref['x']
        available=torch.ones(x.shape[:2],device=x.device,dtype=torch.bool)
        return self.net(x,ref['form'],form[None],available,ref['mode'])[0]

    def placement(self,c,raw,options,style,ix,details):
        p=self.predict(c,style)
        actual=options['extension'][ix][:,[5,7,13]]
        xy=np.vstack([geo.station(s,1.)[0] for s in raw])
        center=np.median(geo.length(xy-xy.mean(0)))
        delta=conditional_delta(p.cpu().numpy(),actual.cpu().numpy(),self.cache[c][1].cpu().numpy(),center)
        lines=project(raw,delta)
        # Hold central letter size fixed instead of cancelling a longer
        # extremity by shrinking everything else to the original box.
        factor=68*details['estimated_extent']/72
        factor=min(factor,86/max(1.,np.ptp(np.vstack(lines),axis=0).max()))
        out=geo.center([s*factor for s in lines])
        details.update(endpoint_changes=delta.tolist(),output_span=np.ptp(np.vstack(out),axis=0).tolist(),
                       retained_contacts=len(out),stroke_scale=float(factor),
                       max_displacement=float(geo.length(np.vstack(lines)-np.vstack(raw)).max()))
        return out

    @staticmethod
    def support(c,options,details):
        # A whole missing part is different from an abbreviated individual
        # stroke. Estimate mass relative to this character's public distribution.
        n=len(roles(c)[1])
        if not n:
            return 0.
        pos=options['structure'][:,D:D*(n+1):D]
        thin=(-pos).amax(1)
        details['component_count']=n
        return (thin-1.5).clamp_min(0).square()
