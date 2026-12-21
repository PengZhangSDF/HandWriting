# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-glyph estimates for whole-contact writing from isolated photo ink."""
import numpy as np
import cv2
from .universal_analogy_reader import same_slot, division
from .universal_structure import roles
import torch


def evidence(im,axis):
    x=(im>max(12,.25*float(im.max()))).astype('uint8')
    n,labels,stats,centers=cv2.connectedComponentsWithStats(x)
    if n<2:return np.zeros(5)
    mass=stats[1:,-1]
    ids=np.flatnonzero(mass>=max(2,mass.sum()*.012))+1
    if not len(ids):return np.zeros(5)
    v=np.sort(np.nonzero(x)[1-axis]).astype(float)
    h=len(v)//10
    gap=np.diff(v[h:len(v)-h]).max(initial=1)-1
    diam=stats[ids,axis+2]
    width=np.ptp(v)+1
    return np.array([len(ids),mass.max()/mass.sum(),diam.max()/width,gap/width,width/36])


def groups(refs):
    out={}
    for k in refs:
        info=division(k)
        if info is None:continue
        op,names,_=roles(k)
        if names[1] in ('？','?'):continue
        out.setdefault((op,names[1],info[2]),[]).append(k)
    return [k for group in out.values() if len(group)>1 for k in group]


def descriptors(im,axis):
    x=im>60
    if axis:x=x.T
    n,labels,stats,g=cv2.connectedComponentsWithStats(x.astype('uint8'))
    u=stats[1:]
    u=u[u[:,-1]>=4]
    if not len(u):return np.zeros(7)
    v=np.sort(np.nonzero(x)[1])
    trim=len(v)//8
    gap=np.diff(v[trim:len(v)-trim]).max(initial=1)-1
    h,w=np.ptp(np.nonzero(x),axis=1)+1
    d=u[:,-1]/u[:,-1].sum()
    # span of the most connected group, central seam, extent and ink.
    return np.array([np.log(len(u)),d.max(),(u[:,2].max()/w),np.log1p(gap),np.log(w/h),np.log(x.sum()),(u[:,3].max()/h)])


def ink(p):
    xy,t=p[:,:2],p[:,2]
    xy=xy[t!=0].astype('f')
    xy=(xy-(xy.min(0)+xy.max(0))*.5)*(72./np.ptp(xy,0).max().clip(.5))
    pts=np.split(np.rint((xy+48)*3-.5).astype('i'),np.flatnonzero(t<0)[:-1]+1)
    a=np.zeros((288,288),'u1')
    cv2.polylines(a,[k if len(k)>1 else k[[0,0]] for k in pts],False,255,5,cv2.LINE_8)
    return cv2.resize(a,(96,96),interpolation=cv2.INTER_AREA)


def calibration(bank,axis):
    data=np.stack([descriptors(ink(p),axis) for p in bank['points']])
    return (data,np.maximum(data.std(0),.05),{int(w):i for i,w in enumerate(bank['writer'])})


def neighborhood(profile,sel,bank):
    # Estimate the conditional median of the unseen character from the
    # joint distribution of the reference characters. Missing records are
    # never imputed as perfect matches. No identity of the user is needed.
    diffs=[]
    for i in sel:
        x,sd,index=profile['tables'][i]
        z=np.array([index.get(w,-1) for w in bank['writer']])
        d=(x[z]-profile['visible'][i])/sd
        d[z<0]=np.nan
        diffs.append(d)
    matrix=np.stack(diffs,axis=1).clip(-3,3)
    ok=np.isfinite(matrix[:,:,0]).sum(1)>=max(2,len(sel)*.75)
    k=int(np.sqrt(len(matrix)))
    if k<2 or ok.sum()<k:return
    d=matrix[ok]
    loss=np.nanmean(d**2,(1,2))+(np.nanmean(d,1)**2).mean(1)
    return np.flatnonzero(ok)[np.argsort(loss,kind='stable')[:k]]


def consensus(obs,prior,projected,target):
    """A shared mode must be supported in both domains, beyond its base rate."""
    i=int(obs.argmax())
    if i!=int(projected.argmax()) or obs[i]<=prior[i] or projected[i]<=target[i]:return
    return i+1


def routes(c,profile,options,valid,details):
    # Detached contacts remain possible in an ink island. Only consider
    # novel ways of spanning the boundary if there is no counterexample
    # with an open band, and the lift network independently supports it.
    if not profile or not division(c):return valid
    labels=profile['labels']
    sel=[labels.index(k) for i,k in same_slot(c,labels) if i==1 and division(k)[2]==division(c)[2]]
    if len(sel)<2 or any(profile['space'][i] for i in sel):return valid
    joined=[i for i in sel if profile['islands'][i]==1]
    if not joined:return valid
    from .universal_lift_posterior import histogram,cdf_grid
    count=options['junctions'][2][:,0].long()
    target=histogram(count[None],count[None]>0)[0]
    prob=profile['prob'][joined].mean(0)
    hist=profile['hist'][joined].mean(0)
    projected=cdf_grid(target[None])[0]@profile['ranks'][joined].mean(0)
    mode=consensus(prob,hist,projected,target)
    peers=neighborhood(profile,sel,options['bank'])
    d=dict(sources=[labels[i] for i in sel],connected=[labels[i] for i in joined],
           observed=prob.tolist(),projected=projected.tolist(),inferred=mode,changed=False)
    details['photo_lifts']=d
    if peers is not None:
        counts=count[torch.as_tensor(peers,device=count.device)]
        local=float(counts.float().quantile(.5))
        d.update(peer_distribution=torch.bincount(counts).tolist(),local_median=local)
        # Keep distinct connected and detached styles when both are seen.
        # Recover a missed abbreviation only when a majority of the joint
        # neighbours support at most this many contacts.
        if mode is None and local.is_integer() and local<float(count.float().quantile(.5)):
            mode=int(local)
            d.update(inferred=mode,method='conditional median')
    if mode is None or mode>=int(count[valid].min()):return valid
    # Select among genuine trajectories. Check arc coverage relative to
    # the other examples of this spelling and reject undersized fragments.
    p=torch.as_tensor(options['bank']['points'],device=count.device)
    xy,t=p[:,:,:2],p[:,:,2]
    lengths=((xy.roll(-1,1)-xy).norm(dim=2)*(t>0)).sum(1)
    choices=count==mode
    if not choices.any():return valid
    d['changed']=True
    return choices&(lengths>=lengths[choices].median())
