# SPDX-License-Identifier: AGPL-3.0-only
"""Estimate stroke-level alignment and fit a kernel regression correction.

The centers are geometric descriptors of strokes and neighbours. Neither
Unicode keys nor sample images are stored in the fitted model.
"""
import torch
import cv2
import numpy as np
from torch.nn import functional as F
from handwriting.pen import pen_model as pm

MAX_SHIFT=30


def descriptors(x):
    # Nearby stroke shapes share information even if the whole glyph differs.
    length,valid=pm.geometry(x)
    count=valid.sum(1,keepdim=True)
    order=torch.cumsum(valid,1)/count.clamp_min(1)
    pos=x[:,:,[0,3,6,9,11]]
    center=pos.mean(2)
    shape=(pos-center.unsqueeze(2)).flatten(2)
    own=torch.cat((shape/17,center/14,length[:,:,None]/32),dim=2)
    compact=torch.cat(((pos[:,:,-1]-pos[:,:,0])/31,center/27,shape/50,valid.unsqueeze(-1)),2)
    adj=F.pad(compact,(0,0,2,2))
    return torch.cat([own,adj[:,1:-3],adj[:,3:-1],adj[:,:-4]*.56,adj[:,4:]*.56,
                      order.unsqueeze(-1)*1.6,count.unsqueeze(-1).expand(-1,x.size(1),-1)/8],2)


def kernel(a,b):
    # A short-range term captures distinctive turns. The broader term shares
    # the typical corrections among similar pen motions in different radicals.
    d=torch.cdist(a,b).square()
    return .75*torch.exp(-d*.68)+.25*torch.exp(-d*.12)


@torch.no_grad()
def motion_bank(centers,solution):
    """Recover the fitted displacements from older checkpoints in small blocks."""
    return torch.cat([kernel(a,centers)@solution[:,:2*pm.K] for a in centers.split(256)])


def share_motion(keys,fit,confidence,original):
    """A partial radical can match even when the rest of the glyph differs."""
    centers=fit['centers']
    # 13 own features, followed by 15 each for the previous and next strokes.
    # Favor agreement on either side. A different stroke across the boundary
    # of a radical should not disqualify an otherwise good match.
    def distance(part):
        return torch.cdist(keys[:,part],centers[:,part]).square()
    own=distance(slice(0,13))
    prev=distance(slice(13,28))
    following=distance(slice(28,43))
    dist=own+torch.minimum(prev,following)+.12*torch.maximum(prev,following)
    values,idx=dist.topk(min(30,len(centers)),largest=False)
    motion=(fit['motion'][idx]*torch.softmax(-values,1).unsqueeze(2)).sum(1)
    # Keep exact matches. For new shapes transfer only displacement, never
    # decide whether to omit a mark based on partial neighbours alone.
    weight=.68*torch.exp(-.38*values[:,:1])*((1-confidence)*32).clamp(0,1)
    return torch.lerp(original,motion,weight)


@torch.no_grad()
def correct(x,net,fit):
    p,keep,width,_,_=net(x)
    if fit is None:
        return p,keep,width
    length,valid=pm.geometry(x)
    keys=descriptors(x)
    z=valid>0
    def predict(a):
        bank=kernel(a,fit['centers'])
        confidence=bank.amax(1,keepdim=True)
        gains=.12+.88*confidence.pow(3)
        pred=(bank@fit['solution'])*gains
        pred[:,:2*pm.K]=share_motion(a,fit,confidence,pred[:,:2*pm.K])
        return pred
    coeff=torch.cat([predict(a) for a in keys[z].split(512)])
    result=torch.zeros((*z.shape,coeff.size(1)),device=x.device)
    result[z]=coeff
    p=(p+result[:,:,:2*pm.K].reshape_as(p).clamp(-MAX_SHIFT,MAX_SHIFT)).clamp(-43,43)
    width=(width+result[:,:,-1]).clamp(.7,1.45)
    keep=(keep+result[:,:,-2]).clamp(0,1)*valid
    return p,keep,width


def seed_marks(init,tiles,sizes):
    """Give small disconnected ink regions a chance to acquire their own path."""
    a=init.cpu().numpy().copy()
    for i,(tile,n) in enumerate(zip(tiles,sizes)):
        _,labels,stats,_=cv2.connectedComponentsWithStats((tile>.32).astype('uint8'))
        mid=a[i,:n].mean(1)
        spans=np.linalg.norm(np.diff(a[i,:n],axis=1),axis=2).sum(1)
        for j in np.argsort(stats[1:,4])+1:
            _,_,w,h,area=stats[j]
            if area<7 or area>105 or max(w,h)>23:
                continue
            pts=np.argwhere(labels==j)[:,::-1]-47.5
            center=pts.mean(0)
            direction=np.linalg.eigh(np.cov(pts.T))[1][:,-1]
            coords=(pts-center)@direction
            length=max(np.ptp(coords)-2,1.)
            dist=np.linalg.norm(mid-center,axis=1)
            cost=dist+.5*np.abs(spans-length)
            pos=cost.argmin()
            if dist[pos]>24 or cost[pos]>30:
                continue
            if np.dot(direction,a[i,pos,-1]-a[i,pos,0])<0:
                direction=-direction
            a[i,pos]=center+np.linspace(-.5,.5,pm.K)[:,None]*length*direction
            spans[pos]=1e4
    return torch.from_numpy(a).to(init.device)


def align(net,x,y,iters,cover=False):
    with torch.no_grad():
        p0,k0,w0,_,_=net(x)
        lengths,valid=pm.geometry(x)
        gt=F.avg_pool2d(y,2)
        distances=np.stack([cv2.distanceTransform((a<.28).astype('uint8'),cv2.DIST_L2,5)
                            for a in y[:,0].cpu().numpy()])
        distance=torch.from_numpy(distances).to(x.device).unsqueeze(1)
        # Initialize registration with the writer's aspect ratio. In sparse
        # characters a long baseline can otherwise be too far from any ink
        # to produce a useful gradient.
        boxes=[]
        for a in y[:,0].cpu().numpy():
            yy,xx=np.nonzero(a>.34)
            boxes.append([np.ptp(xx),np.ptp(yy)])
        extent=torch.tensor(np.asarray(boxes),device=x.device,dtype=x.dtype)
        high=p0.masked_fill(~valid.bool()[:,:,None,None],-100).amax((1,2))
        low=p0.masked_fill(~valid.bool()[:,:,None,None],100).amin((1,2))
        scale=((extent-1)/(high-low).clamp_min(1)).clamp(.59,1.38)
        init=(p0-((high+low)*.5)[:,None,None,:])*scale[:,None,None,:]
        if cover:
            # A stroke can lock on to the wrong dot. Start another alignment
            # using the ink centroid instead of the centre of the outer box.
            foreground=[]
            for tile in y[:,0].cpu().numpy():
                yy,xx=np.nonzero(tile>.32)
                ix=np.linspace(0,len(yy)-1,192).astype(int)
                foreground.append(np.stack((xx[ix],yy[ix]),1)-47.5)
            ink_points=torch.as_tensor(np.stack(foreground),dtype=x.dtype,device=x.device)
            origin=(init.mean(2)*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True)
            init=init+(ink_points.mean(1)-origin)[:,None,None,:]
            init=seed_marks(init,y[:,0].cpu().numpy(),valid.sum(1).int().tolist())
        init=(init-p0)*valid[:,:,None,None]
    offset=init.detach().requires_grad_()
    visibility=torch.full_like(k0,1.7,requires_grad=True)
    pressure=torch.zeros_like(w0,requires_grad=True)
    opt=torch.optim.Adam([dict(params=[offset],lr=.42),dict(params=[visibility,pressure],lr=.14)])
    denom=valid.sum()
    small=(lengths<24).float()
    def avg(a):
        return (a*valid).sum()/denom
    for step in range(iters):
        if step==int(iters*.7):
            for g in opt.param_groups:
                g['lr']*=.3
        p=p0+offset
        keep=(1-(1-visibility.sigmoid())*(.22+.78*small))*valid
        width=w0+.23*pressure.tanh()
        pred=pm.render(p,keep,width,48,46)
        loss=0
        for pool,wt in [(1,.28),(2,.55),(4,.5),(8,.27)]:
            a,b=F.avg_pool2d(pred,pool),F.avg_pool2d(gt,pool)
            loss=loss+wt*(1-((2*(a*b).sum((1,2,3))+.001)/
                       ((a.square()+b.square()).sum((1,2,3))+.001)).mean())
        loss=loss+.0011*avg(offset.square().mean((2,3)))
        loss=loss+.006*avg(offset.diff(dim=2).square().mean((2,3)))
        loss=loss+.036*avg(offset.diff(n=2,dim=2).square().mean((2,3)))
        distance_to_ink=F.grid_sample(distance,p/48,align_corners=False,padding_mode='border')[:,0]
        # Before suppressing a dot, let the path retract to a nearby tiny mark.
        loss=loss+.022*avg((distance_to_ink.clamp(max=14)).mean(-1)*(.5+small))
        if cover:
            # The other direction matters when all trajectories reach some
            # ink, but a separate mark has no trajectory of its own.
            distance2=torch.cdist(ink_points,p.flatten(1,2)).square()
            penalty=(16*(1-keep).square()+1e4*(1-valid)).repeat_interleave(pm.K,dim=1)
            cost=(distance2+penalty[:,None,:]).amin(2)
            loss=loss+.028*(cost+1).sqrt().mean()+.004*cost.mean()
        support=(distance_to_ink.detach().amin(-1)<1.75).float()
        loss=loss+avg((1-keep).square()*(.21*(1-small)+.065*small*support))+.035*avg(keep*(1-keep))
        loss=loss+.055*avg((width-1.).square())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        # Strong evidence of a missing short mark is needed for a full pen lift.
        # Preserve isolated ink marks that the coarse rendering loss undervalues.
        # A short pen lift can move to that evidence, but only within its local area.
        a=p.cpu().numpy()
        prob=keep.cpu().numpy()
        sizes=valid.sum(1).int().cpu().tolist()
        short=small.cpu().numpy()
        for i,ink in enumerate(y[:,0].cpu().numpy()):
            n=sizes[i]
            assigned=set()
            _,_,stats,centers=cv2.connectedComponentsWithStats((ink>.32).astype('uint8'))
            for (_,_,w,h,area),center in sorted(zip(stats[1:],centers[1:]),key=lambda r:-r[0][4]):
                if area<6 or area>85 or max(w,h)>16:
                    continue
                center=center-47.5
                dist=np.linalg.norm(a[i,:n]-center,axis=2).min(1)
                if np.any((dist<3.5)&(prob[i,:n]>.37)):
                    continue
                candidates=[k for k in range(n) if short[i,k] and k not in assigned and
                            (prob[i,k]<.38 or (prob[i,k]<.64 and dist[k]<12))]
                if not candidates:
                    continue
                idx=min(candidates,key=lambda k:dist[k]+3*prob[i,k])
                if dist[idx]<26:
                    line=a[i,idx]-a[i,idx].mean(0)
                    span=np.ptp(line,axis=0).max()
                    if span<2.:
                        line=np.linspace([-.35,-.5],[.35,.5],pm.K)*max(w,h)
                    a[i,idx]=center+line*min(1.2,max(w,h)/(np.ptp(line,axis=0).max()+1))
                    prob[i,idx]=.95
                    assigned.add(idx)
        offset=torch.from_numpy(a).to(x.device)-p0
        keep=torch.from_numpy(prob).to(x.device)
        return torch.cat([offset.flatten(2),(keep-k0).unsqueeze(2),(width-w0).unsqueeze(2)],2)


@torch.no_grad()
def quality(net,x,y,delta):
    """Judge candidate paths on the rendered training tiles, including small gaps."""
    from handwriting.pen.pen_metrics import compare
    p,keep,width,_,_=net(x)
    p=(p+delta[:,:,:2*pm.K].reshape_as(p).clamp(-MAX_SHIFT,MAX_SHIFT)).clamp(-43,43)
    keep=keep+delta[:,:,-2]
    width=(width+delta[:,:,-1]).clamp(.7,1.45)
    arrays=[q.cpu().numpy() for q in [p,keep,width]]
    scores=[]
    for i,(n,tile) in enumerate(zip(pm.geometry(x)[1].sum(1).int().tolist(),y[:,0].mul(255).round().byte().cpu().numpy())):
        image=pm.draw(*(a[i,:n] for a in arrays))
        stats=compare(image,tile)
        missing=cv2.distanceTransform((image<90).astype('uint8'),cv2.DIST_L2,5)[tile>90]
        score=.35*stats['dice8']+.4*stats['dice4']+.25*stats['dice2']
        scores.append(score-.012*stats['ink_distance']-.009*np.quantile(missing,.98))
    return torch.tensor(scores,device=x.device)


def fit(net,xs,ys,iters=110,batch=72):
    keys,targets=[],[]
    for x,y in zip(xs.split(batch),ys.split(batch)):
        lengths,valid=pm.geometry(x)
        result=align(net,x,y,iters)
        # Retry only poorly covered training samples. Validation targets are
        # never given to either pass or to the selection criterion.
        score=quality(net,x,y,result)
        ids=torch.where(score<.89)[0]
        if len(ids):
            second=align(net,x[ids],y[ids],iters,cover=True)
            better=quality(net,x[ids],y[ids],second)>score[ids]+.015
            result[ids[better]]=second[better]
        keys.append(descriptors(x)[valid>0])
        targets.append(result[valid>0])
    centers=torch.cat(keys)
    values=torch.cat(targets)
    # Keep the solve in full precision for nearby prototypes.
    prev=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        mat=kernel(centers,centers)
        mat.diagonal().add_(.012)
        solution=torch.linalg.solve(mat,values)
        if not torch.isfinite(solution).all():
            raise ValueError('笔画校准失败')
        print('Calibrated',len(centers),'stroke contexts',flush=True)
        return dict(centers=centers,solution=solution,
                    motion=values[:,:2*pm.K]-.012*solution[:,:2*pm.K])
    finally:
        torch.set_float32_matmul_precision(prev)
