# SPDX-License-Identifier: AGPL-3.0-only
"""Fit a stroke generator to personal photos using differentiable rasterization."""
import torch
import time
import numpy as np
import cv2
from torch.nn import functional as F
from PIL import Image
from handwriting.render import neural as n
from handwriting.pen import pen_model as pm
from handwriting.pen import pen_detail
from handwriting.training import train_writer as t
from handwriting import profiles

def balance(a):
    # Compensate for weak exposures without changing the saved reference.
    ink=a[a>40]
    if not len(ink):
        return a
    peak=np.percentile(ink,90)
    if peak>=180:
        return a
    return np.clip(a.astype(np.float32)*min(2.,230/peak),0,255).round().astype('uint8')


def ruled(a):
    y,x=np.nonzero(a>90)
    if not len(x):
        return True
    crop=a[y.min():y.max()+1,x.min():x.max()+1]>90
    h,w=crop.shape
    # A straight baseline across a note crop, separated from the ink.
    return (h>22 and w>=36 and crop[-6:].mean(1).max()>.84
            and crop[-16:-4].mean(1).min()<.065)


def corpus(pairs,new,hold):
    clean=sorted((new-set(hold)) & pm.medians().keys())
    personal=[(c,balance(pairs[c][0])) for c in clean]
    # Photos of notebook lines and template cells have different ink widths.
    # Reduce excess ink from camera thresholding before joint training.
    notes=[(c,a) for c,items in pairs.items() if c not in hold and c in pm.medians()
           for a in items[int(c in new):]]
    for path in sorted((profiles.current.practice/'notes').glob('*.png')):
        c=chr(int(path.stem.split('-')[0],16))
        if c in hold or c in new or c not in pm.medians():
            continue
        with Image.open(path) as tile:
            notes.append((c,n.normalize(tile)))
    if clean:
        notes=[(c,a) for c,a in notes if not ruled(a)]
    for c,a in notes:
        b=cv2.erode(a,np.ones((3,3),'uint8'))
        personal.append((c,cv2.addWeighted(a,.41,b,.59,0)))
    return personal,len(clean)

def train(pairs,new,hold,steps=1200,batch=32,seed=3817):
    dev=n.device()
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    net=pm.Dynamics().to(dev)
    data,clean=corpus(pairs,new,hold)
    chars=[c for c,_ in data]
    assert not set(chars)&set(hold)
    print('Pen samples',len(chars), 'chars',len(set(chars)),flush=True)
    xs=pm.batch(chars,dev)
    ys=n.as_tensor([a for c,a in data],dev)
    ys=F.avg_pool2d(ys,2)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    start=time.monotonic()
    for step in range(steps):
        if step==int(steps*.82):
            opt.param_groups[0]['lr']=.0006
        ids=torch.randint(len(xs) if step%3==0 or clean==0 else clean,(batch,),device=dev)
        x=xs[ids]
        x=x+torch.randn_like(x[:,:,:1])*.55*(x.abs().sum((2,3))>0)[:,:,None,None]
        y=ys[ids]
        # Paired augmentation. Vary slant, aspect and line angle together.
        aug=torch.eye(2,device=dev)[None]+.046*torch.randn(batch,2,2,device=dev)
        x=(x.flatten(1,2)@aug).view_as(x)
        warp=F.pad((2*torch.eye(2,device=dev)[None]-aug).transpose(1,2),(0,1))
        y=F.grid_sample(y,F.affine_grid(warp,y.size(),align_corners=False),align_corners=False)
        length,valid=pm.geometry(x)
        path,keep,width,trim,delta=net(x)
        pred=pm.render(path,keep,width)
        loss=0.
        for pool,w in [(2,.45),(4,.8),(8,.48)]:
            loss=loss+w*(1-t.dice(F.avg_pool2d(pred,pool),F.avg_pool2d(y,pool))).mean()
        mass=lambda a:a.mean((1,2,3))
        loss=loss+2.2*(mass(pred)-mass(y)).abs().mean()
        mean=lambda a:(a*valid).sum()/valid.sum()
        loss=loss+.002*mean(delta.square().mean((2,3)))+.018*mean(delta.diff(dim=2).square().mean((2,3)))
        loss=loss+.26*mean(trim.square().sum(2))+.04*mean((width-1.17).square())
        loss=loss+.23*mean((1-keep).square()*(length/35).clamp(max=1))+.08*mean(keep*(1-keep))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step%200==0 or step+1==steps:
            print(step,round(loss.item(),4),round(time.monotonic()-start,2),flush=True)
    return net.eval()


def build(pairs,new,hold,steps=1000,batch=32):
    data,clean=corpus(pairs,new,hold)
    labels=sorted({c for c,_ in data})
    if set(hold)&set(labels):
        raise ValueError('验证字出现在训练数据中')
    dev=n.device()
    prev=torch.get_float32_matmul_precision()
    try:
        plan=[(3817,1.2),(7231,.7),(9821,.9)]
        nets=[train(pairs,new,hold,max(1,round(steps*factor)),batch,seed)
              for seed,factor in plan]
        net=pm.Ensemble(nets).eval()
        detail=None
        if clean:
            xs=pm.batch([c for c,_ in data[:clean]],dev)
            ys=n.as_tensor([a for c,a in data[:clean]],dev)
            detail=pen_detail.fit(net,xs,ys,110,min(72,3*batch))
    finally:
        torch.set_float32_matmul_precision(prev)
    info=dict(labels=''.join(labels),samples=len(data),clean=clean,
              augmented_pairs=sum(max(1,round(steps*f))*batch for _,f in plan),
              contexts=len(detail['centers']) if detail else 0)
    return net,detail,info


def weights(net,detail):
    return dict(version=1,ensemble_size=len(net.nets),
                model={k:v.detach().cpu() for k,v in net.state_dict().items()},
                detail={k:v.cpu() for k,v in detail.items()} if detail else None)
